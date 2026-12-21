from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import contextvars
from dataclasses import asdict, dataclass, replace
import functools
import gc
import importlib
import json
import logging
import math
import os
import re
import time
from typing import Any, Callable, Literal, NamedTuple, TypeVar, cast

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core import parallel_state as ps
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TELayerNormColumnParallelLinear,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.ssm.gated_delta_net import GatedDeltaNet
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    reduce_from_tensor_model_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.transformer_layer import TransformerLayer
import torch

from .canonical.layout import capture as capture_canonical
from .expert_parallel import get_expert_parallel_layout
from .kernels.cute_grouped_lora_quack import (
    quack_grouped_lora,
    quack_grouped_lora_dual,
)
from .lora_config import (
    LORA_ALPHA,
    MEGATRON_LORA_RANK_ENV,
    MEGATRON_LORA_TARGET_MODULES_ENV,
    default_lora_rank_for_handler,
)
from .routed_experts import capture_routes
from .segmented_expert_lora import (
    _CURRENT_EXPERT_ADAPTER_PLAN,
    capture_expert_context,
    segmented_expert_lora,
)
from .segmented_lora import (
    _CURRENT_LORA_SEGMENTS,
    segmented_lora_factors,
)

_LAYER_BLOCK_RE = re.compile(r"^(?P<block>.*\.layers\.\d+)\.")

ShardDomain = Literal["tp", "expert_tp"]
GradSyncDomain = Literal["tp_default", "expert_tp", "expert_tp_ep"]
GradSyncOp = Literal["none", "sum", "avg"]
LoraSlotKind = Literal["checkpoint", "lora"]
_F = TypeVar("_F", bound=Callable[..., Any])

TP_DEFAULT_GRAD_SYNC_DOMAIN: GradSyncDomain = "tp_default"
EXPERT_TP_GRAD_SYNC_DOMAIN: GradSyncDomain = "expert_tp"
GRAD_SYNC_OP_NONE: GradSyncOp = "none"
GRAD_SYNC_OP_SUM: GradSyncOp = "sum"
GRAD_SYNC_OP_AVG: GradSyncOp = "avg"


@dataclass(frozen=True)
class LoraLayout:
    expert: Literal["per_expert", "shared_outer"] = "per_expert"
    qwen_parameterization: Literal["tied_v0", "tinker_v1"] = "tied_v0"
    shared_outer_kernel: bool = True

    def __post_init__(self) -> None:
        if self.expert not in ("per_expert", "shared_outer"):
            raise ValueError(f"Unknown expert LoRA layout: {self.expert}")
        if self.qwen_parameterization not in ("tied_v0", "tinker_v1"):
            raise ValueError(
                f"Unknown Qwen LoRA parameterization: {self.qwen_parameterization}"
            )
        if not isinstance(self.shared_outer_kernel, bool):
            raise TypeError("shared_outer_kernel must be a bool")

    def validate_config(self, config: dict[str, Any]) -> None:
        recorded = LoraLayout(**config.get("art_lora_layout", {}))
        if recorded != self:
            raise ValueError(f"LoRA layout mismatch: saved={recorded}, runtime={self}")

    def record_config(self, config: dict[str, Any]) -> dict[str, Any]:
        if "art_lora_layout" in config:
            self.validate_config(config)
        return (
            {**config, "art_lora_layout": asdict(self)}
            if self != LoraLayout()
            else dict(config)
        )


def lora_factor_view(tensor: torch.Tensor, expert: int | None) -> torch.Tensor:
    """Logical expert view of either singleton shared or per-expert storage."""
    return tensor if expert is None else tensor[0 if tensor.shape[0] == 1 else expert]


@dataclass(frozen=True)
class LoRASlotRef:
    kind: LoraSlotKind
    name: str | None


_CURRENT_LORA_SLOT: contextvars.ContextVar[LoRASlotRef | None] = contextvars.ContextVar(
    "art_megatron_current_lora_slot", default=None
)


@contextmanager
def use_lora_slot(ref: LoRASlotRef | None) -> Iterator[None]:
    token = _CURRENT_LORA_SLOT.set(ref)
    try:
        yield
    finally:
        _CURRENT_LORA_SLOT.reset(token)


_logger = logging.getLogger(__name__)

# Dynamo compilation can leave reference cycles whose frames still hold the
# traced call's real activations. A grad-mode recompile during backward's first
# recompute would otherwise keep one layer's MoE tensors alive through the rest
# of backward, until the cyclic collector happens to run.
_COMPILE_GARBAGE = False


def _mark_compile_garbage(_args: Any) -> None:
    global _COMPILE_GARBAGE
    _COMPILE_GARBAGE = True


def install_compile_garbage_collection() -> bool:
    """Mark compiles for collection at checkpointed calls; False when disabled.

    Idempotent, and re-registers after ``torch._dynamo.reset()`` clears the
    callback handler.
    """
    if os.environ.get("ART_COLLECT_COMPILE_GARBAGE", "1") in {"0", "false", "False"}:
        return False
    handler = torch._dynamo.callback_handler
    if _mark_compile_garbage not in handler.end_callbacks:
        handler.register_end_callback(cast(Any, _mark_compile_garbage))
    return True


def _collect_compile_garbage() -> None:
    global _COMPILE_GARBAGE
    # Check tracing first: a traced read of the global would guard on it.
    if torch.compiler.is_compiling() or not install_compile_garbage_collection():
        return
    # Finalizers must not run inside a CUDA graph capture; keep the mark.
    if not _COMPILE_GARBAGE or (
        torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
    ):
        return
    _COMPILE_GARBAGE = False
    started = time.perf_counter()
    collected = gc.collect()
    _logger.debug(
        "Collected %d objects after a dynamo compile in %.3fs",
        collected,
        time.perf_counter() - started,
    )


def _with_captured_lora_slot(function: _F) -> _F:
    context = _CURRENT_LORA_SLOT.get()
    segments = _CURRENT_LORA_SEGMENTS.get()
    expert_plan = _CURRENT_EXPERT_ADAPTER_PLAN.get()
    from .segmented_gdn import capture as capture_gdn_reductions

    function = capture_gdn_reductions(
        capture_expert_context(capture_routes(capture_canonical(function)))
    )

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        _collect_compile_garbage()
        token = _CURRENT_LORA_SLOT.set(context)
        segment_token = _CURRENT_LORA_SEGMENTS.set(segments)
        expert_token = _CURRENT_EXPERT_ADAPTER_PLAN.set(expert_plan)
        try:
            result = function(*args, **kwargs)
        finally:
            _CURRENT_EXPERT_ADAPTER_PLAN.reset(expert_token)
            _CURRENT_LORA_SEGMENTS.reset(segment_token)
            _CURRENT_LORA_SLOT.reset(token)
        # A compile inside this call has unwound; collect before its backward.
        # Failed calls leave the mark for the next call, keeping their error.
        _collect_compile_garbage()
        return result

    return cast(_F, wrapped)


def _patch_function_once(module: Any, name: str, wrapper: Callable[[_F], _F]) -> None:
    original = getattr(module, name, None)
    if original is None or getattr(original, "_art_lora_slot_context_patch", False):
        return
    patched = wrapper(original)
    setattr(patched, "_art_lora_slot_context_patch", True)
    setattr(module, name, patched)


def install_lora_checkpoint_context_hooks() -> None:
    """Preserve the selected dynamic LoRA slot across activation recompute."""

    def wrap_checkpoint(original: _F, function_index: int) -> _F:
        @functools.wraps(original)
        def checkpoint(*args: Any, **kwargs: Any) -> Any:
            if len(args) > function_index:
                args = (
                    *args[:function_index],
                    _with_captured_lora_slot(args[function_index]),
                    *args[function_index + 1 :],
                )
            elif "function" in kwargs:
                kwargs = {
                    **kwargs,
                    "function": _with_captured_lora_slot(kwargs["function"]),
                }
            elif "forward_func" in kwargs:
                kwargs = {
                    **kwargs,
                    "forward_func": _with_captured_lora_slot(kwargs["forward_func"]),
                }
            else:
                raise TypeError("checkpoint wrapper could not find callable argument")
            return original(*args, **kwargs)

        return cast(_F, checkpoint)

    def patch(target: str, name: str, function_index: int) -> None:
        try:
            module_name, _, attr_path = target.partition(":")
            target_obj = importlib.import_module(module_name)
            for attr in attr_path.split(".") if attr_path else ():
                target_obj = getattr(target_obj, attr, None)
                if target_obj is None:
                    return
            _patch_function_once(
                target_obj,
                name,
                lambda original: wrap_checkpoint(original, function_index),
            )
        except Exception:
            pass

    for target, name, function_index in (
        ("torch.utils.checkpoint", "checkpoint", 0),
        ("megatron.core.tensor_parallel", "checkpoint", 0),
        ("megatron.core.tensor_parallel.random", "checkpoint", 0),
        (
            "megatron.core.tensor_parallel.random:CheckpointWithoutOutput",
            "checkpoint",
            1,
        ),
        ("megatron.core.transformer.transformer_block", "te_checkpoint", 0),
        ("transformer_engine.pytorch.distributed", "checkpoint", 0),
    ):
        patch(target, name, function_index)


install_lora_checkpoint_context_hooks()
install_compile_garbage_collection()


@dataclass(frozen=True)
class LoRAParallelSpec:
    # This only describes TP / expert-TP; DP/CP vs expert-DP is selected by `allreduce`.
    shard_domain: ShardDomain = "tp"
    sharded: bool = False
    shard_dim: int | None = None
    grad_sync_domain: GradSyncDomain = TP_DEFAULT_GRAD_SYNC_DOMAIN
    grad_sync_op: GradSyncOp = GRAD_SYNC_OP_NONE


class LoraShardMeta(NamedTuple):
    key: str
    owner_rank: int
    shape: tuple[int, ...]
    dtype_name: str
    manifest: dict[str, Any]
    block: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


class _LoraPublishTemplate(NamedTuple):
    adapter_model_prefix: str
    suffix: str
    shape: tuple[int, ...]
    dtype_name: str
    num_local_experts: int
    expert_layout: tuple[int | None, ...]
    is_expert: bool
    shard_domain: ShardDomain
    sharded: bool
    shard_world_size: int
    export_shard_dim: int
    export_shard_strategy: str | None
    component_sizes: tuple[int, ...]


def _template_expert_ids(
    template: _LoraPublishTemplate, ep_rank: int
) -> tuple[int | None, ...]:
    start = ep_rank * template.num_local_experts
    if template.expert_layout:
        return template.expert_layout[start : start + template.num_local_experts]
    return tuple(range(start, start + template.num_local_experts))


def _distributed_initialized() -> bool:
    is_initialized = getattr(torch.distributed, "is_initialized", None)
    return (
        torch.distributed.is_available()
        and callable(is_initialized)
        and bool(is_initialized())
    )


def _get_shard_world_size(domain: ShardDomain) -> int:
    if not _distributed_initialized():
        return 1
    if domain == "tp":
        return ps.get_tensor_model_parallel_world_size()
    group = ps.get_expert_tensor_parallel_group(check_initialized=False)
    if group is None:
        return 1
    return group.size()


def _get_shard_rank(domain: ShardDomain) -> int:
    if not _distributed_initialized():
        return 0
    if domain == "tp":
        return ps.get_tensor_model_parallel_rank()
    group = ps.get_expert_tensor_parallel_group(check_initialized=False)
    if group is None:
        return 0
    return group.rank()


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _block_for_key(key: str) -> str:
    match = _LAYER_BLOCK_RE.match(key)
    if match is not None:
        return match.group("block")
    return "__global__"


def _process_group_ranks(group: Any | None) -> tuple[int, ...]:
    if group is None or not _distributed_initialized():
        return (0,)
    get_process_group_ranks = getattr(
        torch.distributed,
        "get_process_group_ranks",
        None,
    )
    if not callable(get_process_group_ranks):
        raise RuntimeError("torch.distributed.get_process_group_ranks is unavailable")
    return tuple(int(rank) for rank in get_process_group_ranks(group))


def _normalize_axis(axis: int, ndim: int) -> int:
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"Invalid shard axis {axis} for tensor ndim={ndim}")
    return axis


def _shard_weight_by_components(
    weight: torch.Tensor,
    *,
    axis: int,
    component_sizes: Sequence[int],
    world_size: int,
    rank: int,
) -> torch.Tensor:
    if sum(component_sizes) != weight.shape[axis]:
        raise ValueError(
            f"Component sizes {tuple(component_sizes)} do not match axis {axis} "
            f"extent {weight.shape[axis]}"
        )
    local_components: list[torch.Tensor] = []
    for component in torch.split(weight, list(component_sizes), dim=axis):
        if component.shape[axis] % world_size != 0:
            raise ValueError(
                f"Component shape {tuple(component.shape)} is not divisible by "
                f"world size {world_size} on axis {axis}"
            )
        local_size = component.shape[axis] // world_size
        local_components.append(component.narrow(axis, rank * local_size, local_size))
    return torch.cat(local_components, dim=axis).contiguous()


def _linear_disables_tensor_parallel_comm(linear: Any) -> bool:
    return getattr(linear, "parallel_mode", "") is None or getattr(
        linear, "explicit_expert_comm", False
    )


def _configured_lora_rank(provider: Any, handler: Any) -> int:
    rank = getattr(provider, "_art_lora_rank", None)
    if rank is None:
        rank = os.environ.get(MEGATRON_LORA_RANK_ENV)
    if rank is None:
        return default_lora_rank_for_handler(handler)
    return int(rank)


def _configured_lora_target_modules(provider: Any, spec: Any) -> list[str]:
    target_modules = getattr(provider, "_art_lora_target_modules", None)
    if target_modules is None and (
        raw_target_modules := os.environ.get(MEGATRON_LORA_TARGET_MODULES_ENV)
    ):
        target_modules = json.loads(raw_target_modules)
    if target_modules is None:
        target_modules = spec.default_target_modules
    return [str(target_module) for target_module in target_modules]


def _compile_disabled_collective(function: _F) -> _F:
    return cast(
        _F,
        torch.compiler.disable(
            getattr(function, "_torchdynamo_orig_callable", function)
        ),
    )


_gather_lora_sequence_parallel_region = _compile_disabled_collective(
    gather_from_sequence_parallel_region
)


_copy_lora_tensor_model_parallel_region = _compile_disabled_collective(
    copy_to_tensor_model_parallel_region
)


def _column_parallel_lora_input(
    x: torch.Tensor, linear: Any, *, returned_norm: bool = False
) -> torch.Tensor:
    """Reduce adapter cotangents separately from TE's base linear cotangent."""
    if _linear_disables_tensor_parallel_comm(linear):
        return x
    tp_size = int(getattr(linear, "tp_size", 1))
    if tp_size <= 1:
        return x
    group = getattr(linear, "tp_group", None)
    if group is None or group.size() != tp_size:
        raise RuntimeError(
            "Returned-norm LoRA requires the linear's initialized TP group"
        )
    if bool(getattr(linear, "sequence_parallel", False)):
        # Torch 2.11 compiled autograd drops the gather's input-gradient edge.
        return _gather_lora_sequence_parallel_region(
            x, group=group, tensor_parallel_output_grad=True
        )
    # TE reduces only the base cotangent before adding the adapter branch.
    return _copy_lora_tensor_model_parallel_region(x, group=group)


def _set_lora_parallel_metadata(
    param: torch.nn.Parameter,
    *,
    parallel_spec: LoRAParallelSpec,
    allreduce: bool,
) -> None:
    replicated = not parallel_spec.sharded
    setattr(param, "lora_shard_domain", parallel_spec.shard_domain)
    setattr(param, "lora_tp_sharded", parallel_spec.sharded)
    setattr(param, "lora_tp_replicated", replicated)
    setattr(param, "lora_tp_shard_dim", parallel_spec.shard_dim)
    setattr(param, "grad_sync_domain", parallel_spec.grad_sync_domain)
    setattr(param, "grad_sync_op", parallel_spec.grad_sync_op)
    setattr(param, "allreduce", allreduce)

    setattr(
        param,
        "average_gradients_across_tp_domain",
        (
            replicated
            and parallel_spec.grad_sync_domain == TP_DEFAULT_GRAD_SYNC_DOMAIN
            and parallel_spec.grad_sync_op == GRAD_SYNC_OP_AVG
        ),
    )

    if parallel_spec.sharded:
        shard_dim = parallel_spec.shard_dim
        if shard_dim is None:
            raise ValueError("LoRAParallelSpec.shard_dim must be set when sharded=True")
        setattr(param, "tensor_model_parallel", True)
        setattr(param, "partition_dim", _normalize_axis(shard_dim, param.ndim))
        setattr(param, "partition_stride", 1)
    else:
        setattr(param, "tensor_model_parallel", False)
        setattr(param, "partition_dim", -1)
        setattr(param, "partition_stride", 1)


def _set_lora_shard_strategy_metadata(
    param: torch.nn.Parameter,
    *,
    strategy: str,
    component_sizes: Sequence[int] | None = None,
) -> None:
    setattr(param, "lora_tp_shard_strategy", strategy)
    if component_sizes is not None:
        setattr(
            param,
            "lora_tp_component_sizes",
            tuple(int(size) for size in component_sizes),
        )


def _exported_shard_dim(param: torch.nn.Parameter) -> int:
    axis = _normalize_axis(param.lora_tp_shard_dim, param.ndim)  # ty: ignore[unresolved-attribute]
    # LoRA exports always serialize a 2D tensor:
    # - non-expert params export `param.T`
    # - expert params export `param[expert].T`
    if param.ndim == 3:
        if axis == 0:
            raise ValueError("LoRA expert shard_dim cannot reference the expert axis")
        axis -= 1
    if axis not in (0, 1):
        raise ValueError(
            f"Unsupported exported LoRA shard axis {axis} for ndim={param.ndim}"
        )
    return 1 - axis


def _copy_lora_param_metadata(
    source: torch.nn.Parameter,
    target: torch.nn.Parameter,
) -> None:
    for name in (
        "lora_shard_domain",
        "lora_tp_sharded",
        "lora_tp_replicated",
        "lora_tp_shard_dim",
        "grad_sync_domain",
        "grad_sync_op",
        "allreduce",
        "average_gradients_across_tp_domain",
        "tensor_model_parallel",
        "partition_dim",
        "partition_stride",
        "lora_tp_shard_strategy",
        "lora_tp_component_sizes",
        "lora_shared_expert",
        "shared",
    ):
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))
    setattr(target, "_art_dynamic_lora_slot", True)


def _same_tensor_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when ``a`` and ``b`` alias the exact same strided tensor view."""
    if a is b:
        return True
    if (
        type(a) not in (torch.Tensor, torch.nn.Parameter)
        or type(b) not in (torch.Tensor, torch.nn.Parameter)
        or a.layout != torch.strided
        or b.layout != torch.strided
        or a.is_meta
        or b.is_meta
        or a.shape != b.shape
        or a.dtype != b.dtype
        or a.device != b.device
        or a.stride() != b.stride()
        or a.is_conj() != b.is_conj()
        or a.is_neg() != b.is_neg()
    ):
        return False
    return a.numel() == 0 or a.data_ptr() == b.data_ptr()


def _all_shared_weights_equal(
    first: torch.Tensor, others: Sequence[torch.Tensor]
) -> bool:
    distinct = [weight for weight in others if not _same_tensor_view(first, weight)]
    if not distinct:
        return True
    if (
        len(distinct) > 1
        and first.device.type != "cpu"
        and not first.is_meta
        and all(
            weight.shape == first.shape
            and weight.dtype == first.dtype
            and weight.device == first.device
            for weight in distinct
        )
    ):
        # One batched comparison avoids N synchronous device->host stalls.
        return bool(torch.stack(distinct).eq(first).all().item())
    return all(torch.equal(first, weight) for weight in distinct)


class LoRASlot(torch.nn.Module):
    def __init__(
        self,
        *,
        ref: LoRASlotRef,
        a_t: torch.Tensor,
        b_t: torch.Tensor,
        alpha: float,
        a_template: torch.nn.Parameter,
        b_template: torch.nn.Parameter,
        requires_grad: bool,
        clone_a: bool = True,
        clone_b: bool = True,
    ) -> None:
        super().__init__()
        self.ref = ref
        self.alpha = float(alpha)
        a_data = a_t.detach().clone() if clone_a else a_t.detach()
        b_data = b_t.detach().clone() if clone_b else b_t.detach()
        self.A_T = torch.nn.Parameter(a_data, requires_grad=requires_grad)
        self.B_T = torch.nn.Parameter(b_data, requires_grad=requires_grad)
        _copy_lora_param_metadata(a_template, self.A_T)
        _copy_lora_param_metadata(b_template, self.B_T)

    @property
    def rank(self) -> int:
        return int(self.A_T.shape[-1])

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


class LoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dtype: torch.dtype,
        device: torch.device,
        num_local_experts: int = 1,
        a_parallel_spec: LoRAParallelSpec = LoRAParallelSpec(),
        b_parallel_spec: LoRAParallelSpec = LoRAParallelSpec(),
        allreduce: bool = True,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        is_expert = "{expert}" in adapter_model_prefix
        if num_local_experts < 1 or (num_local_experts != 1 and not is_expert):
            raise ValueError(
                "num_local_experts must be positive and requires an '{expert}' "
                "adapter_model_prefix when greater than one"
            )
        # These setters also cache the booleans forward reads (see below).
        self.adapter_model_prefix = adapter_model_prefix
        self.lora_layout = lora_layout or LoraLayout()
        self.expert_layout = self.lora_layout.expert if is_expert else "per_expert"
        self._num_local_experts = num_local_experts
        self.shared_factor = (
            ("B" if adapter_model_prefix.endswith(".down_proj") else "A")
            if self.expert_layout == "shared_outer"
            else None
        )
        self.alpha = float(alpha)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.scale = alpha / rank
        self._slot_modules = torch.nn.ModuleDict()
        self._slot_keys: dict[LoRASlotRef, str] = {}
        a_shape = (
            (1 if self.shared_factor == "A" else num_local_experts, in_features, rank)
            if is_expert
            else (in_features, rank)
        )
        b_shape = (
            (1 if self.shared_factor == "B" else num_local_experts, rank, out_features)
            if is_expert
            else (rank, out_features)
        )
        self.A_T = torch.nn.Parameter(torch.zeros(a_shape, dtype=dtype, device=device))
        self.B_T = torch.nn.Parameter(torch.zeros(b_shape, dtype=dtype, device=device))
        _set_lora_parallel_metadata(
            self.A_T,
            parallel_spec=a_parallel_spec,
            allreduce=allreduce,
        )
        _set_lora_parallel_metadata(
            self.B_T,
            parallel_spec=b_parallel_spec,
            allreduce=allreduce,
        )
        if self.shared_factor is not None:
            shared = self.A_T if self.shared_factor == "A" else self.B_T
            setattr(shared, "lora_shared_expert", True)
            # Expert-DP reduction remains unchanged. Sum the extra EP x ETP
            # contributions, including ETP's replicated hidden-side factor.
            setattr(shared, "grad_sync_domain", "expert_tp_ep")
            setattr(shared, "grad_sync_op", GRAD_SYNC_OP_SUM)
            # MCore's native optimizer excludes `shared` replicas from norm
            # statistics; its expert statistics group includes EP x ETP.
            group = ps.get_expert_tensor_and_model_parallel_group(
                check_initialized=False
            )
            setattr(shared, "shared", group is not None and group.rank() != 0)
        self._expert_offset = ps.get_expert_model_parallel_rank() * num_local_experts
        self._expert_ids: tuple[int | None, ...] = tuple(
            range(self._expert_offset, self._expert_offset + num_local_experts)
        )
        self._expert_layout: tuple[int | None, ...] = ()
        self.reset_lora_parameters()

    # Forward reads only cached booleans. Reading the export prefix there would
    # make Dynamo guard on its full value and compile a graph for every layer.
    # The setters keep each cache in step with later reassignment.
    @property
    def adapter_model_prefix(self) -> str:
        return self._adapter_model_prefix

    @adapter_model_prefix.setter
    def adapter_model_prefix(self, value: str) -> None:
        self._adapter_model_prefix = value
        self._is_expert = "{expert}" in value

    @property
    def lora_layout(self) -> LoraLayout:
        return self._lora_layout

    @lora_layout.setter
    def lora_layout(self, value: LoraLayout) -> None:
        self._lora_layout = value
        self._shared_outer_kernel = bool(value.shared_outer_kernel)

    @property
    def shared_factor(self) -> str | None:
        return self._shared_factor

    @shared_factor.setter
    def shared_factor(self, value: str | None) -> None:
        self._shared_factor = value
        self._shared_a = value == "A"
        self._shared_b = value == "B"

    @property
    def num_local_experts(self) -> int:
        return self._num_local_experts if self._is_expert else 1

    @property
    def is_expert(self) -> bool:
        return self._is_expert

    @property
    def expert_ids(self) -> tuple[int | None, ...]:
        return self._expert_ids

    def bind_expert_layout(
        self,
        expert_ids: tuple[int | None, ...],
        physical_to_logical: tuple[int | None, ...],
    ) -> None:
        if not self.is_expert or len(expert_ids) != self.num_local_experts:
            raise ValueError(
                f"{self.adapter_model_prefix}: invalid local expert layout {expert_ids}"
            )
        self._expert_ids = expert_ids
        self._expert_layout = physical_to_logical
        for local_expert, logical_expert in enumerate(expert_ids):
            if logical_expert is None:
                if self.shared_factor != "A":
                    self.A_T.data[local_expert].zero_()
                if self.shared_factor != "B":
                    self.B_T.data[local_expert].zero_()

    def _broadcast_if_replicated(self, param: torch.nn.Parameter) -> None:
        if getattr(param, "lora_shared_expert", False):
            group = ps.get_expert_tensor_and_model_parallel_group(
                check_initialized=False
            )
            if group is not None and group.size() > 1:
                torch.distributed.broadcast(  # ty: ignore[possibly-missing-attribute]
                    param.data,
                    src=torch.distributed.get_global_rank(group, 0),  # ty: ignore[possibly-missing-attribute]
                    group=group,
                )
            return
        if not param.lora_tp_replicated:  # ty: ignore[unresolved-attribute]
            return
        domain = param.lora_shard_domain  # ty: ignore[unresolved-attribute]
        world_size = _get_shard_world_size(domain)
        if world_size <= 1:
            return
        group = (
            ps.get_tensor_model_parallel_group()
            if domain == "tp"
            else ps.get_expert_tensor_parallel_group(check_initialized=False)
        )
        if group is None:
            raise RuntimeError(
                f"{self.adapter_model_prefix}: missing process group for replicated parameter domain={domain}"
            )
        src = torch.distributed.get_global_rank(  # ty: ignore[possibly-missing-attribute]
            group, 0
        )
        torch.distributed.broadcast(  # ty: ignore[possibly-missing-attribute]
            param.data,
            src=src,
            group=group,
        )

    def reset_lora_parameters(self) -> None:
        """Initialize LoRA weights (A=Kaiming, B=zeros) like PEFT defaults."""
        if self.is_expert:
            ids = (0,) if self.shared_factor == "A" else self.expert_ids
            for expert, logical_expert in enumerate(ids):
                if logical_expert is None:
                    torch.nn.init.zeros_(self.A_T[expert])
                else:
                    torch.nn.init.kaiming_uniform_(self.A_T[expert].T, a=math.sqrt(5))
        else:
            torch.nn.init.kaiming_uniform_(self.A_T.T, a=math.sqrt(5))
        torch.nn.init.zeros_(self.B_T)
        self._broadcast_if_replicated(self.A_T)
        self._broadcast_if_replicated(self.B_T)

    def _expected_weight_keys_tuple(self, suffix: str) -> tuple[str, ...]:
        prefix = self._adapter_model_prefix
        expert_ids = (
            (
                self._expert_ids
                if isinstance(self._expert_ids, tuple)
                else tuple(self._expert_ids)
            )
            if self._is_expert
            else ()
        )
        cache = getattr(self, "_expected_weight_keys_cache", None)
        if cache is None or cache[0] != prefix or cache[1] != expert_ids:
            cache = (prefix, expert_ids, {})
            self._expected_weight_keys_cache = cache
        cached = cache[2].get(suffix)
        if cached is not None:
            return cached
        if self._is_expert:
            keys = tuple(
                f"{prefix.format(expert=expert)}.{suffix}.weight"
                for expert in expert_ids
                if expert is not None
            )
        else:
            keys = (f"{prefix}.{suffix}.weight",)
        cache[2][suffix] = keys
        return keys

    def _expected_weight_keys(self, suffix: str) -> list[str]:
        return list(self._expected_weight_keys_tuple(suffix))

    def _is_fresh_slot_tensor(
        self,
        assembled: torch.Tensor,
        localized: torch.Tensor,
        *,
        into: torch.nn.Parameter,
        suffix: str,
    ) -> bool:
        if localized.numel() == 0 or localized.is_meta:
            return False
        if (
            self.is_expert
            and self.shared_factor != suffix.removeprefix("lora_")
            and not getattr(into, "lora_tp_sharded", False)
        ):
            return True
        return (
            localized.untyped_storage().data_ptr()
            != assembled.untyped_storage().data_ptr()
        )

    def load_lora_slot(
        self,
        ref: LoRASlotRef,
        adapter_model: dict[str, torch.Tensor],
        *,
        alpha: float = LORA_ALPHA,
        requires_grad: bool,
    ) -> bool:
        if ref.name is None:
            raise ValueError("base-model slot refs do not own LoRA tensors")
        weights = self._adapter_weights(adapter_model, require=False)
        if weights is None:
            return False
        a_weight, b_weight = weights
        a_t = self._localized_weight(a_weight, into=self.A_T)
        b_t = self._localized_weight(b_weight, into=self.B_T)
        a_fresh = self._is_fresh_slot_tensor(
            a_weight, a_t, into=self.A_T, suffix="lora_A"
        )
        b_fresh = self._is_fresh_slot_tensor(
            b_weight, b_t, into=self.B_T, suffix="lora_B"
        )
        slot_key = self._slot_keys.get(ref)
        if slot_key is None:
            slot_key = self._next_slot_key()
            self._slot_keys[ref] = slot_key
        elif self._has_live_slot_grads(ref):
            raise RuntimeError(
                f"Cannot overwrite live LoRA slot {ref.kind}:{ref.name} for "
                f"{self.adapter_model_prefix}; clear grads/backward graph first."
            )
        self._slot_modules[slot_key] = LoRASlot(
            ref=ref,
            a_t=a_t,
            b_t=b_t,
            alpha=alpha,
            a_template=self.A_T,
            b_template=self.B_T,
            requires_grad=requires_grad,
            clone_a=not a_fresh,
            clone_b=not b_fresh,
        )
        return True

    def _snapshot_lora_slot(
        self, source: LoRASlotRef, destination: LoRASlotRef
    ) -> bool:
        slot = self._slot(source)
        if slot is None:
            return False
        if destination in self._slot_keys:
            raise RuntimeError(
                f"LoRA slot {destination.kind}:{destination.name} already exists"
            )
        key = self._next_slot_key()
        self._slot_keys[destination] = key
        self._slot_modules[key] = LoRASlot(
            ref=destination,
            a_t=slot.A_T,
            b_t=slot.B_T,
            alpha=slot.alpha,
            a_template=slot.A_T,
            b_template=slot.B_T,
            requires_grad=False,
        )
        return True

    def _next_slot_key(self) -> str:
        index = len(self._slot_keys)
        while (key := f"slot_{index}") in self._slot_modules:
            index += 1
        return key

    def _discard_lora_slot(self, ref: LoRASlotRef) -> None:
        key = self._slot_keys.pop(ref, None)
        if key is not None:
            del self._slot_modules[key]

    def lora_slot_params(self, ref: LoRASlotRef) -> list[torch.nn.Parameter]:
        slot = self._slot(ref)
        if slot is None:
            return []
        return [slot.A_T, slot.B_T]

    def _slot(self, ref: LoRASlotRef) -> LoRASlot | None:
        key = self._slot_keys.get(ref)
        if key is None:
            return None
        return cast(LoRASlot, self._slot_modules[key])

    def _has_live_slot_grads(self, ref: LoRASlotRef) -> bool:
        slot = self._slot(ref)
        return slot is not None and any(
            param.grad is not None or getattr(param, "main_grad", None) is not None
            for param in (slot.A_T, slot.B_T)
        )

    def load_lora(self, adapter_model: dict[str, torch.Tensor]) -> None:
        weights = self._adapter_weights(adapter_model, require=False)
        if weights is None:
            self.reset_lora_parameters()
            return
        self._load_weight(weights[0], into=self.A_T)
        self._load_weight(weights[1], into=self.B_T)

    def _adapter_weights(
        self,
        adapter_model: dict[str, torch.Tensor],
        *,
        require: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        keys_a = self._expected_weight_keys_tuple("lora_A")
        keys_b = self._expected_weight_keys_tuple("lora_B")
        if not keys_a and not keys_b:
            return torch.zeros_like(self.A_T), torch.zeros_like(self.B_T)
        missing = [
            key for keys in (keys_a, keys_b) for key in keys if key not in adapter_model
        ]
        total_keys = len(keys_a) + len(keys_b)
        if len(missing) == total_keys and not require:
            return None
        if missing:
            state = "Missing" if require else "Incomplete"
            raise KeyError(
                f"{state} LoRA adapter keys for {self.adapter_model_prefix}: "
                f"{sorted(missing)}"
            )
        return (
            self._adapter_weight(adapter_model, suffix="lora_A"),
            self._adapter_weight(adapter_model, suffix="lora_B"),
        )

    def _adapter_weight(
        self,
        adapter_model: dict[str, torch.Tensor],
        *,
        suffix: str,
    ) -> torch.Tensor:
        keys = self._expected_weight_keys_tuple(suffix)
        if self.is_expert:
            raw = [adapter_model[key] for key in keys]
            raw_first = raw[0]
            if self.shared_factor == suffix.removeprefix("lora_"):
                if not _all_shared_weights_equal(raw_first, raw[1:]):
                    raise ValueError(
                        f"{self.adapter_model_prefix}: cannot load independent {suffix} "
                        "weights into a shared-outer factor"
                    )
                return raw_first.T.unsqueeze(0)
            loaded = [weight.T for weight in raw]
            if len(loaded) == len(self.expert_ids):
                return torch.stack(loaded)
            first = loaded[0]
            real_weights = iter(loaded)
            return torch.stack(
                [
                    torch.zeros_like(first) if expert is None else next(real_weights)
                    for expert in self.expert_ids
                ]
            )
        return adapter_model[keys[0]].T

    def _localized_weight(
        self, weight: torch.Tensor, *, into: torch.nn.Parameter
    ) -> torch.Tensor:
        domain = into.lora_shard_domain  # ty: ignore[unresolved-attribute]
        if into.lora_tp_sharded:  # ty: ignore[unresolved-attribute]
            axis = into.lora_tp_shard_dim  # ty: ignore[unresolved-attribute]
            axis = _normalize_axis(axis, weight.ndim)
            world_size = _get_shard_world_size(domain)
            rank = _get_shard_rank(domain)
            strategy = getattr(into, "lora_tp_shard_strategy", "uniform")
            if strategy == "componentwise":
                component_sizes = tuple(
                    int(size) for size in getattr(into, "lora_tp_component_sizes", ())
                )
                if not component_sizes:
                    raise ValueError(
                        f"{self.adapter_model_prefix}: missing component sizes for shard strategy={strategy}"
                    )
                weight = _shard_weight_by_components(
                    weight,
                    axis=axis,
                    component_sizes=component_sizes,
                    world_size=world_size,
                    rank=rank,
                )
            elif strategy == "uniform":
                if weight.shape[axis] % world_size != 0:
                    raise ValueError(
                        f"{self.adapter_model_prefix}: weight shape {tuple(weight.shape)} is not divisible by world size "
                        f"{world_size} on axis {axis}"
                    )
                local_size = weight.shape[axis] // world_size
                if into.shape[axis] != local_size:
                    raise ValueError(
                        f"{self.adapter_model_prefix}: expected local shard size {into.shape[axis]}, got {local_size}"
                    )
                weight = weight.narrow(axis, rank * local_size, local_size)
            else:
                raise ValueError(
                    f"{self.adapter_model_prefix}: unsupported shard strategy={strategy}"
                )
        return weight.contiguous()

    def _load_weight(self, weight: torch.Tensor, *, into: torch.nn.Parameter) -> None:
        weight = self._localized_weight(weight, into=into)
        if tuple(weight.shape) != tuple(into.shape):
            raise ValueError(
                f"{self.adapter_model_prefix}: sharded load shape mismatch, got {tuple(weight.shape)} "
                f"expected {tuple(into.shape)}"
            )
        into.data.copy_(weight)
        into.requires_grad = True

    def _should_export_parameter(self, param: torch.nn.Parameter) -> bool:
        """
        Determine if the given LoRA param should be exported in the sharded LoRA state dict
        (drop replicated ranks/params).
        """
        if self.is_expert:
            if ps.get_expert_data_parallel_rank() != 0:
                return False
        else:  # self is a non-MoE layer
            # dp x cp rank 0 participates
            if ps.get_data_parallel_rank(with_context_parallel=True) != 0:
                return False

        # this param is fully sharded, all shard ranks participate
        if param.lora_tp_sharded:  # ty: ignore[unresolved-attribute]
            return True
        # param is replicated, tp rank 0 or etp rank 0 participates
        return _get_shard_rank(param.lora_shard_domain) == 0  # ty: ignore[unresolved-attribute]

    def _manifest_for_param(self, param: torch.nn.Parameter) -> dict[str, Any]:
        manifest = {
            "domain": param.lora_shard_domain,  # ty: ignore[unresolved-attribute]
            "sharded": param.lora_tp_sharded,  # ty: ignore[unresolved-attribute]
            "shard_dim": param.lora_tp_shard_dim,  # ty: ignore[unresolved-attribute]
            "shard_world_size": _get_shard_world_size(param.lora_shard_domain)  # ty: ignore[unresolved-attribute]
            if param.lora_tp_sharded  # ty: ignore[unresolved-attribute]
            else 1,
            "shard_rank": _get_shard_rank(param.lora_shard_domain)  # ty: ignore[unresolved-attribute]
            if param.lora_tp_sharded  # ty: ignore[unresolved-attribute]
            else 0,
        }
        if param.lora_tp_sharded:  # ty: ignore[unresolved-attribute]
            manifest["export_shard_dim"] = _exported_shard_dim(param)
            manifest["export_shard_strategy"] = getattr(
                param,
                "lora_tp_shard_strategy",
                "uniform",
            )
            component_sizes = list(getattr(param, "lora_tp_component_sizes", ()))
            if component_sizes:
                manifest["component_sizes"] = component_sizes
        return manifest

    def _lora_params(
        self, ref: LoRASlotRef | None = None
    ) -> list[tuple[str, torch.nn.Parameter]]:
        if ref is not None:
            slot = self._slot(ref)
            if slot is None:
                return []
            return [
                ("lora_A.weight", slot.A_T),
                ("lora_B.weight", slot.B_T),
            ]
        return [
            ("lora_A.weight", self.A_T),
            ("lora_B.weight", self.B_T),
        ]

    def _export_items(
        self, ref: LoRASlotRef | None = None
    ) -> list[tuple[str, torch.nn.Parameter, int | None]]:
        export_items: list[tuple[str, torch.nn.Parameter, int | None]] = []
        for key, param in self._lora_params(ref):
            if not self._should_export_parameter(param):
                continue
            if self.is_expert:
                for local_expert, logical_expert in enumerate(self.expert_ids):
                    if logical_expert is None:
                        continue
                    full_key = f"{self.adapter_model_prefix.format(expert=logical_expert)}.{key}"
                    export_items.append((full_key, param, local_expert))
            else:
                export_items.append((f"{self.adapter_model_prefix}.{key}", param, None))
        return export_items

    def sharded_lora_manifest(
        self, ref: LoRASlotRef | None = None
    ) -> dict[str, dict[str, Any]]:
        return {
            key: self._manifest_for_param(param)
            for key, param, _expert in self._export_items(ref)
        }

    def sharded_lora_state_dict(
        self, ref: LoRASlotRef | None = None
    ) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for key, param, expert in self._export_items(ref):
            state[key] = lora_factor_view(param.data, expert).T
        return state

    def sharded_lora_grad_dict(self) -> dict[str, torch.Tensor]:
        grads: dict[str, torch.Tensor] = {}
        for key, param, expert in self._export_items():
            if not hasattr(param, "main_grad"):
                raise RuntimeError(
                    f"LoRA param missing main_grad attribute for key '{key}'"
                )
            grad = cast(torch.Tensor, param.main_grad)
            if grad is None:
                raise RuntimeError(f"LoRA param main_grad is None for key '{key}'")
            if hasattr(grad, "_local_tensor"):
                grad = cast(Any, grad)._local_tensor
            local_grad = lora_factor_view(grad, expert)
            grads[key] = local_grad.T
        return grads

    def active_lora_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        if self.is_expert and _CURRENT_LORA_SEGMENTS.get() is not None:
            raise NotImplementedError("segmented routed experts are not supported")
        active = self._active_lora_storage()
        return None if active is None else self._expert_views(*active)

    @torch.compiler.disable
    def _active_lora_storage(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        """Return stored factors without an expanded-view autograd chain.

        Disabled for TorchDynamo tracing so reading ``_CURRENT_LORA_SLOT`` inside
        compiled ``TransformerLayer`` frames never guards on ``ref.name`` or
        triggers per-slot-name recompiles, while keeping the surrounding LoRA
        matmuls compiled.
        """
        ref = _CURRENT_LORA_SLOT.get()
        if ref is None:
            return self.A_T, self.B_T, self.scale
        if ref.name is None:
            return None
        slot = self._slot(ref)
        if slot is None:
            return None
        return slot.A_T, slot.B_T, slot.scale

    def _expert_views(
        self, a_t: torch.Tensor, b_t: torch.Tensor, scale: float
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        # The legacy grouped path materializes these expanded views inside
        # QuACK. The compact caller bypasses the views entirely: slicing an
        # expanded view back to one expert still allocates an E-sized gradient
        # in SliceBackward before ExpandBackward sums it.
        if self._shared_a:
            a_t = a_t.expand(self.num_local_experts, -1, -1)
        elif self._shared_b:
            b_t = b_t.expand(self.num_local_experts, -1, -1)
        return a_t, b_t, scale

    def forward(
        self, x: torch.Tensor, tokens_per_expert: list[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        segments = _CURRENT_LORA_SEGMENTS.get()
        expert_plan = _CURRENT_EXPERT_ADAPTER_PLAN.get() if self.is_expert else None
        if (
            expert_plan is not None
            and segments is not None
            and expert_plan.refs != segments.refs
        ):
            raise ValueError("expert plan adapter refs disagree with dense segments")
        refs = (
            expert_plan.refs
            if expert_plan is not None
            else segments.refs
            if segments is not None
            else None
        )
        if refs is not None:
            factors: list[tuple[torch.Tensor, torch.Tensor, float] | None] = []
            for ref in refs:
                if ref is None:
                    factors.append((self.A_T, self.B_T, self.scale))
                else:
                    slot = self._slot(ref) if ref.name is not None else None
                    factors.append(
                        (slot.A_T, slot.B_T, slot.scale) if slot is not None else None
                    )
            if expert_plan is not None:
                return segmented_expert_lora(
                    x,
                    factors,
                    expert_plan,
                    out_features=self.out_features,
                    shared_outer_kernel=self._shared_outer_kernel,
                )
        if segments is not None:
            if self.is_expert or tokens_per_expert is not None:
                raise NotImplementedError(
                    "segmented routed experts are not supported without an (expert, adapter) row layout"
                )
            return segmented_lora_factors(
                x, factors, segments, template_a=self.A_T, template_b=self.B_T
            )
        compact_experts = (
            tokens_per_expert is not None
            and (self._shared_a or self._shared_b)
            and self._shared_outer_kernel
        )
        active = (
            self._active_lora_storage()
            if compact_experts
            else self.active_lora_tensors()
        )
        if active is None:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        a_t, b_t, scale = active
        if tokens_per_expert is not None:
            assert self.is_expert, "tokens_per_expert requires expert LoRA"
            bsz = tokens_per_expert
            if isinstance(bsz, list):
                bsz = torch.tensor(bsz, dtype=torch.int64, device="cpu")
            if compact_experts:
                from .kernels.shared_outer_lora import shared_outer_lora

                return shared_outer_lora(
                    x,
                    a_t,
                    b_t,
                    bsz,
                    scale=scale,
                    shared_factor="A" if self._shared_a else "B",
                )
            if x.shape[0] == 0:
                return x.new_zeros((*x.shape[:-1], self.out_features))
            return quack_grouped_lora(x, a_t, b_t, bsz, scale=scale)
        out = (x @ a_t) @ b_t
        return out if scale == 1.0 else out * scale


def _bind_expert_lora_layout(experts: Any, *loras: LoRA) -> None:
    layout = get_expert_parallel_layout(getattr(experts, "config", None))
    if layout is None:
        return
    ep_rank = int(experts.ep_group.rank())
    expert_ids = layout.local_logical_experts(ep_rank)
    for lora in loras:
        lora.bind_expert_layout(expert_ids, layout.physical_to_logical)


class LoRAPublishPlanner:
    def __init__(
        self,
        model_chunks: Sequence[torch.nn.Module],
        slot_ref: LoRASlotRef | None = None,
    ) -> None:
        self.templates = tuple(self._collect_templates(model_chunks, slot_ref))

    def global_metadata(
        self,
        adapter_dtypes: dict[str, torch.dtype],
    ) -> list[LoraShardMeta]:
        if _distributed_initialized():
            pp_world_size = ps.get_pipeline_model_parallel_world_size()
            if pp_world_size != 1:
                raise RuntimeError(
                    "LoRA publish planner requires pipeline_model_parallel_size=1; "
                    f"got {pp_world_size}. Rank-local modules cannot describe remote "
                    "pipeline stages without exchanging templates."
                )
        return [
            meta
            for template in self.templates
            for meta in self._metadata_for_template(template, adapter_dtypes)
        ]

    @staticmethod
    def _collect_templates(
        model_chunks: Sequence[torch.nn.Module],
        slot_ref: LoRASlotRef | None = None,
    ) -> list[_LoraPublishTemplate]:
        templates: list[_LoraPublishTemplate] = []
        for chunk in model_chunks:
            for module in chunk.modules():
                if not isinstance(module, LoRA):
                    continue
                for suffix, param in module._lora_params(slot_ref):
                    if not module._should_export_parameter(param):
                        continue
                    sharded = bool(getattr(param, "lora_tp_sharded"))
                    shard_domain = getattr(param, "lora_shard_domain")
                    if shard_domain not in ("tp", "expert_tp"):
                        raise RuntimeError(
                            f"invalid LoRA shard domain: {shard_domain!r}"
                        )
                    templates.append(
                        _LoraPublishTemplate(
                            adapter_model_prefix=module.adapter_model_prefix,
                            suffix=suffix,
                            shape=_exported_param_shape(module, param),
                            dtype_name=_dtype_name(param.dtype),
                            num_local_experts=module.num_local_experts,
                            expert_layout=module._expert_layout,
                            is_expert=module.is_expert,
                            shard_domain=shard_domain,
                            sharded=sharded,
                            shard_world_size=(
                                _get_shard_world_size(shard_domain) if sharded else 1
                            ),
                            export_shard_dim=(
                                _exported_shard_dim(param) if sharded else -1
                            ),
                            export_shard_strategy=(
                                getattr(param, "lora_tp_shard_strategy", "uniform")
                                if sharded
                                else None
                            ),
                            component_sizes=tuple(
                                int(size)
                                for size in getattr(
                                    param,
                                    "lora_tp_component_sizes",
                                    (),
                                )
                            ),
                        )
                    )
        return templates

    def _metadata_for_template(
        self,
        template: _LoraPublishTemplate,
        adapter_dtypes: dict[str, torch.dtype],
    ) -> list[LoraShardMeta]:
        shard_ranks = range(template.shard_world_size) if template.sharded else (0,)
        if not template.is_expert:
            tp_ranks = (
                _process_group_ranks(ps.get_tensor_model_parallel_group())
                if _distributed_initialized()
                else (0,)
            )
            owners = [
                (
                    f"{template.adapter_model_prefix}.{template.suffix}",
                    tp_ranks[shard_rank],
                    shard_rank,
                )
                for shard_rank in shard_ranks
            ]
        else:
            ep_world_size = 1
            if _distributed_initialized():
                ep_world_size = ps.get_expert_model_parallel_world_size()
            owners = [
                (
                    f"{template.adapter_model_prefix.format(expert=expert)}.{template.suffix}",
                    self._expert_owner_rank(ep_rank, shard_rank),
                    shard_rank,
                )
                for ep_rank in range(ep_world_size)
                for expert in _template_expert_ids(template, ep_rank)
                if expert is not None
                for shard_rank in shard_ranks
            ]
        return [
            self._make_metadata(
                template,
                key=key,
                owner_rank=owner_rank,
                shard_rank=shard_rank,
                adapter_dtypes=adapter_dtypes,
            )
            for key, owner_rank, shard_rank in owners
        ]

    @staticmethod
    def _make_metadata(
        template: _LoraPublishTemplate,
        *,
        key: str,
        owner_rank: int,
        shard_rank: int,
        adapter_dtypes: dict[str, torch.dtype],
    ) -> LoraShardMeta:
        manifest: dict[str, Any] = {
            "sharded": template.sharded,
            "shard_world_size": template.shard_world_size if template.sharded else 1,
            "shard_rank": shard_rank if template.sharded else 0,
        }
        if template.sharded:
            manifest["export_shard_dim"] = template.export_shard_dim
            manifest["export_shard_strategy"] = (
                template.export_shard_strategy or "uniform"
            )
            if template.component_sizes:
                manifest["component_sizes"] = list(template.component_sizes)
        return LoraShardMeta(
            key=key,
            owner_rank=owner_rank,
            shape=template.shape,
            dtype_name=(
                _dtype_name(adapter_dtypes[key])
                if key in adapter_dtypes
                else template.dtype_name
            ),
            manifest=manifest,
            block=_block_for_key(key),
        )

    @staticmethod
    def _expert_owner_rank(ep_rank: int, shard_rank: int) -> int:
        if not _distributed_initialized():
            return 0
        joint_ranks = _process_group_ranks(
            ps.get_expert_tensor_and_model_parallel_group(check_initialized=False)
        )
        ep_world_size = ps.get_expert_model_parallel_world_size()
        etp_world_size = _get_shard_world_size("expert_tp")
        expected_size = ep_world_size * etp_world_size
        if len(joint_ranks) != expected_size:
            raise RuntimeError(
                "Unexpected expert TP x EP group size: "
                f"got {len(joint_ranks)}, expected {expected_size}"
            )
        if shard_rank >= etp_world_size:
            raise RuntimeError(
                f"Invalid expert tensor shard rank {shard_rank} for world size {etp_world_size}"
            )
        if ep_rank >= ep_world_size:
            raise RuntimeError(
                f"Invalid expert parallel rank {ep_rank} for world size {ep_world_size}"
            )

        ep_group_ranks = _process_group_ranks(ps.get_expert_model_parallel_group())
        etp_group = ps.get_expert_tensor_parallel_group(check_initialized=False)
        etp_group_ranks = _process_group_ranks(etp_group)
        ep_positions = [joint_ranks.index(rank) for rank in ep_group_ranks]
        etp_positions = [joint_ranks.index(rank) for rank in etp_group_ranks]

        if etp_positions == list(range(etp_world_size)):
            return joint_ranks[ep_rank * etp_world_size + shard_rank]
        if ep_positions == list(range(ep_world_size)):
            return joint_ranks[shard_rank * ep_world_size + ep_rank]
        raise RuntimeError(
            "Unsupported expert TP x EP group rank order: "
            f"joint={joint_ranks}, ep_positions={ep_positions}, etp_positions={etp_positions}"
        )


def _exported_param_shape(module: LoRA, param: torch.nn.Parameter) -> tuple[int, ...]:
    return tuple(lora_factor_view(param, 0 if module.is_expert else None).T.shape)


@torch.compiler.disable
def _expert_grouped_lora_forward(
    lora: LoRA,
    x: torch.Tensor,
    tokens_per_expert: list[int] | torch.Tensor,
    out_features: int,
) -> torch.Tensor:
    if (
        x.shape[0] == 0
        and _CURRENT_EXPERT_ADAPTER_PLAN.get() is None
        and not (
            lora.shared_factor is not None and lora.lora_layout.shared_outer_kernel
        )
    ):
        return x.new_zeros((x.shape[0], out_features))
    return lora(x, tokens_per_expert=tokens_per_expert)


def _out_features(module: object) -> int:
    out_features = getattr(module, "out_features", None)
    if not isinstance(out_features, int):
        raise TypeError(f"{type(module).__name__} has no integer out_features")
    return out_features


@torch.compiler.disable
def _expert_grouped_lora_dual_forward(
    module: "MLPExpertsLinearFC1LoRA",
    x: torch.Tensor,
    tokens_per_expert: list[int] | torch.Tensor,
) -> torch.Tensor:
    if _CURRENT_EXPERT_ADAPTER_PLAN.get() is not None:
        return torch.cat(
            [
                module.gate_lora(x, tokens_per_expert),
                module.up_lora(x, tokens_per_expert),
            ],
            dim=-1,
        )
    counts = tokens_per_expert
    if isinstance(counts, list):
        counts = torch.tensor(counts, dtype=torch.int64, device="cpu")
    if (
        module.gate_lora.shared_factor is not None
        and module.gate_lora.lora_layout.shared_outer_kernel
    ):
        # Pass each stored leaf directly. Expanding then slicing creates an
        # E-sized SliceBackward temporary even when the view has stride zero.
        return torch.cat(
            [
                module.gate_lora(x, tokens_per_expert=counts),
                module.up_lora(x, tokens_per_expert=counts),
            ],
            dim=-1,
        )
    if x.shape[0] == 0:
        return x.new_zeros((x.shape[0], module.out_features))
    gate = module.gate_lora.active_lora_tensors()
    up = module.up_lora.active_lora_tensors()
    if gate is None or up is None:
        return torch.cat(
            [
                module.gate_lora(x, tokens_per_expert=counts),
                module.up_lora(x, tokens_per_expert=counts),
            ],
            dim=-1,
        )
    gate_a_t, gate_b_t, gate_scale = gate
    up_a_t, up_b_t, up_scale = up
    return quack_grouped_lora_dual(
        x,
        gate_a_t,
        gate_b_t,
        up_a_t,
        up_b_t,
        counts,
        scale_gate=gate_scale,
        scale_up=up_scale,
    )


def _parallel_lora(
    *,
    adapter_model_prefix: str,
    linear: Any,
    out_features: int,
    rank: int,
    alpha: float,
    layout: Literal["column", "row"],
    shard_domain: ShardDomain = "tp",
    grad_sync_domain: GradSyncDomain = TP_DEFAULT_GRAD_SYNC_DOMAIN,
    allreduce: bool = True,
    num_local_experts: int = 1,
    lora_cls: type[LoRA] = LoRA,
    lora_layout: LoraLayout | None = None,
) -> LoRA:
    weight = getattr(linear, "weight0", None)
    if weight is None:
        weight = getattr(linear, "weight", None)
    assert isinstance(weight, torch.Tensor)
    row_layout = layout == "row"
    a_parallel_spec = LoRAParallelSpec(
        shard_domain=shard_domain,
        sharded=row_layout,
        shard_dim=-2 if row_layout else None,
        grad_sync_domain=grad_sync_domain,
        grad_sync_op=GRAD_SYNC_OP_NONE if row_layout else GRAD_SYNC_OP_SUM,
    )
    b_parallel_spec = replace(
        a_parallel_spec,
        sharded=not row_layout,
        shard_dim=None if row_layout else -1,
        grad_sync_domain=grad_sync_domain,
        grad_sync_op=GRAD_SYNC_OP_SUM if row_layout else GRAD_SYNC_OP_NONE,
    )
    weight_dtype = getattr(linear, "compute_dtype", None) or weight.dtype
    return lora_cls(
        adapter_model_prefix=adapter_model_prefix,
        in_features=getattr(linear, "in_features", None) or linear.input_size,
        out_features=out_features,
        rank=rank,
        alpha=alpha,
        dtype=weight_dtype,
        device=weight.device,
        num_local_experts=num_local_experts,
        **({"lora_layout": lora_layout} if lora_layout is not None else {}),
        a_parallel_spec=a_parallel_spec,
        b_parallel_spec=b_parallel_spec,
        allreduce=allreduce,
    )


def _parallel_lora_pair(
    *,
    adapter_model_prefix: str,
    linear: Any,
    out_features: int,
    rank: int,
    alpha: float,
    layout: Literal["column", "row"],
    suffixes: tuple[str, str],
    num_local_experts: int = 1,
    lora_cls: type[LoRA] = LoRA,
    lora_layout: LoraLayout | None = None,
) -> tuple[LoRA, LoRA]:
    expert_parallel = "{expert}" in adapter_model_prefix
    return cast(
        tuple[LoRA, LoRA],
        tuple(
            _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.{suffix}",
                linear=linear,
                out_features=out_features,
                rank=rank,
                alpha=alpha,
                layout=layout,
                shard_domain="expert_tp" if expert_parallel else "tp",
                grad_sync_domain=(
                    EXPERT_TP_GRAD_SYNC_DOMAIN
                    if expert_parallel
                    else TP_DEFAULT_GRAD_SYNC_DOMAIN
                ),
                allreduce=not expert_parallel,
                num_local_experts=num_local_experts,
                lora_layout=lora_layout,
                lora_cls=lora_cls,
            )
            for suffix in suffixes
        ),
    )


class SelfAttentionLinearProjLoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_proj: TERowParallelLinear,
        rank: int,
        alpha: float,
        provider: GPTModelProvider,
        reduce_output: bool = True,
        lora_cls: type[LoRA] = LoRA,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.linear_proj = linear_proj
        self.reduce_output = reduce_output
        self.lora = _parallel_lora(
            adapter_model_prefix=adapter_model_prefix,
            linear=linear_proj,
            out_features=linear_proj.out_features,
            rank=rank,
            alpha=alpha,
            layout="row",
            lora_cls=lora_cls,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        base_output, bias_output = self.linear_proj(x)
        assert isinstance(base_output, torch.Tensor)
        assert isinstance(bias_output, (torch.Tensor, type(None)))

        lora_output = self.lora(x)
        if self.reduce_output and self.provider.tensor_model_parallel_size > 1:
            if getattr(
                self.linear_proj, "sequence_parallel", self.provider.sequence_parallel
            ):
                lora_output = reduce_scatter_to_sequence_parallel_region(lora_output)
            else:
                lora_output = reduce_from_tensor_model_parallel_region(lora_output)
        return base_output + lora_output, bias_output


class RowParallelLinearLoRA(SelfAttentionLinearProjLoRA):
    """Generic row-parallel projection LoRA wrapper."""


def _install_replicated_qkv_all_gather_compile_boundary() -> None:
    from megatron.core.transformer import attention

    # Torch 2.11 compiled autograd drops LoRA parameter edges through this gather.
    gather = attention.all_gather_last_dim_from_tensor_parallel_region
    if getattr(gather, "_art_replicated_qkv_compile_boundary", False):
        return
    gather = _compile_disabled_collective(gather)
    setattr(gather, "_art_replicated_qkv_compile_boundary", True)
    attention.all_gather_last_dim_from_tensor_parallel_region = gather


class SelfAttentionLinearQKVLoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_qkv: TELayerNormColumnParallelLinear,
        rank: int,
        alpha: float,
        provider: GPTModelProvider,
        target_modules: set[str],
    ) -> None:
        super().__init__()
        self.provider = provider
        linear_qkv.return_layernorm_output = True
        linear_qkv.return_layernorm_output_gathered = False
        self.linear_qkv = linear_qkv
        assert self.provider.kv_channels is not None
        assert self.provider.num_query_groups is not None
        assert self.provider.num_attention_heads is not None
        if self.provider.num_attention_heads % self.provider.num_query_groups != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_query_groups for QKV LoRA"
            )
        weight = linear_qkv.weight
        assert isinstance(weight, torch.Tensor)
        total_out_features_per_rank = int(weight.shape[0])
        kv_out_features = self.provider.kv_channels * self.provider.num_query_groups
        tp_world_size = ps.get_tensor_model_parallel_world_size()
        q_out_features = self.provider.kv_channels * self.provider.num_attention_heads
        self.attention_output_gate = bool(
            getattr(self.provider, "attention_output_gate", False)
        )
        gate_multiplier = 2 if self.attention_output_gate else 1
        self.replicated_qkv = self.provider.num_query_groups < tp_world_size
        if self.replicated_qkv:
            # Megatron forms global packed QKV, then gives each TP rank one slice.
            _install_replicated_qkv_all_gather_compile_boundary()
            q_and_gate_out_features_per_rank = q_out_features * gate_multiplier
            kv_out_features_per_rank = kv_out_features
            packed_width = q_and_gate_out_features_per_rank + 2 * kv_out_features
            if packed_width != total_out_features_per_rank * tp_world_size:
                raise ValueError(
                    "Unexpected replicated-KV QKV packing: "
                    f"global width {packed_width}, local width "
                    f"{total_out_features_per_rank}, TP {tp_world_size}"
                )
            self.num_query_groups_per_partition = self.provider.num_query_groups
        else:
            assert kv_out_features % tp_world_size == 0, (
                "kv_out_features must be divisible by tensor parallel size"
            )
            assert q_out_features % tp_world_size == 0, (
                "q_out_features must be divisible by tensor parallel size"
            )
            q_out_features_per_rank = q_out_features // tp_world_size
            kv_out_features_per_rank = kv_out_features // tp_world_size
            q_and_gate_out_features_per_rank = total_out_features_per_rank - (
                2 * kv_out_features_per_rank
            )
            expected_q_out_features_per_rank = q_out_features_per_rank * gate_multiplier
            assert (
                q_and_gate_out_features_per_rank == expected_q_out_features_per_rank
            ), "Unexpected per-rank QKV packing for this attention layout"
            self.num_query_groups_per_partition = (
                self.provider.num_query_groups // tp_world_size
            )
        self.tp_rank = ps.get_tensor_model_parallel_rank()
        self.q_and_gate_out_features_per_rank = q_and_gate_out_features_per_rank
        self.kv_out_features_per_rank = kv_out_features_per_rank
        self.num_attention_heads_per_group = (
            self.provider.num_attention_heads // self.provider.num_query_groups
        )
        self.hidden_size_per_attention_head = self.provider.kv_channels
        self.q_proj_lora = (
            self._build_qkv_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.q_proj",
                linear_qkv=linear_qkv,
                rank=rank,
                alpha=alpha,
                out_features=q_and_gate_out_features_per_rank,
                replicated=self.replicated_qkv,
            )
            if _targets_include(target_modules, "q_proj")
            else None
        )
        self.k_proj_lora = (
            self._build_qkv_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.k_proj",
                linear_qkv=linear_qkv,
                rank=rank,
                alpha=alpha,
                out_features=kv_out_features_per_rank,
                replicated=self.replicated_qkv,
            )
            if _targets_include(target_modules, "k_proj")
            else None
        )
        self.v_proj_lora = (
            self._build_qkv_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.v_proj",
                linear_qkv=linear_qkv,
                rank=rank,
                alpha=alpha,
                out_features=kv_out_features_per_rank,
                replicated=self.replicated_qkv,
            )
            if _targets_include(target_modules, "v_proj")
            else None
        )

    @staticmethod
    def _build_qkv_lora(
        *,
        adapter_model_prefix: str,
        linear_qkv: TELayerNormColumnParallelLinear,
        rank: int,
        alpha: float,
        out_features: int,
        replicated: bool,
    ) -> LoRA:
        assert isinstance(linear_qkv.weight, torch.Tensor)
        if replicated:
            parallel_spec = LoRAParallelSpec(grad_sync_op=GRAD_SYNC_OP_SUM)
            return LoRA(
                adapter_model_prefix=adapter_model_prefix,
                in_features=linear_qkv.in_features,
                out_features=out_features,
                rank=rank,
                alpha=alpha,
                dtype=linear_qkv.weight.dtype,
                device=linear_qkv.weight.device,
                a_parallel_spec=parallel_spec,
                b_parallel_spec=parallel_spec,
                allreduce=True,
            )
        a_parallel_spec = LoRAParallelSpec(
            shard_domain="tp",
            sharded=False,
            shard_dim=None,
            grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
            grad_sync_op=GRAD_SYNC_OP_SUM,  # sum replicated TP contributions
        )
        b_parallel_spec = replace(
            a_parallel_spec,
            sharded=True,
            shard_dim=-1,
            grad_sync_op=GRAD_SYNC_OP_NONE,  # only need DP-type reductions
        )
        return LoRA(
            adapter_model_prefix=adapter_model_prefix,
            in_features=linear_qkv.in_features,
            out_features=out_features,
            rank=rank,
            alpha=alpha,
            dtype=linear_qkv.weight.dtype,
            device=linear_qkv.weight.device,
            a_parallel_spec=a_parallel_spec,
            b_parallel_spec=b_parallel_spec,
            # Non-expert LoRA params use Megatron's dense DP/CP gradient buckets.
            allreduce=True,
        )

    def _qkv_lora_output(
        self,
        lora: LoRA | None,
        layernorm_output: torch.Tensor,
        out_features: int,
    ) -> torch.Tensor:
        if lora is not None:
            return lora(layernorm_output)
        return layernorm_output.new_zeros(
            (*layernorm_output.shape[:-1], out_features),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        (
            linear_output_and_layernorm_output,
            bias,
        ) = self.linear_qkv(x)
        linear_output, layernorm_output = linear_output_and_layernorm_output
        assert isinstance(linear_output, torch.Tensor)
        assert isinstance(layernorm_output, torch.Tensor)
        assert isinstance(bias, (torch.Tensor, type(None)))
        layernorm_output = _column_parallel_lora_input(
            layernorm_output, self.linear_qkv, returned_norm=True
        )

        query_and_gate = self._qkv_lora_output(
            self.q_proj_lora,
            layernorm_output,
            self.q_and_gate_out_features_per_rank,
        )
        key = self._qkv_lora_output(
            self.k_proj_lora,
            layernorm_output,
            self.kv_out_features_per_rank,
        )
        value = self._qkv_lora_output(
            self.v_proj_lora,
            layernorm_output,
            self.kv_out_features_per_rank,
        )
        query_and_gate_5d = query_and_gate.reshape(
            *query_and_gate.shape[:-1],
            self.num_query_groups_per_partition,
            self.num_attention_heads_per_group
            * (2 if self.attention_output_gate else 1),
            self.hidden_size_per_attention_head,
        )
        key_5d = key.reshape(
            *key.shape[:-1],
            self.num_query_groups_per_partition,
            1,
            self.hidden_size_per_attention_head,
        )
        value_5d = value.reshape(
            *value.shape[:-1],
            self.num_query_groups_per_partition,
            1,
            self.hidden_size_per_attention_head,
        )
        adapter_output = torch.cat(
            [query_and_gate_5d, key_5d, value_5d], dim=-2
        ).flatten(-3)
        if self.replicated_qkv:
            local_width = linear_output.shape[-1]
            adapter_output = adapter_output.narrow(
                -1, self.tp_rank * local_width, local_width
            )

        return linear_output + adapter_output, bias


class GatedDeltaNetInProjLoRA(torch.nn.Module):
    q_lora: LoRA
    k_lora: LoRA
    v_lora: LoRA

    def __init__(
        self,
        adapter_model_prefix: str,
        in_proj: TELayerNormColumnParallelLinear,
        gated_delta_net: GatedDeltaNet,
        rank: int,
        alpha: float,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        in_proj.return_layernorm_output = True
        in_proj.return_layernorm_output_gathered = False
        self.in_proj = in_proj
        self.num_value_heads_per_partition = (
            gated_delta_net.num_value_heads // ps.get_tensor_model_parallel_world_size()
        )
        qkv_out_features_per_partition = (
            gated_delta_net.qk_dim * 2 + gated_delta_net.v_dim
        ) // ps.get_tensor_model_parallel_world_size()
        z_out_features_per_partition = (
            gated_delta_net.v_dim // ps.get_tensor_model_parallel_world_size()
        )
        self.split_qkv = (
            lora_layout or LoraLayout()
        ).qwen_parameterization == "tinker_v1"
        if self.split_qkv:
            tp = ps.get_tensor_model_parallel_world_size()
            for name, width in (
                ("q", gated_delta_net.qk_dim),
                ("k", gated_delta_net.qk_dim),
                ("v", gated_delta_net.v_dim),
            ):
                setattr(
                    self,
                    name + "_lora",
                    _parallel_lora(
                        adapter_model_prefix=f"{adapter_model_prefix}.in_proj_{name}",
                        linear=in_proj,
                        out_features=width // tp,
                        rank=rank,
                        alpha=alpha,
                        layout="column",
                        lora_layout=lora_layout,
                    ),
                )
        else:
            self.qkv_lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.in_proj_qkv",
                linear=in_proj,
                out_features=qkv_out_features_per_partition,
                rank=rank,
                alpha=alpha,
                layout="column",
                lora_layout=lora_layout,
            )
            _set_lora_shard_strategy_metadata(
                self.qkv_lora.B_T,
                strategy="componentwise",
                component_sizes=(
                    gated_delta_net.qk_dim,
                    gated_delta_net.qk_dim,
                    gated_delta_net.v_dim,
                ),
            )
        self.z_lora = _parallel_lora(
            adapter_model_prefix=f"{adapter_model_prefix}.in_proj_z",
            linear=in_proj,
            out_features=z_out_features_per_partition,
            rank=rank,
            alpha=alpha,
            layout="column",
            lora_layout=lora_layout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        linear_output_and_layernorm_output, bias = self.in_proj(x)
        linear_output, layernorm_output = linear_output_and_layernorm_output
        assert isinstance(linear_output, torch.Tensor)
        assert isinstance(layernorm_output, torch.Tensor)
        assert isinstance(bias, (torch.Tensor, type(None)))
        layernorm_output = _column_parallel_lora_input(
            layernorm_output, self.in_proj, returned_norm=True
        )

        qkv = (
            torch.cat(
                [
                    self.q_lora(layernorm_output),
                    self.k_lora(layernorm_output),
                    self.v_lora(layernorm_output),
                ],
                dim=-1,
            )
            if self.split_qkv
            else self.qkv_lora(layernorm_output)
        )
        z = self.z_lora(layernorm_output)
        beta = qkv.new_zeros(
            qkv.shape[0],
            qkv.shape[1],
            self.num_value_heads_per_partition,
        )
        alpha = beta.clone()
        adapter_output = torch.cat([qkv, z, beta, alpha], dim=-1)
        del qkv, z, beta, alpha
        return linear_output + adapter_output, bias


class ComponentwiseColumnParallelLinearLoRA(torch.nn.Module):
    """LoRA for a column projection whose output packs sharded components."""

    def __init__(
        self,
        adapter_model_prefix: str,
        in_proj: TEColumnParallelLinear | TELayerNormColumnParallelLinear,
        component_sizes: Sequence[int],
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        components = tuple(map(int, component_sizes))
        tp_size = int(getattr(in_proj, "tp_size", _get_shard_world_size("tp")))
        if not components or any(size <= 0 or size % tp_size for size in components):
            raise ValueError(
                f"Component sizes {components} must be positive and TP{tp_size}-divisible"
            )
        local_components = tuple(size // tp_size for size in components)
        weight = getattr(in_proj, "weight", None)
        if not isinstance(weight, torch.Tensor) or sum(local_components) != int(
            weight.shape[0]
        ):
            raise ValueError(
                f"Component sizes {components} do not match {type(in_proj).__name__}"
            )
        partition_sizes = getattr(weight, "partition_sizes", None)
        if partition_sizes is not None and tuple(partition_sizes) != local_components:
            raise ValueError(
                f"Projection partitions {tuple(partition_sizes)} do not match "
                f"component layout {local_components}"
            )
        if isinstance(in_proj, TELayerNormColumnParallelLinear):
            in_proj.return_layernorm_output = True
            in_proj.return_layernorm_output_gathered = False
        self.in_proj = in_proj
        self.lora = _parallel_lora(
            adapter_model_prefix=adapter_model_prefix,
            linear=in_proj,
            out_features=sum(local_components),
            rank=rank,
            alpha=alpha,
            layout="column",
        )
        _set_lora_shard_strategy_metadata(
            self.lora.B_T,
            strategy="componentwise",
            component_sizes=components,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        base_output, bias = self.in_proj(x)
        if isinstance(base_output, tuple):
            base, lora_input = base_output
            lora_input = _column_parallel_lora_input(
                lora_input, self.in_proj, returned_norm=True
            )
        else:
            base = base_output
            lora_input = _column_parallel_lora_input(x, self.in_proj)
        adapter = self.lora(lora_input)
        if adapter.shape != base.shape:
            raise RuntimeError(
                f"{self.lora.adapter_model_prefix}: LoRA output {tuple(adapter.shape)} "
                f"does not match base output {tuple(base.shape)}"
            )
        return base + adapter, bias


class MLPExpertsLinearFC1LoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_fc1: TEColumnParallelGroupedLinear,
        rank: int,
        alpha: float,
        num_local_experts: int,
        fused_gate_up: bool = False,
        non_gated: bool = False,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        if fused_gate_up and non_gated:
            raise ValueError("fused_gate_up and non_gated are mutually exclusive")
        self.linear_fc1 = linear_fc1
        self.out_features = _out_features(linear_fc1)
        self.fused_gate_up = bool(fused_gate_up)
        self.non_gated = bool(non_gated)
        if self.non_gated:
            self.up_lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.{{expert}}.up_proj",
                linear=linear_fc1,
                out_features=self.out_features,
                rank=rank,
                alpha=alpha,
                layout="column",
                shard_domain="expert_tp",
                grad_sync_domain=EXPERT_TP_GRAD_SYNC_DOMAIN,
                allreduce=False,
                num_local_experts=num_local_experts,
                lora_layout=lora_layout,
            )
        elif self.fused_gate_up:
            self.lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.{{expert}}.gate_up_proj",
                linear=linear_fc1,
                out_features=self.out_features,
                rank=rank,
                alpha=alpha,
                layout="column",
                shard_domain="expert_tp",
                grad_sync_domain=EXPERT_TP_GRAD_SYNC_DOMAIN,
                allreduce=False,
                num_local_experts=num_local_experts,
                lora_layout=lora_layout,
            )
            gate_out_features = self.out_features // 2
            expert_tp_world_size = _get_shard_world_size("expert_tp")
            _set_lora_shard_strategy_metadata(
                self.lora.B_T,
                strategy="componentwise",
                component_sizes=(
                    gate_out_features * expert_tp_world_size,
                    gate_out_features * expert_tp_world_size,
                ),
            )
        else:
            self.gate_lora, self.up_lora = _parallel_lora_pair(
                adapter_model_prefix=f"{adapter_model_prefix}.{{expert}}",
                linear=linear_fc1,
                out_features=self.out_features // 2,
                rank=rank,
                alpha=alpha,
                layout="column",
                suffixes=("gate_proj", "up_proj"),
                num_local_experts=num_local_experts,
                lora_layout=lora_layout,
            )

    def forward(
        self, x: torch.Tensor, tokens_per_expert: list[int] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        base_out, bias_out = cast(
            Callable[
                [torch.Tensor, list[int] | torch.Tensor],
                tuple[torch.Tensor, torch.Tensor | None],
            ],
            self.linear_fc1,
        )(x, tokens_per_expert)
        adapter_out = (
            _expert_grouped_lora_forward(
                self.up_lora if self.non_gated else self.lora,
                x,
                tokens_per_expert,
                self.out_features,
            )
            if self.non_gated or self.fused_gate_up
            else _expert_grouped_lora_dual_forward(self, x, tokens_per_expert)
        )
        return base_out + adapter_out, bias_out


class MLPExpertsLinearFC2LoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_fc2: TERowParallelGroupedLinear,
        rank: int,
        alpha: float,
        num_local_experts: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        self.linear_fc2 = linear_fc2
        self.out_features = _out_features(linear_fc2)
        self.lora = _parallel_lora(
            adapter_model_prefix=f"{adapter_model_prefix}.{{expert}}.down_proj",
            linear=linear_fc2,
            out_features=self.out_features,
            rank=rank,
            alpha=alpha,
            layout="row",
            shard_domain="expert_tp",
            grad_sync_domain=EXPERT_TP_GRAD_SYNC_DOMAIN,
            allreduce=False,
            num_local_experts=num_local_experts,
            lora_layout=lora_layout,
        )

    def forward(
        self, x: torch.Tensor, tokens_per_expert: list[int] | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        base_out, bias_out = cast(
            Callable[
                [torch.Tensor, list[int] | torch.Tensor],
                tuple[torch.Tensor, torch.Tensor | None],
            ],
            self.linear_fc2,
        )(x, tokens_per_expert)
        adapter_out = _expert_grouped_lora_forward(
            self.lora,
            x,
            tokens_per_expert,
            self.out_features,
        )
        # the reason there is no TP comm here is because the MoE token routing handles
        # expert TP comm externally
        return base_out + adapter_out, bias_out


class SharedExpertsLinearFC1LoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_fc1: TEColumnParallelLinear | TELayerNormColumnParallelLinear,
        rank: int,
        alpha: float,
        lora_cls: type[LoRA] = LoRA,
        non_gated: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(linear_fc1, TELayerNormColumnParallelLinear):
            linear_fc1.return_layernorm_output = True
            linear_fc1.return_layernorm_output_gathered = False
        self.linear_fc1 = linear_fc1
        self.out_features = int(cast(torch.Tensor, linear_fc1.weight).shape[0])
        self.non_gated = bool(non_gated)
        if self.non_gated:
            self.up_lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.up_proj",
                linear=linear_fc1,
                out_features=self.out_features,
                rank=rank,
                alpha=alpha,
                layout="column",
                lora_cls=lora_cls,
            )
        else:
            self.gate_lora, self.up_lora = _parallel_lora_pair(
                adapter_model_prefix=adapter_model_prefix,
                linear=linear_fc1,
                out_features=linear_fc1.out_features // 2,
                rank=rank,
                alpha=alpha,
                layout="column",
                suffixes=("gate_proj", "up_proj"),
                lora_cls=lora_cls,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if int(x.numel()) == 0:
            weight = getattr(self.linear_fc1, "weight", None)
            out_dtype = weight.dtype if isinstance(weight, torch.Tensor) else x.dtype
            zero = x.sum().to(dtype=out_dtype) * 0.0
            if isinstance(weight, torch.Tensor):
                zero = zero + weight.to(dtype=out_dtype).sum() * 0.0
            ln_weight = getattr(self.linear_fc1, "layer_norm_weight", None)
            if isinstance(ln_weight, torch.Tensor):
                zero = zero + ln_weight.to(dtype=out_dtype).sum() * 0.0
            loras = (
                (self.up_lora,) if self.non_gated else (self.gate_lora, self.up_lora)
            )
            lora_x = x.to(dtype=out_dtype)
            for lora in loras:
                if _CURRENT_LORA_SEGMENTS.get() is not None:
                    zero = zero + lora(lora_x).to(dtype=out_dtype).sum() * 0.0
                else:
                    zero = zero + lora.A_T.to(dtype=out_dtype).sum() * 0.0
                    zero = zero + lora.B_T.to(dtype=out_dtype).sum() * 0.0
            return zero.expand(*x.shape[:-1], self.out_features).clone(), None
        base_output, bias_out = self.linear_fc1(x)
        if isinstance(base_output, tuple):
            base_out, lora_input = base_output
            lora_input = _column_parallel_lora_input(
                lora_input, self.linear_fc1, returned_norm=True
            )
        else:
            base_out = base_output
            lora_input = _column_parallel_lora_input(x, self.linear_fc1)
        adapter_out = (
            self.up_lora(lora_input)
            if self.non_gated
            else torch.cat(
                [self.gate_lora(lora_input), self.up_lora(lora_input)], dim=-1
            )
        )
        if adapter_out.shape != base_out.shape:
            adapter_model_prefix = self.up_lora.adapter_model_prefix.rsplit(".", 1)[0]
            raise RuntimeError(
                f"{adapter_model_prefix}: LoRA adapter output shape "
                f"{tuple(adapter_out.shape)} does not match base output shape "
                f"{tuple(base_out.shape)}"
            )
        return base_out + adapter_out, bias_out


class SharedExpertsLinearFC2LoRA(torch.nn.Module):
    def __init__(
        self,
        adapter_model_prefix: str,
        linear_fc2: TERowParallelLinear,
        rank: int,
        alpha: float,
        provider: GPTModelProvider,
        lora_cls: type[LoRA] = LoRA,
    ) -> None:
        super().__init__()
        self.row_parallel_lora = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{adapter_model_prefix}.down_proj",
            linear_proj=linear_fc2,
            rank=rank,
            alpha=alpha,
            provider=provider,
            reduce_output=not _linear_disables_tensor_parallel_comm(linear_fc2),
            lora_cls=lora_cls,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.row_parallel_lora(x)


def _unwrap_attr(
    value: Any,
    attr_name: str,
    expected_type: type[Any] | tuple[type[Any], ...],
) -> Any:
    if isinstance(value, expected_type):
        return value
    unwrapped = getattr(value, attr_name)
    assert isinstance(unwrapped, expected_type)
    return unwrapped


def _adapter_model_prefix(module: Any) -> str:
    return f"base_model.model.model.layers.{module.layer_number - 1}"


def _is_language_transformer_layer_name(module_name: str) -> bool:
    while module_name.startswith("module."):
        module_name = module_name.removeprefix("module.")
    return module_name.startswith(("decoder.layers.", "language_model.decoder.layers."))


def _targets_include(target_modules: set[str], *names: str) -> bool:
    return not target_modules or any(name in target_modules for name in names)


def wrap_standard_self_attention(
    self_attention: SelfAttention,
    *,
    adapter_model_prefix: str,
    provider: GPTModelProvider,
    target_modules: set[str],
    rank: int,
    alpha: int,
    projection_namespace: str = "self_attn",
) -> None:
    projection_prefix = f"{adapter_model_prefix}.{projection_namespace}"
    if _targets_include(target_modules, "o_proj"):
        self_attention_linear_proj = _unwrap_attr(
            self_attention.linear_proj,
            "linear_proj",
            TERowParallelLinear,
        )
        self_attention.linear_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{projection_prefix}.o_proj",
            linear_proj=self_attention_linear_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )
    if _targets_include(target_modules, "q_proj", "k_proj", "v_proj"):
        self_attention_linear_qkv = _unwrap_attr(
            self_attention.linear_qkv,
            "linear_qkv",
            TELayerNormColumnParallelLinear,
        )
        linear_qkv_lora = SelfAttentionLinearQKVLoRA(
            adapter_model_prefix=projection_prefix,
            linear_qkv=self_attention_linear_qkv,
            rank=rank,
            alpha=alpha,
            provider=provider,
            target_modules=target_modules,
        )
        setattr(self_attention, "linear_qkv", linear_qkv_lora)


def wrap_mamba_mixer(
    mixer: Any,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    component_sizes: Sequence[int],
    rank: int,
    alpha: int,
) -> None:
    if _targets_include(target_modules, "in_proj"):
        in_proj = _unwrap_attr(
            mixer.in_proj,
            "in_proj",
            (TEColumnParallelLinear, TELayerNormColumnParallelLinear),
        )
        mixer.in_proj = ComponentwiseColumnParallelLinearLoRA(
            adapter_model_prefix=f"{adapter_model_prefix}.in_proj",
            in_proj=in_proj,
            component_sizes=component_sizes,
            rank=rank,
            alpha=alpha,
        )
    if _targets_include(target_modules, "out_proj"):
        out_proj = _unwrap_attr(mixer.out_proj, "linear_proj", TERowParallelLinear)
        mixer.out_proj = RowParallelLinearLoRA(
            adapter_model_prefix=f"{adapter_model_prefix}.out_proj",
            linear_proj=out_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def wrap_gated_delta_net_attention(
    self_attention: GatedDeltaNet,
    *,
    adapter_model_prefix: str,
    provider: GPTModelProvider,
    target_modules: set[str],
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None = None,
) -> None:
    if _targets_include(target_modules, "out_proj"):
        gated_delta_net_out_proj = _unwrap_attr(
            self_attention.out_proj,
            "out_proj",
            TERowParallelLinear,
        )
        self_attention.out_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{adapter_model_prefix}.linear_attn.out_proj",
            linear_proj=gated_delta_net_out_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )
    if _targets_include(
        target_modules,
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_q",
        "in_proj_k",
        "in_proj_v",
    ):
        gated_delta_net_in_proj = _unwrap_attr(
            self_attention.in_proj,
            "in_proj",
            TELayerNormColumnParallelLinear,
        )
        self_attention.in_proj = GatedDeltaNetInProjLoRA(
            adapter_model_prefix=f"{adapter_model_prefix}.linear_attn",
            in_proj=gated_delta_net_in_proj,
            gated_delta_net=self_attention,
            lora_layout=lora_layout,
            rank=rank,
            alpha=alpha,
        )


def wrap_grouped_moe_experts(
    experts: TEGroupedMLP,
    *,
    adapter_model_prefix: str,
    target_modules: set[str],
    rank: int,
    alpha: int,
    fused_gate_up: bool = False,
    non_gated: bool = False,
    module_namespace: str = "mlp.experts",
    lora_layout: LoraLayout | None = None,
) -> None:
    if fused_gate_up and non_gated:
        raise ValueError("fused_gate_up and non_gated are mutually exclusive")
    expert_prefix = f"{adapter_model_prefix}.{module_namespace}"
    expert_loras: list[LoRA] = []
    wrap_fc1 = (
        _targets_include(target_modules, "experts")
        if fused_gate_up
        else _targets_include(
            target_modules,
            *(("experts", "up_proj") if non_gated else ("gate_proj", "up_proj")),
        )
    )
    if wrap_fc1:
        mlp_experts_linear_fc1 = _unwrap_attr(
            experts.linear_fc1,
            "linear_fc1",
            TEColumnParallelGroupedLinear,  # type: ignore
        )
        linear_fc1_lora = MLPExpertsLinearFC1LoRA(
            adapter_model_prefix=expert_prefix,
            linear_fc1=mlp_experts_linear_fc1,
            rank=rank,
            alpha=alpha,
            num_local_experts=experts.num_local_experts,
            lora_layout=lora_layout,
            fused_gate_up=fused_gate_up,
            non_gated=non_gated,
        )
        setattr(experts, "linear_fc1", linear_fc1_lora)
        expert_loras.extend(
            (linear_fc1_lora.up_lora,)
            if non_gated
            else (
                (linear_fc1_lora.lora,)
                if fused_gate_up
                else (linear_fc1_lora.gate_lora, linear_fc1_lora.up_lora)
            )
        )
    wrap_fc2 = (
        wrap_fc1
        if fused_gate_up
        else _targets_include(
            target_modules,
            *(("experts", "down_proj") if non_gated else ("down_proj",)),
        )
    )
    if wrap_fc2:
        linear_fc2 = _unwrap_attr(
            experts.linear_fc2,
            "linear_fc2",
            TERowParallelGroupedLinear,  # type: ignore
        )
        linear_fc2_lora = MLPExpertsLinearFC2LoRA(
            adapter_model_prefix=expert_prefix,
            linear_fc2=linear_fc2,
            rank=rank,
            alpha=alpha,
            num_local_experts=experts.num_local_experts,
            lora_layout=lora_layout,
        )
        setattr(experts, "linear_fc2", linear_fc2_lora)
        expert_loras.append(linear_fc2_lora.lora)
    _bind_expert_lora_layout(experts, *expert_loras)


def wrap_split_mlp_lora(
    mlp: Any,
    *,
    adapter_model_prefix: str,
    provider: GPTModelProvider,
    target_modules: set[str],
    rank: int,
    alpha: int,
    lora_cls: type[LoRA] = LoRA,
    non_gated: bool = False,
) -> None:
    if _targets_include(
        target_modules, *(("up_proj",) if non_gated else ("gate_proj", "up_proj"))
    ):
        linear_fc1 = _unwrap_attr(
            mlp.linear_fc1,
            "linear_fc1",
            (TEColumnParallelLinear, TELayerNormColumnParallelLinear),
        )
        mlp.linear_fc1 = SharedExpertsLinearFC1LoRA(
            adapter_model_prefix=adapter_model_prefix,
            linear_fc1=linear_fc1,
            rank=rank,
            alpha=alpha,
            lora_cls=lora_cls,
            non_gated=non_gated,
        )
    if _targets_include(target_modules, "down_proj"):
        linear_fc2 = _unwrap_attr(
            mlp.linear_fc2,
            "linear_fc2",
            TERowParallelLinear,
        )
        mlp.linear_fc2 = SharedExpertsLinearFC2LoRA(
            adapter_model_prefix=adapter_model_prefix,
            linear_fc2=linear_fc2,
            rank=rank,
            alpha=alpha,
            provider=provider,
            lora_cls=lora_cls,
        )


def wrap_grouped_moe_experts_3d(
    experts: TEGroupedMLP,
    *,
    adapter_model_prefix: str,
    target_modules: set[str],
    rank: int,
    alpha: int,
) -> None:
    wrap_grouped_moe_experts(
        experts,
        adapter_model_prefix=adapter_model_prefix,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        fused_gate_up=True,
    )


def wrap_dense_mlp(
    mlp: Any,
    *,
    adapter_model_prefix: str,
    provider: GPTModelProvider,
    target_modules: set[str],
    rank: int,
    alpha: int,
    lora_cls: type[LoRA] = LoRA,
) -> None:
    wrap_split_mlp_lora(
        mlp,
        adapter_model_prefix=f"{adapter_model_prefix}.mlp",
        provider=provider,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        lora_cls=lora_cls,
    )


def wrap_shared_experts_mlp(
    shared_experts: Any,
    *,
    adapter_model_prefix: str,
    provider: GPTModelProvider,
    target_modules: set[str],
    rank: int,
    alpha: int,
    lora_cls: type[LoRA] = LoRA,
    non_gated: bool = False,
    module_namespace: str = "mlp.shared_experts",
) -> None:
    wrap_split_mlp_lora(
        shared_experts,
        adapter_model_prefix=f"{adapter_model_prefix}.{module_namespace}",
        provider=provider,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        lora_cls=lora_cls,
        non_gated=non_gated,
    )


class ReplicatedLinearLoRA(torch.nn.Module):
    """LoRA wrapper for TP-replicated (``parallel_mode='duplicated'``) linear layers.

    Used for Megatron-Core LatentMoE ``fc1_latent_proj`` and ``fc2_latent_proj``
    projections, which run identically on each TP rank's local tokens (``S/TP``
    under sequence parallelism, or full ``S`` without SP).
    """

    def __init__(
        self,
        adapter_model_prefix: str,
        linear: torch.nn.Module,
        *,
        inner_attr: str,
        rank: int,
        alpha: float,
        sequence_parallel: bool = False,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        self._inner_attr = inner_attr
        setattr(self, inner_attr, linear)
        weight = cast(torch.Tensor, getattr(linear, "weight"))
        tp_size = _get_shard_world_size("tp")
        grad_sync_op: GradSyncOp = (
            GRAD_SYNC_OP_SUM
            if (tp_size > 1 and sequence_parallel)
            else GRAD_SYNC_OP_NONE
        )
        parallel = LoRAParallelSpec(
            shard_domain="tp",
            sharded=False,
            shard_dim=None,
            grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
            grad_sync_op=grad_sync_op,
        )
        self.lora = LoRA(
            adapter_model_prefix=adapter_model_prefix,
            in_features=int(weight.shape[1]),
            out_features=int(weight.shape[0]),
            rank=rank,
            alpha=alpha,
            dtype=weight.dtype,
            device=weight.device,
            a_parallel_spec=parallel,
            b_parallel_spec=parallel,
            allreduce=True,
            lora_layout=lora_layout,
        )

    @property
    def inner_linear(self) -> torch.nn.Module:
        return cast(torch.nn.Module, getattr(self, self._inner_attr))

    def forward(self, x: torch.Tensor) -> Any:
        out = self.inner_linear(x)
        delta = self.lora(x)
        if isinstance(out, tuple):
            return out[0] + delta.to(dtype=out[0].dtype), *out[1:]
        return out + delta.to(dtype=out.dtype)

    def backward_dw(self) -> None:
        fn = getattr(self.inner_linear, "backward_dw", None)
        if callable(fn):
            fn()


def wrap_latent_moe_projections(
    mlp: Any,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int,
    module_namespace: str = "mixer",
    lora_layout: LoraLayout | None = None,
) -> None:
    """Wrap LatentMoE ``fc1_latent_proj`` / ``fc2_latent_proj`` when targeted."""
    sequence_parallel = bool(getattr(provider, "sequence_parallel", False))
    for attr in ("fc1_latent_proj", "fc2_latent_proj"):
        if not _targets_include(target_modules, attr):
            continue
        linear = getattr(mlp, attr, None)
        if linear is None:
            continue
        if isinstance(linear, ReplicatedLinearLoRA):
            linear = linear.inner_linear
        setattr(
            mlp,
            attr,
            ReplicatedLinearLoRA(
                adapter_model_prefix=f"{adapter_model_prefix}.{module_namespace}.{attr}",
                linear=linear,
                inner_attr=attr,
                rank=rank,
                alpha=alpha,
                sequence_parallel=sequence_parallel,
                lora_layout=lora_layout,
            ),
        )


def build_lm_head_lora(
    output_layer: Any,
    *,
    adapter_model_prefix: str = "base_model.model.lm_head",
    rank: int,
    alpha: float,
    lora_layout: LoraLayout | None = None,
) -> LoRA | None:
    """Build a TP-aware ``LoRA`` adapter for a Megatron ``output_layer`` (unembedding)."""
    from megatron.core.utils import get_pg_size

    weight = getattr(output_layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return None
    tp_group = getattr(output_layer, "tp_group", None)
    tp_size = get_pg_size(tp_group) if tp_group is not None else 1
    a_spec = LoRAParallelSpec(
        shard_domain="tp",
        sharded=False,
        shard_dim=None,
        grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
        grad_sync_op=GRAD_SYNC_OP_SUM if tp_size > 1 else GRAD_SYNC_OP_NONE,
    )
    b_spec = LoRAParallelSpec(
        shard_domain="tp",
        sharded=tp_size > 1,
        shard_dim=-1 if tp_size > 1 else None,
        grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
        grad_sync_op=GRAD_SYNC_OP_NONE,
    )
    return LoRA(
        adapter_model_prefix=adapter_model_prefix,
        in_features=int(weight.shape[1]),
        out_features=int(weight.shape[0]),
        rank=rank,
        alpha=alpha,
        dtype=weight.dtype,
        device=weight.device,
        a_parallel_spec=a_spec,
        b_parallel_spec=b_spec,
        allreduce=True,
        lora_layout=lora_layout,
    )


def apply_lora_adapters(
    model: Sequence[torch.nn.Module],
    provider: GPTModelProvider,
    *,
    lora_layout: LoraLayout | None = None,
) -> list[torch.nn.Module]:
    provider = cast(Any, provider)
    handler = provider._art_model_support_handler
    spec = provider._art_model_support_spec
    target_modules = _configured_lora_target_modules(provider, spec)
    rank = _configured_lora_rank(provider, handler)
    default_layout = handler.default_lora_layout()
    layout = lora_layout or default_layout
    if layout != default_layout and not handler.supports_lora_layout:
        raise ValueError(f"LoRA layout {layout} is unsupported by {handler.key}")
    layout_kwargs = {"lora_layout": layout} if handler.supports_lora_layout else {}
    handler.apply_lora_adapters(
        model,
        provider,
        target_modules=target_modules,
        rank=rank,
        alpha=LORA_ALPHA,
        **layout_kwargs,
    )
    for chunk in model:
        for module in chunk.modules():
            if isinstance(module, LoRA):
                module.lora_layout = layout
    return list(model)


def load_lora_slot_into_model(
    model: Sequence[torch.nn.Module],
    ref: LoRASlotRef,
    adapter_model: dict[str, torch.Tensor],
    *,
    alpha: float = LORA_ALPHA,
    requires_grad: bool,
) -> int:
    loaded = 0
    for chunk in model:
        for module in chunk.modules():
            if isinstance(module, LoRA) and module.load_lora_slot(
                ref,
                adapter_model,
                alpha=alpha,
                requires_grad=requires_grad,
            ):
                loaded += 1
    if loaded == 0 and ref.name is not None:
        raise RuntimeError(f"LoRA slot {ref.kind}:{ref.name} loaded no adapter sites")
    return loaded


def iter_lora_slot_parameters(
    model: Sequence[torch.nn.Module],
    ref: LoRASlotRef,
) -> Iterator[torch.nn.Parameter]:
    seen: set[int] = set()
    for chunk in model:
        for module in chunk.modules():
            if not isinstance(module, LoRA):
                continue
            for param in module.lora_slot_params(ref):
                param_id = id(param)
                if param_id in seen:
                    continue
                seen.add(param_id)
                yield param
