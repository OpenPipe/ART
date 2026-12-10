from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import contextlib
import copy
from dataclasses import replace
import fnmatch
import re
from typing import Any, cast

from megatron.bridge.models.common.unimodal import to_empty_if_meta_device
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    ColumnParallelMapping,
    MegatronParamMapping,
    ReplicatedMapping,
    extract_expert_number_from_param,
    get_module_and_param_from_name,
)
from megatron.bridge.models.conversion.utils import unwrap_model
from megatron.bridge.models.model_provider import ModelProviderMixin
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import Float16Module, MegatronModule
from megatron.core.utils import get_model_config
import torch

from art.megatron.expert_parallel import (
    ExpertParallelLayout,
    get_expert_parallel_layout,
)
from art.megatron.model_support.spec import HfWeightSource, ModelSupportHandler

_Fp32PreservedTensor = tuple[torch.nn.Module, str, torch.Tensor, bool]


class ExpertTensorSlice:
    __slots__ = (
        "global_start",
        "global_stop",
        "physical_to_logical",
        "tensor",
    )

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        global_start: int,
        global_stop: int,
        physical_to_logical: tuple[int | None, ...] | None = None,
    ) -> None:
        self.tensor = tensor
        self.global_start = int(global_start)
        self.global_stop = int(global_stop)
        self.physical_to_logical = physical_to_logical

    def get(self, global_expert: int) -> torch.Tensor:
        global_expert = int(global_expert)
        if self.physical_to_logical is not None:
            logical_expert = self.physical_to_logical[global_expert]
            if logical_expert is None:
                raise RuntimeError(
                    f"masked physical expert {global_expert} has no checkpoint tensor"
                )
            global_expert = logical_expert
        if not self.global_start <= global_expert < self.global_stop:
            raise RuntimeError(
                "expert slice cache miss for global expert "
                f"{global_expert}; cached range is "
                f"[{self.global_start}, {self.global_stop})"
            )
        return self.tensor[global_expert - self.global_start]

    @property
    def ndim(self) -> int:
        return self.tensor.ndim

    @property
    def shape(self) -> torch.Size:
        return self.tensor.shape

    def __getitem__(self, index: Any) -> torch.Tensor:
        if isinstance(index, int):
            return self.get(index)
        if isinstance(index, tuple) and index and isinstance(index[0], int):
            return self.get(index[0])[index[1:]]
        return self.tensor[index]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tensor, name)


def _pin_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu" or not torch.cuda.is_available():
        return tensor
    try:
        return tensor if tensor.is_pinned() else tensor.pin_memory()
    except RuntimeError:
        return tensor


def _iter_hf_param_names(hf_param: Any) -> Iterable[str]:
    if isinstance(hf_param, str):
        yield hf_param
        return
    if isinstance(hf_param, Mapping):
        for value in hf_param.values():
            yield from _iter_hf_param_names(value)


def _needs_local_hf_prefetch(task: Any) -> bool:
    if task is None or task.megatron_module is None:
        return False
    if _needs_expert_slice_prefetch(task):
        return False
    mapping = task.mapping
    # ART Qwen3.5 expert mappings slice the full HF expert tensor before
    # delegating to the inner TP mapping, so every ETP rank needs the source.
    if type(mapping).__name__ in {
        "_ArtExpertMLPGateUpProjMapping",
        "_ArtExpertMLPDownProjMapping",
    }:
        return True
    tp_size = int(getattr(mapping, "tp_size", 1))
    if tp_size <= 1:
        return True
    if type(mapping).__name__ == "DirectMapping":
        return True
    return int(getattr(mapping, "tp_rank", 0)) == 0


def _needs_expert_slice_prefetch(task: Any) -> bool:
    mapping = task.mapping
    if (
        int(getattr(mapping, "tp_size", 1)) > 1
        and int(getattr(mapping, "tp_rank", 0)) != 0
        and bool(getattr(mapping, "tp_rank0_only_hf_read", False))
    ):
        return False
    return (
        int(getattr(mapping, "ep_size", 1)) > 1
        and bool(getattr(mapping, "is_expert", False))
        and bool(getattr(mapping, "is_grouped_export", False))
        and isinstance(getattr(mapping, "hf_param", None), (str, Mapping))
    )


def _expert_slice_range(task: Any) -> tuple[int, int]:
    mapping = task.mapping
    config = getattr(task.megatron_module, "config", None)
    layout = get_expert_parallel_layout(config)
    if layout is not None:
        local_experts = tuple(
            expert
            for expert in layout.local_logical_experts(int(mapping.ep_rank))
            if expert is not None
        )
        if not local_experts:
            raise RuntimeError(f"EP rank {mapping.ep_rank} owns no logical experts")
        return local_experts[0], local_experts[-1] + 1
    num_experts = int(getattr(config, "num_moe_experts", 0) or 0)
    ep_size = int(getattr(mapping, "ep_size", 1))
    ep_rank = int(getattr(mapping, "ep_rank", 0))
    if num_experts <= 0 or ep_size <= 1 or num_experts % ep_size != 0:
        raise RuntimeError(
            "cannot slice fused expert HF weights with "
            f"num_experts={num_experts}, ep_size={ep_size}"
        )
    experts_per_rank = num_experts // ep_size
    start = ep_rank * experts_per_rank
    return start, start + experts_per_rank


def _load_hf_tensor_slice(
    hf_state_dict: Mapping[str, torch.Tensor],
    key: str,
    *,
    start: int,
    stop: int,
) -> torch.Tensor:
    source = getattr(hf_state_dict, "source", None)
    if source is None or not hasattr(source, "key_to_filename_map"):
        raise RuntimeError(
            "fused expert EP loading requires a safetensors-backed HF state "
            f"dict for key {key!r}"
        )
    key_to_filename = source.key_to_filename_map
    if key not in key_to_filename:
        raise KeyError(f"HF tensor key {key!r} not found in safetensors index")
    from safetensors import safe_open

    file_path = source.path / key_to_filename[key]
    with safe_open(file_path, framework="pt", device="cpu") as handle:
        tensor_slice = handle.get_slice(key)
        shape = tuple(int(dim) for dim in tensor_slice.get_shape())
        if not shape or start < 0 or stop > shape[0] or start >= stop:
            raise RuntimeError(
                f"invalid expert slice [{start}, {stop}) for {key!r} with shape {shape}"
            )
        index = (slice(start, stop),) + (slice(None),) * (len(shape) - 1)
        return tensor_slice[index]


def _direct_hf_weight_source(key: str) -> HfWeightSource:
    return HfWeightSource(logical_key=key, physical_key_options=((key,),))


_HF_EXPERT_RE = re.compile(r"(?P<prefix>(?:^|\.)experts\.)(?P<expert>\d+)(?=\.|$)")


def _logical_hf_param(
    hf_param: Any,
    *,
    physical_expert: int,
    logical_expert: int,
) -> Any:
    if isinstance(hf_param, str):
        return _HF_EXPERT_RE.sub(
            lambda match: (
                f"{match.group('prefix')}{logical_expert}"
                if int(match.group("expert")) == physical_expert
                else match.group(0)
            ),
            hf_param,
        )
    if isinstance(hf_param, Mapping):
        return {
            key: _logical_hf_param(
                value,
                physical_expert=physical_expert,
                logical_expert=logical_expert,
            )
            for key, value in hf_param.items()
        }
    return hf_param


def _prepare_nonuniform_expert_tasks(tasks: Iterable[Any]) -> list[Any]:
    prepared: list[Any] = []
    for task in tasks:
        if (
            task is None
            or task.megatron_module is None
            or not bool(getattr(task.mapping, "is_expert", False))
        ):
            prepared.append(task)
            continue
        layout = get_expert_parallel_layout(
            getattr(task.megatron_module, "config", None)
        )
        if layout is None:
            prepared.append(task)
            continue
        physical_expert = extract_expert_number_from_param(task.mapping.megatron_param)
        logical_expert = layout.logical_expert(physical_expert)
        if logical_expert is None:
            if task.param_weight is None:
                raise RuntimeError(
                    f"masked physical expert {physical_expert} has no target parameter"
                )
            task.param_weight.data.zero_()
            continue
        mapping = copy.copy(task.mapping)
        mapping.hf_param = _logical_hf_param(
            mapping.hf_param,
            physical_expert=physical_expert,
            logical_expert=logical_expert,
        )
        prepared.append(replace(task, mapping=mapping))
    return prepared


def _planned_hf_weight_source(
    bridge: MegatronModelBridge | None,
    key: str,
    *,
    task: Any | None,
) -> HfWeightSource:
    source_fn = (
        None if bridge is None else getattr(bridge, "_art_hf_weight_source", None)
    )
    source = (
        None
        if source_fn is None
        else cast(HfWeightSource | None, source_fn(key, task=task))
    )
    if source is None:
        return _direct_hf_weight_source(key)
    if source.logical_key != key:
        raise RuntimeError(
            f"handler returned HF source for {source.logical_key!r} while loading {key!r}"
        )
    if not source.physical_key_options or any(
        not option for option in source.physical_key_options
    ):
        raise RuntimeError(f"handler returned empty HF source options for {key!r}")
    return source


def _source_options_message(source: HfWeightSource) -> str:
    return ", ".join(str(option) for option in source.physical_key_options)


def _select_physical_key_option(
    source: HfWeightSource,
    hf_state_dict: Mapping[str, torch.Tensor],
) -> tuple[str, ...]:
    for option in source.physical_key_options:
        if all(key in hf_state_dict for key in option):
            return option
    raise KeyError(
        f"HF tensor source for {source.logical_key!r} not found; "
        f"tried {_source_options_message(source)}"
    )


def _materialize_hf_weight_source(
    bridge: MegatronModelBridge | None,
    source: HfWeightSource,
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    selected_option: tuple[str, ...],
) -> torch.Tensor:
    if source.kind == "direct":
        if len(selected_option) != 1:
            raise RuntimeError(
                "direct HF source must select exactly one physical key for "
                f"{source.logical_key!r}; got {selected_option!r}"
            )
        return hf_state_dict[selected_option[0]]
    if source.kind == "bridge_materialized":
        if bridge is None:
            raise RuntimeError(
                f"HF source for {source.logical_key!r} requires Megatron Bridge"
            )
        return bridge.maybe_modify_loaded_hf_weight(source.logical_key, hf_state_dict)
    raise RuntimeError(
        f"unknown HF source kind {source.kind!r} for {source.logical_key!r}"
    )


def scatter_raw_tensor_to_tp(
    mapping: Any,
    splits: list[torch.Tensor] | None,
    target_param: torch.Tensor,
) -> torch.Tensor:
    """Scatter raw (including FP8/uint8) TP splits into ``target_param``."""
    if mapping.tp_size == 1:
        assert splits is not None
        return splits[0].to(
            device=target_param.device,
            dtype=target_param.dtype,
            non_blocking=True,
        )
    if target_param.dtype is torch.float8_e4m3fn:
        u8_splits = (
            [s.contiguous().view(torch.uint8) for s in splits]
            if splits is not None
            else None
        )
        recv_u8 = mapping.scatter_to_tp_ranks(
            u8_splits,
            target_param.shape,
            torch.uint8,
            target_param.device,
            output_tensor=target_param.data.view(torch.uint8),
        )
        return recv_u8.view(torch.float8_e4m3fn)
    return mapping.scatter_to_tp_ranks(
        splits,
        target_param.shape,
        target_param.dtype,
        target_param.device,
        output_tensor=target_param.data,
    )


def load_unique_hf_keys_once(
    tasks: Iterable[Any],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    bridge: MegatronModelBridge | None = None,
    extra_keys: Callable[[Iterable[str], Mapping[str, torch.Tensor]], Iterable[str]]
    | None = None,
) -> dict[str, torch.Tensor | ExpertTensorSlice]:
    from art.megatron.runtime._fast_weight_loader import (
        expand_hf_companion_prefetch,
        resolve_hf_companion_map,
    )

    task_list = list(tasks)
    prefetch_task_by_key: dict[str, Any] = {}
    for task in task_list:
        if not _needs_local_hf_prefetch(task):
            continue
        for key in _iter_hf_param_names(task.mapping.hf_param):
            prefetch_task_by_key.setdefault(key, task)
    expert_slices: dict[str, tuple[int, int, Any]] = {}
    for task in task_list:
        if task is None or task.megatron_module is None:
            continue
        if not _needs_expert_slice_prefetch(task):
            continue
        start, stop = _expert_slice_range(task)
        for key in _iter_hf_param_names(task.mapping.hf_param):
            prev = expert_slices.get(key)
            expert_slices[key] = (
                (start, stop, task)
                if prev is None
                else (min(prev[0], start), max(prev[1], stop), prev[2])
            )
    seed_keys = tuple(sorted(set(prefetch_task_by_key) | set(expert_slices)))
    companion_map, fallback_extra = resolve_hf_companion_map(
        bridge, seed_keys, hf_state_dict, extra_keys=extra_keys
    )
    expand_hf_companion_prefetch(
        companion_map,
        fallback_extra,
        prefetch_task_by_key=prefetch_task_by_key,
        expert_slices_needed=expert_slices,
    )
    expert_slice_ranges = {k: (s, e) for k, (s, e, _) in expert_slices.items()}
    expert_slice_task_by_key = {k: t for k, (_, _, t) in expert_slices.items()}
    keys = sorted(prefetch_task_by_key)
    cache: dict[str, torch.Tensor | ExpertTensorSlice] = {}
    direct_physical_by_logical: dict[str, str] = {}
    materialized_source_by_key: dict[str, tuple[HfWeightSource, tuple[str, ...]]] = {}
    for key in keys:
        source = _planned_hf_weight_source(
            bridge,
            key,
            task=prefetch_task_by_key.get(key),
        )
        selected_option = _select_physical_key_option(source, hf_state_dict)
        if source.kind == "direct":
            if len(selected_option) != 1:
                raise RuntimeError(
                    "direct HF source must select exactly one physical key for "
                    f"{source.logical_key!r}; got {selected_option!r}"
                )
            direct_physical_by_logical[key] = selected_option[0]
        else:
            materialized_source_by_key[key] = (source, selected_option)

    last_logical_by_physical = {
        physical_key: logical_key
        for logical_key, physical_key in direct_physical_by_logical.items()
    }
    loaded_direct: dict[str, torch.Tensor] = {}
    for logical_key, physical_key in direct_physical_by_logical.items():
        if physical_key not in loaded_direct:
            loaded_direct[physical_key] = (
                hf_state_dict[physical_key]
                if isinstance(hf_state_dict, dict)
                else cast(Any, hf_state_dict)[[physical_key]][physical_key]
            )
        cache[logical_key] = _pin_cpu_tensor(loaded_direct[physical_key])
        # Preserve per-logical pinning and aliases without retaining dead sources.
        if last_logical_by_physical[physical_key] == logical_key:
            del loaded_direct[physical_key]
    for key, (source, selected_option) in materialized_source_by_key.items():
        cache[key] = _pin_cpu_tensor(
            _materialize_hf_weight_source(
                bridge,
                source,
                hf_state_dict,
                selected_option=selected_option,
            )
        )
    for key, (start, stop) in expert_slice_ranges.items():
        task = expert_slice_task_by_key.get(key)
        layout = get_expert_parallel_layout(
            getattr(getattr(task, "megatron_module", None), "config", None)
        )
        source = _planned_hf_weight_source(
            bridge,
            key,
            task=task,
        )
        selected_option = _select_physical_key_option(source, hf_state_dict)
        if source.kind != "direct":
            tensor = _materialize_hf_weight_source(
                bridge,
                source,
                hf_state_dict,
                selected_option=selected_option,
            )
            if not tensor.ndim or start < 0 or stop > tensor.shape[0] or start >= stop:
                raise RuntimeError(
                    f"invalid expert slice [{start}, {stop}) for {key!r} "
                    f"with shape {tuple(tensor.shape)}"
                )
            cache[key] = ExpertTensorSlice(
                _pin_cpu_tensor(tensor[start:stop]),
                global_start=start,
                global_stop=stop,
                physical_to_logical=(
                    None if layout is None else layout.physical_to_logical
                ),
            )
            continue
        if len(selected_option) != 1:
            raise RuntimeError(
                "direct HF source must select exactly one physical key for "
                f"{source.logical_key!r}; got {selected_option!r}"
            )
        cache[key] = ExpertTensorSlice(
            _pin_cpu_tensor(
                _load_hf_tensor_slice(
                    hf_state_dict,
                    selected_option[0],
                    start=start,
                    stop=stop,
                )
            ),
            global_start=start,
            global_stop=stop,
            physical_to_logical=(
                None if layout is None else layout.physical_to_logical
            ),
        )
    return cache


class _CachedStateLookup(Mapping[str, torch.Tensor | ExpertTensorSlice]):
    def __init__(
        self,
        *,
        cache: Mapping[str, torch.Tensor | ExpertTensorSlice],
        source: Mapping[str, torch.Tensor],
        device: str | torch.device | None = None,
    ) -> None:
        self._cache = cache
        self._source = source
        self._device = device

    def __contains__(self, key: object) -> bool:
        return key in self._cache or key in self._source

    def __getitem__(self, key: str) -> torch.Tensor | ExpertTensorSlice:
        if key in self._cache:
            return self._cache[key]
        tensor = self._source[key]
        if self._device is not None:
            return tensor.to(device=self._device, non_blocking=True)
        return _pin_cpu_tensor(tensor)

    def __iter__(self):
        seen = set(self._cache)
        yield from self._cache
        for key in self._source:
            if key not in seen:
                yield key

    def __len__(self) -> int:
        return len(set(self._cache).union(self._source))


def _materialization_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _apply_pre_wrap_hook(
    model: list[MegatronModule],
    pre_wrap_hook: Any,
) -> list[MegatronModule]:
    if pre_wrap_hook is None:
        return model
    if not callable(pre_wrap_hook):
        raise RuntimeError("pre_wrap_hook must be callable")
    updated = pre_wrap_hook(model)
    return model if updated is None else updated


def _set_tp_attrs(model: list[MegatronModule]) -> None:
    from megatron.core import tensor_parallel

    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(
                param
            )


def _wrap_with_mp_wrapper(
    model: list[MegatronModule],
    model_config: Any,
    mixed_precision_wrapper: Any,
) -> list[MegatronModule]:
    if not (model_config.fp16 or model_config.bf16) or mixed_precision_wrapper is None:
        return model
    keep_in_fp32 = _collect_fp32_preserved_tensors(model)
    wrapped = [
        mixed_precision_wrapper(model_config, model_module) for model_module in model
    ]
    _restore_fp32_preserved_tensors(keep_in_fp32)
    return wrapped


def _collect_fp32_preserved_tensors(
    model: list[MegatronModule],
) -> list[_Fp32PreservedTensor]:
    """Snapshot tensors explicitly marked to survive Megatron fp16/bf16 casts."""

    external_ids = {
        id(tensor)
        for chunk in model
        for module in chunk.modules()
        for tensor, _ in getattr(module, "_art_external_weight_aliases", ())
    }

    def snapshot(tensor: torch.Tensor) -> torch.Tensor:
        # The MP wrapper rebinds .data / buffers; retain the externally owned
        # FP32 allocation itself so restoring precision also restores its alias.
        return tensor.detach() if id(tensor) in external_ids else tensor.data.clone()

    keep_in_fp32: list[_Fp32PreservedTensor] = []
    for model_module in model:
        for submodule in model_module.modules():
            fp32_parameter_names = set(getattr(submodule, "_keep_fp32_parameters", ()))
            fp32_buffer_names = set(getattr(submodule, "_keep_fp32_buffers", ()))
            explicit_names = fp32_parameter_names | fp32_buffer_names
            seen: set[str] = set()
            if hasattr(submodule, "_maintain_float32_expert_bias"):
                expert_bias = getattr(submodule, "expert_bias", None)
                if isinstance(expert_bias, torch.nn.Parameter):
                    keep_in_fp32.append(
                        (submodule, "expert_bias", snapshot(expert_bias), True)
                    )
                    seen.add("expert_bias")
            for name in explicit_names - seen:
                tensor = getattr(submodule, name, None)
                if isinstance(tensor, torch.nn.Parameter):
                    keep_in_fp32.append((submodule, name, snapshot(tensor), True))
                    seen.add(name)
                elif isinstance(tensor, torch.Tensor):
                    keep_in_fp32.append((submodule, name, snapshot(tensor), False))
                    seen.add(name)
            for name, param in submodule.named_parameters(recurse=False):
                if name not in seen and getattr(param, "_keep_fp32", False):
                    keep_in_fp32.append((submodule, name, snapshot(param), True))
                    seen.add(name)
            for name, buffer in submodule.named_buffers(recurse=False):
                if name not in seen and getattr(buffer, "_keep_fp32", False):
                    keep_in_fp32.append((submodule, name, snapshot(buffer), False))
                    seen.add(name)
    return keep_in_fp32


def _restore_fp32_preserved_tensors(
    keep_in_fp32: list[_Fp32PreservedTensor],
) -> None:
    for submodule, name, fp32_data, is_parameter in keep_in_fp32:
        if is_parameter:
            getattr(submodule, name).data = fp32_data
        else:
            submodule._buffers[name] = fp32_data


def _art_get_model(
    model_provider: ModelProviderMixin,
    ddp_config: DistributedDataParallelConfig,
    model_type=ModelType.encoder_or_decoder,
    overlap_param_gather_with_optimizer_step: bool = False,
    fp16: bool | None = None,
    bf16: bool | None = None,
    use_megatron_fsdp: bool = False,
    use_torch_fsdp2: bool = False,
    wrap_with_ddp: bool = True,
    data_parallel_random_init: bool = False,
    use_cpu_initialization: None | bool = False,
    init_model_with_meta_device: bool | None = None,
    pre_wrap_hook: Any = None,
    mixed_precision_wrapper: Any = Float16Module,
    *,
    pg_collection: ProcessGroupCollection,
    use_layer_wise_distributed_optimizer: bool = False,
) -> list[MegatronModule]:
    """ART override of Megatron Bridge 0.7.1 `model_provider.get_model`.

    Keeps the upstream signature (including `use_layer_wise_distributed_optimizer`,
    forwarded to `_ddp_wrap`) so Bridge callers can pass every upstream kwarg.
    """
    from megatron.bridge.models import model_provider as model_provider_module

    if fp16:
        setattr(model_provider, "fp16", fp16)
    if bf16:
        setattr(model_provider, "bf16", bf16)

    setattr(model_provider, "use_cpu_initialization", bool(use_cpu_initialization))
    if init_model_with_meta_device:
        setattr(model_provider, "init_model_with_meta_device", True)
        with torch.device("meta"):
            model = model_provider_module._create_model(
                model_provider,
                model_type,
                pg_collection=pg_collection,
            )
    else:
        model = model_provider_module._create_model(
            model_provider,
            model_type,
            pg_collection=pg_collection,
        )

    external_weights = getattr(model_provider, "_art_external_weights", None)
    if external_weights is not None:
        if not init_model_with_meta_device or use_torch_fsdp2 or use_megatron_fsdp:
            raise ValueError(
                "external weights require meta initialization without FSDP"
            )
        from art.megatron.runtime.external_weights import bind_external_weights

        model = bind_external_weights(model, external_weights)
    elif init_model_with_meta_device and not use_torch_fsdp2 and not use_megatron_fsdp:
        device = _materialization_device()
        model = [
            to_empty_if_meta_device(model_module, device=device)
            for model_module in model
        ]

    model = _apply_pre_wrap_hook(model, pre_wrap_hook)
    handler = cast(
        ModelSupportHandler | None,
        getattr(model_provider, "_art_model_support_handler", None),
    )
    if handler is not None:
        handler.prepare_model_for_mixed_precision(model)
    _set_tp_attrs(model)
    model_provider_module._print_num_params(model, pg_collection=pg_collection)
    model_config = get_model_config(model[0])

    if (
        not use_torch_fsdp2
        and not model_config.use_cpu_initialization
        and not model_config.init_model_with_meta_device
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())

    model = _wrap_with_mp_wrapper(model, model_config, mixed_precision_wrapper)
    if handler is not None:
        handler.validate_model_mixed_precision(model)
    if model_provider_module.correct_amax_history_if_needed is not None:
        model_provider_module.correct_amax_history_if_needed(cast(Any, model))
    if wrap_with_ddp:
        model = model_provider_module._ddp_wrap(
            model,
            data_parallel_random_init,
            ddp_config,
            overlap_param_gather_with_optimizer_step,
            use_megatron_fsdp=use_megatron_fsdp,
            use_torch_fsdp2=use_torch_fsdp2,
            use_layer_wise_distributed_optimizer=use_layer_wise_distributed_optimizer,
            pg_collection=pg_collection,
        )
    if external_weights is not None:
        from art.megatron.runtime.external_weights import validate_external_weights

        validate_external_weights(model)
    from art.megatron.fp32_residual import disable_te_parameter_transpose_cache

    disable_te_parameter_transpose_cache(model)
    return model


def _column_parallel_hf_to_megatron(
    self: ColumnParallelMapping,
    hf_weights: torch.Tensor,
    megatron_module: torch.nn.Module,
) -> torch.Tensor:
    if self.tp_size == 1:
        return hf_weights
    param_name = self.megatron_param
    if self.is_expert:
        # Bridge names experts globally; TE registers rank-local numeric suffixes.
        expert_digits = param_name[len(param_name.rstrip("0123456789")) :]
        config = getattr(megatron_module, "config", None)
        num_experts = int(getattr(config, "num_moe_experts", 0) or 0)
        if not expert_digits or num_experts <= 0 or num_experts % self.ep_size:
            raise RuntimeError(
                "Cannot resolve local expert parameter for "
                f"{param_name!r}: num_experts={num_experts}, ep_size={self.ep_size}"
            )
        experts_per_rank = num_experts // self.ep_size
        local_expert = int(expert_digits) - self.ep_rank * experts_per_rank
        if not 0 <= local_expert < experts_per_rank:
            raise RuntimeError(
                f"Expert {expert_digits} is not local to EP rank {self.ep_rank}"
            )
        param_name = f"{param_name[: -len(expert_digits)]}{local_expert}"
    target_param = get_module_and_param_from_name(
        cast(Any, megatron_module), param_name
    )[1]
    if self.tp_rank == 0:
        full_size = hf_weights.shape[0]
        if full_size % self.tp_size != 0:
            raise ValueError(
                f"Cannot evenly split dimension 0 size {full_size} across {self.tp_size} TP ranks"
            )
        splits = list(torch.chunk(hf_weights, self.tp_size, dim=0))
    else:
        splits = None
    return _scatter_to_tp_ranks(
        self,
        splits,
        target_param.shape,
        target_param.dtype,
        target_param.device,
        output_tensor=target_param.data,
    )


def _scatter_to_tp_ranks(
    self: MegatronParamMapping,
    splits: list[torch.Tensor] | None,
    output_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    src_rank: int = 0,
    output_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    if self.tp_size == 1:
        shard = cast(list[torch.Tensor], splits)[0]
        if output_tensor is None:
            return shard.to(device=device, dtype=dtype, non_blocking=True)
        if shard.data_ptr() != output_tensor.data_ptr():
            output_tensor.copy_(shard, non_blocking=True)
        if output_tensor.device.type == "cuda" and shard.device.type != "cuda":
            torch.cuda.synchronize(output_tensor.device)
        return output_tensor
    output = (
        torch.empty(output_shape, dtype=dtype, device=device)
        if output_tensor is None
        else output_tensor
    )
    dist = cast(Any, torch.distributed)
    global_src = dist.get_global_rank(group=self.tp_group, group_rank=src_rank)
    need_host_sync = False
    staged_host_send = False
    if self.tp_rank == src_rank:
        if not splits:
            raise RuntimeError("source TP rank must provide tensor splits")
        if len(splits) != self.tp_size:
            raise RuntimeError(
                f"source TP rank got {len(splits)} tensor splits for TP size "
                f"{self.tp_size}"
            )
        send_ops: list[Any] = []
        for peer_rank, shard in enumerate(splits):
            if peer_rank == src_rank:
                if shard.data_ptr() != output.data_ptr():
                    output.copy_(shard, non_blocking=True)
                if output.device.type == "cuda" and shard.device.type != "cuda":
                    need_host_sync = True
                continue
            if (
                device.type == "cuda"
                and shard.device == device
                and shard.dtype == dtype
                and shard.is_contiguous()
            ):
                send_buffer = shard
            else:
                send_buffer = torch.empty(output_shape, dtype=dtype, device=device)
                send_buffer.copy_(shard, non_blocking=True)
                if send_buffer.device.type == "cuda" and shard.device.type != "cuda":
                    staged_host_send = True
            peer_global = dist.get_global_rank(
                group=self.tp_group, group_rank=peer_rank
            )
            send_ops.append(
                dist.P2POp(
                    dist.isend,
                    send_buffer,
                    peer=peer_global,
                    group=self.tp_group,
                )
            )
        if staged_host_send and device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        if send_ops:
            for req in dist.batch_isend_irecv(send_ops):
                req.wait()
        if staged_host_send and device.type == "cuda":
            torch.cuda.synchronize(device)
        del send_ops
    else:
        for req in dist.batch_isend_irecv(
            [
                dist.P2POp(
                    dist.irecv,
                    output,
                    peer=global_src,
                    group=self.tp_group,
                )
            ]
        ):
            req.wait()
    if (
        need_host_sync
        and output.device.type == "cuda"
        and not (staged_host_send and output.device == device)
    ):
        torch.cuda.synchronize(output.device)
    return output


def _replicated_hf_to_megatron(
    self: ReplicatedMapping,
    hf_weights: torch.Tensor,
    megatron_module: torch.nn.Module,
) -> torch.Tensor:
    if hasattr(megatron_module, "weight"):
        target_device = cast(Any, megatron_module).weight.device
    else:
        target_device = next(megatron_module.parameters()).device
    if self.tp_size == 1:
        return hf_weights.to(device=target_device, non_blocking=True)
    broadcast_device = target_device
    if (
        broadcast_device.type != "cuda"
        or broadcast_device.index != torch.cuda.current_device()
    ):
        broadcast_device = _materialization_device()
    if self.tp_rank == 0:
        tensor = hf_weights.to(
            device=broadcast_device,
            non_blocking=True,
        )
    else:
        tensor = torch.empty_like(
            hf_weights,
            device=broadcast_device,
        )
    return self.broadcast_tensor_to_tp_ranks(tensor, src_rank=0)


def _shared_embedding_broadcast_model(
    megatron_model: list[MegatronModule],
) -> list[MegatronModule]:
    if len(megatron_model) == 1:
        return megatron_model
    for chunk in megatron_model:
        model = unwrap_model(chunk)
        language_model = getattr(model, "language_model", None)
        if language_model is not None:
            model = language_model
        embedding = getattr(model, "embedding", None)
        if (
            getattr(embedding, "word_embeddings", None) is not None
            or getattr(model, "output_layer", None) is not None
        ):
            return [chunk]
    return megatron_model


def _validate_local_pretrained_tasks(
    bridge: MegatronModelBridge,
    megatron_model: list[Any],
    tasks: Iterable[Any],
) -> None:
    covered = {
        id(task.param_weight)
        for task in tasks
        if task is not None
        and task.megatron_module is not None
        and task.param_weight is not None
    }
    config = getattr(unwrap_model(megatron_model)[0], "config", None)
    tied_output = bool(
        config is not None and bridge._share_embeddings_and_output_weights(config)
    )
    missing = [
        name
        for model in megatron_model
        for name, param in model.named_parameters()
        if not bridge._is_adapter_param_name(name)
        and not (tied_output and "output_layer" in name)
        and id(param) not in covered
    ]
    if missing:
        preview = ", ".join(missing[:8])
        remainder = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        raise RuntimeError(
            "Megatron Bridge did not create pretrained load tasks for "
            f"{len(missing)} required local parameter(s): {preview}{remainder}"
        )


def _sequential_load_weights_hf_to_megatron(
    self: MegatronModelBridge,
    hf_pretrained: Any,
    megatron_model: list[Any],
    tasks: list[Any],
    allowed_mismatched_params: list[str] | None = None,
) -> list[Any]:
    from art.megatron.runtime._fast_weight_loader import _tp_non_zero_skips_hf_read

    hf_state_dict = hf_pretrained.state
    raw_cache = load_unique_hf_keys_once(
        tasks,
        hf_state_dict,
        bridge=self,
        extra_keys=getattr(self, "art_extra_hf_prefetch_keys", None),
    )
    cached_state = _CachedStateLookup(cache=raw_cache, source=hf_state_dict)
    description = f"Loading from {hf_pretrained.model_name_or_path}"
    pending_device_copy = False
    for task in self._with_progress_tracking(tasks, description):
        if task is None or task.megatron_module is None:
            continue
        hf_param = task.mapping.hf_param
        if _tp_non_zero_skips_hf_read(task):
            hf_weights = None
        elif (
            isinstance(hf_param, str)
            and hf_param in raw_cache
            and hf_param not in hf_state_dict
        ):
            hf_weights = raw_cache[hf_param]
        else:
            hf_weights = self.maybe_modify_loaded_hf_weight(
                hf_param, cast(Mapping[str, torch.Tensor], cached_state)
            )
        converted_weights = task.mapping.hf_to_megatron(
            hf_weights, task.megatron_module
        )
        if converted_weights is None:
            continue
        assert task.param_weight is not None, (
            "param_weight is required for HF->Megatron conversion"
        )
        if converted_weights.shape != task.param_weight.shape:
            is_whitelisted = False
            if allowed_mismatched_params:
                for pattern in allowed_mismatched_params:
                    if fnmatch.fnmatch(
                        task.mapping.megatron_param, pattern
                    ) or fnmatch.fnmatch(task.param_name, pattern):
                        is_whitelisted = True
                        break
            if is_whitelisted:
                continue
            raise ValueError(
                f"Shape mismatch for megatron param {task.mapping.megatron_param}:\n"
                f"  Expected shape: {task.param_weight.shape}\n"
                f"  Got shape: {converted_weights.shape}\n"
                f"  Bridge type: {type(task.mapping).__name__}\n"
                f"  HF mapping: {task.mapping.hf_param}"
            )
        if converted_weights.data_ptr() != task.param_weight.data.data_ptr():
            task.param_weight.data.copy_(converted_weights, non_blocking=True)
        if task.param_weight.device.type == "cuda":
            pending_device_copy = True
    if pending_device_copy and torch.cuda.is_available():
        torch.cuda.synchronize()
    self._broadcast_shared_embeddings(_shared_embedding_broadcast_model(megatron_model))
    return megatron_model


def _optimized_load_weights_hf_to_megatron(
    self: MegatronModelBridge,
    hf_pretrained: Any,
    megatron_model: Any,
    allowed_mismatched_params: list[str] | None = None,
) -> list[Any]:
    if not isinstance(megatron_model, list):
        megatron_model = [megatron_model]
    with contextlib.ExitStack() as stack:
        if hasattr(megatron_model[0], "hide_teacher_model"):
            stack.enter_context(megatron_model[0].hide_teacher_model())
        if hasattr(megatron_model[0], "hide_loss_modules"):
            stack.enter_context(megatron_model[0].hide_loss_modules())
        tasks = self.build_conversion_tasks(hf_pretrained, megatron_model)
        _validate_local_pretrained_tasks(self, megatron_model, tasks)
        tasks = _prepare_nonuniform_expert_tasks(tasks)

    from art.megatron.runtime._fast_weight_loader import (
        fast_load_prepared_weights_hf_to_megatron,
        fast_weight_load_enabled,
    )

    hf_state_dict = hf_pretrained.state
    source = getattr(hf_state_dict, "source", None)
    key_to_filename = (
        getattr(source, "key_to_filename_map", None) if source is not None else None
    )
    source_path = getattr(source, "path", None) if source is not None else None
    if (
        fast_weight_load_enabled()
        and key_to_filename is not None
        and source_path is not None
    ):
        return fast_load_prepared_weights_hf_to_megatron(
            self,
            hf_pretrained,
            megatron_model,
            tasks,
            allowed_mismatched_params=allowed_mismatched_params,
            key_to_filename=key_to_filename,
            source_path=source_path,
        )
    return _sequential_load_weights_hf_to_megatron(
        self,
        hf_pretrained,
        megatron_model,
        tasks,
        allowed_mismatched_params=allowed_mismatched_params,
    )


def install_art_bridge_runtime_patches() -> None:
    from megatron.bridge.models import model_provider as model_provider_module

    from art.megatron.fp32_residual import install_fp32_residual_patches
    from art.megatron.shared_expert_gate import install_shared_expert_gate_patch

    install_fp32_residual_patches()
    install_shared_expert_gate_patch()
    _patch_router_gating_linear_empty_input()
    _patch_bias_swiglu_empty_input()
    _patch_moe_unpermute_empty_input()
    _patch_nonuniform_expert_export()
    if not getattr(
        model_provider_module.get_model, "__art_meta_materialization__", False
    ):
        setattr(_art_get_model, "__art_meta_materialization__", True)
        setattr(model_provider_module, "get_model", _art_get_model)
    if not getattr(
        MegatronParamMapping.scatter_to_tp_ranks, "__art_non_blocking__", False
    ):
        setattr(_scatter_to_tp_ranks, "__art_non_blocking__", True)
        setattr(MegatronParamMapping, "scatter_to_tp_ranks", _scatter_to_tp_ranks)
    if not getattr(ColumnParallelMapping.hf_to_megatron, "__art_cast_last__", False):
        setattr(_column_parallel_hf_to_megatron, "__art_cast_last__", True)
        setattr(
            ColumnParallelMapping, "hf_to_megatron", _column_parallel_hf_to_megatron
        )
    if not getattr(ReplicatedMapping.hf_to_megatron, "__art_cast_last__", False):
        setattr(_replicated_hf_to_megatron, "__art_cast_last__", True)
        setattr(ReplicatedMapping, "hf_to_megatron", _replicated_hf_to_megatron)
    if not getattr(
        MegatronModelBridge.load_weights_hf_to_megatron, "__art_cached_load__", False
    ):
        setattr(_optimized_load_weights_hf_to_megatron, "__art_cached_load__", True)
        setattr(
            MegatronModelBridge,
            "load_weights_hf_to_megatron",
            _optimized_load_weights_hf_to_megatron,
        )


def _patch_nonuniform_expert_export() -> None:
    original = MegatronParamMapping.gather_from_ep_ranks
    if getattr(original, "__art_nonuniform_experts__", False):
        return

    def _gather_from_ep_ranks(
        self: MegatronParamMapping,
        megatron_weights: torch.Tensor | None,
        megatron_module: MegatronModule | None,
        hf_param_name: Any,
    ) -> dict[str, torch.Tensor]:
        if megatron_module is None:
            payload = self.broadcast_obj_from_pp_rank(
                None, "art_expert_parallel_layout"
            )
            layout = (
                None
                if payload is None
                else ExpertParallelLayout.model_validate(payload)
            )
        else:
            layout = get_expert_parallel_layout(
                getattr(megatron_module, "config", None)
            )
            self.broadcast_obj_from_pp_rank(
                None if layout is None else layout.model_dump(mode="python"),
                "art_expert_parallel_layout",
            )
        if layout is None or hf_param_name is None:
            return original(self, megatron_weights, megatron_module, hf_param_name)
        if isinstance(hf_param_name, Mapping):
            if megatron_weights is None:
                return {}
            gathered = [
                torch.empty_like(megatron_weights) for _ in range(layout.ep_size)
            ]
            torch.distributed.all_gather(
                gathered, megatron_weights, group=self.ep_group
            )
            return {str(hf_param_name): torch.stack(gathered)}
        if not _HF_EXPERT_RE.search(hf_param_name):
            return original(self, megatron_weights, megatron_module, hf_param_name)
        if megatron_weights is None:
            return {}

        physical_expert = extract_expert_number_from_param(self.megatron_param)
        local_expert = physical_expert % layout.slots_per_rank
        gathered = [torch.empty_like(megatron_weights) for _ in range(layout.ep_size)]
        torch.distributed.all_gather(gathered, megatron_weights, group=self.ep_group)
        result: dict[str, torch.Tensor] = {}
        for ep_rank, weight in enumerate(gathered):
            logical_expert = layout.logical_expert(
                ep_rank * layout.slots_per_rank + local_expert
            )
            if logical_expert is None:
                continue
            key = _HF_EXPERT_RE.sub(
                lambda match: f"{match.group('prefix')}{logical_expert}",
                hf_param_name,
            )
            result[key] = weight
        return result

    setattr(_gather_from_ep_ranks, "__art_nonuniform_experts__", True)
    setattr(
        MegatronParamMapping,
        "gather_from_ep_ranks",
        _gather_from_ep_ranks,
    )


def _patch_router_gating_linear_empty_input() -> None:
    from megatron.core.transformer.moe import moe_utils, router

    if getattr(moe_utils.router_gating_linear, "__art_empty_safe__", False):
        return

    original_router_gating_linear = moe_utils.router_gating_linear

    def _router_gating_linear_empty_safe(
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        router_dtype: torch.dtype,
    ) -> torch.Tensor:
        if int(inp.numel()) != 0:
            return original_router_gating_linear(inp, weight, bias, router_dtype)
        zero = inp.to(router_dtype).sum() * 0.0 + weight.to(router_dtype).sum() * 0.0
        if bias is not None:
            zero = zero + bias.to(router_dtype).sum() * 0.0
        return zero.expand(*inp.shape[:-1], int(weight.shape[0]))

    setattr(_router_gating_linear_empty_safe, "__art_empty_safe__", True)
    setattr(moe_utils, "router_gating_linear", _router_gating_linear_empty_safe)
    setattr(router, "router_gating_linear", _router_gating_linear_empty_safe)


def _patch_bias_swiglu_empty_input() -> None:
    from megatron.core.fusions import fused_bias_swiglu
    from megatron.core.transformer import mlp
    from megatron.core.transformer.moe import experts, shared_experts

    if getattr(fused_bias_swiglu.bias_swiglu_impl, "__art_empty_safe__", False):
        return

    original_bias_swiglu_impl = fused_bias_swiglu.bias_swiglu_impl
    original_weighted_bias_swiglu_impl = fused_bias_swiglu.weighted_bias_swiglu_impl

    def _empty_swiglu_output(
        input: torch.Tensor,
        bias: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_shape = (*input.shape[:-1], int(input.shape[-1]) // 2)
        zero = input.sum() * 0.0
        if bias is not None:
            zero = zero + bias.to(dtype=input.dtype).sum() * 0.0
        if weights is not None:
            zero = zero + weights.to(dtype=input.dtype).sum() * 0.0
        return zero.expand(output_shape).clone()

    def _bias_swiglu_empty_safe(
        input: torch.Tensor,
        bias: torch.Tensor | None,
        fp8_input_store: bool = False,
        cpu_offload_input: bool = False,
        clamp_value: float | None = None,
        gate_clamp_scale: float | None = None,
        linear_clamp_scale: float | None = None,
    ) -> torch.Tensor:
        if int(input.numel()) != 0:
            return original_bias_swiglu_impl(
                input,
                bias,
                fp8_input_store,
                cpu_offload_input,
                clamp_value,
                gate_clamp_scale,
                linear_clamp_scale,
            )
        return _empty_swiglu_output(input, bias=bias)

    def _weighted_bias_swiglu_empty_safe(
        input: torch.Tensor,
        bias: torch.Tensor | None,
        weights: torch.Tensor,
        fp8_input_store: bool = False,
        clamp_value: float | None = None,
        gate_clamp_scale: float | None = None,
        linear_clamp_scale: float | None = None,
    ) -> torch.Tensor:
        if int(input.numel()) != 0:
            return original_weighted_bias_swiglu_impl(
                input,
                bias,
                weights,
                fp8_input_store,
                clamp_value,
                gate_clamp_scale,
                linear_clamp_scale,
            )
        return _empty_swiglu_output(input, bias=bias, weights=weights)

    setattr(_bias_swiglu_empty_safe, "__art_empty_safe__", True)
    setattr(_weighted_bias_swiglu_empty_safe, "__art_empty_safe__", True)
    setattr(fused_bias_swiglu, "bias_swiglu_impl", _bias_swiglu_empty_safe)
    setattr(
        fused_bias_swiglu,
        "weighted_bias_swiglu_impl",
        _weighted_bias_swiglu_empty_safe,
    )
    setattr(mlp, "bias_swiglu_impl", _bias_swiglu_empty_safe)
    setattr(mlp, "weighted_bias_swiglu_impl", _weighted_bias_swiglu_empty_safe)
    setattr(experts, "weighted_bias_swiglu_impl", _weighted_bias_swiglu_empty_safe)
    setattr(shared_experts, "bias_swiglu_impl", _bias_swiglu_empty_safe)


def _patch_moe_unpermute_empty_input() -> None:
    from megatron.core.transformer.moe import moe_utils, token_dispatcher

    if getattr(moe_utils.unpermute, "__art_empty_safe__", False):
        return

    original_unpermute = moe_utils.unpermute

    def _unpermute_empty_safe(
        permuted_tokens: torch.Tensor,
        sorted_indices: torch.Tensor,
        restore_shape: torch.Size,
        probs: torch.Tensor | None = None,
        routing_map: torch.Tensor | None = None,
        fused: bool = False,
        drop_and_pad: bool = False,
        pad_offsets: torch.Tensor | None = None,
        batch_invariant_inverse_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(permuted_tokens.numel()) != 0:
            return original_unpermute(
                permuted_tokens,
                sorted_indices,
                restore_shape,
                probs=probs,
                routing_map=routing_map,
                fused=fused,
                drop_and_pad=drop_and_pad,
                pad_offsets=pad_offsets,
                batch_invariant_inverse_map=batch_invariant_inverse_map,
            )
        zero = (
            permuted_tokens.sum() * 0.0 + sorted_indices.sum().to(permuted_tokens) * 0.0
        )
        if probs is not None:
            zero = zero + probs.to(dtype=permuted_tokens.dtype).sum() * 0.0
        return zero.expand(tuple(int(dim) for dim in restore_shape)).clone()

    setattr(_unpermute_empty_safe, "__art_empty_safe__", True)
    setattr(moe_utils, "unpermute", _unpermute_empty_safe)
    setattr(token_dispatcher, "unpermute", _unpermute_empty_safe)
