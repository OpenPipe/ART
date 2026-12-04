from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from copy import copy
from functools import lru_cache
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Literal, Sequence, cast
from unittest.mock import patch

import torch

from art.megatron.mamba.plan import build_mamba_execution_plan
from art.megatron.mamba.runtime import MAMBA_STATE_KEY, install_mamba_prefix_tree_hooks
from art.megatron.model_support.handlers.default_dense import (
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
    _require_moe_experts,
)
from art.megatron.model_support.internal_padding import (
    pad_dim_right,
    round_up_to_multiple,
    trim_dim_right,
    zero_lora_padding,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    LayerFamilyInstance,
    PrefixTreeModelStateContext,
)
from art.megatron.recurrent import parse_recurrent_prefix_tree

_MOE_FFN_ALIGNMENT = 128
_LOGICAL_MOE_FFN_ATTR = "art_nemotron_h_logical_moe_ffn_hidden_size"
_ART_LORA_LAYER_PREFIX = "base_model.model.backbone.layers."
_TRANSFORMERS_LORA_LAYER_PREFIX = "base_model.model.model.layers."
_EXPERT_MAPPING_AXES = {
    "decoder.layers.*.mlp.experts.linear_fc1.weight*": 0,
    "decoder.layers.*.mlp.experts.linear_fc2.weight*": 1,
    "decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight": 0,
    "decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight": 1,
}


def _identity_lora_rmsnorm(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("identity-LoRA Mamba shim cannot execute model math")


def _identity_lora_model_context() -> AbstractContextManager[None]:
    if find_spec("mamba_ssm") is not None:
        return nullcontext()
    modules: dict[str, ModuleType] = {}
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        module = ModuleType(name)
        setattr(module, "__path__", [])
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        modules[name] = module
    layernorm = ModuleType("mamba_ssm.ops.triton.layernorm_gated")
    layernorm.__spec__ = ModuleSpec(layernorm.__name__, loader=None)
    setattr(layernorm, "rmsnorm_fn", _identity_lora_rmsnorm)
    modules[layernorm.__name__] = layernorm
    return patch.dict(sys.modules, modules)


def _configure_moe_padding(provider: Any) -> None:
    logical = int(
        getattr(
            provider,
            _LOGICAL_MOE_FFN_ATTR,
            getattr(provider, "moe_ffn_hidden_size", 0),
        )
        or 0
    )
    if logical <= 0:
        raise RuntimeError("Nemotron-H provider is missing moe_ffn_hidden_size")
    setattr(provider, _LOGICAL_MOE_FFN_ATTR, logical)
    provider.moe_ffn_hidden_size = round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT)


def _padding_sizes_from_provider(provider: Any) -> tuple[int, int]:
    logical = int(getattr(provider, _LOGICAL_MOE_FFN_ATTR, 0) or 0)
    internal = int(getattr(provider, "moe_ffn_hidden_size", 0) or 0)
    if logical <= 0 or internal != round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT):
        raise RuntimeError(f"Invalid Nemotron-H expert padding: {logical}->{internal}")
    return logical, internal


def _model_config(model_chunks: Sequence[Any]) -> Any | None:
    for chunk in model_chunks:
        config = getattr(chunk, "config", None)
        if config is None:
            config = getattr(getattr(chunk, "module", None), "config", None)
        if config is not None:
            return config
    return None


def _padding_sizes_from_hf_config(config: Any) -> tuple[int, int]:
    logical = int(
        (
            config.get("moe_intermediate_size", 0)
            if isinstance(config, dict)
            else getattr(config, "moe_intermediate_size", 0)
        )
        or 0
    )
    if logical <= 0:
        raise RuntimeError("Nemotron-H config is missing moe_intermediate_size")
    return logical, round_up_to_multiple(logical, _MOE_FFN_ALIGNMENT)


@lru_cache(maxsize=8)
def _adapter_base_metadata(base_model: str) -> tuple[int, int, int, str]:
    config_path = Path(base_model) / "config.json"
    if not config_path.exists():
        from huggingface_hub import hf_hub_download

        config_path = Path(hf_hub_download(base_model, "config.json"))
    source = json.loads(config_path.read_text(encoding="utf-8"))
    config = source.get("text_config") or source
    logical, internal = _padding_sizes_from_hf_config(config)
    experts = int(config.get("n_routed_experts", 0) or 0)
    if experts <= 0:
        raise RuntimeError("Nemotron-H config is missing n_routed_experts")
    prefix = (
        _ART_LORA_LAYER_PREFIX
        if source.get("auto_map")
        else _TRANSFORMERS_LORA_LAYER_PREFIX
    )
    return logical, internal, experts, prefix


def _external_lora_layer_prefix(adapter_config: dict[str, Any]) -> str:
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model:
        raise RuntimeError(
            "Nemotron-H LoRA conversion requires base_model_name_or_path"
        )
    return _adapter_base_metadata(base_model)[3]


def _replace_lora_layer_prefix(
    tensors: dict[str, torch.Tensor],
    *,
    source: str,
    target: str,
) -> dict[str, torch.Tensor]:
    return {
        target + key.removeprefix(source) if key.startswith(source) else key: tensor
        for key, tensor in tensors.items()
    }


_PACKED_EXPERT_LORA_SLOTS = tuple(
    ExpertPackedLoraSlot(
        source_projection=projection,
        source_lora=lora,
        output_suffix=f"{projection}.{lora}.weight",
        pack_layout="expert_rows",
    )
    for projection in ("up_proj", "down_proj")
    for lora in ("lora_A", "lora_B")
)


def _unpack_expert_lora(
    tensors: dict[str, torch.Tensor],
    *,
    logical: int,
    internal: int,
    experts: int,
) -> dict[str, torch.Tensor] | None:
    suffixes = {
        f".mixer.experts.{slot.output_suffix}": slot
        for slot in _PACKED_EXPERT_LORA_SLOTS
    }
    packed = {
        key: (suffix, slot)
        for key in tensors
        for suffix, slot in suffixes.items()
        if key.endswith(suffix)
    }
    if not packed:
        return None
    if any(".mixer.experts." in key and key not in packed for key in tensors):
        raise RuntimeError("Nemotron-H LoRA mixes packed and per-expert tensors")

    result = {key: value for key, value in tensors.items() if key not in packed}
    for key, (suffix, slot) in packed.items():
        value = tensors[key]
        if value.ndim != 2 or value.shape[0] % experts:
            raise RuntimeError(f"Invalid packed Nemotron-H LoRA tensor: {key}")
        blocks = value.view(experts, value.shape[0] // experts, value.shape[1])
        if slot.source_projection == "up_proj" and slot.source_lora == "lora_B":
            if blocks.shape[1] != internal:
                raise RuntimeError(f"{key}: expected expert width {internal}")
            blocks = blocks[:, :logical].contiguous()
        elif slot.source_projection == "down_proj" and slot.source_lora == "lora_A":
            if blocks.shape[2] != internal:
                raise RuntimeError(f"{key}: expected expert width {internal}")
            blocks = blocks[:, :, :logical].contiguous()
        prefix = key[: -len(suffix)]
        for expert, block in enumerate(blocks):
            result[f"{prefix}.mixer.experts.{expert}.{slot.output_suffix}"] = block
    return result


def _convert_lora_padding(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
    pad: bool,
) -> dict[str, torch.Tensor]:
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model:
        raise RuntimeError(
            "Nemotron-H LoRA conversion requires base_model_name_or_path"
        )
    logical, internal, experts, _ = _adapter_base_metadata(base_model)
    if (
        not pad
        and (
            unpacked := _unpack_expert_lora(
                tensors,
                logical=logical,
                internal=internal,
                experts=experts,
            )
        )
        is not None
    ):
        return unpacked
    axes = {
        key: (
            0
            if key.endswith(".up_proj.lora_B.weight")
            else -1
            if key.endswith(".down_proj.lora_A.weight")
            else None
        )
        for key in tensors
        if ".mixer.experts." in key
    }
    if not any(axis is not None for axis in axes.values()):
        return tensors
    return {
        key: (
            pad_dim_right(value, dim=axis, size=internal)
            if pad
            else trim_dim_right(value, dim=axis, size=logical)
        )
        if (axis := axes.get(key)) is not None
        else value
        for key, value in tensors.items()
    }


def _model_bridge_hf_config(model_bridge: Any) -> Any:
    config = getattr(model_bridge, "hf_config", None)
    if config is None:
        config = getattr(getattr(model_bridge, "hf_pretrained", None), "config", None)
    if config is None:
        raise RuntimeError("Nemotron-H Bridge is missing its HF config")
    return config


def _padded_mapping_registry(
    upstream: Any,
    *,
    logical: int,
    internal: int,
) -> Any:
    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )
    from megatron.bridge.models.conversion.param_mapping import AutoMapping

    class PaddedExpertMapping(AutoMapping):
        def __init__(
            self,
            megatron_param: str,
            hf_param: str,
            axis: int,
            permute_dims: tuple[int, ...] | None = None,
        ) -> None:
            super().__init__(megatron_param, hf_param, permute_dims)
            self.axis = axis

        def resolve(self, captures: tuple[str, ...]) -> Any:
            megatron_param, hf_param = self._resolve_names(captures)
            return type(self)(
                megatron_param,
                cast(str, hf_param),
                self.axis,
                self.permute_dims,
            )

        def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: Any):
            if int(hf_weights.shape[self.axis]) != logical:
                raise RuntimeError(
                    f"{self.hf_param}: expected expert width {logical}, got "
                    f"{tuple(hf_weights.shape)}"
                )
            return super().hf_to_megatron(
                pad_dim_right(hf_weights, dim=self.axis, size=internal),
                megatron_module,
            )

        def megatron_to_hf(self, megatron_weights: Any, megatron_module: Any):
            converted = super().megatron_to_hf(megatron_weights, megatron_module)
            return {
                key: trim_dim_right(value, dim=self.axis, size=logical)
                for key, value in converted.items()
            }

    mappings = []
    found = set()
    for mapping in upstream.mappings:
        name = str(getattr(mapping, "megatron_param", ""))
        axis = _EXPERT_MAPPING_AXES.get(name)
        if axis is None:
            mappings.append(mapping)
            continue
        mappings.append(
            PaddedExpertMapping(
                name,
                cast(str, mapping.hf_param),
                axis,
                getattr(mapping, "permute_dims", None),
            )
        )
        found.add(name)
    if found != set(_EXPERT_MAPPING_AXES):
        raise RuntimeError(f"Nemotron-H expert mappings changed: {sorted(found)}")
    return MegatronMappingRegistry(*mappings)


def _patch_bridge_padding(model_bridge: Any) -> None:
    bridge_type = type(model_bridge)
    mapping_registry = bridge_type.mapping_registry
    if not getattr(mapping_registry, "_art_nemotron_h_padding", False):

        def padded_mapping_registry(self: Any) -> Any:
            logical, internal = _padding_sizes_from_hf_config(
                _model_bridge_hf_config(self)
            )
            return _padded_mapping_registry(
                mapping_registry(self), logical=logical, internal=internal
            )

        setattr(padded_mapping_registry, "_art_nemotron_h_padding", True)
        bridge_type.mapping_registry = padded_mapping_registry

    config_export = bridge_type.megatron_to_hf_config
    if not getattr(config_export, "_art_nemotron_h_padding", False):

        def padded_config_export(cls: type[Any], provider: Any) -> dict[str, Any]:
            del cls
            config = dict(config_export(provider))
            config["moe_intermediate_size"] = int(
                getattr(provider, _LOGICAL_MOE_FFN_ATTR)
            )
            return config

        setattr(padded_config_export, "_art_nemotron_h_padding", True)
        bridge_type.megatron_to_hf_config = classmethod(padded_config_export)


def _zero_padded_tensor(
    parameter: torch.nn.Parameter,
    *,
    dim: int,
    start: int,
    end: int,
    grads: bool,
    params: bool,
) -> None:
    tensors = [parameter.data] if params else []
    if grads:
        for value in (parameter.grad, getattr(parameter, "main_grad", None)):
            local = getattr(value, "_local_tensor", None)
            tensor = value if torch.is_tensor(value) else local
            if torch.is_tensor(tensor):
                tensors.append(tensor)
    dim %= parameter.ndim
    for tensor in tensors:
        tensor.narrow(dim, start, end - start).zero_()


def _zero_expert_padding(
    model_chunks: Sequence[Any],
    *,
    grads: bool,
    params: bool,
) -> None:
    config = _model_config(model_chunks)
    if config is None:
        return
    logical, internal = _padding_sizes_from_provider(config)
    if logical == internal:
        return

    from megatron.core.transformer.moe.experts import TEGroupedMLP

    from art.megatron import lora

    etp_size = lora._get_shard_world_size("expert_tp")
    etp_rank = lora._get_shard_rank("expert_tp")
    if internal % etp_size:
        raise RuntimeError(
            f"Padded expert width {internal} does not divide ETP{etp_size}"
        )
    local_size = internal // etp_size
    shard_start = etp_rank * local_size
    start = max(logical, shard_start) - shard_start
    end = min(internal, shard_start + local_size) - shard_start

    with torch.no_grad():
        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, TEGroupedMLP):
                    fc1 = getattr(module.linear_fc1, "linear_fc1", module.linear_fc1)
                    fc2 = getattr(module.linear_fc2, "linear_fc2", module.linear_fc2)
                    for linear, dim in ((fc1, 0), (fc2, 1)):
                        for expert in range(module.num_local_experts):
                            parameter = getattr(linear, f"weight{expert}")
                            if end > start:
                                _zero_padded_tensor(
                                    parameter,
                                    dim=dim,
                                    start=start,
                                    end=end,
                                    grads=grads,
                                    params=params,
                                )
                if not isinstance(module, lora.LoRA):
                    continue
                prefix = module.adapter_model_prefix
                if ".mixer.experts." not in prefix:
                    continue
                if prefix.endswith(".up_proj"):
                    parameter, dim = module.B_T, -1
                elif prefix.endswith(".down_proj"):
                    parameter, dim = module.A_T, -2
                else:
                    continue
                zero_lora_padding(
                    parameter,
                    dim=dim,
                    logical=logical,
                    internal=internal,
                    components=(internal,),
                    grads=grads,
                    params=params,
                )


def _canonicalize_loaded_lora_state(
    state: dict[str, Any],
    model_chunks: Sequence[Any],
) -> dict[str, Any]:
    config = _model_config(model_chunks)
    if config is None:
        return state
    logical, internal = _padding_sizes_from_provider(config)
    if logical == internal:
        return state
    result = dict(state)
    for key, value in state.items():
        if not torch.is_tensor(value) or ".mixer.experts." not in key:
            continue
        dim = (
            0
            if key.endswith(".up_proj.lora_B.weight")
            else -1
            if key.endswith(".down_proj.lora_A.weight")
            else None
        )
        if dim is None:
            continue
        if value.shape[dim] != internal:
            raise RuntimeError(
                f"{key}: expected padded expert width {internal}, got {tuple(value.shape)}"
            )
        result[key] = value.clone()
        result[key].narrow(dim, logical, internal - logical).zero_()
    return result


def _check_mixed_precision(model_chunks: Sequence[Any], *, mark: bool) -> None:
    from megatron.core.ssm.mamba_mixer import MambaMixer
    from megatron.core.transformer.moe.router import TopKRouter

    modules = {
        id(module): module for chunk in model_chunks for module in chunk.modules()
    }.values()
    mixer_count = router_count = 0
    for module in modules:
        if isinstance(module, MambaMixer):
            mixer_count += 1
            observed = tuple(
                getattr(module, name).dtype for name in ("A_log", "D", "dt_bias")
            )
            expected = (torch.float32, torch.float32, module.config.params_dtype)
            if observed != expected:
                raise RuntimeError(f"Nemotron-H Mamba dtypes changed: {observed}")
            if mark:
                module._keep_fp32_parameters = ("A_log", "D")
            if getattr(module, "_keep_fp32_parameters", None) != ("A_log", "D"):
                raise RuntimeError("Nemotron-H Mamba FP32 markers changed")
        elif isinstance(module, TopKRouter) and module.enable_expert_bias:
            router_count += 1
            expert_bias = module._buffers.get("expert_bias")
            if (
                not isinstance(expert_bias, torch.Tensor)
                or expert_bias.dtype != torch.float32
            ):
                raise RuntimeError("Nemotron-H router expert bias must be FP32")
            if mark:
                module._keep_fp32_buffers = ("expert_bias",)
            if getattr(module, "_keep_fp32_buffers", None) != ("expert_bias",):
                raise RuntimeError("Nemotron-H router FP32 marker changed")
    if not mixer_count:
        raise RuntimeError("Nemotron-H mixed-precision topology changed")


class NemotronHHandler(DefaultMoeHandler):
    key = "nemotron_h_moe"
    has_recurrent_layers = True
    native_vllm_lora_status = "validated"
    # Nemotron-3-Nano ships its modeling code with the checkpoint, and the
    # identity LoRA layer names depend on that implementation.
    trust_remote_code = True

    def identity_lora_model_config(self, base_config: Any) -> Any:
        model_config = copy(base_config)
        model_config.model_type = "art_nemotron_h_identity_lora"
        return model_config

    def identity_lora_model_context(self) -> AbstractContextManager[None]:
        return _identity_lora_model_context()

    def _identity_lora_parameter_suffixes(
        self, target_modules: list[str]
    ) -> tuple[str, ...]:
        suffixes = list(super()._identity_lora_parameter_suffixes(target_modules))
        targets = set(target_modules)
        if "in_proj" in targets:
            suffixes.append("mixer.in_proj.weight")
        if "out_proj" in targets:
            suffixes.append("mixer.out_proj.weight")
        return tuple(dict.fromkeys(suffixes))

    def patch_bridge(self, bridge: Any) -> None:
        model_bridge = getattr(bridge, "_model_bridge", None)
        if type(model_bridge).__name__ != "NemotronHBridge":
            raise TypeError(
                "Nemotron-H requires Megatron Bridge's native NemotronHBridge, got "
                f"{type(model_bridge).__name__}"
            )
        _patch_bridge_padding(model_bridge)

    def configure_provider_for_runtime(self, provider: Any) -> None:
        if type(provider).__name__ != "HybridModelProvider":
            raise TypeError(
                f"Nemotron-H requires HybridModelProvider, got {type(provider).__name__}"
            )
        if getattr(provider, "virtual_pipeline_model_parallel_size", None) is not None:
            raise ValueError("Nemotron-H does not support virtual pipeline parallelism")
        provider.mtp_num_layers = None
        provider.mtp_hybrid_override_pattern = None
        provider.mtp_loss_scaling_factor = None
        # Router bias belongs to the frozen base model, not the exported LoRA.
        provider.moe_router_bias_update_rate = 0.0
        _configure_moe_padding(provider)
        provider.use_mamba_mem_eff_path = True

    def compile_workaround_config(self, provider: Any) -> CompileWorkaroundConfig:
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(
                provider, ("te_triton_permute_with_mask_map",)
            )
        )

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        install_mamba_prefix_tree_hooks(model_chunks)

    def prepare_model_for_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        _check_mixed_precision(model_chunks, mark=True)

    def validate_model_mixed_precision(self, model_chunks: Sequence[Any]) -> None:
        _check_mixed_precision(model_chunks, mark=False)

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
    ) -> None:
        from megatron.core.ssm.mamba_layer import MambaLayer
        from megatron.core.transformer.transformer_layer import (
            MoETransformerLayer,
            TransformerLayer,
        )

        from art.megatron.lora import (
            wrap_grouped_moe_experts,
            wrap_mamba_mixer,
            wrap_shared_experts_mlp,
            wrap_standard_self_attention,
        )

        heads = int(provider.mamba_num_heads)
        inner = heads * int(provider.mamba_head_dim)
        state = int(provider.mamba_num_groups) * int(provider.mamba_state_dim)
        components = (inner, inner, state, state, heads)
        targets = set(target_modules)
        for chunk in model_chunks:
            for module in chunk.modules():
                if not isinstance(module, (MambaLayer, TransformerLayer)):
                    continue
                prefix = f"base_model.model.backbone.layers.{module.layer_number - 1}"
                if isinstance(module, MambaLayer):
                    wrap_mamba_mixer(
                        module.mixer,
                        adapter_model_prefix=f"{prefix}.mixer",
                        provider=provider,
                        target_modules=targets,
                        component_sizes=components,
                        rank=rank,
                        alpha=alpha,
                    )
                elif isinstance(module, MoETransformerLayer):
                    wrap_grouped_moe_experts(
                        _require_moe_experts(module),
                        adapter_model_prefix=prefix,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        non_gated=True,
                        module_namespace="mixer.experts",
                    )
                    shared = getattr(module.mlp, "shared_experts", None)
                    if shared is not None:
                        wrap_shared_experts_mlp(
                            shared,
                            adapter_model_prefix=prefix,
                            provider=provider,
                            target_modules=targets,
                            rank=rank,
                            alpha=alpha,
                            non_gated=True,
                            module_namespace="mixer.shared_experts",
                        )
                else:
                    wrap_standard_self_attention(
                        module.self_attention,
                        adapter_model_prefix=prefix,
                        provider=provider,
                        target_modules=targets,
                        rank=rank,
                        alpha=alpha,
                        projection_namespace="mixer",
                    )

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from art.megatron.weights.adapter_export import (
            build_mamba_stack_adapter_weights,
        )

        return build_mamba_stack_adapter_weights(model_chunks)

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mixer.experts",
                slots=_PACKED_EXPERT_LORA_SLOTS,
            ),
        )

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors = _convert_lora_padding(
            tensors,
            adapter_config=adapter_config,
            pad=False,
        )
        return (
            _replace_lora_layer_prefix(
                tensors,
                source=_ART_LORA_LAYER_PREFIX,
                target=_external_lora_layer_prefix(adapter_config),
            ),
            adapter_config,
        )

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        tensors = _replace_lora_layer_prefix(
            tensors,
            source=_external_lora_layer_prefix(adapter_config),
            target=_ART_LORA_LAYER_PREFIX,
        )
        return _convert_lora_padding(
            tensors,
            adapter_config=adapter_config,
            pad=True,
        )

    def zero_internal_padding_grads(self, model_chunks: Sequence[Any]) -> None:
        _zero_expert_padding(model_chunks, grads=True, params=False)

    def zero_internal_padding_params(self, model_chunks: Sequence[Any]) -> None:
        _zero_expert_padding(model_chunks, grads=False, params=True)

    def canonicalize_loaded_lora_state(
        self,
        state: dict[str, Any],
        model_chunks: Sequence[Any],
    ) -> dict[str, Any]:
        return _canonicalize_loaded_lora_state(state, model_chunks)

    def build_prefix_tree_model_state(
        self,
        context: PrefixTreeModelStateContext,
    ) -> dict[str, Any]:
        tree = parse_recurrent_prefix_tree(context.group_ids, context.parent_ids)
        token_layout = context.attention_token_layout_index
        cp_size = 1 if token_layout is None else len(token_layout.token_counts_by_rank)
        cp_state = context.context_parallel_state
        cp_rank = 0 if cp_state is None else int(cp_state.rank_plan.rank)
        return {
            MAMBA_STATE_KEY: build_mamba_execution_plan(
                tree,
                device=torch.device(context.device),
                cp_rank=cp_rank,
                cp_size=cp_size,
                token_layout=token_layout,
            )
        }

    def get_forward_kwargs(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        del model
        return {
            "attention_mask": kwargs["attention_bias"],
            "packed_seq_params": None,
        }

    def prepare_hf_reference_config(self, config: Any) -> None:
        if int(getattr(config, "num_nextn_predict_layers", 0) or 0):
            config.num_nextn_predict_layers = 0
            if hasattr(config, "mtp_layers_block_type"):
                config.mtp_layers_block_type = []

    def prepare_hf_reference_model_class(self, model_class: type[Any]) -> type[Any]:
        if model_class.__name__ != "NemotronHForCausalLM":
            raise TypeError("Nemotron-H HF reference model class changed")
        strict_fp32 = tuple(
            getattr(model_class, "_keep_in_fp32_modules_strict", ()) or ()
        ) + (
            "*.mixer.A_log",
            "*.mixer.D",
            "*.mixer.gate.e_score_correction_bias",
        )

        def dtype_plan(model: Any, dtype: torch.dtype) -> dict[str, torch.dtype]:
            return {**model_class._get_dtype_plan(model, dtype), "*": dtype}

        return type(
            f"ArtStrictFp32{model_class.__name__}",
            (model_class,),
            {
                "__module__": model_class.__module__,
                "_get_dtype_plan": dtype_plan,
                "_keep_in_fp32_modules_strict": strict_fp32,
            },
        )

    def prepare_hf_reference_model(self, model: Any) -> Any:
        backbone = getattr(model, "backbone", None)
        prefix = "backbone"
        if backbone is None:
            backbone = getattr(model, "model", None)
            prefix = "model"
        if backbone is None:
            raise RuntimeError("Nemotron-H HF backbone changed")
        pattern = str(model.config.hybrid_override_pattern)
        fp32_names = {
            name
            for index, symbol in enumerate(pattern)
            for name in (
                (
                    f"{prefix}.layers.{index}.mixer.A_log",
                    f"{prefix}.layers.{index}.mixer.D",
                )
                if symbol == "M"
                else (f"{prefix}.layers.{index}.mixer.gate.e_score_correction_bias",)
                if symbol == "E"
                else ()
            )
        }
        state = model.state_dict()
        params_dtype = backbone.embeddings.weight.dtype
        invalid = {
            name: tensor.dtype
            for name, tensor in state.items()
            if tensor.is_floating_point()
            and tensor.dtype != (torch.float32 if name in fp32_names else params_dtype)
        }
        if missing := fp32_names - state.keys():
            raise RuntimeError(f"Nemotron-H HF reference state changed: {missing}")
        if invalid:
            raise RuntimeError(f"Nemotron-H HF reference precision changed: {invalid}")
        expected_names = [
            f"{prefix}.layers.{index}.mixer"
            for index, symbol in enumerate(pattern)
            if symbol == "M"
        ]
        mixers = [
            (name, module)
            for name, module in model.named_modules()
            if type(module).__name__ == "NemotronHMamba2Mixer"
        ]
        if [name for name, _ in mixers] != expected_names:
            raise RuntimeError("Nemotron-H HF Mamba topology changed")
        if len({type(module) for _, module in mixers}) != 1 or any(
            "torch_forward" in mixer.__dict__ for _, mixer in mixers
        ):
            raise RuntimeError("Nemotron-H HF Mamba implementation changed")
        return model

    def correctness_precision(self) -> Literal["bf16", "fp32"]:
        return "fp32"

    def correctness_phase_pass_fns(self, oracle_harness: Any) -> dict[str, Any]:
        nonzero = {"typical_abs_scale": 0.0, "candidate_abs_scale": 0.0}
        strict = oracle_harness.MetricThresholdRule(
            limits={"mean_abs_pct": 0.5}, minimums=nonzero
        )
        return {
            "forward": strict,
            "outputs": strict,
            "losses": strict,
            "grads": strict,
            "deltas": strict,
        }

    def correctness_suite_topologies(self, oracle_harness: Any) -> list[Any]:
        oracle, composition = super().correctness_suite_topologies(oracle_harness)
        # TP * CP must divide both the compact fixture's 2 and Nano's 8 groups.
        return [
            oracle,
            composition.model_copy(update={"tp": 1, "dp": 2, "vpp": 1, "sp": False}),
        ]

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        pattern = str(provider.hybrid_layer_pattern).split("/", 1)[0]
        families = []
        for symbol, key in (
            ("M", "mamba_2"),
            ("*", "standard_attention"),
            ("E", "grouped_moe_mlp"),
        ):
            if symbol in pattern:
                families.append(
                    LayerFamilyInstance(
                        key=key,
                        count=pattern.count(symbol),
                        layer_index=pattern.index(symbol),
                    )
                )
        if int(getattr(provider, "moe_shared_expert_intermediate_size", 0) or 0):
            families.append(
                LayerFamilyInstance(
                    key="shared_experts_mlp",
                    count=pattern.count("E"),
                    layer_index=pattern.index("E"),
                )
            )
        return families


NEMOTRON_H_HANDLER = NemotronHHandler()
