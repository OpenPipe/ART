from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from functools import lru_cache
import json
from pathlib import Path
import re
from types import MethodType, SimpleNamespace
from typing import Any, Sequence, cast

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import (
    TERowParallelLinear,
    te_checkpoint,
)
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
import torch

from art.megatron import lora as art_lora
from art.megatron.lora import LoraLayout, SelfAttentionLinearProjLoRA
from art.megatron.model_support.gemma4_parity import active_trace
from art.megatron.model_support.handlers.default_dense import (
    DefaultDenseHandler,
    DefaultMoeHandler,
    _compile_workaround_flags_for_provider,
    _require_dense_mlp,
    _require_moe_experts,
)
from art.megatron.model_support.handlers.qwen3_common import (
    _context_parallel_world_size,
)
from art.megatron.model_support.internal_padding import (
    group_expert_lora_tensors,
)
from art.megatron.model_support.internal_padding import (
    pack_vllm_3d_lora_b as _pack_vllm_3d_lora_b,
)
from art.megatron.model_support.internal_padding import (
    pad_dim_right as _pad_dim_right,
)
from art.megatron.model_support.internal_padding import (
    round_up_to_multiple as _round_up_to_multiple,
)
from art.megatron.model_support.internal_padding import (
    trim_dim_right as _trim_dim_right,
)
from art.megatron.model_support.internal_padding import (
    unpack_vllm_3d_lora_b as _unpack_vllm_3d_lora_b,
)
from art.megatron.model_support.internal_padding import (
    zero_lora_padding as _zero_gemma4_moe_lora_padding_tensor_set,
)
from art.megatron.model_support.internal_padding import (
    zero_ranges as _zero_ranges,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    FlexAttentionCompileCrashConfig,
    LayerFamilyInstance,
)

_GEMMA4_MOE_COMPILE_WORKAROUND_FLAGS = (
    "gemma4_moe_postprocess",
    "gemma4_moe_router_routing",
    "moe_postprocess",
    "te_triton_permute_with_mask_map",
)
_ART_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_up_proj|gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.moe\.experts)\."
    r"(?:(?P<base_layer>base_layer)\.)?(?P<lora>lora_[AB])\.weight$"
)
_VLLM_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.moe\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_ART_PACKED_MOE_KEY_RE = re.compile(
    r"^.*\.mlp\.experts\.(?:base_layer\.)?lora_[AB]\.weight$"
)
_DENSE_MLP_LORA_KEY_RE = re.compile(
    r"(?P<prefix>\.mlp)\.(?P<module>gate_proj|up_proj|down_proj)\."
    r"(?P<lora>lora_[AB])\.weight$"
)
_SHARED_EXPERT_FC1_LORA_A_KEY_RE = re.compile(
    r"^.*\.layers\.(?P<layer>\d+)\.mlp\.(?:shared_experts\.)?"
    r"(?:gate_proj|up_proj)\.lora_A\.weight$"
)
_SELF_ATTN_V_LORA_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.layers\.(?P<layer>\d+)\.self_attn\.)v_proj\."
    r"(?P<suffix>lora_[AB]\.weight)$"
)
_SELF_ATTN_K_LORA_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.layers\.(?P<layer>\d+)\.self_attn\.)k_proj\."
    r"(?P<suffix>lora_[AB]\.weight)$"
)
_MEGATRON_LAYER_RE = re.compile(r"(?:^|\.)layers\.(?P<layer>\d+)\.")
_HF_TEXT_EXPERT_KEY_RE = re.compile(r"(?P<layer>\.layers\.\d+)\.experts")
_GEMMA4_MOE_FFN_ALIGNMENT = 128
_GEMMA4_LOGICAL_MOE_FFN_ATTR = "art_gemma4_logical_moe_ffn_hidden_size"
_GEMMA4_MAPPING_PADDING_ATTR = "_art_gemma4_moe_padding_sizes"


def _gemma4_input_scale(name: str, state: Any) -> torch.Tensor | None:
    if name.endswith(".router.proj.weight"):
        prefix = name.removesuffix(".router.proj.weight")
        scale = state[prefix + ".router.scale"].float()
        return (
            scale
            * (scale.numel() ** -0.5)
            / state[prefix + ".pre_feedforward_layernorm_2.weight"].float()
        )
    if name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")):
        prefix = name.rsplit(".mlp.", 1)[0]
        routed_norm = prefix + ".pre_feedforward_layernorm_2.weight"
        if routed_norm in state:
            return (
                state[prefix + ".pre_feedforward_layernorm.weight"].float()
                / state[routed_norm].float()
            )
    return None


def _uses_native_moe_norms(config: Any) -> bool:
    layout = getattr(config, "_art_lora_layout", None)
    return (
        bool(getattr(config, "num_moe_experts", None))
        and getattr(layout, "expert", None) == "shared_outer"
    )


def _configure_gemma4_training_layers(provider: Any) -> None:
    from megatron.bridge.models.gemma.modeling_gemma4 import (
        Gemma4MoELayer,
        Gemma4TransformerLayer,
    )
    from megatron.core.extensions.transformer_engine import TENorm
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.transformer_layer import TransformerLayer

    # Existing adapters and Adam moments use the fused shared-expert and
    # router weight convention and the TE post-feedforward normalization.
    class TrainingLayer(Gemma4TransformerLayer):
        _forward_mlp = TransformerLayer._forward_mlp

        def __init__(self, config: Any, *args: Any, **kwargs: Any) -> None:
            super().__init__(config, *args, **kwargs)
            norm = dict(
                config=config,
                hidden_size=config.hidden_size,
                eps=config.layernorm_epsilon,
            )
            self.post_ffn_layernorm = TENorm(**norm)
            if isinstance(self.mlp, Gemma4MoELayer):
                self.mlp.post_moe_layernorm = TENorm(**norm)
                self.mlp.post_shared_expert_layernorm = TENorm(**norm)
                self.mlp.router.gating = MethodType(TopKRouter.gating, self.mlp.router)

    base_spec = provider.transformer_layer_spec

    def training_spec(config: Any, vp_stage: int | None = None) -> Any:
        block = base_spec(config, vp_stage=vp_stage)
        # ART selects the layout after provider preparation, before model construction.
        if _uses_native_moe_norms(config):
            return block
        for layer in block.layer_specs:
            layer.module = TrainingLayer
        return block

    provider.transformer_layer_spec = training_spec


def _gemma4_forward_kwargs(model: Any, **kwargs: Any) -> dict[str, Any]:
    attention_bias = kwargs.get("attention_bias")
    from art.megatron.context_parallel.types import ArtContextParallelState

    module = model
    while hasattr(module, "module"):
        module = module.module
    gpt_module = getattr(module, "language_model", module)
    if isinstance(attention_bias, ArtContextParallelState):
        setattr(
            gpt_module,
            "_art_gemma4_rotary_seq_len",
            int(attention_bias.rank_plan.original_seq_len),
        )
    else:
        setattr(gpt_module, "_art_gemma4_rotary_seq_len", None)
    return {"extra_block_kwargs": kwargs}


def _configure_gemma4_moe_internal_padding(provider: Any) -> None:
    if int(getattr(provider, "num_moe_experts", 0) or 0) <= 0:
        return
    logical = int(
        getattr(
            provider,
            _GEMMA4_LOGICAL_MOE_FFN_ATTR,
            getattr(provider, "moe_ffn_hidden_size", 0),
        )
        or 0
    )
    if logical <= 0:
        raise RuntimeError("Gemma 4 MoE provider is missing moe_ffn_hidden_size")
    padded = _round_up_to_multiple(logical, _GEMMA4_MOE_FFN_ALIGNMENT)
    # The external Gemma4 contract remains `logical`; Megatron uses `padded`
    # internally so TE CUTLASS grouped GEMM stays off the cuBLAS cache path.
    setattr(provider, _GEMMA4_LOGICAL_MOE_FFN_ATTR, logical)
    provider.moe_ffn_hidden_size = padded


def _gemma4_moe_padding_sizes_from_provider(provider: Any) -> tuple[int, int]:
    logical = int(
        getattr(
            provider,
            _GEMMA4_LOGICAL_MOE_FFN_ATTR,
            getattr(provider, "moe_ffn_hidden_size", 0),
        )
        or 0
    )
    internal = int(getattr(provider, "moe_ffn_hidden_size", 0) or 0)
    if logical <= 0 or internal <= 0 or internal < logical:
        raise RuntimeError(
            f"Invalid Gemma 4 MoE padding sizes: logical={logical} internal={internal}"
        )
    return logical, internal


def _gemma4_moe_padding_sizes_from_module(module: Any) -> tuple[int, int] | None:
    config = getattr(module, "config", None)
    if config is None:
        return None
    return _gemma4_moe_padding_sizes_from_provider(config)


def _gemma4_moe_padding_sizes_from_hf_config(
    hf_config: Any | None,
) -> tuple[int, int] | None:
    text_config = getattr(hf_config, "text_config", hf_config)
    if not bool(getattr(text_config, "enable_moe_block", False)):
        return None
    logical = int(getattr(text_config, "moe_intermediate_size", 0) or 0)
    if logical <= 0:
        return None
    return logical, _round_up_to_multiple(logical, _GEMMA4_MOE_FFN_ALIGNMENT)


def _mapping_gemma4_moe_padding_sizes(
    mapping: Any,
    megatron_module: Any | None,
) -> tuple[int, int] | None:
    if megatron_module is not None:
        return _gemma4_moe_padding_sizes_from_module(megatron_module)
    return getattr(mapping, _GEMMA4_MAPPING_PADDING_ATTR, None)


def _copy_gemma4_mapping_padding(source: Any, target: Any) -> Any:
    if hasattr(source, _GEMMA4_MAPPING_PADDING_ATTR):
        setattr(
            target,
            _GEMMA4_MAPPING_PADDING_ATTR,
            getattr(source, _GEMMA4_MAPPING_PADDING_ATTR),
        )
    return target


def _set_gemma4_mapping_padding(
    mapping: Any,
    padding_sizes: tuple[int, int] | None,
) -> Any:
    if padding_sizes is not None:
        setattr(mapping, _GEMMA4_MAPPING_PADDING_ATTR, padding_sizes)
    return mapping


def _gemma4_moe_padding_sizes_from_adapter_config(
    adapter_config: dict[str, Any],
) -> tuple[int, int] | None:
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model:
        raise RuntimeError("Gemma 4 LoRA conversion requires base_model_name_or_path")
    config = _gemma4_text_config_dict(base_model)
    if not bool(config.get("enable_moe_block", False)):
        return None
    logical = int(config.get("moe_intermediate_size", 0) or 0)
    if logical <= 0:
        raise RuntimeError(
            f"Gemma 4 MoE config is missing moe_intermediate_size: {base_model}"
        )
    return logical, _round_up_to_multiple(logical, _GEMMA4_MOE_FFN_ALIGNMENT)


def _pad_gemma4_gate_up_dim0(
    tensor: torch.Tensor,
    *,
    logical: int,
    internal: int,
) -> torch.Tensor:
    if logical == internal:
        return tensor.contiguous()
    if int(tensor.shape[0]) != 2 * logical:
        raise RuntimeError(
            "Expected Gemma 4 gate/up logical dim "
            f"{2 * logical}, got {tuple(tensor.shape)}"
        )
    gate, up = torch.split(tensor, logical, dim=0)
    return torch.cat(
        [
            _pad_dim_right(gate, dim=0, size=internal),
            _pad_dim_right(up, dim=0, size=internal),
        ],
        dim=0,
    ).contiguous()


def _trim_gemma4_gate_up_dim0(
    tensor: torch.Tensor,
    *,
    logical: int,
    internal: int,
) -> torch.Tensor:
    if logical == internal:
        return tensor.contiguous()
    if int(tensor.shape[0]) != 2 * internal:
        raise RuntimeError(
            "Expected Gemma 4 gate/up internal dim "
            f"{2 * internal}, got {tuple(tensor.shape)}"
        )
    return torch.cat(
        [
            tensor.narrow(0, 0, logical),
            tensor.narrow(0, internal, logical),
        ],
        dim=0,
    ).contiguous()


def _trim_gemma4_gate_up_weight_from_internal(
    tensor: torch.Tensor,
    *,
    logical: int,
    internal: int,
) -> torch.Tensor:
    if logical == internal:
        return tensor.contiguous()
    if tensor.ndim == 3 and int(tensor.shape[0]) == 2:
        return torch.stack(
            [
                _trim_dim_right(tensor[0], dim=0, size=logical),
                _trim_dim_right(tensor[1], dim=0, size=logical),
            ],
            dim=0,
        ).contiguous()
    return _trim_gemma4_gate_up_dim0(tensor, logical=logical, internal=internal)


def _gemma4_down_padding_axis(shape: Sequence[int], *, internal: int) -> int:
    matches = [index for index, size in enumerate(shape) if int(size) == internal]
    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one Gemma 4 down-proj internal dim "
            f"{internal}, got {tuple(shape)}"
        )
    return matches[0]


def _pad_gemma4_down_weight_to_internal(
    tensor: torch.Tensor,
    *,
    axis: int,
    internal: int,
) -> torch.Tensor:
    return _pad_dim_right(tensor, dim=axis, size=internal)


def _trim_gemma4_down_weight_from_internal(
    tensor: torch.Tensor,
    *,
    logical: int,
    internal: int,
) -> torch.Tensor:
    return _trim_dim_right(
        tensor,
        dim=_gemma4_down_padding_axis(tensor.shape, internal=internal),
        size=logical,
    )


def _trim_gemma4_moe_lora_for_vllm(
    key: str,
    tensor: torch.Tensor,
    *,
    adapter_config: dict[str, Any],
) -> torch.Tensor:
    sizes = _gemma4_moe_padding_sizes_from_adapter_config(adapter_config)
    if sizes is None:
        return tensor.contiguous()
    logical, internal = sizes
    if _SHARED_KEY.match(key):
        if key.endswith((".w1.lora_B.weight", ".w3.lora_B.weight")):
            return _trim_dim_right(tensor, dim=-2, size=logical)
        if key.endswith(".w2.lora_A.weight"):
            return _trim_dim_right(tensor, dim=-1, size=logical)
    fused_match = _VLLM_MOE_KEY_RE.match(key)
    if fused_match is not None:
        base_layer = "base_layer." if fused_match.group("base_layer") else ""
        slot = f"{base_layer}{fused_match.group('lora')}"
        if slot == "base_layer.lora_B":
            return _trim_gemma4_gate_up_dim0(
                tensor,
                logical=logical,
                internal=internal,
            )
        if slot == "lora_A":
            return _trim_dim_right(tensor, dim=-1, size=logical)
    expert_match = _VLLM_MOE_EXPERT_KEY_RE.match(key)
    if expert_match is not None:
        module = expert_match.group("module")
        lora = expert_match.group("lora")
        if module in {"gate_proj", "up_proj"} and lora == "lora_B":
            return _trim_dim_right(tensor, dim=0, size=logical)
        if module == "down_proj" and lora == "lora_A":
            return _trim_dim_right(tensor, dim=-1, size=logical)
    return tensor.contiguous()


def _pad_gemma4_moe_lora_for_art(
    key: str,
    tensor: torch.Tensor,
    *,
    adapter_config: dict[str, Any],
) -> torch.Tensor:
    sizes = _gemma4_moe_padding_sizes_from_adapter_config(adapter_config)
    if sizes is None:
        return tensor.contiguous()
    logical, internal = sizes
    match = _ART_MOE_EXPERT_KEY_RE.match(key)
    if match is None:
        return tensor.contiguous()
    module = match.group("module")
    lora = match.group("lora")
    if module in {"gate_proj", "up_proj"} and lora == "lora_B":
        return _pad_dim_right(tensor, dim=-2, size=internal)
    if module == "gate_up_proj" and lora == "lora_B":
        return _pad_gemma4_gate_up_dim0(tensor, logical=logical, internal=internal)
    if module == "down_proj" and lora == "lora_A":
        return _pad_dim_right(tensor, dim=-1, size=internal)
    return tensor.contiguous()


def _zero_gemma4_moe_lora_padding(
    model_chunks: Sequence[Any],
    *,
    grads: bool,
    params: bool,
) -> None:
    if not grads and not params:
        return
    with torch.no_grad():
        for chunk in model_chunks:
            config = getattr(chunk, "config", None)
            if config is None:
                config = getattr(getattr(chunk, "module", None), "config", None)
            if config is None:
                continue
            logical, internal = _gemma4_moe_padding_sizes_from_provider(config)
            if logical == internal:
                continue
            for module in chunk.modules():
                prefix = getattr(module, "adapter_model_prefix", None)
                if not isinstance(prefix, str) or ".mlp.experts." not in prefix:
                    continue
                if prefix.endswith((".gate_up_proj", ".gate_proj", ".up_proj")):
                    factor, dim = "B_T", -1
                elif prefix.endswith(".down_proj"):
                    factor, dim = "A_T", -2
                else:
                    continue
                slots = getattr(module, "_slot_modules", {})
                for site in (module, *slots.values()):
                    param = getattr(site, factor, None)
                    if param is not None:
                        _zero_gemma4_moe_lora_padding_tensor_set(
                            param,
                            dim=dim,
                            logical=logical,
                            internal=internal,
                            components=(internal, internal)
                            if prefix.endswith(".gate_up_proj")
                            else (internal,),
                            grads=grads,
                            params=params,
                        )


def _gemma4_moe_padding_sizes_from_model_chunks(
    model_chunks: Sequence[Any],
) -> tuple[int, int] | None:
    for chunk in model_chunks:
        config = getattr(chunk, "config", None)
        if config is None:
            config = getattr(getattr(chunk, "module", None), "config", None)
        if config is None:
            continue
        return _gemma4_moe_padding_sizes_from_provider(config)
    return None


def _zero_gemma4_moe_lora_padding_state_tensor(
    key: str,
    tensor: torch.Tensor,
    *,
    logical: int,
    internal: int,
) -> torch.Tensor:
    result = tensor.clone().contiguous()
    match = _ART_MOE_EXPERT_KEY_RE.match(key)
    if match is not None:
        module = match.group("module")
        lora = match.group("lora")
        if module == "gate_up_proj" and lora == "lora_B":
            if int(result.shape[0]) != 2 * internal:
                raise RuntimeError(
                    f"{key}: expected Gemma 4 gate/up LoRA-B dim {2 * internal}, "
                    f"got {tuple(result.shape)}"
                )
            _zero_ranges(
                result,
                dim=0,
                ranges=((logical, internal), (internal + logical, 2 * internal)),
            )
        elif module in {"gate_proj", "up_proj"} and lora == "lora_B":
            if result.shape[-2] != internal:
                raise RuntimeError(
                    f"{key}: expected Gemma 4 gate/up LoRA-B dim {internal}"
                )
            _zero_ranges(result, dim=-2, ranges=((logical, internal),))
        elif module == "down_proj" and lora == "lora_A":
            if int(result.shape[-1]) != internal:
                raise RuntimeError(
                    f"{key}: expected Gemma 4 down LoRA-A dim {internal}, "
                    f"got {tuple(result.shape)}"
                )
            _zero_ranges(result, dim=-1, ranges=((logical, internal),))
        return result
    if _ART_PACKED_MOE_KEY_RE.match(key):
        if key.endswith(".base_layer.lora_B.weight"):
            if int(result.shape[0]) != 2 * internal:
                raise RuntimeError(
                    f"{key}: expected Gemma 4 packed gate/up LoRA-B dim "
                    f"{2 * internal}, got {tuple(result.shape)}"
                )
            _zero_ranges(
                result,
                dim=0,
                ranges=((logical, internal), (internal + logical, 2 * internal)),
            )
        elif key.endswith(".lora_A.weight") and not key.endswith(
            ".base_layer.lora_A.weight"
        ):
            if int(result.shape[-1]) != internal:
                raise RuntimeError(
                    f"{key}: expected Gemma 4 packed down LoRA-A dim {internal}, "
                    f"got {tuple(result.shape)}"
                )
            _zero_ranges(result, dim=-1, ranges=((logical, internal),))
    return result


def _canonicalize_gemma4_loaded_lora_state(
    state: dict[str, Any],
    model_chunks: Sequence[Any],
) -> dict[str, Any]:
    sizes = _gemma4_moe_padding_sizes_from_model_chunks(model_chunks)
    if sizes is None:
        return state
    logical, internal = sizes
    if logical == internal:
        return state
    return {
        key: _zero_gemma4_moe_lora_padding_state_tensor(
            key,
            value,
            logical=logical,
            internal=internal,
        )
        if torch.is_tensor(value)
        else value
        for key, value in state.items()
    }


def _gemma4_output_layer_forward(
    output_layer: Any,
    input_: torch.Tensor,
    weight: torch.Tensor | None = None,
    runtime_gather_output: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from megatron.bridge.models.gemma.modeling_gemma4 import (
        Gemma4OutputLayer,
        _logit_softcapping,
    )
    from megatron.core.tensor_parallel.mappings import (
        copy_to_tensor_model_parallel_region,
        gather_from_sequence_parallel_region,
        gather_from_tensor_model_parallel_region,
    )

    # Bridge adds Gemma4OutputLayer as a mixin above the vocabulary projection.
    # Skip just that mixin so the base and adapter pass through tanh together.
    logits, bias = super(Gemma4OutputLayer, output_layer).forward(
        input_, weight=weight, runtime_gather_output=runtime_gather_output, **kwargs
    )
    group = getattr(output_layer, "tp_group", None)
    parallel = group is not None and group.size() > 1
    if parallel:
        if output_layer.sequence_parallel:
            input_ = gather_from_sequence_parallel_region(input_, group=group)
        elif not getattr(output_layer, "disable_grad_reduce", False):
            # Selective projection already reduces through its earlier SP gather.
            input_ = copy_to_tensor_model_parallel_region(input_, group=group)
    delta = output_layer.lm_head_lora(input_)
    gather = (
        output_layer.gather_output
        if runtime_gather_output is None
        else runtime_gather_output
    )
    if parallel and gather:
        delta = gather_from_tensor_model_parallel_region(delta, group=group)
    logits = logits + delta.to(dtype=logits.dtype)
    return _logit_softcapping(logits, output_layer.config.final_logit_softcapping), bias


def _apply_gemma4_lm_head_lora(
    model_chunks: Sequence[Any],
    *,
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None,
) -> None:
    from art.megatron.training.model_chunks import unwrap_language_model

    for chunk in model_chunks:
        model = unwrap_language_model(chunk)
        output = getattr(model, "output_layer", None)
        if (
            output is None
            or hasattr(output, "lm_head_lora")
            or hasattr(output, "_stark_unembed")
        ):
            continue
        source = output
        if getattr(output, "weight", None) is None:
            # On a tied, single-stage GPT the base weight is supplied at forward
            # time. Only borrow its geometry, never register a second parameter.
            source = SimpleNamespace(
                weight=model.shared_embedding_or_output_weight(),
                tp_group=output.tp_group,
            )
        adapter = art_lora.build_lm_head_lora(
            source,
            adapter_model_prefix="base_model.model.lm_head",
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )
        if adapter is None:
            raise ValueError(
                "Gemma 4 lm_head LoRA requires a vocabulary projection weight"
            )
        output.lm_head_lora = adapter
        output.forward = MethodType(_gemma4_output_layer_forward, output)


class _Gemma4TokenizerMixin:
    def configure_tokenizer(
        self,
        tokenizer: Any,
        *,
        internal_config: Any,
    ) -> Any:
        if not any(
            internal_config.get(key) is not None
            for key in ("chat_template", "chat_template_path")
        ):
            from art.utils.chat_template import TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR

            setattr(tokenizer, TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR, True)
        return tokenizer


class Gemma4MoeHandler(_Gemma4TokenizerMixin, DefaultMoeHandler):
    key = "gemma4_moe"
    supports_lora_layout = True
    is_moe = True
    native_vllm_lora_status = "validated"

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def get_forward_kwargs(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        return _gemma4_forward_kwargs(model, **kwargs)

    def _identity_lora_parameter_suffixes(
        self,
        target_modules: list[str],
    ) -> tuple[str, ...]:
        suffixes = list(super()._identity_lora_parameter_suffixes(target_modules))
        target_set = set(target_modules)
        if {"experts", "gate_proj", "up_proj"} & target_set:
            suffixes.append("experts.gate_up_proj")
        if {"experts", "down_proj"} & target_set:
            suffixes.append("experts.down_proj")
        return tuple(dict.fromkeys(suffixes))

    def configure_provider_for_runtime(self, provider: Any) -> None:
        _configure_gemma4_moe_internal_padding(provider)
        _configure_gemma4_training_layers(provider)
        _patch_gemma4_rotary_for_hf_proportional()
        _patch_gemma4_qkv_for_hf_tied_value()
        _patch_gemma4_attention_forward_rotary_selection()
        window_size = int(getattr(provider, "window_size", 1024))
        _install_gemma4_flex_core_attention_wrapper(provider)
        provider.art_flex_sliding_windows = (window_size,)
        provider.art_flex_head_dims_by_window = {
            None: int(getattr(provider, "global_head_dim", provider.kv_channels)),
            window_size: int(provider.kv_channels),
        }
        provider.moe_shared_expert_overlap = False

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        _install_gemma4_preprocess_patch(model_chunks)
        _install_gemma4_full_recompute_patch(model_chunks)

    def zero_internal_padding_grads(self, model_chunks: Sequence[Any]) -> None:
        _zero_gemma4_moe_lora_padding(model_chunks, grads=True, params=False)

    def zero_internal_padding_params(self, model_chunks: Sequence[Any]) -> None:
        _zero_gemma4_moe_lora_padding(model_chunks, grads=False, params=True)

    def canonicalize_loaded_lora_state(
        self,
        state: dict[str, Any],
        model_chunks: Sequence[Any],
    ) -> dict[str, Any]:
        return _canonicalize_gemma4_loaded_lora_state(state, model_chunks)

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        if int(getattr(provider, "num_moe_experts", 0) or 0) <= 0:
            raise TypeError("Gemma 4 MoE handler received a dense provider")
        sliding_count, global_count = _gemma4_attention_pattern(provider)
        families = [
            LayerFamilyInstance(key="gemma4_sliding_attention", layer_index=0),
            LayerFamilyInstance(key="grouped_moe_mlp", layer_index=0),
        ]
        if global_count > 0:
            families.append(
                LayerFamilyInstance(
                    key="gemma4_global_attention",
                    layer_index=sliding_count,
                )
            )
        if int(getattr(provider, "moe_shared_expert_intermediate_size", 0) or 0) > 0:
            families.append(
                LayerFamilyInstance(key="shared_experts_mlp", layer_index=0)
            )
        return families

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.transformer.moe.token_dispatcher import (
            MoEAlltoAllTokenDispatcher,
        )
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.lora import (
            _adapter_model_prefix,
            _is_language_transformer_layer_name,
            wrap_grouped_moe_experts,
            wrap_shared_experts_mlp,
            wrap_standard_self_attention,
        )

        target_set = set(target_modules)
        if "lm_head" in target_set:
            _apply_gemma4_lm_head_lora(
                model_chunks, rank=rank, alpha=alpha, lora_layout=lora_layout
            )
        for chunk in model_chunks:
            for module_name, module in chunk.named_modules():
                if not isinstance(module, TransformerLayer):
                    continue
                if not _is_language_transformer_layer_name(module_name):
                    continue
                adapter_model_prefix = _adapter_model_prefix(module)
                if not isinstance(module.self_attention, SelfAttention):
                    raise TypeError(
                        "Gemma 4 expected a SelfAttention module, got "
                        f"{type(module.self_attention)}"
                    )
                attention_provider = _attention_provider_for_layer(provider, module)
                qkv_targets = (
                    {"q_proj", "k_proj", "v_proj"}
                    if not target_set
                    else target_set & {"q_proj", "k_proj", "v_proj"}
                )
                if qkv_targets:
                    wrap_standard_self_attention(
                        module.self_attention,
                        adapter_model_prefix=adapter_model_prefix,
                        provider=attention_provider,
                        target_modules=qkv_targets,
                        rank=rank,
                        alpha=alpha,
                    )
                if (
                    not target_set or {"q_proj", "k_proj", "v_proj"} & target_set
                ) and _is_gemma4_global_layer(int(module.layer_number), provider):
                    _tie_global_value_lora_to_key(module.self_attention)
                _wrap_gemma4_attention_output_lora(
                    module.self_attention,
                    adapter_model_prefix=adapter_model_prefix,
                    provider=attention_provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                )
                shared_outer = (
                    lora_layout is not None and lora_layout.expert == "shared_outer"
                )
                # EP=1 uses TE's chunk-sort autograd function, which Dynamo
                # cannot trace during recompute. Leave HybridEP untouched.
                dispatcher = getattr(module.mlp, "token_dispatcher", None)
                if (
                    shared_outer
                    and isinstance(dispatcher, MoEAlltoAllTokenDispatcher)
                    and dispatcher.ep_size == 1
                ):
                    dispatcher.dispatch_postprocess = torch.compiler.disable(
                        dispatcher.dispatch_postprocess
                    )
                    dispatcher.combine_preprocess = torch.compiler.disable(
                        dispatcher.combine_preprocess
                    )
                expert_targets = target_set
                if shared_outer and "experts" in target_set:
                    expert_targets = target_set | {"gate_proj", "up_proj", "down_proj"}
                wrap_grouped_moe_experts(
                    _require_moe_experts(module),
                    adapter_model_prefix=adapter_model_prefix,
                    target_modules=expert_targets,
                    fused_gate_up=not shared_outer,
                    lora_layout=lora_layout,
                    rank=rank,
                    alpha=alpha,
                )
                shared_experts = getattr(module.mlp, "shared_experts", None)
                if shared_experts is not None:
                    wrap_shared_experts_mlp(
                        shared_experts,
                        adapter_model_prefix=adapter_model_prefix,
                        provider=provider,
                        target_modules=target_set,
                        rank=rank,
                        alpha=alpha,
                    )

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.lora import _is_language_transformer_layer_name
        from art.megatron.weights.adapter_export import (
            add_grouped_moe_adapter_weights,
            add_lm_head_adapter_weights,
            add_shared_experts_adapter_weights,
            add_standard_self_attention_adapter_weights,
            layer_base_prefix,
        )

        adapter_weights_by_base: dict[str, list[Any]] = {}
        for chunk in model_chunks:
            for module_name, module in chunk.named_modules():
                if not isinstance(module, TransformerLayer):
                    continue
                if not _is_language_transformer_layer_name(module_name):
                    continue
                layer_prefix = layer_base_prefix(module, module_name=module_name)
                add_standard_self_attention_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    self_attention=module.self_attention,
                )
                add_grouped_moe_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    experts=_require_moe_experts(module),
                )
                shared_experts = getattr(module.mlp, "shared_experts", None)
                if shared_experts is not None:
                    add_shared_experts_adapter_weights(
                        adapter_weights_by_base,
                        layer_prefix=layer_prefix,
                        shared_experts=shared_experts,
                    )
        add_lm_head_adapter_weights(adapter_weights_by_base, model_chunks=model_chunks)
        return adapter_weights_by_base

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return _to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _from_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mlp.experts",
                slots=(
                    *(
                        ExpertPackedLoraSlot(
                            source_projection=module,
                            source_lora=factor,
                            output_suffix=f"{slot}.{factor}.weight",
                            pack_layout="compact_expert_3d",
                        )
                        for module, slot in (("gate_proj", "w1"), ("up_proj", "w3"))
                        for factor in ("lora_A", "lora_B")
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_A",
                        output_suffix="base_layer.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_B",
                        output_suffix="base_layer.lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_A",
                        output_suffix="lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_B",
                        output_suffix="lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                ),
            ),
        )

    def compile_workaround_config(
        self,
        provider: Any,
    ) -> CompileWorkaroundConfig:
        if bool(getattr(provider, "moe_shared_expert_overlap", False)):
            return CompileWorkaroundConfig(
                shared_expert_state="shared_expert_overlap",
                disable_compile=True,
            )
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(
                provider,
                _GEMMA4_MOE_COMPILE_WORKAROUND_FLAGS,
            ),
            shared_expert_state="shared_experts",
            disable_compile=False,
        )

    def flex_attention_compile_crash_config(
        self,
        provider: Any,
    ) -> FlexAttentionCompileCrashConfig:
        return _gemma4_flex_attention_compile_crash_config(provider)


GEMMA4_MOE_HANDLER = Gemma4MoeHandler()


class Gemma4DenseHandler(_Gemma4TokenizerMixin, DefaultDenseHandler):
    key = "gemma4_dense"
    supports_lora_layout = True
    native_vllm_lora_status = "validated"

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def configure_provider_for_runtime(self, provider: Any) -> None:
        _configure_gemma4_training_layers(provider)
        provider.moe_shared_expert_overlap = False
        _patch_gemma4_rotary_for_hf_proportional()
        _patch_gemma4_qkv_for_hf_tied_value()
        _patch_gemma4_attention_forward_rotary_selection()
        window_size = int(getattr(provider, "window_size", 1024))
        _install_gemma4_flex_core_attention_wrapper(provider)
        provider.art_flex_sliding_windows = (window_size,)
        provider.art_flex_head_dims_by_window = {
            None: int(getattr(provider, "global_head_dim", provider.kv_channels)),
            window_size: int(provider.kv_channels),
        }

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        _install_gemma4_preprocess_patch(model_chunks)
        _install_gemma4_full_recompute_patch(model_chunks)

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        if int(getattr(provider, "num_moe_experts", 0) or 0) > 0:
            raise TypeError("Gemma 4 dense handler received a MoE provider")
        sliding_count, global_count = _gemma4_attention_pattern(provider)
        families = [
            LayerFamilyInstance(key="gemma4_sliding_attention", layer_index=0),
            LayerFamilyInstance(key="dense_mlp", layer_index=0),
        ]
        if global_count > 0:
            families.append(
                LayerFamilyInstance(
                    key="gemma4_global_attention",
                    layer_index=sliding_count,
                )
            )
        return families

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.lora import (
            _adapter_model_prefix,
            _is_language_transformer_layer_name,
            wrap_dense_mlp,
            wrap_standard_self_attention,
        )

        target_set = set(target_modules)
        if "lm_head" in target_set:
            _apply_gemma4_lm_head_lora(
                model_chunks, rank=rank, alpha=alpha, lora_layout=lora_layout
            )
        for chunk in model_chunks:
            for module_name, module in chunk.named_modules():
                if not isinstance(module, TransformerLayer):
                    continue
                if not _is_language_transformer_layer_name(module_name):
                    continue
                adapter_model_prefix = _adapter_model_prefix(module)
                if not isinstance(module.self_attention, SelfAttention):
                    raise TypeError(
                        "Gemma 4 expected a SelfAttention module, got "
                        f"{type(module.self_attention)}"
                    )
                attention_provider = _attention_provider_for_layer(provider, module)
                qkv_targets = (
                    {"q_proj", "k_proj", "v_proj"}
                    if not target_set
                    else target_set & {"q_proj", "k_proj", "v_proj"}
                )
                if qkv_targets:
                    wrap_standard_self_attention(
                        module.self_attention,
                        adapter_model_prefix=adapter_model_prefix,
                        provider=attention_provider,
                        target_modules=qkv_targets,
                        rank=rank,
                        alpha=alpha,
                    )
                if (
                    not target_set or {"q_proj", "k_proj", "v_proj"} & target_set
                ) and _is_gemma4_global_layer(int(module.layer_number), provider):
                    _tie_global_value_lora_to_key(module.self_attention)
                _wrap_gemma4_attention_output_lora(
                    module.self_attention,
                    adapter_model_prefix=adapter_model_prefix,
                    provider=attention_provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                )
                _require_dense_mlp(module)
                wrap_dense_mlp(
                    module.mlp,
                    adapter_model_prefix=adapter_model_prefix,
                    provider=provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                )

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.lora import _is_language_transformer_layer_name
        from art.megatron.weights.adapter_export import (
            add_dense_mlp_adapter_weights,
            add_lm_head_adapter_weights,
            add_standard_self_attention_adapter_weights,
            layer_base_prefix,
        )

        adapter_weights_by_base: dict[str, list[Any]] = {}
        for chunk in model_chunks:
            for module_name, module in chunk.named_modules():
                if not isinstance(module, TransformerLayer):
                    continue
                if not _is_language_transformer_layer_name(module_name):
                    continue
                layer_prefix = layer_base_prefix(module, module_name=module_name)
                _require_dense_mlp(module)
                add_standard_self_attention_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    self_attention=module.self_attention,
                )
                add_dense_mlp_adapter_weights(
                    adapter_weights_by_base,
                    layer_prefix=layer_prefix,
                    mlp=module.mlp,
                )
        add_lm_head_adapter_weights(adapter_weights_by_base, model_chunks=model_chunks)
        return adapter_weights_by_base

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        transformed = {_to_vllm_key(key): tensor for key, tensor in tensors.items()}
        if len(transformed) != len(tensors):
            raise RuntimeError("Duplicate Gemma 4 LoRA tensor after vLLM conversion")
        return (
            _add_gemma4_k_eq_v_v_lora_tensors(
                transformed,
                adapter_config=adapter_config,
            ),
            adapter_config,
        )

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _drop_gemma4_k_eq_v_v_lora_tensors(
            dict(tensors),
            adapter_config=adapter_config,
        )

    def compile_workaround_config(
        self,
        provider: Any,
    ) -> CompileWorkaroundConfig:
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(provider),
            shared_expert_state="none",
            disable_compile=False,
        )

    def flex_attention_compile_crash_config(
        self,
        provider: Any,
    ) -> FlexAttentionCompileCrashConfig:
        return _gemma4_flex_attention_compile_crash_config(provider)

    def get_forward_kwargs(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        return _gemma4_forward_kwargs(model, **kwargs)


GEMMA4_DENSE_HANDLER = Gemma4DenseHandler()

_GEMMA4_ROTARY_PATCHED = False
_GEMMA4_QKV_PATCHED = False
_GEMMA4_ATTENTION_FORWARD_PATCHED = False


def _gemma4_hf_proportional_inv_freq(
    *,
    global_kv_channels: int,
    global_rotary_percent: float,
    rotary_base: int,
    device: torch.device,
) -> torch.Tensor:
    """HF proportional RoPE pads non-rotary pairs with zero-frequency angles."""
    rope_angles = int(global_rotary_percent * global_kv_channels // 2)
    inv_freq_rotated = 1.0 / (
        rotary_base
        ** (
            torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32, device=device)
            / global_kv_channels
        )
    )
    nope_angles = global_kv_channels // 2 - rope_angles
    if nope_angles <= 0:
        return inv_freq_rotated
    return torch.cat(
        (
            inv_freq_rotated,
            torch.zeros(nope_angles, dtype=torch.float32, device=device),
        ),
        dim=0,
    )


def _patch_gemma4_rotary_for_hf_proportional() -> None:
    global _GEMMA4_ROTARY_PATCHED
    if _GEMMA4_ROTARY_PATCHED:
        return
    from megatron.bridge.models.gemma import modeling_gemma4

    original_init = cast(Any, modeling_gemma4.Gemma4RotaryEmbedding.__init__)

    def _art_gemma4_rotary_init(
        self: Any,
        *,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: float | None = None,
        rotary_base: int = 1_000_000,
        rope_scaling: bool = False,
        use_cpu_initialization: bool = False,
        rotary_base_local: int = 10_000,
        global_kv_channels: int = 512,
        global_rotary_percent: float = 0.25,
    ) -> None:
        original_init(
            self,
            kv_channels=kv_channels,
            rotary_percent=rotary_percent,
            rotary_interleaved=rotary_interleaved,
            seq_len_interpolation_factor=seq_len_interpolation_factor,
            rotary_base=rotary_base,
            rope_scaling=rope_scaling,
            use_cpu_initialization=use_cpu_initialization,
            rotary_base_local=rotary_base_local,
            global_kv_channels=global_kv_channels,
            global_rotary_percent=global_rotary_percent,
        )
        self.inv_freq = _gemma4_hf_proportional_inv_freq(
            global_kv_channels=global_kv_channels,
            global_rotary_percent=global_rotary_percent,
            rotary_base=rotary_base,
            device=self.inv_freq.device,
        )

    setattr(modeling_gemma4.Gemma4RotaryEmbedding, "__init__", _art_gemma4_rotary_init)
    _GEMMA4_ROTARY_PATCHED = True


def _patch_gemma4_qkv_for_hf_tied_value() -> None:
    global _GEMMA4_QKV_PATCHED
    if _GEMMA4_QKV_PATCHED:
        return
    from megatron.bridge.models.gemma import modeling_gemma4
    from megatron.core.transformer.attention import SelfAttention

    def _art_gemma4_get_query_key_value_tensors(
        self: Any,
        hidden_states: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        result = cast(
            tuple[Any, ...],
            SelfAttention.get_query_key_value_tensors(
                self,
                hidden_states,
                key_value_states,
                **kwargs,
            ),
        )
        if len(result) < 3:
            return result
        query, key, value = result[0], result[1], result[2]
        # HF global K=V uses the raw K projection for V before k_norm; the
        # synthesized V rows are loaded from K, so V-norm should consume them here.
        v_float = value.float()
        rms = v_float.pow(2).mean(-1, keepdim=True).add(self._v_norm_eps).sqrt()
        value = (v_float / rms).to(value.dtype)
        return (query, key, value) + result[3:]

    setattr(
        modeling_gemma4.Gemma4SelfAttention,
        "get_query_key_value_tensors",
        _art_gemma4_get_query_key_value_tensors,
    )
    _GEMMA4_QKV_PATCHED = True


def _patch_gemma4_attention_forward_rotary_selection() -> None:
    global _GEMMA4_ATTENTION_FORWARD_PATCHED
    if _GEMMA4_ATTENTION_FORWARD_PATCHED:
        return
    from megatron.bridge.models.gemma import modeling_gemma4
    from megatron.core.transformer.attention import SelfAttention

    original_init = cast(Any, modeling_gemma4.Gemma4SelfAttention.__init__)

    def _art_gemma4_self_attention_init(
        self: Any,
        config: Any,
        layer_number: int,
        **kwargs: Any,
    ) -> None:
        original_init(self, config=config, layer_number=layer_number, **kwargs)
        is_local = modeling_gemma4._is_local_attn_layer(
            layer_number,
            self.config.interleaved_attn_pattern,
        )
        self._art_gemma4_rotary_pos_emb_index = 0 if is_local else 1

    def _art_gemma4_self_attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        inference_context: Any | None = None,
        rotary_pos_emb: Any | None = None,
        rotary_pos_cos: torch.Tensor | None = None,
        rotary_pos_sin: torch.Tensor | None = None,
        rotary_pos_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_bias: torch.Tensor | None = None,
        packed_seq_params: Any | None = None,
        sequence_len_offset: int | None = None,
        *,
        inference_params: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rotary_pos_cos_sin
        assert isinstance(rotary_pos_emb, (tuple, list)) and len(rotary_pos_emb) == 2
        assert rotary_pos_cos is None and rotary_pos_sin is None
        # Avoid compiling one Gemma4SelfAttention.forward specialization per layer.
        final_rotary_pos_emb = rotary_pos_emb[self._art_gemma4_rotary_pos_emb_index]
        return SelfAttention.forward(
            self,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            key_value_states=key_value_states,
            inference_context=inference_context,
            rotary_pos_emb=final_rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
        )

    setattr(
        modeling_gemma4.Gemma4SelfAttention,
        "__init__",
        _art_gemma4_self_attention_init,
    )
    setattr(
        modeling_gemma4.Gemma4SelfAttention,
        "forward",
        _art_gemma4_self_attention_forward,
    )
    _GEMMA4_ATTENTION_FORWARD_PATCHED = True


def _gather_absolute_rotary_pos_emb(
    table_source: torch.Tensor,
    *,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    embedding_dim = int(table_source.shape[-1])
    batch_size, sequence_length = position_ids.shape
    gathered = table_source.view(table_source.shape[0], embedding_dim).index_select(
        0,
        position_ids.reshape(-1),
    )
    return (
        gathered.view(batch_size, sequence_length, embedding_dim)
        .permute(1, 0, 2)
        .contiguous()
        .unsqueeze(2)
    )


def _install_gemma4_preprocess_patch(model_chunks: Sequence[Any]) -> None:
    from megatron.core.models.gpt.gpt_model import GPTModel

    for chunk in model_chunks:
        module: Any = chunk
        while hasattr(module, "module"):
            module = module.module
        gpt_module = (
            module
            if isinstance(module, GPTModel)
            else cast(GPTModel, getattr(module, "language_model"))
        )
        preprocess = gpt_module._preprocess

        def preprocess_hook(
            *args: Any,
            _gpt_module: Any = gpt_module,
            _preprocess: Any = preprocess,
            **kwargs: Any,
        ) -> tuple[Any, ...]:
            position_ids = kwargs.get("position_ids")
            gemma4_rotary = getattr(_gpt_module, "rotary_pos_emb")
            local_rotary = getattr(gemma4_rotary, "rope_local", None)
            rotary_cp_group = getattr(gemma4_rotary, "cp_group", None)
            local_rotary_cp_group = getattr(local_rotary, "cp_group", None)
            uses_dispatched_local_cp_positions = (
                isinstance(position_ids, torch.Tensor)
                and position_ids.ndim == 2
                and _context_parallel_world_size(getattr(_gpt_module, "config", None))
                > 1
                and (rotary_cp_group is not None or local_rotary_cp_group is not None)
            )
            if uses_dispatched_local_cp_positions:
                setattr(gemma4_rotary, "cp_group", None)
                if local_rotary is not None:
                    setattr(local_rotary, "cp_group", None)
                rotary_seq_len = getattr(
                    _gpt_module, "_art_gemma4_rotary_seq_len", None
                )
                if rotary_seq_len is not None:
                    from megatron.core.packed_seq_params import PackedSeqParams

                    kwargs = dict(kwargs)
                    kwargs["packed_seq_params"] = PackedSeqParams(
                        max_seqlen_q=int(rotary_seq_len),
                        max_seqlen_kv=int(rotary_seq_len),
                    )
            try:
                preproc_output = list(_preprocess(*args, **kwargs))
            finally:
                if uses_dispatched_local_cp_positions:
                    setattr(gemma4_rotary, "cp_group", rotary_cp_group)
                    if local_rotary is not None:
                        setattr(local_rotary, "cp_group", local_rotary_cp_group)
            decoder_input = cast(torch.Tensor | None, preproc_output[0])
            if (
                decoder_input is not None
                and not decoder_input.requires_grad
                and decoder_input.is_leaf
            ):
                decoder_input.requires_grad_(True)
            trace = None if torch.compiler.is_compiling() else active_trace()
            if (
                trace is not None
                and decoder_input is not None
                and isinstance(position_ids, torch.Tensor)
            ):
                trace.decoder(position_ids, decoder_input)
            rotary_pos_emb = preproc_output[1]
            if not isinstance(position_ids, torch.Tensor) or not isinstance(
                rotary_pos_emb,
                (tuple, list),
            ):
                return tuple(preproc_output)
            local_table, global_table = rotary_pos_emb
            if not torch.is_tensor(local_table) or not torch.is_tensor(global_table):
                return tuple(preproc_output)
            preproc_output[1] = (
                _gather_absolute_rotary_pos_emb(
                    local_table,
                    position_ids=position_ids,
                ),
                _gather_absolute_rotary_pos_emb(
                    global_table,
                    position_ids=position_ids,
                ),
            )
            if trace is not None:
                trace.tensor("rotary.local", preproc_output[1][0])
                trace.tensor("rotary.global", preproc_output[1][1])
            return tuple(preproc_output)

        setattr(gpt_module, "_preprocess", preprocess_hook)


def _install_gemma4_full_recompute_patch(model_chunks: Sequence[Any]) -> None:
    from megatron.core.transformer import transformer_block

    for chunk in model_chunks:
        while hasattr(chunk, "module"):
            chunk = chunk.module
        decoder = getattr(getattr(chunk, "language_model", chunk), "decoder", None)
        if decoder is not None:
            decoder._art_gemma4_full_recompute_patch = True
    original = transformer_block.checkpointed_forward
    if getattr(original, "_art_gemma4_dispatch", False):
        return

    # Core treats compiled TransformerLayer wrappers as Mamba layers and drops
    # their attention bias. Preserve the packed mask during backward recompute.
    def dispatch(block: Any, **kwargs: Any) -> Any:
        if getattr(block, "_art_gemma4_full_recompute_patch", False) and isinstance(
            kwargs.get("rotary_pos_emb"), (list, tuple)
        ):
            return _gemma4_checkpointed_forward(block, **kwargs)
        return original(block, **kwargs)

    setattr(dispatch, "_art_gemma4_dispatch", True)
    setattr(transformer_block, "checkpointed_forward", dispatch)


def _gemma4_checkpointed_forward(
    self: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    rotary_pos_emb: Any,
    attention_bias: Any,
    packed_seq_params: Any,
    use_inner_quantization_context: bool,
    padding_mask: torch.Tensor | None = None,
    extract_layer_indices: set[int] | None = None,
    layer_offset: int = 0,
) -> Any:
    rotary_pos_emb_local, rotary_pos_emb_global = rotary_pos_emb
    if extract_layer_indices is None:
        extract_layer_indices = set()
    intermediate_hidden_states: list[torch.Tensor] = []

    def custom(start: int, end: int) -> Any:
        def custom_forward(
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor,
            context: torch.Tensor,
            context_mask: torch.Tensor,
            rotary_pos_emb_local: torch.Tensor,
            rotary_pos_emb_global: torch.Tensor,
            padding_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            rotary_pair = (rotary_pos_emb_local, rotary_pos_emb_global)
            for index in range(start, end):
                layer = self._get_layer(index)
                if use_inner_quantization_context:
                    if self.config.fp8:
                        inner_quantization_context = get_fp8_context(
                            self.config, layer.layer_number - 1
                        )
                    elif self.config.fp4:
                        inner_quantization_context = get_fp4_context(
                            self.config, layer.layer_number - 1
                        )
                    else:
                        inner_quantization_context = nullcontext()
                else:
                    inner_quantization_context = nullcontext()
                with inner_quantization_context:
                    hidden_states, context = layer(
                        hidden_states=hidden_states,
                        attention_mask=attention_mask,
                        context=context,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pair,
                        attention_bias=attention_bias,
                        inference_context=None,
                        packed_seq_params=packed_seq_params,
                        padding_mask=padding_mask,
                    )
            return hidden_states, context

        return custom_forward

    def checkpoint_handler(forward_func: Any) -> Any:
        args = (
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb_local,
            rotary_pos_emb_global,
            padding_mask,
        )
        if self.config.fp8 or self.config.fp4:
            return te_checkpoint(
                forward_func,
                self.config.distribute_saved_activations,
                tensor_parallel.random.get_cuda_rng_tracker,
                self.pg_collection.tp,
                *args,
            )
        return tensor_parallel.checkpoint(
            forward_func,
            self.config.distribute_saved_activations,
            *args,
        )

    if self.config.recompute_method == "uniform":
        layer_idx = 0
        while layer_idx < self.num_layers_per_pipeline_rank:
            chunk_end = min(
                layer_idx + self.config.recompute_num_layers,
                self.num_layers_per_pipeline_rank,
            )
            hidden_states, context = checkpoint_handler(custom(layer_idx, chunk_end))
            for idx in range(layer_idx, chunk_end):
                if (idx + layer_offset) in extract_layer_indices:
                    if idx == chunk_end - 1:
                        intermediate_hidden_states.append(hidden_states)
            layer_idx += self.config.recompute_num_layers
    elif self.config.recompute_method == "block":
        recompute_skip_num_layers = 0
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            if (
                layer_idx >= recompute_skip_num_layers
                and layer_idx
                < self.config.recompute_num_layers + recompute_skip_num_layers
            ):
                hidden_states, context = checkpoint_handler(
                    custom(layer_idx, layer_idx + 1)
                )
            else:
                hidden_states, context = custom(layer_idx, layer_idx + 1)(
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb_local,
                    rotary_pos_emb_global,
                    padding_mask,
                )
            if (layer_idx + layer_offset) in extract_layer_indices:
                intermediate_hidden_states.append(hidden_states)
    else:
        raise ValueError("Invalid activation recompute method.")
    if len(extract_layer_indices) > 0:
        return hidden_states, intermediate_hidden_states
    return hidden_states


def _gemma4_attention_pattern(provider: Any) -> tuple[int, int]:
    pattern = getattr(provider, "interleaved_attn_pattern", (0, 1))
    if not pattern:
        return (0, 1)
    if len(pattern) == 1:
        return (int(pattern[0]), 0)
    return (int(pattern[0]), int(pattern[1]))


def _gemma4_flex_attention_compile_crash_config(
    provider: Any,
) -> FlexAttentionCompileCrashConfig:
    global_head_dim = int(getattr(provider, "global_head_dim", 0) or 0)
    if global_head_dim >= 512:
        return FlexAttentionCompileCrashConfig(
            triton_num_stages_2_head_dims=(global_head_dim,)
        )
    return FlexAttentionCompileCrashConfig()


def _is_gemma4_global_layer(layer_number: int, provider: Any) -> bool:
    layer_types = getattr(provider, "art_gemma4_layer_types", None)
    if layer_types is not None:
        return layer_types[int(layer_number) - 1] == "full_attention"
    sliding_count, global_count = _gemma4_attention_pattern(provider)
    if global_count <= 0:
        return False
    cycle = sliding_count + global_count
    if cycle <= 0:
        return False
    return (layer_number - 1) % cycle >= sliding_count


def _gemma4_sliding_window_for_layer(provider: Any, layer_number: int) -> int | None:
    if _is_gemma4_global_layer(int(layer_number), provider):
        return None
    return int(provider.window_size)


def _install_gemma4_flex_core_attention_wrapper(provider: Any) -> None:
    def _wrapper(_config: Any, base_cls: type[Any]) -> type[Any]:
        return _gemma4_flex_core_attention_wrapper(provider, base_cls)

    provider.art_flex_core_attention_wrapper = _wrapper


def _mark_vision_sequence_lengths(
    _module: torch.nn.Module, args: tuple[torch.Tensor, ...]
) -> None:
    # The gathered CP vision path passes fresh [B, H, S, D] views. On SM10x
    # Triton, a cold, aligned length selects IS_DIVISIBLE=True. After a shape
    # change Dynamo instead lowers the same inputs with bounds checks. The two
    # paths round differently. Request the variable-length path from call one.
    if torch.compiler.is_compiling():
        return
    q, k, v = args
    if (
        q.is_cuda
        and q.size(-1) == 256
        and torch.cuda.get_device_capability(q.device)[0] == 10
    ):
        for tensor in (q, k, v):
            torch._dynamo.maybe_mark_dynamic(tensor, 2)


@lru_cache(maxsize=1)
def _gemma4_flash_with_triton_backward() -> Any:
    from art.megatron.flex_attn.compiled import _flex_attention_with_options
    from art.megatron.flex_attn.flash_dlse_patch import (
        SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY,
    )

    # Use ART's existing lowering to convert the saved FLASH LSE for Triton.
    # Include the choice in the compiled graph's options so a cached default
    # backward cannot be reused. Do not change any global backend settings.
    options = {"BACKEND": "FLASH", SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY: True}
    return torch.compile(_flex_attention_with_options(cast(Any, options)))


class _Gemma4SlidingAttention(torch.nn.Module):
    """Keep the usual forward and avoid the non-deterministic SM90 dQ sum."""

    def __init__(self, dense: torch.nn.Module) -> None:
        super().__init__()
        self.dense = dense

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        from art.megatron.flex_attn.compiled import flex_backend_for_head_dims

        if (
            torch.is_grad_enabled()
            and q.requires_grad
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and q.size(-1) == v.size(-1) == 256
            and kwargs.get("softmax_offset") is None
            and torch.cuda.get_device_capability(q.device)[0] == 9
            and flex_backend_for_head_dims(
                head_dim=256, head_dim_v=256, device=q.device
            )
            == "FLASH"
        ):
            return _gemma4_flash_with_triton_backward()(
                q,
                k,
                v,
                block_mask=kwargs["block_mask"],
                scale=kwargs["scale"],
                enable_gqa=kwargs["enable_gqa"],
            )
        return self.dense(q, k, v, **kwargs)


def _gemma4_flex_core_attention_wrapper(
    provider: Any, base_cls: type[Any]
) -> type[Any]:
    class Gemma4ArtFlexCoreAttention(base_cls):  # type: ignore[misc, valid-type]
        def __init__(
            self,
            config: Any,
            layer_number: int,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            compile_crash_config = getattr(
                provider, "art_flex_compile_crash_config", None
            )
            if compile_crash_config is not None:
                config.art_flex_compile_crash_config = compile_crash_config
            super().__init__(config, layer_number, *args, **kwargs)
            self.art_sliding_window = _gemma4_sliding_window_for_layer(
                provider,
                layer_number,
            )

            # The single-rank MoE trainer uses dense FlexAttention. In a
            # 608-token image replay the first unstable derivative is the
            # last sliding layer's dQ, even within one warmed adapter slot.
            if (
                self.art_sliding_window is not None
                and getattr(provider, "num_moe_experts", None)
                and hasattr(self, "flex_attention")
            ):
                self.flex_attention = _Gemma4SlidingAttention(self.flex_attention)

            # Only CP sliding attention with images calls the dense kernel.
            if self.art_sliding_window is not None and hasattr(self, "dense_kernel"):
                self.dense_kernel.register_forward_pre_hook(
                    _mark_vision_sequence_lengths
                )

        if _context_parallel_world_size(provider) == 1:
            # FLASH cannot lower symbolic mask captures. Keep the window static
            # in the separately compiled kernel, as the CP path already does.
            @torch.compiler.disable
            def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
                with torch._dynamo.config.patch(assume_static_by_default=True):
                    return super().forward(*args, **kwargs)

    return Gemma4ArtFlexCoreAttention


def _attention_provider_for_layer(provider: Any, module: Any) -> Any:
    if not _is_gemma4_global_layer(int(module.layer_number), provider):
        return provider
    global_provider = copy(provider)
    global_provider.kv_channels = getattr(provider, "global_head_dim")
    global_provider.num_query_groups = getattr(provider, "num_global_key_value_heads")
    return global_provider


def _tie_global_value_lora_to_key(self_attention: Any) -> None:
    linear_qkv = self_attention.linear_qkv
    linear_qkv.v_proj_lora = linear_qkv.k_proj_lora


class _Gemma4SelfAttentionLinearProjLoRA(SelfAttentionLinearProjLoRA):
    def __init__(
        self,
        *,
        adapter_model_prefix: str,
        linear_proj: TERowParallelLinear,
        rank: int,
        alpha: int,
        provider: Any,
    ) -> None:
        super().__init__(
            adapter_model_prefix=adapter_model_prefix,
            linear_proj=linear_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        linear_proj = self.linear_proj
        base_output, bias_output = TERowParallelLinear.forward(linear_proj, x)
        lora_output = self.lora(x)
        if self.reduce_output and self.provider.tensor_model_parallel_size > 1:
            if self.provider.sequence_parallel:
                lora_output = art_lora.reduce_scatter_to_sequence_parallel_region(
                    lora_output
                )
            else:
                lora_output = art_lora.reduce_from_tensor_model_parallel_region(
                    lora_output
                )
        output = base_output + lora_output
        post_layernorm = getattr(linear_proj, "post_layernorm", None)
        if post_layernorm is not None:
            output = post_layernorm(output)
            if isinstance(output, tuple):
                output = output[0]
        return output, bias_output


def _wrap_gemma4_attention_output_lora(
    self_attention: Any,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int,
) -> None:
    from art.megatron.lora import _targets_include, _unwrap_attr

    if not _targets_include(target_modules, "o_proj"):
        return
    linear_proj = _unwrap_attr(
        self_attention.linear_proj,
        "linear_proj",
        TERowParallelLinear,
    )
    self_attention.linear_proj = _Gemma4SelfAttentionLinearProjLoRA(
        adapter_model_prefix=f"{adapter_model_prefix}.self_attn.o_proj",
        linear_proj=linear_proj,
        rank=rank,
        alpha=alpha,
        provider=provider,
    )


def _to_vllm_key(key: str) -> str:
    key = (
        key.replace(".mlp.shared_experts.", ".mlp.")
        .replace(".mlp.shared_expert.", ".mlp.")
        .replace(".mlp.experts", ".moe.experts")
    )
    return _HF_TEXT_EXPERT_KEY_RE.sub(r"\g<layer>.moe.experts", key)


def _from_vllm_key(key: str) -> str:
    key = key.replace(".moe.experts", ".mlp.experts")
    return _DENSE_MLP_LORA_KEY_RE.sub(
        r"\g<prefix>.shared_experts.\g<module>.\g<lora>.weight",
        key,
    )


def _clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone().contiguous()


@lru_cache(maxsize=8)
def _gemma4_text_config_dict(base_model_name_or_path: str) -> dict[str, Any]:
    config_path = Path(base_model_name_or_path) / "config.json"
    if not config_path.exists():
        from huggingface_hub import hf_hub_download

        config_path = Path(
            hf_hub_download(
                base_model_name_or_path,
                "config.json",
            )
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return dict(config.get("text_config") or config)


def _gemma4_k_eq_v_layers(adapter_config: dict[str, Any]) -> set[int]:
    base_model = str(adapter_config["base_model_name_or_path"])
    config = _gemma4_text_config_dict(base_model)
    if not bool(config.get("attention_k_eq_v", False)):
        return set()
    return {
        layer_idx
        for layer_idx, layer_type in enumerate(config["layer_types"])
        if layer_type == "full_attention"
    }


def _gemma4_hf_file(base_model_name_or_path: str, filename: str) -> Path:
    base_path = Path(base_model_name_or_path)
    if base_path.exists():
        return base_path / filename
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            base_model_name_or_path,
            filename,
        )
    )


@lru_cache(maxsize=8)
def _gemma4_shared_expert_prenorm_corrections(
    base_model_name_or_path: str,
) -> tuple[torch.Tensor, ...]:
    from safetensors import safe_open

    index = json.loads(
        _gemma4_hf_file(
            base_model_name_or_path,
            "model.safetensors.index.json",
        ).read_text(encoding="utf-8")
    )
    weight_map = dict(index["weight_map"])
    text_config = _gemma4_text_config_dict(base_model_name_or_path)
    norm_keys_by_file: dict[str, list[tuple[int, str, str]]] = {}
    for layer in range(int(text_config["num_hidden_layers"])):
        for suffix in (
            "pre_feedforward_layernorm",
            "pre_feedforward_layernorm_2",
        ):
            candidates = (
                f"model.language_model.layers.{layer}.{suffix}.weight",
                f"model.layers.{layer}.{suffix}.weight",
            )
            key = next(candidate for candidate in candidates if candidate in weight_map)
            norm_keys_by_file.setdefault(weight_map[key], []).append(
                (layer, suffix, key)
            )

    norm_weights: dict[tuple[int, str], torch.Tensor] = {}
    for filename, entries in norm_keys_by_file.items():
        with safe_open(
            _gemma4_hf_file(base_model_name_or_path, filename),
            framework="pt",
            device="cpu",
        ) as handle:
            for layer, suffix, key in entries:
                norm_weights[(layer, suffix)] = handle.get_tensor(key).float()

    return tuple(
        norm_weights[(layer, "pre_feedforward_layernorm")]
        / norm_weights[(layer, "pre_feedforward_layernorm_2")]
        for layer in range(int(text_config["num_hidden_layers"]))
    )


def _rescale_shared_expert_fc1_lora_a(
    key: str,
    tensor: torch.Tensor,
    *,
    adapter_config: dict[str, Any],
    to_vllm: bool,
) -> torch.Tensor:
    match = _SHARED_EXPERT_FC1_LORA_A_KEY_RE.match(key)
    if match is None:
        return tensor
    corrections = _gemma4_shared_expert_prenorm_corrections(
        str(adapter_config["base_model_name_or_path"])
    )
    correction = corrections[int(match.group("layer"))].to(device=tensor.device)
    factor = correction.reciprocal() if to_vllm else correction
    return (tensor.float() * factor.unsqueeze(0)).to(tensor.dtype).contiguous()


def _drop_gemma4_k_eq_v_v_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    k_eq_v_layers = _gemma4_k_eq_v_layers(adapter_config)
    if not k_eq_v_layers:
        return tensors
    return {
        key: tensor
        for key, tensor in tensors.items()
        if not (
            (match := _SELF_ATTN_V_LORA_KEY_RE.match(key)) is not None
            and int(match.group("layer")) in k_eq_v_layers
        )
    }


def _add_gemma4_k_eq_v_v_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    k_eq_v_layers = _gemma4_k_eq_v_layers(adapter_config)
    if not k_eq_v_layers:
        return tensors
    transformed = dict(tensors)
    for key, tensor in tensors.items():
        match = _SELF_ATTN_K_LORA_KEY_RE.match(key)
        if match is None or int(match.group("layer")) not in k_eq_v_layers:
            continue
        v_key = f"{match.group('prefix')}v_proj.{match.group('suffix')}"
        if v_key not in transformed:
            transformed[v_key] = tensor.clone().contiguous()
    return transformed


def _vllm_moe_config(adapter_config: dict[str, Any]) -> dict[str, Any]:
    config = dict(adapter_config)
    target_modules = list(config.get("target_modules") or [])
    if "experts" not in target_modules:
        target_modules.append("experts")
    config["target_modules"] = target_modules
    return config


def _canonicalize_gemma4_peft_moe_target_parameter_layout(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Transpose PEFT's parameter-LoRA factors into vLLM's 3D MoE layout.

    Gemma4 stores its expert parameters as ``[expert, out, in]`` tensors,
    while PEFT's generic 3D target-parameter wrapper interprets them as
    ``[expert, in, out]``.  The resulting factors already use vLLM's fused
    expert key names, but every expert delta is transposed.  Shape-detect that
    layout and transpose the factors back before either Megatron import or
    vLLM normalization.
    """
    base_model = adapter_config.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not base_model:
        return tensors
    config = _gemma4_text_config_dict(base_model)
    if not bool(config.get("enable_moe_block", False)):
        return tensors
    hidden = int(config.get("hidden_size", 0) or 0)
    intermediate = int(config.get("moe_intermediate_size", 0) or 0)
    if hidden <= 0 or intermediate <= 0:
        return tensors

    grouped: dict[str, dict[str, str]] = {}
    for key in tensors:
        match = _VLLM_MOE_KEY_RE.match(key)
        if match is None:
            continue
        slot = (
            f"{'base_layer.' if match.group('base_layer') else ''}{match.group('lora')}"
        )
        grouped.setdefault(match.group("prefix"), {})[slot] = key

    transformed = dict(tensors)
    for slots in grouped.values():
        required = {
            "base_layer.lora_A",
            "base_layer.lora_B",
            "lora_A",
            "lora_B",
        }
        if set(slots) != required:
            continue
        gate_up_a_key = slots["base_layer.lora_A"]
        gate_up_b_key = slots["base_layer.lora_B"]
        down_a_key = slots["lora_A"]
        down_b_key = slots["lora_B"]
        gate_up_a = tensors[gate_up_a_key]
        gate_up_b = tensors[gate_up_b_key]
        down_a = tensors[down_a_key]
        down_b = tensors[down_b_key]
        packed_rank = int(gate_up_a.shape[0])
        peft_shapes = (
            (packed_rank, 2 * intermediate),
            (hidden, packed_rank),
            (packed_rank, hidden),
            (intermediate, packed_rank),
        )
        actual_shapes = tuple(
            tuple(tensor.shape) for tensor in (gate_up_a, gate_up_b, down_a, down_b)
        )
        if actual_shapes != peft_shapes:
            continue
        transformed[gate_up_a_key] = gate_up_b.transpose(0, 1).contiguous()
        transformed[gate_up_b_key] = gate_up_a.transpose(0, 1).contiguous()
        transformed[down_a_key] = down_b.transpose(0, 1).contiguous()
        transformed[down_b_key] = down_a.transpose(0, 1).contiguous()
    return transformed


_SHARED_PROJECTIONS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_SHARED_KEY = re.compile(
    r"^(?P<prefix>.*\.(?:mlp|moe)\.experts)\.(?P<slot>w[123])\.(?P<factor>lora_[AB])\.weight$"
)


def _shared_outer_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
    export: bool,
) -> dict[str, torch.Tensor]:
    """Convert indexed or publisher-packed ART factors to/from compact Gemma MoE."""
    config = _gemma4_text_config_dict(adapter_config["base_model_name_or_path"])
    count = int(config["num_experts"])
    hidden = int(config["hidden_size"])
    rank = int(adapter_config["r"])
    sizes = _gemma4_moe_padding_sizes_from_adapter_config(adapter_config)
    if sizes is None or min(count, hidden, rank) <= 0:
        raise ValueError("Invalid Gemma 4 shared_outer model dimensions")
    logical, internal = sizes
    width = internal if export else logical
    result: dict[str, torch.Tensor] = {}
    blocks: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    indexed: dict[tuple[str, str, str], dict[int, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _SHARED_KEY.match(key)
        if match:
            prefix, slot, factor = match.groups()
        elif export and (match := _ART_MOE_EXPERT_KEY_RE.match(key)):
            prefix, expert, module, factor = match.groups()
            if module not in _SHARED_PROJECTIONS:
                raise ValueError(f"{key}: shared_outer requires split gate and up")
            indexed.setdefault((prefix, _SHARED_PROJECTIONS[module], factor), {})[
                int(expert)
            ] = tensor
            continue
        elif export and _ART_PACKED_MOE_KEY_RE.match(key) and ".base_layer." not in key:
            # The down projection shares the legacy publisher's packing slots.
            prefix, factor, _ = key.rsplit(".", 2)
            slot = "w2"
            if factor == "lora_A" and tensor.shape == (count * rank, internal):
                tensor = tensor.view(count, rank, internal)
            elif factor == "lora_B" and tensor.shape == (hidden, count * rank):
                tensor = _unpack_vllm_3d_lora_b(tensor, num_experts=count, rank=rank)
            else:
                raise ValueError(f"{key}: invalid packed down factor {tensor.shape}")
        else:
            if ".mlp.experts." in key or ".moe.experts." in key:
                raise ValueError(f"{key}: unexpected shared_outer expert factor")
            mapped = _to_vllm_key(key) if export else _from_vllm_key(key)
            if mapped in result:
                raise ValueError(f"Duplicate Gemma 4 LoRA tensor: {mapped}")
            result[mapped] = tensor
            continue
        block = blocks.setdefault((prefix, slot), {})
        if factor in block:
            raise ValueError(f"{key}: duplicate shared_outer factor")
        block[factor] = tensor

    for (prefix, slot, factor), values in indexed.items():
        block = blocks.setdefault((prefix, slot), {})
        if factor in block or set(values) != set(range(count)):
            raise ValueError(f"{prefix}.{slot}: duplicate or incomplete expert factors")
        block[factor] = torch.stack([values[i] for i in range(count)])

    for (prefix, slot), block in blocks.items():
        if set(block) != {"lora_A", "lora_B"}:
            raise ValueError(f"{prefix}.{slot}: incomplete shared_outer factor pair")
        down = slot == "w2"
        module = "down_proj" if down else ("gate_proj" if slot == "w1" else "up_proj")
        for factor, tensor in block.items():
            is_a = factor == "lora_A"
            shared = is_a != down
            expected = (
                (rank, hidden if shared else width)
                if is_a
                else (hidden if shared else width, rank)
            )
            key = f"{prefix}.{slot}.{factor}.weight"
            if export and shared and tensor.shape == (count, *expected):
                if not torch.equal(tensor, tensor[:1].expand_as(tensor)):
                    raise ValueError(f"{key}: distinct shared_outer factors")
                tensor = tensor[:1]
            if tensor.shape != (1 if shared else count, *expected):
                raise ValueError(f"{key}: invalid shared_outer shape {tensor.shape}")
            if export:
                mapped = _to_vllm_key(key)
                if mapped in result:
                    raise ValueError(f"Duplicate Gemma 4 LoRA tensor: {mapped}")
                result[mapped] = _trim_gemma4_moe_lora_for_vllm(
                    mapped, tensor, adapter_config=adapter_config
                )
            else:
                for expert in range(count):
                    mapped = (
                        f"{_from_vllm_key(prefix)}.{expert}.{module}.{factor}.weight"
                    )
                    if mapped in result:
                        raise ValueError(f"Duplicate Gemma 4 LoRA tensor: {mapped}")
                    result[mapped] = _pad_gemma4_moe_lora_for_art(
                        mapped,
                        tensor[0 if shared else expert],
                        adapter_config=adapter_config,
                    )
    convert_kv = (
        _add_gemma4_k_eq_v_v_lora_tensors
        if export
        else _drop_gemma4_k_eq_v_v_lora_tensors
    )
    return convert_kv(result, adapter_config=adapter_config)


def _to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if (adapter_config.get("art_lora_layout") or {}).get("expert") == "shared_outer":
        return _shared_outer_tensors(
            tensors, adapter_config=adapter_config, export=True
        ), adapter_config
    if any(_SHARED_KEY.match(key) for key in tensors):
        raise ValueError("Gemma 4 w1/w2/w3 factors require shared_outer layout")
    tensors = _canonicalize_gemma4_peft_moe_target_parameter_layout(
        tensors,
        adapter_config=adapter_config,
    )
    grouped = group_expert_lora_tensors(tensors, _ART_MOE_EXPERT_KEY_RE)
    if not grouped:
        transformed: dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            vllm_key = _to_vllm_key(key)
            # ART's packed expert publisher emits fused `.mlp.experts.*` tensors
            # in Megatron's padded internal shape. PEFT/vLLM fused expert tensors
            # arrive under external names and already use logical Gemma4 dims.
            if _ART_PACKED_MOE_KEY_RE.match(key):
                tensor = _trim_gemma4_moe_lora_for_vllm(
                    vllm_key,
                    tensor,
                    adapter_config=adapter_config,
                )
            if vllm_key in transformed:
                raise RuntimeError(
                    f"Duplicate Gemma 4 LoRA tensor after conversion: {vllm_key}"
                )
            transformed[vllm_key] = _rescale_shared_expert_fc1_lora_a(
                vllm_key,
                tensor,
                adapter_config=adapter_config,
                to_vllm=True,
            )
        transformed = _add_gemma4_k_eq_v_v_lora_tensors(
            transformed,
            adapter_config=adapter_config,
        )
        has_fused_experts = any(_VLLM_MOE_KEY_RE.match(key) for key in transformed)
        return (
            transformed,
            _vllm_moe_config(adapter_config) if has_fused_experts else adapter_config,
        )

    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    for prefix, experts in grouped.items():
        vllm_prefix = _to_vllm_key(prefix)
        gate_up_a: list[torch.Tensor] = []
        gate_up_b: list[torch.Tensor] = []
        down_a: list[torch.Tensor] = []
        down_b: list[torch.Tensor] = []
        for expert in sorted(experts):
            modules = experts[expert]
            try:
                gate_up_a_tensor = modules["gate_up_proj"]["lora_A"]
                gate_up_b_tensor = modules["gate_up_proj"]["lora_B"]
                down_a_tensor = modules["down_proj"]["lora_A"]
                down_b_tensor = modules["down_proj"]["lora_B"]
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete Gemma 4 MoE LoRA block for {prefix}.{expert}"
                ) from exc
            gate_up_a.append(gate_up_a_tensor.contiguous())
            gate_up_b.append(
                _trim_gemma4_moe_lora_for_vllm(
                    f"{vllm_prefix}.base_layer.lora_B.weight",
                    gate_up_b_tensor,
                    adapter_config=adapter_config,
                )
            )
            down_a.append(
                _trim_gemma4_moe_lora_for_vllm(
                    f"{vllm_prefix}.lora_A.weight",
                    down_a_tensor,
                    adapter_config=adapter_config,
                )
            )
            down_b.append(down_b_tensor.contiguous())
            for module_name in ("gate_up_proj", "down_proj"):
                for lora_name in ("lora_A", "lora_B"):
                    used_keys.add(f"{prefix}.{expert}.{module_name}.{lora_name}.weight")
        transformed[f"{vllm_prefix}.base_layer.lora_A.weight"] = torch.cat(
            gate_up_a,
            dim=0,
        ).contiguous()
        transformed[f"{vllm_prefix}.base_layer.lora_B.weight"] = _pack_vllm_3d_lora_b(
            gate_up_b
        )
        transformed[f"{vllm_prefix}.lora_A.weight"] = torch.cat(
            down_a,
            dim=0,
        ).contiguous()
        transformed[f"{vllm_prefix}.lora_B.weight"] = _pack_vllm_3d_lora_b(down_b)

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        vllm_key = _to_vllm_key(key)
        if vllm_key in transformed:
            raise RuntimeError(
                f"Duplicate Gemma 4 LoRA tensor after conversion: {vllm_key}"
            )
        if _ART_PACKED_MOE_KEY_RE.match(key):
            tensor = _trim_gemma4_moe_lora_for_vllm(
                vllm_key,
                tensor,
                adapter_config=adapter_config,
            )
        transformed[vllm_key] = _rescale_shared_expert_fc1_lora_a(
            vllm_key,
            tensor,
            adapter_config=adapter_config,
            to_vllm=True,
        )
    transformed = _add_gemma4_k_eq_v_v_lora_tensors(
        transformed,
        adapter_config=adapter_config,
    )
    return transformed, _vllm_moe_config(adapter_config)


def _from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    if (adapter_config.get("art_lora_layout") or {}).get("expert") == "shared_outer":
        return _shared_outer_tensors(
            tensors, adapter_config=adapter_config, export=False
        )
    if any(_SHARED_KEY.match(key) for key in tensors):
        raise ValueError("Gemma 4 w1/w2/w3 factors require shared_outer layout")
    tensors = _canonicalize_gemma4_peft_moe_target_parameter_layout(
        tensors,
        adapter_config=adapter_config,
    )
    expert_grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
    for key, tensor in tensors.items():
        match = _VLLM_MOE_EXPERT_KEY_RE.match(key)
        if match is None:
            continue
        expert_grouped.setdefault(match.group("prefix"), {}).setdefault(
            int(match.group("expert")),
            {},
        ).setdefault(match.group("module"), {})[match.group("lora")] = tensor
    if expert_grouped:
        return _drop_gemma4_k_eq_v_v_lora_tensors(
            _from_vllm_per_expert_lora_tensors(
                tensors,
                expert_grouped=expert_grouped,
                adapter_config=adapter_config,
            ),
            adapter_config=adapter_config,
        )

    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _VLLM_MOE_KEY_RE.match(key)
        if match is None:
            continue
        slot = (
            f"{'base_layer.' if match.group('base_layer') else ''}{match.group('lora')}"
        )
        grouped.setdefault(match.group("prefix"), {})[slot] = tensor
    if not grouped:
        return _drop_gemma4_k_eq_v_v_lora_tensors(
            {
                art_key: _rescale_shared_expert_fc1_lora_a(
                    art_key,
                    tensor,
                    adapter_config=adapter_config,
                    to_vllm=False,
                )
                for key, tensor in tensors.items()
                for art_key in (_from_vllm_key(key),)
            },
            adapter_config=adapter_config,
        )

    rank = int(adapter_config["r"])
    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    for prefix, slots in grouped.items():
        try:
            gate_up_a = slots["base_layer.lora_A"]
            gate_up_b = slots["base_layer.lora_B"]
            down_a = slots["lora_A"]
            down_b = slots["lora_B"]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete Gemma 4 vLLM MoE LoRA block for {prefix}"
            ) from exc
        if gate_up_a.shape[0] % rank != 0:
            raise RuntimeError(
                f"{prefix}: gate/up lora_A shape {tuple(gate_up_a.shape)} "
                f"is not divisible by rank {rank}"
            )
        num_experts = gate_up_a.shape[0] // rank
        art_prefix = _from_vllm_key(prefix)
        gate_up_b_by_expert = _unpack_vllm_3d_lora_b(
            gate_up_b,
            num_experts=num_experts,
            rank=rank,
        )
        down_b_by_expert = _unpack_vllm_3d_lora_b(
            down_b,
            num_experts=num_experts,
            rank=rank,
        )
        for expert in range(num_experts):
            row = expert * rank
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = (
                gate_up_a[row : row + rank].contiguous()
            )
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                _pad_gemma4_moe_lora_for_art(
                    f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight",
                    gate_up_b_by_expert[expert],
                    adapter_config=adapter_config,
                )
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                _pad_gemma4_moe_lora_for_art(
                    f"{art_prefix}.{expert}.down_proj.lora_A.weight",
                    down_a[row : row + rank],
                    adapter_config=adapter_config,
                )
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                down_b_by_expert[expert].contiguous()
            )
        used_keys.update(
            {
                f"{prefix}.base_layer.lora_A.weight",
                f"{prefix}.base_layer.lora_B.weight",
                f"{prefix}.lora_A.weight",
                f"{prefix}.lora_B.weight",
            }
        )
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        art_key = _from_vllm_key(key)
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate Gemma 4 LoRA tensor after conversion: {art_key}"
            )
        transformed[art_key] = _rescale_shared_expert_fc1_lora_a(
            art_key,
            tensor,
            adapter_config=adapter_config,
            to_vllm=False,
        )
    return _drop_gemma4_k_eq_v_v_lora_tensors(
        transformed,
        adapter_config=adapter_config,
    )


def _from_vllm_per_expert_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    expert_grouped: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]],
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    for prefix, experts in expert_grouped.items():
        art_prefix = _from_vllm_key(prefix)
        for expert, modules in experts.items():
            try:
                gate_a = modules["gate_proj"]["lora_A"]
                gate_b = modules["gate_proj"]["lora_B"]
                up_a = modules["up_proj"]["lora_A"]
                up_b = modules["up_proj"]["lora_B"]
                down_a = modules["down_proj"]["lora_A"]
                down_b = modules["down_proj"]["lora_B"]
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete Gemma 4 vLLM MoE LoRA block for {prefix}.{expert}"
                ) from exc
            if not torch.equal(gate_a, up_a):
                raise RuntimeError(
                    "Gemma 4 Megatron gate_up_proj requires gate/up LoRA-A "
                    f"tensors to match for {prefix}.{expert}"
                )
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = _clone(
                gate_a
            )
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                _pad_gemma4_moe_lora_for_art(
                    f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight",
                    torch.cat([gate_b, up_b], dim=0),
                    adapter_config=adapter_config,
                )
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                _pad_gemma4_moe_lora_for_art(
                    f"{art_prefix}.{expert}.down_proj.lora_A.weight",
                    down_a,
                    adapter_config=adapter_config,
                )
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = _clone(
                down_b
            )
            for module_name in ("gate_proj", "up_proj", "down_proj"):
                for lora_name in ("lora_A", "lora_B"):
                    used_keys.add(f"{prefix}.{expert}.{module_name}.{lora_name}.weight")
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        if _VLLM_MOE_KEY_RE.match(key) is not None:
            raise RuntimeError(
                "Mixed fused and per-expert Gemma 4 vLLM MoE LoRA tensors"
            )
        art_key = _from_vllm_key(key)
        transformed[art_key] = _rescale_shared_expert_fc1_lora_a(
            art_key,
            tensor,
            adapter_config=adapter_config,
            to_vllm=False,
        )
    return transformed


def _gemma4_text_only_mapping_registry(hf_config: Any | None = None) -> Any:
    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )
    from megatron.bridge.models.conversion.param_mapping import AutoMapping
    from megatron.bridge.models.gemma.gemma4_bridge import _Gemma4QKVMapping
    from megatron.bridge.models.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge

    upstream_registry = Gemma4VLBridge().mapping_registry()
    global_layer_indices = _gemma4_global_layer_indices(hf_config)
    (
        bridge_gate_up_mapping,
        bridge_down_mapping,
        art_gate_up_mapping,
        art_down_mapping,
    ) = _art_gemma4_expert_mapping_types()
    gemma4_moe_padding_sizes = _gemma4_moe_padding_sizes_from_hf_config(hf_config)

    class _ArtGemma4TextOnlyQKVMapping(_Gemma4QKVMapping):
        def __init__(
            self,
            megatron_param: str,
            q: str,
            k: str,
            v: str,
            *,
            global_layer_indices: tuple[int, ...],
        ) -> None:
            super().__init__(megatron_param, q, k, v)
            self._global_layer_indices = global_layer_indices
            self._export_hf_param = dict(cast(dict[str, str], self.hf_param))

        def resolve(self, captures: tuple[str, ...]) -> Any:
            megatron_param, hf_param = self._resolve_names(captures)
            hf_param = cast(dict[str, str], hf_param)
            resolved = type(self)(
                megatron_param,
                hf_param["q"],
                hf_param["k"],
                hf_param["v"],
                global_layer_indices=self._global_layer_indices,
            )
            layer_index = _megatron_layer_index(megatron_param)
            if layer_index in self._global_layer_indices:
                resolved_hf_param = dict(cast(dict[str, str], resolved.hf_param))
                resolved_hf_param["v"] = resolved_hf_param["k"]
                resolved.hf_param = resolved_hf_param
            return resolved

        def megatron_to_hf(
            self,
            megatron_weights: torch.Tensor | None,
            megatron_module: Any | None,
        ) -> dict[str, torch.Tensor]:
            import_hf_param = self.hf_param
            self.hf_param = self._export_hf_param
            try:
                return super().megatron_to_hf(megatron_weights, megatron_module)
            finally:
                self.hf_param = import_hf_param

    text_config = getattr(hf_config, "text_config", hf_config)
    is_moe = bool(getattr(text_config, "enable_moe_block", False))
    language_mappings = (
        []
        if bool(getattr(text_config, "tie_word_embeddings", True))
        else [AutoMapping("output_layer.weight", "lm_head.weight")]
    )
    if not is_moe:
        from megatron.bridge.models.conversion.param_mapping import GatedMLPMapping

        mlp = "decoder.layers.*.mlp"
        hf = "model.language_model.layers.*"
        language_mappings.extend(
            (
                GatedMLPMapping(
                    f"{mlp}.linear_fc1.weight",
                    gate=f"{hf}.mlp.gate_proj.weight",
                    up=f"{hf}.mlp.up_proj.weight",
                ),
                AutoMapping(f"{mlp}.linear_fc2.weight", f"{hf}.mlp.down_proj.weight"),
                AutoMapping(
                    f"{mlp}.linear_fc1.layer_norm_weight",
                    f"{hf}.pre_feedforward_layernorm.weight",
                ),
            )
        )
    for mapping in upstream_registry.mappings:
        if not mapping.megatron_param.startswith("language_model."):
            continue
        text_mapping = _text_only_gemma4_mapping(
            mapping,
            qkv_mapping_type=_ArtGemma4TextOnlyQKVMapping,
            bridge_gate_up_mapping=bridge_gate_up_mapping,
            bridge_down_mapping=bridge_down_mapping,
            art_gate_up_mapping=art_gate_up_mapping,
            art_down_mapping=art_down_mapping,
            global_layer_indices=global_layer_indices,
            gemma4_moe_padding_sizes=gemma4_moe_padding_sizes,
        )
        if not is_moe:
            if _is_gemma4_moe_mapping(text_mapping):
                continue
            text_mapping = _gemma4_dense_mapping(text_mapping)
        language_mappings.append(text_mapping)
    return MegatronMappingRegistry(*language_mappings)


class _ImportOnlyMapping:
    def __init__(self, mapping: Any) -> None:
        self._mapping = mapping
        self.megatron_param = mapping.megatron_param
        self.hf_param = mapping.hf_param

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mapping, name)

    def resolve(self, captures: tuple[str, ...]) -> Any:
        return type(self)(self._mapping.resolve(captures))

    def hf_to_megatron(self, hf_weights: Any, megatron_module: Any) -> Any:
        return self._mapping.hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self,
        megatron_weights: torch.Tensor | None,
        megatron_module: Any | None,
    ) -> dict[str, torch.Tensor]:
        return {}


def _gemma4_dense_mapping(mapping: Any) -> Any:
    megatron_param = str(getattr(mapping, "megatron_param", ""))
    hf_param = getattr(mapping, "hf_param", None)
    if megatron_param.endswith(".mlp.linear_fc1.layer_norm_weight") and isinstance(
        hf_param, str
    ):
        cloned = copy(mapping)
        cloned.hf_param = hf_param.replace(
            ".post_attention_layernorm.weight",
            ".pre_feedforward_layernorm.weight",
        )
        return cloned
    if megatron_param.endswith(".pffl_weight"):
        return _ImportOnlyMapping(mapping)
    return mapping


def _is_gemma4_moe_mapping(mapping: Any) -> bool:
    megatron_param = str(getattr(mapping, "megatron_param", ""))
    return any(
        part in megatron_param
        for part in (
            ".mlp.shared_experts.",
            ".mlp.router.",
            ".mlp.experts.",
            ".mlp.post_moe_layernorm.",
        )
    )


def _text_only_gemma4_mapping(
    mapping: Any,
    *,
    qkv_mapping_type: type[Any],
    bridge_gate_up_mapping: type[Any],
    bridge_down_mapping: type[Any],
    art_gate_up_mapping: type[Any],
    art_down_mapping: type[Any],
    global_layer_indices: tuple[int, ...],
    gemma4_moe_padding_sizes: tuple[int, int] | None,
) -> Any:
    megatron_param = mapping.megatron_param.removeprefix("language_model.")
    hf_param = getattr(mapping, "hf_param", None)
    if isinstance(mapping, bridge_gate_up_mapping):
        return _set_gemma4_mapping_padding(
            art_gate_up_mapping(megatron_param, hf_param),
            gemma4_moe_padding_sizes,
        )
    if isinstance(mapping, bridge_down_mapping):
        return _set_gemma4_mapping_padding(
            art_down_mapping(megatron_param, hf_param),
            gemma4_moe_padding_sizes,
        )
    if (
        megatron_param.endswith(".self_attention.linear_qkv.weight")
        and isinstance(hf_param, dict)
        and set(hf_param) == {"q", "k", "v"}
    ):
        return qkv_mapping_type(
            megatron_param,
            hf_param["q"],
            hf_param["k"],
            hf_param["v"],
            global_layer_indices=global_layer_indices,
        )
    cloned = copy(mapping)
    cloned.megatron_param = megatron_param
    return cloned


def _art_gemma4_expert_mapping_types() -> tuple[
    type[Any], type[Any], type[Any], type[Any]
]:
    from megatron.bridge.models.conversion.param_mapping import (
        ColumnParallelMapping,
        FusedExpertMapping,
        FusedGatedExpertMapping,
        RowParallelMapping,
        _align_expert_weight_to_shape,
    )
    from megatron.bridge.models.conversion.utils import (
        get_module_and_param_from_name,
    )
    from megatron.bridge.utils.common_utils import extract_expert_number_from_param

    class _ArtGemma4ExpertGateUpProjMapping(FusedGatedExpertMapping):
        def hf_to_megatron(
            self,
            hf_weights: Any,
            megatron_module: Any,
        ) -> torch.Tensor:
            global_expert_number = extract_expert_number_from_param(self.megatron_param)
            expert_weight = _select_gemma4_expert_weight(
                hf_weights,
                global_expert_number=global_expert_number,
                ep_size=int(self.ep_size),
            )
            normalized_param = self._normalize_expert_param_name(self.megatron_param)
            target_param = get_module_and_param_from_name(
                megatron_module, normalized_param
            )[1]
            full_target_shape = (
                target_param.shape[0] * self.tp_size,
                target_param.shape[1],
            )
            gate_target_shape = (
                full_target_shape[0] // 2,
                full_target_shape[1],
            )
            if full_target_shape[0] % 2 != 0:
                raise ValueError(
                    f"Expected even fused dim for {self.megatron_param}, got {full_target_shape}."
                )
            padding_sizes = _mapping_gemma4_moe_padding_sizes(
                self,
                megatron_module,
            )
            if padding_sizes is None:
                logical, internal = gate_target_shape[0], gate_target_shape[0]
            else:
                logical, internal = padding_sizes
            logical_gate_target_shape = (logical, gate_target_shape[1])
            if (
                isinstance(expert_weight, torch.Tensor)
                and expert_weight.ndim == 3
                and expert_weight.shape[0] == 2
            ):
                gate = _align_expert_weight_to_shape(
                    expert_weight[0],
                    torch.Size(logical_gate_target_shape),
                    "gate",
                )
                up = _align_expert_weight_to_shape(
                    expert_weight[1],
                    torch.Size(logical_gate_target_shape),
                    "up",
                )
            else:
                fused = _align_expert_weight_to_shape(
                    cast(torch.Tensor, expert_weight),
                    torch.Size((2 * logical, gate_target_shape[1])),
                    "gate_up",
                )
                gate, up = torch.chunk(fused, 2, dim=0)
            gate = _pad_dim_right(gate, dim=0, size=internal)
            up = _pad_dim_right(up, dim=0, size=internal)
            return self._gated_mapping.hf_to_megatron(
                {"gate": gate, "up": up},
                megatron_module,
            )

        def megatron_to_hf(
            self,
            megatron_weights: torch.Tensor | None,
            megatron_module: Any | None,
        ) -> dict[str, torch.Tensor]:
            converted = super().megatron_to_hf(megatron_weights, megatron_module)
            if not converted:
                return converted
            padding_sizes = _mapping_gemma4_moe_padding_sizes(
                self,
                megatron_module,
            )
            if padding_sizes is None:
                return converted
            logical, internal = padding_sizes
            return {
                key: _trim_gemma4_gate_up_weight_from_internal(
                    tensor,
                    logical=logical,
                    internal=internal,
                )
                for key, tensor in converted.items()
            }

        def resolve(self, captures: tuple[str, ...]) -> Any:
            return _copy_gemma4_mapping_padding(self, super().resolve(captures))

    class _ArtGemma4ExpertDownProjMapping(FusedExpertMapping):
        def hf_to_megatron(
            self,
            hf_weights: Any,
            megatron_module: Any,
        ) -> torch.Tensor:
            global_expert_number = extract_expert_number_from_param(self.megatron_param)
            expert_weight = _select_gemma4_expert_weight(
                hf_weights,
                global_expert_number=global_expert_number,
                ep_size=int(self.ep_size),
            )
            normalized_param = self._normalize_expert_param_name(self.megatron_param)
            target_param = get_module_and_param_from_name(
                megatron_module, normalized_param
            )[1]
            if self._mapping is None:
                self._detected_type = self._detect_parallelism_type(megatron_module)
                self._mapping = self._get_or_create_mapping(self._detected_type)
            if isinstance(self._mapping, ColumnParallelMapping):
                full_target_shape = (
                    target_param.shape[0] * self.tp_size,
                    target_param.shape[1],
                )
            elif isinstance(self._mapping, RowParallelMapping):
                full_target_shape = (
                    target_param.shape[0],
                    target_param.shape[1] * self.tp_size,
                )
            else:
                full_target_shape = tuple(target_param.shape)
            padding_sizes = _mapping_gemma4_moe_padding_sizes(
                self,
                megatron_module,
            )
            if padding_sizes is None:
                logical_shape = full_target_shape
                internal = None
                padding_axis = None
            else:
                logical, internal = padding_sizes
                padding_axis = _gemma4_down_padding_axis(
                    full_target_shape,
                    internal=internal,
                )
                logical_shape_list = list(full_target_shape)
                logical_shape_list[padding_axis] = logical
                logical_shape = tuple(logical_shape_list)
            aligned = _align_expert_weight_to_shape(
                expert_weight,
                torch.Size(logical_shape),
                "down_proj",
            )
            if internal is not None and padding_axis is not None:
                aligned = _pad_gemma4_down_weight_to_internal(
                    aligned,
                    axis=padding_axis,
                    internal=internal,
                )
            return self._mapping.hf_to_megatron(aligned, megatron_module)

        def megatron_to_hf(
            self,
            megatron_weights: torch.Tensor | None,
            megatron_module: Any | None,
        ) -> dict[str, torch.Tensor]:
            converted = super().megatron_to_hf(megatron_weights, megatron_module)
            if not converted:
                return converted
            padding_sizes = _mapping_gemma4_moe_padding_sizes(
                self,
                megatron_module,
            )
            if padding_sizes is None:
                return converted
            logical, internal = padding_sizes
            return {
                key: _trim_gemma4_down_weight_from_internal(
                    tensor,
                    logical=logical,
                    internal=internal,
                )
                for key, tensor in converted.items()
            }

        def resolve(self, captures: tuple[str, ...]) -> Any:
            return _copy_gemma4_mapping_padding(self, super().resolve(captures))

    return (
        FusedGatedExpertMapping,
        FusedExpertMapping,
        _ArtGemma4ExpertGateUpProjMapping,
        _ArtGemma4ExpertDownProjMapping,
    )


def _select_gemma4_expert_weight(
    hf_weights: Any,
    *,
    global_expert_number: int,
    ep_size: int,
) -> Any:
    from art.megatron.runtime.bridge_runtime import ExpertTensorSlice

    if isinstance(hf_weights, ExpertTensorSlice):
        return hf_weights.get(global_expert_number)
    if isinstance(hf_weights, torch.Tensor) and hf_weights.ndim >= 3:
        if ep_size > 1:
            raise RuntimeError(
                "Gemma 4 EP expert loading expected a sliced fused-expert "
                "HF tensor, but received the full all-expert tensor for "
                f"global expert {global_expert_number}."
            )
        return hf_weights[global_expert_number]
    return hf_weights


def _gemma4_global_layer_indices(hf_config: Any | None) -> tuple[int, ...]:
    text_config = getattr(hf_config, "text_config", hf_config)
    layer_types = getattr(text_config, "layer_types", None)
    if not layer_types:
        return ()
    return tuple(
        layer_index
        for layer_index, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    )


def _megatron_layer_index(megatron_param: str) -> int | None:
    match = _MEGATRON_LAYER_RE.search(megatron_param)
    return None if match is None else int(match.group("layer"))


_GEMMA4_TEXT_ONLY_BRIDGE_REGISTERED = False


def ensure_gemma4_text_only_bridge_registered() -> None:
    global _GEMMA4_TEXT_ONLY_BRIDGE_REGISTERED
    if _GEMMA4_TEXT_ONLY_BRIDGE_REGISTERED:
        return

    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.conversion.transformers_compat import (
        rope_local_base_freq_from_hf,
        rope_theta_from_hf,
    )
    from megatron.bridge.models.gemma.gemma4_bridge import (
        Gemma4Bridge,
        _infer_attn_pattern,
    )
    from megatron.bridge.models.gemma.gemma4_provider import Gemma4ModelProvider
    from megatron.bridge.models.gemma_vl.gemma4_vl_bridge import Gemma4VLBridge
    from megatron.core.models.gpt.gpt_model import GPTModel

    @MegatronModelBridge.register_bridge(  # ty: ignore[invalid-argument-type]
        source="Gemma4UnifiedForConditionalGeneration",
        target=GPTModel,
        provider=Gemma4ModelProvider,
        model_type="gemma4_unified",
    )
    @MegatronModelBridge.register_bridge(  # ty: ignore[invalid-argument-type]
        source="Gemma4ForConditionalGeneration",
        target=GPTModel,
        provider=Gemma4ModelProvider,
        model_type="gemma4",
    )
    class _ArtGemma4TextOnlyBridge(Gemma4Bridge):
        def _text_config(self) -> Any:
            config = getattr(self, "hf_config", None)
            return getattr(config, "text_config", config)

        _native_moe_norms = False

        def build_conversion_tasks(
            self,
            hf_pretrained: Any,
            megatron_model: Any,
            weight_dtype: torch.dtype | None = None,
        ) -> Any:
            # AutoBridge constructs a fresh bridge for loading. Read the layout
            # from the same model that selected the layer spec.
            self._native_moe_norms = _uses_native_moe_norms(megatron_model[0].config)
            return super().build_conversion_tasks(
                hf_pretrained, megatron_model, weight_dtype=weight_dtype
            )

        def maybe_modify_loaded_hf_weight(
            self, hf_param: Any, hf_state_dict: Any
        ) -> Any:
            weights = super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)
            if self._native_moe_norms:
                return weights
            if isinstance(hf_param, dict) and "gate" in hf_param:
                factor = _gemma4_input_scale(hf_param["gate"], hf_state_dict)
                if factor is not None:
                    return {
                        role: (w.float() * factor).to(w.dtype)
                        for role, w in weights.items()
                    }
            if isinstance(hf_param, str):
                factor = _gemma4_input_scale(hf_param, hf_state_dict)
                if factor is not None:
                    return (weights.float() * factor).to(weights.dtype)
            return weights

        def maybe_modify_converted_hf_weight(
            self, task: Any, converted_weights_dict: Any, hf_state_dict: Any
        ) -> Any:
            weights = super().maybe_modify_converted_hf_weight(
                task, converted_weights_dict, hf_state_dict
            )
            if hf_state_dict and not self._native_moe_norms:
                for name, value in weights.items():
                    factor = _gemma4_input_scale(name, hf_state_dict)
                    if factor is not None:
                        weights[name] = (value.float() / factor.to(value.device)).to(
                            value.dtype
                        )
            return weights

        def provider_bridge(self, hf_pretrained: Any) -> Any:
            text_config = getattr(
                hf_pretrained.config,
                "text_config",
                hf_pretrained.config,
            )
            if int(getattr(text_config, "hidden_size_per_layer_input", 0) or 0) > 0:
                raise ValueError(
                    "ART Gemma 4 support currently targets text backbones without "
                    "per-layer embeddings."
                )
            is_moe = bool(getattr(text_config, "enable_moe_block", False))

            sliding = text_config.per_layer_config["sliding_attention"]
            full = text_config.per_layer_config["full_attention"]
            provider_kwargs = self.hf_config_to_provider_kwargs(text_config)
            provider_kwargs["num_query_groups"] = sliding.num_key_value_heads
            provider = Gemma4ModelProvider(**provider_kwargs)
            provider.window_size = getattr(text_config, "sliding_window", 1024)
            provider.rotary_base = (
                rope_local_base_freq_from_hf(text_config),
                rope_theta_from_hf(text_config),
            )
            provider.softmax_scale = 1.0
            provider.kv_channels = sliding.head_dim
            provider.qk_layernorm = True
            provider.global_head_dim = full.head_dim
            provider.num_global_key_value_heads = full.num_key_value_heads
            provider.attention_k_eq_v = getattr(text_config, "attention_k_eq_v", False)
            rope_params = getattr(text_config, "rope_parameters", {})
            if isinstance(rope_params, dict):
                full_attn_rope = rope_params.get("full_attention", {})
                provider.global_rotary_percent = full_attn_rope.get(
                    "partial_rotary_factor",
                    0.25,
                )
            layer_types = getattr(text_config, "layer_types", None)
            if layer_types:
                setattr(provider, "art_gemma4_layer_types", tuple(layer_types))
                provider.interleaved_attn_pattern = _infer_attn_pattern(layer_types)

            if is_moe:
                provider.num_moe_experts = getattr(text_config, "num_experts", 128)
                provider.moe_router_topk = getattr(text_config, "top_k_experts", 8)
                setattr(
                    provider,
                    _GEMMA4_LOGICAL_MOE_FFN_ATTR,
                    getattr(text_config, "moe_intermediate_size", 704),
                )
                provider.moe_ffn_hidden_size = getattr(
                    text_config,
                    "moe_intermediate_size",
                    704,
                )
                _configure_gemma4_moe_internal_padding(provider)
                provider.moe_shared_expert_intermediate_size = getattr(
                    text_config,
                    "intermediate_size",
                    2112,
                )
                provider.moe_shared_expert_overlap = False
                provider.moe_shared_expert_gate = False
                provider.moe_layer_freq = 1
            else:
                setattr(provider, "num_moe_experts", None)
                setattr(provider, "moe_ffn_hidden_size", None)
                setattr(provider, "moe_shared_expert_intermediate_size", None)
                provider.ffn_hidden_size = getattr(text_config, "intermediate_size")
            provider.final_logit_softcapping = getattr(
                text_config,
                "final_logit_softcapping",
                30.0,
            )
            provider.bf16 = True
            provider.params_dtype = torch.bfloat16
            provider.autocast_dtype = torch.bfloat16
            provider.make_vocab_size_divisible_by = 128
            return provider

        def mapping_registry(self) -> Any:
            return _gemma4_text_only_mapping_registry(getattr(self, "hf_config", None))

    _GEMMA4_TEXT_ONLY_BRIDGE_REGISTERED = True
