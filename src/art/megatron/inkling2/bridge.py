"""Megatron Bridge for Thinking Machines Lab's Inkling 2 (`inkling2` & `inkling2_loop`).

Supports:
  - `thinkingmachines/Inkling-2-Mini` (`model_type="inkling2_loop"`, 24 physical / 48 visit layers)
  - `thinkingmachines/Inkling-2-Small` (`model_type="inkling2"`, 48 layers, NVFP4 L0-39 / MXFP8 L40-47)
  - `thinkingmachines/Inkling-2-Small-MXFP8` (`model_type="inkling2"`, 48 layers, MXFP8 all layers)

Key features:
  - Streaming safetensors load via `art_hf_companion_keys` prefetching expert-sliced
    `_scale` & `_amax` tensors alongside scalar `_outer_scale_denominator` in the same wave.
  - De-interleaves checkpoint `w13_weight` (`[g0, u0, g1, u1, ...]`) and `w13_weight_scale`
    into `[gate (0..I-1); up (I..2*I-1)]` at load time.
  - Native frozen quantized experts (`ART_INKLING2_QUANT_EXPERTS=1`, default) storing NVFP4
    and MXFP8 bytes directly in `FrozenQuantTEGroupedMLP` without BF16 materialization, OR
    lazy per-expert BF16 dequantization (`ART_INKLING2_QUANT_EXPERTS=0`) for Mini/ablations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    FusedExpertMapping,
    FusedGatedExpertMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.conversion.utils import get_module_and_param_from_name
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.utils.common_utils import extract_expert_number_from_param
from megatron.core.models.gpt.gpt_model import GPTModel
import torch
import torch.nn.functional as F

from art.megatron.inkling2.layer import install_inkling2_model_patches
from art.megatron.inkling2.quant_dequant import (
    deinterleave_w13,
    dequant_mxfp8_reference,
    dequant_nvfp4_reference,
)
from art.megatron.inkling2.spec import (
    Inkling2QuantFormat,
    Inkling2TextSpec,
    get_inkling2_decoder_block_spec,
    inkling2_quant_experts_enabled,
    parse_inkling2_hf_quant_config,
    parse_inkling2_text_spec,
)
from art.megatron.runtime.bridge_runtime import scatter_raw_tensor_to_tp

_LLM = "model.llm"
_EXPERT_SUFFIXES = (".mlp.experts.w13_weight", ".mlp.experts.w2_weight")


def _detect_expert_format(
    hf_key: str,
    available_keys: set[str] | frozenset[str],
) -> Inkling2QuantFormat | None:
    if f"{hf_key}_amax" in available_keys:
        return "nvfp4"
    if f"{hf_key}_scale" in available_keys:
        return "mxfp8"
    return None


@dataclass(frozen=True)
class _QuantExpertPayload:
    """Typed HF expert tensor bundle passed from `maybe_modify_loaded_hf_weight`."""

    fmt: Inkling2QuantFormat
    weight: Any
    scale: Any | None = None
    amax: Any | None = None
    outer_denom: torch.Tensor | None = None


class _LazyBf16DequantExperts:
    """Indexable per-expert dequantizer so BF16 mode never materializes all E experts at once."""

    def __init__(
        self,
        fmt: Inkling2QuantFormat,
        weight: Any,
        scale: Any,
        amax: Any | None = None,
        outer_denom: torch.Tensor | None = None,
    ) -> None:
        self.fmt = fmt
        self.weight = weight
        self.scale = scale
        self.amax = amax
        self.outer_denom = outer_denom

    def __len__(self) -> int:
        return int(self.weight.shape[0])

    def __getitem__(self, expert_idx: int) -> torch.Tensor:
        w = self.weight[expert_idx]
        s = self.scale[expert_idx]
        if self.fmt == "nvfp4":
            assert self.amax is not None and self.outer_denom is not None
            return dequant_nvfp4_reference(
                w, s, self.amax[expert_idx], self.outer_denom
            ).to(dtype=torch.bfloat16)
        return dequant_mxfp8_reference(w, s).to(dtype=torch.bfloat16)


class _InterleavedBf16GateUpMapping(FusedGatedExpertMapping):
    """BF16 mode (`ART_INKLING2_QUANT_EXPERTS=0`): de-interleave `[E, 2I, H]` -> gate + up."""

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        expert_idx = int(extract_expert_number_from_param(self.megatron_param))
        expert_weight = hf_weights[expert_idx]
        return self._gated_mapping.hf_to_megatron(
            {
                "gate": expert_weight[0::2].contiguous(),
                "up": expert_weight[1::2].contiguous(),
            },
            megatron_module,
        )


def _split_gate_up_tp(tensor_2d: torch.Tensor, tp_size: int) -> list[torch.Tensor]:
    deint = deinterleave_w13(tensor_2d, dim=0)
    if tp_size == 1:
        return [deint.contiguous()]
    half = int(deint.shape[0]) // 2
    gate_chunks = torch.chunk(deint[:half], tp_size, dim=0)
    up_chunks = torch.chunk(deint[half:], tp_size, dim=0)
    return [
        torch.cat((g, u), dim=0).contiguous()
        for g, u in zip(gate_chunks, up_chunks, strict=True)
    ]


def _split_row_tp(tensor_2d: torch.Tensor, tp_size: int) -> list[torch.Tensor]:
    if tp_size == 1:
        return [tensor_2d.contiguous()]
    return [c.contiguous() for c in torch.chunk(tensor_2d, tp_size, dim=1)]


def _load_frozen_quant_expert(
    mapping: Any,
    hf_weights: Any,
    megatron_module: torch.nn.Module,
    *,
    split_fn: Callable[[torch.Tensor, int], list[torch.Tensor]],
) -> torch.Tensor:
    normalized = mapping._normalize_expert_param_name(mapping.megatron_param)
    linear_mod, _ = get_module_and_param_from_name(megatron_module, normalized)
    global_expert = int(extract_expert_number_from_param(mapping.megatron_param))
    local_expert = global_expert % int(linear_mod.num_gemms)
    target_param = linear_mod._buffers[f"weight{local_expert}"]

    payload = (
        hf_weights
        if isinstance(hf_weights, _QuantExpertPayload)
        else _QuantExpertPayload(fmt="bf16", weight=hf_weights)
    )

    w_splits: list[torch.Tensor] | None = None
    s_splits: list[torch.Tensor] | None = None
    if mapping.tp_rank == 0:
        w_splits = split_fn(payload.weight[global_expert], mapping.tp_size)
        if payload.scale is not None:
            s_splits = split_fn(payload.scale[global_expert], mapping.tp_size)

    if payload.fmt in ("nvfp4", "mxfp8") and linear_mod._scale is not None:
        scale_target = linear_mod._scale[local_expert]
        scale_conv = scatter_raw_tensor_to_tp(mapping, s_splits, scale_target)
        if scale_conv.data_ptr() != scale_target.data_ptr():
            scale_target.copy_(scale_conv, non_blocking=True)
    if (
        payload.fmt == "nvfp4"
        and linear_mod._amax is not None
        and payload.amax is not None
    ):
        amax_val = payload.amax[global_expert].to(
            device=linear_mod._amax.device, dtype=torch.float32, non_blocking=True
        )
        linear_mod._amax[local_expert].copy_(amax_val, non_blocking=True)
    if (
        payload.fmt == "nvfp4"
        and linear_mod._outer_denom is not None
        and payload.outer_denom is not None
    ):
        denom_val = payload.outer_denom.reshape(1).to(
            device=linear_mod._outer_denom.device,
            dtype=torch.float32,
            non_blocking=True,
        )
        linear_mod._outer_denom.copy_(denom_val, non_blocking=True)

    return scatter_raw_tensor_to_tp(mapping, w_splits, target_param)


class _Inkling2FrozenQuantGateUpMapping(ColumnParallelMapping):
    """Load native NVFP4/MXFP8/BF16 `w13_weight` + scales into `FrozenQuantColumnParallelGroupedLinear`."""

    is_grouped_export = True

    def __init__(self, megatron_param: str, hf_param: str) -> None:
        super().__init__(megatron_param, hf_param)
        self.allow_hf_name_mismatch = True

    @property
    def group_key(self) -> str:
        return self.hf_param

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        return _load_frozen_quant_expert(
            self, hf_weights, megatron_module, split_fn=_split_gate_up_tp
        )


class _Inkling2FrozenQuantDownMapping(RowParallelMapping):
    """Load native NVFP4/MXFP8/BF16 `w2_weight` + scales into `FrozenQuantRowParallelGroupedLinear`."""

    is_grouped_export = True

    def __init__(self, megatron_param: str, hf_param: str) -> None:
        super().__init__(megatron_param, hf_param)
        self.allow_hf_name_mismatch = True

    @property
    def group_key(self) -> str:
        return self.hf_param

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        return _load_frozen_quant_expert(
            self, hf_weights, megatron_module, split_fn=_split_row_tp
        )


class _Inkling2MessageQueriesMapping(ReplicatedMapping):
    """Merge `middle_cycle_cross_pass_queries` + `middle_cycle_cross_pass_kv_queries` -> `[L_loop, 4, H]`."""

    def __init__(self, megatron_param: str, hf_param: dict[str, str]) -> None:
        super().__init__(megatron_param, hf_param)  # type: ignore[arg-type]
        self.allow_hf_name_mismatch = True

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        if self.tp_rank == 0:
            qm = hf_weights["qm"].float()
            kv = hf_weights["kv"].float()
            qm_u = qm.unflatten(0, (-1, 2))
            kv_u = kv.unflatten(0, (-1, 2))
            # Exact HF Inkling2LoopMergeMessageQueries order: (q, k, v, mlp)
            merged = torch.cat((qm_u[:, :1], kv_u, qm_u[:, 1:]), dim=1).contiguous()
        else:
            merged = torch.empty_like(
                cast(torch.Tensor, getattr(megatron_module, "message_input_query"))
            )
        return super().hf_to_megatron(merged, megatron_module)


class Inkling2GPTModelProvider(GPTModelProvider):
    """GPTModelProvider that installs Inkling 2 patches immediately on `provide()`."""

    def provide(
        self,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> GPTModel:
        model = super().provide(
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )
        install_inkling2_model_patches([model])
        return model


def _register_inkling2_module_types() -> None:
    AutoMapping.register_module_type("Inkling2TransformerLayer", "replicated")
    AutoMapping.register_module_type("Inkling2FinalNorm", "replicated")
    AutoMapping.register_module_type("Inkling2SelfAttention", "column")
    AutoMapping.register_module_type("Inkling2MessageGate", "replicated")
    AutoMapping.register_module_type("FrozenQuantColumnParallelGroupedLinear", "column")
    AutoMapping.register_module_type("FrozenQuantRowParallelGroupedLinear", "row")


def _extract_hf_quant_formats(
    hf_pretrained: Any, spec: Inkling2TextSpec
) -> tuple[Inkling2QuantFormat, ...]:
    """Read `hf_quant_config.json` from the checkpoint directory if available."""
    state = getattr(hf_pretrained, "state", None)
    state_source = getattr(state, "source", None)
    raw_paths = (
        getattr(hf_pretrained, "model_name_or_path", None),
        getattr(hf_pretrained, "pretrained_model_name_or_path", None),
        getattr(hf_pretrained, "local_dir", None),
        getattr(getattr(hf_pretrained, "config", None), "_name_or_path", None),
        getattr(state_source, "base_path", None),
        getattr(state_source, "model_path", None),
    )
    for raw in raw_paths:
        if not isinstance(raw, (str, Path)) or not raw:
            continue
        qpath = Path(raw) / "hf_quant_config.json"
        if qpath.is_file():
            return parse_inkling2_hf_quant_config(
                qpath, num_hidden_layers=spec.num_hidden_layers
            )

    if state is not None and hasattr(state, "keys"):
        keys = set(state.keys())
        if keys:
            return tuple(
                _detect_expert_format(
                    f"{_LLM}.layers.{idx}.mlp.experts.w13_weight", keys
                )
                or "bf16"
                for idx in range(spec.num_hidden_layers)
            )

    return tuple("bf16" for _ in range(spec.num_hidden_layers))


def _inkling2_mapping_registry(
    spec: Inkling2TextSpec,
    *,
    quant_experts: bool,
) -> MegatronMappingRegistry:
    _register_inkling2_module_types()
    local_layers = set(spec.local_layer_ids)
    mappings: list[Any] = [
        AutoMapping("embedding.word_embeddings.weight", f"{_LLM}.embed.weight"),
        ReplicatedMapping("embedding.embed_norm.weight", f"{_LLM}.embed_norm.weight"),
        ReplicatedMapping("decoder.final_layernorm.weight", f"{_LLM}.norm.weight"),
        ReplicatedMapping(
            "decoder.final_layernorm.output_res_query",
            f"{_LLM}.attn_res.output_query",
        ),
        AutoMapping("output_layer.weight", f"{_LLM}.unembed.weight"),
    ]

    if spec.is_looped:
        mappings.append(
            _Inkling2MessageQueriesMapping(
                "decoder.message_input_query",
                {
                    "qm": f"{_LLM}.middle_cycle_cross_pass_queries",
                    "kv": f"{_LLM}.middle_cycle_cross_pass_kv_queries",
                },
            )
        )

    for idx in range(spec.num_hidden_layers):
        hf_layer = f"{_LLM}.layers.{idx}"
        hf_attn = f"{hf_layer}.attn"
        m_layer = f"decoder.layers.{idx}"
        m_attn = f"{m_layer}.self_attention"

        for m_name, hf_name in (
            ("wq_du.weight", "wq_du.weight"),
            ("wk_dv.weight", "wk_dv.weight"),
            ("wv_dv.weight", "wv_dv.weight"),
            ("wr_du.weight", "wr_du.weight"),
            ("gate_attn.weight", "gate_attn.weight"),
            ("attn_sink_proj.weight", "attn_sink_proj.weight"),
            ("q_l2_clip_scale", "q_l2_clip.scale"),
            ("rel_l2_clip_scale", "rel_l2_clip.scale"),
        ):
            mappings.append(
                ColumnParallelMapping(f"{m_attn}.{m_name}", f"{hf_attn}.{hf_name}")
            )

        mappings.extend(
            [
                RowParallelMapping(f"{m_attn}.wo_ud.weight", f"{hf_attn}.wo_ud.weight"),
                ReplicatedMapping(
                    f"{m_attn}.rel_logits_proj", f"{hf_attn}.rel_logits_proj.proj"
                ),
                ReplicatedMapping(
                    f"{m_attn}.attn_sconv_weight", f"{hf_layer}.attn_sconv.weight"
                ),
                ReplicatedMapping(
                    f"{m_layer}.pre_mlp_layernorm.weight", f"{hf_layer}.mlp_norm.weight"
                ),
                ReplicatedMapping(
                    f"{m_layer}.mlp_sconv_weight", f"{hf_layer}.mlp_sconv.weight"
                ),
                ReplicatedMapping(
                    f"{m_layer}.mlp.router.weight", f"{hf_layer}.mlp.gate.weight"
                ),
                ReplicatedMapping(
                    f"{m_layer}.mlp.router.expert_bias", f"{hf_layer}.mlp.gate.bias"
                ),
                ReplicatedMapping(
                    f"{m_layer}.mlp_res_query", f"{_LLM}.attn_res.mlp_queries.{idx}"
                ),
            ]
        )

        if idx in local_layers:
            mappings.extend(
                [
                    ReplicatedMapping(
                        f"{m_layer}.input_layernorm.weight",
                        f"{hf_layer}.attn_norm.weight",
                    ),
                    ColumnParallelMapping(
                        f"{m_attn}.k_sconv_weight", f"{hf_attn}.k_sconv.weight"
                    ),
                    ColumnParallelMapping(
                        f"{m_attn}.v_sconv_weight", f"{hf_attn}.v_sconv.weight"
                    ),
                ]
            )
        else:
            mappings.extend(
                [
                    ReplicatedMapping(
                        f"{m_layer}.input_layernorm.weight",
                        f"{hf_layer}.q_input_norm.weight",
                    ),
                    ReplicatedMapping(
                        f"{m_layer}.k_input_norm.weight",
                        f"{hf_layer}.k_input_norm.weight",
                    ),
                    ReplicatedMapping(
                        f"{m_layer}.v_input_norm.weight",
                        f"{hf_layer}.v_input_norm.weight",
                    ),
                    RowParallelMapping(
                        f"{m_attn}.k_sconv_static", f"{hf_attn}.k_sconv.static_w"
                    ),
                    ColumnParallelMapping(
                        f"{m_attn}.k_sconv_proj", f"{hf_attn}.k_sconv.weight_proj"
                    ),
                    RowParallelMapping(
                        f"{m_attn}.v_sconv_static", f"{hf_attn}.v_sconv.static_w"
                    ),
                    ColumnParallelMapping(
                        f"{m_attn}.v_sconv_proj", f"{hf_attn}.v_sconv.weight_proj"
                    ),
                ]
            )

        if idx > 0:
            mappings.append(
                ReplicatedMapping(
                    f"{m_layer}.attn_res_query",
                    f"{_LLM}.attn_res.attn_queries.{idx - 1}",
                )
            )

        if spec.loop is not None and spec.loop.core_start <= idx < spec.loop.core_end:
            for ctrl in ("attn", "k", "v", "mlp"):
                for wname in ("down_weight", "forget_weight", "gain_weight"):
                    mappings.append(
                        ReplicatedMapping(
                            f"{m_layer}.controller_{ctrl}.{wname}",
                            f"{hf_layer}.controllers.{ctrl}.{wname}",
                        )
                    )

        if quant_experts:
            mappings.extend(
                [
                    _Inkling2FrozenQuantGateUpMapping(
                        f"{m_layer}.mlp.experts.linear_fc1.weight*",
                        f"{hf_layer}.mlp.experts.w13_weight",
                    ),
                    _Inkling2FrozenQuantDownMapping(
                        f"{m_layer}.mlp.experts.linear_fc2.weight*",
                        f"{hf_layer}.mlp.experts.w2_weight",
                    ),
                ]
            )
        else:
            mappings.extend(
                [
                    _InterleavedBf16GateUpMapping(
                        f"{m_layer}.mlp.experts.linear_fc1.weight*",
                        f"{hf_layer}.mlp.experts.w13_weight",
                    ),
                    FusedExpertMapping(
                        f"{m_layer}.mlp.experts.linear_fc2.weight*",
                        f"{hf_layer}.mlp.experts.w2_weight",
                    ),
                ]
            )

    return MegatronMappingRegistry(*mappings)


class ArtInkling2TextOnlyBridge(MegatronModelBridge):
    """Text-only Megatron Bridge for Inkling 2 (`Inkling2ForConditionalGeneration`)."""

    def provider_bridge(self, hf_pretrained: Any) -> GPTModelProvider:
        spec = parse_inkling2_text_spec(hf_pretrained.config)
        quant_experts = inkling2_quant_experts_enabled()
        layer_formats = _extract_hf_quant_formats(hf_pretrained, spec)
        spec = replace(spec, expert_quant_by_layer=layer_formats)

        self._inkling2_spec = spec
        self._inkling2_quant_experts = quant_experts

        dtype = torch.bfloat16
        vocab_size = int(spec.vocab_size)
        make_div = 128 if vocab_size % 128 == 0 else 64

        provider = cast(
            Any,
            Inkling2GPTModelProvider(
                num_layers=spec.num_hidden_layers,
                hidden_size=spec.hidden_size,
                ffn_hidden_size=spec.moe_intermediate_size,
                num_attention_heads=spec.num_attention_heads,
                num_query_groups=spec.num_key_value_heads,
                kv_channels=spec.head_dim,
                vocab_size=vocab_size,
                make_vocab_size_divisible_by=make_div,
                should_pad_vocab=False,
                seq_length=spec.model_max_length,
                normalization="RMSNorm",
                layernorm_epsilon=spec.rms_norm_eps,
                activation_func=F.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
                add_qkv_bias=False,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                share_embeddings_and_output_weights=False,
                position_embedding_type="none",
                params_dtype=dtype,
                bf16=True,
                fp16=False,
                num_moe_experts=spec.n_routed_experts,
                moe_ffn_hidden_size=spec.moe_intermediate_size,
                moe_layer_freq=[1] * spec.num_hidden_layers,
                moe_router_topk=spec.num_experts_per_tok,
                moe_router_score_function="sigmoid",
                moe_router_pre_softmax=False,
                moe_router_topk_scaling_factor=spec.route_scale,
                moe_router_enable_expert_bias=spec.use_gate_bias,
                moe_router_bias_update_rate=0.0,
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="none",
                moe_aux_loss_coeff=0.0,
                moe_grouped_gemm=True,
                moe_permute_fusion=True,
                moe_token_dispatcher_type="alltoall",
                moe_shared_expert_overlap=False,
                bias_activation_fusion=False,
                bias_dropout_fusion=False,
                attention_softmax_in_fp32=True,
                activation_func_tanh_clamp_scale=(
                    spec.mlp_gate_softcap if spec.mlp_gate_softcap > 0.0 else None
                ),
                activation_func_tanh_clamp_scale_linear=(
                    spec.mlp_up_softcap
                    if spec.mlp_gate_softcap > 0.0 and spec.mlp_up_softcap > 0.0
                    else None
                ),
            ),
        )
        provider.transformer_layer_spec = get_inkling2_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.inkling2_spec = spec
        provider.inkling2_quant_experts = quant_experts
        provider.art_num_route_layers = spec.num_layer_visits
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        spec = getattr(self, "_inkling2_spec", None)
        if spec is None:
            if getattr(self, "hf_config", None) is None:
                raise ValueError(
                    "Inkling 2 mapping_registry requires provider_bridge or hf_config"
                )
            spec = parse_inkling2_text_spec(self.hf_config)
        quant_experts = bool(
            getattr(self, "_inkling2_quant_experts", inkling2_quant_experts_enabled())
        )
        return _inkling2_mapping_registry(spec, quant_experts=quant_experts)

    def _all_hf_keys(self, hf_state_dict: Mapping[str, Any]) -> frozenset[str]:
        cached = getattr(self, "_inkling2_hf_key_cache", None)
        cache_id = id(hf_state_dict)
        if cached is not None and cached[0] == cache_id:
            return cached[1]
        keys = frozenset(hf_state_dict.keys())
        self._inkling2_hf_key_cache = (cache_id, keys)
        return keys

    def art_hf_companion_keys(
        self,
        keys: Iterable[str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
        """Return ``{hf_key: (expert_sliced_companions, direct_companions)}``."""
        all_keys = self._all_hf_keys(hf_state_dict)
        companions: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for key in keys:
            if not key.endswith(_EXPERT_SUFFIXES):
                continue
            fmt = _detect_expert_format(key, all_keys)
            if fmt == "nvfp4":
                companions[key] = (
                    (f"{key}_scale", f"{key}_amax"),
                    (f"{key}_outer_scale_denominator",),
                )
            elif fmt == "mxfp8":
                companions[key] = ((f"{key}_scale",), ())
        return companions

    def maybe_modify_loaded_hf_weight(
        self,
        hf_param: str | dict[str, str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> Any:
        if isinstance(hf_param, dict):
            return {name: hf_state_dict[param] for name, param in hf_param.items()}

        if not hf_param.endswith(_EXPERT_SUFFIXES):
            return hf_state_dict[hf_param]

        quant_experts = bool(
            getattr(self, "_inkling2_quant_experts", inkling2_quant_experts_enabled())
        )
        all_keys = self._all_hf_keys(hf_state_dict)
        fmt = _detect_expert_format(hf_param, all_keys)
        weight = hf_state_dict[hf_param]
        if fmt is None:
            return (
                _QuantExpertPayload(fmt="bf16", weight=weight)
                if quant_experts
                else weight
            )

        scale = hf_state_dict[f"{hf_param}_scale"]
        if fmt == "nvfp4":
            amax = hf_state_dict[f"{hf_param}_amax"]
            denom = hf_state_dict[f"{hf_param}_outer_scale_denominator"]
            if quant_experts:
                return _QuantExpertPayload(
                    fmt="nvfp4",
                    weight=weight,
                    scale=scale,
                    amax=amax,
                    outer_denom=denom,
                )
            return _LazyBf16DequantExperts("nvfp4", weight, scale, amax, denom)

        if quant_experts:
            return _QuantExpertPayload(fmt="mxfp8", weight=weight, scale=scale)
        return _LazyBf16DequantExperts("mxfp8", weight, scale)


class ArtInkling2LoopTextOnlyBridge(ArtInkling2TextOnlyBridge):
    """Text-only Megatron Bridge for Inkling-2-Mini (`Inkling2LoopForConditionalGeneration`)."""


_INKLING2_BRIDGE_REGISTERED = False


def ensure_inkling2_bridge_registered() -> None:
    global _INKLING2_BRIDGE_REGISTERED
    if _INKLING2_BRIDGE_REGISTERED:
        return
    MegatronModelBridge.register_bridge(
        source="Inkling2ForConditionalGeneration",
        target=GPTModel,
        provider=Inkling2GPTModelProvider,
        model_type="inkling2",
    )(ArtInkling2TextOnlyBridge)  # ty: ignore[invalid-argument-type]
    MegatronModelBridge.register_bridge(
        source="Inkling2LoopForConditionalGeneration",
        target=GPTModel,
        provider=Inkling2GPTModelProvider,
        model_type="inkling2_loop",
    )(ArtInkling2LoopTextOnlyBridge)  # ty: ignore[invalid-argument-type]
    _INKLING2_BRIDGE_REGISTERED = True


__all__ = [
    "ArtInkling2LoopTextOnlyBridge",
    "ArtInkling2TextOnlyBridge",
    "Inkling2GPTModelProvider",
    "ensure_inkling2_bridge_registered",
]
