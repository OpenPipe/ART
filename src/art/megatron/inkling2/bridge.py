"""Megatron Bridge for Thinking Machines Lab's Inkling 2 (`inkling2` & `inkling2_loop`).

Supports:
  - `thinkingmachines/Inkling-2-Mini` (`model_type="inkling2_loop"`, 24 physical / 48 visit layers)
  - `thinkingmachines/Inkling-2-Small` (`model_type="inkling2"`, 48 layers, NVFP4 L0-39 / MXFP8 L40-47)
  - `thinkingmachines/Inkling-2-Small-MXFP8` (`model_type="inkling2"`, 48 layers, MXFP8 all layers)

Key features:
  - Streaming safetensors load via `art_extra_hf_prefetch_keys` prefetching `_scale`, `_amax`,
    and `_outer_scale_denominator` companions in the same shard wave.
  - De-interleaves checkpoint `w13_weight` (`[g0, u0, g1, u1, ...]`) and `w13_weight_scale`
    into `[gate (0..I-1); up (I..2*I-1)]` at load time.
  - Native frozen quantized experts (`ART_INKLING2_QUANT_EXPERTS=1`, default) storing NVFP4
    and MXFP8 bytes directly in `FrozenQuantTEGroupedMLP` without BF16 materialization, OR
    lazy per-expert BF16 dequantization (`ART_INKLING2_QUANT_EXPERTS=0`) for Mini/ablations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
from art.megatron.inkling2.quant_experts import (
    deinterleave_w13,
    dequant_mxfp8_reference,
    dequant_nvfp4_reference,
)
from art.megatron.inkling2.spec import (
    Inkling2TextSpec,
    get_inkling2_decoder_block_spec,
    inkling2_quant_experts_enabled,
    parse_inkling2_hf_quant_config,
    parse_inkling2_text_spec,
)

_LLM = "model.llm"
_EXPERT_SUFFIXES = (".mlp.experts.w13_weight", ".mlp.experts.w2_weight")
_NVFP4_COMPANIONS = ("_scale", "_amax", "_outer_scale_denominator")
_MXFP8_COMPANIONS = ("_scale",)


def _detect_expert_format(
    hf_key: str,
    available_keys: set[str] | frozenset[str],
) -> str | None:
    if f"{hf_key}_amax" in available_keys:
        return "nvfp4"
    if f"{hf_key}_scale" in available_keys:
        return "mxfp8"
    return None


def _companion_keys_for_expert(hf_key: str, fmt: str | None) -> tuple[str, ...]:
    if fmt == "nvfp4":
        return tuple(f"{hf_key}{s}" for s in _NVFP4_COMPANIONS)
    if fmt == "mxfp8":
        return tuple(f"{hf_key}{s}" for s in _MXFP8_COMPANIONS)
    return ()


def _scatter_raw_to_tp(
    mapping: Any,
    splits: list[torch.Tensor] | None,
    target_param: torch.Tensor,
) -> torch.Tensor:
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


class _LazyBf16DequantExperts:
    """Indexable per-expert dequantizer so BF16 mode never materializes all E experts at once."""

    def __init__(
        self,
        fmt: str,
        weight: torch.Tensor,
        scale: torch.Tensor,
        amax: torch.Tensor | None = None,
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


class _Inkling2FrozenQuantGateUpMapping(ColumnParallelMapping):
    """Load native NVFP4/MXFP8/BF16 `w13_weight` + scales into `FrozenQuantColumnParallelGroupedLinear`.

    De-interleaves `[g0, u0, g1, u1, ...]` rows into `[gate (0..I-1); up (I..2*I-1)]` on BOTH
    weight and scale tensors at load time.
    """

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

    def _resolve_target(
        self, megatron_module: torch.nn.Module
    ) -> tuple[Any, torch.Tensor, int, int]:
        normalized = self._normalize_expert_param_name(self.megatron_param)
        linear_mod, _ = get_module_and_param_from_name(megatron_module, normalized)
        global_expert = int(extract_expert_number_from_param(self.megatron_param))
        local_expert = global_expert % int(linear_mod.num_gemms)
        target_param = linear_mod._buffers[f"weight{local_expert}"]
        return linear_mod, target_param, global_expert, local_expert

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        linear_mod, target_param, global_expert, local_expert = self._resolve_target(
            megatron_module
        )
        payload = hf_weights
        if isinstance(payload, tuple):
            fmt = str(payload[0])
            weight_3d = payload[1]
            scale_3d = payload[2] if len(payload) > 2 else None
            amax_1d = payload[3] if len(payload) > 3 else None
            denom = payload[4] if len(payload) > 4 else None
        else:
            fmt = "bf16"
            weight_3d = payload
            scale_3d = None
            amax_1d = None
            denom = None

        w_splits: list[torch.Tensor] | None = None
        s_splits: list[torch.Tensor] | None = None
        if self.tp_rank == 0:
            w_e = deinterleave_w13(weight_3d[global_expert], dim=0)
            if self.tp_size == 1:
                w_splits = [w_e.contiguous()]
            else:
                half = int(w_e.shape[0]) // 2
                gw = torch.chunk(w_e[:half], self.tp_size, dim=0)
                uw = torch.chunk(w_e[half:], self.tp_size, dim=0)
                w_splits = [
                    torch.cat((g, u), dim=0).contiguous()
                    for g, u in zip(gw, uw, strict=True)
                ]
            if scale_3d is not None:
                s_e = deinterleave_w13(scale_3d[global_expert], dim=0)
                if self.tp_size == 1:
                    s_splits = [s_e.contiguous()]
                else:
                    half = int(s_e.shape[0]) // 2
                    gs = torch.chunk(s_e[:half], self.tp_size, dim=0)
                    us = torch.chunk(s_e[half:], self.tp_size, dim=0)
                    s_splits = [
                        torch.cat((g, u), dim=0).contiguous()
                        for g, u in zip(gs, us, strict=True)
                    ]

        if fmt in ("nvfp4", "mxfp8") and linear_mod._scale is not None:
            scale_target = linear_mod._scale[local_expert]
            scale_conv = _scatter_raw_to_tp(self, s_splits, scale_target)
            if scale_conv.data_ptr() != scale_target.data_ptr():
                scale_target.copy_(scale_conv, non_blocking=True)
        if fmt == "nvfp4" and linear_mod._amax is not None and amax_1d is not None:
            amax_val = amax_1d[global_expert].to(
                device=linear_mod._amax.device, dtype=torch.float32, non_blocking=True
            )
            linear_mod._amax[local_expert].copy_(amax_val, non_blocking=True)
        if fmt == "nvfp4" and linear_mod._outer_denom is not None and denom is not None:
            denom_val = denom.reshape(1).to(
                device=linear_mod._outer_denom.device,
                dtype=torch.float32,
                non_blocking=True,
            )
            linear_mod._outer_denom.copy_(denom_val, non_blocking=True)

        return _scatter_raw_to_tp(self, w_splits, target_param)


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
        normalized = self._normalize_expert_param_name(self.megatron_param)
        linear_mod, _ = get_module_and_param_from_name(megatron_module, normalized)
        global_expert = int(extract_expert_number_from_param(self.megatron_param))
        local_expert = global_expert % int(linear_mod.num_gemms)
        target_param = linear_mod._buffers[f"weight{local_expert}"]

        payload = hf_weights
        if isinstance(payload, tuple):
            fmt = str(payload[0])
            weight_3d = payload[1]
            scale_3d = payload[2] if len(payload) > 2 else None
            amax_1d = payload[3] if len(payload) > 3 else None
            denom = payload[4] if len(payload) > 4 else None
        else:
            fmt = "bf16"
            weight_3d = payload
            scale_3d = None
            amax_1d = None
            denom = None

        w_splits: list[torch.Tensor] | None = None
        s_splits: list[torch.Tensor] | None = None
        if self.tp_rank == 0:
            w_e = weight_3d[global_expert]
            if self.tp_size == 1:
                w_splits = [w_e.contiguous()]
            else:
                w_splits = [
                    c.contiguous() for c in torch.chunk(w_e, self.tp_size, dim=1)
                ]
            if scale_3d is not None:
                s_e = scale_3d[global_expert]
                if self.tp_size == 1:
                    s_splits = [s_e.contiguous()]
                else:
                    s_splits = [
                        c.contiguous() for c in torch.chunk(s_e, self.tp_size, dim=1)
                    ]

        if fmt in ("nvfp4", "mxfp8") and linear_mod._scale is not None:
            scale_target = linear_mod._scale[local_expert]
            scale_conv = _scatter_raw_to_tp(self, s_splits, scale_target)
            if scale_conv.data_ptr() != scale_target.data_ptr():
                scale_target.copy_(scale_conv, non_blocking=True)
        if fmt == "nvfp4" and linear_mod._amax is not None and amax_1d is not None:
            amax_val = amax_1d[global_expert].to(
                device=linear_mod._amax.device, dtype=torch.float32, non_blocking=True
            )
            linear_mod._amax[local_expert].copy_(amax_val, non_blocking=True)
        if fmt == "nvfp4" and linear_mod._outer_denom is not None and denom is not None:
            denom_val = denom.reshape(1).to(
                device=linear_mod._outer_denom.device,
                dtype=torch.float32,
                non_blocking=True,
            )
            linear_mod._outer_denom.copy_(denom_val, non_blocking=True)

        return _scatter_raw_to_tp(self, w_splits, target_param)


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
) -> tuple[str, ...]:
    """Read `hf_quant_config.json` from the checkpoint directory if available."""
    default_formats = tuple("bf16" for _ in range(spec.num_hidden_layers))
    candidates: list[Path] = []
    for attr in ("model_name_or_path", "pretrained_model_name_or_path", "local_dir"):
        val = getattr(hf_pretrained, attr, None)
        if isinstance(val, (str, Path)):
            p = Path(val)
            if p.is_dir():
                candidates.append(p)
    config = getattr(hf_pretrained, "config", None)
    name_or_path = getattr(config, "_name_or_path", None)
    if isinstance(name_or_path, str) and name_or_path:
        p = Path(name_or_path)
        if p.is_dir():
            candidates.append(p)
    state_source = getattr(getattr(hf_pretrained, "state", None), "source", None)
    base_path = getattr(state_source, "base_path", None) or getattr(
        state_source, "model_path", None
    )
    if isinstance(base_path, (str, Path)):
        p = Path(base_path)
        if p.is_dir():
            candidates.append(p)

    for directory in candidates:
        qpath = directory / "hf_quant_config.json"
        if qpath.is_file():
            return parse_inkling2_hf_quant_config(
                qpath, num_hidden_layers=spec.num_hidden_layers
            )

    # Fallback: infer per-layer formats directly from safetensors key names if loaded
    state = getattr(hf_pretrained, "state", None)
    if state is not None and hasattr(state, "keys"):
        try:
            keys = set(state.keys())
        except Exception:
            keys = set()
        if keys:
            inferred: list[str] = []
            for idx in range(spec.num_hidden_layers):
                w13 = f"{_LLM}.layers.{idx}.mlp.experts.w13_weight"
                fmt = _detect_expert_format(w13, keys)
                inferred.append(fmt or "bf16")
            return tuple(inferred)

    return default_formats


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

        # Attention projections & clip scales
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

        # Looped core controllers (Inkling-2-Mini layers 6..17)
        if (
            spec.is_looped
            and spec.loop_core_start is not None
            and spec.loop_core_end is not None
            and spec.loop_core_start <= idx < spec.loop_core_end
        ):
            for ctrl in ("attn", "k", "v", "mlp"):
                for wname in ("down_weight", "forget_weight", "gain_weight"):
                    mappings.append(
                        ReplicatedMapping(
                            f"{m_layer}.controller_{ctrl}.{wname}",
                            f"{hf_layer}.controllers.{ctrl}.{wname}",
                        )
                    )

        # Routed experts (native frozen quant vs BF16 mode)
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

        self._inkling2_spec = spec
        self._inkling2_quant_experts = quant_experts
        self._inkling2_layer_quant_formats = layer_formats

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
        provider.inkling2_local_layers = spec.local_layer_ids
        provider.inkling2_sliding_window = spec.sliding_window_size
        provider.inkling2_rel_dim = spec.d_rel
        provider.inkling2_rel_extent = spec.rel_extent
        provider.inkling2_qk_clip_threshold = spec.qk_l2_clip_threshold
        provider.inkling2_rel_clip_threshold = spec.rel_l2_clip_threshold
        provider.inkling2_value_norm = spec.use_value_norm_no_gamma
        provider.inkling2_log_scaling_n_floor = spec.log_scaling_n_floor
        provider.inkling2_log_scaling_alpha = spec.log_scaling_alpha
        provider.inkling2_sconv_kernel_size = spec.sconv_kernel_size
        provider.inkling2_attn_res_block_size = spec.n_layers_per_attn_res_block
        provider.inkling2_attn_res_normalize_values = spec.attn_res_normalize_values
        provider.inkling2_mlp_gate_softcap = spec.mlp_gate_softcap
        provider.inkling2_mlp_up_softcap = spec.mlp_up_softcap
        provider.inkling2_final_logit_softcap = spec.final_logit_softcapping
        provider.inkling2_unpadded_vocab_size = spec.unpadded_vocab_size
        provider.inkling2_loop_core_start = spec.loop_core_start
        provider.inkling2_loop_core_end = spec.loop_core_end
        provider.inkling2_loop_num_passes = spec.loop_num_passes
        provider.inkling2_loop_gate_rank = spec.loop_gate_rank
        provider.inkling2_num_layer_visits = spec.num_layer_visits
        provider.inkling2_quant_experts = quant_experts
        provider.inkling2_expert_quant_by_layer = layer_formats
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

    def art_extra_hf_prefetch_keys(
        self,
        keys: Iterable[str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> list[str]:
        all_keys = self._all_hf_keys(hf_state_dict)
        extra: list[str] = []
        for key in keys:
            if not key.endswith(_EXPERT_SUFFIXES):
                continue
            fmt = _detect_expert_format(key, all_keys)
            extra.extend(_companion_keys_for_expert(key, fmt))
        return extra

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
            return ("bf16", weight) if quant_experts else weight

        scale = hf_state_dict[f"{hf_param}_scale"]
        if fmt == "nvfp4":
            amax = hf_state_dict[f"{hf_param}_amax"]
            denom = hf_state_dict[f"{hf_param}_outer_scale_denominator"]
            if quant_experts:
                return ("nvfp4", weight, scale, amax, denom)
            return _LazyBf16DequantExperts("nvfp4", weight, scale, amax, denom)

        if quant_experts:
            return ("mxfp8", weight, scale)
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
