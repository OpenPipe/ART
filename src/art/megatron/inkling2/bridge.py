from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
import re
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
from megatron.bridge.models.conversion.utils import (
    get_module_and_param_from_name,
    unwrap_model,
)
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
_EXPERT_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.mlp\.experts\.")


def _layer_idx_from_hf_expert_key(hf_key: str) -> int | None:
    match = _EXPERT_LAYER_IDX_RE.search(hf_key)
    return int(match.group(1)) if match is not None else None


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
    fmt: Inkling2QuantFormat
    weight: Any
    scale: Any | None = None
    amax: Any | None = None
    outer_denom: torch.Tensor | None = None


class _LazyBf16DequantExperts:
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
    tp_rank0_only_hf_read = True

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        if self.tp_rank != 0:
            return self._gated_mapping.hf_to_megatron(None, megatron_module)
        expert_idx = int(extract_expert_number_from_param(self.megatron_param))
        expert_weight = hf_weights[expert_idx]
        return self._gated_mapping.hf_to_megatron(
            {
                "gate": expert_weight[0::2].contiguous(),
                "up": expert_weight[1::2].contiguous(),
            },
            megatron_module,
        )


class _Bf16DownExpertMapping(FusedExpertMapping):
    tp_rank0_only_hf_read = True

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        if self.tp_rank != 0:
            if self._mapping is None:
                self._detected_type = self._detect_parallelism_type(megatron_module)
                self._mapping = self._get_or_create_mapping(self._detected_type)
            return self._mapping.hf_to_megatron(None, megatron_module)
        return super().hf_to_megatron(hf_weights, megatron_module)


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
    linear_mod, target_param = get_module_and_param_from_name(
        megatron_module, normalized
    )
    global_expert = int(extract_expert_number_from_param(mapping.megatron_param))
    local_expert = global_expert % int(linear_mod.num_gemms)
    weight_buf = getattr(linear_mod, "_weight_q", None)
    weight_target = weight_buf[local_expert] if weight_buf is not None else target_param

    payload: _QuantExpertPayload | None = None
    if hf_weights is not None:
        payload = (
            hf_weights
            if isinstance(hf_weights, _QuantExpertPayload)
            else _QuantExpertPayload(fmt="bf16", weight=hf_weights)
        )

    w_splits: list[torch.Tensor] | None = None
    s_splits: list[torch.Tensor] | None = None
    if mapping.tp_rank == 0:
        assert payload is not None
        w_splits = split_fn(payload.weight[global_expert], mapping.tp_size)
        if payload.scale is not None:
            s_splits = split_fn(payload.scale[global_expert], mapping.tp_size)

    scale_buf = getattr(linear_mod, "_scale", None)
    if scale_buf is not None:
        scale_target = scale_buf[local_expert]
        scale_conv = scatter_raw_tensor_to_tp(mapping, s_splits, scale_target)
        if scale_conv.data_ptr() != scale_target.data_ptr():
            scale_target.copy_(scale_conv, non_blocking=True)

    amax_buf = getattr(linear_mod, "_amax", None)
    if amax_buf is not None:
        amax_target = amax_buf[local_expert : local_expert + 1]
        if mapping.tp_rank == 0:
            assert payload is not None and payload.amax is not None
            amax_val = (
                payload.amax[global_expert]
                .reshape(1)
                .to(device=amax_buf.device, dtype=torch.float32, non_blocking=True)
            )
        else:
            amax_val = torch.empty(1, device=amax_buf.device, dtype=torch.float32)
        if mapping.tp_size > 1:
            amax_val = mapping.broadcast_tensor_to_tp_ranks(amax_val, src_rank=0)
        amax_target.copy_(amax_val, non_blocking=True)

    denom_buf = getattr(linear_mod, "_outer_denom", None)
    if denom_buf is not None:
        if mapping.tp_rank == 0:
            assert payload is not None and payload.outer_denom is not None
            denom_val = payload.outer_denom.reshape(1).to(
                device=denom_buf.device,
                dtype=torch.float32,
                non_blocking=True,
            )
        else:
            denom_val = torch.empty(1, device=denom_buf.device, dtype=torch.float32)
        if mapping.tp_size > 1:
            denom_val = mapping.broadcast_tensor_to_tp_ranks(denom_val, src_rank=0)
        denom_buf.copy_(denom_val, non_blocking=True)

    return scatter_raw_tensor_to_tp(mapping, w_splits, weight_target)


class _FrozenQuantExpertMappingMixin:
    is_grouped_export = True
    tp_rank0_only_hf_read = True
    hf_param: str
    allow_hf_name_mismatch = True

    @property
    def group_key(self) -> str:
        return self.hf_param

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        del global_param_name
        return ()


class _Inkling2FrozenQuantGateUpMapping(
    _FrozenQuantExpertMappingMixin, ColumnParallelMapping
):
    def __init__(self, megatron_param: str, hf_param: str) -> None:
        ColumnParallelMapping.__init__(self, megatron_param, hf_param)
        self.allow_hf_name_mismatch = True

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        return _load_frozen_quant_expert(
            self, hf_weights, megatron_module, split_fn=_split_gate_up_tp
        )


class _Inkling2FrozenQuantDownMapping(
    _FrozenQuantExpertMappingMixin, RowParallelMapping
):
    def __init__(self, megatron_param: str, hf_param: str) -> None:
        RowParallelMapping.__init__(self, megatron_param, hf_param)
        self.allow_hf_name_mismatch = True

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        return _load_frozen_quant_expert(
            self, hf_weights, megatron_module, split_fn=_split_row_tp
        )


class _Inkling2MessageQueriesMapping(ReplicatedMapping):
    tp_rank0_only_hf_read = True

    def __init__(self, megatron_param: str, hf_param: dict[str, str]) -> None:
        super().__init__(megatron_param, hf_param)
        self.allow_hf_name_mismatch = True

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: torch.nn.Module,
    ) -> torch.Tensor:
        if self.tp_rank == 0:
            q_query, mlp_query = (
                hf_weights["q_mlp"].float().unflatten(0, (-1, 2)).unbind(1)
            )
            k_query, v_query = hf_weights["kv"].float().unflatten(0, (-1, 2)).unbind(1)
            merged = torch.stack(
                (q_query, k_query, v_query, mlp_query), dim=1
            ).contiguous()
        else:
            target = getattr(megatron_module, "message_input_query", None)
            if target is None:
                _, target = get_module_and_param_from_name(
                    megatron_module, self.megatron_param
                )
            merged = torch.empty_like(cast(torch.Tensor, target))
        return super().hf_to_megatron(merged, megatron_module)


class Inkling2GPTModelProvider(GPTModelProvider):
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
    state = getattr(hf_pretrained, "state", None)
    state_source = getattr(state, "source", None)
    raw_paths = (
        getattr(hf_pretrained, "model_name_or_path", None),
        getattr(hf_pretrained, "pretrained_model_name_or_path", None),
        getattr(hf_pretrained, "local_dir", None),
        getattr(getattr(hf_pretrained, "config", None), "_name_or_path", None),
        getattr(state_source, "path", None),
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


_ATTN_COLUMN_MAPPINGS: tuple[tuple[str, str], ...] = (
    ("wq_du.weight", "wq_du.weight"),
    ("wk_dv.weight", "wk_dv.weight"),
    ("wv_dv.weight", "wv_dv.weight"),
    ("wr_du.weight", "wr_du.weight"),
    ("gate_attn.weight", "gate_attn.weight"),
    ("attn_sink_proj.weight", "attn_sink_proj.weight"),
    ("q_l2_clip_scale", "q_l2_clip.scale"),
    ("rel_l2_clip_scale", "rel_l2_clip.scale"),
)


def _layer_mappings(
    idx: int,
    spec: Inkling2TextSpec,
    *,
    is_local: bool,
    quant_experts: bool,
) -> list[Any]:
    hf_layer = f"{_LLM}.layers.{idx}"
    hf_attn = f"{hf_layer}.attn"
    m_layer = f"decoder.layers.{idx}"
    m_attn = f"{m_layer}.self_attention"

    mappings: list[Any] = [
        ColumnParallelMapping(f"{m_attn}.{m_name}", f"{hf_attn}.{hf_name}")
        for m_name, hf_name in _ATTN_COLUMN_MAPPINGS
    ]
    mappings.extend(
        (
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
        )
    )

    if is_local:
        mappings.extend(
            (
                ReplicatedMapping(
                    f"{m_layer}.input_layernorm.weight", f"{hf_layer}.attn_norm.weight"
                ),
                ColumnParallelMapping(
                    f"{m_attn}.k_sconv_weight", f"{hf_attn}.k_sconv.weight"
                ),
                ColumnParallelMapping(
                    f"{m_attn}.v_sconv_weight", f"{hf_attn}.v_sconv.weight"
                ),
            )
        )
    else:
        mappings.extend(
            (
                ReplicatedMapping(
                    f"{m_layer}.input_layernorm.weight",
                    f"{hf_layer}.q_input_norm.weight",
                ),
                ReplicatedMapping(
                    f"{m_layer}.k_input_norm.weight", f"{hf_layer}.k_input_norm.weight"
                ),
                ReplicatedMapping(
                    f"{m_layer}.v_input_norm.weight", f"{hf_layer}.v_input_norm.weight"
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
            )
        )

    if idx > 0:
        mappings.append(
            ReplicatedMapping(
                f"{m_layer}.attn_res_query", f"{_LLM}.attn_res.attn_queries.{idx - 1}"
            )
        )

    if spec.loop is not None and spec.loop.core_start <= idx < spec.loop.core_end:
        mappings.extend(
            ReplicatedMapping(
                f"{m_layer}.controller_{ctrl}.{wname}",
                f"{hf_layer}.controllers.{ctrl}.{wname}",
            )
            for ctrl in ("attn", "k", "v", "mlp")
            for wname in ("down_weight", "forget_weight", "gain_weight")
        )

    use_quant_layer = quant_experts and spec.quant_format_for_layer(idx) in (
        "nvfp4",
        "mxfp8",
    )
    fc1_cls = (
        _Inkling2FrozenQuantGateUpMapping
        if use_quant_layer
        else _InterleavedBf16GateUpMapping
    )
    fc2_cls = (
        _Inkling2FrozenQuantDownMapping if use_quant_layer else _Bf16DownExpertMapping
    )
    mappings.append(
        fc1_cls(
            f"{m_layer}.mlp.experts.linear_fc1.weight*",
            f"{hf_layer}.mlp.experts.w13_weight",
        )
    )
    mappings.append(
        fc2_cls(
            f"{m_layer}.mlp.experts.linear_fc2.weight*",
            f"{hf_layer}.mlp.experts.w2_weight",
        )
    )
    return mappings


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
                    "q_mlp": f"{_LLM}.middle_cycle_cross_pass_queries",
                    "kv": f"{_LLM}.middle_cycle_cross_pass_kv_queries",
                },
            )
        )
    for idx in range(spec.num_hidden_layers):
        mappings.extend(
            _layer_mappings(
                idx,
                spec,
                is_local=idx in local_layers,
                quant_experts=quant_experts,
            )
        )
    return MegatronMappingRegistry(*mappings)


class ArtInkling2TextOnlyBridge(MegatronModelBridge):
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
                # Match Inkling vLLM: avoid rounding the projection before LoRA and softcap.
                logit_dtype=torch.float32,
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

    def _resolve_spec_and_quant(
        self,
        *,
        hf_pretrained: Any = None,
        megatron_model: Any = None,
    ) -> tuple[Inkling2TextSpec, bool]:
        if megatron_model is not None:
            chunks = (
                megatron_model if isinstance(megatron_model, list) else [megatron_model]
            )
            unwrapped = unwrap_model(chunks)
            first = unwrapped[0] if isinstance(unwrapped, list) else unwrapped
            model_cfg = getattr(first, "config", None)
            model_spec = getattr(model_cfg, "inkling2_spec", None)
            if isinstance(model_spec, Inkling2TextSpec):
                quant_experts = bool(
                    getattr(
                        model_cfg,
                        "inkling2_quant_experts",
                        inkling2_quant_experts_enabled(),
                    )
                )
                return model_spec, quant_experts

        spec = getattr(self, "_inkling2_spec", None)
        quant_experts = bool(
            getattr(self, "_inkling2_quant_experts", inkling2_quant_experts_enabled())
        )
        if spec is not None:
            return spec, quant_experts

        hp = (
            hf_pretrained
            if hf_pretrained is not None
            else getattr(self, "hf_pretrained", None)
        )
        hf_config = (
            getattr(hp, "config", None)
            if hp is not None
            else getattr(self, "hf_config", None)
        )
        if hf_config is None:
            raise ValueError(
                "Inkling 2 mapping_registry requires provider_bridge, hf_pretrained, or hf_config"
            )
        spec = parse_inkling2_text_spec(hf_config)
        if hp is not None:
            layer_formats = _extract_hf_quant_formats(hp, spec)
            spec = replace(spec, expert_quant_by_layer=layer_formats)
        return spec, quant_experts

    def build_conversion_tasks(
        self,
        hf_pretrained: Any,
        megatron_model: Any,
        weight_dtype: torch.dtype | None = None,
    ) -> Any:
        # `AutoBridge._model_bridge` instantiates a fresh bridge per access, so
        # `provider_bridge()` state is not preserved onto the loader instance.
        # Sync the spec and quant toggle from `megatron_model` / `hf_pretrained`
        # before `mapping_registry()` and `maybe_modify_loaded_hf_weight()` run.
        spec, quant_experts = self._resolve_spec_and_quant(
            hf_pretrained=hf_pretrained,
            megatron_model=megatron_model,
        )
        self._inkling2_spec = spec
        self._inkling2_quant_experts = quant_experts
        return super().build_conversion_tasks(
            hf_pretrained,
            megatron_model,
            weight_dtype=weight_dtype,
        )

    def mapping_registry(self) -> MegatronMappingRegistry:
        spec, quant_experts = self._resolve_spec_and_quant()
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
        cached_spec = getattr(self, "_inkling2_spec", None)
        if quant_experts and isinstance(cached_spec, Inkling2TextSpec):
            layer_idx = _layer_idx_from_hf_expert_key(hf_param)
            if layer_idx is not None and cached_spec.quant_format_for_layer(
                layer_idx
            ) not in ("nvfp4", "mxfp8"):
                quant_experts = False
        all_keys = self._all_hf_keys(hf_state_dict)
        fmt = _detect_expert_format(hf_param, all_keys)
        weight = hf_state_dict[hf_param]
        if fmt is None:
            return weight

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
