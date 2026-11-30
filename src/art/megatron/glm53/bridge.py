"""Megatron Bridge for `zai-org/GLM-5.3-Flash` (`glm5_next` -> text-only `GPTModel`).

Maps `model.language_model.*` + `lm_head.weight` directly onto `GPTModel`, skipping
`model.visual.*` and MTP `layers.45.*`:
  - Prefetches `*.weight_scale_inv` alongside FP8 weights in `_fast_weight_loader.py`
    shard waves via `art_extra_hf_prefetch_keys`.
  - Dequantizes non-expert FP8 weights (MLA `q_a`/`q_b`/`kv_a`/`o_proj`, dense MLPs,
    shared experts) on GPU via `dequant_block128_fp8_2d`.
  - Loads routed experts either dequantized to BF16 (`ART_GLM53_FP8_EXPERTS=0`) or
    permanently frozen in native blockwise `[128, 128]` FP8 E4M3 + FP32 `scale_inv`
    buffers (`ART_GLM53_FP8_EXPERTS=1`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.mla_provider import MLAModelProvider
from megatron.core.models.gpt.gpt_model import GPTModel
import torch
import torch.nn.functional as F

from art.megatron.glm53.fp8_experts import dequant_block128_fp8_2d
from art.megatron.glm53.layer import glm53_fp8_experts_enabled
from art.megatron.glm53.spec import get_glm53_decoder_block_spec


def _text_config(hf_config: Any) -> Any:
    return getattr(hf_config, "text_config", hf_config)


def _is_routed_expert_weight_key(hf_param: str) -> bool:
    return ".mlp.experts." in hf_param and hf_param.endswith(".weight")


def _load_glm53_hf_tensor(
    hf_param: str,
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    keep_fp8_routed_experts: bool,
) -> Any:
    weight = hf_state_dict[hf_param]
    if weight.dtype is not torch.float8_e4m3fn:
        return weight
    scale_key = f"{hf_param}_scale_inv"
    try:
        scale_inv = hf_state_dict[scale_key]
    except KeyError as exc:
        raise ValueError(
            f"GLM-5.3 FP8 weight {hf_param!r} requires blockwise scale {scale_key!r}."
        ) from exc
    if keep_fp8_routed_experts and _is_routed_expert_weight_key(hf_param):
        return (weight, scale_inv)
    return dequant_block128_fp8_2d(weight, scale_inv)


def _scatter_fp8_or_fp32_to_tp(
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


class _Glm53Fp8ExpertGateUpMapping(GatedMLPMapping):
    """Load/shard raw FP8 weights + paired FP32 `scale_inv` for `FrozenFp8ColumnParallelGroupedLinear`."""

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: Any,
    ) -> torch.Tensor:
        from megatron.bridge.models.conversion.utils import (
            get_module_and_param_from_name,
        )
        from megatron.bridge.utils.common_utils import (
            extract_expert_number_from_param,
        )

        normalized = self._normalize_expert_param_name(self.megatron_param)
        linear_mod, target_param = get_module_and_param_from_name(
            megatron_module, normalized
        )
        global_expert = extract_expert_number_from_param(self.megatron_param)
        local_expert = int(global_expert) % int(linear_mod.num_gemms)
        scale_target = linear_mod._buffers[f"scale_inv{local_expert}"]

        if self.tp_rank == 0:
            gate_w, gate_s = cast(tuple[torch.Tensor, torch.Tensor], hf_weights["gate"])
            up_w, up_s = cast(tuple[torch.Tensor, torch.Tensor], hf_weights["up"])
            if self.tp_size == 1:
                w_splits: list[torch.Tensor] | None = [
                    torch.cat((gate_w, up_w), dim=0).contiguous()
                ]
                s_splits: list[torch.Tensor] | None = [
                    torch.cat((gate_s, up_s), dim=0).contiguous()
                ]
            else:
                gw_c = torch.chunk(gate_w, self.tp_size, dim=0)
                uw_c = torch.chunk(up_w, self.tp_size, dim=0)
                gs_c = torch.chunk(gate_s, self.tp_size, dim=0)
                us_c = torch.chunk(up_s, self.tp_size, dim=0)
                w_splits = [
                    torch.cat((g, u), dim=0).contiguous()
                    for g, u in zip(gw_c, uw_c, strict=True)
                ]
                s_splits = [
                    torch.cat((g, u), dim=0).contiguous()
                    for g, u in zip(gs_c, us_c, strict=True)
                ]
        else:
            w_splits = None
            s_splits = None

        scale_converted = _scatter_fp8_or_fp32_to_tp(self, s_splits, scale_target)
        if scale_converted.data_ptr() != scale_target.data_ptr():
            scale_target.copy_(scale_converted, non_blocking=True)
        return _scatter_fp8_or_fp32_to_tp(self, w_splits, target_param)


class _Glm53Fp8ExpertDownMapping(RowParallelMapping):
    """Load/shard raw FP8 weights + paired FP32 `scale_inv` for `FrozenFp8RowParallelGroupedLinear`."""

    def hf_to_megatron(
        self,
        hf_weights: Any,
        megatron_module: Any,
    ) -> torch.Tensor:
        from megatron.bridge.models.conversion.utils import (
            get_module_and_param_from_name,
        )
        from megatron.bridge.utils.common_utils import (
            extract_expert_number_from_param,
        )

        normalized = self._normalize_expert_param_name(self.megatron_param)
        linear_mod, target_param = get_module_and_param_from_name(
            megatron_module, normalized
        )
        global_expert = extract_expert_number_from_param(self.megatron_param)
        local_expert = int(global_expert) % int(linear_mod.num_gemms)
        scale_target = linear_mod._buffers[f"scale_inv{local_expert}"]

        if self.tp_rank == 0:
            weight, scale = cast(tuple[torch.Tensor, torch.Tensor], hf_weights)
            if self.tp_size == 1:
                w_splits: list[torch.Tensor] | None = [weight.contiguous()]
                s_splits: list[torch.Tensor] | None = [scale.contiguous()]
            else:
                w_splits = [
                    c.contiguous() for c in torch.chunk(weight, self.tp_size, dim=1)
                ]
                s_splits = [
                    c.contiguous() for c in torch.chunk(scale, self.tp_size, dim=1)
                ]
        else:
            w_splits = None
            s_splits = None

        scale_converted = _scatter_fp8_or_fp32_to_tp(self, s_splits, scale_target)
        if scale_converted.data_ptr() != scale_target.data_ptr():
            scale_target.copy_(scale_converted, non_blocking=True)
        return _scatter_fp8_or_fp32_to_tp(self, w_splits, target_param)


def _register_glm53_module_types() -> None:
    AutoMapping.register_module_type("Glm53TransformerLayer", "replicated")
    AutoMapping.register_module_type("Glm53FinalNorm", "replicated")
    AutoMapping.register_module_type("Glm53KdaSelfAttention", "column")
    AutoMapping.register_module_type("Glm53KdaRmsNormGated", "replicated")
    AutoMapping.register_module_type("Glm53SelfAttention", "column")
    AutoMapping.register_module_type("Glm53SparseCore", "replicated")
    AutoMapping.register_module_type("Glm53KpoolIndexer", "replicated")
    AutoMapping.register_module_type("FrozenFp8ColumnParallelGroupedLinear", "column")
    AutoMapping.register_module_type("FrozenFp8RowParallelGroupedLinear", "row")
    AutoMapping.register_module_type("SharedExpertMLP", "column")


def _glm53_mapping_registry(*, fp8_experts: bool) -> MegatronMappingRegistry:
    _register_glm53_module_types()
    lm = "model.language_model"
    mappings: list[Any] = [
        # Embedding, final norm, untied lm_head
        AutoMapping(
            "embedding.word_embeddings.weight",
            f"{lm}.embed_tokens.weight",
        ),
        ReplicatedMapping(
            "decoder.final_layernorm.weight",
            f"{lm}.norm.weight",
        ),
        AutoMapping(
            "output_layer.weight",
            "lm_head.weight",
        ),
        # Shared layer norms & mHC parameters (all 45 layers)
        ReplicatedMapping(
            "decoder.layers.*.input_layernorm.weight",
            f"{lm}.layers.*.input_layernorm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.pre_mlp_layernorm.weight",
            f"{lm}.layers.*.post_attention_layernorm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_attn_fn",
            f"{lm}.layers.*.hc_attn_fn",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_attn_base",
            f"{lm}.layers.*.hc_attn_base",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_attn_scale",
            f"{lm}.layers.*.hc_attn_scale",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_ffn_fn",
            f"{lm}.layers.*.hc_ffn_fn",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_ffn_base",
            f"{lm}.layers.*.hc_ffn_base",
        ),
        ReplicatedMapping(
            "decoder.layers.*.hc_ffn_scale",
            f"{lm}.layers.*.hc_ffn_scale",
        ),
        # KDA attention (34 layers)
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.q_proj.weight",
            f"{lm}.layers.*.self_attn.q_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.k_proj.weight",
            f"{lm}.layers.*.self_attn.k_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.v_proj.weight",
            f"{lm}.layers.*.self_attn.v_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.b_proj.weight",
            f"{lm}.layers.*.self_attn.b_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.f_a_proj.weight",
            f"{lm}.layers.*.self_attn.f_a_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.f_b_proj.weight",
            f"{lm}.layers.*.self_attn.f_b_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.g_a_proj.weight",
            f"{lm}.layers.*.self_attn.g_a_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.g_b_proj.weight",
            f"{lm}.layers.*.self_attn.g_b_proj.weight",
        ),
        RowParallelMapping(
            "decoder.layers.*.self_attention.out_proj.weight",
            f"{lm}.layers.*.self_attn.o_proj.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.q_conv1d.weight",
            f"{lm}.layers.*.self_attn.q_conv1d.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.k_conv1d.weight",
            f"{lm}.layers.*.self_attn.k_conv1d.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.v_conv1d.weight",
            f"{lm}.layers.*.self_attn.v_conv1d.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.A_log",
            f"{lm}.layers.*.self_attn.A_log",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.dt_bias",
            f"{lm}.layers.*.self_attn.dt_bias",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.o_norm.weight",
            f"{lm}.layers.*.self_attn.o_norm.weight",
        ),
        # NoPE-DSA-MLA attention + kpool indexer (11 layers)
        ReplicatedMapping(
            "decoder.layers.*.self_attention.linear_q_down_proj.weight",
            f"{lm}.layers.*.self_attn.q_a_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.q_layernorm.weight",
            f"{lm}.layers.*.self_attn.q_a_layernorm.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.linear_q_up_proj.weight",
            f"{lm}.layers.*.self_attn.q_b_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.linear_kv_down_proj.weight",
            f"{lm}.layers.*.self_attn.kv_a_proj_with_mqa.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.kv_layernorm.weight",
            f"{lm}.layers.*.self_attn.kv_a_layernorm.weight",
        ),
        ColumnParallelMapping(
            "decoder.layers.*.self_attention.linear_kv_up_proj.weight",
            f"{lm}.layers.*.self_attn.kv_b_proj.weight",
        ),
        RowParallelMapping(
            "decoder.layers.*.self_attention.linear_proj.weight",
            f"{lm}.layers.*.self_attn.o_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.linear_wq_b.weight",
            f"{lm}.layers.*.self_attn.indexer.wq_b.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.linear_wk.weight",
            f"{lm}.layers.*.self_attn.indexer.wk.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.k_norm.weight",
            f"{lm}.layers.*.self_attn.indexer.k_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.k_norm.bias",
            f"{lm}.layers.*.self_attn.indexer.k_norm.bias",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.linear_weights_proj.weight",
            f"{lm}.layers.*.self_attn.indexer.weights_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.index_kpool_compress_ape",
            f"{lm}.layers.*.self_attn.indexer.index_kpool_compress_ape",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.core_attention.indexer.index_kpool_compress_gate",
            f"{lm}.layers.*.self_attn.indexer.index_kpool_compress_gate",
        ),
        # Dense MLP (layers 0..2)
        GatedMLPMapping(
            megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
            gate=f"{lm}.layers.*.mlp.gate_proj.weight",
            up=f"{lm}.layers.*.mlp.up_proj.weight",
        ),
        RowParallelMapping(
            "decoder.layers.*.mlp.linear_fc2.weight",
            f"{lm}.layers.*.mlp.down_proj.weight",
        ),
        # MoE router & shared experts (layers 3..44)
        ReplicatedMapping(
            "decoder.layers.*.mlp.router.weight",
            f"{lm}.layers.*.mlp.gate.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp.router.expert_bias",
            f"{lm}.layers.*.mlp.gate.e_score_correction_bias",
        ),
        GatedMLPMapping(
            megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
            gate=f"{lm}.layers.*.mlp.shared_experts.gate_proj.weight",
            up=f"{lm}.layers.*.mlp.shared_experts.up_proj.weight",
        ),
        RowParallelMapping(
            "decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
            f"{lm}.layers.*.mlp.shared_experts.down_proj.weight",
        ),
    ]

    if fp8_experts:
        mappings.extend(
            [
                _Glm53Fp8ExpertGateUpMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate=f"{lm}.layers.*.mlp.experts.*.gate_proj.weight",
                    up=f"{lm}.layers.*.mlp.experts.*.up_proj.weight",
                ),
                _Glm53Fp8ExpertDownMapping(
                    "decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    f"{lm}.layers.*.mlp.experts.*.down_proj.weight",
                ),
            ]
        )
    else:
        mappings.extend(
            [
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate=f"{lm}.layers.*.mlp.experts.*.gate_proj.weight",
                    up=f"{lm}.layers.*.mlp.experts.*.up_proj.weight",
                ),
                AutoMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param=f"{lm}.layers.*.mlp.experts.*.down_proj.weight",
                ),
            ]
        )
    return MegatronMappingRegistry(*mappings)


class ArtGlm5NextTextOnlyBridge(MegatronModelBridge):
    """Text-only Megatron Bridge for `Glm5NextForConditionalGeneration` (`glm5_next`)."""

    def provider_bridge(self, hf_pretrained: Any) -> MLAModelProvider:
        text_cfg = _text_config(hf_pretrained.config)
        fp8_experts = glm53_fp8_experts_enabled()
        self._glm53_fp8_experts = fp8_experts

        dtype = getattr(hf_pretrained.config, "dtype", None) or getattr(
            text_cfg, "dtype", torch.bfloat16
        )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, torch.bfloat16)
        if dtype is None:
            dtype = torch.bfloat16

        linear_cfg = dict(getattr(text_cfg, "linear_attn_config", None) or {})
        num_layers = int(text_cfg.num_hidden_layers)
        mlp_layer_types = getattr(text_cfg, "mlp_layer_types", None)
        if mlp_layer_types is not None:
            moe_layer_freq = [0 if str(t) == "dense" else 1 for t in mlp_layer_types]
        else:
            first_k = int(getattr(text_cfg, "first_k_dense_replace", 3))
            moe_layer_freq = [0] * first_k + [1] * (num_layers - first_k)

        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types is not None:
            glm53_layer_types = tuple(str(t) for t in layer_types)
        else:
            kda_set = set(linear_cfg.get("kda_layers", ()))
            glm53_layer_types = tuple(
                "linear_attention" if i in kda_set else "deepseek_sparse_attention"
                for i in range(num_layers)
            )

        swiglu_limit = float(getattr(text_cfg, "swiglu_limit", 10.0))
        hc_mult = int(getattr(text_cfg, "hc_mult", 4))
        vocab_size = int(text_cfg.vocab_size)
        make_div = 128 if vocab_size % 128 == 0 else 64

        provider = cast(
            Any,
            MLAModelProvider(
                num_layers=num_layers,
                hidden_size=int(text_cfg.hidden_size),
                ffn_hidden_size=int(text_cfg.intermediate_size),
                num_attention_heads=int(text_cfg.num_attention_heads),
                num_query_groups=int(
                    getattr(
                        text_cfg, "num_key_value_heads", text_cfg.num_attention_heads
                    )
                ),
                kv_channels=int(text_cfg.v_head_dim),
                q_lora_rank=int(text_cfg.q_lora_rank),
                kv_lora_rank=int(text_cfg.kv_lora_rank),
                qk_head_dim=int(text_cfg.qk_nope_head_dim),
                qk_pos_emb_head_dim=int(getattr(text_cfg, "qk_rope_head_dim", 0)),
                v_head_dim=int(text_cfg.v_head_dim),
                vocab_size=vocab_size,
                make_vocab_size_divisible_by=make_div,
                seq_length=int(getattr(text_cfg, "max_position_embeddings", 262144)),
                normalization="RMSNorm",
                layernorm_epsilon=float(getattr(text_cfg, "rms_norm_eps", 1e-5)),
                activation_func=F.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
                hidden_dropout=0.0,
                attention_dropout=float(getattr(text_cfg, "attention_dropout", 0.0)),
                share_embeddings_and_output_weights=bool(
                    getattr(text_cfg, "tie_word_embeddings", False)
                ),
                position_embedding_type="none",
                multi_latent_attention=True,
                qk_layernorm=True,
                init_method_std=float(getattr(text_cfg, "initializer_range", 0.02)),
                params_dtype=dtype,
                bf16=(dtype == torch.bfloat16),
                fp16=(dtype == torch.float16),
                num_moe_experts=int(text_cfg.n_routed_experts),
                moe_ffn_hidden_size=int(text_cfg.moe_intermediate_size),
                moe_shared_expert_intermediate_size=int(text_cfg.moe_intermediate_size)
                * int(getattr(text_cfg, "n_shared_experts", 1)),
                moe_layer_freq=moe_layer_freq,
                moe_router_topk=int(text_cfg.num_experts_per_tok),
                moe_router_score_function=str(
                    getattr(text_cfg, "scoring_func", "sigmoid")
                ),
                moe_router_pre_softmax=True,
                moe_router_topk_scaling_factor=float(
                    getattr(text_cfg, "routed_scaling_factor", 2.5)
                ),
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=0.0,
                moe_router_num_groups=int(getattr(text_cfg, "n_group", 1)),
                moe_router_group_topk=int(getattr(text_cfg, "topk_group", 1)),
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="none",
                moe_aux_loss_coeff=0.0,
                moe_grouped_gemm=True,
                moe_permute_fusion=True,
                moe_token_dispatcher_type="alltoall",
                moe_shared_expert_overlap=False,
                bias_activation_fusion=False,
                activation_func_clamp_value=swiglu_limit if swiglu_limit > 0 else None,
                attention_softmax_in_fp32=True,
                mtp_num_layers=None,
                dsa_indexer_n_heads=int(text_cfg.index_n_heads),
                dsa_indexer_head_dim=int(text_cfg.index_head_dim),
                dsa_indexer_topk=int(text_cfg.index_topk),
                dsa_indexer_loss_coeff=0.0,
                dsa_indexer_use_sparse_loss=False,
            ),
        )
        provider.transformer_layer_spec = get_glm53_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.glm53_layer_types = glm53_layer_types
        provider.glm53_hc_mult = hc_mult
        provider.glm53_hc_sinkhorn_iters = int(
            getattr(text_cfg, "hc_sinkhorn_iters", 20)
        )
        provider.glm53_hc_eps = float(getattr(text_cfg, "hc_eps", 1e-6))
        provider.glm53_swiglu_limit = swiglu_limit
        provider.glm53_index_kpool = int(getattr(text_cfg, "index_kpool", 4))
        provider.glm53_index_kpool_always_select_tail = bool(
            getattr(text_cfg, "index_kpool_always_select_tail", True)
        )
        provider.glm53_linear_num_heads = int(
            linear_cfg.get("num_heads", getattr(text_cfg, "linear_num_heads", 64))
        )
        provider.glm53_linear_head_dim = int(
            linear_cfg.get("head_dim", getattr(text_cfg, "linear_head_dim", 128))
        )
        provider.glm53_linear_conv_kernel_size = int(
            linear_cfg.get(
                "short_conv_kernel_size",
                getattr(text_cfg, "linear_conv_kernel_dim", 4),
            )
        )
        provider.glm53_linear_gate_lower_bound = float(
            linear_cfg.get(
                "gate_lower_bound",
                getattr(text_cfg, "linear_lower_bound", -5.0),
            )
        )
        provider.glm53_fp8_experts = fp8_experts
        provider.art_pipeline_activation_multiplier = hc_mult
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        fp8_experts = getattr(self, "_glm53_fp8_experts", glm53_fp8_experts_enabled())
        return _glm53_mapping_registry(fp8_experts=bool(fp8_experts))

    def art_extra_hf_prefetch_keys(
        self,
        keys: Iterable[str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> list[str]:
        all_keys = set(hf_state_dict.keys())
        scale_keys: list[str] = []
        for key in keys:
            if not key.endswith(".weight"):
                continue
            scale_key = f"{key}_scale_inv"
            if scale_key in all_keys:
                scale_keys.append(scale_key)
        return scale_keys

    def maybe_modify_loaded_hf_weight(
        self,
        hf_param: str | dict[str, str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        fp8_experts = bool(
            getattr(self, "_glm53_fp8_experts", glm53_fp8_experts_enabled())
        )
        if isinstance(hf_param, str):
            return _load_glm53_hf_tensor(
                hf_param, hf_state_dict, keep_fp8_routed_experts=fp8_experts
            )
        return cast(
            torch.Tensor,
            {
                name: _load_glm53_hf_tensor(
                    param, hf_state_dict, keep_fp8_routed_experts=fp8_experts
                )
                for name, param in hf_param.items()
            },
        )


_GLM53_BRIDGE_REGISTERED = False


def ensure_glm53_bridge_registered() -> None:
    global _GLM53_BRIDGE_REGISTERED
    if _GLM53_BRIDGE_REGISTERED:
        return
    MegatronModelBridge.register_bridge(
        source="Glm5NextForConditionalGeneration",
        target=GPTModel,
        provider=MLAModelProvider,
        model_type="glm5_next",
    )(ArtGlm5NextTextOnlyBridge)  # ty: ignore[invalid-argument-type]
    _GLM53_BRIDGE_REGISTERED = True


__all__ = [
    "ArtGlm5NextTextOnlyBridge",
    "ensure_glm53_bridge_registered",
]
