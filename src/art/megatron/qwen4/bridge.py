"""Megatron Bridge for `Qwen/Qwen4-35B-A3B` (`qwen4_moe` -> text-only `GPTModel`).

Maps `model.language_model.*` + `lm_head.weight` directly onto `GPTModel`,
skipping `model.visual.*` (served by the frozen sidecar ViT in `vision.py`)
and `mtp.*`:
  - GDN layers (`layer_idx % 4 != 3`, 30 layers): `GDNLinearMappingSeparate`,
    `GDNConv1dMapping`, direct `ReplicatedMapping` for non-zero-centered `out_norm`,
    `A_log`, `dt_bias`, `out_proj`.
  - QSA layers (`layer_idx % 4 == 3`, 10 layers): `q_proj` (native HF/vLLM layout),
    `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `indexer.{index_qk_proj,q_layernorm,k_layernorm}`.
  - HC-4 (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`).
  - Layer-1 PLE GPU projections + automatic CPU loading of the 128-shard 38.15 GiB
    frozen n-gram table into host RAM (0.00 GiB GPU VRAM overhead!).
  - Routed MoE (`experts.gate_up_proj`, `experts.down_proj`) using ART's EP-sliced
    3D fused expert mappings (`_ArtExpertMLPGateUpProjMapping` / `_ArtExpertMLPDownProjMapping`),
    plus `shared_expert` and `shared_expert_gate`.
"""

from __future__ import annotations

from typing import Any, cast

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    GDNConv1dMapping,
    GDNLinearMappingSeparate,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core.models.gpt.gpt_model import GPTModel
import torch
import torch.nn.functional as F

from art.megatron.model_support.handlers.qwen3_5 import (
    _art_qwen35_expert_mapping_types,
)
from art.megatron.qwen4.spec import get_qwen4_decoder_block_spec


def _text_config(hf_config: Any) -> Any:
    return getattr(hf_config, "text_config", hf_config)


def _register_qwen4_module_types() -> None:
    AutoMapping.register_module_type("Qwen4TransformerLayer", "replicated")
    AutoMapping.register_module_type("Qwen4FinalMixer", "replicated")
    AutoMapping.register_module_type("Qwen4GatedResidual", "replicated")
    AutoMapping.register_module_type("Qwen4PLELayer", "replicated")
    AutoMapping.register_module_type("Qwen4RMSNorm", "replicated")
    AutoMapping.register_module_type("Qwen4RMSNormGatedWeight", "replicated")
    AutoMapping.register_module_type("Qwen4GatedDeltaNet", "column")
    AutoMapping.register_module_type("Qwen4QSAAttention", "column")
    AutoMapping.register_module_type("Qwen4QSAIndexer", "replicated")
    AutoMapping.register_module_type("SharedExpertMLP", "column")


def _qwen4_mapping_registry() -> MegatronMappingRegistry:
    _register_qwen4_module_types()
    _, _, art_gate_up_mapping, art_down_mapping = _art_qwen35_expert_mapping_types()

    lm = "model.language_model"
    mappings: list[Any] = [
        # Embedding, untied lm_head, final HC-4 mixer
        AutoMapping(
            "embedding.word_embeddings.weight",
            f"{lm}.embed_tokens.weight",
        ),
        AutoMapping(
            "output_layer.weight",
            "lm_head.weight",
        ),
        ReplicatedMapping(
            "decoder.final_layernorm.hc_norm.weight",
            f"{lm}.hyper_connection_mixer.hc_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.final_layernorm.input_mix_weight_down.weight",
            f"{lm}.hyper_connection_mixer.input_mix_weight_down.weight",
        ),
        ReplicatedMapping(
            "decoder.final_layernorm.input_mix_weight_up.weight",
            f"{lm}.hyper_connection_mixer.input_mix_weight_up.weight",
        ),
        # Per-layer HC-4 (all 40 layers)
        ReplicatedMapping(
            "decoder.layers.*.attn_hyper_connection.hc_norm.weight",
            f"{lm}.layers.*.attn_hyper_connection.hc_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.attn_hyper_connection.input_mix_weight_down.weight",
            f"{lm}.layers.*.attn_hyper_connection.input_mix_weight_down.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.attn_hyper_connection.input_mix_weight_up.weight",
            f"{lm}.layers.*.attn_hyper_connection.input_mix_weight_up.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.attn_hyper_connection.block_inject_weight.weight",
            f"{lm}.layers.*.attn_hyper_connection.block_inject_weight.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp_hyper_connection.hc_norm.weight",
            f"{lm}.layers.*.mlp_hyper_connection.hc_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
            f"{lm}.layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
            f"{lm}.layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp_hyper_connection.block_inject_weight.weight",
            f"{lm}.layers.*.mlp_hyper_connection.block_inject_weight.weight",
        ),
        # Layer-1 PLE GPU parameters (128-shard n-gram table loaded to CPU RAM in `load_weights_hf_to_megatron`)
        ReplicatedMapping(
            "decoder.layers.*.ple.key_proj.weight",
            f"{lm}.layers.*.ple.key_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.ple.value_proj.weight",
            f"{lm}.layers.*.ple.value_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.ple.norm_key.weight",
            f"{lm}.layers.*.ple.norm_key.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.ple.norm_query.weight",
            f"{lm}.layers.*.ple.norm_query.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.ple.norm_conv.weight",
            f"{lm}.layers.*.ple.norm_conv.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.ple.conv1d.weight",
            f"{lm}.layers.*.ple.conv1d.weight",
        ),
        # GDN layers (30 layers: layer_idx % 4 != 3)
        GDNLinearMappingSeparate(
            megatron_param="decoder.layers.*.self_attention.in_proj.weight",
            qkv=f"{lm}.layers.*.linear_attn.in_proj_qkv.weight",
            z=f"{lm}.layers.*.linear_attn.in_proj_z.weight",
            b=f"{lm}.layers.*.linear_attn.in_proj_b.weight",
            a=f"{lm}.layers.*.linear_attn.in_proj_a.weight",
        ),
        GDNConv1dMapping(
            megatron_param="decoder.layers.*.self_attention.conv1d.weight",
            hf_param=f"{lm}.layers.*.linear_attn.conv1d.weight",
        ),
        AutoMapping(
            "decoder.layers.*.self_attention.A_log",
            f"{lm}.layers.*.linear_attn.A_log",
        ),
        AutoMapping(
            "decoder.layers.*.self_attention.dt_bias",
            f"{lm}.layers.*.linear_attn.dt_bias",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.out_norm.weight",
            f"{lm}.layers.*.linear_attn.norm.weight",
        ),
        RowParallelMapping(
            "decoder.layers.*.self_attention.out_proj.weight",
            f"{lm}.layers.*.linear_attn.out_proj.weight",
        ),
        # QSA layers (10 layers: layer_idx % 4 == 3)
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
        RowParallelMapping(
            "decoder.layers.*.self_attention.o_proj.weight",
            f"{lm}.layers.*.self_attn.o_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.q_norm.weight",
            f"{lm}.layers.*.self_attn.q_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.k_norm.weight",
            f"{lm}.layers.*.self_attn.k_norm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.indexer.index_qk_proj.weight",
            f"{lm}.layers.*.self_attn.indexer.index_qk_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.indexer.q_layernorm.weight",
            f"{lm}.layers.*.self_attn.indexer.q_layernorm.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.self_attention.indexer.k_layernorm.weight",
            f"{lm}.layers.*.self_attn.indexer.k_layernorm.weight",
        ),
        # MoE (all 40 layers): router, fused 3D routed experts, shared expert + gate
        ReplicatedMapping(
            "decoder.layers.*.mlp.router.weight",
            f"{lm}.layers.*.mlp.gate.weight",
        ),
        art_gate_up_mapping(
            "decoder.layers.*.mlp.experts.linear_fc1.weight*",
            f"{lm}.layers.*.mlp.experts.gate_up_proj",
        ),
        art_down_mapping(
            "decoder.layers.*.mlp.experts.linear_fc2.weight*",
            f"{lm}.layers.*.mlp.experts.down_proj",
        ),
        art_gate_up_mapping(
            "decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight",
            f"{lm}.layers.*.mlp.experts.gate_up_proj",
        ),
        art_down_mapping(
            "decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight",
            f"{lm}.layers.*.mlp.experts.down_proj",
        ),
        GatedMLPMapping(
            megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
            gate=f"{lm}.layers.*.mlp.shared_expert.gate_proj.weight",
            up=f"{lm}.layers.*.mlp.shared_expert.up_proj.weight",
        ),
        AutoMapping(
            "decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
            f"{lm}.layers.*.mlp.shared_expert.down_proj.weight",
        ),
        ReplicatedMapping(
            "decoder.layers.*.mlp.shared_experts.gate_weight",
            f"{lm}.layers.*.mlp.shared_expert_gate.weight",
        ),
    ]
    return MegatronMappingRegistry(*mappings)


class ArtQwen4MoeTextOnlyBridge(MegatronModelBridge):
    """Text-only Megatron Bridge for `Qwen4MoeForConditionalGeneration` (`qwen4_moe`)."""

    def provider_bridge(self, hf_pretrained: Any) -> GPTModelProvider:
        hf_cfg = hf_pretrained.config
        text_cfg = _text_config(hf_cfg)
        dtype = getattr(text_cfg, "dtype", None) or getattr(
            hf_cfg, "dtype", torch.bfloat16
        )
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, torch.bfloat16)
        if not isinstance(dtype, torch.dtype):
            dtype = torch.bfloat16

        num_layers = int(text_cfg.num_hidden_layers)
        vocab_size = int(text_cfg.vocab_size)
        make_div = 128 if vocab_size % 128 == 0 else 1

        rope_params = getattr(text_cfg, "rope_parameters", None) or {}
        rope_theta = float(
            rope_params.get("rope_theta", getattr(text_cfg, "rope_theta", 10_000_000.0))
        )
        partial_rotary_factor = float(
            rope_params.get(
                "partial_rotary_factor",
                getattr(text_cfg, "partial_rotary_factor", 0.25),
            )
        )
        mrope_section = list(rope_params.get("mrope_section", [11, 11, 10]))
        layer_types = tuple(
            str(t)
            for t in (
                getattr(text_cfg, "layer_types", None)
                or [
                    "indexed_attention" if (i + 1) % 4 == 0 else "linear_attention"
                    for i in range(num_layers)
                ]
            )
        )
        hc_count = int(getattr(text_cfg, "hc_count", 4))
        eos_raw = getattr(text_cfg, "eos_token_id", 248044)
        eos_token_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)

        model_name_or_path = getattr(hf_pretrained, "model_name_or_path", None)
        self._qwen4_model_name_or_path = (
            str(model_name_or_path) if model_name_or_path is not None else None
        )

        provider = cast(
            Any,
            GPTModelProvider(
                num_layers=num_layers,
                hidden_size=int(text_cfg.hidden_size),
                ffn_hidden_size=int(text_cfg.moe_intermediate_size),
                num_attention_heads=int(text_cfg.num_attention_heads),
                num_query_groups=int(text_cfg.num_key_value_heads),
                kv_channels=int(getattr(text_cfg, "head_dim", 256)),
                vocab_size=vocab_size,
                make_vocab_size_divisible_by=make_div,
                seq_length=int(getattr(text_cfg, "max_position_embeddings", 262144)),
                normalization="RMSNorm",
                layernorm_epsilon=float(getattr(text_cfg, "rms_norm_eps", 1e-6)),
                layernorm_zero_centered_gamma=False,
                activation_func=F.silu,
                gated_linear_unit=True,
                add_bias_linear=False,
                add_qkv_bias=bool(getattr(text_cfg, "attention_bias", False)),
                hidden_dropout=0.0,
                attention_dropout=float(getattr(text_cfg, "attention_dropout", 0.0)),
                share_embeddings_and_output_weights=bool(
                    getattr(hf_cfg, "tie_word_embeddings", False)
                ),
                position_embedding_type="mrope",
                rotary_base=int(round(rope_theta)),
                rotary_percent=partial_rotary_factor,
                mrope_section=mrope_section,
                qk_layernorm=False,
                attention_output_gate=False,
                init_method_std=float(getattr(text_cfg, "initializer_range", 0.02)),
                params_dtype=dtype,
                bf16=(dtype == torch.bfloat16),
                fp16=(dtype == torch.float16),
                # GDN parameters
                linear_conv_kernel_dim=int(
                    getattr(text_cfg, "linear_conv_kernel_dim", 4)
                ),
                linear_key_head_dim=int(getattr(text_cfg, "linear_key_head_dim", 128)),
                linear_value_head_dim=int(
                    getattr(text_cfg, "linear_value_head_dim", 128)
                ),
                linear_num_key_heads=int(getattr(text_cfg, "linear_num_key_heads", 16)),
                linear_num_value_heads=int(
                    getattr(text_cfg, "linear_num_value_heads", 32)
                ),
                gdn_gated_output_norm_fusion=False,
                # MoE parameters (all 40 layers are MoE!)
                num_moe_experts=int(text_cfg.num_experts),
                moe_ffn_hidden_size=int(text_cfg.moe_intermediate_size),
                moe_shared_expert_intermediate_size=int(
                    getattr(text_cfg, "shared_expert_intermediate_size", 512)
                ),
                moe_shared_expert_gate=True,
                moe_layer_freq=1,
                moe_router_topk=int(text_cfg.num_experts_per_tok),
                moe_router_score_function="softmax",
                moe_router_pre_softmax=False,
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="none",
                moe_aux_loss_coeff=0.0,
                moe_grouped_gemm=True,
                moe_permute_fusion=True,
                moe_token_dispatcher_type="alltoall",
                moe_shared_expert_overlap=False,
                bias_activation_fusion=False,
                attention_softmax_in_fp32=True,
                mtp_num_layers=None,
            ),
        )
        provider.transformer_layer_spec = get_qwen4_decoder_block_spec
        provider.experimental_attention_variant = None
        provider.qwen4_layer_types = layer_types
        provider.qwen4_full_attention_interval = int(
            getattr(text_cfg, "full_attention_interval", 4)
        )
        provider.qwen4_rope_theta = rope_theta
        provider.qwen4_hc_count = hc_count
        provider.qwen4_hc_lowrank = int(getattr(text_cfg, "hc_lowrank", 256))
        provider.qwen4_ple_layer_ids = tuple(
            int(v) for v in (getattr(text_cfg, "ple_layer_ids", [2]) or ())
        )
        provider.qwen4_ple_embed_dim = int(getattr(text_cfg, "ple_embed_dim", 2048))
        provider.qwen4_vocab_size = vocab_size
        provider.qwen4_ngram_size = int(getattr(text_cfg, "ngram_size", 3))
        provider.qwen4_heads_per_ngram = int(getattr(text_cfg, "heads_per_ngram", 8))
        provider.qwen4_ngram_vocab_size_base = int(
            getattr(text_cfg, "ngram_vocab_size_base", 10_000_000)
        )
        provider.qwen4_make_ngram_vocab_size_divisible_by = int(
            getattr(text_cfg, "make_ngram_vocab_size_divisible_by", 128)
        )
        provider.qwen4_seed = int(getattr(text_cfg, "seed", 42))
        provider.qwen4_eos_token_id = eos_token_id
        provider.qwen4_ple_conv_kernel_size = int(
            getattr(text_cfg, "ple_conv_kernel_size", 4)
        )
        provider.qwen4_indexer_n_heads = int(getattr(text_cfg, "indexer_n_heads", 4))
        provider.qwen4_indexer_kv_heads = int(getattr(text_cfg, "indexer_kv_heads", 1))
        provider.qwen4_indexer_head_dim = int(
            getattr(text_cfg, "indexer_head_dim", 128)
        )
        provider.qwen4_indexer_budget = int(getattr(text_cfg, "indexer_budget", 2048))
        provider.qwen4_indexer_compress_ratio = int(
            getattr(text_cfg, "indexer_compress_ratio", 4)
        )
        provider.qwen4_hf_model_path = self._qwen4_model_name_or_path
        provider.art_pipeline_activation_multiplier = hc_count
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        return _qwen4_mapping_registry()

    def load_weights_hf_to_megatron(
        self,
        hf_pretrained: Any,
        megatron_model: Any,
        allowed_mismatched_params: list[str] | None = None,
    ) -> list[Any]:
        loaded = super().load_weights_hf_to_megatron(
            hf_pretrained,
            megatron_model,
            allowed_mismatched_params=allowed_mismatched_params,
        )
        raw_path = getattr(hf_pretrained, "model_name_or_path", None)
        if raw_path is None:
            raw_path = getattr(self, "_qwen4_model_name_or_path", None)
        if raw_path is not None:
            model_path = str(raw_path)
            chunks = (
                megatron_model
                if isinstance(megatron_model, (list, tuple))
                else [megatron_model]
            )
            for chunk in chunks:
                for mod in chunk.modules():
                    if hasattr(mod, "load_ngram_table_from_hf"):
                        mod.load_ngram_table_from_hf(model_path)
        return loaded


_QWEN4_BRIDGE_REGISTERED = False


def ensure_qwen4_bridge_registered() -> None:
    global _QWEN4_BRIDGE_REGISTERED
    if _QWEN4_BRIDGE_REGISTERED:
        return
    MegatronModelBridge.register_bridge(
        source="Qwen4MoeForConditionalGeneration",
        target=GPTModel,
        provider=GPTModelProvider,
        model_type="qwen4_moe",
    )(ArtQwen4MoeTextOnlyBridge)  # ty: ignore[invalid-argument-type]
    _QWEN4_BRIDGE_REGISTERED = True


__all__ = [
    "ArtQwen4MoeTextOnlyBridge",
    "ensure_qwen4_bridge_registered",
]
