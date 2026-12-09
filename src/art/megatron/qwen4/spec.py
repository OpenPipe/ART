"""Megatron decoder block spec and CP workload profile for Qwen4-35B-A3B (`qwen4_moe`)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.ssm.gated_delta_net import GatedDeltaNetSubmodules
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from art.megatron.context_parallel.types import (
    ContextParallelStageWorkProfile,
    ContextParallelWorkloadProfile,
)
from art.megatron.qwen4.gdn import Qwen4GatedDeltaNet
from art.megatron.qwen4.hc import Qwen4FinalMixer, Qwen4RMSNormGatedWeight
from art.megatron.qwen4.layer import Qwen4TransformerLayer
from art.megatron.qwen4.qsa_attention import (
    Qwen4QSAAttention,
    Qwen4QSAAttentionSubmodules,
)

_QSA_LAYER_TYPES = frozenset({"indexed_attention", "full_attention"})


def qwen4_layer_types_for_config(config: Any) -> tuple[str, ...]:
    layer_types = getattr(config, "qwen4_layer_types", None)
    if layer_types is not None:
        return tuple(str(t) for t in layer_types)
    num_layers = int(config.num_layers)
    interval = int(getattr(config, "qwen4_full_attention_interval", 4))
    return tuple(
        "indexed_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(num_layers)
    )


def _train_matmul_flops(
    in_features: int,
    out_features: int,
    *,
    forward_executions: int,
) -> int:
    return 2 * int(in_features) * int(out_features) * (forward_executions + 1)


def build_qwen4_context_parallel_profile(
    config: Any,
) -> ContextParallelWorkloadProfile:
    """Describe hybrid 3:1 GDN + QSA Sparse-GQA work and HC-4 checkpointing across CP."""
    layer_types = qwen4_layer_types_for_config(config)
    forward_executions = (
        2 if getattr(config, "recompute_granularity", None) == "full" else 1
    )
    hidden = int(config.hidden_size)
    q_heads = int(config.num_attention_heads)
    kv_heads = int(config.num_query_groups)
    head_dim = int(config.kv_channels)
    topk = int(getattr(config, "qwen4_indexer_budget", 2048))
    compress = int(getattr(config, "qwen4_indexer_compress_ratio", 4))
    idx_heads = int(getattr(config, "qwen4_indexer_n_heads", 4))
    idx_dim = int(getattr(config, "qwen4_indexer_head_dim", 128))
    hc_count = int(getattr(config, "qwen4_hc_count", 4))
    experts = int(config.num_moe_experts or 256)
    shared_inter = int(config.moe_shared_expert_intermediate_size or 512)
    gdn_k = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
    gdn_v = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)

    qsa_projection = sum(
        (
            _train_matmul_flops(
                hidden, q_heads * head_dim * 2, forward_executions=forward_executions
            ),
            2
            * _train_matmul_flops(
                hidden, kv_heads * head_dim, forward_executions=forward_executions
            ),
            _train_matmul_flops(
                q_heads * head_dim, hidden, forward_executions=forward_executions
            ),
        )
    )
    sparse_attention = 2 * (forward_executions + 2) * q_heads * topk * (2 * head_dim)
    gdn_projection = _train_matmul_flops(
        hidden, 2 * gdn_k + 2 * gdn_v + 64, forward_executions=forward_executions
    ) + _train_matmul_flops(gdn_v, hidden, forward_executions=forward_executions)
    moe_local = (
        _train_matmul_flops(hidden, experts, forward_executions=forward_executions)
        + _train_matmul_flops(
            hidden, 2 * shared_inter, forward_executions=forward_executions
        )
        + _train_matmul_flops(
            shared_inter, hidden, forward_executions=forward_executions
        )
    )
    indexer_proj = 2 * forward_executions * hidden * (idx_heads + 1) * idx_dim
    indexer_pair = max(
        1, (forward_executions * idx_heads * (2 * idx_dim + 3)) // compress
    )

    num_layers = len(layer_types)
    pp_size = int(getattr(config, "pipeline_model_parallel_size", 1) or 1)
    layers_per_stage = max(1, num_layers // pp_size)
    sparse_fetches = forward_executions + 1
    kv_width = 2 * kv_heads * head_dim

    stages = []
    for pp_rank in range(pp_size):
        start = pp_rank * layers_per_stage
        end = (
            num_layers
            if pp_rank == pp_size - 1
            else min(num_layers, start + layers_per_stage)
        )
        stage_qsa = sum(1 for t in layer_types[start:end] if t in _QSA_LAYER_TYPES)
        stage_gdn = (end - start) - stage_qsa
        stage_layers = end - start

        query_flops = (
            stage_qsa * (qsa_projection + sparse_attention + indexer_proj)
            + stage_gdn * gdn_projection
            + stage_layers * moe_local
        )
        k_fetch_bytes = (
            stage_qsa * sparse_fetches * kv_width * 2
            + stage_qsa * forward_executions * idx_dim * 2
        )
        dkv_reduce_bytes = stage_qsa * kv_width * 2
        k_hbm_bytes = stage_qsa * kv_width * (4 * sparse_fetches + 16)
        checkpoint_bytes = stage_layers * hc_count * hidden * 2
        persistent_topk_bytes = stage_qsa * (topk + compress - 1) * 4
        sparse_query_workspace = (
            4 * q_heads * head_dim * 2 + 2 * q_heads * 4 + (topk + compress - 1) * 4
        )
        k_memory = kv_width * (2 + 2 + 8 + 2)
        stages.append(
            ContextParallelStageWorkProfile(
                physical_pipeline_rank=pp_rank,
                query_flops_per_token=query_flops,
                tile_pair_flops=stage_qsa * indexer_pair,
                k_hbm_bytes_per_token=k_hbm_bytes,
                k_fetch_bytes_per_token=k_fetch_bytes,
                dkv_reduce_bytes_per_token=dkv_reduce_bytes,
                query_memory_bytes_per_token=(
                    checkpoint_bytes + persistent_topk_bytes + sparse_query_workspace
                ),
                k_memory_bytes_per_token=k_memory,
            )
        )
    return ContextParallelWorkloadProfile(
        stages=tuple(stages),
        query_tile_size=max(1, 128 // max(1, idx_heads)),
        key_tile_size=64,
        indexer_score_workspace_elements=(256 * 1024 * 1024) // 8,
        indexer_max_k_tokens=32 * 1024,
    )


def get_qwen4_decoder_block_spec(config: Any, vp_stage: int | None = None) -> Any:
    """Build hybrid 3:1 GDN + QSA Sparse-GQA + HC-4 + Layer-1 PLE + MoE block spec."""
    layer_types = qwen4_layer_types_for_config(config)
    block_spec = deepcopy(
        get_gpt_decoder_block_spec(
            config,
            use_transformer_engine=True,
            normalization="RMSNorm",
            vp_stage=vp_stage,
        )
    )
    block_spec.layer_norm = Qwen4FinalMixer
    backend = TESpecProvider()

    gdn_spec = ModuleSpec(
        module=Qwen4GatedDeltaNet,
        submodules=GatedDeltaNetSubmodules(
            in_proj=backend.column_parallel_linear(),
            out_norm=Qwen4RMSNormGatedWeight,
            out_proj=backend.row_parallel_linear(),
        ),
        metainfo={"fuse_input_layernorm": False},
    )
    qsa_spec = ModuleSpec(
        module=Qwen4QSAAttention,
        submodules=Qwen4QSAAttentionSubmodules(
            q_proj=backend.column_parallel_linear(),
            k_proj=backend.column_parallel_linear(),
            v_proj=backend.column_parallel_linear(),
            o_proj=backend.row_parallel_linear(),
        ),
        metainfo={"fuse_input_layernorm": False},
    )

    layer_offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
    block_spec.layer_specs = [
        deepcopy(layer_spec) for layer_spec in (block_spec.layer_specs or ())
    ]

    for local_idx, layer_spec in enumerate(block_spec.layer_specs):
        global_idx = layer_offset + local_idx
        if not 0 <= global_idx < len(layer_types):
            raise IndexError(
                f"Qwen4 global layer {global_idx} out of range for {len(layer_types)} layers."
            )
        layer_spec.module = Qwen4TransformerLayer
        submodules = cast(Any, layer_spec.submodules)
        # HC-4's attn_hyper_connection / mlp_hyper_connection handle normalization directly.
        submodules.input_layernorm = IdentityOp
        submodules.pre_mlp_layernorm = IdentityOp

        layer_type = layer_types[global_idx]
        if layer_type == "linear_attention":
            submodules.self_attention = deepcopy(gdn_spec)
        elif layer_type in _QSA_LAYER_TYPES:
            submodules.self_attention = deepcopy(qsa_spec)
        else:
            raise ValueError(
                f"Unsupported Qwen4 layer_type {layer_type!r} at layer {global_idx}."
            )

    return block_spec


__all__ = [
    "build_qwen4_context_parallel_profile",
    "get_qwen4_decoder_block_spec",
    "qwen4_layer_types_for_config",
]
