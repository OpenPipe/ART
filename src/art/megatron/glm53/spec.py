"""Megatron decoder block spec and CP workload profile for GLM-5.3-Flash."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from typing import Any, cast

from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.multi_latent_attention import MLASelfAttentionSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from art.megatron.context_parallel.types import (
    ContextParallelStageWorkProfile,
    ContextParallelWorkloadProfile,
)
from art.megatron.glm53.kda_cp import Glm53KdaSelfAttention, glm53_kda_submodules
from art.megatron.glm53.layer import (
    FrozenFp8TEGroupedMLP,
    Glm53FinalNorm,
    Glm53TransformerLayer,
    glm53_fp8_experts_enabled,
)
from art.megatron.glm53.mla_attention import Glm53SelfAttention, glm53_core_builder
from art.megatron.glm53.offload import parse_glm53_mhc_offload_layers

_MLA_LAYER_TYPES = frozenset(
    {"deepseek_sparse_attention", "indexed_attention", "full_attention"}
)


def _layer_types_for_config(config: Any) -> tuple[str, ...]:
    layer_types = getattr(config, "glm53_layer_types", None)
    if layer_types is not None:
        return tuple(str(t) for t in layer_types)
    num_layers = int(config.num_layers)
    return tuple(
        "deepseek_sparse_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    )


def _train_matmul_flops(
    in_features: int,
    out_features: int,
    *,
    forward_executions: int,
) -> int:
    return 2 * int(in_features) * int(out_features) * (forward_executions + 1)


def build_glm53_context_parallel_profile(
    config: Any,
) -> ContextParallelWorkloadProfile:
    """Describe hybrid 3:1 KDA + NoPE-DSA-MLA work and mHC 4x checkpointing across CP."""
    layer_types = _layer_types_for_config(config)
    moe_layers = tuple(bool(value) for value in config.moe_layer_freq)
    if len(moe_layers) != len(layer_types):
        raise ValueError(
            f"GLM-5.3 moe_layer_freq ({len(moe_layers)}) and glm53_layer_types "
            f"({len(layer_types)}) must have equal length."
        )

    forward_executions = (
        2 if getattr(config, "recompute_granularity", None) == "full" else 1
    )
    hidden = int(config.hidden_size)
    heads = int(config.num_attention_heads)
    q_rank = int(config.q_lora_rank)
    kv_rank = int(config.kv_lora_rank)
    qk_nope = int(config.qk_head_dim)
    value = int(config.v_head_dim)
    topk = int(config.dsa_indexer_topk)
    kpool = int(getattr(config, "glm53_index_kpool", 4))
    index_heads = int(config.dsa_indexer_n_heads)
    index_dim = int(config.dsa_indexer_head_dim)
    dense_intermediate = int(config.ffn_hidden_size)
    shared_intermediate = int(config.moe_shared_expert_intermediate_size or 0)
    experts = int(config.num_moe_experts)
    hc_mult = int(getattr(config, "glm53_hc_mult", 4))
    kda_heads = int(getattr(config, "glm53_linear_num_heads", 64))
    kda_dim = int(getattr(config, "glm53_linear_head_dim", 128))
    kda_qkv = kda_heads * kda_dim

    mla_projection = sum(
        (
            _train_matmul_flops(hidden, q_rank, forward_executions=forward_executions),
            _train_matmul_flops(
                q_rank, heads * qk_nope, forward_executions=forward_executions
            ),
            _train_matmul_flops(hidden, kv_rank, forward_executions=forward_executions),
            heads
            * _train_matmul_flops(
                qk_nope, kv_rank, forward_executions=forward_executions
            ),
            heads
            * _train_matmul_flops(
                kv_rank, value, forward_executions=forward_executions
            ),
            _train_matmul_flops(
                heads * value, hidden, forward_executions=forward_executions
            ),
        )
    )
    sparse_attention = 2 * (forward_executions + 2) * heads * topk * (2 * kv_rank)
    kda_projection = sum(
        (
            3
            * _train_matmul_flops(
                hidden, kda_qkv, forward_executions=forward_executions
            ),
            _train_matmul_flops(
                hidden, kda_heads, forward_executions=forward_executions
            ),
            2
            * _train_matmul_flops(
                hidden, kda_dim, forward_executions=forward_executions
            ),
            2
            * _train_matmul_flops(
                kda_dim, kda_qkv, forward_executions=forward_executions
            ),
            _train_matmul_flops(kda_qkv, hidden, forward_executions=forward_executions),
        )
    )
    dense_mlp = _train_matmul_flops(
        hidden, 2 * dense_intermediate, forward_executions=forward_executions
    ) + _train_matmul_flops(
        dense_intermediate, hidden, forward_executions=forward_executions
    )
    local_sparse_mlp = _train_matmul_flops(
        hidden, experts, forward_executions=forward_executions
    )
    if shared_intermediate:
        local_sparse_mlp += _train_matmul_flops(
            hidden, 2 * shared_intermediate, forward_executions=forward_executions
        ) + _train_matmul_flops(
            shared_intermediate, hidden, forward_executions=forward_executions
        )
    indexer_projection = (
        2
        * forward_executions
        * (
            q_rank * index_heads * index_dim
            + 2 * hidden * index_dim
            + hidden * index_heads
        )
    )
    # kpool=4 reduces indexer key count by 4x!
    indexer_pair = max(
        1, (forward_executions * index_heads * (2 * index_dim + 3)) // kpool
    )

    num_layers = len(layer_types)
    mla_count = sum(1 for t in layer_types if t in _MLA_LAYER_TYPES)
    kda_count = num_layers - mla_count
    dense_count = sum(1 for m in moe_layers if not m)
    moe_count = num_layers - dense_count
    pp_size = int(getattr(config, "pipeline_model_parallel_size", 1) or 1)
    layers_per_stage = max(1, num_layers // pp_size)

    sparse_fetches = forward_executions + 1
    stages = []
    for pp_rank in range(pp_size):
        start = pp_rank * layers_per_stage
        end = (
            num_layers
            if pp_rank == pp_size - 1
            else min(num_layers, start + layers_per_stage)
        )
        stage_mla = sum(1 for t in layer_types[start:end] if t in _MLA_LAYER_TYPES)
        stage_kda = (end - start) - stage_mla
        stage_dense = sum(1 for m in moe_layers[start:end] if not m)
        stage_moe = (end - start) - stage_dense

        query_flops = (
            stage_mla * (mla_projection + sparse_attention + indexer_projection)
            + stage_kda * kda_projection
            + stage_dense * dense_mlp
            + stage_moe * local_sparse_mlp
        )
        k_fetch_bytes = (
            stage_mla * sparse_fetches * kv_rank * 2
            + stage_mla * forward_executions * (2 * index_dim) * 2
        )
        dkv_reduce_bytes = stage_mla * kv_rank * 2
        k_hbm_bytes = stage_mla * kv_rank * (8 * sparse_fetches + 42)
        # mHC hc_mult=4 multiplies checkpointed layer boundary activations by 4x,
        # reduced by any layers offloaded to pinned host RAM.
        stage_layers = end - start
        offloaded_layers = parse_glm53_mhc_offload_layers(stage_layers, is_cuda=True)
        resident_layers = max(1, stage_layers - offloaded_layers)
        checkpoint_bytes = resident_layers * hc_mult * hidden * 2
        persistent_topk_bytes = stage_mla * (topk + max(0, kpool - 1)) * 4
        sparse_query_workspace = (
            4 * heads * kv_rank * 2 + 2 * heads * 4 + (topk + max(0, kpool - 1)) * 4
        )
        k_memory = kv_rank * (2 + 2 + 4 * 4 + 4 + 2)
        stages.append(
            ContextParallelStageWorkProfile(
                physical_pipeline_rank=pp_rank,
                query_flops_per_token=query_flops,
                tile_pair_flops=stage_mla * indexer_pair,
                k_hbm_bytes_per_token=k_hbm_bytes,
                k_fetch_bytes_per_token=k_fetch_bytes,
                dkv_reduce_bytes_per_token=dkv_reduce_bytes,
                query_memory_bytes_per_token=(
                    checkpoint_bytes + persistent_topk_bytes + sparse_query_workspace
                ),
                k_memory_bytes_per_token=k_memory,
            )
        )
    del mla_count, kda_count, dense_count, moe_count
    return ContextParallelWorkloadProfile(
        stages=tuple(stages),
        query_tile_size=max(1, 128 // max(1, index_heads)),
        key_tile_size=64,
        indexer_score_workspace_elements=(256 * 1024 * 1024) // 8,
        indexer_max_k_tokens=32 * 1024,
    )


def _builder_target(builder: Any) -> Any:
    """Return the class an mcore MLP/experts builder instantiates.

    mcore 0.20.1 builders are `functools.partial` objects, e.g.
    `partial(MLP.as_mlp_submodule, submodules=...)` for dense MLPs (the target is the
    classmethod's owner class) and `partial(MoELayer, submodules=...)` for MoE layers.
    Legacy `ModuleSpec` builders and bare classes are still accepted.
    """
    if isinstance(builder, ModuleSpec):
        return builder.module
    if isinstance(builder, partial):
        target = builder.func
        owner = getattr(target, "__self__", None)
        return owner if isinstance(owner, type) else target
    return builder


def _builds_subclass_of(builder: Any, base: type) -> bool:
    target = _builder_target(builder)
    return isinstance(target, type) and issubclass(target, base)


def _builder_submodules(builder: Any) -> Any:
    if isinstance(builder, ModuleSpec):
        return builder.submodules
    if isinstance(builder, partial) and "submodules" in builder.keywords:
        return builder.keywords["submodules"]
    raise TypeError(
        f"GLM-5.3 MLP builder {builder!r} exposes no submodules: expected a "
        "ModuleSpec or a functools.partial with a `submodules=` keyword."
    )


def _replace_builder_submodules(builder: Any, **changes: Any) -> Any:
    """Copy an MLP builder with `dataclasses.replace(submodules, **changes)`.

    Builders are rebuilt rather than mutated so a submodules dataclass shared across
    layers by the upstream spec is never edited in place.
    """
    submodules = replace(_builder_submodules(builder), **changes)
    if isinstance(builder, ModuleSpec):
        rebuilt = copy(builder)
        rebuilt.submodules = submodules
        return rebuilt
    keywords = {**builder.keywords, "submodules": submodules}
    return partial(builder.func, *builder.args, **keywords)


def _frozen_fp8_experts_builder(experts: Any, *, layer: int) -> Any:
    """Retarget a `TEGroupedMLP` experts builder at `FrozenFp8TEGroupedMLP`."""
    if not _builds_subclass_of(experts, TEGroupedMLP):
        raise ValueError(
            f"GLM-5.3 FP8 frozen experts require TEGroupedMLP experts at layer {layer}, "
            f"got {_builder_target(experts)!r}. Enable moe_grouped_gemm with Transformer "
            "Engine, or disable glm53_fp8_experts."
        )
    if isinstance(experts, ModuleSpec):
        rebuilt = copy(experts)
        rebuilt.module = FrozenFp8TEGroupedMLP
        return rebuilt
    if isinstance(experts, partial):
        return partial(FrozenFp8TEGroupedMLP, *experts.args, **experts.keywords)
    return FrozenFp8TEGroupedMLP


def get_glm53_decoder_block_spec(config: Any, vp_stage: int | None = None) -> Any:
    """Build hybrid 3:1 KDA + NoPE-DSA-MLA + mHC + Dense/MoE GLM-5.3 decoder block spec."""
    layer_types = _layer_types_for_config(config)
    block_spec = deepcopy(
        get_gpt_decoder_block_spec(
            config,
            use_transformer_engine=True,
            normalization="RMSNorm",
            vp_stage=vp_stage,
        )
    )
    block_spec.layer_norm = Glm53FinalNorm
    backend = TESpecProvider()

    kda_attention_spec = ModuleSpec(
        module=Glm53KdaSelfAttention,
        submodules=glm53_kda_submodules(backend),
        metainfo={"fuse_input_layernorm": False},
    )
    mla_attention_spec = ModuleSpec(
        module=Glm53SelfAttention,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=MLASelfAttentionSubmodules(
            linear_q_down_proj=backend.linear(),
            linear_q_up_proj=backend.column_parallel_linear(),
            linear_kv_down_proj=backend.linear(),
            linear_kv_up_proj=backend.column_parallel_linear(),
            core_attention=glm53_core_builder(
                backend.linear(),
                backend.layer_norm(rms_norm=False, for_qk=True),
            ),
            linear_proj=backend.row_parallel_linear(),
            q_layernorm=backend.layer_norm(rms_norm=True, for_qk=True),
            kv_layernorm=backend.layer_norm(rms_norm=True, for_qk=True),
        ),
        metainfo={"fuse_input_layernorm": False},
    )

    use_fp8_experts = bool(
        getattr(config, "glm53_fp8_experts", glm53_fp8_experts_enabled())
    )
    rms_norm_cls = backend.layer_norm(rms_norm=True)
    dense_col_cls = backend.column_parallel_linear()
    layer_offset = get_transformer_layer_offset(config, vp_stage=vp_stage)

    # `get_gpt_decoder_block_spec` shares a single ModuleSpec instance across
    # all MoE layers (and across all dense layers). Clone per-layer before
    # assigning hybrid KDA vs NoPE-MLA self_attention specs!
    block_spec.layer_specs = [
        deepcopy(layer_spec) for layer_spec in (block_spec.layer_specs or ())
    ]

    for local_idx, layer_spec in enumerate(block_spec.layer_specs):
        global_idx = layer_offset + local_idx
        if not 0 <= global_idx < len(layer_types):
            raise IndexError(
                f"GLM-5.3 global layer {global_idx} out of range for {len(layer_types)} layers."
            )
        layer_spec.module = Glm53TransformerLayer
        submodules = cast(Any, layer_spec.submodules)
        submodules.input_layernorm = rms_norm_cls
        submodules.pre_mlp_layernorm = rms_norm_cls

        layer_type = layer_types[global_idx]
        if layer_type == "linear_attention":
            submodules.self_attention = deepcopy(kda_attention_spec)
        elif layer_type in _MLA_LAYER_TYPES:
            submodules.self_attention = deepcopy(mla_attention_spec)
        else:
            raise ValueError(
                f"Unsupported GLM-5.3 layer_type {layer_type!r} at layer {global_idx}."
            )

        mlp_spec = submodules.mlp
        if _builds_subclass_of(mlp_spec, MLP):
            # Unfuse pre_mlp_layernorm on dense layers (0..2) so mHC runs before
            # pre_mlp_layernorm uniformly across both dense and MoE layers. Keeping
            # the fused TELayerNormColumnParallelLinear would norm twice and leave
            # an unmapped `linear_fc1.layer_norm_weight`.
            submodules.mlp = _replace_builder_submodules(
                mlp_spec, linear_fc1=dense_col_cls
            )
        elif _builds_subclass_of(mlp_spec, MoELayer):
            if use_fp8_experts:
                experts = _builder_submodules(mlp_spec).experts
                submodules.mlp = _replace_builder_submodules(
                    mlp_spec,
                    experts=_frozen_fp8_experts_builder(experts, layer=global_idx),
                )
        else:
            raise ValueError(
                f"Unrecognized GLM-5.3 MLP builder at layer {global_idx}: "
                f"{_builder_target(mlp_spec)!r} is neither a dense MLP nor a MoELayer."
            )

    return block_spec


__all__ = [
    "build_glm53_context_parallel_profile",
    "get_glm53_decoder_block_spec",
]
