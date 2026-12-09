"""LoRA adapter wrappers and export helpers for Inkling 2 (`inkling2` / `inkling2_loop`).

Locked to the cross-repo Tinker / Stark Sampler contract (`coreweave/serverless-training#1467`):
  - Layer prefix: `base_model.model.model.llm.layers.{i}.*`
  - Attention (6 targets/layer, permanently freezing `attn_sink_proj`):
    `base_model.model.model.llm.layers.{i}.attn.{wq_du,wr_du,gate_attn,wk_dv,wv_dv,wo_ud}`
  - Routed experts (`shared_outer` default, exact `3*H + 3*E*I` params/rank/layer):
    TWO INDEPENDENT shared `[1, H, r]` `A` factors (`gate_proj` / `w1` and `up_proj` / `w3`)
    plus `[E, I, r]` `B` factors and `[E, r, I]` `down_proj` (`w2`) `A` + `[1, H, r]` `B`.
  - Unembed (`lm_head`): `base_model.model.lm_head.lora_{A,B}.weight` attached directly
    on `output_layer.lm_head_lora` (consumed BEFORE FP32 softcap and `-1e30` vocab mask).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.utils import get_pg_size
import torch

from art.megatron.inkling2.attention import Inkling2SelfAttention
from art.megatron.inkling2.quant_experts import FrozenQuantGroupedLinear
from art.megatron.lora import (
    GRAD_SYNC_OP_NONE,
    GRAD_SYNC_OP_SUM,
    LORA_ALPHA,
    TP_DEFAULT_GRAD_SYNC_DOMAIN,
    LoRA,
    LoraLayout,
    LoRAParallelSpec,
    MLPExpertsLinearFC1LoRA,
    MLPExpertsLinearFC2LoRA,
    SelfAttentionLinearProjLoRA,
    _bind_expert_lora_layout,
    _parallel_lora,
    _targets_include,
    _unwrap_attr,
)

INKLING2_ATTN_COLUMN_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("wq_du", "wq_du_lora", "wq_du"),
    ("wr_du", "wr_du_lora", "wr_du"),
    ("gate_attn", "gate_attn_lora", "gate_attn"),
    ("wk_dv", "wk_dv_lora", "wk_dv"),
    ("wv_dv", "wv_dv_lora", "wv_dv"),
)


def inkling2_adapter_layer_prefix(layer: Any) -> str:
    """Canonical Tinker/PEFT layer prefix: `base_model.model.model.llm.layers.{i}`."""
    return f"base_model.model.model.llm.layers.{int(layer.layer_number) - 1}"


def apply_inkling2_attention_lora(
    attention: Inkling2SelfAttention,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    """Attach LoRA to Inkling 2's 6 attention targets (`attn_sink_proj` stays frozen)."""
    prefix = f"{adapter_model_prefix}.attn"
    for target, attr, linear_attr in INKLING2_ATTN_COLUMN_TARGETS:
        if _targets_include(target_modules, target):
            linear = getattr(attention, linear_attr)
            setattr(
                attention,
                attr,
                _parallel_lora(
                    adapter_model_prefix=f"{prefix}.{target}",
                    linear=linear,
                    out_features=int(linear.weight.shape[0]),
                    rank=rank,
                    alpha=alpha,
                    layout="column",
                    lora_layout=lora_layout,
                ),
            )
    if _targets_include(target_modules, "wo_ud"):
        attention.wo_ud = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{prefix}.wo_ud",
            linear_proj=attention.wo_ud,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def wrap_inkling2_grouped_moe_experts(
    experts: Any,
    *,
    adapter_model_prefix: str,
    target_modules: set[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    """Attach MoE expert LoRA with TWO INDEPENDENT `gate_proj` and `up_proj` A factors."""
    if not _targets_include(target_modules, "experts"):
        return

    fc1_types: tuple[type[Any], ...] = (FrozenQuantGroupedLinear,)
    fc2_types: tuple[type[Any], ...] = (FrozenQuantGroupedLinear,)
    if TEColumnParallelGroupedLinear is not None:
        fc1_types = (TEColumnParallelGroupedLinear, FrozenQuantGroupedLinear)
    if TERowParallelGroupedLinear is not None:
        fc2_types = (TERowParallelGroupedLinear, FrozenQuantGroupedLinear)

    expert_prefix = f"{adapter_model_prefix}.mlp.experts"
    linear_fc1 = _unwrap_attr(experts.linear_fc1, "linear_fc1", fc1_types)
    linear_fc2 = _unwrap_attr(experts.linear_fc2, "linear_fc2", fc2_types)

    # CRITICAL: fused_gate_up=False gives TWO INDEPENDENT shared [1, H, r] A factors
    # (gate_lora for w1 and up_lora for w3), matching Tinker's exact 3*H + 3*E*I count.
    fc1_lora = MLPExpertsLinearFC1LoRA(
        adapter_model_prefix=expert_prefix,
        linear_fc1=linear_fc1,
        rank=rank,
        alpha=alpha,
        num_local_experts=experts.num_local_experts,
        fused_gate_up=False,
        lora_layout=lora_layout,
    )
    fc2_lora = MLPExpertsLinearFC2LoRA(
        adapter_model_prefix=expert_prefix,
        linear_fc2=linear_fc2,
        rank=rank,
        alpha=alpha,
        num_local_experts=experts.num_local_experts,
        lora_layout=lora_layout,
    )
    experts.linear_fc1 = fc1_lora
    experts.linear_fc2 = fc2_lora
    _bind_expert_lora_layout(
        experts, fc1_lora.gate_lora, fc1_lora.up_lora, fc2_lora.lora
    )


def apply_inkling2_lm_head_lora(
    model_chunks: Sequence[Any],
    *,
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    """Attach `base_model.model.lm_head` LoRA to `output_layer` (applied BEFORE softcap)."""
    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        lang_model = getattr(root, "language_model", root)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None or hasattr(output_layer, "lm_head_lora"):
            continue
        weight = getattr(output_layer, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        tp_group = getattr(output_layer, "tp_group", None)
        tp_size = get_pg_size(tp_group) if tp_group is not None else 1
        a_spec = LoRAParallelSpec(
            shard_domain="tp",
            sharded=False,
            shard_dim=None,
            grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
            grad_sync_op=GRAD_SYNC_OP_SUM if tp_size > 1 else GRAD_SYNC_OP_NONE,
        )
        b_spec = LoRAParallelSpec(
            shard_domain="tp",
            sharded=tp_size > 1,
            shard_dim=-1 if tp_size > 1 else None,
            grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
            grad_sync_op=GRAD_SYNC_OP_NONE,
        )
        # Note: _inkling2_output_layer_forward consumes output_layer.lm_head_lora
        # BEFORE FP32 30*tanh(x/30) softcapping and finite -1e30 padded vocab masking.
        output_layer.lm_head_lora = LoRA(
            adapter_model_prefix="base_model.model.lm_head",
            in_features=int(weight.shape[1]),
            out_features=int(weight.shape[0]),
            rank=rank,
            alpha=alpha,
            dtype=weight.dtype,
            device=weight.device,
            a_parallel_spec=a_spec,
            b_parallel_spec=b_spec,
            allreduce=True,
            lora_layout=lora_layout,
        )


def add_inkling2_attention_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    attention: Any,
) -> None:
    from art.megatron.weights.adapter_export import _simple_adapter_weight

    prefix = f"{layer_prefix}.self_attention"
    for _target, attr, base_name in INKLING2_ATTN_COLUMN_TARGETS:
        lora = getattr(attention, attr, None)
        if lora is not None:
            base_prefix = f"{prefix}.{base_name}"
            adapter_weights_by_base[f"{base_prefix}.weight"] = [
                _simple_adapter_weight(base_prefix, lora)
            ]
    wo_ud = getattr(attention, "wo_ud", None)
    if isinstance(wo_ud, SelfAttentionLinearProjLoRA):
        base_prefix = f"{prefix}.wo_ud"
        adapter_weights_by_base[f"{base_prefix}.weight"] = [
            _simple_adapter_weight(base_prefix, wo_ud.lora)
        ]


def add_inkling2_lm_head_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    model_chunks: Sequence[Any],
) -> None:
    from art.megatron.weights.adapter_export import _simple_adapter_weight

    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        lang_model = getattr(root, "language_model", root)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None:
            continue
        lora = getattr(output_layer, "lm_head_lora", None) or getattr(
            output_layer, "_stark_unembed", None
        )
        if lora is not None:
            adapter_weights_by_base["output_layer.weight"] = [
                _simple_adapter_weight("output_layer", lora)
            ]


__all__ = [
    "INKLING2_ATTN_COLUMN_TARGETS",
    "add_inkling2_attention_adapter_weights",
    "add_inkling2_lm_head_adapter_weights",
    "apply_inkling2_attention_lora",
    "apply_inkling2_lm_head_lora",
    "inkling2_adapter_layer_prefix",
    "wrap_inkling2_grouped_moe_experts",
]
