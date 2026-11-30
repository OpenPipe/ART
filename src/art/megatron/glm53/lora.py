"""LoRA adapter wrappers and export helpers for GLM-5.3-Flash (`glm5_next`).

Locked to the verified vLLM sampler contract:
  - KDA layers (34): all 9 projections (`q_proj`, `k_proj`, `v_proj`, `b_proj`,
    `f_a_proj`, `f_b_proj`, `g_a_proj`, `g_b_proj`, `o_proj`) under `self_attn.*`
  - MLA layers (11): `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj`
    (explicitly excludes `kv_b_proj` and `indexer.*`)
  - Dense MLP (0..2): `mlp.{gate_proj,up_proj,down_proj}`
  - Shared experts (3..44): `mlp.shared_experts.{gate_proj,up_proj,down_proj}` (PLURAL!)
  - Routed experts (3..44): `mlp.experts.{gate_up_proj,down_proj}` with full support
    for both `per_expert` and `shared_outer` layouts on both BF16 `TEGroupedMLP` and
    frozen-FP8 `FrozenFp8TEGroupedMLP`!
  - Optional unembed (`lm_head`): wrapped on `output_layer` when `"lm_head"` is
    explicitly requested in `target_modules` (leaving `output_layer` untouched by default
    when using the 16 layer targets so Stark's dynamic `ensure_unembed_lora_site` attaches
    cleanly without double-wrapping).
"""

from __future__ import annotations

from typing import Any, Sequence

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.utils import get_pg_size
import torch

from art.megatron.glm53.kda_cp import Glm53KdaSelfAttention
from art.megatron.glm53.layer import FrozenFp8GroupedLinear
from art.megatron.glm53.mla_attention import Glm53SelfAttention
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


def _replicated_lora(
    linear: Any,
    *,
    adapter_model_prefix: str,
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None = None,
) -> LoRA:
    weight = linear.weight
    parallel = LoRAParallelSpec(
        grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
        grad_sync_op=GRAD_SYNC_OP_SUM,
    )
    return LoRA(
        adapter_model_prefix=adapter_model_prefix,
        in_features=int(weight.shape[1]),
        out_features=int(weight.shape[0]),
        rank=rank,
        alpha=alpha,
        dtype=weight.dtype,
        device=weight.device,
        a_parallel_spec=parallel,
        b_parallel_spec=parallel,
        allreduce=True,
        lora_layout=lora_layout,
    )


def apply_glm53_kda_lora(
    attention: Glm53KdaSelfAttention,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    prefix = f"{adapter_model_prefix}.self_attn"
    for target, attr, linear_attr in (
        ("q_proj", "q_lora", "q_proj"),
        ("k_proj", "k_lora", "k_proj"),
        ("v_proj", "v_lora", "v_proj"),
        ("b_proj", "b_lora", "b_proj"),
        ("f_b_proj", "f_b_lora", "f_b_proj"),
        ("g_b_proj", "g_b_lora", "g_b_proj"),
    ):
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
    for target, attr, linear_attr in (
        ("f_a_proj", "f_a_lora", "f_a_proj"),
        ("g_a_proj", "g_a_lora", "g_a_proj"),
    ):
        if _targets_include(target_modules, target):
            setattr(
                attention,
                attr,
                _replicated_lora(
                    getattr(attention, linear_attr),
                    adapter_model_prefix=f"{prefix}.{target}",
                    rank=rank,
                    alpha=alpha,
                    lora_layout=lora_layout,
                ),
            )
    if _targets_include(target_modules, "o_proj"):
        attention.out_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{prefix}.o_proj",
            linear_proj=attention.out_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def apply_glm53_mla_lora(
    attention: Glm53SelfAttention,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    if "kv_b_proj" in target_modules:
        raise ValueError(
            "GLM-5.3-Flash does not support kv_b_proj LoRA because sparse MLA "
            "executes statically absorbed W_K/W_V weights."
        )
    prefix = f"{adapter_model_prefix}.self_attn"
    for target, attr, linear_attr in (
        ("q_a_proj", "q_a_lora", "linear_q_down_proj"),
        ("kv_a_proj_with_mqa", "kv_a_lora", "linear_kv_down_proj"),
    ):
        if _targets_include(target_modules, target):
            setattr(
                attention,
                attr,
                _replicated_lora(
                    getattr(attention, linear_attr),
                    adapter_model_prefix=f"{prefix}.{target}",
                    rank=rank,
                    alpha=alpha,
                    lora_layout=lora_layout,
                ),
            )
    if _targets_include(target_modules, "q_b_proj"):
        linear = attention.linear_q_up_proj
        attention.q_b_lora = _parallel_lora(
            adapter_model_prefix=f"{prefix}.q_b_proj",
            linear=linear,
            out_features=int(linear.weight.shape[0]),
            rank=rank,
            alpha=alpha,
            layout="column",
            lora_layout=lora_layout,
        )
    if _targets_include(target_modules, "o_proj"):
        attention.linear_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{prefix}.o_proj",
            linear_proj=attention.linear_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def wrap_glm53_grouped_moe_experts(
    experts: Any,
    *,
    adapter_model_prefix: str,
    target_modules: set[str],
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None = None,
) -> None:
    if not _targets_include(target_modules, "experts"):
        return
    fc1_types: tuple[type[Any], ...] = (FrozenFp8GroupedLinear,)
    fc2_types: tuple[type[Any], ...] = (FrozenFp8GroupedLinear,)
    if TEColumnParallelGroupedLinear is not None:
        fc1_types = (TEColumnParallelGroupedLinear, FrozenFp8GroupedLinear)
    if TERowParallelGroupedLinear is not None:
        fc2_types = (TERowParallelGroupedLinear, FrozenFp8GroupedLinear)

    expert_prefix = f"{adapter_model_prefix}.mlp.experts"
    linear_fc1 = _unwrap_attr(experts.linear_fc1, "linear_fc1", fc1_types)
    linear_fc2 = _unwrap_attr(experts.linear_fc2, "linear_fc2", fc2_types)

    fc1_lora = MLPExpertsLinearFC1LoRA(
        adapter_model_prefix=expert_prefix,
        linear_fc1=linear_fc1,
        rank=rank,
        alpha=alpha,
        num_local_experts=experts.num_local_experts,
        fused_gate_up=True,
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
    _bind_expert_lora_layout(experts, fc1_lora.lora, fc2_lora.lora)


def apply_glm53_lm_head_lora(
    model_chunks: Sequence[Any],
    *,
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    """Attach `base_model.model.lm_head` LoRA on `output_layer` when explicitly targeted."""
    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        lang_model = getattr(root, "language_model", root)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None:
            continue
        if hasattr(output_layer, "_stark_unembed") or hasattr(
            output_layer, "lm_head_lora"
        ):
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
        lm_head_lora = LoRA(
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
        output_layer.lm_head_lora = lm_head_lora

        def _hook(
            module: Any,
            args: tuple[Any, ...],
            result: Any,
            _tp_group: Any = tp_group,
            _tp_size: int = tp_size,
        ) -> Any:
            lora_mod = getattr(module, "lm_head_lora", None)
            if lora_mod is None or not args:
                return result
            inp = args[0]
            if _tp_size > 1 and _tp_group is not None:
                if bool(getattr(module, "sequence_parallel", False)):
                    inp = gather_from_sequence_parallel_region(inp, group=_tp_group)
                else:
                    inp = copy_to_tensor_model_parallel_region(inp, group=_tp_group)
            delta = lora_mod(inp)
            if isinstance(result, tuple):
                logits, bias = result
                return logits + delta.to(dtype=logits.dtype), bias
            return result + delta.to(dtype=result.dtype)

        output_layer.register_forward_hook(_hook)


def add_glm53_attention_adapter_weights(
    adapter_weights_by_base: dict[str, list[Any]],
    *,
    layer_prefix: str,
    attention: Any,
) -> None:
    from art.megatron.weights.adapter_export import (
        _simple_adapter_weight,
        add_self_attention_adapter_weights,
    )

    add_self_attention_adapter_weights(
        adapter_weights_by_base,
        layer_prefix=layer_prefix,
        self_attention=attention,
    )
    prefix = f"{layer_prefix}.self_attention"
    if isinstance(attention, Glm53KdaSelfAttention):
        pairs = (
            ("q_lora", "q_proj"),
            ("k_lora", "k_proj"),
            ("v_lora", "v_proj"),
            ("b_lora", "b_proj"),
            ("f_a_lora", "f_a_proj"),
            ("f_b_lora", "f_b_proj"),
            ("g_a_lora", "g_a_proj"),
            ("g_b_lora", "g_b_proj"),
        )
    elif isinstance(attention, Glm53SelfAttention):
        pairs = (
            ("q_a_lora", "linear_q_down_proj"),
            ("q_b_lora", "linear_q_up_proj"),
            ("kv_a_lora", "linear_kv_down_proj"),
        )
    else:
        pairs = ()
    for attr, base_name in pairs:
        lora = getattr(attention, attr, None)
        if lora is not None:
            base_prefix = f"{prefix}.{base_name}"
            adapter_weights_by_base[f"{base_prefix}.weight"] = [
                _simple_adapter_weight(base_prefix, lora)
            ]


def add_glm53_lm_head_adapter_weights(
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
    "add_glm53_attention_adapter_weights",
    "add_glm53_lm_head_adapter_weights",
    "apply_glm53_kda_lora",
    "apply_glm53_lm_head_lora",
    "apply_glm53_mla_lora",
    "wrap_glm53_grouped_moe_experts",
]
