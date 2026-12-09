"""LoRA adapter wrappers for Qwen4-35B-A3B (`qwen4_moe`).

Locked to the live-verified Phase 1 vLLM `Qwen4ExpForConditionalGeneration` contract:
  - GDN layers (30): `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`
    (excludes `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`)
  - QSA layers (10): `self_attn.{q_proj,k_proj,v_proj,o_proj}`
    (native HF/vLLM layout on `q_proj` -> zero permutation needed on export;
    excludes `indexer.*`, `q_norm`, `k_norm`)
  - Shared experts (40): `mlp.shared_expert.{gate_proj,up_proj,down_proj}` (SINGULAR!)
  - Routed experts (40 x 256): `mlp.experts.{gate_up_proj,down_proj}` supporting both
    `per_expert` and `shared_outer` layouts!
  - Optional unembed (`lm_head`): wrapped on `output_layer` when `"lm_head"` is
    explicitly requested in `target_modules` (leaving `output_layer` untouched by
    default so Stark's dynamic `ensure_unembed_lora_site` attaches cleanly).
"""

from __future__ import annotations

from typing import Any, Sequence

from megatron.core import parallel_state as ps
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.utils import get_pg_size
import torch

from art.megatron.lora import (
    LORA_ALPHA,
    LoRA,
    LoraLayout,
    SelfAttentionLinearProjLoRA,
    _column_parallel_lora_input,
    _parallel_lora,
    _set_lora_shard_strategy_metadata,
    _targets_include,
    wrap_grouped_moe_experts,
    wrap_shared_experts_mlp,
)
from art.megatron.qwen4.gdn import Qwen4GatedDeltaNet
from art.megatron.qwen4.layer import Qwen4TransformerLayer
from art.megatron.qwen4.qsa_attention import Qwen4QSAAttention


class Qwen4GatedDeltaNetInProjLoRA(torch.nn.Module):
    """LoRA wrapper for Qwen4 GDN's plain `TEColumnParallelLinear` `in_proj` (no fused layernorm)."""

    def __init__(
        self,
        adapter_model_prefix: str,
        in_proj: Any,
        gated_delta_net: Qwen4GatedDeltaNet,
        *,
        target_modules: set[str],
        rank: int,
        alpha: float,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        super().__init__()
        self.in_proj = in_proj
        tp_size = ps.get_tensor_model_parallel_world_size()
        self.num_value_heads_per_partition = gated_delta_net.num_value_heads // tp_size
        self.qkv_out_features = (
            gated_delta_net.qk_dim * 2 + gated_delta_net.v_dim
        ) // tp_size
        self.z_out_features = gated_delta_net.v_dim // tp_size

        self.split_qkv = (
            lora_layout or LoraLayout()
        ).qwen_parameterization == "tinker_v1"

        self.qkv_lora: LoRA | None = None
        self.q_lora: LoRA | None = None
        self.k_lora: LoRA | None = None
        self.v_lora: LoRA | None = None
        self.z_lora: LoRA | None = None

        if self.split_qkv:
            for name, width in (
                ("q", gated_delta_net.qk_dim),
                ("k", gated_delta_net.qk_dim),
                ("v", gated_delta_net.v_dim),
            ):
                if _targets_include(
                    target_modules, f"in_proj_{name}"
                ) or _targets_include(target_modules, "in_proj_qkv"):
                    setattr(
                        self,
                        f"{name}_lora",
                        _parallel_lora(
                            adapter_model_prefix=f"{adapter_model_prefix}.in_proj_{name}",
                            linear=in_proj,
                            out_features=width // tp_size,
                            rank=rank,
                            alpha=alpha,
                            layout="column",
                            lora_layout=lora_layout,
                        ),
                    )
        elif _targets_include(target_modules, "in_proj_qkv"):
            self.qkv_lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.in_proj_qkv",
                linear=in_proj,
                out_features=self.qkv_out_features,
                rank=rank,
                alpha=alpha,
                layout="column",
                lora_layout=lora_layout,
            )
            _set_lora_shard_strategy_metadata(
                self.qkv_lora.B_T,
                strategy="componentwise",
                component_sizes=(
                    gated_delta_net.qk_dim,
                    gated_delta_net.qk_dim,
                    gated_delta_net.v_dim,
                ),
            )

        if _targets_include(target_modules, "in_proj_z"):
            self.z_lora = _parallel_lora(
                adapter_model_prefix=f"{adapter_model_prefix}.in_proj_z",
                linear=in_proj,
                out_features=self.z_out_features,
                rank=rank,
                alpha=alpha,
                layout="column",
                lora_layout=lora_layout,
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        linear_output, bias = self.in_proj(x)
        lora_in = _column_parallel_lora_input(x, self.in_proj, returned_norm=False)

        if self.split_qkv:
            q_out = (
                self.q_lora(lora_in)
                if self.q_lora is not None
                else lora_in.new_zeros(
                    (*lora_in.shape[:-1], self.qkv_out_features // 4)
                )
            )
            k_out = (
                self.k_lora(lora_in)
                if self.k_lora is not None
                else lora_in.new_zeros(
                    (*lora_in.shape[:-1], self.qkv_out_features // 4)
                )
            )
            v_out = (
                self.v_lora(lora_in)
                if self.v_lora is not None
                else lora_in.new_zeros(
                    (*lora_in.shape[:-1], self.qkv_out_features // 2)
                )
            )
            qkv = torch.cat((q_out, k_out, v_out), dim=-1)
        elif self.qkv_lora is not None:
            qkv = self.qkv_lora(lora_in)
        else:
            qkv = lora_in.new_zeros((*lora_in.shape[:-1], self.qkv_out_features))

        if self.z_lora is not None:
            z = self.z_lora(lora_in)
        else:
            z = lora_in.new_zeros((*lora_in.shape[:-1], self.z_out_features))

        ba = qkv.new_zeros((*qkv.shape[:-1], self.num_value_heads_per_partition * 2))
        adapter_output = torch.cat((qkv, z, ba), dim=-1)
        return linear_output + adapter_output, bias


def apply_qwen4_gdn_lora(
    gdn: Qwen4GatedDeltaNet,
    *,
    adapter_model_prefix: str,
    provider: Any,
    target_modules: set[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    prefix = f"{adapter_model_prefix}.linear_attn"
    wants_in_proj = any(
        _targets_include(target_modules, name)
        for name in ("in_proj_qkv", "in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z")
    )
    if wants_in_proj:
        gdn.in_proj = Qwen4GatedDeltaNetInProjLoRA(
            adapter_model_prefix=prefix,
            in_proj=gdn.in_proj,
            gated_delta_net=gdn,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )
    if _targets_include(target_modules, "out_proj"):
        gdn.out_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{prefix}.out_proj",
            linear_proj=gdn.out_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def apply_qwen4_qsa_lora(
    attention: Qwen4QSAAttention,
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
    if _targets_include(target_modules, "o_proj"):
        attention.o_proj = SelfAttentionLinearProjLoRA(
            adapter_model_prefix=f"{prefix}.o_proj",
            linear_proj=attention.o_proj,
            rank=rank,
            alpha=alpha,
            provider=provider,
        )


def apply_qwen4_lm_head_lora(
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
        gpt = getattr(root, "language_model", root)
        output_layer = getattr(gpt, "output_layer", None)
        if output_layer is None:
            continue
        if hasattr(output_layer, "_stark_unembed") or hasattr(
            output_layer, "lm_head_lora"
        ):
            continue
        weight = getattr(output_layer, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            continue
        lm_head_lora = _parallel_lora(
            adapter_model_prefix="base_model.model.lm_head",
            linear=output_layer,
            out_features=int(weight.shape[0]),
            rank=rank,
            alpha=alpha,
            layout="column",
            lora_layout=lora_layout,
        )
        output_layer.lm_head_lora = lm_head_lora
        tp_group = getattr(output_layer, "tp_group", None)
        tp_size = get_pg_size(tp_group) if tp_group is not None else 1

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
                    inp = gather_from_sequence_parallel_region(
                        inp,
                        tensor_parallel_output_grad=True,
                        group=_tp_group,
                    )
                else:
                    inp = copy_to_tensor_model_parallel_region(inp, group=_tp_group)
            delta = lora_mod(inp)
            if isinstance(result, tuple):
                logits, bias = result
                return logits + delta.to(dtype=logits.dtype), bias
            return result + delta.to(dtype=result.dtype)

        output_layer.register_forward_hook(_hook)


def apply_qwen4_lora_adapters(
    model_chunks: Sequence[Any],
    provider: Any,
    *,
    target_modules: Sequence[str],
    rank: int,
    alpha: int = LORA_ALPHA,
    lora_layout: LoraLayout | None = None,
) -> None:
    target_set = set(target_modules)
    for chunk in model_chunks:
        for module in chunk.modules():
            if not isinstance(module, Qwen4TransformerLayer):
                continue
            layer_idx = int(module.layer_number) - 1
            prefix = f"base_model.model.model.layers.{layer_idx}"

            attn = module.self_attention
            if isinstance(attn, Qwen4GatedDeltaNet):
                apply_qwen4_gdn_lora(
                    attn,
                    adapter_model_prefix=prefix,
                    provider=provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                    lora_layout=lora_layout,
                )
            elif isinstance(attn, Qwen4QSAAttention):
                apply_qwen4_qsa_lora(
                    attn,
                    adapter_model_prefix=prefix,
                    provider=provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                    lora_layout=lora_layout,
                )

            mlp = module.mlp
            shared_experts = getattr(mlp, "shared_experts", None)
            if shared_experts is not None:
                # Qwen4 HF & vLLM use SINGULAR `mlp.shared_expert.{gate_proj,up_proj,down_proj}`!
                wrap_shared_experts_mlp(
                    shared_experts,
                    adapter_model_prefix=prefix,
                    provider=provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                    module_namespace="mlp.shared_expert",
                )
            experts = getattr(mlp, "experts", None)
            if experts is not None:
                wrap_grouped_moe_experts(
                    experts,
                    adapter_model_prefix=prefix,
                    target_modules=(target_set | {"gate_proj", "up_proj", "down_proj"})
                    if "experts" in target_set
                    else target_set,
                    rank=rank,
                    alpha=alpha,
                    fused_gate_up=(lora_layout or LoraLayout()).qwen_parameterization
                    == "tied_v0",
                    lora_layout=lora_layout,
                )

    if _targets_include(target_set, "lm_head"):
        apply_qwen4_lm_head_lora(
            model_chunks,
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )


__all__ = [
    "Qwen4GatedDeltaNetInProjLoRA",
    "apply_qwen4_gdn_lora",
    "apply_qwen4_lm_head_lora",
    "apply_qwen4_lora_adapters",
    "apply_qwen4_qsa_lora",
]
