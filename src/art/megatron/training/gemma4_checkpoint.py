"""Opt-in Gemma 4 attention retention for full/uniform/1 training.

ART_GEMMA4_SELECTIVE_AC=1 keeps attention (global first) and checkpoints
the MLP, including routed experts. CUDA driver free memory already excludes
resident slots, staged gradients, graph pools and allocator slack. Reserve
additional *future* growth with ART_GEMMA4_AC_{SLOTS,GRADS,GRAPHS}_MIB.
Admission is per forward, never a permanent decision based on a warmup batch.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from typing import Any, Iterator

import torch
from torch import Tensor

from art.megatron.selective_recompute import (
    _ACTIVE_DYNAMIC_PLAN_VAR,
    LayerRecomputeSpec,
    SelectiveRecomputePlan,
    _checkpoint_tensor_only_call,
    _selective_checkpointed_forward,
)

_MIB = 1 << 20


@dataclass(frozen=True)
class Gemma4Budget:
    slots: int
    gradients: int
    graphs: int

    def available(self, free: int, total: int, baseline: int) -> int:
        # Leave 15% physical reserve even before allocator fragmentation.
        return max(
            0,
            free
            - (total * 15 + 99) // 100
            - baseline
            - self.slots
            - self.gradients
            - self.graphs,
        )


def _growth(name: str, default: int) -> int:
    raw = os.getenv(f"ART_GEMMA4_AC_{name}_MIB")
    if raw is None:
        return default
    if int(raw) < 0:
        raise ValueError(f"Negative Gemma 4 AC reserve for {name}")
    return int(raw) * _MIB


class Gemma4Checkpoint:
    def __init__(self, decoder: Any, budget: Gemma4Budget):
        self.budget = budget
        cfg = decoder.config
        self.tp = cfg.tensor_model_parallel_size
        self.cp = cfg.context_parallel_size
        self.sp = cfg.sequence_parallel
        hidden = cfg.hidden_size
        ple = getattr(cfg, "per_layer_embed_dim", 0) or 0
        # Charge full boundaries, one live replay and the two Edge owners.
        # PLE itself is already live at decoder entry.
        self.baseline_per_token = 4 * hidden * len(decoder.layers)
        self.costs: list[int] = []
        global_layers, sliding_layers = [], []
        for i, layer in enumerate(decoder.layers):
            attention = layer.self_attention
            core = attention.core_attention
            window = core.art_sliding_window
            (global_layers if window is None else sliding_layers).append(i)
            dim = attention.config.kv_channels
            q = dim * core.num_attention_heads_per_partition
            kv = 2 * dim * core.num_query_groups_per_partition
            if getattr(attention, "store_full_length_kv", False):
                self.baseline_per_token += 2 * kv
            # FP32 upper-width accounting for residual/norm, projections,
            # RoPE, QKV, output, LSE and Edge gates. Include an additional
            # gathered K/V for bidirectional CP vision on local layers.
            gather = self.cp * kv if window is not None and not ple else 0
            self.costs.append(4 * (6 * hidden + 4 * q + 4 * kv + 4 * ple + gather))
        self.order = global_layers + sliding_layers
        self.baseline_per_token += max(self.costs) + 16 * cfg.ffn_hidden_size
        if getattr(cfg, "num_moe_experts", None):
            # Include dispatched inputs/outputs and one live routed MLP
            # replay in addition to the shared expert.
            self.baseline_per_token += cfg.moe_router_topk * (
                8 * hidden + 16 * (cfg.moe_ffn_hidden_size or cfg.ffn_hidden_size)
            )
        self.last_retained = 0
        self.last_estimated_bytes = 0

    def admits(self, tokens: int, free: int, total: int) -> int:
        if tokens <= 0 or total <= 0:
            return 0
        # Round up, including TP sequence-parallel gather and CP padding.
        bucket = ((tokens + 1023) // 1024) * 1024
        baseline = self.baseline_per_token * bucket + 8 * 1024 * _MIB
        available = self.budget.available(free, total, baseline)
        for count, i in enumerate(self.order):
            available -= bucket * self.costs[i]
            if available < 0:
                return count
        return len(self.order)

    def resolve(self, hidden: Tensor) -> SelectiveRecomputePlan:
        tokens = hidden.shape[0] * hidden.shape[1] * (self.tp if self.sp else 1)
        count = 0
        if hidden.is_cuda and torch.is_grad_enabled():
            count = self.admits(tokens, *torch.cuda.mem_get_info(hidden.device))
            if self.tp * self.cp > 1:
                from megatron.core import parallel_state as ps
                import torch.distributed as dist

                # All ranks must replay the same collectives in the same order,
                # even if one rank has no local tokens or a full slot pool.
                group = ps.get_tensor_and_context_parallel_group()
                limit = torch.tensor(count, device=hidden.device)
                dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=group)
                count = int(limit.item())
        retained = set(self.order[:count])
        self.last_retained = count
        self.last_estimated_bytes = tokens * sum(self.costs[i] for i in retained)
        return SelectiveRecomputePlan(
            policy="gemma4",
            layer_specs=tuple(
                LayerRecomputeSpec(mode="attn_keep" if i in retained else "full")
                for i in range(len(self.costs))
            ),
        )


@contextmanager
def activate_gemma4_plan(plan: SelectiveRecomputePlan) -> Iterator[None]:
    token = _ACTIVE_DYNAMIC_PLAN_VAR.set(plan)
    try:
        yield
    finally:
        _ACTIVE_DYNAMIC_PLAN_VAR.reset(token)


def _install_mlp_checkpoint(layer: Any, compile_mlp: bool) -> None:
    # Bridge's Edge implementation ignores MCore's recompute_mlp flag.
    # Wrap the complete MLP so native MoE routing also replays exactly once.
    run = layer._forward_mlp
    if compile_mlp:
        run = torch.compile(run, options={"emulate_precision_casts": True})

    @torch.compiler.disable
    def forward(*args: Any, **kwargs: Any) -> Any:
        plan = _ACTIVE_DYNAMIC_PLAN_VAR.get()
        if torch.is_grad_enabled() and plan is not None and plan.policy == "gemma4":
            return _checkpoint_tensor_only_call(run, args, kwargs)
        return run(*args, **kwargs)

    layer._forward_mlp = forward


def _install_core_dispatch() -> None:
    from megatron.core.transformer import transformer_block

    original = transformer_block.checkpointed_forward
    if getattr(original, "_art_gemma4_selective", False):
        return

    def dispatch(block: Any, *args: Any, **kwargs: Any) -> Any:
        controller = getattr(block, "_art_gemma4_checkpoint", None)
        if controller is not None and block.training and supports_gemma4_ac(block):
            plan = controller.resolve(args[0] if args else kwargs["hidden_states"])
            if plan.has_overrides:
                with activate_gemma4_plan(plan):
                    return _selective_checkpointed_forward(block, *args, **kwargs)
        return original(block, *args, **kwargs)

    setattr(dispatch, "_art_gemma4_selective", True)
    setattr(dispatch, "__wrapped__", original)
    transformer_block.checkpointed_forward = dispatch


def supports_gemma4_ac(decoder: Any) -> bool:
    # Recheck at forward time too. TrainerRank can temporarily override the
    # recompute settings. EP groups crossing DP replicas cannot agree on a
    # plan via the TP × CP group, so leave that topology on full replay.
    cfg = decoder.config
    return (
        getattr(decoder, "_art_selective_recompute_plan", None) is None
        and (cfg.recompute_granularity, cfg.recompute_method, cfg.recompute_num_layers)
        == ("full", "uniform", 1)
        and not cfg.fp8
        and not cfg.fp4
        and not cfg.distribute_saved_activations
        and cfg.pipeline_model_parallel_size == 1
        and (
            getattr(cfg, "expert_model_parallel_size", 1) == 1
            or torch.distributed.get_world_size()
            == cfg.tensor_model_parallel_size * cfg.context_parallel_size
        )
        and len(decoder.layers) > 0
    )


def install_gemma4_checkpoint(decoder: Any, *, edge: bool, compile_mlp: bool) -> None:
    if (
        os.getenv("ART_GEMMA4_SELECTIVE_AC", "0") != "1"
        or getattr(decoder, "_art_gemma4_checkpoint", None) is not None
        or not supports_gemma4_ac(decoder)
    ):
        return
    trainable = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    budget = Gemma4Budget(
        slots=_growth("SLOTS", max(4096 * _MIB, 2 * trainable)),
        gradients=_growth("GRADS", max(4096 * _MIB, 4 * trainable)),
        graphs=_growth("GRAPHS", 4096 * _MIB),
    )
    decoder._art_gemma4_checkpoint = Gemma4Checkpoint(decoder, budget)
    for layer in decoder.layers:
        _install_mlp_checkpoint(layer, compile_mlp)
    if not edge:
        _install_core_dispatch()
