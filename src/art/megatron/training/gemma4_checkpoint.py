"""Opt-in Gemma 4 attention retention for full/uniform/1 training.

ART_GEMMA4_SELECTIVE_AC=1 keeps attention (global first), then dense MLPs
when headroom permits. Routed MLPs always replay. CUDA driver free memory excludes
resident slots, staged gradients and graph pools. Reserve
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


def _reusable_blocks(device: torch.device) -> int:
    """Credit large, idle blocks in the current stream's default CUDA pool.

    Driver free memory excludes the previous step's freed activations. Never
    count a private graph pool, a pending free or a different stream's cache.
    In particular, reserved minus allocated would count all three.
    """
    if (
        torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        < 1024 * _MIB
    ):
        return 0
    stream = torch.cuda.current_stream(device).cuda_stream
    try:
        segments = torch.cuda.memory_snapshot(include_traces=False)
    except TypeError:
        # Older allocators without the inexpensive snapshot API.
        return 0
    return sum(
        block["size"]
        for segment in segments
        if segment["device"] == device.index
        and segment["stream"] == stream
        and segment.get("segment_pool_id") == (0, 0)
        for block in segment["blocks"]
        if block["state"] == "inactive" and block["size"] >= 64 * _MIB
    )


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
        self.text_costs: list[int] = []
        # The dense trainer retains BF16 projections. Keep the wider charge
        # for Edge's explicit FP32 norms and for MoE until separately profiled.
        bf16_dense = (
            not ple
            and not getattr(cfg, "num_moe_experts", None)
            and getattr(cfg, "params_dtype", None) == torch.bfloat16
        )
        projection_bytes = 2 if bf16_dense else 4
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
            # Always charge FP32 residuals, norm intermediates and Edge gates.
            base = 4 * (6 * hidden + 4 * ple) + projection_bytes * (4 * q + 4 * kv)
            gather = (
                self.cp * kv if self.cp > 1 and window is not None and not ple else 0
            )
            # Dense text retains the residual and normalization inputs plus
            # BF16 QKV before/after rotation and attention. Charge four FP32
            # hidden widths and three BF16 projection widths. On 12B CP4
            # this is 108–114 KiB/token/layer vs 48–73 KiB incremental peak.
            # Keep the larger charge for vision, Edge and routed layers.
            text = 4 * 4 * hidden + 2 * 3 * (q + kv) if bf16_dense else base
            self.text_costs.append(text)
            self.costs.append(base + 4 * gather)
        self.order = global_layers + sliding_layers
        self.baseline_per_token += max(self.costs) + 16 * cfg.ffn_hidden_size
        # Only after all attention fits, retain dense gated projections,
        # activations, post-MLP normalization and their residuals.
        self.mlp_cost = 16 * (cfg.ffn_hidden_size + hidden)
        if getattr(cfg, "num_moe_experts", None):
            self.mlp_cost = 0
            # Include dispatched inputs/outputs and one live routed MLP
            # replay in addition to the shared expert.
            self.baseline_per_token += cfg.moe_router_topk * (
                8 * hidden + 16 * (cfg.moe_ffn_hidden_size or cfg.ffn_hidden_size)
            )
        self.last_retained = 0
        self.last_mlp_retained = 0
        self.last_estimated_bytes = 0

    def admits(self, tokens: int, free: int, total: int, *, vision: bool = True) -> int:
        """Budget a prefix of global attention, sliding attention, then MLPs."""
        if tokens <= 0 or total <= 0:
            return 0
        # Round up, including TP sequence-parallel gather and CP padding.
        bucket = ((tokens + 1023) // 1024) * 1024
        baseline = self.baseline_per_token * bucket + 8 * 1024 * _MIB
        available = self.budget.available(free, total, baseline)
        costs = self.costs if vision else self.text_costs
        for count, i in enumerate(self.order):
            available -= bucket * costs[i]
            if available < 0:
                return count
        n = len(self.order)
        if not self.mlp_cost:
            return n
        return n + min(n, available // (bucket * self.mlp_cost))

    def resolve(
        self, hidden: Tensor, attention_bias: Any = None
    ) -> SelectiveRecomputePlan:
        tokens = hidden.shape[0] * hidden.shape[1] * (self.tp if self.sp else 1)
        # Only gathered bidirectional vision retains remote sliding K/V.
        # An unknown cache keeps the conservative charge.
        cache = getattr(attention_bias, "execution_cache", None)
        vision = cache is None or any(
            isinstance(key, tuple) and key and key[0] == "vision"
            for key in cache.block_masks
        )
        count = 0
        if hidden.is_cuda and torch.is_grad_enabled():
            free, total = torch.cuda.mem_get_info(hidden.device)
            count = self.admits(tokens, free, total, vision=vision)
            if count < len(self.order) * (2 if self.mlp_cost else 1):
                reusable = _reusable_blocks(hidden.device)
                count = self.admits(tokens, free + reusable, total, vision=vision)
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
        self.last_retained = len(retained)
        self.last_mlp_retained = count - len(retained)
        costs = self.costs if vision else self.text_costs
        self.last_estimated_bytes = tokens * (
            sum(costs[i] for i in retained) + self.last_mlp_retained * self.mlp_cost
        )
        return SelectiveRecomputePlan(
            policy="gemma4",
            layer_specs=tuple(
                LayerRecomputeSpec(
                    mode="none"
                    if i < self.last_mlp_retained
                    else "attn_keep"
                    if i in retained
                    else "full"
                )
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
    index = getattr(layer, "layer_number", 1) - 1
    mlp = layer._forward_mlp
    if compile_mlp:
        from art.megatron.training.compile import gemma4_backend

        mlp = torch.compile(mlp, backend=gemma4_backend)

    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return mlp(*args, **kwargs)
        finally:
            # MCore stashes the residual on this manager even with offload
            # disabled. Bridge overrides _forward_post_mlp and skips MCore's
            # release. Drop only the inactive manager after *each* invocation,
            # including full and MLP-only backward replay. Autograd still
            # owns the tensors it needs, including Edge PLE and shared KV.
            manager = getattr(layer, "mlp_norm_manager", None)
            if getattr(manager, "offload", None) is False:
                layer.mlp_norm_manager = None

    @torch.compiler.disable
    def forward(*args: Any, **kwargs: Any) -> Any:
        plan = _ACTIVE_DYNAMIC_PLAN_VAR.get()
        if (
            torch.is_grad_enabled()
            and plan is not None
            and plan.policy == "gemma4"
            and plan.layer_specs[index].mode == "attn_keep"
        ):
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
            bias = args[5] if len(args) > 5 else kwargs.get("attention_bias")
            plan = controller.resolve(
                args[0] if args else kwargs["hidden_states"], bias
            )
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
