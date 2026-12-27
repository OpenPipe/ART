"""Schedule HybridEP when an expert group spans independent data batches.

An expert rank executes its local experts for *other ranks' tokens*. It must
select the same checkpoint as the sender, even when it owns no input. The
caller of an empty forward has no loss to backpropagate. Capture adjoints at
the decoder boundary and run the matching backwards at the next collective
API boundary, after every caller has had a chance to supply a loss.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
import weakref

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from ._impl import TrainerRank, _FlatForwardPlan, _MemoryCheck

# Distinct route shapes can produce multiple groups for the same slot.
_Key = tuple[str | None, bool, int]


@dataclass
class _DecoderGraph:
    hidden: torch.Tensor | None
    leaf: weakref.ReferenceType[torch.Tensor]
    grad: torch.Tensor | None = None

    def accumulate(self, leaf: torch.Tensor) -> None:
        if self.hidden is None:
            raise RuntimeError("Cannot reuse a completed HybridEP backward graph")
        assert leaf.grad is not None
        if self.grad is None:
            self.grad = leaf.grad
        else:
            self.grad.add_(leaf.grad)
        leaf.grad = None


class ExpertSchedule:
    """One entry per grad-enabled dispatch, in the same order on all ranks."""

    def __init__(self) -> None:
        self.pending: list[_DecoderGraph] = []

    @staticmethod
    def scope_error(rank: TrainerRank, local: dist.ProcessGroup | None) -> str | None:
        if (
            local is None
            or local.size() != 1
            or rank._dp_rank_and_size()[1] != dist.get_world_size()
        ):
            return "Cross-DP HybridEP requires TP=CP=PP=ETP=1 and independent DP lanes"
        if (
            getattr(rank.runtime.provider, "moe_flex_dispatcher_backend", None)
            != "hybridep"
        ):
            return "Cross-DP expert admission requires the HybridEP dispatcher"
        # A dispatch-only row must have no training effect. Batch-dependent
        # routing, token dropping and auxiliary gradients violate that contract.
        from megatron.core.transformer.moe.router import Router

        configs = [
            getattr(router, "config", None)
            for chunk in rank.runtime.model
            for router in chunk.modules()
            if isinstance(router, Router)
        ]
        for config in configs or [rank.runtime.provider]:
            if config is None:
                return "Cross-DP HybridEP could not verify router settings"
            if getattr(
                config, "moe_router_load_balancing_type", None
            ) == "sinkhorn" or any(
                getattr(config, key, None)
                for key in (
                    "moe_aux_loss_coeff",
                    "moe_z_loss_coeff",
                    "moe_router_enable_expert_bias",
                    "moe_expert_capacity_factor",
                    "moe_router_force_load_balancing",
                )
            ):
                return (
                    "Cross-DP HybridEP requires dropless, auxiliary-loss-free routing"
                )
        return None

    def capture(self, hidden: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled():
            return hidden
        leaf = hidden.detach().requires_grad_(hidden.requires_grad)
        graph = _DecoderGraph(hidden, weakref.ref(leaf))
        self.pending.append(graph)
        if leaf.requires_grad:
            leaf.register_post_accumulate_grad_hook(graph.accumulate)
        return leaf

    def flush(self, device: torch.device) -> None:
        if not self.pending:
            return
        # Keep a graph if any caller still owns it (e.g. loss over multiple
        # forwards). Drop abandoned graphs collectively. An unused local
        # output contributes zero but still receives remote expert gradients.
        flags = torch.tensor(
            [
                (
                    graph.grad is not None,
                    graph.leaf() is not None,
                    graph.hidden is None or not graph.hidden.requires_grad,
                )
                for graph in self.pending
            ],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        keep: list[_DecoderGraph] = []
        work = list(zip(self.pending, flags.tolist(), strict=True))
        if any(used and frozen for _, (used, _, frozen) in work):
            raise RuntimeError("HybridEP decoder trainability differs across ranks")
        for graph, (used, live, _) in reversed(work):
            hidden = graph.hidden
            assert hidden is not None
            if used:
                grad = graph.grad
                torch.autograd.backward(
                    hidden, torch.zeros_like(hidden) if grad is None else grad
                )
            elif live:
                keep.append(graph)
                continue
            graph.hidden = graph.grad = None
        self.pending = keep[::-1]

    def align(
        self, rank: TrainerRank, plan: _FlatForwardPlan, check: _MemoryCheck
    ) -> _FlatForwardPlan:
        """Join independent plans only after all DP-local admission retries."""
        from . import _impl

        groups: dict[_Key, _impl._ForwardGroupPlan] = {}
        seen: Counter[tuple[str | None, bool]] = Counter()
        for group in plan.groups:
            name = None if group.slot_ref is None else group.slot_ref.name
            key = (name, group.grad_enabled)
            groups[(*key, seen[key])] = group
            seen[key] += 1

        with rank._planning_status(True):
            growth = rank._plan_hybridep_growth_bytes(plan)
        peers: list[tuple[tuple[_Key, ...], int]] = [((), 0)] * dist.get_world_size()
        dist.all_gather_object(peers, (tuple(groups), growth))
        # Stable rank order, no payloads or routes exchanged.
        order = dict.fromkeys(key for keys, _ in peers for key in keys)
        if not order:
            return plan

        with rank._planning_status(True):
            # A peer's larger dispatch can grow *our* communication buffer.
            extra = max(size for _, size in peers) - growth
            for key in order:
                if key in groups:
                    continue
                name, grad_enabled, _ = key
                # Run the ordinary dispatcher on one valid token. No caller
                # sees this row and its decoder adjoint is identically zero.
                dummy = _impl.ForwardInput(
                    input_tokens=torch.zeros(1, dtype=torch.long),
                    hidden_states=True,
                    no_grad=not grad_enabled,
                    checkpoint=name,
                )
                filler = rank._plan_flat_forward([dummy], ensure_slots=False)
                (group,) = filler.groups
                groups[key] = replace(group, request_indices=())
                extra += rank._memory_check(filler).estimated_required_bytes
            required = (
                check.local_required_bytes
                if check.local_required_bytes is not None
                else check.estimated_required_bytes
            )
        shared = rank._memory_check_required(
            required + int(extra * _impl._MEMORY_SAFETY_FACTOR), sync_across_dp=True
        )
        if not shared.fits:
            raise _impl._memory_error(
                context="HybridEP",
                message="aligned expert wave exceeds the available memory",
                packed_tokens=plan.packed_tokens,
                logical_tokens=plan.logical_tokens,
                check=shared,
            )
        return replace(plan, groups=tuple(groups[key] for key in order))

    @staticmethod
    def dimensions(
        device: torch.device,
        rows: tuple[int, ...],
        sequence: int,
        current: Any,
        live: bool,
        previous_id: int | None,
    ) -> tuple[tuple[int, ...], int, bool]:
        from ._impl import TrainerRankSlotStateError

        held = (
            0
            if current is None
            else int(current.configurer.buffer_config.max_num_of_tokens_per_rank)
        )
        # A mixed allocation/reuse decision would strand the allocating ranks
        # inside buffer initialization. Compare identities only within a process.
        changed = current is None or id(current) != previous_id
        values = torch.tensor(
            [held, -held, int(changed), int(live), sequence, *rows],
            device=device,
            dtype=torch.int64,
        )
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        largest, negative_smallest, changed, any_live, length, *extent = values.tolist()
        if largest != -negative_smallest or (any_live and changed):
            raise TrainerRankSlotStateError(
                "Inconsistent HybridEP buffers across DP ranks"
            )
        return tuple(extent), length, bool(any_live)
