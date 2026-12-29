"""A synchronous, non-interleaved schedule for the caller-owned loss API.

MCore's training schedule owns the loss and the timing of backward. TrainerRank
hands full outputs back to the caller instead. Each activation hop has a local
autograd edge on *every* stage. Only adjacent stages exchange activations and
adjoints. A zero-element dependency carries the ordering on the other stages.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from typing import TYPE_CHECKING, Any, Sequence, cast

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from ._impl import (
        AnyForwardOutput,
        TrainerRank,
        _FlatForwardPlan,
        _ForwardItem,
        _PreparedPackedForward,
    )


@dataclass(frozen=True)
class _Spec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    differentiable: bool

    @classmethod
    def of(cls, tensor: torch.Tensor) -> _Spec:
        return cls(tuple(tensor.shape), tensor.dtype, tensor.requires_grad)

    def allocate(self, device: torch.device) -> torch.Tensor:
        return torch.empty(self.shape, dtype=self.dtype, device=device)


@dataclass(frozen=True)
class _StageFailure:
    message: str
    oom: bool


@contextmanager
def _prepare_transfer(group: dist.ProcessGroup, device: torch.device) -> Iterator[None]:
    """Agree on forward buffer readiness before posting any blocking transfer."""
    # Reserve the vote before a receive allocation or contiguous copy can fail.
    status = torch.zeros((), dtype=torch.int32, device=device)
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
        status.fill_(2 if isinstance(exc, torch.cuda.OutOfMemoryError) else 1)
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
    code = status.item()
    # OOM takes priority even if a different stage also failed.
    if code == 2 and not isinstance(error, torch.cuda.OutOfMemoryError):
        raise torch.cuda.OutOfMemoryError(
            "Another pipeline stage ran out of memory preparing a transfer"
        ) from error
    if error is not None:
        raise error
    if code:
        raise RuntimeError("Another pipeline stage failed to prepare a transfer")


class _Hop(torch.autograd.Function):
    """Carry one packed activation to the next decoder chunk."""

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        source: int,
        spec: _Spec,
        previous: torch.Tensor,
        local: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.group, ctx.source, ctx.spec = group, source, spec
        ctx.device = previous.device
        ctx.set_materialize_grads(False)
        stage = group.rank()
        with _prepare_transfer(group, previous.device):
            if stage == source:
                assert local is not None
                local = local.contiguous()
            elif stage == source + 1:
                local = spec.allocate(previous.device)
        if stage == source:
            assert local is not None
            dist.send(local, dist.get_global_rank(group, source + 1), group)
        elif stage == source + 1:
            assert local is not None
            dist.recv(local, dist.get_global_rank(group, source), group)
            return local
        return previous.new_empty(0)

    @staticmethod
    def backward(ctx: Any, *gradients: Any) -> tuple[Any, ...]:
        (grad,) = gradients
        group, source = ctx.group, ctx.source
        if group.rank() == source:
            received = ctx.spec.allocate(ctx.device)
            dist.recv(received, dist.get_global_rank(group, source + 1), group)
            # The preceding hop is reached through the local decoder.
            return None, None, None, None, received
        if group.rank() == source + 1:
            if grad is None:
                grad = ctx.spec.allocate(ctx.device).zero_()
            dist.send(grad.contiguous(), dist.get_global_rank(group, source), group)
        return None, None, None, torch.empty(0, device=ctx.device), None


class _Replicate(torch.autograd.Function):
    """One backward entry point per group, even for a loss using a subset."""

    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        specs: list[_Spec],
        dependency: torch.Tensor,
        *local: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.owner = group.rank() == group.size() - 1
        ctx.device = dependency.device
        ctx.set_materialize_grads(False)
        last = dist.get_global_rank(group, group.size() - 1)
        # One vote for all fields, including a failure on a later output.
        with _prepare_transfer(group, dependency.device):
            result = [
                local[i].detach().contiguous()
                if ctx.owner
                else spec.allocate(dependency.device)
                for i, spec in enumerate(specs)
            ]
        for tensor in result:
            if tensor.numel():
                dist.broadcast(tensor, last, group)
        ctx.mark_non_differentiable(
            *(
                value
                for value, spec in zip(result, specs, strict=True)
                if not spec.differentiable
            )
        )
        return tuple(result)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor | None) -> tuple[Any, ...]:
        # As with CP, callers evaluate the same loss on each replica. Only
        # the last copy seeds decoder backward. Custom heads stay replicated.
        if ctx.owner:
            return None, None, None, *grads
        return None, None, torch.empty(0, device=ctx.device)


def _fields(output: AnyForwardOutput) -> tuple[torch.Tensor | None, ...]:
    return (
        output.target_logprobs,
        None if output.top_k is None else output.top_k.logprobs,
        None if output.top_k is None else output.top_k.tokens,
        output.logits,
        output.hidden_states,
    )


def _restore(
    layout: list[_Spec | None], tensors: Sequence[torch.Tensor]
) -> list[AnyForwardOutput]:
    from ._impl import ForwardOutput, TopK

    supplied = iter(tensors)
    result = []
    for row in range(0, len(layout), 5):
        target, scores, ids, logits, hidden = (
            next(supplied) if entry is not None else None
            for entry in layout[row : row + 5]
        )
        result.append(
            ForwardOutput(
                target,
                None if scores is None or ids is None else TopK(scores, ids),
                logits,
                hidden,
            )
        )
    return result


class Pipeline:
    def __init__(self, rank: TrainerRank, size: int, *, has_moe: bool):
        from ._impl import TrainerRankRuntimeSupportError, _language_model

        if not dist.is_initialized():
            raise TrainerRankRuntimeSupportError(
                "PP>1 requires initialized pipeline groups. Use PP=1 for local execution."
            )
        from megatron.core import parallel_state as ps

        group = ps.get_pipeline_model_parallel_group(check_initialized=False)
        if not isinstance(group, dist.ProcessGroup) or group.size() != size:
            raise TrainerRankRuntimeSupportError(
                "TrainerRank needs one initialized pipeline group matching the provider"
            )
        self.group = group
        self.stage = group.rank()
        self.last = size - 1
        # A malformed middle/last stage must join the same readiness vote.
        try:
            model = _language_model(rank.runtime.model[0])
        except RuntimeError:
            model = None
        shape = rank._parallel_shape
        supported = (
            model is not None
            and shape.tp == shape.cp == shape.ep == shape.etp == 1
            and (ps.get_virtual_pipeline_model_parallel_world_size() or 1) == 1
            and (
                getattr(
                    rank.runtime.provider, "virtual_pipeline_model_parallel_size", None
                )
                or 1
            )
            == 1
            and getattr(model, "pre_process", None) == (self.stage == 0)
            and getattr(model, "post_process", None) == (self.stage == self.last)
            and callable(getattr(model, "_preprocess", None))
            and callable(getattr(model, "set_input_tensor", None))
            and (self.stage != self.last or hasattr(model, "output_layer"))
        )
        # Scoring needs model-wide counts even if a stage is entirely dense.
        # Keep layer counts local for memory accounting.
        local = (supported, rank._gdn_layers, has_moe)
        stages = [local] * size
        dist.all_gather_object(stages, local, group=group)
        if model is None or not all(ready for ready, _, _ in stages):
            raise TrainerRankRuntimeSupportError(
                "TrainerRank PP requires TP=CP=EP=ETP=1 and one non-interleaved "
                "GPT chunk per stage with embeddings first and the output head last"
            )

        self.model = model
        self.gdn_layers = sum(count for _, count, _ in stages)
        self.has_moe = any(moe for _, _, moe in stages)

    def validate(self, rank: TrainerRank, plan: _FlatForwardPlan) -> None:
        from ._impl import TrainerRankRuntimeSupportError

        # Catch a different number/order of groups before the first transfer.
        description = (
            rank._packing_fingerprints(plan),
            plan.output_metadata,
            tuple(
                tuple(
                    (
                        item.request.logits,
                        item.request.top_k,
                        item.request.hidden_states,
                        None
                        if item.labels is None
                        else (
                            tuple(item.labels.shape),
                            hashlib.sha256(
                                item.labels.detach().cpu().numpy().tobytes()
                            ).digest(),
                        ),
                        bool(item.images),
                        item.routed_experts is not None,
                    )
                    for item in group.items
                )
                for group in plan.groups
            ),
        )
        peers = [None] * self.group.size()
        dist.all_gather_object(peers, description, group=self.group)
        if any(peer != description for peer in peers):
            raise TrainerRankRuntimeSupportError(
                "Pipeline stages need identical requests, checkpoints and packed order"
            )
        if any(
            item.images or item.routed_experts is not None
            for group in plan.groups
            for item in group.items
        ):
            raise TrainerRankRuntimeSupportError(
                "TrainerRank PP currently supports text without routing replay"
            )

    def forward(
        self,
        rank: TrainerRank,
        items: Sequence[_ForwardItem],
        prepared: _PreparedPackedForward,
    ) -> list[AnyForwardOutput]:
        link = torch.empty(0, device=rank.device, requires_grad=torch.is_grad_enabled())
        for stage in range(self.last + 1):
            # Announce the actual dtype (e.g. fp32 residuals) and propagate a
            # local model failure before any peer posts a blocking receive.
            header: list[Any] = [None]
            hidden = None
            tensors = []
            error = None
            if self.stage == stage:
                try:
                    previous = getattr(self.model.decoder, "input_tensor", None)
                    if stage:
                        self.model.set_input_tensor(link)
                    try:
                        hidden = rank._decoder_hidden(prepared)
                    finally:
                        if stage:
                            self.model.set_input_tensor(previous)
                    if stage == self.last:
                        outputs = rank._project_head(items, prepared, hidden.squeeze(1))
                        fields = [x for output in outputs for x in _fields(output)]
                        tensors = [x for x in fields if x is not None]
                        header[0] = [None if x is None else _Spec.of(x) for x in fields]
                    else:
                        header[0] = _Spec.of(hidden)
                except Exception as exc:
                    error = exc
                    header[0] = _StageFailure(
                        f"TrainerRank pipeline stage {stage} failed: {exc}",
                        isinstance(exc, torch.cuda.OutOfMemoryError),
                    )
            dist.broadcast_object_list(
                header,
                src=dist.get_global_rank(self.group, stage),
                group=self.group,
                device=rank.device,
            )
            if isinstance(header[0], _StageFailure):
                if error is not None:
                    raise error
                # All stages must enter the planner's OOM reporting and
                # recovery path, without pickling the original exception.
                if header[0].oom:
                    raise torch.cuda.OutOfMemoryError(header[0].message)
                raise RuntimeError(header[0].message)
            if stage < self.last:
                link = cast(
                    torch.Tensor, _Hop.apply(self.group, stage, header[0], link, hidden)
                )
                continue
            layout = cast(list[_Spec | None], header[0])
            values = cast(
                tuple[torch.Tensor, ...],
                _Replicate.apply(
                    self.group, [s for s in layout if s is not None], link, *tensors
                ),
            )
            return _restore(layout, values)
        raise AssertionError("missing pipeline output stage")
