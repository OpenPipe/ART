"""CPU all-to-all oracle for unequally sized expert batches, including empty lanes."""

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
import torch.multiprocessing as mp

from art.trainer_rank import AdamParams, TrainerRank, _impl
from art.trainer_rank._expert_schedule import ExpertSchedule
from art.trainer_rank._impl import TrainerRankSlotStateError


@dataclass
class _Group:
    slot_ref: object
    grad_enabled: bool
    request_indices: tuple[int, ...]


@dataclass
class _Plan:
    groups: tuple[_Group, ...]
    expert_groups: tuple[_Group, ...] | None = None
    expert_extra_bytes: int = 0


def _alignment(index):
    names = ["a", "b", "a"] if index == 0 else ["b", "c"]
    plan = _Plan(
        tuple(_Group(SimpleNamespace(name=n), True, (i,)) for i, n in enumerate(names))
    )

    def price(_, *, include_hybridep_growth):
        assert not include_hybridep_growth
        return SimpleNamespace(estimated_required_bytes=100)

    def filler(requests, *, ensure_slots):
        assert not ensure_slots
        (req,) = requests
        assert req.input_tokens.tolist() == [0] and req.hidden_states
        return _Plan(
            (_Group(SimpleNamespace(name=req.checkpoint), not req.no_grad, (0,)),)
        )

    rank = SimpleNamespace(
        _planning_status=lambda _: nullcontext(),
        _plan_hybridep_growth_bytes=lambda _: 100 * index,
        _plan_flat_forward=filler,
        _memory_check=price,
    )
    schedule = ExpertSchedule()
    aligned = schedule.align(cast(Any, rank), cast(Any, plan))
    assert aligned.groups == plan.groups and aligned.expert_groups is not None
    assert [
        g.slot_ref.name for g in aligned.expert_groups if g.slot_ref is not None
    ] == [
        "a",
        "b",
        "a",
        "c",
    ]
    assert [g.request_indices for g in aligned.expert_groups] == (
        [(0,), (1,), (2,), ()] if not index else [(), (0,), (), (1,)]
    )
    assert aligned.expert_extra_bytes == (
        100 + int(100 * _impl._MEMORY_SAFETY_FACTOR) if not index else 200
    )
    # Neither profiling phase may attribute peer work to the local signature.
    for caller in (False, True):
        _impl._memory._update_peak_memory_profile(
            cast(Any, rank), aligned, 0, caller_phase=caller
        )
    current = SimpleNamespace(
        configurer=SimpleNamespace(
            buffer_config=SimpleNamespace(max_num_of_tokens_per_rank=512)
        )
    )
    cpu = torch.device("cpu")
    assert schedule.dimensions(
        cpu, (3 + index, 6 - index), 4 + index, current, not index, id(current)
    ) == ((4, 6), 5, True)
    with pytest.raises(TrainerRankSlotStateError):
        schedule.dimensions(cpu, (4,), 5, current, not index, None)
    with pytest.raises(TrainerRankSlotStateError):
        schedule.dimensions(cpu, (4,), 5, current if index else None, False, None)


def _route(x, weight, expert):
    # Sort by expert, exchange variable numbers of rows, return to source order.
    owner = x.long() % 2
    order = owner.argsort()
    send = owner.bincount(minlength=2)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    gathered = all_to_all_single(
        torch.empty(int(recv.sum())), x[order] * weight, recv.tolist(), send.tolist()
    )
    result = all_to_all_single(
        torch.empty_like(x), gathered * expert, send.tolist(), recv.tolist()
    )
    return result[order.argsort()]


def _oracle(index):
    cpu = torch.device("cpu")

    def param(value):
        return torch.nn.Parameter(torch.tensor(value))

    # Data-parallel dense weight and head, one expert owned by each rank.
    w, e, h = param(0.75), param(0.25 + index), param(-0.5)
    wr, er, hr = param(0.75), param([0.25, 1.25]), param(-0.5)
    schedule = ExpertSchedule()
    batches = [
        ([1.0, 4.0, 3.0, 8.0], [5.0, 6.0]),
        ([], [9.0, 2.0, 3.0]),
        ([4.0, 1.0], []),
    ]
    losses, references = [], []
    for wave, data in enumerate(batches):
        x = torch.tensor(data[index] or [0.0])
        hidden = schedule.capture(_route(x, w, e))
        if data[index]:
            torch.testing.assert_close(hidden, x * wr * er[x.long() % 2])
            losses.append((hidden * h).square().sum())
        del hidden
        all_x = torch.tensor(data[0] + data[1])
        references.append((all_x * wr * er[all_x.long() % 2] * hr).square().sum())
        if wave == 0:
            schedule.flush(cpu)
            assert len(schedule.pending) == 1
            continue
        # The first backward covers two forwards. One rank skips the last
        # backward entirely; its expert still processes the other rank's tokens.
        if losses:
            torch.stack(losses).sum().backward()
        losses.clear()
        schedule.flush(cpu)
        assert not schedule.pending

    torch.stack(references).sum().backward()
    for p in (w, h):
        dist.all_reduce(p.grad)
    for actual, expected in (
        (w.grad, wr.grad),
        (e.grad, er.grad[index]),
        (h.grad, hr.grad),
    ):
        torch.testing.assert_close(actual, expected)
    torch.optim.AdamW([w, e, h], lr=0.01).step()
    torch.optim.AdamW([wr, er, hr], lr=0.01).step()
    for actual, expected in ((w, wr), (e, er[index]), (h, hr)):
        torch.testing.assert_close(actual, expected)
    # Discarded and grad-disabled waves do not keep buffer leases.
    schedule.capture(w * 2)
    schedule.flush(cpu)
    assert not schedule.pending
    with torch.no_grad():
        assert not schedule.capture(w * 2).requires_grad
    assert not schedule.pending


def _failed_backward(index):
    cpu = torch.device("cpu")
    schedule = ExpertSchedule()
    w = torch.nn.Parameter(torch.tensor(2.0))
    retained = schedule.capture(w * 2)

    def fail(grad):
        if not index:
            raise ValueError("injected backward error")
        return grad

    middle = w * 3
    middle.register_hook(fail)
    losses = [schedule.capture(h) for h in (w * 5, middle, w * 7)]
    torch.stack(losses).sum().backward()
    pending = list(schedule.pending)
    with pytest.raises(
        (ValueError, RuntimeError), match="injected backward|failed on another rank"
    ):
        schedule.flush(cpu)
    assert schedule.pending == pending[:1]
    assert all(g.hidden is None and g.grad is None for g in pending[1:])
    w.grad = None
    retained.backward()
    schedule.flush(cpu)
    torch.testing.assert_close(w.grad, torch.tensor(2.0))
    assert not schedule.pending


def _failed_zero_grad(index):
    # Only rank 0 has a loss. If rank 1 cannot allocate its zero adjoint,
    # neither rank may enter the decoder's first all-to-all.
    schedule = ExpertSchedule()
    w = torch.nn.Parameter(torch.tensor(2.0))
    retained = schedule.capture(w * 2)
    output = schedule.capture(w * 3)
    if not index:
        output.backward()

    def fail(_):
        raise torch.OutOfMemoryError("injected zero adjoint failure")

    with pytest.MonkeyPatch.context() as patch:
        if index:
            patch.setattr(torch, "zeros_like", fail)
        with pytest.raises(
            RuntimeError, match="injected zero adjoint failure|failed on another rank"
        ):
            schedule.flush(w.device)
    assert w.grad is None
    assert len(schedule.pending) == 1
    retained.backward()
    schedule.flush(w.device)
    torch.testing.assert_close(w.grad, torch.tensor(2.0))
    assert not schedule.pending


def _strict_step(index):
    from test_trainer_rank_validation import _runtime

    trainer = TrainerRank(_runtime())
    schedule = ExpertSchedule()
    trainer._expert_schedule = schedule
    weight = torch.nn.Parameter(torch.tensor(2.0))
    trainer._checkpoint_slots["a"] = _impl._CheckpointSlot(params=(weight,))
    leaf = schedule.capture(weight * 4, "a")
    out = trainer._track_slot_graph_outputs(
        trainer._slot_ref("a"), [_impl.ForwardOutput(None, None, None, leaf)]
    )[0]
    assert out.hidden_states is not None
    if not index:
        out.hidden_states.sum().backward()
    with pytest.raises(TrainerRankSlotStateError, match="live backward graph"):
        trainer.optim_step(
            params=AdamParams(learning_rate=0.01), on_live_graphs="error"
        )
    assert weight.grad is None and len(schedule.pending) == 1
    assert schedule.has_gradient("a") == (index == 0)
    if index:
        out.hidden_states.sum().backward()
    schedule.flush(trainer.device)
    torch.testing.assert_close(weight.grad, torch.tensor(4.0))


def _wave_backoff(index):
    from test_trainer_rank_validation import _runtime

    from art.trainer_rank import ForwardInput

    # Width four gives rank 1 two requests for a, so b needs a filler there.
    # Without charging that row both ranks would admit the wider wave.
    trainer = cast(Any, TrainerRank(_runtime()))
    singleton = [dist.new_group([i]) for i in range(2)][index]
    trainer._expert_schedule = ExpertSchedule()
    trainer._dp_rank_and_size = lambda: (index, 2)
    trainer._forward_memory_group = lambda: singleton
    trainer._all_ranks_have_memory_profile = lambda **kwargs: True
    trainer._available_memory_bytes = lambda *args: 105
    trainer._estimate_required_memory_bytes_from_values = lambda **k: (
        10 if k["packed_tokens"] == 1 else 100
    )
    for name in ("a", "b"):
        trainer._checkpoint_slots[name] = _impl._CheckpointSlot()
    inputs = [
        ForwardInput(input_tokens=torch.arange(5) + i, hidden_states=True, checkpoint=c)
        for i, c in enumerate(("a", "a", "b", "a"))
    ]
    selected = trainer._select_next_micro_batch(inputs, 0)
    assert selected.stats_global_count == 2 and selected.check.fits
    assert selected.rejected_candidates > 0
    trainer._available_memory_bytes = lambda *args: 110
    selected = trainer._select_next_micro_batch(inputs, 0)
    assert (
        selected.stats_global_count == 4
        and selected.check.estimated_required_bytes == 110
    )

    # Both ranks use the same checkpoint, so only the peer's buffer growth
    # can force rank 0 to reject the wider wave.
    inputs = [inputs[0], inputs[1], inputs[3], inputs[3]]
    trainer._plan_hybridep_growth_bytes = lambda plan: (
        10 if index and plan.request_count == 2 else 0
    )
    limit = 100 + int(10 * _impl._MEMORY_SAFETY_FACTOR)
    trainer._available_memory_bytes = lambda *args: 200 if index else limit - 1
    selected = trainer._select_next_micro_batch(inputs, 0)
    assert selected.stats_global_count == 2 and selected.check.fits
    assert selected.rejected_candidates > 0
    trainer._available_memory_bytes = lambda *args: 200 if index else limit
    selected = trainer._select_next_micro_batch(inputs, 0)
    assert selected.stats_global_count == 4 and selected.check.fits


def test_router_list_settings_and_import_error(monkeypatch):
    import sys

    pytest.importorskip("megatron.core.transformer.moe.router")
    provider = SimpleNamespace(
        moe_router_load_balancing_type=["aux_loss"],
        moe_aux_loss_coeff=[0.0],
        moe_flex_dispatcher_backend="hybridep",
    )
    rank = SimpleNamespace(
        runtime=SimpleNamespace(provider=provider, model=[]),
        _dp_rank_and_size=lambda: (0, 2),
    )
    local = SimpleNamespace(size=lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def check():
        return ExpertSchedule.scope_error(cast(Any, rank), cast(Any, local))

    assert check() is None
    provider.moe_router_load_balancing_type = ["sinkhorn"]
    assert check() is not None
    provider.moe_router_load_balancing_type = ["aux_loss"]
    provider.moe_aux_loss_coeff = [0.1]
    assert check() is not None
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.moe.router", None)
    assert "Cannot verify" in (check() or "")


def _worker(index, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=index,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=35),
    )
    try:
        _alignment(index)
        _oracle(index)
        _failed_backward(index)
        _failed_zero_grad(index)
        _strict_step(index)
        _wave_backoff(index)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_cross_dp_expert_schedule(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "join").as_uri(),), nprocs=2)
