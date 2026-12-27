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


def _alignment(index):
    names = ["a", "b", "a"] if index == 0 else ["b", "c"]
    plan = _Plan(
        tuple(_Group(SimpleNamespace(name=n), True, (i,)) for i, n in enumerate(names))
    )
    check = SimpleNamespace(estimated_required_bytes=100, local_required_bytes=90)
    required = []

    def admit(n, *, sync_across_dp):
        assert sync_across_dp
        required.append(n)
        return SimpleNamespace(fits=True)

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
        _memory_check=lambda _: check,
        _memory_check_required=admit,
    )
    schedule = ExpertSchedule()
    aligned = schedule.align(cast(Any, rank), cast(Any, plan), cast(Any, check))
    assert [g.slot_ref.name for g in aligned.groups if g.slot_ref is not None] == [
        "a",
        "b",
        "a",
        "c",
    ]
    assert [g.request_indices for g in aligned.groups] == (
        [(0,), (1,), (2,), ()] if not index else [(), (0,), (), (1,)]
    )
    assert required[0] > 200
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
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
def test_cross_dp_expert_schedule(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "join").as_uri(),), nprocs=2)
