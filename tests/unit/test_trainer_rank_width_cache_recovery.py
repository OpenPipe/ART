"""CPU unit tests for width-search native CUDA cache recovery in forward_micro_batches."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest
import torch

from art.trainer_rank import ForwardInput, ForwardOutput, TrainerRank, _impl
from tests.unit.test_trainer_rank_validation import _runtime


def _disjoint_request(length: int, *, start: int) -> ForwardInput[Any, Any, Any, Any]:
    tokens = torch.arange(start, start + length, dtype=torch.long)
    return ForwardInput(input_tokens=tokens, target_tokens=tokens + 1)


def _make_cuda_rank(
    monkeypatch: pytest.MonkeyPatch,
    *,
    free: int,
    total: int = 1000,
    allocated: int = 100,
    reserved: int = 500,
    after_free: int | None = None,
    after_reserved: int | None = None,
    backend: str = "native",
    estimator_available: bool = False,
    cost_per_token: int = 10,
) -> tuple[TrainerRank, dict[str, Any]]:
    rank = TrainerRank(_runtime())
    rank.device = torch.device("cuda:0")
    state: dict[str, Any] = {
        "free": free,
        "total": total,
        "allocated": allocated,
        "reserved": reserved,
        "releases": 0,
        "executed_widths": [],
        "layout_modes": [],
    }

    def mem_get_info(_device: Any) -> tuple[int, int]:
        return state["free"], state["total"]

    def empty_cache() -> None:
        state["releases"] += 1
        state["free"] = (
            state["free"] + max(0, state["reserved"] - state["allocated"])
            if after_free is None
            else after_free
        )
        state["reserved"] = (
            state["allocated"] if after_reserved is None else after_reserved
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(
        torch.cuda, "memory_allocated", lambda _device: state["allocated"]
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda _device: state["reserved"]
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device=None: None)
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda _device=None: None
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device=None: 0)
    monkeypatch.setattr(_impl.dist, "is_available", lambda: False)
    monkeypatch.setattr(_impl.dist, "is_initialized", lambda: False)
    monkeypatch.delenv(_impl._TEST_HOOKS_ENV, raising=False)
    monkeypatch.delenv(_impl._TEST_MEMORY_LIMIT_ENV, raising=False)

    orig_plan_flat = rank._plan_flat_forward

    def tracked_plan_flat(*args: Any, **kwargs: Any) -> Any:
        state["layout_modes"].append(bool(kwargs.get("memory_minimal", False)))
        return orig_plan_flat(*args, **kwargs)

    monkeypatch.setattr(rank, "_plan_flat_forward", tracked_plan_flat)
    if not estimator_available:
        monkeypatch.setattr(rank, "_estimate_flat_forward", lambda *a, **k: None)

    monkeypatch.setattr(
        rank,
        "_estimate_required_memory_bytes_from_values",
        lambda *, packed_tokens, **kwargs: packed_tokens * cost_per_token,
    )
    monkeypatch.setattr(rank, "_all_ranks_have_memory_profile", lambda **kwargs: True)
    monkeypatch.setattr(
        rank, "_update_peak_memory_profile", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(rank, "_backward_work", lambda: None)
    monkeypatch.setattr(
        rank,
        "_execute_flat_plan",
        lambda plan: (
            state["executed_widths"].append(plan.request_count)
            or [
                ForwardOutput(torch.ones(1), None, None, None)
                for _ in range(plan.request_count)
            ]
        ),
    )
    return rank, state


@pytest.mark.parametrize("estimator_available", [False, True])
def test_width_search_reclaims_native_cache_to_avoid_splitting_batch(
    monkeypatch: pytest.MonkeyPatch, estimator_available: bool
) -> None:
    # Reserve is 3% of 1000 = 30. Physical free=380 -> available=350.
    # Each 10-token request requires 100 bytes: 4 requests need 400 (> 350).
    # Cached-free is reserved(600) - allocated(100) = 500 -> 350 + 500 >= 400.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=600,
        estimator_available=estimator_available,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    batches = list(rank.forward_micro_batches(requests))

    assert len(batches) == 1
    assert batches[0].stats.global_count == 4
    assert batches[0].stats.rejected_candidates == 0
    assert state["executed_widths"] == [4]
    assert state["releases"] == 1
    assert rank._recovery_state().first_consumed is True


def test_width_search_skips_recovery_when_reclaimable_cannot_cover_shortfall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Physical free=250 -> available=220. Cached-free=100 -> max possible=320.
    # 4 requests need 400 (> 320): must NOT waste recovery on width=4.
    # 3 requests need 300 (<= 320): DOES recover on width=3 and fits width=3.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=250,
        total=1000,
        allocated=100,
        reserved=200,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 3
    assert state["releases"] == 1

    # When cached-free is too small to unlock ANY wider width (max possible=250 < 300),
    # empty_cache must not be called at all.
    rank2, state2 = _make_cuda_rank(
        monkeypatch,
        free=250,
        total=1000,
        allocated=100,
        reserved=130,
    )
    selected2 = rank2._select_next_micro_batch(requests, 0)

    assert selected2.stats_global_count == 2
    assert state2["releases"] == 0


def test_width_search_recovers_at_most_once_per_wave_under_fragmentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Physical free=250 -> available=220. Cached-free=200 -> appears enough for 400,
    # but fragmentation only yields free=270 (available=240 < 300 and < 400).
    # Must attempt recovery once on width=4, NOT again on width=3, and pick width=2.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=250,
        total=1000,
        allocated=100,
        reserved=300,
        after_free=270,
        after_reserved=280,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 2
    assert state["releases"] == 1


def test_width_search_respects_shared_five_percent_recovery_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=600,
    )
    recovery_state = rank._recovery_state()
    recovery_state.first_consumed = True
    recovery_state.work = 10.0
    recovery_state.cost = 1.0
    recovery_state.high = 0.5
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    # Budget exhausted: sum(costs) >= 1.5 > 0.05 * 10.0 = 0.5 -> must decline recovery.
    selected_over_budget = rank._select_next_micro_batch(requests, 0)
    assert selected_over_budget.stats_global_count == 3
    assert state["releases"] == 0

    # Credit sufficient completed work: 0.05 * 100.0 = 5.0 >= sum(costs) -> recovers.
    rank._record_recovery_work("forward_micro_batches", 90.0)
    selected_in_budget = rank._select_next_micro_batch(requests, 0)
    assert selected_in_budget.stats_global_count == 4
    assert state["releases"] == 1


@pytest.mark.parametrize("case", ["non_native_backend", "test_cap"])
def test_width_search_skips_recovery_for_non_native_or_test_cap(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380 if case == "test_cap" else 80,
        total=1000,
        allocated=100,
        reserved=350,
        backend="cudaMallocAsync" if case == "non_native_backend" else "native",
    )
    if case == "test_cap":
        monkeypatch.setenv(_impl._TEST_HOOKS_ENV, "1")
        monkeypatch.setenv(_impl._TEST_MEMORY_LIMIT_ENV, "450")  # cap avail = 350 < 400
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 3
    assert state["releases"] == 0


def test_width_search_never_nests_inside_active_recovery_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=600,
    )
    foreign_owner = object()
    rank._recovery_state().owner = foreign_owner
    monkeypatch.setattr(
        rank,
        "_try_cache_recovery",
        lambda *a, **k: pytest.fail("must not nest inside active recovery owner"),
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 3
    assert rank._recovery_state().owner is foreign_owner
    assert state["releases"] == 0


def test_width_search_restores_cost_optimal_layout_after_cache_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=600,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 4
    assert state["releases"] == 1
    # For width=4: cost-optimal (False) failed, memory-minimal (True) failed,
    # cache recovery ran, and retry re-selected cost-optimal (False).
    assert state["layout_modes"][-3:] == [False, True, False]


def test_width_search_skips_recovery_when_rejected_only_by_profile_trust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=800,
        total=1000,
        allocated=100,
        reserved=600,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]
    # Seed a profile so profiled=True, but reject width=4 solely on trust window.
    plan = rank._plan_flat_forward(requests[:1])
    rank._memory_profiles[plan.signature] = _impl._MemoryProfile(
        bytes_per_token=1.0, packed_tokens=10
    )
    monkeypatch.setattr(
        rank,
        "_all_ranks_have_memory_profile",
        lambda *, packed_tokens, **kwargs: packed_tokens <= 20,
    )

    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 2
    assert state["releases"] == 0


@pytest.mark.parametrize(
    ("peer_can_fit", "peer_needs", "expect_release", "expected_width"),
    [
        # Peer can fit and needs reclaim while local already fits -> both enter recovery.
        (1.0, 1.0, True, 4),
        # Peer cannot fit even after reclaim -> neither rank wastes empty_cache.
        (0.0, 1.0, False, 3),
    ],
)
def test_width_search_distributed_world_agreement(
    monkeypatch: pytest.MonkeyPatch,
    peer_can_fit: float,
    peer_needs: float,
    expect_release: bool,
    expected_width: int,
) -> None:
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=600,
    )
    recovery_calls: list[bool] = []

    def fake_recovery_reduce(
        values: list[float], *, op: str, sync_across_dp: bool
    ) -> list[float]:
        assert sync_across_dp is True
        if op == "MIN" and len(values) == 3:
            return [
                min(values[0], peer_can_fit),
                min(values[1], -peer_needs),
                values[2],
            ]
        return values

    orig_try = rank._try_cache_recovery

    def tracked_try(*args: Any, **kwargs: Any) -> bool:
        recovery_calls.append(True)
        return orig_try(*args, **kwargs)

    monkeypatch.setattr(rank, "_recovery_reduce", fake_recovery_reduce)
    monkeypatch.setattr(rank, "_try_cache_recovery", tracked_try)

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]
    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == expected_width
    assert bool(recovery_calls) is expect_release
    assert state["releases"] == (1 if expect_release else 0)


def test_width_search_distributed_locally_fitting_rank_joins_peer_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Local rank already fits (available=570 >= 400) with zero cached-free memory,
    # but a remote peer fails width=4 and can fit after reclaiming its own cache.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=600,
        total=1000,
        allocated=100,
        reserved=100,
    )
    peer_recovered = [False]
    orig_check_req = rank._memory_check_required

    def peer_aware_check_req(
        required: int, *, sync_across_dp: bool = False
    ) -> _impl._MemoryCheck:
        check = orig_check_req(required, sync_across_dp=sync_across_dp)
        if required >= 400 and not peer_recovered[0]:
            return _impl._MemoryCheck(
                estimated_required_bytes=required,
                available_bytes=350,
                fits=False,
                local_required_bytes=required,
                local_available_bytes=check.local_available_bytes,
            )
        return check

    def fake_recovery_reduce(
        values: list[float], *, op: str, sync_across_dp: bool
    ) -> list[float]:
        assert sync_across_dp is True
        if op == "MIN" and len(values) == 3:
            # Peer has local_can_fit=1.0, local_needs=1.0, local_eligible=1.0.
            return [min(values[0], 1.0), min(values[1], -1.0), values[2]]
        return values

    recovery_calls: list[bool] = []

    def fake_try_recovery(*args: Any, **kwargs: Any) -> bool:
        recovery_calls.append(True)
        peer_recovered[0] = True
        return True

    monkeypatch.setattr(rank, "_memory_check_required", peer_aware_check_req)
    monkeypatch.setattr(rank, "_recovery_reduce", fake_recovery_reduce)
    monkeypatch.setattr(rank, "_try_cache_recovery", fake_try_recovery)

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]
    selected = rank._select_next_micro_batch(requests, 0)

    assert selected.stats_global_count == 4
    assert recovery_calls == [True]
    # Local rank itself did not need empty_cache.
    assert state["releases"] == 0


def test_width_search_consecutive_full_waves_reclaim_self_cached_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reproduces 27B 4x32K Step 1 -> Step 2 self-splitting: after Step 1 succeeds
    # at width=4, the native allocator retains cached-free blocks that reduce
    # physical free below width=4's warm demand. Step 2 must reclaim and stay at width=4.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=800,
        total=1000,
        allocated=100,
        reserved=100,
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    # Step 1: fits cleanly without recovery; simulate allocator caching 420 bytes.
    batches1 = list(rank.forward_micro_batches(requests))
    assert len(batches1) == 1 and batches1[0].stats.global_count == 4
    assert state["releases"] == 0
    state["free"] = 380  # available = 350 < 400
    state["reserved"] = 520  # cached-free = 420 -> 350 + 420 = 770 >= 400
    rank._record_recovery_work("forward_micro_batches", 19.0)

    # Step 2: must reclaim cached-free blocks and stay packed at width=4.
    batches2 = list(rank.forward_micro_batches(requests))
    assert len(batches2) == 1 and batches2[0].stats.global_count == 4
    assert state["releases"] == 1
