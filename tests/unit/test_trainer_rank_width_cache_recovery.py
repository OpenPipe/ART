"""CPU unit tests for width-search native CUDA cache recovery in forward_micro_batches."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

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
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)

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


def test_cp8_static_compute_uses_per_rank_rows_not_global_packed_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """27B 8xH200 (TP=1, CP=8): static_compute must scale by per-rank CP rows.

    Using global packed_tokens (262,144) on 64-layer hidden=5120 produced a
    40 GiB raw / 44 GiB safe floor that overrode the calibrated ~33 GiB
    empirical peak (~37.5 GiB safe), causing false admission failures when
    ~39 GiB was physically available.
    """
    from types import SimpleNamespace

    from art.trainer_rank._memory import fixed_slope_memory_profiles

    rank = TrainerRank(_runtime())
    rank._num_layers = 64
    rank._hidden_size = 5120
    rank._param_dtype_size = 2
    rank._recompute_granularity = "full"
    rank._moe_layers = 0
    monkeypatch.setattr(rank, "_topology_key", lambda: (1, 1, 8, 1))
    monkeypatch.setattr(rank, "_checkpoint_memory_floor", lambda *a, **k: (0, 0))

    sig = _impl._MemorySignature(
        topology=(1, 1, 8, 1),
        planner_coefficients=(1, None),
        slot_group_count=1,
        request_mix=("target:single",),
        grad_enabled=True,
        grad_modes=(True,),
    )
    gib = 1024**3
    with fixed_slope_memory_profiles():
        for tokens, peak_bytes in (
            (448, int(1.05 * gib)),
            (3584, int(1.07 * gib)),
            (262_144, int(33.07 * gib)),
        ):
            plan = SimpleNamespace(
                signature=sig,
                packed_tokens=tokens,
                active_logical_tokens=tokens,
                output_bytes=tokens * 4,
            )
            rank._update_memory_profile(
                cast(Any, plan),
                peak_bytes + tokens * 4,
                retained_bytes=None,
                caller_phase=True,
            )

        required_per_rank = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=262_144,
            output_bytes=262_144 * 4,
            signature=sig,
            logical_tokens=262_144,
            group_rows=((32_768, True),),
        )
        # Calibrated empirical demand (~34.1 GiB * 1.10 = ~37.5 GiB) must govern
        # rather than the bogus 44.0 GiB global static_compute floor.
        assert int(36.0 * gib) <= required_per_rank <= int(38.5 * gib)

        # Without group_rows (legacy/synthetic callers), keep global fallback.
        required_no_group_rows = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=262_144,
            output_bytes=262_144 * 4,
            signature=sig,
            logical_tokens=262_144,
        )
        assert required_no_group_rows >= int(43.9 * gib)

    # CP=1 keeps exact per-rank == global behavior.
    sig_cp1 = _impl._MemorySignature(
        topology=(1, 1, 1, 1),
        planner_coefficients=(1, None),
        slot_group_count=1,
        request_mix=("target:single",),
        grad_enabled=True,
        grad_modes=(True,),
    )
    required_cp1 = rank._estimate_required_memory_bytes_from_values(
        packed_tokens=32_768,
        output_bytes=32_768 * 4,
        signature=sig_cp1,
        logical_tokens=32_768,
        group_rows=((32_768, True),),
    )
    assert required_cp1 == int(
        (32_768 * 5120 * 2 * 16 + 32_768 * 4) * _impl._MEMORY_SAFETY_FACTOR
    )


def test_width_search_8rank_consecutive_steps_avoid_budget_oscillation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces 8xH200 CP=8 alternating mb=1 / mb=2 recovery budget starvation.

    On 8 ranks running synchronized 13.0s steps, a 0.30s empty_cache() pause is
    only 2.3% of wall-clock step time (well under the 5% budget). Before scope-
    normalized SUM accounting, SUM across 8 ranks charged 8x (2.40s cost + 2.40s
    high = 4.80s), starving Steps 3..5 to mb=2 and creating a permanent 1/2
    oscillation. After the fix, all consecutive steps stay stably at mb=1.
    """
    world_size = 8
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=800,
        total=1000,
        allocated=100,
        reserved=100,
    )
    clock = [10.0]

    def recovery_clock() -> float:
        clock[0] += 0.001
        return clock[0]

    orig_empty = torch.cuda.empty_cache

    def timed_empty_cache() -> None:
        clock[0] += 0.30  # Realistic ~300 ms H200 empty_cache() wall-clock pause.
        orig_empty()

    monkeypatch.setattr(torch.cuda, "empty_cache", timed_empty_cache)
    monkeypatch.setattr(rank, "_recovery_clock", recovery_clock)
    monkeypatch.setattr(
        rank, "_validate_replicated_top_level_count", lambda *a, **k: None
    )
    monkeypatch.setattr(rank, "_ensure_checkpoint_slots_for", lambda *a, **k: None)
    monkeypatch.setattr(rank, "_all_ranks_true", lambda local: bool(local))
    monkeypatch.setattr(_impl.dist, "is_available", lambda: True)
    monkeypatch.setattr(_impl.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        _impl.dist, "get_world_size", lambda group=None: world_size, raising=False
    )
    monkeypatch.setattr(rank, "_forward_memory_group", lambda: None)

    def simulated_8rank_reduce(
        values: list[float], *, op: str, sync_across_dp: bool
    ) -> list[float]:
        if op == "SUM":
            # All 8 ranks experienced the same synchronized collective pause.
            return [v * world_size for v in values]
        return list(values)

    monkeypatch.setattr(rank, "_recovery_reduce", simulated_8rank_reduce)
    monkeypatch.setattr(
        rank,
        "_memory_check_required",
        lambda required, *, sync_across_dp=False: _impl._MemoryCheck(
            estimated_required_bytes=required,
            available_bytes=rank._available_memory_bytes(),
            fits=required <= rank._available_memory_bytes(),
            local_required_bytes=required,
            local_available_bytes=rank._available_memory_bytes(),
        ),
    )

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    for step in range(6):
        batches = list(rank.forward_micro_batches(requests))
        assert len(batches) == 1, f"step {step} split into {len(batches)} microbatches"
        assert batches[0].stats.global_count == 4
        # Simulate 13.0s step work + native allocator retaining cached-free blocks.
        rank._record_recovery_work("forward_micro_batches", 13.0)
        state["free"] = 380  # available = 350 < 400
        state["reserved"] = 520  # cached-free = 420 -> 350 + 420 = 770 >= 400

    # Step 0 ran without recovery; Steps 1..5 each reclaimed once without starving.
    assert state["releases"] == 5


def test_width_search_8rank_still_refuses_genuine_over_budget_thrashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with 8-rank wall-clock normalization, genuine >5% overhead refuses."""
    world_size = 8
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=380,
        total=1000,
        allocated=100,
        reserved=520,
    )
    clock = [10.0]

    def recovery_clock() -> float:
        clock[0] += 0.001
        return clock[0]

    orig_empty = torch.cuda.empty_cache

    def slow_empty_cache() -> None:
        clock[0] += 1.0  # 1.0s recovery on 10.0s step = 10% (> 5% cap).
        orig_empty()

    monkeypatch.setattr(torch.cuda, "empty_cache", slow_empty_cache)
    monkeypatch.setattr(rank, "_recovery_clock", recovery_clock)
    monkeypatch.setattr(
        rank, "_validate_replicated_top_level_count", lambda *a, **k: None
    )
    monkeypatch.setattr(rank, "_ensure_checkpoint_slots_for", lambda *a, **k: None)
    monkeypatch.setattr(rank, "_all_ranks_true", lambda local: bool(local))
    monkeypatch.setattr(_impl.dist, "is_available", lambda: True)
    monkeypatch.setattr(_impl.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        _impl.dist, "get_world_size", lambda group=None: world_size, raising=False
    )
    monkeypatch.setattr(rank, "_forward_memory_group", lambda: None)
    monkeypatch.setattr(
        rank,
        "_recovery_reduce",
        lambda values, *, op, sync_across_dp: (
            [v * world_size for v in values] if op == "SUM" else list(values)
        ),
    )
    monkeypatch.setattr(
        rank,
        "_memory_check_required",
        lambda required, *, sync_across_dp=False: _impl._MemoryCheck(
            estimated_required_bytes=required,
            available_bytes=rank._available_memory_bytes(),
            fits=required <= rank._available_memory_bytes(),
            local_required_bytes=required,
            local_available_bytes=rank._available_memory_bytes(),
        ),
    )

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    # First recovery uses the free initial trial.
    batches1 = list(rank.forward_micro_batches(requests))
    assert len(batches1) == 1 and batches1[0].stats.global_count == 4
    assert state["releases"] == 1

    # 10.0s work earns 0.5s budget, far below 1.0s cost + 1.0s high = 2.0s.
    rank._record_recovery_work("forward_micro_batches", 10.0)
    state["free"] = 380
    state["reserved"] = 520

    # Must refuse repeat recovery and safely split instead of thrashing.
    batches2 = list(rank.forward_micro_batches(requests))
    assert len(batches2) == 2
    assert [b.stats.global_count for b in batches2] == [3, 1]
    assert state["releases"] == 1


def test_recovery_budget_preserves_disjoint_dp_local_costs_under_mixed_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DP=2, CP=4 (world=8, local=4): WORLD episodes normalize by 8 while
    disjoint DP-local episodes normalize by 4 so WORLD SUM never undercounts."""
    world_group = object()
    dp0_group = object()
    dp1_group = object()

    def make_rank(local_group: object) -> TrainerRank:
        r, _ = _make_cuda_rank(
            monkeypatch, free=380, total=1000, allocated=100, reserved=520
        )
        r._forward_replica_group = cast(Any, world_group)
        monkeypatch.setattr(r, "_forward_memory_group", lambda: local_group)
        return r

    r_dp0 = make_rank(dp0_group)
    r_dp1 = make_rank(dp1_group)

    monkeypatch.setattr(_impl.dist, "is_available", lambda: True)
    monkeypatch.setattr(_impl.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        _impl.dist,
        "get_world_size",
        lambda group=None: 4 if group in (dp0_group, dp1_group) else 8,
        raising=False,
    )

    # Record a 0.30s WORLD episode on both DP replicas (4 ranks each), plus
    # disjoint TPxCP-local episodes: 0.20s on DP0 and 0.25s on DP1.
    for r, local_dur in ((r_dp0, 0.20), (r_dp1, 0.25)):
        ticks = iter((1.0, 1.30, 2.0, 2.0 + local_dur))
        monkeypatch.setattr(r, "_recovery_clock", lambda ticks=ticks: next(ticks))
        with r._cache_recovery_episode(sync_across_dp=True):
            pass
        with r._cache_recovery_episode(sync_across_dp=False):
            pass

    observed: dict[str, list[float]] = {}

    def capture_sum(name: str, r: TrainerRank, sync_across_dp: bool) -> list[float]:
        ticks = iter((10.0, 10.0))
        monkeypatch.setattr(r, "_recovery_clock", lambda: next(ticks))

        def fake_reduce(
            values: list[float], *, op: str, sync_across_dp: bool
        ) -> list[float]:
            if op == "SUM":
                observed[name] = list(values)
            return list(values)

        monkeypatch.setattr(r, "_recovery_reduce", fake_reduce)
        owner = object()
        r._recovery_state().owner = owner
        try:
            r._try_cache_recovery(
                _impl._MemoryCheck(400, 350, False),
                sync_across_dp=sync_across_dp,
                owner=owner,
                started=10.0,
            )
        finally:
            r._recovery_state().owner = None
        return observed[name]

    dp0_world = capture_sum("dp0_world", r_dp0, sync_across_dp=True)
    dp1_world = capture_sum("dp1_world", r_dp1, sync_across_dp=True)
    # WORLD SUM over 4 DP0 ranks + 4 DP1 ranks = 0.30 (world) + 0.20 (DP0) + 0.25 (DP1) = 0.75.
    world_sum_cost = 4 * dp0_world[0] + 4 * dp1_world[0]
    world_sum_high = 4 * dp0_world[1] + 4 * dp1_world[1]
    assert world_sum_cost == pytest.approx(0.75, rel=1e-6)
    assert world_sum_high >= 0.30 - 1e-9

    # TPxCP-local SUM on DP0 (4 ranks) = 0.30 (world) + 0.20 (DP0) = 0.50, high = 0.30.
    dp0_local = capture_sum("dp0_local", r_dp0, sync_across_dp=False)
    assert 4 * dp0_local[0] == pytest.approx(0.50, rel=1e-6)
    assert 4 * dp0_local[1] == pytest.approx(0.30, rel=1e-6)


def test_width_search_genuinely_tight_memory_splits_safely_without_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When physical memory + reclaimable cache still cannot fit width=4,
    width search reclaims once for width=2 and splits safely (2 + 2)."""
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=180,  # available = 150
        total=1000,
        allocated=100,
        reserved=200,  # cached-free = 100 -> max usable after reclaim = 250 (< 300, < 400)
    )
    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]

    batches = list(rank.forward_micro_batches(requests))
    assert [b.stats.global_count for b in batches] == [2, 2]
    assert state["releases"] == 1


def test_min_width_failure_reclaims_for_target_width_so_peers_flush_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When min_width fails on a peer while this rank sits just above min_width
    with large idle cache, reclaiming at target_width (400) rather than
    min_width (100) makes this rank flush its cache too so width=4 fits in 1
    recovery instead of splitting into [1, 3] with 2 recoveries."""
    # Reserve = 30. Local free = 140 -> available = 110 (>= min_width req 100,
    # < full width=4 req 400). Cached-free = reserved(700) - allocated(100) = 600.
    # Peer has free = 100 -> available = 70 (< min_width req 100), cached-free = 600.
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=140,
        total=1000,
        allocated=100,
        reserved=700,
    )
    peer_avail = [70]
    orig_check_req = rank._memory_check_required

    def peer_check_req(
        required: int, *, sync_across_dp: bool = False
    ) -> _impl._MemoryCheck:
        local = orig_check_req(required, sync_across_dp=sync_across_dp)
        reduced_avail = min(local.available_bytes, peer_avail[0])
        return _impl._MemoryCheck(
            estimated_required_bytes=required,
            available_bytes=reduced_avail,
            fits=required <= reduced_avail,
            local_required_bytes=required,
            local_available_bytes=local.local_available_bytes,
        )

    orig_try = rank._try_cache_recovery

    def peer_try(check: Any, *args: Any, **kwargs: Any) -> bool:
        ok = orig_try(check, *args, **kwargs)
        if ok and check is not None and check.estimated_required_bytes > peer_avail[0]:
            peer_avail[0] = 670
        return ok

    monkeypatch.setattr(rank, "_memory_check_required", peer_check_req)
    monkeypatch.setattr(rank, "_try_cache_recovery", peer_try)

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]
    batches = list(rank.forward_micro_batches(requests))
    assert len(batches) == 1
    assert batches[0].stats.global_count == 4
    # Local rank itself flushed because recovery ran with target_width's demand (400),
    # not min_width's tiny demand (100).
    assert state["releases"] == 1


def test_doubling_probe_failure_reclaims_for_full_wave_so_peers_flush_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When doubling probe width=2 fails on a peer while this rank sits above
    width=2 (200) but below full wave width=4 (400) with idle cache, reclaiming
    at full wave demand (400) flushes this rank too so width=4 fits in 1 pass."""
    # Reserve = 30. Local free = 280 -> available = 250 (>= width=2 req 200,
    # < width=4 req 400), cached-free = reserved(700) - allocated(100) = 600.
    # Peer has available = 150 (>= min_width=1 req 100, < width=2 req 200).
    rank, state = _make_cuda_rank(
        monkeypatch,
        free=280,
        total=1000,
        allocated=100,
        reserved=700,
    )
    peer_avail = [150]
    orig_check_req = rank._memory_check_required

    def peer_check_req(
        required: int, *, sync_across_dp: bool = False
    ) -> _impl._MemoryCheck:
        local = orig_check_req(required, sync_across_dp=sync_across_dp)
        reduced_avail = min(local.available_bytes, peer_avail[0])
        return _impl._MemoryCheck(
            estimated_required_bytes=required,
            available_bytes=reduced_avail,
            fits=required <= reduced_avail,
            local_required_bytes=required,
            local_available_bytes=local.local_available_bytes,
        )

    orig_try = rank._try_cache_recovery

    def peer_try(check: Any, *args: Any, **kwargs: Any) -> bool:
        ok = orig_try(check, *args, **kwargs)
        if ok and check is not None and check.estimated_required_bytes > peer_avail[0]:
            peer_avail[0] = 750
        return ok

    monkeypatch.setattr(rank, "_memory_check_required", peer_check_req)
    monkeypatch.setattr(
        rank,
        "_recovery_reduce",
        lambda values, *, op, sync_across_dp: (
            [min(values[0], 1.0), min(values[1], -1.0), values[2]]
            if op == "MIN" and len(values) == 3
            else list(values)
        ),
    )
    monkeypatch.setattr(rank, "_try_cache_recovery", peer_try)

    requests = [_disjoint_request(10, start=i * 100) for i in range(4)]
    batches = list(rank.forward_micro_batches(requests))
    assert len(batches) == 1
    assert batches[0].stats.global_count == 4
    assert state["releases"] == 1


def _gloo_multi_rank_worker(index: int, world_size: int, directory: str) -> None:
    from datetime import timedelta
    from types import SimpleNamespace
    import unittest.mock as mock

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=index,
        world_size=world_size,
        init_method=f"file://{directory}/rdzv",
        timeout=timedelta(seconds=10),
    )
    try:
        rank = object.__new__(TrainerRank)
        rank.device = torch.device("cuda:0")
        rank._forward_replica_group = None
        rank._forward_memory_group = staticmethod(lambda: None)
        rank._forward_collective_device = lambda: torch.device("cpu")
        rank._backward_work = lambda: None

        mem = {"free": 380, "total": 1000, "allocated": 100, "reserved": 520}
        clock = [10.0]
        releases = [0]
        pause_s = [0.30]

        def fake_clock() -> float:
            clock[0] += 0.001
            return clock[0]

        def fake_empty_cache() -> None:
            releases[0] += 1
            clock[0] += pause_s[0]
            mem["free"] = 800
            mem["reserved"] = 100

        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            get_allocator_backend=lambda: "native",
            mem_get_info=lambda _dev: (mem["free"], mem["total"]),
            memory_allocated=lambda _dev: mem["allocated"],
            memory_reserved=lambda _dev: mem["reserved"],
            empty_cache=fake_empty_cache,
            device=lambda _dev: nullcontext(),
        )
        rank._recovery_clock = fake_clock

        outcomes: list[bool] = []
        with mock.patch.object(_impl.torch, "cuda", fake_cuda):
            check = _impl._MemoryCheck(
                estimated_required_bytes=400,
                available_bytes=350,
                fits=False,
                local_required_bytes=400,
                local_available_bytes=350,
            )
            # 5 consecutive steps with 13.0s work and 0.30s synchronized recovery
            # (2.3% wall-clock overhead < 5% cap): all 5 must succeed across all ranks.
            for _ in range(5):
                rank._record_recovery_work("forward_micro_batches", 13.0)
                mem["free"] = 380
                mem["reserved"] = 520
                with rank._cache_recovery_episode(sync_across_dp=True) as (
                    owner,
                    started,
                ):
                    ok = rank._try_cache_recovery(
                        check, sync_across_dp=True, owner=owner, started=started
                    )
                outcomes.append(ok)

            # Inject a genuinely expensive 5.0s episode (> 5% of total 65s work = 3.25s)
            # so the next repeat attempt must be refused across every rank.
            pause_s[0] = 5.0
            mem["free"] = 380
            mem["reserved"] = 520
            with rank._cache_recovery_episode(sync_across_dp=True) as (owner, started):
                ok_big = rank._try_cache_recovery(
                    check, sync_across_dp=True, owner=owner, started=started
                )
            outcomes.append(ok_big)
            mem["free"] = 380
            mem["reserved"] = 520
            with rank._cache_recovery_episode(sync_across_dp=True) as (owner, started):
                ok_over = rank._try_cache_recovery(
                    check, sync_across_dp=True, owner=owner, started=started
                )
            outcomes.append(ok_over)

        dist.barrier()
        Path(directory, f"rank-{index}.json").write_text(
            json.dumps({"outcomes": outcomes, "releases": releases[0]})
        )
    finally:
        dist.destroy_process_group()


def test_real_gloo_4rank_recovery_budget_tracks_wall_clock_without_overcharge(
    tmp_path: Path,
) -> None:
    """Real 4-process Gloo collective test exercising dist.all_reduce(SUM) and
    dist.get_world_size() with zero mocks on torch.distributed."""
    world_size = 4
    src_dir = Path(__file__).resolve().parents[2] / "src"
    repo_root = Path(__file__).resolve().parents[2]
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{src_dir}:{repo_root}:{prev_pp}" if prev_pp else f"{src_dir}:{repo_root}"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"}
    } | {
        "PYTHONPATH": pp,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    children: list[subprocess.Popen[Any]] = []
    logs = []
    try:
        for idx in range(world_size):
            log = (tmp_path / f"rank-{idx}.log").open("w")
            logs.append(log)
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "gloo-worker",
                        str(idx),
                        str(world_size),
                        str(tmp_path),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        for idx, child in enumerate(children):
            assert child.wait(timeout=30) == 0, (
                tmp_path / f"rank-{idx}.log"
            ).read_text()
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)
        for log in logs:
            log.close()

    rows = [
        json.loads((tmp_path / f"rank-{idx}.json").read_text())
        for idx in range(world_size)
    ]
    for row in rows:
        assert row["outcomes"] == [True, True, True, True, True, True, False]
        assert row["releases"] == 6


if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "gloo-worker":
    _gloo_multi_rank_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
