"""CPU admission contracts for bounded multi-column targets and no_grad packed pricing."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from test_trainer_rank_active_memory import _rank
from test_trainer_rank_fixed_slope import signature as v2_signature
from test_trainer_rank_unanchored_floor import observe
import torch

from art.trainer_rank import (
    ForwardInput,
    ForwardOutput,
    Unset,
    _impl,
)
from art.trainer_rank import (
    _memory as m,
)
from art.trainer_rank import (
    _planner_misses as reports,
)


def _grpo_requests(
    *,
    n_seqs: int,
    prefix_len: int,
    comp_len: int,
    target_cols: int | None = None,
    no_grad: bool = False,
    logits: bool = False,
    hidden_states: bool = False,
    top_k: int | None = None,
) -> list[ForwardInput]:
    prefix = torch.arange(1, prefix_len + 1, dtype=torch.long)
    requests: list[ForwardInput] = []
    for i in range(n_seqs):
        comp = torch.arange(
            100_000 + i * (comp_len + 10),
            100_000 + i * (comp_len + 10) + comp_len,
            dtype=torch.long,
        )
        tokens = torch.cat([prefix, comp])
        if (
            logits
            or (hidden_states and target_cols is None)
            or (top_k is not None and target_cols is None)
        ):
            targets = None
        elif target_cols is None:
            targets = tokens.clone()
        else:
            targets = tokens.unsqueeze(-1).repeat(1, target_cols)
        requests.append(
            ForwardInput(
                input_tokens=tokens,
                target_tokens=targets,
                logits=logits,
                hidden_states=hidden_states,
                top_k=top_k,
                no_grad=no_grad,
            )
        )
    return requests


@pytest.mark.parametrize(
    ("mix_key", "expected"),
    [
        ("inactive", 0),
        ("target:single", 1),
        ("target:(1,)", 1),
        ("target:(2,)", 2),
        ("target:(9,)", 9),
        ("target:(16,)", 16),
        ("target:(17,)", None),
        ("target:(0,)", None),
        ("target:(-1,)", None),
        ("target:(09,)", None),
        ("target:(2, 3)", None),
        ("target:(9,)+hidden", None),
        ("target:(9,)+logits", None),
        ("target:single+topk:5", None),
        ("hidden", None),
        ("logits", None),
    ],
)
def test_packed_priced_target_columns_parser(mix_key: str, expected: int | None):
    assert _impl._packed_priced_target_columns(mix_key) == expected


@pytest.mark.parametrize("cols", [1, 2, 9, 16])
def test_bounded_multi_column_targets_are_packed_priced_and_scale_per_row(cols: int):
    rank = _rank()
    reqs = _grpo_requests(n_seqs=4, prefix_len=128, comp_len=32, target_cols=cols)
    plan = rank._plan_flat_forward(reqs, memory_minimal=True)
    assert plan.signature.request_mix == (f"target:({cols},)",)
    assert _impl._packed_priced(plan.signature, rank._one_layer_recompute())

    rank._memory_profiles[plan.signature] = _impl._MemoryProfile(
        bytes_per_token=200_000,
        packed_tokens=40_000,
        logical_per_packed=1.0,
        retained_compute_bytes_per_token=50_000,
    )
    expected_row_bytes = (
        _impl._PACKED_PRICED_LOGICAL_ROW_BYTES
        + (cols - 1) * _impl._PACKED_PRICED_TARGET_COLUMN_ROW_BYTES
    )
    assert _impl._packed_priced_logical_row_bytes(plan.signature) == expected_row_bytes

    packed = 31_744
    logical = 262_144
    est = rank._estimate_required_memory_bytes_from_values(
        packed_tokens=packed,
        logical_tokens=logical,
        output_bytes=0,
        signature=plan.signature,
    )
    # 262,144 / 1.0 / 8 = 32,768 > 31,744
    expected_tokens = max(packed, logical / 1.0 / _impl._MEMORY_PROFILE_TRUST_GROWTH)
    assert est == int((200_000 * expected_tokens + expected_row_bytes * logical) * 1.1)

    # Retained memory also scales per logical row for K columns inside the trust window.
    retained = rank._retained_memory_bytes(
        plan.signature,
        packed_tokens=40_000,
        logical_tokens=logical,
        output_bytes=0,
        required=1 << 50,
    )
    assert retained == int((50_000 * 40_000 + expected_row_bytes * logical) * 1.1)


@pytest.mark.parametrize("cols", [17, 32])
def test_wide_multi_column_targets_stay_conservative(cols: int):
    rank = _rank()
    for no_grad in (False, True):
        reqs = _grpo_requests(
            n_seqs=4, prefix_len=128, comp_len=32, target_cols=cols, no_grad=no_grad
        )
        plan = rank._plan_flat_forward(reqs, memory_minimal=True)
        assert plan.signature.request_mix == (f"target:({cols},)",)
        assert not _impl._packed_priced(plan.signature, rank._one_layer_recompute())
        assert not _impl._no_grad_packed_priced(plan.signature)
        rank._memory_profiles[plan.signature] = _impl._MemoryProfile(
            bytes_per_token=200_000,
            packed_tokens=1024,
            logical_per_packed=1.0,
        )
        est = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=31_744,
            logical_tokens=262_144,
            output_bytes=0,
            signature=plan.signature,
        )
        # No trust-growth compression: prices all 262,144 logical rows.
        assert est == int(200_000 * 262_144 * 1.1)


def test_short_multi_column_target_requests_keep_logical_pricing():
    rank = _rank()
    for length, expected_short in ((63, True), (64, False), (65, False)):
        req = ForwardInput(
            input_tokens=torch.arange(length),
            target_tokens=torch.zeros(length, 9, dtype=torch.long),
        )
        assert _impl._short_request(req) is expected_short
        plan = rank._plan_flat_forward([req])
        assert plan.signature.short_requests is expected_short
        assert _impl._packed_priced(plan.signature, rank._one_layer_recompute()) is (
            not expected_short
        )


def test_bounded_target_packed_pricing_is_monotone_across_packed_and_logical():
    rank = _rank()
    sig = replace(
        v2_signature((0, "forward_backward", 8)),
        topology=(1, 1, 2, 1),
        request_mix=("target:(9,)",),
    )
    rank._memory_profiles[sig] = _impl._MemoryProfile(
        bytes_per_token=100_000,
        packed_tokens=1024,
        logical_per_packed=1.0,
        retained_compute_bytes_per_token=50_000,
    )
    for rate in (1, 10_240, 100_000):
        rank._memory_profiles[sig] = replace(
            rank._memory_profiles[sig],
            bytes_per_token=rate,
            retained_compute_bytes_per_token=rate,
        )
        packed_sweep = [
            rank._subforward_cost(
                packed_tokens=p,
                logical_tokens=16_384,
                output_bytes=0,
                signature=sig,
            )
            for p in (256, 1024, 2047, 2048, 2049, 8192, 16_384)
        ]
        assert all(
            a.required <= b.required for a, b in zip(packed_sweep, packed_sweep[1:])
        )
        logical_sweep = [
            rank._subforward_cost(
                packed_tokens=2048,
                logical_tokens=logical,
                output_bytes=0,
                signature=sig,
            )
            for logical in (2048, 8192, 16_384, 32_768, 65_536)
        ]
        assert all(
            a.required <= b.required for a, b in zip(logical_sweep, logical_sweep[1:])
        )


def test_target_single_v2_anchor_prices_first_target9_batch_in_mb1_and_learns(
    monkeypatch,
):
    rank = _rank()
    monkeypatch.setattr(rank, "_dp_rank_and_size", lambda: (0, 1))
    monkeypatch.setattr(rank, "_topology_key", lambda: (1, 1, 2, 1))
    monkeypatch.setattr(rank, "_available_memory_bytes", lambda: 90 * 2**30)
    monkeypatch.setattr(
        rank,
        "_plan_group_rows",
        lambda plan: tuple((plan.packed_tokens, g.grad_enabled) for g in plan.groups),
    )
    monkeypatch.setattr(rank, "_plan_head_workspace_bytes", lambda plan: 0)
    monkeypatch.setattr(rank, "_plan_retained_tokens", lambda plan: plan.packed_tokens)
    monkeypatch.setattr(rank, "_plan_hybridep_growth_bytes", lambda plan: 0)

    # Anchor target:single with a realistic Stark v2 ladder (512 + 32768 tokens).
    # The 512-token point has a ~6.9x steeper per-token ratio due to fixed CUDA
    # workspace; borrowed rate must use the anchored 32K slope + fixed term.
    single_req = ForwardInput(
        input_tokens=torch.arange(1024), target_tokens=torch.arange(1024)
    )
    single_sig = rank._plan_flat_forward([single_req]).signature
    assert single_sig.request_mix == ("target:single",)

    with m.fixed_slope_memory_profiles():
        observe(rank, single_sig, 512, 1_324_231_168)
        observe(rank, single_sig, 32_768, 12_287_547_904)
        single_prof = rank._memory_profiles[single_sig]
        assert not m._unanchored(single_prof)

        sr_reqs = _grpo_requests(
            n_seqs=16, prefix_len=15_360, comp_len=1_024, target_cols=9
        )
        sr_plan = rank._plan_flat_forward(sr_reqs, memory_minimal=True)
        assert sr_plan.signature.request_mix == ("target:(9,)",)
        assert sr_plan.packed_tokens == 31_744
        assert sr_plan.logical_tokens == 262_144
        assert sr_plan.signature not in rank._memory_profiles

        # First batch borrows anchored target:single slope (NOT 512-tok rate and
        # NOT _MEMORY_DEFERRED_BYTES) and compresses logical/packed with 8x trust.
        ref = m._rate_reference(rank, sr_plan.signature, None, packed_tokens=32_768)
        assert ref is not None and ref.source == "model_anchor"
        assert ref.rate == (12_287_547_904, 32_768)

        check = rank._memory_check(sr_plan)
        assert check.estimated_required_bytes < m._MEMORY_DEFERRED_BYTES
        assert check.estimated_required_bytes < 40 * 2**30
        assert check.fits

        # Trusted via anchored target:single so width search runs mb=1 immediately.
        assert rank._all_ranks_have_memory_profile(
            packed_tokens=sr_plan.packed_tokens, signature=sr_plan.signature
        )

        # Execute full forward_micro_batches: mb=1, R=8.26x, and learns its own
        # anchored target:(9,) profile on Run 1.
        executed: list[_impl._FlatForwardPlan] = []
        peak_state = {"peak": 0}
        monkeypatch.setattr(
            torch.cuda, "max_memory_allocated", lambda *_: peak_state["peak"]
        )

        def fake_run(plan, **kwargs):
            executed.append(plan)
            rank._peak_resets += 1
            peak_state["peak"] = plan.output_bytes + 11 * 2**30
            rank._update_peak_memory_profile(plan, 0, retained_after=plan.output_bytes)
            return [
                ForwardOutput(None, None, None, None) for _ in range(plan.request_count)
            ], 0

        monkeypatch.setattr(rank, "_run_flat_plan_with_memory_tracking", fake_run)
        batches = list(rank.forward_micro_batches(sr_reqs))
        assert len(batches) == 1
        assert batches[0].stats.packed_tokens == 31_744
        assert batches[0].stats.logical_tokens == 262_144
        assert not batches[0].stats.cold_start

        # target:(9,) learned its own anchored v2 profile with R=8.258!
        sr_prof = rank._memory_profiles[sr_plan.signature]
        assert not m._unanchored(sr_prof)
        assert sr_prof.compute_slope == (11 * 2**30, 31_744)
        assert sr_prof.logical_per_packed == pytest.approx(262_144 / 31_744)

        # Second batch uses its own learned profile (no cold 1.75x multiplier).
        check2 = rank._memory_check(sr_plan)
        assert check2.estimated_required_bytes < check.estimated_required_bytes
        assert check2.estimated_required_bytes >= 11 * 2**30


def test_target_single_cp1_calibration_root_fallback_and_expiry():
    rank = _rank()
    base = replace(
        v2_signature((0, "forward_backward", 8)),
        topology=(1, 1, 1, 1),
        request_mix=("target:single",),
    )
    root = m._ScopedMemorySignature(**vars(base), bounded_caller_peak=True)
    target9 = replace(base, request_mix=("target:(9,)",))
    target17 = replace(base, request_mix=("target:(17,)",))

    with m.fixed_slope_memory_profiles():
        observe(rank, root, 32_768, 12 * 2**30)
        # Within root extent (32768): target:(9,) borrows calibration_root.
        ref = m._rate_reference(rank, target9, None, packed_tokens=32_768)
        assert ref is not None and ref.source == "calibration_root"
        est_ok = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=31_744,
            logical_tokens=262_144,
            output_bytes=0,
            signature=target9,
        )
        assert 12 * 2**30 < est_ok < 40 * 2**30
        assert rank._all_ranks_have_memory_profile(
            packed_tokens=31_744, signature=target9
        )

        # Beyond root extent (32769): root expires and defers monotonically.
        assert m._rate_reference(rank, target9, None, packed_tokens=32_769) is None
        est_over = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=32_769,
            logical_tokens=32_769,
            output_bytes=0,
            signature=target9,
        )
        assert est_over >= m._MEMORY_DEFERRED_BYTES

        # Wide target:(17,) never borrows the target:single calibration root.
        assert m._rate_reference(rank, target17, None, packed_tokens=8192) is None
        assert not rank._all_ranks_have_memory_profile(
            packed_tokens=8192, signature=target17
        )


@pytest.mark.parametrize(
    "mismatch",
    ["slot_shapes", "topology", "grad_modes", "caller_plans", "recompute"],
)
def test_target_single_fallback_respects_compatibility_guards(mismatch: str):
    rank = _rank()
    single = replace(
        v2_signature((0, "forward_backward", 32)),
        topology=(1, 1, 2, 1),
        request_mix=("target:single",),
    )
    target9 = replace(single, request_mix=("target:(9,)",))
    source = single
    if mismatch == "slot_shapes":
        source = replace(
            v2_signature((0, "forward_backward", 8)),
            topology=(1, 1, 2, 1),
            request_mix=("target:single",),
        )
    elif mismatch == "topology":
        source = replace(single, topology=(1, 1, 4, 1))
    elif mismatch == "grad_modes":
        source = replace(single, grad_enabled=False, grad_modes=(False,))

    with m.fixed_slope_memory_profiles():
        if mismatch == "caller_plans":
            plan = SimpleNamespace(
                signature=source,
                packed_tokens=32_768,
                active_logical_tokens=32_768,
                output_bytes=0,
            )
            m._update_memory_profile(
                rank,
                cast(Any, plan),
                12 * 2**30,
                retained_bytes=None,
                caller_phase=False,
            )
        else:
            observe(rank, source, 32_768, 12 * 2**30)
        if mismatch == "recompute":
            rank._recompute_granularity = "selective"
            assert not rank._one_layer_recompute()
            assert not rank._all_ranks_have_memory_profile(
                packed_tokens=31_744, signature=target9
            )
            # Selective recompute does not packed-price target:(9,), so logical
            # ratio 8.26x stays un-compressed (prices all 262,144 rows).
            est = rank._estimate_required_memory_bytes_from_values(
                packed_tokens=31_744,
                logical_tokens=262_144,
                output_bytes=0,
                signature=target9,
            )
            assert est > 100 * 2**30
            return

        assert m._rate_reference(rank, target9, None, packed_tokens=31_744) is None
        assert not rank._all_ranks_have_memory_profile(
            packed_tokens=31_744, signature=target9
        )
        est = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=31_744,
            logical_tokens=262_144,
            output_bytes=0,
            signature=target9,
        )
        assert est >= m._MEMORY_DEFERRED_BYTES


@pytest.mark.parametrize("compression", [8, 12, 16])
@pytest.mark.parametrize(
    "mix",
    [
        ("target:single",),
        ("target:(9,)",),
        ("hidden",),
        ("hidden+routes",),
        ("topk:8",),
        ("target:single+topk:8",),
    ],
)
def test_forward_only_high_compression_uses_packed_tokens(
    compression: int, mix: tuple[str, ...]
):
    rank = _rank()
    sig = _impl._MemorySignature(
        topology=(1, 1, 2, 1),
        planner_coefficients=(rank._coefficient_version, rank._coefficient_table),
        slot_group_count=1,
        request_mix=mix,
        grad_enabled=False,
        grad_modes=(False,),
    )
    assert _impl._no_grad_packed_priced(sig)

    with m.fixed_slope_memory_profiles():
        observe(rank, sig, 8_192, 1_131_519_488)
        packed = 65_536
        logical = packed * compression
        # Anchored at logical_per_packed=1.0: 8x-16x compression must NOT inflate
        # profiled_tokens back up to logical_tokens.
        est_shared = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=packed,
            logical_tokens=logical,
            output_bytes=0,
            signature=sig,
        )
        est_unshared = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=packed,
            logical_tokens=packed,
            output_bytes=0,
            signature=sig,
        )
        assert est_shared == est_unshared
        assert est_shared < 20 * 2**30

        # Beyond 16x from an R=1.0 anchor, gracefully clamps at logical / 16.
        est_64x = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=packed,
            logical_tokens=packed * 64,
            output_bytes=0,
            signature=sig,
        )
        assert est_64x > est_shared * 3


@pytest.mark.parametrize(
    "mix",
    [
        ("logits",),
        ("target:single+logits",),
        ("hidden+logits",),
        ("target:(17,)",),
        ("target:(9,)+logits",),
    ],
)
def test_forward_only_logits_and_wide_targets_stay_conservative(mix: tuple[str, ...]):
    rank = _rank()
    sig = _impl._MemorySignature(
        topology=(1, 1, 2, 1),
        planner_coefficients=(rank._coefficient_version, rank._coefficient_table),
        slot_group_count=1,
        request_mix=mix,
        grad_enabled=False,
        grad_modes=(False,),
    )
    assert not _impl._no_grad_packed_priced(sig)
    with m.fixed_slope_memory_profiles():
        observe(rank, sig, 8_192, 1_000_000_000)
        est_1x = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=16_384,
            logical_tokens=16_384,
            output_bytes=0,
            signature=sig,
        )
        est_16x = rank._estimate_required_memory_bytes_from_values(
            packed_tokens=16_384,
            logical_tokens=16_384 * 16,
            output_bytes=0,
            signature=sig,
        )
        # Conservative: inflates 16x when anchored at R=1.0.
        assert est_16x >= est_1x * 15


def test_forward_only_64x16k_admits_in_mb1_after_anchor(monkeypatch):
    rank = _rank()
    monkeypatch.setattr(rank, "_dp_rank_and_size", lambda: (0, 1))
    monkeypatch.setattr(rank, "_topology_key", lambda: (1, 1, 2, 1))
    monkeypatch.setattr(rank, "_available_memory_bytes", lambda: 90 * 2**30)
    monkeypatch.setattr(
        rank,
        "_plan_group_rows",
        lambda plan: tuple((plan.packed_tokens, g.grad_enabled) for g in plan.groups),
    )
    monkeypatch.setattr(rank, "_plan_head_workspace_bytes", lambda plan: 0)
    monkeypatch.setattr(rank, "_plan_retained_tokens", lambda plan: plan.packed_tokens)
    monkeypatch.setattr(rank, "_plan_hybridep_growth_bytes", lambda plan: 0)

    reqs = _grpo_requests(
        n_seqs=64, prefix_len=15_360, comp_len=1_024, target_cols=None, no_grad=True
    )
    single_sig = rank._plan_flat_forward(reqs[:1]).signature

    with m.fixed_slope_memory_profiles():
        # Anchor no_grad target:single at 16K (trust extent 16K * 8 = 131K >= 80,896).
        observe(rank, single_sig, 512, 385_913_344)
        observe(rank, single_sig, 16_384, 2_263_038_976)

        monkeypatch.setattr(
            rank,
            "_run_flat_plan_with_memory_tracking",
            lambda plan, **_: (
                [
                    ForwardOutput(None, None, None, None)
                    for _ in range(plan.request_count)
                ],
                0,
            ),
        )
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 10 * 2**30)

        batches = list(rank.forward_micro_batches(reqs, no_grad=True))
        assert len(batches) == 1
        assert batches[0].stats.logical_tokens == 64 * 16_384
        assert batches[0].stats.packed_tokens == 15_360 + 64 * 1_024
        assert batches[0].stats.estimated_required_bytes < 30 * 2**30

        # Also verify no_grad target:(9,) 64x16K borrows and runs in mb=1!
        sr_reqs = _grpo_requests(
            n_seqs=64, prefix_len=15_360, comp_len=1_024, target_cols=9, no_grad=True
        )
        sr_batches = list(rank.forward_micro_batches(sr_reqs, no_grad=True))
        assert len(sr_batches) == 1
        assert sr_batches[0].stats.logical_tokens == 64 * 16_384
        assert sr_batches[0].stats.packed_tokens == 15_360 + 64 * 1_024


def test_short_no_grad_requests_keep_logical_extrapolation():
    rank = _rank()
    short_req = ForwardInput(
        input_tokens=torch.arange(32),
        hidden_states=True,
        no_grad=True,
    )
    assert _impl._short_request(short_req, no_grad=True)
    plan = rank._plan_flat_forward([short_req])
    assert plan.signature.short_requests
    assert not _impl._no_grad_packed_priced(plan.signature)


def test_no_grad_split_lower_bound_matches_retained_ratio_trust():
    rank = _rank()
    reqs = _grpo_requests(
        n_seqs=16, prefix_len=200, comp_len=0, target_cols=None, no_grad=True
    )
    # 16 identical 200-token sequences: packed=200, logical=3200 (R=16x).
    minimal = rank._plan_flat_forward(reqs, memory_minimal=True)
    assert (minimal.packed_tokens, minimal.logical_tokens) == (200, 3200)
    rank._memory_profiles[minimal.signature] = _impl._MemoryProfile(
        bytes_per_token=100_000,
        packed_tokens=200,
        logical_per_packed=1.0,
        retained_compute_bytes_per_token=10_000,
    )
    exact = rank._plan_cost(minimal)
    lower = rank._split_chunk_lower_cost(
        reqs, [r.input_tokens for r in reqs], checkpoint=Unset
    )
    assert lower.required <= exact.required
    assert lower.retained <= exact.retained
    # R=16x is within the 16x no_grad trust limit, so retained is discounted.
    assert exact.retained < exact.required


def test_target_single_to_target9_borrowed_report_replays(tmp_path):
    from test_grouped_planner_replay import emitted

    rank = _rank()
    rank._planner_reporter = reports.Reporter(0, spool_dir=tmp_path)
    single_req = ForwardInput(
        input_tokens=torch.arange(128), target_tokens=torch.arange(128)
    )
    single_sig = rank._plan_flat_forward([single_req]).signature
    sr_reqs = _grpo_requests(n_seqs=4, prefix_len=96, comp_len=32, target_cols=9)
    sr_plan = rank._plan_flat_forward(sr_reqs, memory_minimal=True)
    with m.fixed_slope_memory_profiles():
        observe(rank, single_sig, 512, 1_000_000_000)
        observe(rank, single_sig, 32_768, 12_000_000_000)
        report, _ = emitted(rank, sr_plan, tmp_path)
    assert report["replay_complete"]
    result = reports.replay(report)
    assert result["aggregate"]["matches"]
    assert all(entry["matches"] for entry in result["estimates"])
