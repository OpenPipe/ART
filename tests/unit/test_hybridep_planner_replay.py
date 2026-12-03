"""CPU estimator metadata; no native buffer, allocator, or distributed replay."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import weakref

import pytest
from test_grouped_planner_replay import emitted
from test_trainer_rank_head_memory import rank as head_rank
from test_trainer_rank_head_memory import request
import torch

from art.trainer_rank import _memory, _planner_replay
from art.trainer_rank import _planner_misses as reports


@pytest.mark.parametrize("held", [None, 512, 12288])
@pytest.mark.parametrize("etp", [1, 2])
def test_emitted_ep4_recomputes_growth_from_owned_dimensions(
    held, etp, monkeypatch, tmp_path
):
    from megatron.core.transformer.moe import fused_a2a

    rank = head_rank()
    rank.runtime.provider.expert_model_parallel_size = 4
    rank.runtime.provider.expert_tensor_parallel_size = etp
    rank.runtime.provider.num_moe_experts = 256
    rank._parallel_shape = replace(rank._parallel_shape, ep=4, etp=etp)
    monkeypatch.setattr(
        rank, "_topology", lambda: SimpleNamespace(tp=1, cp=1, dp=1, pp=1)
    )
    buffer = (
        None
        if held is None
        else SimpleNamespace(
            configurer=SimpleNamespace(
                buffer_config=SimpleNamespace(max_num_of_tokens_per_rank=held)
            )
        )
    )
    monkeypatch.setattr(fused_a2a, "_hybrid_ep_buffer", buffer)
    rank._planner_reporter = reports.Reporter(0, spool_dir=tmp_path)
    report, costs = emitted(
        rank, rank._plan_flat_forward([request(9523, grad=True)]), tmp_path
    )
    assert report["replay_complete"], report["incomplete_reasons"]
    facts = report["replay"]["memory_replay"]["estimates"][0]["runtime_facts"]
    # 9523 rounds onto the coarse half-octave HybridEP bucket ladder -> 12288.
    assert facts["hybridep"] == [12288, 4 * etp, 2048, 256 * etp, held or 0]
    result = reports.replay(report)
    assert result["aggregate"]["matches"]
    assert result["estimates"][0]["required_bytes"] == costs[0].required
    # Buffer and provider changes after capture cannot alter the snapshot.
    if buffer is not None:
        buffer.configurer.buffer_config.max_num_of_tokens_per_rank = 1
    rank.runtime.provider.hidden_size = 1
    assert reports.replay(report) == result
    changed = deepcopy(report)
    changed_facts = changed["replay"]["memory_replay"]["estimates"][0]["runtime_facts"]
    changed_facts["hybridep"][4] = 0 if held == 12288 else 12288
    assert not reports.replay(changed)["aggregate"]["matches"]
    assert not torch.cuda.is_initialized()


def test_retained_059_growth_dimensions_and_capacity_boundary():
    # Retained EP4/CP4: packed 9523 -> unbucketed normal capacity 5120 -> coarse
    # half-octave bucket 6144; historical unbucketed 5120 replay still matches.
    from art.megatron.train import _hybridep_token_capacity

    capacity = max(_hybridep_token_capacity(9523, 4), 4096)
    assert capacity == 6144
    dimensions = (capacity, 4, 2048, 256, 0)
    expected_6144 = 6144 * 4 * (2 * 2048 + 5 * 256 + 4 * (2048 // 128))
    assert _memory._hybridep_growth_from_dimensions(dimensions) == expected_6144
    assert (
        _memory._hybridep_growth_from_dimensions((*dimensions[:4], 6143))
        == expected_6144
    )
    assert _memory._hybridep_growth_from_dimensions((*dimensions[:4], 6144)) == 0
    # Historical pre-bucketing replay dimensions (5120) remain exact.
    legacy_dimensions = (5120, 4, 2048, 256, 0)
    assert _memory._hybridep_growth_from_dimensions(legacy_dimensions) == 111411200
    assert (
        _memory._hybridep_growth_from_dimensions((*legacy_dimensions[:4], 5119))
        == 111411200
    )
    assert _memory._hybridep_growth_from_dimensions((*legacy_dimensions[:4], 5120)) == 0


@pytest.mark.parametrize(
    "value", [[1] * 6, [1, 1, 1, 1, -1], [1, True, 1, 1, 0], [2**63, 1, 1, 1, 0]]
)
def test_invalid_dimensions_refused(value, tmp_path):
    rank = head_rank()
    facts = _planner_replay.capture(rank, rank._plan_flat_forward([request(1)]))
    facts["hybridep"] = value
    with pytest.raises(ValueError):
        _planner_replay.validate(facts)


def test_version3_zero_growth_replay_preserved(tmp_path):
    rank = head_rank()
    rank._planner_reporter = reports.Reporter(0, spool_dir=tmp_path)
    report, _ = emitted(rank, rank._plan_flat_forward([request(1)]), tmp_path)
    item = report["replay"]["memory_replay"]["estimates"][0]
    item["runtime_facts"]["version"] = 3
    del item["runtime_facts"]["hybridep"]
    del item["runtime_facts"]["hybridep_recompute_rows"]
    assert reports.replay(report)["aggregate"]["matches"]
    item["arguments"]["hybridep_growth_bytes"] = 1
    with pytest.raises(ValueError, match="hybridep_runtime_facts_unsupported"):
        reports.replay(report)


@pytest.mark.parametrize("live", [False, True])
def test_checkpoint_extent_is_frozen_without_retaining_live_graph(live, monkeypatch):
    rank = head_rank()
    facts = _planner_replay.capture(
        rank, rank._plan_flat_forward([request(2, grad=True)])
    )
    rank._parallel_shape = replace(rank._parallel_shape, ep=2, cp=2)
    monkeypatch.setattr(
        rank, "_topology", lambda: SimpleNamespace(tp=1, cp=2, dp=1, pp=1)
    )
    rank._moe_memory_supported = True
    marker = torch.empty(0)
    ref = weakref.ref(marker)
    rank._pending_hybridep_graphs.append(ref)
    rank._hybridep_rows_high_water = 218751
    if not live:
        del marker
    rows = ((2, True),)
    facts["hybridep_recompute_rows"] = _memory._checkpoint_hybridep_rows(rank, rows)
    assert facts["hybridep_recompute_rows"] == (218751 if live else 2)
    expected = rank._checkpoint_memory_floor(rows)
    replay = _planner_replay.ReplayRank.__new__(_planner_replay.ReplayRank)
    # Same immutable constructor scalars; no live runtime is supplied to replay.
    replay._facts = facts
    replay._hidden_size = rank._hidden_size
    replay._gdn_layers = 0
    replay._parallel_shape = rank._parallel_shape
    replay._moe_layers = rank._moe_layers
    replay._dense_fc1_adapted = rank._dense_fc1_adapted
    replay._moe_output_bytes_per_token = rank._moe_output_bytes_per_token
    replay._topology_key = lambda: (1, 1, 2, 1)
    replay._moe_checkpoint_grad_bytes_per_token = facts[
        "checkpoint_moe_bytes_per_token"
    ]
    assert replay._checkpoint_memory_floor(rows) == expected
    rank._hybridep_rows_high_water = 1
    if live:
        del marker
    assert ref() is None
    assert replay._checkpoint_memory_floor(rows) == expected
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("cp", [2, 4, 8])
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("matching", [False, True])
def test_cp_report_replays_runtime_shape_and_layers(
    cp, dense, matching, monkeypatch, tmp_path
):
    rank = head_rank()
    rank._parallel_shape = replace(rank._parallel_shape, cp=cp if matching else 1)
    rank._dense_fc1_adapted = dense
    rank._moe_layers = 0 if dense else 2
    rank.runtime.model_support_handler.context_parallel_workload_profile = lambda _: (
        None
    )
    monkeypatch.setattr(
        rank, "_topology", lambda: SimpleNamespace(tp=1, cp=cp, dp=1, pp=1, sp=False)
    )
    rank._planner_reporter = reports.Reporter(0, spool_dir=tmp_path)
    report, costs = emitted(
        rank, rank._plan_flat_forward([request(32, grad=True)]), tmp_path
    )
    assert report["replay_complete"], report["incomplete_reasons"]
    result = reports.replay(report)
    assert result["aggregate"]["matches"]
    assert result["estimates"][0]["required_bytes"] == costs[0].required
    rank._parallel_shape = replace(rank._parallel_shape, cp=16)
    rank._moe_layers = 4
    assert reports.replay(report) == result
    # An old CP report cannot invent runtime eligibility from requested CP.
    del report["replay"]["memory_replay"]["rank"]["parallel_shape"]
    with pytest.raises(ValueError, match="CP runtime shape/layers not recorded"):
        reports.replay(report)
    assert not torch.cuda.is_initialized()


def test_ensure_hybridep_capacity_passes_num_tokens_for_mcore_020(monkeypatch) -> None:
    """Megatron-Core 0.20.1 / Bridge 0.7.1 expects `num_tokens=` (not `seq_len=`)."""
    import inspect

    from megatron.core import parallel_state as ps
    from megatron.core.transformer.moe import fused_a2a

    from art.megatron import train as megatron_train

    sig = inspect.signature(fused_a2a.init_hybrid_ep_buffer)
    assert "num_tokens" in sig.parameters
    assert "seq_len" not in sig.parameters

    calls: list[dict[str, object]] = []
    resets: list[bool] = []
    monkeypatch.setattr(fused_a2a, "_hybrid_ep_buffer", None)
    monkeypatch.setattr(
        fused_a2a, "reset_hybrid_ep_buffer", lambda: resets.append(True)
    )
    monkeypatch.setattr(
        fused_a2a, "init_hybrid_ep_buffer", lambda **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        ps, "get_expert_tensor_and_model_parallel_group", lambda: "ep-group"
    )

    runtime = SimpleNamespace(
        provider=SimpleNamespace(
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            expert_model_parallel_size=4,
            hidden_size=2048,
            num_moe_experts=256,
            moe_hybridep_num_sms=16,
        )
    )
    megatron_train._ensure_hybridep_capacity(
        runtime,
        packed_sequence_length=77676,
        context_parallel_size=4,
    )
    assert resets == [True]
    assert len(calls) == 1
    assert calls[0]["num_tokens"] == 49152
    assert "seq_len" not in calls[0]
    assert calls[0]["num_local_experts"] == 64
    assert calls[0]["group"] == "ep-group"
