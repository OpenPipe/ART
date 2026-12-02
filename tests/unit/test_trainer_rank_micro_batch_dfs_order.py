"""Unit tests for canonical DFS radix-tree microbatch ordering in forward_micro_batches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from art.megatron.vision import ImageInput
from art.trainer_rank import ForwardInput, ForwardOutput, TrainerRank
from art.trainer_rank._impl import _CheckpointSlot, _MemoryCheck
from art.trainer_rank._prefix_tree_planner import (
    build_canonical_prefix_tree,
    canonical_prefix_tree_dfs_order,
)

if TYPE_CHECKING:
    from art.megatron.train import TrainingRuntime


class _FakeGPT(torch.nn.Module):
    def __init__(self, *, hidden_size: int = 8, vocab_size: int = 32) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros((), dtype=torch.float16))
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_layers=4,
            padded_vocab_size=vocab_size,
        )
        self.decoder = object()

    def _preprocess(self, *args: object, **kwargs: object) -> None:
        return None


def _attention_runtime() -> "TrainingRuntime":
    return cast(
        "TrainingRuntime",
        SimpleNamespace(
            model=[_FakeGPT()],
            optimizer=None,
            provider=SimpleNamespace(hidden_size=8, num_layers=4),
            model_support_handler=SimpleNamespace(build_gdn_execution_spec=False),
        ),
    )


def _make_rank(
    monkeypatch: pytest.MonkeyPatch,
    *,
    packed_budget: int,
    dp: tuple[int, int] = (0, 1),
    parameter: torch.nn.Parameter | None = None,
) -> TrainerRank:
    rank = TrainerRank(_attention_runtime())
    monkeypatch.setattr(rank, "_dp_rank_and_size", lambda: dp)
    monkeypatch.setattr(rank, "_all_ranks_have_memory_profile", lambda **_kwargs: True)
    monkeypatch.setattr(
        rank,
        "_estimate_required_memory_bytes_from_values",
        lambda *, packed_tokens, **_kwargs: packed_tokens,
    )
    monkeypatch.setattr(
        rank,
        "_memory_check_required",
        lambda required, *, sync_across_dp=False: _MemoryCheck(
            required, packed_budget, required <= packed_budget
        ),
    )

    def run(plan: Any, **_kwargs: Any) -> tuple[list[ForwardOutput], None]:
        outputs: list[ForwardOutput] = [
            ForwardOutput(None, None, None, None) for _ in range(plan.request_count)
        ]
        for group in plan.groups:
            for req_idx, item in zip(group.request_indices, group.items, strict=True):
                # Encode the sequence's unique tail token (or scaled by parameter) so
                # callers can verify 1-to-1 output <-> original input correspondence.
                if parameter is not None:
                    val = parameter * item.input_ids.float()
                else:
                    val = item.input_ids[-1:].to(dtype=torch.float32)
                outputs[req_idx] = ForwardOutput(val, None, None, None)
        return outputs, None

    monkeypatch.setattr(rank, "_run_flat_plan_with_memory_tracking", run)
    return rank


def _make_target_input(
    tokens: Sequence[int],
    *,
    no_grad: bool | None = None,
    checkpoint: Any = None,
    images: tuple[ImageInput, ...] = (),
) -> ForwardInput:
    tensor = torch.tensor(tokens, dtype=torch.long)
    kwargs: dict[str, Any] = {
        "input_tokens": tensor,
        "target_tokens": tensor,
        "no_grad": no_grad,
        "images": images,
    }
    if checkpoint is not None:
        kwargs["checkpoint"] = checkpoint
    return ForwardInput(**kwargs)


def _hierarchical_grpo_interleaved(
    *,
    num_groups: int = 4,
    group_size: int = 8,
    sys_len: int = 256,
    prompt_len: int = 512,
    comp_len: int = 64,
) -> tuple[list[ForwardInput], list[int]]:
    """Build interleaved 4x8 hierarchical GRPO inputs (S + P_g + C_i) and group IDs."""
    sys_tokens = list(range(10_000, 10_000 + sys_len))
    prompts = [
        list(range(20_000 + g * 1_000, 20_000 + g * 1_000 + prompt_len))
        for g in range(num_groups)
    ]
    items: list[ForwardInput] = []
    group_ids: list[int] = []
    for member in range(group_size):
        for g in range(num_groups):
            seq_id = member * num_groups + g
            comp = list(
                range(100_000 + seq_id * 200, 100_000 + seq_id * 200 + comp_len)
            )
            items.append(_make_target_input(sys_tokens + prompts[g] + comp))
            group_ids.append(g)
    return items, group_ids


def _make_image(tag: str, *, offset: int, num_tokens: int = 64) -> ImageInput:
    payload = tag.encode("utf-8")
    return ImageInput(
        image_bytes=payload,
        sha256=hashlib.sha256(payload).hexdigest(),
        num_tokens=num_tokens,
        offset=offset,
        grid_thw=(1, 16, 16),
    )


def test_canonical_prefix_tree_dfs_order_matches_full_tree() -> None:
    """Fast DFS helper must match build_canonical_prefix_tree leaf order bit-for-bit."""
    grpo_items, _ = _hierarchical_grpo_interleaved(
        num_groups=4, group_size=4, sys_len=32, prompt_len=64, comp_len=16
    )
    grpo_rows = [item.input_tokens for item in grpo_items]

    unshared_rows = [
        torch.tensor([1_000 + i, 2, 3, 4], dtype=torch.long) for i in range(12)
    ]
    bos_only_rows = [
        torch.tensor([1, 1_000 + i, 2, 3, 4], dtype=torch.long) for i in range(12)
    ]
    # Multi-turn chains arriving in reverse turn order and interleaved across agents.
    multiturn_rows = [
        torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long),  # A turn 3
        torch.tensor([20, 21, 22, 23, 24, 25], dtype=torch.long),  # B turn 3
        torch.tensor([10, 11], dtype=torch.long),  # A turn 1
        torch.tensor([20, 21], dtype=torch.long),  # B turn 1
        torch.tensor([10, 11, 12, 13], dtype=torch.long),  # A turn 2
        torch.tensor([20, 21, 22, 23], dtype=torch.long),  # B turn 2
        torch.tensor([10, 11], dtype=torch.long),  # duplicate of A turn 1
    ]

    for chunk_size in (1, 64):
        for rows in (grpo_rows, unshared_rows, bos_only_rows, multiturn_rows):
            tree = build_canonical_prefix_tree(rows, chunk_size=chunk_size)
            expected = tuple(
                idx
                for terminal in tree.sequence_indices_by_terminal
                for idx in terminal
            )
            summary = canonical_prefix_tree_dfs_order(rows, chunk_size=chunk_size)
            assert summary.order == expected

    unshared_summary = canonical_prefix_tree_dfs_order(unshared_rows)
    assert unshared_summary.order == tuple(range(len(unshared_rows)))
    assert not unshared_summary.has_shared_prefix
    assert not unshared_summary.has_proper_shared_subtree

    bos_summary = canonical_prefix_tree_dfs_order(bos_only_rows)
    assert bos_summary.order == tuple(range(len(bos_only_rows)))
    assert bos_summary.has_shared_prefix
    assert not bos_summary.has_proper_shared_subtree

    grpo_summary = canonical_prefix_tree_dfs_order(grpo_rows)
    assert grpo_summary.has_shared_prefix
    assert grpo_summary.has_proper_shared_subtree


def test_interleaved_hierarchical_grpo_splits_along_subtree_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved 4x8 hierarchical GRPO reorders into DFS order and slashes packed tokens."""
    sys_len, prompt_len, comp_len = 256, 512, 64
    items, group_ids = _hierarchical_grpo_interleaved(
        num_groups=4,
        group_size=8,
        sys_len=sys_len,
        prompt_len=prompt_len,
        comp_len=comp_len,
    )
    # 2 groups packed = sys (256) + 2*prompt (1024) + 16*comp (1024) = 2304.
    # Full 4 groups packed = sys (256) + 4*prompt (2048) + 32*comp (2048) = 4352.
    # Raw interleaved 16-item slice = sys (256) + 4*prompt (2048) + 16*comp (1024) = 3328.
    two_group_packed = sys_len + 2 * prompt_len + 16 * comp_len
    interleaved_half_packed = sys_len + 4 * prompt_len + 16 * comp_len
    assert two_group_packed < interleaved_half_packed

    # Budget fits 2 intact groups (2304) with headroom, forcing a 2-wave split
    # that would NOT fit 16 interleaved items (3328).
    rank = _make_rank(monkeypatch, packed_budget=two_group_packed + 128)
    batches = list(rank.forward_micro_batches(items))

    assert len(batches) == 2
    assert [b.stats.global_count for b in batches] == [16, 16]
    assert [b.stats.global_start for b in batches] == [0, 16]
    assert [b.stats.global_stop for b in batches] == [16, 32]

    # Wave 1 must contain exclusively groups {0, 1}; Wave 2 exclusively {2, 3}.
    wave0_groups = [group_ids[i] for i in batches[0].indices]
    wave1_groups = [group_ids[i] for i in batches[1].indices]
    assert wave0_groups == [0] * 8 + [1] * 8
    assert wave1_groups == [2] * 8 + [3] * 8

    # Total packed tokens must equal 2 * two_group_packed (saving 2 full prompts
    # relative to raw arrival-order slicing!).
    total_packed = sum(b.stats.packed_tokens for b in batches)
    assert total_packed == 2 * two_group_packed
    assert total_packed < 2 * interleaved_half_packed

    # Every original index 0..31 appears exactly once and maps 1-to-1 to inputs & outputs.
    seen_indices: list[int] = []
    for batch in batches:
        seen_indices.extend(batch.indices)
        assert batch.select(items) == list(batch.inputs)
        for idx, inp, out in zip(
            batch.indices, batch.inputs, batch.outputs, strict=True
        ):
            assert inp is items[idx]
            assert out.target_logprobs is not None
            assert int(out.target_logprobs.item()) == int(items[idx].input_tokens[-1])
    assert sorted(seen_indices) == list(range(len(items)))


def test_speculative_planning_warms_reordered_next_wave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Speculative wave pre-planning must cache the DFS-ordered second wave."""
    items, _ = _hierarchical_grpo_interleaved(
        num_groups=4, group_size=4, sys_len=128, prompt_len=256, comp_len=32
    )
    two_group_packed = 128 + 2 * 256 + 8 * 32
    rank = _make_rank(monkeypatch, packed_budget=two_group_packed + 64)

    gen = rank.forward_micro_batches(items)
    first = next(gen)
    assert first.stats.global_count == 8

    future = rank._speculative_planning_future
    assert future is not None
    future.result(timeout=30)

    # Expected second wave is all of group 2 (indices 2, 6, 10, 14) then group 3 (3, 7, 11, 15).
    expected_second_indices = (2, 6, 10, 14, 3, 7, 11, 15)
    expected_rows = tuple(
        items[i].input_tokens.detach().reshape(-1).to(dtype=torch.long)
        for i in expected_second_indices
    )
    assert rank._cached_group_layout(rank._layout_cache_key(expected_rows)) is not None

    rest = list(gen)
    assert len(rest) == 1
    assert rest[0].indices == expected_second_indices


def test_interleaved_multiturn_trajectories_cluster_before_microbatch_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved multi-turn chains cluster by trajectory and cut cleanly across waves."""
    turn_len = 200
    num_agents = 4
    num_turns = 4
    # Build trajectories where turn t is an exact prefix of turn t+1, arriving interleaved.
    items: list[ForwardInput] = []
    agent_ids: list[int] = []
    for turn in range(1, num_turns + 1):
        for agent in range(num_agents):
            toks: list[int] = []
            for seg in range(turn):
                base = (agent + 1) * 100_000 + seg * 1_000
                toks.extend(range(base, base + turn_len))
            items.append(_make_target_input(toks))
            agent_ids.append(agent)

    # One intact 4-turn trajectory packs to just turn_len * 4 = 800 tokens (all 4 turns share).
    # Two intact trajectories = 1600 packed tokens.
    # An interleaved 8-item slice (turns 1 & 2 of all 4 agents, then turns 3 & 4 of all 4 agents)
    # packs to 4*400 + 4*800 = 4800 total vs 2*1600 = 3200 with DFS ordering!
    two_agent_packed = 2 * num_turns * turn_len
    rank = _make_rank(monkeypatch, packed_budget=two_agent_packed + 64)

    batches = list(rank.forward_micro_batches(items))
    assert len(batches) == 2
    assert sum(b.stats.packed_tokens for b in batches) == 2 * two_agent_packed
    assert {agent_ids[i] for i in batches[0].indices} == {0, 1}
    assert {agent_ids[i] for i in batches[1].indices} == {2, 3}
    assert sorted(i for b in batches for i in b.indices) == list(range(len(items)))


@pytest.mark.parametrize("dp", [(0, 1), (0, 2), (1, 2)])
def test_sorted_unshared_and_bos_only_batches_preserve_exact_identity(
    monkeypatch: pytest.MonkeyPatch,
    dp: tuple[int, int],
) -> None:
    """Token-ordered unshared and shared-BOS-only rows keep their strided lanes."""
    unshared = [
        _make_target_input([1_000 + i, 2_000 + i, 3_000 + i, i]) for i in range(10)
    ]
    bos_only = [
        _make_target_input([1, 1_000 + i, 2_000 + i, 3_000 + i, i]) for i in range(10)
    ]
    dp_rank, dp_size = dp
    for inputs in (unshared, bos_only):
        rank = _make_rank(monkeypatch, packed_budget=16, dp=dp)
        active_groups = rank._group_active_request_indices(inputs)
        assert rank._order_micro_batch_items(inputs, active_groups) is None
        batches = list(rank.forward_micro_batches(inputs))
        observed = [idx for batch in batches for idx in batch.indices]
        assert observed == list(range(dp_rank, len(inputs), dp_size))


@pytest.mark.parametrize("count", [2, 4])
def test_unshared_training_datums_keep_their_wave_when_reversed(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    items = [_make_target_input([key] * 8, no_grad=False) for key in range(count)]
    for order in (items, list(reversed(items))):
        rank = _make_rank(monkeypatch, packed_budget=8)
        batches = list(rank.forward_micro_batches(order))
        assert [batch.inputs[0] for batch in batches] == items
        for batch in batches:
            assert batch.select(order) == list(batch.inputs)
            result = batch.outputs[0].target_logprobs
            assert result is not None
            assert result.item() == batch.inputs[0].input_tokens[-1].item()


def test_sorted_pairs_nested_groups_and_cuda_inputs_keep_input_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ordered pair has identity order. Nested and device inputs bypass reordering."""
    rank = _make_rank(monkeypatch, packed_budget=10_000)

    # 1. Pair already in token order
    pair = [_make_target_input([10, 20, 1]), _make_target_input([10, 20, 2])]
    assert (
        rank._order_micro_batch_items(pair, rank._group_active_request_indices(pair))
        is None
    )

    # 2. Nested groups untouched
    g0_a = _make_target_input([1, 2, 3, 10])
    g1_a = _make_target_input([9, 8, 7, 20])
    g0_b = _make_target_input([1, 2, 3, 30])
    nested = [[g0_a], [g1_a], [g0_b]]
    assert (
        rank._order_micro_batch_items(
            nested, rank._group_active_request_indices([g0_a, g1_a, g0_b])
        )
        is None
    )
    batches = list(rank.forward_micro_batches(nested))
    assert [b.indices for b in batches] == [(0, 1, 2)]
    assert batches[0].select(nested) == nested

    # 3. Non-CPU input tensors never trigger D2H syncs or element reads
    class _ForbiddenNonCpuTensor:
        device = SimpleNamespace(type="cuda")

        def __getitem__(self, _idx: Any) -> Any:
            raise AssertionError("must not read elements from non-CPU tensor")

        def cpu(self) -> Any:
            raise AssertionError("must not copy non-CPU tensor to CPU")

        def to(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("must not call .to() on non-CPU tensor")

    fake_items = [
        ForwardInput(
            input_tokens=cast(torch.Tensor, _ForbiddenNonCpuTensor()),
            target_tokens=torch.tensor([1, 2], dtype=torch.long),
        )
        for _ in range(4)
    ]
    assert (
        rank._order_micro_batch_items(fake_items, [((None, True), (0, 1, 2, 3))])
        is None
    )


@dataclass(frozen=True)
class _SlotRef:
    name: str | None


@pytest.mark.parametrize("slot_a_no_grad", [False, True])
def test_checkpoint_groups_preserve_first_seen_order(
    monkeypatch: pytest.MonkeyPatch, slot_a_no_grad: bool
) -> None:
    """Interleaved (slot_ref, grad_enabled) groups cluster in first-seen order with DFS inside."""
    rank = _make_rank(monkeypatch, packed_budget=1_000)
    for name in ("slot_a", "slot_b"):
        rank._checkpoint_slots[name] = _CheckpointSlot()

    monkeypatch.setattr(
        rank, "_slot_ref", lambda name: None if name is None else _SlotRef(name)
    )

    p0 = list(range(100, 200))
    p1 = list(range(300, 400))
    # Both adapters use both prefixes, in opposite arrival order.
    items = [
        _make_target_input(p0 + [1], checkpoint="slot_b", no_grad=False),  # 0: b, p0
        _make_target_input(
            p1 + [2], checkpoint="slot_a", no_grad=slot_a_no_grad
        ),  # 1: a, p1
        _make_target_input(p1 + [3], checkpoint="slot_b", no_grad=False),  # 2: b, p1
        _make_target_input(
            p0 + [4], checkpoint="slot_a", no_grad=slot_a_no_grad
        ),  # 3: a, p0
        _make_target_input(p0 + [5], checkpoint="slot_b", no_grad=False),  # 4: b, p0
        _make_target_input(
            p1 + [6], checkpoint="slot_a", no_grad=slot_a_no_grad
        ),  # 5: a, p1
    ]
    active_groups = rank._group_active_request_indices(items)
    order = rank._order_micro_batch_items(items, active_groups)
    # Slot B stays first. Both slots visit p0 before p1, including slot A,
    # whose first input belongs to p1.
    assert order == (0, 4, 2, 3, 1, 5)
    plan = rank._plan_flat_forward(items, ensure_slots=False)
    assert [group.slot_ref for group in plan.groups] == [
        _SlotRef("slot_b"),
        _SlotRef("slot_a"),
    ]
    assert [group.request_indices for group in plan.groups] == [(0, 2, 4), (1, 3, 5)]
    for group in plan.groups:
        for idx, positions in zip(
            group.request_indices, group.packed.positions_by_sequence, strict=True
        ):
            assert torch.equal(
                group.packed.tokens[0, positions], items[idx].input_tokens
            )


def test_inactive_items_follow_active_checkpoint_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inactive rows have no model output and follow active training rows."""
    rank = _make_rank(monkeypatch, packed_budget=1_000)
    inactive = ForwardInput(input_tokens=torch.tensor([999, 998], dtype=torch.long))

    unshared = [
        inactive,
        _make_target_input([10, 11, 12]),
        _make_target_input([20, 21, 22]),
    ]
    assert rank._order_micro_batch_items(
        unshared, rank._group_active_request_indices(unshared)
    ) == (1, 2, 0)

    shared = [
        inactive,
        _make_target_input([10, 11, 12, 1]),
        _make_target_input([20, 21, 22, 2]),
        _make_target_input([10, 11, 12, 3]),
    ]
    assert rank._order_micro_batch_items(
        shared, rank._group_active_request_indices(shared)
    ) == (1, 3, 2, 0)


def test_multimodal_images_separate_identical_token_prefixes_into_waves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identical text/image_pad token IDs with distinct images must cluster by image identity."""
    # All 16 sequences have identical prefix tokens [1, 2, 99*64, 3] + unique tail,
    # differing ONLY in which image (img_0..img_3) occupies positions [2, 66).
    images = [_make_image(f"img_{g}", offset=2, num_tokens=64) for g in range(4)]
    shared_text_prefix = [1, 2] + [99] * 64 + [3]
    items: list[ForwardInput] = []
    image_group: list[int] = []
    for member in range(4):
        for g in range(4):
            tail = [500 + member * 10 + g] * 8
            items.append(
                _make_target_input(shared_text_prefix + tail, images=(images[g],))
            )
            image_group.append(g)

    # Full-sharing packed for 2 distinct images (4 seqs each) = 2 + 2*(64+1) + 8*8 = 196;
    # cost-optimal declines the 2-token root -> 2*(2+64+1) + 8*8 = 198 per wave (396 total),
    # vs 4 distinct images interleaved = 4*(2+64+1) + 8*8 = 332 per wave (664 total).
    two_image_cost_optimal = 2 * (2 + 64 + 1) + 8 * 8
    four_image_interleaved = 4 * (2 + 64 + 1) + 8 * 8
    rank = _make_rank(monkeypatch, packed_budget=two_image_cost_optimal + 24)

    batches = list(rank.forward_micro_batches(items))
    assert len(batches) == 2
    # Virtual image tokens are negative, so larger image IDs sort first.
    by_key = sorted(range(4), key=lambda i: images[i].sha256, reverse=True)
    assert [image_group[i] for batch in batches for i in batch.indices] == [
        group for group in by_key for _ in range(4)
    ]
    reversed_items = list(reversed(items))
    reversed_batches = list(rank.forward_micro_batches(reversed_items))
    assert [inp for batch in reversed_batches for inp in batch.inputs] == [
        inp for batch in batches for inp in batch.inputs
    ]
    total_packed = sum(b.stats.packed_tokens for b in batches)
    assert total_packed == 2 * two_image_cost_optimal
    assert total_packed < 2 * four_image_interleaved
    assert sorted(i for b in batches for i in b.indices) == list(range(len(items)))


@pytest.mark.parametrize("pre_grouped", [False, True])
def test_dp2_keeps_prefix_subtrees_contiguous_per_dp_rank(
    monkeypatch: pytest.MonkeyPatch,
    pre_grouped: bool,
) -> None:
    """Under DP=2, hierarchical GRPO keeps intact prompt groups on each DP rank."""
    sys_len, prompt_len, comp_len = 256, 512, 64
    items, group_ids = _hierarchical_grpo_interleaved(
        num_groups=4,
        group_size=8,
        sys_len=sys_len,
        prompt_len=prompt_len,
        comp_len=comp_len,
    )
    if pre_grouped:
        order_by_group = sorted(range(len(items)), key=lambda i: (group_ids[i], i))
        items = [items[i] for i in order_by_group]
        group_ids = [group_ids[i] for i in order_by_group]

    # 1 intact group per DP rank per wave = sys (256) + 1*prompt (512) + 8*comp (512) = 1280.
    # Strided DP would put 4 from G0 + 4 from G1 on each rank = 256 + 2*512 + 512 = 1792!
    one_group_packed = sys_len + prompt_len + 8 * comp_len
    strided_packed = sys_len + 2 * prompt_len + 8 * comp_len
    assert one_group_packed < strided_packed

    all_seen: list[int] = []
    for dp_rank in (0, 1):
        rank = _make_rank(
            monkeypatch,
            packed_budget=one_group_packed + 64,
            dp=(dp_rank, 2),
        )
        batches = list(rank.forward_micro_batches(items))
        assert len(batches) == 2
        assert [b.stats.global_count for b in batches] == [16, 16]
        assert [b.stats.packed_tokens for b in batches] == [
            one_group_packed,
            one_group_packed,
        ]
        if dp_rank == 0:
            assert [group_ids[i] for i in batches[0].indices] == [0] * 8
            assert [group_ids[i] for i in batches[1].indices] == [1] * 8
        else:
            assert [group_ids[i] for i in batches[0].indices] == [2] * 8
            assert [group_ids[i] for i in batches[1].indices] == [3] * 8
        for batch in batches:
            all_seen.extend(batch.indices)
            assert batch.select(items) == list(batch.inputs)

    assert sorted(all_seen) == list(range(len(items)))


def test_dp2_mixed_grad_groups_stay_balanced_and_subtree_contiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed grad=True and grad=False GRPO groups shard per group across DP ranks."""
    grad_items, grad_gids = _hierarchical_grpo_interleaved(
        num_groups=4, group_size=4, sys_len=64, prompt_len=256, comp_len=32
    )
    nograd_items_raw, nograd_gids = _hierarchical_grpo_interleaved(
        num_groups=4, group_size=4, sys_len=64, prompt_len=256, comp_len=32
    )
    nograd_items = [
        _make_target_input(it.input_tokens.tolist(), no_grad=True)
        for it in nograd_items_raw
    ]
    # Interleave grad and no_grad items at top level.
    items: list[ForwardInput] = []
    meta: list[tuple[bool, int]] = []
    for g_it, g_id, ng_it, ng_id in zip(
        grad_items, grad_gids, nograd_items, nograd_gids, strict=True
    ):
        items.append(g_it)
        meta.append((True, g_id))
        items.append(ng_it)
        meta.append((False, ng_id))

    two_group_packed = 64 + 2 * 256 + 8 * 32
    all_seen: list[int] = []
    for dp_rank in (0, 1):
        rank = _make_rank(
            monkeypatch, packed_budget=two_group_packed + 64, dp=(dp_rank, 2)
        )
        batches = list(rank.forward_micro_batches(items))
        assert len(batches) == 2
        # Wave 1: BOTH ranks run grad=True with 2 intact groups each.
        # Wave 2: BOTH ranks run grad=False with 2 intact groups each.
        expected_groups = {0, 1} if dp_rank == 0 else {2, 3}
        assert {meta[i][0] for i in batches[0].indices} == {True}
        assert {meta[i][1] for i in batches[0].indices} == expected_groups
        assert {meta[i][0] for i in batches[1].indices} == {False}
        assert {meta[i][1] for i in batches[1].indices} == expected_groups
        for b in batches:
            all_seen.extend(b.indices)
    assert sorted(all_seen) == list(range(len(items)))


def test_dp4_assigns_one_intact_group_per_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under DP=4, 4x8 hierarchical GRPO assigns one intact prompt group to each rank."""
    sys_len, prompt_len, comp_len = 256, 512, 64
    items, group_ids = _hierarchical_grpo_interleaved(
        num_groups=4,
        group_size=8,
        sys_len=sys_len,
        prompt_len=prompt_len,
        comp_len=comp_len,
    )
    one_group_packed = sys_len + prompt_len + 8 * comp_len
    all_seen: list[int] = []
    for dp_rank in range(4):
        rank = _make_rank(
            monkeypatch, packed_budget=one_group_packed + 64, dp=(dp_rank, 4)
        )
        batches = list(rank.forward_micro_batches(items))
        assert len(batches) == 1
        assert batches[0].stats.global_count == 32
        assert batches[0].stats.packed_tokens == one_group_packed
        assert [group_ids[i] for i in batches[0].indices] == [dp_rank] * 8
        all_seen.extend(batches[0].indices)
    assert sorted(all_seen) == list(range(len(items)))


def _dp2_gloo_worker(rank_idx: int, world_size: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank_idx,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=30),
    )
    try:
        with pytest.MonkeyPatch.context() as mp_ctx:
            items, group_ids = _hierarchical_grpo_interleaved(
                num_groups=4, group_size=4, sys_len=64, prompt_len=128, comp_len=16
            )
            # Also test odd tail count (9 items sharing 2 groups of 4 + 1 extra)
            # to verify collective sync with partial tail waves.
            odd_items = items[:9]

            for batch_items, budget in (
                (items, 64 + 128 + 4 * 16 + 32),
                (odd_items, 10_000),
            ):
                param = torch.nn.Parameter(torch.tensor(3.0))
                trainer = _make_rank(
                    mp_ctx,
                    packed_budget=budget,
                    dp=(rank_idx, world_size),
                    parameter=param,
                )
                mp_ctx.setattr(trainer, "_topology_key", lambda: (world_size, 1, 1, 1))
                mp_ctx.setattr(trainer, "_forward_memory_group", lambda: None)

                # Real WORLD all_reduce for memory admission across DP ranks.
                orig_check = trainer._memory_check_required

                def synced_check(
                    required: int,
                    *,
                    sync_across_dp: bool = False,
                    _orig=orig_check,
                ) -> _MemoryCheck:
                    if sync_across_dp:
                        t = torch.tensor([required], dtype=torch.int64)
                        dist.all_reduce(t, op=dist.ReduceOp.MAX)
                        required = int(t.item())
                    return _orig(required, sync_across_dp=sync_across_dp)

                mp_ctx.setattr(trainer, "_memory_check_required", synced_check)

                local_indices: list[int] = []
                total_loss = torch.tensor(0.0)
                for mb in trainer.forward_micro_batches(batch_items, yield_empty=True):
                    local_indices.extend(mb.indices)
                    loss = torch.tensor(0.0)
                    for idx, out in zip(mb.indices, mb.outputs, strict=True):
                        assert out.target_logprobs is not None
                        # Weight each item by its original index + 1 to verify
                        # original-index alignment across DP ranks and waves!
                        loss = loss + (idx + 1) * out.target_logprobs.sum()
                    if mb.outputs:
                        loss.backward()
                    total_loss = total_loss + loss.detach()

                # Gather all indices across DP ranks and verify exact 1-to-1 partition.
                gathered_indices: list[list[int] | None] = [None] * world_size
                dist.all_gather_object(gathered_indices, local_indices)
                merged = [i for part in gathered_indices if part for i in part]
                assert sorted(merged) == list(range(len(batch_items)))

                # Verify exact gradient & loss parity vs sequential reference.
                grad = torch.zeros_like(param) if param.grad is None else param.grad
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
                expected_grad = sum(
                    (idx + 1) * float(item.input_tokens.float().sum().item())
                    for idx, item in enumerate(batch_items)
                )
                torch.testing.assert_close(
                    grad, torch.tensor(expected_grad), rtol=1e-5, atol=1e-3
                )
                torch.testing.assert_close(
                    total_loss,
                    torch.tensor(3.0 * expected_grad),
                    rtol=1e-5,
                    atol=1e-3,
                )

                # For the 4x4 GRPO case, verify each DP rank received 2 intact groups.
                if len(batch_items) == len(items):
                    expected_groups = {0, 1} if rank_idx == 0 else {2, 3}
                    assert {group_ids[i] for i in local_indices} == expected_groups
    finally:
        dist.destroy_process_group()


def test_dp2_gloo_collective_sync_and_gradient_parity(tmp_path: Path) -> None:
    """Real 2-rank Gloo DP test verifying synchronization, index partition, and grad parity."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    ctx = mp.spawn(
        _dp2_gloo_worker,
        args=(2, f"file://{tmp_path / 'dp2-dfs-order'}"),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if ctx.join(timeout=1):
            return
    for process in ctx.processes:
        process.terminate()
    pytest.fail("DP=2 Gloo test timed out")
