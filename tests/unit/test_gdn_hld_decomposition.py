"""Unit tests for GDN Heavy-Path Decomposition (HLD) and chunk-boundary snapshots."""

from __future__ import annotations

import math
import random

import pytest
import torch

pytest.importorskip("triton")

from art.megatron.context_parallel.layout_index import TokenLayoutIndex  # noqa: E402
from art.megatron.gdn.gdn_prefix_tree import (  # noqa: E402
    FLA_CHUNK_SIZE,
    GdnGlobalExecutionDecision,
    GdnPackedExecutionSpec,
    GdnPlannerConfig,
    build_gdn_global_execution_decision,
    decompose_gdn_prefix_tree_hld,
    materialize_gdn_rank_execution_plan,
    move_gdn_rank_execution_plan_to_device,
    parse_gdn_prefix_tree_segments,
)


def _uniform_attention_layout(total_tokens: int, cp_size: int) -> TokenLayoutIndex:
    ranges = []
    for rank in range(cp_size):
        start = (total_tokens * rank) // cp_size
        end = (total_tokens * (rank + 1)) // cp_size
        ranges.append(((start, end, 0),) if end > start else ())
    return TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(ranges),
        token_counts_by_rank=tuple(
            sum(end - start for start, end, _ in rank_ranges) for rank_ranges in ranges
        ),
    )


def _comb_spec(
    depth: int,
    root_len: int,
    step_len: int,
    leaf_len: int,
    *,
    interleaved: bool = True,
) -> GdnPackedExecutionSpec:
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    root_gid = next_gid
    next_gid += 1
    groups.extend([root_gid] * root_len)
    parents.extend([root_gid] * root_len)
    spine_gid = root_gid
    for _ in range(1, depth - 1):
        if interleaved:
            leaf_gid = next_gid
            next_gid += 1
            groups.extend([leaf_gid] * leaf_len)
            parents.extend([spine_gid] * leaf_len)
            next_spine = next_gid
            next_gid += 1
            groups.extend([next_spine] * step_len)
            parents.extend([spine_gid] * step_len)
            spine_gid = next_spine
        else:
            next_spine = next_gid
            next_gid += 1
            groups.extend([next_spine] * step_len)
            parents.extend([spine_gid] * step_len)
            leaf_gid = next_gid
            next_gid += 1
            groups.extend([leaf_gid] * leaf_len)
            parents.extend([spine_gid] * leaf_len)
            spine_gid = next_spine
    # Terminal branching at depth - 2 -> two leaves at depth - 1
    for extra in (0, 17):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * (leaf_len + extra))
        parents.extend([spine_gid] * (leaf_len + extra))
    return parse_gdn_prefix_tree_segments(
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def _balanced_tree_spec(
    depth: int,
    seg_len: int,
    leaf_len: int,
) -> GdnPackedExecutionSpec:
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    stack: list[tuple[int, int]] = [(-1, 0)]
    while stack:
        parent_gid, d = stack.pop()
        gid = next_gid
        next_gid += 1
        p = gid if parent_gid < 0 else parent_gid
        length = seg_len if d < depth else leaf_len
        groups.extend([gid] * length)
        parents.extend([p] * length)
        if d < depth:
            stack.append((gid, d + 1))
            stack.append((gid, d + 1))
    return parse_gdn_prefix_tree_segments(
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def _random_tree_spec(
    seed: int,
    *,
    num_internal: int,
    aligned: bool,
) -> GdnPackedExecutionSpec:
    rng = random.Random(seed)
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    internal_gids: list[int] = []

    def seg_len() -> int:
        if aligned:
            return rng.choice((64, 128, 192, 256))
        return rng.choice((3, 17, 63, 64, 71, 129))

    root_gid = next_gid
    next_gid += 1
    length = seg_len()
    groups.extend([root_gid] * length)
    parents.extend([root_gid] * length)
    internal_gids.append(root_gid)

    for _ in range(num_internal):
        parent_gid = rng.choice(internal_gids)
        fanout = rng.choice((1, 2, 3))
        for _ in range(fanout):
            gid = next_gid
            next_gid += 1
            length = seg_len()
            groups.extend([gid] * length)
            parents.extend([parent_gid] * length)
            internal_gids.append(gid)
    return parse_gdn_prefix_tree_segments(
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def _verify_all_tokens_covered_once(
    spec: GdnPackedExecutionSpec,
    decision: GdnGlobalExecutionDecision,
) -> None:
    seen: list[int] = []
    for ranges in decision.gdn_ranges_by_rank_by_position:
        cursor = 0
        for start, end, pos in ranges:
            assert pos == cursor
            assert end > start
            seen.extend(range(start, end))
            cursor += end - start
    assert len(seen) == spec.real_token_count
    assert sorted(seen) == list(range(spec.real_token_count))


@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_hld_fast_path_leaves_depth_le_2_unchanged(cp_size: int) -> None:
    # D=1 flat physical sequence
    flat_groups = torch.tensor([[1] * 256 + [2] * 256], dtype=torch.long)
    flat_spec = parse_gdn_prefix_tree_segments(flat_groups, flat_groups)
    flat_dec = build_gdn_global_execution_decision(
        flat_spec,
        cp_size=cp_size,
        attention_token_layout_index=_uniform_attention_layout(
            flat_spec.real_token_count, cp_size
        ),
    )
    assert flat_dec.hld_plan is None
    assert flat_dec.depth_count == 1

    # D=2 flat GRPO tree
    grpo_groups = torch.tensor(
        [[1] * 512 + [2] * 128 + [3] * 128 + [4] * 128 + [5] * 128],
        dtype=torch.long,
    )
    grpo_parents = torch.tensor(
        [[1] * 512 + [1] * 512],
        dtype=torch.long,
    )
    grpo_spec = parse_gdn_prefix_tree_segments(grpo_groups, grpo_parents)
    grpo_dec = build_gdn_global_execution_decision(
        grpo_spec,
        cp_size=cp_size,
        attention_token_layout_index=_uniform_attention_layout(
            grpo_spec.real_token_count, cp_size
        ),
    )
    assert grpo_dec.hld_plan is None
    assert grpo_dec.depth_count == 2
    for rank in range(cp_size):
        plan = materialize_gdn_rank_execution_plan(
            grpo_spec, grpo_dec, device="cpu", cp_rank=rank
        )
        for buckets in (
            *plan.tree_segment_buckets_by_depth,
            *plan.tree_chain_buckets_by_depth,
        ):
            for bucket in buckets:
                assert bucket.snapshot_plan is None


@pytest.mark.parametrize("depth", [4, 16, 64, 500, 1500])
@pytest.mark.parametrize("allow_unaligned_replay", [False, True])
def test_hld_collapses_arbitrary_depth_combs_to_exact_2_epochs_iteratively(
    depth: int,
    allow_unaligned_replay: bool,
) -> None:
    # depth=1500 exceeds Python's default recursion limit (1000) to verify zero recursion.
    step_len = 73 if allow_unaligned_replay else 64
    spec = _comb_spec(depth, step_len, step_len, 45, interleaved=True)
    paths = decompose_gdn_prefix_tree_hld(
        spec, allow_unaligned_replay=allow_unaligned_replay
    )
    epoch_count = max(p.epoch for p in paths) + 1
    assert epoch_count == 2
    covered = [node.family_index for p in paths for node in p.nodes]
    assert len(covered) == len(spec.tree_segments)
    assert set(covered) == set(range(len(spec.tree_segments)))
    for p in paths:
        for snap in p.snapshots:
            assert 0 < snap.token_offset < p.length
            assert snap.token_offset % FLA_CHUNK_SIZE == 0
        assert len(p.replay_positions) < FLA_CHUNK_SIZE


def test_hld_collapses_degree1_deep_chain_to_single_epoch() -> None:
    groups: list[int] = []
    parents: list[int] = []
    for depth in range(32):
        gid = depth + 1
        pid = 1 if depth == 0 else depth
        groups.extend([gid] * 53)
        parents.extend([pid] * 53)
    spec = parse_gdn_prefix_tree_segments(
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )
    for allow_replay in (False, True):
        paths = decompose_gdn_prefix_tree_hld(spec, allow_unaligned_replay=allow_replay)
        assert len(paths) == 1
        assert paths[0].epoch == 0
        assert paths[0].snapshots == ()
        assert not paths[0].has_final_children


@pytest.mark.parametrize("seed", [1, 7, 19, 42, 99])
@pytest.mark.parametrize("aligned", [True, False])
def test_hld_respects_log2_leaf_epoch_bound_on_random_trees(
    seed: int,
    aligned: bool,
) -> None:
    spec = _random_tree_spec(seed, num_internal=40, aligned=aligned)
    has_child = [False] * len(spec.tree_segments)
    for p in spec.tree_parent_indices:
        if p >= 0:
            has_child[p] = True
    num_leaves = sum(1 for hc in has_child if not hc)
    paths = decompose_gdn_prefix_tree_hld(spec, allow_unaligned_replay=not aligned)
    epoch_count = max(p.epoch for p in paths) + 1
    assert epoch_count <= math.floor(math.log2(max(1, num_leaves))) + 1
    assert len(paths) == num_leaves
    covered = [node.family_index for p in paths for node in p.nodes]
    assert sorted(covered) == list(range(len(spec.tree_segments)))


def test_hld_cp1_unaligned_replay_and_snapshot_dedup_invariants() -> None:
    # Tiny unaligned internal segments (19 tokens each) ensure multiple branching nodes
    # fall inside the same 64-token chunk and share a single deduplicated snapshot slot.
    spec = _comb_spec(16, 19, 19, 23, interleaved=True)
    dec = build_gdn_global_execution_decision(spec, cp_size=1)
    assert dec.hld_plan is not None
    assert dec.depth_count == 2
    plan = materialize_gdn_rank_execution_plan(spec, dec, device="cpu", cp_rank=0)
    assert len(plan.tree_segment_buckets_by_depth) == 2

    spine_bucket = plan.tree_segment_buckets_by_depth[0][0]
    assert spine_bucket.snapshot_plan is not None
    assert spine_bucket.snapshot_plan.snapshot_count > 0
    assert not spine_bucket.needs_final_state
    # Every active chunk slot is unique and maps cleanly to a valid conv tail end >= 64.
    active_slots = spine_bucket.snapshot_plan.snapshot_slot_by_chunk
    assigned = active_slots[active_slots >= 0].tolist()
    assert sorted(assigned) == list(range(spine_bucket.snapshot_plan.snapshot_count))
    assert (spine_bucket.snapshot_plan.conv_snapshot_token_ends >= FLA_CHUNK_SIZE).all()

    leaf_bucket = plan.tree_segment_buckets_by_depth[1][0]
    assert leaf_bucket.output_mask is not None
    # Owned token outputs across Epoch 0 + Epoch 1 equal exact real_token_count.
    epoch0_owned = int(spine_bucket.real_token_count)
    epoch1_owned = int(leaf_bucket.output_mask.sum().item())
    assert epoch0_owned + epoch1_owned == spec.real_token_count


@pytest.mark.parametrize("cp_size", [2, 4])
def test_hld_cp_chained_comb_and_rank_boundary_snapshots(cp_size: int) -> None:
    # Qwen3.6-35B-A3B shape config on a 32-turn agentic comb.
    cfg = GdnPlannerConfig.from_model_shape(
        hidden_size=2048,
        tensor_model_parallel_size=1,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    spec = _comb_spec(32, 1024, 1024, 1024, interleaved=True)
    layout = _uniform_attention_layout(spec.real_token_count, cp_size)
    dec = build_gdn_global_execution_decision(
        spec,
        cp_size=cp_size,
        attention_token_layout_index=layout,
        planner_config=cfg,
    )
    assert dec.hld_plan is not None
    assert dec.depth_count == 2
    assert any(dec.chained_nodes), (
        "long 32-turn comb spine should chain across CP ranks"
    )
    _verify_all_tokens_covered_once(spec, dec)

    # Every interior snapshot across all ranks must be emitted by exactly one CP rank.
    spine_path = dec.hld_plan.paths[0]
    expected_snaps = {snap.state_id for snap in spine_path.snapshots}
    emitted_snaps: list[int] = []
    saw_rank_boundary_final_slot = False
    for rank in range(cp_size):
        plan = materialize_gdn_rank_execution_plan(
            spec, dec, device="cpu", cp_rank=rank, planner_config=cfg
        )
        assert len(plan.tree_chain_buckets_by_depth) == 2
        assert len(plan.tree_segment_buckets_by_depth) == 2
        chain_bucket = plan.tree_chain_buckets_by_depth[0][0]
        assert chain_bucket.snapshot_plan is not None
        assert chain_bucket.snapshot_plan.active_on_any_rank
        emitted_snaps.extend(chain_bucket.snapshot_plan.snapshot_family_indices)
        if chain_bucket.snapshot_plan.final_snapshot_slot_by_seq is not None:
            saw_rank_boundary_final_slot = True
        # Move-to-device roundtrip on CPU preserves snapshot metadata cleanly.
        moved = move_gdn_rank_execution_plan_to_device(plan, "cpu")
        assert moved.tree_chain_buckets_by_depth[0][0].snapshot_plan is not None

    assert len(emitted_snaps) == len(expected_snaps)
    assert set(emitted_snaps) == expected_snaps
    assert saw_rank_boundary_final_slot


@pytest.mark.parametrize("cp_size", [2, 4])
def test_hld_cp_unaligned_tree_falls_back_cleanly(cp_size: int) -> None:
    # Fully unaligned CP > 1 comb cannot take chunk-boundary snapshots, so
    # HLD epoch count equals raw depth and planner falls back cleanly.
    spec = _comb_spec(6, 73, 73, 41, interleaved=True)
    layout = _uniform_attention_layout(spec.real_token_count, cp_size)
    dec = build_gdn_global_execution_decision(
        spec,
        cp_size=cp_size,
        attention_token_layout_index=layout,
    )
    assert dec.hld_plan is None
    _verify_all_tokens_covered_once(spec, dec)
    for rank in range(cp_size):
        plan = materialize_gdn_rank_execution_plan(
            spec, dec, device="cpu", cp_rank=rank
        )
        assert len(plan.tree_segment_buckets_by_depth) == dec.depth_count

    # Partially aligned CP > 1 comb (first 4 turns aligned, turn 5 unaligned)
    # still reduces epochs cleanly and terminates at the unaligned split.
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    spine_gid = next_gid
    next_gid += 1
    groups.extend([spine_gid] * 64)
    parents.extend([spine_gid] * 64)
    for seg_len in (64, 64, 64, 73):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * 45)
        parents.extend([spine_gid] * 45)
        next_spine = next_gid
        next_gid += 1
        groups.extend([next_spine] * seg_len)
        parents.extend([spine_gid] * seg_len)
        spine_gid = next_spine
    for _ in range(2):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * 41)
        parents.extend([spine_gid] * 41)
    partial_spec = parse_gdn_prefix_tree_segments(
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )
    partial_dec = build_gdn_global_execution_decision(
        partial_spec,
        cp_size=cp_size,
        attention_token_layout_index=_uniform_attention_layout(
            partial_spec.real_token_count, cp_size
        ),
    )
    assert partial_dec.hld_plan is not None
    assert partial_dec.depth_count == 2
    assert any(p.has_final_children for p in partial_dec.hld_plan.paths)
    _verify_all_tokens_covered_once(partial_spec, partial_dec)


def test_hld_balanced_tree_and_multi_row_forest() -> None:
    # A perfectly balanced binary tree has log2(L) + 1 == depth_count, so
    # planner avoids HLD overhead (hld_plan is None) while direct HLD still
    # covers every node cleanly.
    spec_bal = _balanced_tree_spec(5, 128, 128)
    bal_paths = decompose_gdn_prefix_tree_hld(spec_bal, allow_unaligned_replay=False)
    assert max(p.epoch for p in bal_paths) + 1 == 6
    assert len(bal_paths) == 32
    dec = build_gdn_global_execution_decision(
        spec_bal,
        cp_size=4,
        attention_token_layout_index=_uniform_attention_layout(
            spec_bal.real_token_count, 4
        ),
    )
    assert dec.hld_plan is None
    assert dec.depth_count == 6
    _verify_all_tokens_covered_once(spec_bal, dec)

    # Multi-row batch mixing a D=8 comb (row 0) and a D=2 GRPO row (row 1)
    row0_spec = _comb_spec(8, 64, 64, 64)
    g0 = [seg.group_id for seg in row0_spec.tree_segments for _ in range(seg.length)]
    p0 = [seg.parent_id for seg in row0_spec.tree_segments for _ in range(seg.length)]
    g1 = [1] * 128 + [2] * 64 + [3] * 64
    p1 = [1] * 128 + [1] * 64 + [1] * 64
    max_len = max(len(g0), len(g1))
    g0 += [-1] * (max_len - len(g0))
    p0 += [-1] * (max_len - len(p0))
    g1 += [-1] * (max_len - len(g1))
    p1 += [-1] * (max_len - len(p1))
    multi_spec = parse_gdn_prefix_tree_segments(
        torch.tensor([g0, g1], dtype=torch.long),
        torch.tensor([p0, p1], dtype=torch.long),
    )
    multi_dec = build_gdn_global_execution_decision(multi_spec, cp_size=1)
    assert multi_dec.hld_plan is not None
    assert multi_dec.depth_count == 2
    multi_plan = materialize_gdn_rank_execution_plan(
        multi_spec, multi_dec, device="cpu", cp_rank=0
    )
    total_owned = sum(
        bucket.real_token_count
        for epoch_buckets in multi_plan.tree_segment_buckets_by_depth
        for bucket in epoch_buckets
    )
    assert total_owned == multi_spec.real_token_count
