"""Regression and parity tests for uncapped prefix-tree depth and Euler planning.

Covers:
1. Elimination of all 5 ``RecursionError`` cliffs at ``D = 1500`` and ``D = 2048``
   with exact behavioral equivalence against recursive references.
2. Bit-exact ``BlockMask`` equivalence against ``torch.nn.attention.flex_attention.create_block_mask``
   on random, deep, multi-root, padded, non-monotonic, k-aligned, and sliding-window trees.
3. Bit-exact CP ``pair_matrix``, ``q_weights``, ``owners``, ``wave_assignment``,
   ``RankRuntimePlan``, and lazy ``StagePlan.slices`` parity against the slice-based reference.
4. Exact transition-sweep coverage and performance for ``effective_span_breakpoints`` on
   deep variable-turn trees.
"""

from __future__ import annotations

from array import array
import random
import time

import pytest
import torch

from art.megatron.mamba.plan import (
    _build_conv_buckets,
    _build_scan_phases,
    build_mamba_execution_plan,
)
from art.megatron.prefix_tree import parse_prefix_tree
from art.megatron.prefix_tree_packing import (
    _PrefixSegment,
    estimate_prefix_tree_packed_tokens,
    prefix_tree_pack,
    prefix_tree_pack_segments,
)
from art.megatron.recurrent import parse_recurrent_prefix_tree
from art.trainer_rank._prefix_tree_planner import (
    build_canonical_prefix_tree,
    effective_span_breakpoints,
    effective_span_decisions,
    prefix_tree_layout_candidates,
)


def _comb_sequences(depth: int, *, step: int = 1) -> list[torch.Tensor]:
    spine = list(range(1_000, 1_000 + depth * step))
    seqs = [
        torch.tensor(
            spine[: (i + 1) * step]
            + [10_000_000 + i * max(step, 16) + j for j in range(step)],
            dtype=torch.long,
        )
        for i in range(depth)
    ]
    seqs.append(
        torch.tensor(
            spine + [20_000_000 + j for j in range(step)],
            dtype=torch.long,
        )
    )
    return seqs


def _variable_turn_comb_sequences(
    depth: int,
    *,
    seed: int = 42,
    min_step: int = 10,
    max_step: int = 200,
    leaf_len: int = 32,
) -> list[torch.Tensor]:
    rng = random.Random(seed)
    spine: list[int] = []
    turn_ends: list[int] = []
    cursor = 1_000
    for _ in range(depth):
        step = rng.randint(min_step, max_step)
        spine.extend(range(cursor, cursor + step))
        cursor += step
        turn_ends.append(len(spine))
    seqs = [
        torch.tensor(
            spine[: turn_ends[i]]
            + [10_000_000 + i * 1_000 + j for j in range(leaf_len)],
            dtype=torch.long,
        )
        for i in range(depth)
    ]
    seqs.append(
        torch.tensor(
            spine + [20_000_000 + j for j in range(leaf_len)],
            dtype=torch.long,
        )
    )
    return seqs


def _comb_group_parent_tensors(
    depth: int,
    *,
    root_len: int = 1,
    step: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups: list[int] = [1] * root_len
    parents: list[int] = [1] * root_len
    prev_spine = 1
    next_gid = 2
    for _ in range(depth):
        groups.extend([next_gid] * step)
        parents.extend([prev_spine] * step)
        next_gid += 1
        groups.extend([next_gid] * step)
        parents.extend([prev_spine] * step)
        prev_spine = next_gid
        next_gid += 1
    return (
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def _random_tree_pack(rng: random.Random, *, max_depth: int = 8):
    roots = rng.randint(1, 3)
    seqs: list[torch.Tensor] = []
    for root_idx in range(roots):
        base = root_idx * 100_000
        count = rng.randint(2, 10)
        pool: list[list[int]] = [[base + i for i in range(rng.randint(2, 12))]]
        for _ in range(count - 1):
            src = rng.choice(pool)
            cut = rng.randint(1, len(src))
            ext = [base + rng.randint(100, 99_999) for _ in range(rng.randint(1, 12))]
            pool.append(src[:cut] + ext)
        for seq in pool:
            seqs.append(torch.tensor(seq, dtype=torch.long))
    return prefix_tree_pack(seqs, max_depth=max_depth)


def _reference_recursive_prefix_segments(
    rows: tuple[tuple[int, ...], ...],
    *,
    max_depth: int,
    shareable_lengths: tuple[int, ...],
    min_shared_segment_length: int,
) -> tuple[_PrefixSegment, ...]:
    lengths = tuple(len(row) for row in rows)
    segments: list[_PrefixSegment] = []
    next_group_id = 1

    def emit(
        indices: tuple[int, ...],
        start: int,
        end: int,
        parent_group_id: int | None,
    ) -> int:
        nonlocal next_group_id
        group_id = next_group_id
        next_group_id += 1
        segments.append(
            _PrefixSegment(
                sequence_indices=indices,
                start=start,
                end=end,
                group_id=group_id,
                parent_id=group_id if parent_group_id is None else parent_group_id,
            )
        )
        return group_id

    def shared_end(indices: tuple[int, ...], start: int) -> int:
        end = min(min(lengths[index], shareable_lengths[index]) for index in indices)
        low = high = rows[indices[0]]
        for index in indices[1:]:
            row = rows[index]
            if row < low:
                low = row
            elif row > high:
                high = row
        while start < end and low[start] == high[start]:
            start += 1
        return start

    def branch_groups(indices: tuple[int, ...], start: int) -> list[tuple[int, ...]]:
        groups: dict[int, list[int]] = {}
        order: list[int] = []
        for index in indices:
            token = rows[index][start]
            if token not in groups:
                groups[token] = []
                order.append(token)
            groups[token].append(index)
        return [tuple(groups[token]) for token in order]

    def walk(
        indices: tuple[int, ...],
        start: int,
        parent_group_id: int | None,
        depth: int,
    ) -> None:
        active = tuple(index for index in indices if lengths[index] > start)
        if not active:
            return
        shareable = tuple(index for index in active if shareable_lengths[index] > start)
        for index in active:
            if index not in shareable:
                emit((index,), start, lengths[index], parent_group_id)
        if not shareable:
            return
        if (
            max_depth == 0
            or len(shareable) == 1
            or (parent_group_id is not None and depth >= max_depth)
        ):
            for index in shareable:
                emit((index,), start, lengths[index], parent_group_id)
            return
        end = shared_end(shareable, start)
        if end > start:
            if end - start >= min_shared_segment_length:
                walk(
                    shareable,
                    end,
                    emit(shareable, start, end, parent_group_id),
                    depth + 1,
                )
            else:
                branchable: list[int] = []
                for index in shareable:
                    if lengths[index] > end and shareable_lengths[index] > end:
                        branchable.append(index)
                    else:
                        emit((index,), start, lengths[index], parent_group_id)
                for group in branch_groups(tuple(branchable), end):
                    walk(group, start, parent_group_id, depth)
            return
        for group in branch_groups(shareable, start):
            walk(group, start, parent_group_id, depth)

    walk(tuple(range(len(rows))), 0, None, 0)
    return tuple(segments)


# ---------------------------------------------------------------------------
# 1. RecursionError elimination across all 5 modules (D = 1500 and D = 2048)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", (1500, 2048))
def test_prefix_tree_pack_uncapped_depth(depth: int) -> None:
    seqs = _comb_sequences(depth, step=1)
    pack = prefix_tree_pack(seqs, max_depth=depth)
    assert len(pack.segments) == 2 * depth + 1
    assert int(pack.tokens.shape[1]) == 2 * depth + 1
    assert estimate_prefix_tree_packed_tokens(seqs, max_depth=depth) == int(
        pack.tokens.numel()
    )
    # Spot-check first, middle, and deepest sequence reconstruction.
    for idx in (0, depth // 2, depth):
        reconstructed = pack.tokens[0].index_select(0, pack.positions_by_sequence[idx])
        assert torch.equal(reconstructed, seqs[idx])


def test_prefix_tree_pack_iterative_matches_recursive_reference() -> None:
    for seed in range(60):
        rng = random.Random(5_000 + seed)
        alphabet = rng.choice((2, 3, 10))
        count = rng.randint(1, 10)
        rows_list: list[tuple[int, ...]] = []
        for _ in range(count):
            if rows_list and rng.random() < 0.35:
                src = rng.choice(rows_list)
                cut = rng.randint(0, len(src))
                rows_list.append(
                    src[:cut]
                    + tuple(rng.randrange(alphabet) for _ in range(rng.randint(0, 6)))
                )
            else:
                rows_list.append(
                    tuple(rng.randrange(alphabet) for _ in range(rng.randint(0, 10)))
                )
        rows = tuple(rows_list)
        max_depth = rng.choice((0, 1, 2, 3, 10))
        min_len = rng.choice((0, 1, 2, 3, 5))
        shareable = (
            tuple(rng.randint(0, len(row)) for row in rows)
            if rng.random() < 0.5
            else tuple(len(row) for row in rows)
        )
        expected = _reference_recursive_prefix_segments(
            rows,
            max_depth=max_depth,
            shareable_lengths=shareable,
            min_shared_segment_length=min_len,
        )
        tensors = [torch.tensor(row, dtype=torch.long) for row in rows]
        pack = prefix_tree_pack(
            tensors,
            max_depth=max_depth,
            shareable_lengths=shareable,
            min_shared_segment_length=min_len,
        )
        assert [
            (s.sequence_indices, s.start, s.end, s.group_id, s.parent_id)
            for s in pack.segments
        ] == [
            (s.sequence_indices, s.start, s.end, s.group_id, s.parent_id)
            for s in expected
        ]
        assert estimate_prefix_tree_packed_tokens(
            tensors,
            max_depth=max_depth,
            shareable_lengths=shareable,
            min_shared_segment_length=min_len,
        ) == int(pack.tokens.numel())
        mixed = [
            array("q", row) if i % 2 == 0 else list(row) for i, row in enumerate(rows)
        ]
        mixed_segs = prefix_tree_pack_segments(
            mixed,
            max_depth=max_depth,
            shareable_lengths=shareable,
            min_shared_segment_length=min_len,
        )
        assert [
            (s.sequence_indices, s.start, s.end, s.group_id, s.parent_id)
            for s in mixed_segs
        ] == [
            (s.sequence_indices, s.start, s.end, s.group_id, s.parent_id)
            for s in expected
        ]


@pytest.mark.parametrize("depth", (1500, 2048))
def test_mamba_plan_uncapped_depth(depth: int) -> None:
    group_ids, parent_ids = _comb_group_parent_tensors(depth, root_len=2, step=2)
    tree = parse_recurrent_prefix_tree(group_ids, parent_ids)
    plan = build_mamba_execution_plan(
        tree,
        device=torch.device("cpu"),
        cp_rank=0,
        cp_size=1,
        token_layout=None,
        chunk_size=16,
    )
    assert plan.tree.token_count == int(group_ids.shape[1])
    assert len(plan.scan_phases) > 0
    assert len(plan.conv_buckets) > 0


def test_mamba_iterative_matches_recursive_reference() -> None:
    rng = random.Random(20261130)
    pack = _random_tree_pack(rng, max_depth=8)
    tree = parse_recurrent_prefix_tree(pack.group_ids, pack.parent_ids)
    chunk_size = 4
    actual_phases = _build_scan_phases(tree, chunk_size, torch.device("cpu"))
    actual_conv = _build_conv_buckets(tree, torch.device("cpu"))

    # Reference recursive scan-phase traversal.
    children: list[list[int]] = [[] for _ in tree.segments]
    for seg in tree.segments:
        if seg.parent_index >= 0:
            children[seg.parent_index].append(seg.index)
    ref_columns: list[
        list[tuple[int, int, tuple[int, ...], tuple[bool, ...], bool]]
    ] = []
    next_state = 0

    def ref_emit(pos, mask, parent_state, phase, needs_final):
        nonlocal next_state
        while len(ref_columns) <= phase:
            ref_columns.append([])
        state = next_state
        next_state += 1
        ref_columns[phase].append((state, parent_state, pos, mask, needs_final))
        return state

    def ref_visit(seg_idx, inh_pos, inh_mask, parent_state, phase):
        seg = tree.segments[seg_idx]
        pos = inh_pos + tuple(range(seg.start, seg.end))
        mask = inh_mask + (True,) * seg.length
        kids = children[seg_idx]
        complete = len(pos) // chunk_size * chunk_size
        if kids and complete:
            parent_state = ref_emit(
                pos[:complete], mask[:complete], parent_state, phase, True
            )
            pos = pos[complete:]
            mask = mask[complete:]
            phase += 1
        if kids:
            for offset, kid in enumerate(kids):
                ref_visit(
                    kid,
                    pos,
                    mask if offset == 0 else (False,) * len(mask),
                    parent_state,
                    phase,
                )
        else:
            ref_emit(pos, mask, parent_state, phase, False)

    for seg in tree.segments:
        if seg.parent_index < 0:
            ref_visit(seg.index, (), (), -1, 0)

    assert len(actual_phases) == len(ref_columns)
    for actual_phase, ref_phase in zip(actual_phases, ref_columns, strict=True):
        actual_states = tuple(
            s for bucket in actual_phase for s in bucket.state_indices
        )
        assert set(actual_states) == {col[0] for col in ref_phase}
    assert sum(int(b.token_indices.numel()) for b in actual_conv) == tree.token_count


@pytest.mark.parametrize("depth", (1500, 2048))
def test_dsv4_preorder_intervals_uncapped_depth(depth: int) -> None:
    pytest.importorskip("megatron.core.transformer.transformer_config")
    from art.megatron.dsv4.compressor import _group_preorder_intervals

    group_ids, parent_ids = _comb_group_parent_tensors(depth, root_len=2, step=2)
    (row,) = parse_prefix_tree(group_ids=group_ids, parent_ids=parent_ids)
    pre, post = _group_preorder_intervals(row)
    assert len(pre) == len(row.segments)
    assert len(post) == len(row.segments)
    for seg in row.segments:
        assert 0 <= pre[seg.group_id] < post[seg.group_id] <= len(row.segments)
        if seg.depth > 0:
            assert pre[seg.parent_id] < pre[seg.group_id]
            assert post[seg.group_id] <= post[seg.parent_id]


@pytest.mark.parametrize("depth", (1500, 2048))
def test_block_mask_context_uncapped_depth(depth: int) -> None:
    pytest.importorskip("megatron.core.packed_seq_params")
    from art.megatron.context_parallel.block_mask import prepare_block_mask_context

    group_ids, parent_ids = _comb_group_parent_tensors(depth, root_len=2, step=2)
    ctx = prepare_block_mask_context(group_ids=group_ids[0], parent_ids=parent_ids[0])
    assert ctx.source_len == int(group_ids.shape[1])
    assert ctx.group_parent_enter_np is not None
    assert int(ctx.group_parent_enter_np.size) == 2 * depth + 1


@pytest.mark.parametrize("depth", (1500, 2048))
def test_gdn_prefix_tree_uncapped_depth(depth: int) -> None:
    pytest.importorskip("megatron.core.packed_seq_params")
    pytest.importorskip("triton")
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.gdn.gdn_prefix_tree import (
        build_gdn_global_execution_decision,
        materialize_gdn_rank_execution_plan,
        parse_gdn_prefix_tree_segments,
    )

    # Root length 256 (>= cp_size * 64) ensures _select_chain_segment_keys exercises
    # _score_chain_segment_keys as well as build_gdn_global_execution_decision.
    group_ids, parent_ids = _comb_group_parent_tensors(depth, root_len=256, step=2)
    seq_len = int(group_ids.shape[1])
    cp_size = 4
    shard = seq_len // cp_size
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(
            ((r * shard, (r + 1) * shard if r < cp_size - 1 else seq_len, 0),)
            for r in range(cp_size)
        ),
        token_counts_by_rank=tuple(
            shard if r < cp_size - 1 else seq_len - (cp_size - 1) * shard
            for r in range(cp_size)
        ),
    )
    spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
    decision = build_gdn_global_execution_decision(
        spec,
        cp_size=cp_size,
        attention_token_layout_index=layout,
    )
    assert decision.depth_count == depth + 1
    assert sum(decision.gdn_token_counts_by_rank) == seq_len
    plan = materialize_gdn_rank_execution_plan(
        spec,
        decision,
        device="cpu",
        cp_rank=0,
    )
    assert plan.gdn_token_count == decision.gdn_token_counts_by_rank[0]


# ---------------------------------------------------------------------------
# 2. Bit-exact BlockMask & CP runtime plan parity
# ---------------------------------------------------------------------------


def _assert_block_mask_bit_exact(block_mask) -> None:
    from torch.nn.attention.flex_attention import create_block_mask as torch_block_mask

    q_len, k_len = block_mask.seq_lengths
    reference = torch_block_mask(
        block_mask.mask_mod,
        B=1,
        H=1,
        Q_LEN=q_len,
        KV_LEN=k_len,
        device="cpu",
        BLOCK_SIZE=block_mask.BLOCK_SIZE,
    )
    for counts_attr, idx_attr in (
        ("kv_num_blocks", "kv_indices"),
        ("full_kv_num_blocks", "full_kv_indices"),
        ("q_num_blocks", "q_indices"),
        ("full_q_num_blocks", "full_q_indices"),
    ):
        actual_counts = getattr(block_mask, counts_attr)
        ref_counts = getattr(reference, counts_attr)
        actual_indices = getattr(block_mask, idx_attr)
        ref_indices = getattr(reference, idx_attr)
        assert torch.equal(actual_counts, ref_counts), f"{counts_attr} mismatch"
        for row_idx in range(int(actual_counts.shape[2])):
            count = int(actual_counts[0, 0, row_idx])
            assert (
                actual_indices[0, 0, row_idx, :count].tolist()
                == ref_indices[0, 0, row_idx, :count].tolist()
            ), f"{idx_attr} mismatch at row {row_idx}"


def test_euler_block_mask_bit_exact_random_deep_sliding_multiroot_padded() -> None:
    pytest.importorskip("megatron.core.packed_seq_params")
    from art.megatron.context_parallel.block_mask import (
        build_block_mask_from_context,
        prepare_block_mask_context,
    )
    from art.megatron.context_parallel.types import (
        AttnMaskKind,
        AttnSlice,
        ExactMaskMetadata,
        FlexMaskSpec,
        TokenRange,
    )

    for seed in range(40):
        rng = random.Random(10_000 + seed)
        if seed % 8 == 0:
            # Deep comb case
            pack = prefix_tree_pack(_comb_sequences(32, step=4), max_depth=32)
        else:
            pack = _random_tree_pack(rng, max_depth=8)
        g = pack.group_ids[0]
        p = pack.parent_ids[0]
        pos = pack.position_ids[0]
        pad = rng.choice((0, 0, 1, 5, 11))
        if pad > 0:
            g = torch.cat([g, torch.full((pad,), -1, dtype=torch.long)])
            p = torch.cat([p, torch.full((pad,), -1, dtype=torch.long)])
            pos = torch.cat([pos, torch.arange(pad, dtype=torch.long)])
        seq_len = int(g.numel())
        ctx = prepare_block_mask_context(group_ids=g, parent_ids=p, input_pos=pos)
        block_size = rng.choice(((2, 2), (4, 4), (8, 8), (4, 8), (8, 4), (16, 8)))
        sliding_window = rng.choice((None, None, 1, 3, 7, 16, 33))

        q_extra = rng.choice((0, 2, 5))
        k_extra = rng.choice((0, 3, 7))
        q_idx = torch.cat(
            [
                torch.arange(seq_len, dtype=torch.long),
                torch.full((q_extra,), -1, dtype=torch.long),
            ]
        )
        k_idx = torch.cat(
            [
                torch.arange(seq_len, dtype=torch.long),
                torch.full((k_extra,), -1, dtype=torch.long),
            ]
        )
        if rng.random() < 0.35 and seq_len > 4:
            perm = list(range(seq_len))
            if rng.random() < 0.5:
                rng.shuffle(perm)
            k_list = perm[: rng.randint(1, seq_len)]
            if rng.random() < 0.5 and len(k_list) > 2:
                mid = len(k_list) // 2
                k_list = k_list[:mid] + [-1, -1] + k_list[mid:]
            k_idx = torch.tensor(k_list + [-1] * k_extra, dtype=torch.long)

        bm = build_block_mask_from_context(
            FlexMaskSpec(
                q_len=int(q_idx.numel()),
                k_len=int(k_idx.numel()),
                block_size=block_size,
                slices=(
                    AttnSlice(
                        TokenRange(0, 1), TokenRange(0, 1), AttnMaskKind.CAUSAL, 0
                    ),
                ),
                exact_mask=ExactMaskMetadata(
                    q_token_indices=q_idx,
                    k_token_indices=k_idx,
                    cache_key=f"bm-parity-{seed}",
                ),
            ),
            context=ctx,
            device=torch.device("cpu"),
            sliding_window=sliding_window,
            validate=False,
        )
        assert bm is not None
        _assert_block_mask_bit_exact(bm)


def test_cp_runtime_plan_bit_exact_vs_slice_reference() -> None:
    pytest.importorskip("megatron.core.packed_seq_params")
    from art.megatron.context_parallel import runtime as rt
    from art.megatron.context_parallel.block_mask import (
        build_block_mask_from_context,
        prepare_block_mask_context,
    )
    from art.megatron.context_parallel.builder import build_prefix_tree_attention_spec
    from art.megatron.context_parallel.types import (
        ContextParallelConfig,
        FlexMaskSpec,
        LazyAttnSlices,
        PackedBatchAttentionSpec,
        PackedRowAttentionSpec,
        ParallelTopology,
    )

    for seed in range(30):
        rng = random.Random(20_000 + seed)
        if seed % 6 == 0:
            pack = prefix_tree_pack(_comb_sequences(32, step=4), max_depth=32)
        else:
            pack = _random_tree_pack(rng, max_depth=8)
        spec_fast = build_prefix_tree_attention_spec(
            group_ids=pack.group_ids,
            parent_ids=pack.parent_ids,
        )
        ref_row = PackedRowAttentionSpec(
            row_index=spec_fast.rows[0].row_index,
            valid_tokens=spec_fast.rows[0].valid_tokens,
            slices=tuple(spec_fast.rows[0].slices),
            tree_row=None,
        )
        spec_ref = PackedBatchAttentionSpec(rows=(ref_row,))

        cp_size = rng.choice((1, 2, 4, 8))
        bs = rng.choice((2, 4, 8))
        cfg = ContextParallelConfig(
            block_size=bs,
            planner_chunk_size=rng.choice((2, 4, 8, 16)),
            planner_max_remote_waves=rng.choice((1, 2, 3)),
            planner_remote_stage_token_floor=rng.choice((0, 4, 64)),
            planner_remote_stage_pair_floor=rng.choice((0, 16, 1_000)),
            planner_owned_token_ms=rng.choice((0.0, 0.002, 0.01)),
        )
        topo = ParallelTopology(cp=cp_size)

        _, cr_fast, own_fast, wav_fast = rt._runtime_plan_assignment(
            spec_fast, topology=topo, config=cfg
        )
        _, cr_ref, own_ref, wav_ref = rt._runtime_plan_assignment(
            spec_ref, topology=topo, config=cfg
        )
        assert cr_fast == cr_ref
        pm_fast, qw_fast = rt._build_chunk_pair_program(
            spec_fast.rows[0], chunk_ranges=cr_fast
        )
        pm_ref, qw_ref = rt._build_chunk_pair_program(ref_row, chunk_ranges=cr_ref)
        assert torch.equal(pm_fast, pm_ref)
        assert qw_fast == qw_ref
        assert own_fast == own_ref
        assert wav_fast == wav_ref

        plans_fast = rt._build_runtime_plan(
            spec_fast,
            topology=topo,
            config=cfg,
            original_seq_len=int(pack.tokens.shape[1]),
        )
        plans_ref = rt._build_runtime_plan(
            spec_ref,
            topology=topo,
            config=cfg,
            original_seq_len=int(pack.tokens.shape[1]),
        )
        ctx = prepare_block_mask_context(
            group_ids=pack.group_ids[0],
            parent_ids=pack.parent_ids[0],
            input_pos=pack.position_ids[0],
        )
        for pf, pr in zip(plans_fast, plans_ref, strict=True):
            assert pf.token_layout_index == pr.token_layout_index
            assert pf.local_valid_lengths == pr.local_valid_lengths
            assert pf.local_row_ranges == pr.local_row_ranges
            assert pf.backward_stage_indices == pr.backward_stage_indices
            assert pf.remote_dkv_reduce_plan == pr.remote_dkv_reduce_plan
            for sf, sr in zip(pf.stage_plans, pr.stage_plans, strict=True):
                assert sf.global_q_ranges == sr.global_q_ranges
                assert sf.global_k_ranges == sr.global_k_ranges
                assert sf.owner_local_q_ranges == sr.owner_local_q_ranges
                assert sf.owner_local_k_ranges == sr.owner_local_k_ranges
                assert sf.kv_fetch_plan == sr.kv_fetch_plan
                assert sf.dkv_reduce_plan == sr.dkv_reduce_plan
                assert sf.remote_buffer_range == sr.remote_buffer_range
                assert sf.q_len == sr.q_len and sf.k_len == sr.k_len
                if sf.mask_metadata is None:
                    assert sr.mask_metadata is None
                else:
                    assert sr.mask_metadata is not None
                    assert torch.equal(
                        sf.mask_metadata.q_token_indices,
                        sr.mask_metadata.q_token_indices,
                    )
                    assert torch.equal(
                        sf.mask_metadata.k_token_indices,
                        sr.mask_metadata.k_token_indices,
                    )
                    assert sf.mask_metadata.cache_key == sr.mask_metadata.cache_key
                if isinstance(sf.slices, LazyAttnSlices):
                    # Block mask build must stay lazy (never force slice materialization).
                    if sf.mask_metadata is not None and sf.slices:
                        bm = build_block_mask_from_context(
                            FlexMaskSpec(
                                q_len=sf.q_len,
                                k_len=sf.k_len,
                                block_size=(bs, bs),
                                slices=sf.slices,
                                exact_mask=sf.mask_metadata,
                            ),
                            context=ctx,
                            device=torch.device("cpu"),
                            validate=True,
                        )
                        assert bm is not None
                        assert sf.slices._cached is None
                        _assert_block_mask_bit_exact(bm)
                    assert set(sf.slices.mask_kinds) == {
                        sl.mask_kind.value for sl in sr.slices
                    }
                assert tuple(sf.slices) == tuple(sr.slices)


# ---------------------------------------------------------------------------
# 3. effective_span_breakpoints exactness & deep variable-turn speed
# ---------------------------------------------------------------------------


def test_effective_span_breakpoints_exact_exhaustive_coverage() -> None:
    for seed in range(60):
        rng = random.Random(30_000 + seed)
        count = rng.randint(2, 12)
        alphabet = rng.choice((2, 4, 20))
        rows: list[list[int]] = []
        for _ in range(count):
            if rows and rng.random() < 0.5:
                src = rng.choice(rows)
                cut = rng.randint(1, len(src))
                rows.append(
                    src[:cut]
                    + [rng.randrange(alphabet) for _ in range(rng.randint(1, 15))]
                )
            else:
                rows.append(
                    [rng.randrange(alphabet) for _ in range(rng.randint(1, 15))]
                )
        tree = build_canonical_prefix_tree(rows, chunk_size=rng.choice((1, 4)))
        breakpoints = effective_span_breakpoints(tree)
        max_len = max(tree.sequence_lengths)
        exhaustive = {
            effective_span_decisions(tree, threshold)
            for threshold in range(0, max_len + 3)
        }
        covered = {
            effective_span_decisions(tree, threshold) for threshold in breakpoints
        }
        assert covered == exhaustive
        prev = effective_span_decisions(tree, breakpoints[0])
        for threshold in breakpoints[1:]:
            cur = effective_span_decisions(tree, threshold)
            assert cur != prev
            prev = cur


def test_effective_span_breakpoints_fast_on_deep_variable_turn_comb() -> None:
    seqs = _variable_turn_comb_sequences(256, seed=42)
    tree = build_canonical_prefix_tree(seqs)
    t0 = time.perf_counter()
    breakpoints = effective_span_breakpoints(tree)
    candidates = prefix_tree_layout_candidates(tree)
    elapsed_s = time.perf_counter() - t0
    # Deep variable-turn comb has ~24k ancestor-pair distances, but only ~1.2k
    # true effective-span transitions; both breakpoints and candidate building
    # must stay fast and cover mandatory anchors.
    assert len(breakpoints) < 5_000
    assert any("no_sharing" in c.labels for c in candidates)
    assert any("depth_one" in c.labels for c in candidates)
    assert any("full_sharing" in c.labels for c in candidates)
    assert elapsed_s < 5.0


# ---------------------------------------------------------------------------
# 4. Deep-tree CPU planning benchmark sanity (D = 16, 64, 128, 256)
# ---------------------------------------------------------------------------


def test_deep_comb_cp_planning_scales_without_slice_blowup() -> None:
    pytest.importorskip("megatron.core.packed_seq_params")
    from art.megatron.context_parallel import runtime as rt
    from art.megatron.context_parallel.block_mask import (
        build_block_mask_from_context,
        prepare_block_mask_context,
    )
    from art.megatron.context_parallel.builder import build_prefix_tree_attention_spec
    from art.megatron.context_parallel.types import (
        ContextParallelConfig,
        FlexMaskSpec,
        LazyAttnSlices,
        ParallelTopology,
    )

    for depth in (16, 64, 128, 256):
        seqs = _comb_sequences(depth, step=64)
        pack = prefix_tree_pack(seqs, max_depth=depth)
        t0 = time.perf_counter()
        spec = build_prefix_tree_attention_spec(
            group_ids=pack.group_ids,
            parent_ids=pack.parent_ids,
        )
        plans = rt._build_runtime_plan(
            spec,
            topology=ParallelTopology(cp=4),
            config=ContextParallelConfig(),
            original_seq_len=int(pack.tokens.shape[1]),
        )
        ctx = prepare_block_mask_context(
            group_ids=pack.group_ids[0],
            parent_ids=pack.parent_ids[0],
            input_pos=pack.position_ids[0],
        )
        for rank_plan in plans:
            for stage in rank_plan.stage_plans:
                if stage.mask_metadata is not None and stage.slices:
                    bm = build_block_mask_from_context(
                        FlexMaskSpec(
                            q_len=stage.q_len,
                            k_len=stage.k_len,
                            block_size=(128, 128),
                            slices=stage.slices,
                            exact_mask=stage.mask_metadata,
                        ),
                        context=ctx,
                        device=torch.device("cpu"),
                        validate=False,
                    )
                    assert bm is not None
                    if isinstance(stage.slices, LazyAttnSlices):
                        assert stage.slices._cached is None
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        assert isinstance(spec.rows[0].slices, LazyAttnSlices)
        assert spec.rows[0].slices._cached is None
        if depth == 256:
            assert elapsed_ms < 500.0
