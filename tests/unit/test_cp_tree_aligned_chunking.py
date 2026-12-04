"""Unit & numerical tests for tree-boundary-aligned CP chunking and GDN home-rank co-location."""

from __future__ import annotations

import math
import random

import pytest
import torch

pytest.importorskip("megatron.core.packed_seq_params")

from art.megatron.context_parallel import runtime as rt  # noqa: E402
from art.megatron.context_parallel.builder import (  # noqa: E402
    build_prefix_tree_attention_spec,
)
from art.megatron.context_parallel.types import (  # noqa: E402
    ContextParallelConfig,
    PackedBatchAttentionSpec,
    PackedRowAttentionSpec,
    ParallelTopology,
    RankRuntimePlan,
    TokenRange,
    estimate_owned_token_ms,
)


def _packed_independent_trees(lengths: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    parts = [
        torch.full((length,), idx, dtype=torch.int64)
        for idx, length in enumerate(lengths)
    ]
    cat = torch.cat(parts).unsqueeze(0)
    return cat, cat.clone()


def _qwen27b_cp_config() -> ContextParallelConfig:
    return ContextParallelConfig(
        attention_sparse_block_size=(128, 64),
        planner_owned_token_ms=estimate_owned_token_ms(
            hidden_size=5120,
            ffn_hidden_size=17408,
            tensor_parallel_size=1,
        ),
    )


def _simulate_cp_attention_bf16(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    group_ids: torch.Tensor,
    plans: tuple[RankRuntimePlan, ...],
) -> torch.Tensor:
    """Reference CPU simulator matching SM90 FA4's per-stage BF16 output + FP32 LSE merge.

    Each CP stage evaluates exact softmax attention over its stage-local `(q_abs, k_abs)`
    pairs, rounds `stage_out` to BF16 (matching FA4's BF16 output contract), and merges
    stages in FP32 via logaddexp before casting the final rank output back to BF16.
    """
    seq_len, heads, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    full_out = torch.zeros_like(q)
    g_flat = group_ids.reshape(-1)

    for plan in plans:
        local_len = int(plan.local_valid_lengths[0])
        if local_len <= 0:
            continue
        local_abs = torch.cat(
            [
                torch.arange(r.start, r.end, dtype=torch.int64)
                for r in plan.local_row_ranges
                if isinstance(r, TokenRange) and r.size() > 0
            ]
        )
        accum_out = torch.zeros((heads, local_len, head_dim), dtype=torch.float32)
        accum_lse = torch.full((heads, local_len), float("-inf"), dtype=torch.float32)

        ordered_stages = sorted(
            plan.stage_plans,
            key=lambda s: (not s.is_local_stage, s.stage_index),
        )
        for stage in ordered_stages:
            if stage.q_len <= 0 or stage.k_len <= 0 or not stage.slices:
                continue
            q_local_idx = torch.cat(
                [
                    torch.arange(r.start, r.end, dtype=torch.int64)
                    for r in stage.owner_local_q_ranges
                    if r.size() > 0
                ]
            )
            q_abs = local_abs[q_local_idx]
            k_abs = torch.cat(
                [
                    torch.arange(r.start, r.end, dtype=torch.int64)
                    for r in stage.global_k_ranges
                    if r.size() > 0
                ]
            )
            q_s = q[q_abs].permute(1, 0, 2).float()
            k_s = k[k_abs].permute(1, 0, 2).float()
            v_s = v[k_abs].permute(1, 0, 2).float()

            allowed = (q_abs[:, None] >= k_abs[None, :]) & (
                g_flat[q_abs][:, None] == g_flat[k_abs][None, :]
            )
            # Model block-sparse FA4: compute each query row over only its active K
            # positions (FA4 skips all-masked K blocks and aligns group starts to k_block).
            stage_lse = torch.full(
                (heads, int(q_abs.numel())), float("-inf"), dtype=torch.float32
            )
            stage_out_bf16 = torch.zeros(
                (heads, int(q_abs.numel()), head_dim), dtype=torch.float32
            )
            for row_i in range(int(q_abs.numel())):
                active_k = torch.nonzero(allowed[row_i], as_tuple=False).reshape(-1)
                if int(active_k.numel()) == 0:
                    continue
                row_scores = (
                    torch.matmul(
                        q_s[:, row_i : row_i + 1, :],
                        k_s[:, active_k, :].transpose(-1, -2),
                    ).squeeze(1)
                    * scale
                )
                row_lse = torch.logsumexp(row_scores, dim=-1)
                row_probs = torch.exp(row_scores - row_lse.unsqueeze(-1))
                row_out = torch.matmul(
                    row_probs.unsqueeze(1), v_s[:, active_k, :]
                ).squeeze(1)
                stage_lse[:, row_i] = row_lse
                # Match FA4's BF16 per-stage output write before cross-stage LSE merge.
                stage_out_bf16[:, row_i, :] = row_out.to(dtype=torch.bfloat16).float()

            prev_out = accum_out[:, q_local_idx]
            prev_lse = accum_lse[:, q_local_idx]
            merged_lse = torch.logaddexp(prev_lse, stage_lse)
            both_neg_inf = torch.isneginf(prev_lse) & torch.isneginf(stage_lse)
            merged_lse = torch.where(
                both_neg_inf, torch.full_like(merged_lse, float("-inf")), merged_lse
            )
            prev_diff = torch.where(
                torch.isneginf(prev_lse) & torch.isneginf(merged_lse),
                torch.full_like(prev_lse, float("-inf")),
                prev_lse - merged_lse,
            )
            stage_diff = torch.where(
                torch.isneginf(stage_lse) & torch.isneginf(merged_lse),
                torch.full_like(stage_lse, float("-inf")),
                stage_lse - merged_lse,
            )
            accum_out[:, q_local_idx] = (
                torch.exp(prev_diff).unsqueeze(-1) * prev_out
                + torch.exp(stage_diff).unsqueeze(-1) * stage_out_bf16
            )
            accum_lse[:, q_local_idx] = merged_lse

        full_out[local_abs] = accum_out.to(dtype=torch.bfloat16).permute(1, 0, 2)
    return full_out


@pytest.mark.parametrize("n_datums", [1, 2, 3, 4, 5, 6, 7, 8, 12, 32])
def test_packed_sub_block_independent_trees_stay_intact_with_zero_remote_stages(
    n_datums: int,
) -> None:
    """Packed <block_size independent trees never split mid-datum across CP ranks.

    Reproduces the p15 `(2, 72)` / `(3, 72)` root cause where blind
    `valid_tokens // cp_size` chunking sliced 71-token datums across 2-3 CP
    ranks and injected bogus remote KV fetches + BF16 cross-stage LSE merges.
    """
    dlen = 71
    cp_size = 4
    group_ids, parent_ids = _packed_independent_trees([dlen] * n_datums)
    spec = build_prefix_tree_attention_spec(group_ids=group_ids, parent_ids=parent_ids)
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=cp_size)

    _, chunk_ranges, owners, _ = rt._runtime_plan_assignment(
        spec, topology=topo, config=cfg
    )
    # Every chunk starts and ends cleanly on a datum boundary.
    assert all(r.start % dlen == 0 and r.end % dlen == 0 for r in chunk_ranges)
    if n_datums < cp_size:
        assert owners == tuple(range(n_datums))

    plans = rt._build_runtime_plan(
        spec,
        topology=topo,
        config=cfg,
        original_seq_len=n_datums * dlen,
    )
    # Zero remote stages on every rank for all independent sub-block tree counts.
    for plan in plans:
        active_remote = [
            s
            for s in plan.stage_plans
            if not s.is_local_stage and s.q_len > 0 and s.k_len > 0 and s.slices
        ]
        assert active_remote == []
        # Each rank owns an integer number of whole datums.
        assert plan.local_valid_lengths[0] % dlen == 0

    if n_datums < cp_size:
        assert [p.local_valid_lengths[0] for p in plans] == [dlen] * n_datums + [0] * (
            cp_size - n_datums
        )
    else:
        assert min(p.local_valid_lengths[0] for p in plans) >= dlen


@pytest.mark.parametrize("n_datums", [2, 3, 5, 6, 7])
def test_bf16_cp_attention_packed_sub_block_trees_match_solo_bit_exact(
    n_datums: int,
) -> None:
    """Numerical regression: packed sub-block trees match solo execution bit-for-bit in BF16."""
    dlen = 71
    cp_size = 4
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=cp_size)

    gen = torch.Generator().manual_seed(2026 + n_datums)
    q = torch.randn((n_datums * dlen, 4, 64), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((n_datums * dlen, 4, 64), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((n_datums * dlen, 4, 64), generator=gen, dtype=torch.bfloat16)

    group_ids, parent_ids = _packed_independent_trees([dlen] * n_datums)
    packed_spec = build_prefix_tree_attention_spec(
        group_ids=group_ids, parent_ids=parent_ids
    )
    packed_plans = rt._build_runtime_plan(
        packed_spec,
        topology=topo,
        config=cfg,
        original_seq_len=n_datums * dlen,
    )
    packed_out = _simulate_cp_attention_bf16(
        q=q, k=k, v=v, group_ids=group_ids, plans=packed_plans
    )

    solo_g, solo_p = _packed_independent_trees([dlen])
    solo_spec = build_prefix_tree_attention_spec(group_ids=solo_g, parent_ids=solo_p)
    solo_plans = rt._build_runtime_plan(
        solo_spec,
        topology=topo,
        config=cfg,
        original_seq_len=dlen,
    )
    for datum_idx in range(n_datums):
        lo, hi = datum_idx * dlen, (datum_idx + 1) * dlen
        solo_out = _simulate_cp_attention_bf16(
            q=q[lo:hi], k=k[lo:hi], v=v[lo:hi], group_ids=solo_g, plans=solo_plans
        )
        assert torch.equal(packed_out[lo:hi], solo_out), (
            f"datum {datum_idx} in ({n_datums}x{dlen}) diverged from solo execution"
        )


def test_bf16_cp_stage_split_demonstrates_lse_merge_rounding_drift() -> None:
    """Verify why moving a CP split boundary introduces BF16 attention drift.

    Splitting one 128-token sequence across CP=4 (`r0=[0..32)`, `r1=[32..64)`, ...)
    matches a single-rank 71-token prefix bit-for-bit on `[0..32)` (rank 0, 0 remote
    stages) while diverging on `[32..71)` (rank 1, BF16 per-stage rounding + merge),
    reproducing the exact `first_neq=32` breakpoint observed in live `p16_stark.json`.
    """
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=4)
    gen = torch.Generator().manual_seed(42)
    q128 = torch.randn((128, 4, 64), generator=gen, dtype=torch.bfloat16)
    k128 = torch.randn((128, 4, 64), generator=gen, dtype=torch.bfloat16)
    v128 = torch.randn((128, 4, 64), generator=gen, dtype=torch.bfloat16)

    g71, p71 = _packed_independent_trees([71])
    plans71 = rt._build_runtime_plan(
        build_prefix_tree_attention_spec(group_ids=g71, parent_ids=p71),
        topology=topo,
        config=cfg,
        original_seq_len=71,
    )
    out71 = _simulate_cp_attention_bf16(
        q=q128[:71], k=k128[:71], v=v128[:71], group_ids=g71, plans=plans71
    )

    g128, p128 = _packed_independent_trees([128])
    plans128 = rt._build_runtime_plan(
        build_prefix_tree_attention_spec(group_ids=g128, parent_ids=p128),
        topology=topo,
        config=cfg,
        original_seq_len=128,
    )
    out128 = _simulate_cp_attention_bf16(
        q=q128, k=k128, v=v128, group_ids=g128, plans=plans128
    )

    # Rank 0 prefix [0..32) has zero remote stages in both runs -> bit-exact.
    assert torch.equal(out71[:32], out128[:32])
    # Rank 1 tokens [32..71) cross a CP attention split -> non-zero BF16 stage rounding.
    tail_diff = (out71[32:].float() - out128[32:71].float()).abs()
    assert float(tail_diff.max()) > 0.0


def test_tree_aligned_chunking_never_straddles_independent_trees_and_respects_budget() -> (
    None
):
    """Multi-tree packs keep tree boundaries clean across short, mixed, long, and high-count shapes."""
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=4)

    # (2, 143): neither tree straddles the boundary at 143; splits cleanly as 72+71 and 72+71.
    g2, p2 = _packed_independent_trees([143, 143])
    spec2 = build_prefix_tree_attention_spec(group_ids=g2, parent_ids=p2)
    _, chunks2, owners2, _ = rt._runtime_plan_assignment(
        spec2, topology=topo, config=cfg
    )
    assert chunks2 == (
        TokenRange(0, 72),
        TokenRange(72, 143),
        TokenRange(143, 215),
        TokenRange(215, 286),
    )
    assert owners2 == (0, 1, 2, 3)

    # Mixed [71, 200, 71, 500] and long non-512-aligned [10000, 10000]: zero straddling chunks.
    for lengths in ([71, 200, 71, 500], [10_000, 10_000], [32] * 500):
        g, p = _packed_independent_trees(lengths)
        spec = build_prefix_tree_attention_spec(group_ids=g, parent_ids=p)
        _, chunks, _, _ = rt._runtime_plan_assignment(spec, topology=topo, config=cfg)
        boundaries = {0}
        cursor = 0
        for length in lengths:
            cursor += length
            boundaries.add(cursor)
        for chunk in chunks:
            # Either the chunk lies completely inside one tree, or both endpoints are tree boundaries.
            inside_one_tree = False
            start_cursor = 0
            for length in lengths:
                end_cursor = start_cursor + length
                if chunk.start >= start_cursor and chunk.end <= end_cursor:
                    inside_one_tree = True
                    break
                start_cursor = end_cursor
            assert inside_one_tree or (
                chunk.start in boundaries and chunk.end in boundaries
            ), f"chunk {chunk} straddled an independent tree boundary in {lengths[:8]}"
        if len(lengths) == 500:
            # Budget coalescing caps chunk count for large tiny-tree batches.
            assert len(chunks) <= cfg.planner_chunk_budget_base + 4 * (
                cfg.planner_chunk_budget_per_cp_rank
            )
            assert len(chunks) >= 4


@pytest.mark.parametrize(
    ("seq_len", "expected_counts"),
    [
        (128, (32, 32, 32, 32)),
        (159, (40, 40, 40, 39)),
        (199, (50, 50, 50, 49)),
        (284, (71, 71, 71, 71)),
    ],
)
def test_single_sequence_subdivision_eliminates_tiny_remainder_chunk(
    seq_len: int,
    expected_counts: tuple[int, ...],
) -> None:
    """Single sequences < cp*chunk_size divide cleanly via divmod without a 1..3-token tail chunk."""
    g, p = _packed_independent_trees([seq_len])
    spec = build_prefix_tree_attention_spec(group_ids=g, parent_ids=p)
    plans = rt._build_runtime_plan(
        spec,
        topology=ParallelTopology(cp=4),
        config=_qwen27b_cp_config(),
        original_seq_len=seq_len,
    )
    assert tuple(plan.local_valid_lengths[0] for plan in plans) == expected_counts


def test_chunk_pair_program_matches_between_tree_and_slice_fallback_on_nonuniform_chunks() -> (
    None
):
    """Non-uniform tree-aligned chunk_ranges produce bit-exact pair matrices on both planner paths."""
    lengths = [71, 71, 200, 71, 150]
    g, p = _packed_independent_trees(lengths)
    spec_fast = build_prefix_tree_attention_spec(group_ids=g, parent_ids=p)
    ref_row = PackedRowAttentionSpec(
        row_index=0,
        valid_tokens=sum(lengths),
        slices=tuple(spec_fast.rows[0].slices),
        tree_row=None,
    )
    spec_ref = PackedBatchAttentionSpec(rows=(ref_row,))
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=4)

    _, cr_fast, own_fast, wav_fast = rt._runtime_plan_assignment(
        spec_fast, topology=topo, config=cfg
    )
    _, cr_ref, own_ref, wav_ref = rt._runtime_plan_assignment(
        spec_ref, topology=topo, config=cfg
    )
    assert cr_fast == cr_ref
    assert own_fast == own_ref
    assert wav_fast == wav_ref

    pm_fast, qw_fast = rt._build_chunk_pair_program(
        spec_fast.rows[0], chunk_ranges=cr_fast
    )
    pm_ref, qw_ref = rt._build_chunk_pair_program(ref_row, chunk_ranges=cr_ref)
    assert torch.equal(pm_fast, pm_ref)
    assert qw_fast == qw_ref


@pytest.mark.parametrize("n_datums", [2, 3, 4, 5, 6, 7, 8, 12, 32])
def test_gdn_cp_planner_colocates_independent_trees_with_zero_cross_rank_exchange(
    n_datums: int,
) -> None:
    """GDN CP planner co-locates attention-balanced independent trees with zero all-to-alls."""
    pytest.importorskip("triton")
    from art.megatron.gdn.gdn_prefix_tree import (
        GdnPlannerConfig,
        build_gdn_global_execution_decision,
        materialize_gdn_rank_execution_plan,
        parse_gdn_prefix_tree_segments,
    )

    dlen = 71
    cp_size = 4
    group_ids, parent_ids = _packed_independent_trees([dlen] * n_datums)
    spec = build_prefix_tree_attention_spec(group_ids=group_ids, parent_ids=parent_ids)
    cfg = _qwen27b_cp_config()
    topo = ParallelTopology(cp=cp_size)

    _, chunk_ranges, owners, _ = rt._runtime_plan_assignment(
        spec, topology=topo, config=cfg
    )
    layout = rt._build_runtime_token_layout_index(
        chunk_ranges=chunk_ranges, owners=owners, cp_size=cp_size
    )
    gdn_spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
    gdn_cfg = GdnPlannerConfig.from_model_shape(
        hidden_size=5120,
        tensor_model_parallel_size=1,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    decision = build_gdn_global_execution_decision(
        gdn_spec,
        cp_size=cp_size,
        attention_token_layout_index=layout,
        planner_config=gdn_cfg,
    )

    assert decision.cross_rank_token_count == 0
    assert decision.gdn_token_counts_by_rank == layout.token_counts_by_rank
    for rank in range(cp_size):
        rank_plan = materialize_gdn_rank_execution_plan(
            gdn_spec,
            decision,
            device="cpu",
            cp_rank=rank,
            planner_config=gdn_cfg,
        )
        assert rank_plan.attention_to_gdn is not None
        assert rank_plan.attention_to_gdn.cross_rank_token_count == 0


def _fused_adapter_cases() -> list[tuple[list[list[int]], int]]:
    cases = [
        ([[512], [72, 72]], 4),
        ([[72, 72], [512]], 4),
        ([[129], [72, 72, 72]], 4),
        ([[72] * 3, [72] * 3, [300]], 4),
        ([[64, 64], [700]], 4),
        ([[700], [64, 64]], 2),
    ]
    rng = random.Random(0)
    lengths = (8, 33, 64, 72, 97, 129, 137, 256, 300, 512, 704, 1024)
    for _ in range(300):
        adapters = [
            [rng.choice(lengths) for _ in range(rng.randint(1, 4))]
            for _ in range(rng.randint(2, 4))
        ]
        cases.append((adapters, rng.choice((2, 4))))
    return cases


@pytest.mark.parametrize(("adapters", "cp_size"), _fused_adapter_cases())
def test_fused_gdn_emits_local_positions_in_packed_adapter_order(
    adapters: list[list[int]], cp_size: int
) -> None:
    pytest.importorskip("triton")
    from art.megatron.gdn import gdn_prefix_tree as gdn

    groups, parents = _packed_independent_trees([n for rows in adapters for n in rows])
    spec = build_prefix_tree_attention_spec(group_ids=groups, parent_ids=parents)
    config = ContextParallelConfig(
        attention_sparse_block_size=(128, 64),
        planner_owned_token_ms=estimate_owned_token_ms(
            hidden_size=2048, ffn_hidden_size=512, tensor_parallel_size=1
        ),
    )
    _, chunks, owners, _ = rt._runtime_plan_assignment(
        spec, topology=ParallelTopology(cp=cp_size), config=config
    )
    attention = rt._build_runtime_token_layout_index(
        chunk_ranges=chunks, owners=owners, cp_size=cp_size
    )
    decision = gdn.build_gdn_global_execution_decision(
        gdn.parse_gdn_prefix_tree_segments(groups, parents),
        cp_size=cp_size,
        attention_token_layout_index=attention,
        planner_config=gdn.GdnPlannerConfig.from_model_shape(
            hidden_size=2048,
            tensor_model_parallel_size=1,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        ),
    )

    transferred = 0
    covered: set[int] = set()
    for rank, ranges in enumerate(decision.gdn_ranges_by_rank_by_position):
        # Source order keeps every adapter contiguous. Rebased local offsets
        # must address the same tokens in bucket gathers and layout exchange.
        previous_end = 0
        local_offset = 0
        for start, end, offset in ranges:
            assert previous_end <= start < end <= groups.numel()
            assert offset == local_offset
            previous_end = end
            local_offset += end - start
        assert local_offset == decision.gdn_token_counts_by_rank[rank]
        positions = set(gdn._tokens_from_rank_ranges(ranges))
        assert covered.isdisjoint(positions)
        covered.update(positions)
        local_attention = gdn._tokens_from_rank_ranges(
            attention.ownership_ranges_by_rank[rank]
        )
        transferred += len(positions.difference(local_attention))
    assert len(covered) == groups.numel()
    assert decision.cross_rank_token_count == transferred


def test_gdn_cp_planner_still_rebalances_skewed_attention_ownership() -> None:
    """Round-robin + target_rank_load floor still spreads skewed single-rank roots across CP."""
    pytest.importorskip("triton")
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.gdn.gdn_prefix_tree import (
        GdnPlannerConfig,
        build_gdn_global_execution_decision,
        parse_gdn_prefix_tree_segments,
    )

    dlen = 100
    group_ids, parent_ids = _packed_independent_trees([dlen] * 4)
    gdn_spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
    # Pathological skewed attention layout putting all 400 tokens on rank 0.
    skewed_layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(((0, 400, 0),), (), (), ()),
        token_counts_by_rank=(400, 0, 0, 0),
    )
    decision = build_gdn_global_execution_decision(
        gdn_spec,
        cp_size=4,
        attention_token_layout_index=skewed_layout,
        planner_config=GdnPlannerConfig(),
    )
    assert decision.gdn_token_counts_by_rank == (100, 100, 100, 100)
