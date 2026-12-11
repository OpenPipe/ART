from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from art.megatron.inkling2.flex_attention import (
    _eager_relative_sink_attention,
    _get_or_create_block_mask,
    _plan_flex_head_chunks,
    raise_recompile_limits,
)
from art.megatron.inkling2.ops import (
    attn_res_mix,
    build_prefix_tree_sconv_plan,
    compute_prefix_tree_ancestors_and_depths,
    dynamic_short_conv,
    l2_clip,
    message_gate,
    situ_and_mul,
    static_short_conv,
)
from art.megatron.inkling2.prefix_tree import (
    _build_segment_ancestor_tables,
    build_inkling2_context_parallel_state,
    build_inkling2_prefix_tree_state,
)


def test_ops_math_and_prefix_tree_sconv_isolation() -> None:
    torch.manual_seed(0)
    g = torch.tensor([[8.0, -3.0]])
    u = torch.tensor([[10.0, 2.0]])
    actual = situ_and_mul(torch.cat((g, u), dim=-1), 4.0, 25.0)
    expected = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (
        25.0 * torch.tanh(u / 25.0)
    )
    assert torch.allclose(actual, expected, atol=1e-6)

    v = torch.tensor([[30.0, 40.0]])
    clipped = l2_clip(v, 10.0)
    assert torch.allclose(clipped, torch.tensor([[6.0, 8.0]]), atol=1e-5)

    sources = [torch.randn(2, 1, 8), torch.randn(2, 1, 8)]
    queries = torch.randn(2, 8)
    mixed = attn_res_mix(sources, queries, normalize_values=True)
    assert mixed.shape == (2, 2, 1, 8)
    assert mixed.dtype == torch.float32

    h = torch.randn(3, 1, 8, dtype=torch.bfloat16)
    m = torch.randn(3, 1, 8, dtype=torch.bfloat16)
    blended = message_gate(
        h,
        m,
        torch.randn(4, 16, dtype=torch.bfloat16),
        torch.randn(8, 4, dtype=torch.bfloat16),
        torch.randn(8, 4, dtype=torch.bfloat16),
    )
    assert blended.shape == h.shape

    group_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2]], dtype=torch.int64)
    parent_ids = torch.tensor([[-1, -1, -1, -1, 0, 0, 0, 0, 0, 0]], dtype=torch.int64)
    parent_tok, depths, _ = compute_prefix_tree_ancestors_and_depths(
        group_ids[0], parent_ids[0]
    )
    assert depths == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6]
    assert parent_tok[7] == 3

    plan, positions = build_prefix_tree_sconv_plan(
        group_ids=group_ids,
        parent_ids=parent_ids,
        width=4,
        device=torch.device("cpu"),
    )
    x = torch.randn(10, 1, 8)
    w = torch.randn(8, 4)
    out_tree = static_short_conv(x, w, positions, halo=plan)

    x_b = torch.cat((x[:4], x[7:10]), dim=0)
    pos_b = torch.arange(7, dtype=torch.int64).unsqueeze(1)
    out_b_ref = static_short_conv(x_b, w, pos_b)
    assert torch.allclose(out_tree[7:10], out_b_ref[4:7], atol=1e-6)

    dyn_w = torch.randn(10, 1, 2, 4)
    dyn_b_w = torch.cat((dyn_w[:4], dyn_w[7:10]), dim=0)
    stat_w = torch.randn(4, 8)
    out_dyn_tree = dynamic_short_conv(x, stat_w, dyn_w, positions, halo=plan)
    out_dyn_ref = dynamic_short_conv(x_b, stat_w, dyn_b_w, pos_b)
    assert torch.allclose(out_dyn_tree[7:10], out_dyn_ref[4:7], atol=1e-6)


def test_prefix_tree_self_parent_multi_root_and_attention_isolation() -> None:
    group_ids = torch.tensor(
        [[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3]], dtype=torch.int64
    )
    parent_tok, depths, roots = compute_prefix_tree_ancestors_and_depths(
        group_ids[0], parent_ids[0]
    )
    assert depths == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 0, 1, 2, 3]
    assert parent_tok[0] == -1 and parent_tok[10] == -1
    assert parent_tok[4] == 3 and parent_tok[7] == 3
    assert set(roots) == {0, 3}

    state = build_inkling2_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
    )
    anc = state.is_ancestor[0]
    assert bool(anc[1, 0]) and bool(anc[2, 0])
    assert not bool(anc[1, 2]) and not bool(anc[2, 1])
    assert not bool(anc[3, 0]) and not bool(anc[0, 3]) and bool(anc[3, 3])

    torch.manual_seed(42)
    s_len, b_sz, hq, hkv, d_head, ext = 14, 1, 4, 2, 8, 16
    q = torch.randn(s_len, b_sz, hq, d_head)
    k = torch.randn(s_len, b_sz, hkv, d_head)
    v = torch.randn(s_len, b_sz, hkv, d_head)
    rel = torch.randn(b_sz, hq, s_len, ext)
    sink = torch.randn(b_sz, hq, s_len)

    out_base = _eager_relative_sink_attention(
        q,
        k,
        v,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    k_mut, v_mut = k.clone(), v.clone()
    k_mut[7:] += 10.0
    v_mut[7:] -= 10.0
    out_mut = _eager_relative_sink_attention(
        q,
        k_mut,
        v_mut,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    assert torch.equal(out_base[4:7], out_mut[4:7])

    # static_short_conv on self-parented multi-root fixture isolates root 3 (indices 10..13)
    # from sibling branches 1 (4..6) and 2 (7..9).
    x = torch.randn(s_len, b_sz, 8)
    w = torch.randn(8, 4)
    out_conv = static_short_conv(x, w, state.positions, halo=state.sconv_plan)
    pos_root3 = torch.arange(4, dtype=torch.int64).unsqueeze(1)
    out_root3_ref = static_short_conv(x[10:14], w, pos_root3)
    assert torch.allclose(out_conv[10:14], out_root3_ref, atol=1e-6)
    x_branch_mut = x.clone()
    x_branch_mut[4:10] += 50.0
    out_conv_mut = static_short_conv(
        x_branch_mut, w, state.positions, halo=state.sconv_plan
    )
    assert torch.equal(out_conv[10:14], out_conv_mut[10:14])


def test_prefix_tree_terminal_padding_isolation_and_invalid_trees() -> None:
    # Terminal padding repeats root (0, -1) after child (1, 0): must NOT get dense_id=0.
    group_ids = torch.tensor([[0, 0, 0, 1, 1, 0, 0]], dtype=torch.int64)
    parent_ids = torch.tensor([[-1, -1, -1, 0, 0, -1, -1]], dtype=torch.int64)
    state = build_inkling2_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
    )
    assert state.q_seg_ids[0].tolist() == [0, 0, 0, 1, 1, -1, -1]
    assert state.kv_seg_ids[0].tolist() == [0, 0, 0, 1, 1, -1, -1]
    assert state.q_depths[0].tolist() == [0, 1, 2, 3, 4, 0, 0]
    assert (state.sconv_plan.lag_sources[:, 5:, 0] == -1).all()

    torch.manual_seed(17)
    s_len, b_sz, hq, hkv, d_head, ext = 7, 1, 4, 2, 8, 16
    q = torch.randn(s_len, b_sz, hq, d_head)
    k = torch.randn(s_len, b_sz, hkv, d_head)
    v = torch.randn(s_len, b_sz, hkv, d_head)
    rel = torch.randn(b_sz, hq, s_len, ext)
    sink = torch.randn(b_sz, hq, s_len)
    out_a = _eager_relative_sink_attention(
        q,
        k,
        v,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    k_pad_mut, v_pad_mut = k.clone(), v.clone()
    k_pad_mut[5:] += 1000.0
    v_pad_mut[5:] -= 1000.0
    out_b = _eager_relative_sink_attention(
        q,
        k_pad_mut,
        v_pad_mut,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    assert torch.equal(out_a[:5], out_b[:5])

    # Duplicate non-contiguous group_id run must raise ValueError.
    with pytest.raises(ValueError, match="contiguous group runs"):
        build_inkling2_prefix_tree_state(
            group_ids=torch.tensor([[0, 0, 1, 1, 0, 0]], dtype=torch.int64),
            parent_ids=torch.tensor([[0, 0, 0, 0, 0, 0]], dtype=torch.int64),
            device=torch.device("cpu"),
        )

    # Missing parent_id must raise ValueError.
    with pytest.raises(ValueError, match="missing parent"):
        build_inkling2_prefix_tree_state(
            group_ids=torch.tensor([[0, 0, 1, 1]], dtype=torch.int64),
            parent_ids=torch.tensor([[0, 0, 99, 99]], dtype=torch.int64),
            device=torch.device("cpu"),
        )


def test_sconv_plan_shift_masks_without_nan_leakage() -> None:
    # Lagged index -1 must yield exact 0.0 even when extended[0] holds NaN.
    for batch in (1, 2):
        group_ids = torch.tensor(
            [[0, 0, 0, 1, 1]] * batch,
            dtype=torch.int64,
        )
        parent_ids = torch.tensor(
            [[0, 0, 0, 1, 1]] * batch,
            dtype=torch.int64,
        )
        plan, _ = build_prefix_tree_sconv_plan(
            group_ids=group_ids,
            parent_ids=parent_ids,
            width=4,
            device=torch.device("cpu"),
        )
        x = torch.ones(5, batch, 4, dtype=torch.float32)
        x[0] = float("nan")
        shifted = plan.shift(x, x, lag=1)
        # Token 0 (root 0) and token 3 (root 1) have lag_source == -1 -> must be 0.0, not NaN.
        assert torch.equal(shifted[0], torch.zeros(batch, 4))
        assert torch.equal(shifted[3], torch.zeros(batch, 4))
        assert not torch.isnan(shifted[3]).any()


def test_cp_sconv_and_local_kv_halo_and_ownership_signature() -> None:
    group_ids = torch.tensor(
        [[0] * 10 + [1] * 6 + [2] * 6],
        dtype=torch.int64,
    )
    parent_ids = torch.tensor(
        [[0] * 10 + [0] * 6 + [0] * 6],
        dtype=torch.int64,
    )
    # Split A: rank 0 owns [0..10), rank 1 owns [10..22) (branch 1 & 2 both need root 0 tail!).
    layout_a = SimpleNamespace(
        token_counts_by_rank=(10, 12),
        ownership_ranges_by_rank=(
            ((0, 10, 0),),
            ((10, 22, 0),),
        ),
    )
    cp_r0 = SimpleNamespace(
        cp_group=object(),
        rank_plan=SimpleNamespace(rank=0, token_layout_index=layout_a),
    )
    cp_r1 = SimpleNamespace(
        cp_group=object(),
        rank_plan=SimpleNamespace(rank=1, token_layout_index=layout_a),
    )
    st0 = build_inkling2_context_parallel_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        context_parallel_state=cp_r0,
        device=torch.device("cpu"),
        sconv_width=4,
        sliding_window=6,
    )
    st1 = build_inkling2_context_parallel_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        context_parallel_state=cp_r1,
        device=torch.device("cpu"),
        sconv_width=4,
        sliding_window=6,
    )
    # For sconv_width=4 (max_lag=3), rank 1 needs root 0's last 3 tokens (7, 8, 9) from rank 0.
    assert st0.sconv_plan.send_splits == (0, 3)
    assert st0.sconv_plan.send_indices is not None
    assert st0.sconv_plan.send_indices.tolist() == [7, 8, 9]
    assert st1.sconv_plan.recv_splits == (3, 0)
    # Local KV halo with sliding_window=6 (max_lag=5) transfers tokens 5..9 from rank 0 to rank 1.
    assert st0.local_kv_plan is not None and st1.local_kv_plan is not None
    assert st0.local_kv_plan.send_splits == (0, 5)
    assert st0.local_kv_plan.send_indices.tolist() == [5, 6, 7, 8, 9]
    assert st1.local_kv_plan.recv_splits == (5, 0)
    assert st1.local_kv_plan.kv_depths[0, 12:].tolist() == [5, 6, 7, 8, 9]

    # Split B has identical token_counts_by_rank=(10, 12), local_padded=12, s_global=22,
    # group_ids, parent_ids, rank=1, cp_size=2, but DIFFERENT ownership_ranges_by_rank!
    layout_b = SimpleNamespace(
        token_counts_by_rank=(10, 12),
        ownership_ranges_by_rank=(
            ((0, 6, 0), (16, 20, 6)),
            ((6, 16, 0), (20, 22, 10)),
        ),
    )
    cp_r1_b = SimpleNamespace(
        cp_group=object(),
        rank_plan=SimpleNamespace(rank=1, token_layout_index=layout_b),
    )
    st1_b = build_inkling2_context_parallel_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        context_parallel_state=cp_r1_b,
        device=torch.device("cpu"),
        sconv_width=4,
        sliding_window=6,
    )
    assert st1.structure_signature != st1_b.structure_signature


def test_raise_recompile_limits_overrides_existing_user_override() -> None:
    import torch._dynamo

    cfg: Any = torch._dynamo.config
    prev_limit = cfg.recompile_limit
    prev_accum = cfg.accumulated_recompile_limit
    entries = getattr(cfg, "_config", {})
    prev_def_limit = (
        entries["recompile_limit"].default if "recompile_limit" in entries else None
    )
    prev_def_accum = (
        entries["accumulated_recompile_limit"].default
        if "accumulated_recompile_limit" in entries
        else None
    )
    try:
        cfg.recompile_limit = 256
        cfg.accumulated_recompile_limit = 256
        raise_recompile_limits()
        assert int(cfg.recompile_limit) >= 512
        assert int(cfg.accumulated_recompile_limit) >= 8192
    finally:
        cfg.recompile_limit = prev_limit
        cfg.accumulated_recompile_limit = prev_accum
        if prev_def_limit is not None:
            entries["recompile_limit"].default = prev_def_limit
        if prev_def_accum is not None:
            entries["accumulated_recompile_limit"].default = prev_def_accum


def test_uneven_cp_state_sizing_and_full_kv_all_to_all_plan() -> None:
    group_ids = torch.tensor(
        [[0] * 640 + [1] * 432 + [2] * 760 + [3] * 728], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0] * 640 + [0] * 432 + [0] * 760 + [3] * 728], dtype=torch.int64
    )
    layout_index = SimpleNamespace(
        token_counts_by_rank=(1072, 1488),
        ownership_ranges_by_rank=(
            ((0, 640, 0), (640, 1072, 640)),
            ((1072, 1832, 0), (1832, 2560, 760)),
        ),
    )

    for rank, valid_len, padded_len in ((0, 1072, 1152), (1, 1488, 1536)):
        cp_state = SimpleNamespace(
            cp_group=object(),
            rank_plan=SimpleNamespace(rank=rank, token_layout_index=layout_index),
        )
        state = build_inkling2_context_parallel_state(
            group_ids=group_ids,
            parent_ids=parent_ids,
            context_parallel_state=cp_state,
            device=torch.device("cpu"),
            input_pos=torch.zeros((1, padded_len), dtype=torch.int64),
        )
        assert state.q_depths.shape == (1, padded_len)
        assert state.q_seg_ids.shape == (1, padded_len)
        assert state.positions.shape == (padded_len, 1)
        assert (state.q_seg_ids[0, valid_len:] == -1).all()
        assert state.full_kv_plan is not None
        assert state.full_kv_plan.mode == "all_gather"
        assert state.full_kv_plan.send_splits == (valid_len, valid_len)
        assert state.full_kv_plan.recv_splits == (1072, 1488)
        assert state.full_kv_plan.gather_order is not None
        assert state.full_kv_plan.gather_order.shape == (2560,)
        assert torch.equal(
            state.full_kv_plan.gather_order, torch.arange(2560, dtype=torch.int64)
        )


@pytest.mark.parametrize(
    "case", ["branching_unpadded", "branching_padded", "single_group_padded"]
)
def test_sparse_block_mask_matches_dense_oracle(case: str) -> None:
    if case == "branching_unpadded":
        kv_len, q_len = 640, 384
        group_ids = torch.tensor(
            [[0] * 160 + [1] * 160 + [2] * 160 + [3] * 160], dtype=torch.int64
        )
        parent_ids = torch.tensor(
            [[0] * 160 + [0] * 160 + [0] * 160 + [3] * 160], dtype=torch.int64
        )
        q_slice = torch.cat((torch.arange(64, 256), torch.arange(384, 576)))
    elif case == "branching_padded":
        kv_len, q_len = 512, 512
        group_ids = torch.tensor(
            [[0] * 140 + [1] * 120 + [2] * 110 + [3] * 95 + [-1] * 47],
            dtype=torch.int64,
        )
        parent_ids = torch.tensor(
            [[0] * 140 + [0] * 120 + [1] * 110 + [3] * 95 + [-1] * 47],
            dtype=torch.int64,
        )
        q_slice = torch.arange(q_len)
    else:
        kv_len, q_len = 512, 512
        group_ids = torch.tensor([[0] * 465 + [-1] * 47], dtype=torch.int64)
        parent_ids = torch.tensor([[0] * 465 + [-1] * 47], dtype=torch.int64)
        q_slice = torch.arange(q_len)

    depths, seg_ids, is_ancestor, sig = _build_segment_ancestor_tables(
        group_ids, parent_ids
    )
    assert int(q_slice.numel()) == q_len
    q_depths = depths[:, q_slice]
    q_seg_ids = seg_ids[:, q_slice]

    block = 128
    qb_cnt, kb_cnt = q_len // block, kv_len // block
    for window in (None, 128, 256, 1024):
        mask = _get_or_create_block_mask(
            q_depths=q_depths,
            kv_depths=depths,
            q_seg_ids=q_seg_ids,
            kv_seg_ids=seg_ids,
            is_ancestor=is_ancestor,
            window=window,
            cache={},
            cache_key=(case, sig, window, q_len, kv_len),
        )
        dist = q_depths[0, :, None] - depths[0, None, :]
        qs = q_seg_ids[0, :, None]
        ks = seg_ids[0, None, :]
        anc = is_ancestor[0, qs.clamp(min=0), ks.clamp(min=0)]
        vis = (qs >= 0) & (ks >= 0) & anc & (dist >= 0)
        if window is not None:
            vis = vis & (dist < window)
        vis_blocks = vis.view(qb_cnt, block, kb_cnt, block)
        oracle_any = vis_blocks.any(dim=(1, 3))
        oracle_full = vis_blocks.all(dim=(1, 3))

        got_partial = torch.zeros((qb_cnt, kb_cnt), dtype=torch.bool)
        got_full = torch.zeros((qb_cnt, kb_cnt), dtype=torch.bool)
        for qb in range(qb_cnt):
            n_p = int(mask.kv_num_blocks[0, 0, qb].item())
            for k in mask.kv_indices[0, 0, qb, :n_p].tolist():
                got_partial[qb, int(k)] = True
            assert mask.full_kv_num_blocks is not None
            assert mask.full_kv_indices is not None
            n_f = int(mask.full_kv_num_blocks[0, 0, qb].item())
            for k in mask.full_kv_indices[0, 0, qb, :n_f].tolist():
                got_full[qb, int(k)] = True

        assert not bool((got_partial & got_full).any())
        assert bool((~oracle_any | got_partial | got_full).all()), f"missed w={window}"
        assert bool((~got_full | oracle_full).all()), f"unsafe full w={window}"

        recon = torch.zeros((q_len, kv_len), dtype=torch.bool)
        q_idx_all = torch.arange(q_len)
        k_idx_all = torch.arange(kv_len)
        for qb in range(qb_cnt):
            qs_sl = slice(qb * block, (qb + 1) * block)
            for kb in range(kb_cnt):
                ks_sl = slice(kb * block, (kb + 1) * block)
                if got_full[qb, kb]:
                    recon[qs_sl, ks_sl] = True
                elif got_partial[qb, kb]:
                    recon[qs_sl, ks_sl] = mask.mask_mod(
                        0, 0, q_idx_all[qs_sl, None], k_idx_all[None, ks_sl]
                    )
        assert torch.equal(recon, vis), f"reconstructed mask mismatch w={window}"


def test_plan_flex_head_chunks_prevents_int32_stride_overflow() -> None:
    for n_q, n_kv in ((24, 8), (48, 8)):
        for pad_q_len in (2560, 65536, 131072, 262144):
            chunks = _plan_flex_head_chunks(
                batch=1,
                n_q=n_q,
                n_kv=n_kv,
                pad_q_len=pad_q_len,
                extent=1024,
            )
            covered_q = [h for q0, q1, _, _ in chunks for h in range(q0, q1)]
            assert covered_q == list(range(n_q))
            shapes = {(q1 - q0, kv1 - kv0) for q0, q1, kv0, kv1 in chunks}
            assert len(shapes) == 1
            for q0, q1, kv0, kv1 in chunks:
                assert (q1 - q0) % (kv1 - kv0) == 0
                assert (q1 - q0) * pad_q_len * 1024 <= (1 << 30)
