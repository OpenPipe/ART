"""CPU unit tests for Inkling 2 ops, prefix-tree state, CP exchange plans, and FlexAttention masks."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from art.megatron.inkling2.flex_attention import (
    _eager_relative_sink_attention,
    _get_or_create_block_mask,
    _plan_flex_head_chunks,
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

    v = torch.tensor([[30.0, 40.0]])  # norm=50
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

    # Prefix-tree sconv: root [0..3], branch A [4..6] parent=0, branch B [7..9] parent=0.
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
    """Canonical self-parented roots (`parent_id == group_id`) must never spin or leak."""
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


def test_uneven_cp_state_sizing_and_full_kv_all_to_all_plan() -> None:
    """CP > 1 must size per-rank buffers to local_padded and all-to-all uneven valid_counts."""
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


def test_sparse_block_mask_matches_dense_oracle() -> None:
    """Sparse BlockMask.from_kv_blocks must match dense mask_mod across windows & Q!=KV."""
    kv_len, q_len = 640, 384
    group_ids = torch.tensor(
        [[0] * 160 + [1] * 160 + [2] * 160 + [3] * 160], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0] * 160 + [0] * 160 + [0] * 160 + [3] * 160], dtype=torch.int64
    )
    depths, seg_ids, is_ancestor, sig = _build_segment_ancestor_tables(
        group_ids, parent_ids
    )
    q_slice = torch.cat((torch.arange(64, 256), torch.arange(384, 576)))
    assert int(q_slice.numel()) == q_len
    q_depths = depths[:, q_slice]
    q_seg_ids = seg_ids[:, q_slice]

    block = 128
    qb_cnt, kb_cnt = q_len // block, kv_len // block
    for window in (None, 128, 256):
        mask = _get_or_create_block_mask(
            q_depths=q_depths,
            kv_depths=depths,
            q_seg_ids=q_seg_ids,
            kv_seg_ids=seg_ids,
            is_ancestor=is_ancestor,
            window=window,
            cache={},
            cache_key=(sig, window, q_len, kv_len),
        )
        dist = q_depths[0, :, None] - depths[0, None, :]
        anc = is_ancestor[0, q_seg_ids[0, :, None], seg_ids[0, None, :]]
        vis = anc & (dist >= 0)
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
    """Head chunking keeps every chunk uniform in shape and strictly <= 2^30 elements."""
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
