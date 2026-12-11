from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from art.megatron.inkling2 import flex_attention as fa_mod
from art.megatron.inkling2 import prefix_tree as pt_mod
from art.megatron.inkling2.flex_attention import (
    _BLOCK_MASK_CACHE,
    INKLING2_FLEX_DYNAMIC_ENV,
    _eager_relative_sink_attention,
    _get_or_create_block_mask,
    flex_padded_length,
    inkling2_flex_dynamic_enabled,
    relative_sink_flex_attention,
)
from art.megatron.inkling2.ops import dynamic_short_conv, static_short_conv
from art.megatron.inkling2.prefix_tree import (
    INKLING2_PAIRED_KV_A2A_ENV,
    INKLING2_VECTORIZED_PREFIX_TREE_ENV,
    CpKvExchangePlan,
    _build_segment_ancestor_tables,
    build_inkling2_context_parallel_state,
    build_inkling2_prefix_tree_state,
    inkling2_paired_kv_a2a_enabled,
    inkling2_vectorized_prefix_tree_enabled,
)


def _make_branching_tree(
    seq_len: int,
    *,
    n_pad: int = 0,
    seed: int = 0,
    num_families: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    valid = seq_len - n_pad
    gids = torch.full((1, seq_len), -1, dtype=torch.int64)
    pids = torch.full((1, seq_len), -1, dtype=torch.int64)
    cursor = 0
    gid = 0
    fam_budget = max(1, valid // max(1, num_families))
    for fam in range(num_families):
        fam_end = (
            valid if fam == num_families - 1 else min(valid, (fam + 1) * fam_budget)
        )
        if cursor >= fam_end:
            break
        root_len = min(fam_end - cursor, int(rng.integers(40, 140)))
        root_gid = gid
        gids[0, cursor : cursor + root_len] = gid
        pids[0, cursor : cursor + root_len] = gid
        cursor += root_len
        gid += 1
        mids: list[int] = []
        for _ in range(2):
            if cursor >= fam_end:
                break
            mlen = min(fam_end - cursor, int(rng.integers(30, 110)))
            gids[0, cursor : cursor + mlen] = gid
            pids[0, cursor : cursor + mlen] = root_gid
            mids.append(gid)
            cursor += mlen
            gid += 1
        idx = 0
        while cursor < fam_end:
            llen = min(fam_end - cursor, int(rng.integers(20, 120)))
            parent = mids[idx % len(mids)] if mids else root_gid
            gids[0, cursor : cursor + llen] = gid
            pids[0, cursor : cursor + llen] = parent
            cursor += llen
            gid += 1
            idx += 1
    return gids, pids


def _make_folded_cp_layout(s_valid: int, cp_size: int) -> SimpleNamespace:
    n_chunks = 2 * cp_size
    bounds = [int(round(i * s_valid / n_chunks)) for i in range(n_chunks + 1)]
    ranges_by_rank: list[tuple[tuple[int, int, int], ...]] = []
    counts_by_rank: list[int] = []
    for r in range(cp_size):
        c0 = (bounds[r], bounds[r + 1])
        c1 = (bounds[n_chunks - 1 - r], bounds[n_chunks - r])
        l0 = c0[1] - c0[0]
        l1 = c1[1] - c1[0]
        ranges_by_rank.append(((c0[0], c0[1], 0), (c1[0], c1[1], l0)))
        counts_by_rank.append(l0 + l1)
    return SimpleNamespace(
        token_counts_by_rank=tuple(counts_by_rank),
        ownership_ranges_by_rank=tuple(ranges_by_rank),
    )


def test_env_escape_hatch_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_name, fn in (
        (INKLING2_FLEX_DYNAMIC_ENV, inkling2_flex_dynamic_enabled),
        (INKLING2_VECTORIZED_PREFIX_TREE_ENV, inkling2_vectorized_prefix_tree_enabled),
        (INKLING2_PAIRED_KV_A2A_ENV, inkling2_paired_kv_a2a_enabled),
    ):
        monkeypatch.delenv(env_name, raising=False)
        assert fn() is True
        monkeypatch.setenv(env_name, "0")
        assert fn() is False
        monkeypatch.setenv(env_name, "true")
        assert fn() is True
        with pytest.raises(ValueError, match=env_name):
            fn("maybe")


def test_flex_padded_length_and_block_mask_int32_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INKLING2_FLEX_DYNAMIC_ENV, "1")
    assert flex_padded_length(0) == 128
    assert flex_padded_length(1025) == 1152
    assert flex_padded_length(2560) == 2560

    monkeypatch.setenv(INKLING2_FLEX_DYNAMIC_ENV, "0")
    assert flex_padded_length(1025) == 2048
    assert flex_padded_length(2560) == 3072

    # Single-group tree must still produce int32 is_ancestor padded to >= 2 groups
    # and preserve canonical depth tensor identity across cache hits.
    gids = torch.zeros((1, 384), dtype=torch.int64)
    pids = torch.zeros((1, 384), dtype=torch.int64)
    depths, segs, anc, sig = _build_segment_ancestor_tables(gids, pids)
    assert anc.shape == (1, 1, 1)

    local_cache: dict[tuple[Any, ...], Any] = {}
    key = ("test_int32_single_group", sig, 1024, 384, 384)
    mask1 = _get_or_create_block_mask(
        q_depths=depths,
        kv_depths=depths,
        q_seg_ids=segs,
        kv_seg_ids=segs,
        is_ancestor=anc,
        window=1024,
        cache=local_cache,
        cache_key=key,
    )
    anc_i32 = getattr(mask1.mask_mod, "_art_is_ancestor_i32")
    assert anc_i32.dtype == torch.int32
    assert anc_i32.shape == (1, 2, 2)
    q_depths_i32 = getattr(mask1.mask_mod, "_art_q_depths")
    kv_depths_i32 = getattr(mask1.mask_mod, "_art_kv_depths")
    assert q_depths_i32.dtype == torch.int32
    assert kv_depths_i32.dtype == torch.int32

    # Second call with cloned depth tensors hits cache and exposes the exact same
    # canonical tensor objects closed over by mask_mod.
    mask2 = _get_or_create_block_mask(
        q_depths=depths.clone(),
        kv_depths=depths.clone(),
        q_seg_ids=segs.clone(),
        kv_seg_ids=segs.clone(),
        is_ancestor=anc.clone(),
        window=1024,
        cache=local_cache,
        cache_key=key,
    )
    assert mask2 is mask1
    assert getattr(mask2.mask_mod, "_art_q_depths") is q_depths_i32
    assert getattr(mask2.mask_mod, "_art_kv_depths") is kv_depths_i32


def test_multitile_block_mask_oracle_with_padding_and_branches() -> None:
    # 512-token (4 tiles) packed multi-family branching tree with trailing padding
    gids, pids = _make_branching_tree(512, n_pad=47, seed=77, num_families=3)
    depths, segs, anc, sig = _build_segment_ancestor_tables(gids, pids)
    q_len, kv_len, block = 512, 512, 128
    qb_cnt, kb_cnt = q_len // block, kv_len // block

    for window in (None, 128, 256, 1024):
        mask = _get_or_create_block_mask(
            q_depths=depths,
            kv_depths=depths,
            q_seg_ids=segs,
            kv_seg_ids=segs,
            is_ancestor=anc,
            window=window,
            cache={},
            cache_key=("multitile_oracle", sig, window, q_len, kv_len),
        )
        dist = depths[0, :, None] - depths[0, None, :]
        qs = segs[0, :, None]
        ks = segs[0, None, :]
        a = anc[0, qs.clamp(min=0), ks.clamp(min=0)]
        vis = (qs >= 0) & (ks >= 0) & a & (dist >= 0)
        if window is not None:
            vis = vis & (dist < window)

        recon = torch.zeros((q_len, kv_len), dtype=torch.bool)
        q_idx = torch.arange(q_len)
        k_idx = torch.arange(kv_len)
        for qb in range(qb_cnt):
            qs_sl = slice(qb * block, (qb + 1) * block)
            n_p = int(mask.kv_num_blocks[0, 0, qb].item())
            p_set = set(int(x) for x in mask.kv_indices[0, 0, qb, :n_p].tolist())
            assert mask.full_kv_num_blocks is not None
            assert mask.full_kv_indices is not None
            n_f = int(mask.full_kv_num_blocks[0, 0, qb].item())
            f_set = set(int(x) for x in mask.full_kv_indices[0, 0, qb, :n_f].tolist())
            assert not (p_set & f_set)
            for kb in range(kb_cnt):
                ks_sl = slice(kb * block, (kb + 1) * block)
                if kb in f_set:
                    recon[qs_sl, ks_sl] = True
                elif kb in p_set:
                    recon[qs_sl, ks_sl] = mask.mask_mod(
                        0, 0, q_idx[qs_sl, None], k_idx[None, ks_sl]
                    )
        assert torch.equal(recon, vis), f"Mismatch for window={window}"


def test_vectorized_prefix_tree_bitwise_identical_cp1_and_cp4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CP=1 multi-row with varied segment counts and terminal padding
    g1, p1 = _make_branching_tree(640, n_pad=31, seed=11, num_families=3)
    g2, p2 = _make_branching_tree(640, n_pad=0, seed=22, num_families=2)
    gids_b2 = torch.cat((g1, g2), dim=0)
    pids_b2 = torch.cat((p1, p2), dim=0)

    monkeypatch.setenv(INKLING2_VECTORIZED_PREFIX_TREE_ENV, "0")
    st_cp1_ref = build_inkling2_prefix_tree_state(
        group_ids=gids_b2, parent_ids=pids_b2, device=torch.device("cpu"), sconv_width=4
    )
    monkeypatch.setenv(INKLING2_VECTORIZED_PREFIX_TREE_ENV, "1")
    st_cp1_vec = build_inkling2_prefix_tree_state(
        group_ids=gids_b2, parent_ids=pids_b2, device=torch.device("cpu"), sconv_width=4
    )
    assert torch.equal(st_cp1_ref.positions, st_cp1_vec.positions)
    assert torch.equal(st_cp1_ref.q_depths, st_cp1_vec.q_depths)
    assert torch.equal(st_cp1_ref.kv_depths, st_cp1_vec.kv_depths)
    assert torch.equal(st_cp1_ref.q_seg_ids, st_cp1_vec.q_seg_ids)
    assert torch.equal(st_cp1_ref.kv_seg_ids, st_cp1_vec.kv_seg_ids)
    assert torch.equal(st_cp1_ref.is_ancestor, st_cp1_vec.is_ancestor)
    assert torch.equal(
        st_cp1_ref.sconv_plan.lag_sources, st_cp1_vec.sconv_plan.lag_sources
    )
    assert st_cp1_ref.structure_signature == st_cp1_vec.structure_signature

    # CP=4 folded-CP across multiple tree topologies, trailing padding, and window sizes
    for seq_len, n_pad, window, seed in (
        (2048, 53, 1024, 101),
        (2048, 0, 256, 202),
        (1024, 19, 64, 303),
    ):
        gids, pids = _make_branching_tree(
            seq_len, n_pad=n_pad, seed=seed, num_families=4
        )
        s_valid = seq_len - n_pad
        layout = _make_folded_cp_layout(s_valid, cp_size=4)
        for rank in range(4):
            cp_state = SimpleNamespace(
                cp_group=object(),
                rank_plan=SimpleNamespace(rank=rank, token_layout_index=layout),
            )
            pad_len = ((layout.token_counts_by_rank[rank] + 127) // 128) * 128
            ip = torch.zeros((1, pad_len), dtype=torch.int64)

            monkeypatch.setenv(INKLING2_VECTORIZED_PREFIX_TREE_ENV, "0")
            ref = build_inkling2_context_parallel_state(
                group_ids=gids,
                parent_ids=pids,
                context_parallel_state=cp_state,
                device=torch.device("cpu"),
                sconv_width=4,
                sliding_window=window,
                input_pos=ip,
            )
            monkeypatch.setenv(INKLING2_VECTORIZED_PREFIX_TREE_ENV, "1")
            vec = build_inkling2_context_parallel_state(
                group_ids=gids,
                parent_ids=pids,
                context_parallel_state=cp_state,
                device=torch.device("cpu"),
                sconv_width=4,
                sliding_window=window,
                input_pos=ip,
            )

            assert torch.equal(ref.positions, vec.positions)
            assert torch.equal(ref.q_depths, vec.q_depths)
            assert torch.equal(ref.kv_depths, vec.kv_depths)
            assert torch.equal(ref.q_seg_ids, vec.q_seg_ids)
            assert torch.equal(ref.kv_seg_ids, vec.kv_seg_ids)
            assert torch.equal(ref.is_ancestor, vec.is_ancestor)
            assert ref.structure_signature == vec.structure_signature

            assert torch.equal(ref.sconv_plan.lag_sources, vec.sconv_plan.lag_sources)
            assert ref.sconv_plan.send_indices is not None
            assert vec.sconv_plan.send_indices is not None
            assert torch.equal(ref.sconv_plan.send_indices, vec.sconv_plan.send_indices)
            assert ref.sconv_plan.send_splits == vec.sconv_plan.send_splits
            assert ref.sconv_plan.recv_splits == vec.sconv_plan.recv_splits

            assert ref.local_kv_plan is not None and vec.local_kv_plan is not None
            assert torch.equal(ref.local_kv_plan.kv_depths, vec.local_kv_plan.kv_depths)
            assert torch.equal(
                ref.local_kv_plan.kv_seg_ids, vec.local_kv_plan.kv_seg_ids
            )
            assert torch.equal(
                ref.local_kv_plan.send_indices, vec.local_kv_plan.send_indices
            )
            assert ref.local_kv_plan.send_splits == vec.local_kv_plan.send_splits
            assert ref.local_kv_plan.recv_splits == vec.local_kv_plan.recv_splits

            assert ref.full_kv_plan is not None and vec.full_kv_plan is not None
            assert torch.equal(ref.full_kv_plan.kv_depths, vec.full_kv_plan.kv_depths)
            assert torch.equal(ref.full_kv_plan.kv_seg_ids, vec.full_kv_plan.kv_seg_ids)
            assert torch.equal(
                ref.full_kv_plan.send_indices, vec.full_kv_plan.send_indices
            )
            assert ref.full_kv_plan.send_splits == vec.full_kv_plan.send_splits
            assert ref.full_kv_plan.recv_splits == vec.full_kv_plan.recv_splits
            assert ref.full_kv_plan.gather_order is not None
            assert vec.full_kv_plan.gather_order is not None
            assert torch.equal(
                ref.full_kv_plan.gather_order, vec.full_kv_plan.gather_order
            )


def test_paired_kv_exchange_and_paired_sconv_match_unpaired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, ...]] = []

    def _fake_exchange_rows(
        x: torch.Tensor,
        *,
        send_indices: torch.Tensor,
        send_splits: tuple[int, ...],
        recv_splits: tuple[int, ...],
        cp_group: Any,
    ) -> torch.Tensor:
        del send_splits, recv_splits, cp_group
        calls.append(tuple(int(d) for d in x.shape))
        return x.index_select(0, send_indices)

    monkeypatch.setattr(pt_mod, "cp_exchange_rows", _fake_exchange_rows)

    torch.manual_seed(7)
    s_local, b, hkv, d = 16, 1, 4, 8
    k0 = torch.randn(s_local, b, hkv, d, dtype=torch.float32)
    v0 = torch.randn(s_local, b, hkv, d, dtype=torch.float32)
    send_idx = torch.tensor([2, 5, 7, 11, 13], dtype=torch.int64)
    gather = torch.tensor([4, 0, 3, 1, 2], dtype=torch.int64)

    for mode in ("halo", "all_gather"):
        plan = CpKvExchangePlan(
            mode=mode,
            cp_group=object(),
            kv_depths=torch.zeros((1, s_local + 5), dtype=torch.int64),
            kv_seg_ids=torch.zeros((1, s_local + 5), dtype=torch.int64),
            send_indices=send_idx,
            send_splits=(5,),
            recv_splits=(5,),
            gather_order=gather if mode == "all_gather" else None,
        )
        k_a = k0.clone().requires_grad_(True)
        v_a = v0.clone().requires_grad_(True)
        calls.clear()
        ko_a = plan.exchange_kv(k_a)
        vo_a = plan.exchange_kv(v_a)
        assert len(calls) == 2

        k_b = k0.clone().requires_grad_(True)
        v_b = v0.clone().requires_grad_(True)
        calls.clear()
        ko_b, vo_b = plan.exchange_kv_pair(k_b, v_b)
        assert len(calls) == 1
        assert torch.equal(ko_a, ko_b)
        assert torch.equal(vo_a, vo_b)

        gk = torch.randn_like(ko_a)
        gv = torch.randn_like(vo_a)
        (ko_a * gk + vo_a * gv).sum().backward()
        (ko_b * gk + vo_b * gv).sum().backward()
        assert k_a.grad is not None and k_b.grad is not None
        assert v_a.grad is not None and v_b.grad is not None
        assert torch.allclose(k_a.grad, k_b.grad, atol=1e-6)
        assert torch.allclose(v_a.grad, v_b.grad, atol=1e-6)

    # Paired static_short_conv and dynamic_short_conv equivalence
    gids, pids = _make_branching_tree(32, n_pad=4, seed=9, num_families=2)
    st = build_inkling2_prefix_tree_state(
        group_ids=gids, parent_ids=pids, device=torch.device("cpu"), sconv_width=4
    )
    k_in = torch.randn(32, 1, hkv * d, requires_grad=True)
    v_in = torch.randn(32, 1, hkv * d, requires_grad=True)
    kw = torch.randn(hkv * d, 4, requires_grad=True)
    vw = torch.randn(hkv * d, 4, requires_grad=True)

    ko_sep = static_short_conv(k_in, kw, st.positions, halo=st.sconv_plan)
    vo_sep = static_short_conv(v_in, vw, st.positions, halo=st.sconv_plan)
    kv_pair = static_short_conv(
        torch.cat((k_in, v_in), dim=-1),
        torch.cat((kw, vw), dim=0),
        st.positions,
        halo=st.sconv_plan,
    )
    ko_pair, vo_pair = kv_pair.chunk(2, dim=-1)
    assert torch.allclose(ko_sep, ko_pair, atol=1e-6)
    assert torch.allclose(vo_sep, vo_pair, atol=1e-6)

    ks = torch.randn(4, hkv * d)
    vs = torch.randn(4, hkv * d)
    kd = torch.randn(32, 1, hkv, 4)
    vd = torch.randn(32, 1, hkv, 4)
    dko_sep = dynamic_short_conv(k_in, ks, kd, st.positions, halo=st.sconv_plan)
    dvo_sep = dynamic_short_conv(v_in, vs, vd, st.positions, halo=st.sconv_plan)
    dkv_pair = dynamic_short_conv(
        torch.cat((k_in, v_in), dim=-1),
        torch.cat((ks, vs), dim=1),
        torch.cat((kd, vd), dim=-2),
        st.positions,
        halo=st.sconv_plan,
    )
    dko_pair, dvo_pair = dkv_pair.chunk(2, dim=-1)
    assert torch.allclose(dko_sep, dko_pair, atol=1e-6)
    assert torch.allclose(dvo_sep, dvo_pair, atol=1e-6)


@pytest.mark.gpu
def test_gpu_multitile_parity_and_zero_recompile_dynamic_flex() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from torch import _dynamo
    from torch.utils.checkpoint import checkpoint

    device = torch.device("cuda")
    # 1. Multi-tile parity vs FP64 eager reference (FP32 < 1e-5, BF16 < 5e-3 rel L2)
    gids, pids = _make_branching_tree(512, n_pad=37, seed=42, num_families=3)
    state = build_inkling2_prefix_tree_state(
        group_ids=gids, parent_ids=pids, device=device
    )
    valid = state.q_seg_ids[0] >= 0
    hq, hkv, d, d_rel, ext = 24, 8, 128, 16, 1024
    for dtype, rel_tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-3)):
        for win in (1024, None):
            torch.manual_seed(99)
            q = (
                torch.randn(512, 1, hq, d, device=device, dtype=dtype) * 0.5
            ).requires_grad_(True)
            k = (
                torch.randn(512, 1, hkv, d, device=device, dtype=dtype) * 0.5
            ).requires_grad_(True)
            v = (
                torch.randn(512, 1, hkv, d, device=device, dtype=dtype) * 0.5
            ).requires_grad_(True)
            rel = (
                torch.randn(512, 1, hq, d_rel, device=device, dtype=dtype) * 0.3
            ).requires_grad_(True)
            rp = (
                torch.randn(d_rel, ext, device=device, dtype=dtype) * 0.2
            ).requires_grad_(True)
            sink = (
                torch.randn(1, hq, 512, device=device, dtype=torch.float32) * 0.5
            ).requires_grad_(True)

            out_f = relative_sink_flex_attention(
                q,
                k,
                v,
                None,
                sink,
                rel=rel,
                rel_logits_proj=rp,
                q_depths=state.q_depths,
                kv_depths=state.kv_depths,
                q_seg_ids=state.q_seg_ids,
                kv_seg_ids=state.kv_seg_ids,
                is_ancestor=state.is_ancestor,
                window=win,
                block_mask_cache=state.block_mask_cache,
                structure_signature=state.structure_signature,
                out_dtype=torch.float32,
            )
            with torch.no_grad():
                rl_eager = torch.einsum("sbhd,de->bhse", rel.float(), rp.float())
                out_e = _eager_relative_sink_attention(
                    q.detach(),
                    k.detach(),
                    v.detach(),
                    rl_eager,
                    sink.detach(),
                    q_depths=state.q_depths,
                    kv_depths=state.kv_depths,
                    q_seg_ids=state.q_seg_ids,
                    kv_seg_ids=state.kv_seg_ids,
                    is_ancestor=state.is_ancestor,
                    window=win,
                    out_dtype=torch.float32,
                )
            diff = (out_f[valid] - out_e[valid]).float()
            rel_err = float((diff.norm() / out_e[valid].float().norm()).item())
            assert rel_err < rel_tol, f"dtype={dtype} win={win} rel_err={rel_err}"

    # 2. Zero-recompile gate across 16 distinct (q_len, kv_len, num_groups) shapes
    _dynamo.reset()
    _dynamo.utils.counters.clear()
    _BLOCK_MASK_CACHE.clear()
    fa_mod._COMPILED_FLEX_CACHE.clear()

    shapes = [
        (512, 512, 3),
        (512, 768, 5),
        (640, 1024, 8),
        (768, 1280, 12),
        (896, 896, 2),
        (1024, 1536, 15),
        (1152, 2048, 20),
        (1280, 1792, 6),
        (1408, 2560, 25),
        (1536, 3072, 18),
        (1664, 2176, 9),
        (1792, 3584, 30),
        (2048, 4096, 40),
        (2304, 2816, 11),
        (2560, 5120, 1),
        (3072, 4096, 64),
    ]
    compiles_after_warmup = 0
    for step, (ql, kl, ng) in enumerate(shapes):
        q = torch.randn(
            ql, 1, hq, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            kl, 1, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            kl, 1, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        rel = torch.randn(
            ql, 1, hq, d_rel, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        rp = torch.randn(
            d_rel, ext, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        sink = torch.randn(
            1, hq, ql, device=device, dtype=torch.float32, requires_grad=True
        )
        qd = torch.arange(ql, device=device, dtype=torch.int64).unsqueeze(0)
        kd = torch.arange(kl, device=device, dtype=torch.int64).unsqueeze(0)
        qs = (torch.arange(ql, device=device, dtype=torch.int64) * ng // ql).unsqueeze(
            0
        )
        ks = (torch.arange(kl, device=device, dtype=torch.int64) * ng // kl).unsqueeze(
            0
        )
        anc = torch.tril(torch.ones(1, ng, ng, device=device, dtype=torch.bool))
        bm_cache: dict[tuple[Any, ...], Any] = {}
        for win in (1024, None):

            def _run(q_, k_, v_, rel_, rp_, sink_, w=win):
                return relative_sink_flex_attention(
                    q_,
                    k_,
                    v_,
                    None,
                    sink_,
                    rel=rel_,
                    rel_logits_proj=rp_,
                    q_depths=qd,
                    kv_depths=kd,
                    q_seg_ids=qs,
                    kv_seg_ids=ks,
                    is_ancestor=anc,
                    window=w,
                    block_mask_cache=bm_cache,
                    structure_signature=("dyn_gate", step, ql, kl, ng),
                    out_dtype=torch.float32,
                )

            o1 = checkpoint(_run, q, k, v, rel, rp, sink, use_reentrant=False)
            o2 = checkpoint(_run, q, k, v, rel, rp, sink, use_reentrant=False)
            (o1.sum() + o2.sum()).backward()
            q.grad = k.grad = v.grad = rel.grad = rp.grad = sink.grad = None
        if step == 1:
            compiles_after_warmup = int(_dynamo.utils.counters["frames"]["total"])

    total_compiles = int(_dynamo.utils.counters["frames"]["total"])
    assert total_compiles <= 6, f"Expected <= 6 compiles, got {total_compiles}"
    assert total_compiles == compiles_after_warmup, (
        f"Expected 0 recompiles after warmup ({compiles_after_warmup}), got {total_compiles}"
    )


def test_exchange_kv_pair_empty_send_preserves_backward_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send-empty, recv-nonempty halo rank must still execute backward all_to_all_single."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_all_to_all_single(
        output: torch.Tensor,
        input_tensor: torch.Tensor,
        *,
        output_split_sizes: list[int] | tuple[int, ...],
        input_split_sizes: list[int] | tuple[int, ...],
        group: Any = None,
    ) -> None:
        del group
        calls.append((tuple(input_split_sizes), tuple(output_split_sizes)))
        output.zero_()
        if output.numel() > 0:
            output.fill_(1.0)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", fake_all_to_all_single)

    plan = CpKvExchangePlan(
        mode="halo",
        cp_group=object(),
        kv_depths=torch.zeros((1, 6), dtype=torch.int64),
        kv_seg_ids=torch.zeros((1, 6), dtype=torch.int64),
        send_indices=torch.empty((0,), dtype=torch.int64),
        send_splits=(0, 0),
        recv_splits=(2, 0),
    )
    key = torch.randn(4, 1, 2, 8, requires_grad=True)
    value = torch.randn(4, 1, 2, 8, requires_grad=True)

    k_out, v_out = plan.exchange_kv_pair(key, value)
    assert k_out.shape == (6, 1, 2, 8)
    assert v_out.shape == (6, 1, 2, 8)
    assert k_out.requires_grad and v_out.requires_grad
    (k_out.sum() + v_out.sum()).backward()

    # Forward collective + backward reverse collective must both execute.
    assert calls == [((0, 0), (2, 0)), ((2, 0), (0, 0))]
    assert key.grad is not None and value.grad is not None
