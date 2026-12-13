"""Unit tests for Qwen4 QSA optimizations: dense shortcut, AC cache, TileLang, indexer, prefix tree."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from art.megatron.prefix_tree import parse_prefix_tree  # noqa: E402
from art.megatron.qwen4.qsa_indexer import (  # noqa: E402
    Qwen4PrefixTreeState,
    Qwen4QSAIndexer,
    _deterministic_topk_from_scores,
    build_qwen4_context_parallel_state,
    build_qwen4_prefix_tree_state,
    checkpointed_topk_indices,
    qsa_indexer_deterministic_tiebreak_enabled,
)
from art.megatron.qwen4.tilelang_qsa import tilelang_qsa_opt_enabled  # noqa: E402


def _make_cos_sin(
    positions: torch.Tensor,
    dim: int,
    *,
    theta: float = 10_000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (
        theta ** (torch.arange(0, dim, 2, device=positions.device).float() / dim)
    )
    freqs = positions.float().unsqueeze(-1) * inv
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _reference_prefix_tree_row(
    group_ids: list[int],
    parent_ids: list[int],
    *,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
) -> dict[str, Any]:
    """Naive per-token Python oracle for prefix-tree routing, pools, and PLE ancestors."""
    g_t = torch.tensor([group_ids], dtype=torch.int32)
    p_t = torch.tensor([parent_ids], dtype=torch.int32)
    parsed = parse_prefix_tree(group_ids=g_t, parent_ids=p_t)[0]
    valid = parsed.valid_tokens
    seg_by_gid = {s.group_id: s for s in parsed.segments}

    # Build full root->token physical ancestor path per valid token
    paths: list[list[int]] = []
    for pos in range(valid):
        gid = group_ids[pos]
        seg = seg_by_gid[gid]
        chain = []
        cur = seg
        while True:
            chain.append(cur)
            if (
                cur.parent_id < 0
                or cur.parent_id == cur.group_id
                or cur.parent_id not in seg_by_gid
            ):
                break
            cur = seg_by_gid[cur.parent_id]
        chain.reverse()
        path: list[int] = []
        for s in chain[:-1]:
            path.extend(range(s.start, s.end))
        path.extend(range(seg.start, pos + 1))
        paths.append(path)

    total_len = len(group_ids)
    pools: list[tuple[int, ...]] = []
    pool_index: dict[tuple[int, ...], int] = {}
    tails = [[-1] * (compress_ratio - 1) for _ in range(total_len)]
    ngram_anc = [[-1] * ngram_size for _ in range(total_len)]
    conv_anc = [[-1] * conv_kernel_size for _ in range(total_len)]
    conv_dilation = ngram_size

    for pos, path in enumerate(paths):
        depth = len(path)
        rem = depth % compress_ratio
        if rem > 0:
            for j in range(rem):
                tails[pos][j] = path[depth - rem + j]
        for off in range(ngram_size):
            if depth - 1 - off >= 0:
                ngram_anc[pos][off] = path[depth - 1 - off]
        for k_i in range(conv_kernel_size):
            step = (conv_kernel_size - 1 - k_i) * conv_dilation
            if depth - 1 - step >= 0:
                conv_anc[pos][k_i] = path[depth - 1 - step]
        if depth % compress_ratio == 0:
            blk = tuple(path[depth - compress_ratio : depth])
            if blk not in pool_index:
                pool_index[blk] = len(pools)
                pools.append(blk)

    return {
        "valid_tokens": valid,
        "pools": pools,
        "tails": tails,
        "ngram_anc": ngram_anc,
        "conv_anc": conv_anc,
        "max_logical_pos": max((len(p) - 1 for p in paths), default=-1),
    }


def test_qsa_env_escape_hatches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ART_QWEN4_QSA_INDEXER_DETERMINISTIC_TIEBREAK", raising=False)
    monkeypatch.delenv("ART_QWEN4_TILELANG_QSA_OPT", raising=False)
    assert qsa_indexer_deterministic_tiebreak_enabled() is True
    assert tilelang_qsa_opt_enabled() is True

    monkeypatch.setenv("ART_QWEN4_QSA_INDEXER_DETERMINISTIC_TIEBREAK", "0")
    monkeypatch.setenv("ART_QWEN4_TILELANG_QSA_OPT", "false")
    assert qsa_indexer_deterministic_tiebreak_enabled() is False
    assert tilelang_qsa_opt_enabled() is False

    monkeypatch.setenv("ART_QWEN4_QSA_INDEXER_DETERMINISTIC_TIEBREAK", "1")
    monkeypatch.setenv("ART_QWEN4_TILELANG_QSA_OPT", "yes")
    assert qsa_indexer_deterministic_tiebreak_enabled() is True
    assert tilelang_qsa_opt_enabled() is True


def test_qsa_indexer_equal_zero_relu_tiebreak_smallest_index() -> None:
    # 1. Direct unit test of deterministic smallest-index top-k ranking on ties
    scores = torch.tensor(
        [
            [0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0],
            [float("-inf"), 0.0, float("-inf"), 0.0, 0.0, float("-inf"), 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    valid, idx = _deterministic_topk_from_scores(scores, k=4)
    assert valid[0].all()
    assert idx[0].tolist() == [0, 1, 2, 3]
    # Row 1: 2.0@5, then 1.0@0,3,6 (smallest index first!)
    assert valid[1].all()
    assert idx[1].tolist() == [5, 0, 3, 6]
    # Row 2: four valid 0.0s at indices 1, 3, 4, 6 (smallest indices, skipping -inf)
    assert valid[2].all()
    assert idx[2].tolist() == [1, 3, 4, 6]

    # 2. Full Qwen4QSAIndexer with zeroed weights -> all ReLU scores == 0.0 -> smallest blocks [0..k-1]
    indexer = Qwen4QSAIndexer(
        hidden_size=32,
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=16,
        compress_ratio=4,
        token_budget=16,  # group_budget = 4 blocks
    ).eval()
    with torch.no_grad():
        indexer.index_qk_proj.weight.zero_()

    seq_len = 40  # 10 complete blocks > group_budget=4
    hs = torch.randn(1, seq_len, 32)
    cos, sin = _make_cos_sin(torch.arange(seq_len).unsqueeze(0), 16)

    with torch.no_grad():
        sel_contig = indexer.forward_contiguous(hs, cos, sin)
        g_ids = torch.zeros((1, seq_len), dtype=torch.int32)
        state = build_qwen4_prefix_tree_state(
            group_ids=g_ids,
            parent_ids=g_ids,
            device=torch.device("cpu"),
            compress_ratio=4,
        )
        q_l, k_l = indexer.project_qk(hs, cos, sin)
        sel_state = indexer.forward_with_state(
            q_local=q_l, k_combined=k_l, cos_combined=cos, sin_combined=sin, state=state
        )

    # For every sparse row (pos >= 19 -> >= 5 complete blocks), selected blocks MUST be [0, 1, 2, 3]
    for pos in range(19, seq_len):
        valid_c = sel_contig[0, pos][sel_contig[0, pos] >= 0].tolist()
        valid_s = sel_state[0, pos][sel_state[0, pos] >= 0].tolist()
        tail_len = (pos + 1) % 4
        expected_tail = list(range(pos + 1 - tail_len, pos + 1)) if tail_len else []
        expected_tokens = list(range(16)) + expected_tail
        assert valid_c == expected_tokens, (
            f"Contiguous tie-break failed at pos={pos}: {valid_c}"
        )
        assert valid_s == expected_tokens, (
            f"State tie-break failed at pos={pos}: {valid_s}"
        )


def test_qsa_dense_vs_sparse_exact_agreement_at_2051_and_2052_boundary() -> None:
    """Verify exact dense-vs-sparse equivalence at S=2051 and sparse transition at S=2052."""
    torch.manual_seed(7)
    indexer = Qwen4QSAIndexer(
        hidden_size=32,
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=16,
        compress_ratio=4,
        token_budget=2048,
    ).eval()

    seq_len = 2052
    hs = torch.randn(1, seq_len, 32)
    cos, sin = _make_cos_sin(torch.arange(seq_len).unsqueeze(0), 16)

    with torch.no_grad():
        sel_2051 = indexer.forward_contiguous(
            hs[:, :2051], cos[:, :2051], sin[:, :2051]
        )
        sel_2052 = indexer.forward_contiguous(hs, cos, sin)

        g_2051 = torch.zeros((1, 2051), dtype=torch.int32)
        st_2051 = build_qwen4_prefix_tree_state(
            group_ids=g_2051,
            parent_ids=g_2051,
            device=torch.device("cpu"),
            compress_ratio=4,
        )
        assert st_2051.max_logical_pos == 2050
        q_l, k_l = indexer.project_qk(hs[:, :2051], cos[:, :2051], sin[:, :2051])
        sel_state_2051 = indexer.forward_with_state(
            q_local=q_l,
            k_combined=k_l,
            cos_combined=cos[:, :2051],
            sin_combined=sin[:, :2051],
            state=st_2051,
        )

    # Every row p in [0..2050] MUST select exact contiguous [0..p] followed by contiguous -1s (no holes)
    for p in (0, 1, 2, 3, 4, 15, 511, 2047, 2048, 2049, 2050):
        row_c = sel_2051[0, p]
        row_s = sel_state_2051[0, p]
        assert row_c[: p + 1].tolist() == list(range(p + 1))
        assert (row_c[p + 1 :] == -1).all()
        assert torch.equal(row_c, row_s)

    # At S=2052, row 2051 has 513 complete blocks -> selects 512 blocks = 2048 valid unique keys
    row_2051 = sel_2052[0, 2051]
    valid_2051 = row_2051[row_2051 >= 0]
    assert valid_2051.numel() == 2048
    assert len(set(valid_2051.tolist())) == 2048
    # Contiguous valid slots (no -1 before any valid index)
    assert (row_2051[:2048] >= 0).all()
    assert (row_2051[2048:] == -1).all()

    # Verify exact mathematical equivalence of dense causal attention vs QSA sparse attention at S=2051
    # Check on small head_dim=16 for fast CPU exact FP32 comparison on boundary rows
    d = 16
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(1, 2, 2051, d)
    k = torch.randn(1, 2, 2051, d)
    v = torch.randn(1, 2, 2051, d)
    dense_out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale
    )
    # Sparse gather using sel_2051 on sample rows including boundary 2047..2050
    for p in (0, 3, 4, 1023, 2047, 2048, 2049, 2050):
        vis = sel_2051[0, p]
        vis = vis[vis >= 0].long()
        scores = (
            torch.matmul(q[0, :, p : p + 1, :], k[0, :, vis, :].transpose(-1, -2))
            * scale
        )
        probs = torch.softmax(scores, dim=-1)
        sparse_row = torch.matmul(probs, v[0, :, vis, :]).squeeze(1)
        assert torch.allclose(dense_out[0, :, p, :], sparse_row, atol=1e-6, rtol=1e-6)


def test_vectorized_prefix_tree_state_matches_reference_oracle() -> None:
    # Batch size 2: row 0 is a deep branching tree with disjoint roots + padding;
    # row 1 is flat packed sequences + padding.
    g0 = [0] * 7 + [1] * 5 + [2] * 6 + [3] * 3 + [4] * 5 + [-1] * 4
    p0 = [-1] * 7 + [0] * 5 + [0] * 6 + [1] * 3 + [4] * 5 + [-1] * 4
    g1 = [0] * 10 + [1] * 9 + [2] * 7 + [-1] * 4
    p1 = [0] * 10 + [1] * 9 + [2] * 7 + [-1] * 4

    group_ids = torch.tensor([g0, g1], dtype=torch.int32)
    parent_ids = torch.tensor([p0, p1], dtype=torch.int32)

    state = build_qwen4_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
        compress_ratio=4,
        ngram_size=3,
        conv_kernel_size=4,
    )
    assert len(state.rows) == 2

    for row_idx, (g_row, p_row) in enumerate([(g0, p0), (g1, p1)]):
        ref = _reference_prefix_tree_row(g_row, p_row)
        got = state.rows[row_idx]
        assert got.valid_tokens == ref["valid_tokens"]
        assert got.max_logical_pos == ref["max_logical_pos"]
        assert got.pool_token_routes.tolist() == [list(blk) for blk in ref["pools"]]
        assert got.tail_token_routes.tolist() == ref["tails"]
        assert got.ple_ngram_ancestors is not None
        assert got.ple_conv_ancestors is not None
        assert got.ple_local_to_global is not None
        assert got.ple_ngram_ancestors.tolist() == ref["ngram_anc"]
        assert got.ple_conv_ancestors.tolist() == ref["conv_anc"]
        assert got.ple_local_to_global.tolist() == list(range(len(g_row)))
        for grp in got.query_groups:
            assert grp.min_q_end == int(grp.q_end_ids.min().item())
            assert grp.max_q_end == int(grp.q_end_ids.max().item())

    # Row 0 is branching; row 1 is flat varlen
    assert state.rows[0].is_flat_varlen is False
    assert state.rows[0].cu_seqlens is None
    assert state.rows[1].is_flat_varlen is True
    assert state.rows[1].cu_seqlens is not None
    assert state.rows[1].cu_seqlens.tolist() == [0, 10, 19, 26]
    assert state.rows[1].max_seqlen == 10
    assert state.max_logical_pos == 14  # max(14, 9)


def test_vectorized_context_parallel_state_builds_exact_routes() -> None:
    """Verify vectorized `build_qwen4_context_parallel_state` on a 2-rank folded CP plan."""

    @dataclass
    class _FakeRange:
        start: int
        end: int

        def size(self) -> int:
            return self.end - self.start

    @dataclass
    class _FakeMaskMeta:
        q_token_indices: torch.Tensor
        k_token_indices: torch.Tensor

    @dataclass
    class _FakeStagePlan:
        stage_index: int
        owner_local_q_ranges: tuple[_FakeRange, ...]
        owner_local_k_ranges: tuple[_FakeRange, ...]
        mask_metadata: _FakeMaskMeta

    # Global branching tree of 16 tokens split across 2 CP ranks:
    # Rank 0 owns local q=[0..3] -> global [0..3] and local q=[4..7] -> global [12..15].
    # Stage 0 provides local K (global [0..3, 12..15]); Stage 1 provides remote K (global [4..11]).
    g_global = torch.tensor([[0] * 6 + [1] * 5 + [2] * 5], dtype=torch.int32)
    p_global = torch.tensor([[-1] * 6 + [0] * 5 + [0] * 5], dtype=torch.int32)

    stage0 = _FakeStagePlan(
        stage_index=0,
        owner_local_q_ranges=(_FakeRange(0, 8),),
        owner_local_k_ranges=(_FakeRange(0, 8),),
        mask_metadata=_FakeMaskMeta(
            q_token_indices=torch.tensor(
                [0, 1, 2, 3, 12, 13, 14, 15], dtype=torch.int64
            ),
            k_token_indices=torch.tensor(
                [0, 1, 2, 3, 12, 13, 14, 15], dtype=torch.int64
            ),
        ),
    )
    stage1 = _FakeStagePlan(
        stage_index=1,
        owner_local_q_ranges=(),
        owner_local_k_ranges=(_FakeRange(0, 8),),
        mask_metadata=_FakeMaskMeta(
            q_token_indices=torch.empty(0, dtype=torch.int64),
            k_token_indices=torch.tensor([4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.int64),
        ),
    )
    fake_cp = SimpleNamespace(
        rank_plan=SimpleNamespace(
            original_seq_len=16,
            local_valid_lengths=(4, 4),
            stage_plans=(stage0, stage1),
        )
    )

    cp_state = build_qwen4_context_parallel_state(
        context_parallel_state=cast(Any, fake_cp),
        group_ids=g_global,
        parent_ids=p_global,
        device=torch.device("cpu"),
        compress_ratio=4,
    )
    assert cp_state.context_parallel_state is not None
    assert cp_state.max_logical_pos == 10  # global max depth: 6 + 5 - 1 = 10
    row = cp_state.rows[0]
    assert row.valid_tokens == 8  # local valid tokens on rank 0
    assert row.ple_local_to_global is not None
    assert row.ple_ngram_ancestors is not None
    assert row.ple_local_to_global.tolist() == [0, 1, 2, 3, 12, 13, 14, 15]
    # Rank 0's local token 4 (global pos 12, in group 2 child of group 0 [0..5]):
    # global ancestor path is [0, 1, 2, 3, 4, 5, 11, 12] (depth 8 -> empty tail, 2 complete blocks)
    # ngram ancestors (offsets 0, 1, 2) are global [12, 11, 5]!
    assert row.tail_token_routes[4].tolist() == [-1, -1, -1]
    assert row.ple_ngram_ancestors[4].tolist() == [12, 11, 5]
    assert len(row.query_groups) >= 1
    for grp in row.query_groups:
        assert grp.min_q_end == int(grp.q_end_ids.min().item())
        assert grp.max_q_end == int(grp.q_end_ids.max().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_indexer_triton_bf16_matches_int64_oracle_cuda() -> None:
    """Verify CUDA Triton BF16 + FlashInfer top-k matches deterministic tie-break oracle."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    indexer = (
        Qwen4QSAIndexer(
            hidden_size=64,
            index_n_heads=4,
            index_kv_heads=1,
            index_head_dim=64,
            compress_ratio=4,
            token_budget=2048,
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )

    # Test equal-zero ReLU ties on CUDA BF16 (triggers Triton + FlashInfer TopKTieBreak.SMALL!)
    with torch.no_grad():
        indexer.index_qk_proj.weight.zero_()
    seq_len = 2200
    hs = torch.randn(1, seq_len, 64, device=device, dtype=torch.bfloat16)
    cos, sin = _make_cos_sin(
        torch.arange(seq_len, device=device).unsqueeze(0), 64, dtype=torch.bfloat16
    )
    with torch.no_grad():
        sel = indexer.forward_contiguous(hs, cos, sin)
    for pos in (2051, 2100, 2199):
        valid = sel[0, pos][sel[0, pos] >= 0].cpu().tolist()
        tail_len = (pos + 1) % 4
        expected_tail = list(range(pos + 1 - tail_len, pos + 1)) if tail_len else []
        assert valid == list(range(2048)) + expected_tail


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tilelang_qsa_opt_parity_and_empty_rows_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify optimized TileLang QSA matches baseline (<1e-3 rel_L2_grad) incl. all-(-1) rows."""
    pytest.importorskip("tilelang")
    from art.megatron.qwen4.tilelang_qsa import backward_tilelang, forward_tilelang

    device = torch.device("cuda")
    torch.manual_seed(0)
    bsz, seq_len, h_q, h_kv, d = 1, 2304, 16, 2, 256
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(bsz, seq_len, h_q, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(bsz, seq_len, h_kv, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(bsz, seq_len, h_kv, d, device=device, dtype=torch.bfloat16)
    go = torch.randn_like(q)

    # Mix dense early rows, full sparse rows, and 128 all-(-1) padding rows (RowBlocks == 0)
    idx = torch.full((bsz, seq_len, 2051), -1, device=device, dtype=torch.int32)
    for r in range(2051):
        idx[0, r, : r + 1] = torch.arange(r + 1, device=device, dtype=torch.int32)
    for r in range(2051, seq_len - 128):
        idx[0, r, :2048] = torch.arange(
            r - 2047, r + 1, device=device, dtype=torch.int32
        )

    monkeypatch.setenv("ART_QWEN4_TILELANG_QSA_OPT", "0")
    o_b, l_b, si_b = forward_tilelang(q, k, v, idx, scale=scale)
    dq_b, dk_b, dv_b = backward_tilelang(q, k, v, si_b, o_b, l_b, go, scale=scale)

    monkeypatch.setenv("ART_QWEN4_TILELANG_QSA_OPT", "1")
    o_o, l_o, si_o = forward_tilelang(q, k, v, idx, scale=scale)
    dq_o, dk_o, dv_o = backward_tilelang(q, k, v, si_o, o_o, l_o, go, scale=scale)

    assert torch.isfinite(o_o).all() and torch.isfinite(dq_o).all()
    assert (o_o[:, seq_len - 128 :] == 0).all()
    assert (dq_o[:, seq_len - 128 :] == 0).all()
    assert (l_o[:, seq_len - 128 :] == float("-inf")).all()

    rel_out = (o_o.float() - o_b.float()).norm() / o_b.float().norm()
    rel_dq = (dq_o.float() - dq_b.float()).norm() / dq_b.float().norm()
    rel_dk = (dk_o.float() - dk_b.float()).norm() / dk_b.float().norm()
    rel_dv = (dv_o.float() - dv_b.float()).norm() / dv_b.float().norm()
    assert rel_out == 0.0
    assert rel_dq == 0.0
    assert rel_dk < 1e-3
    assert rel_dv < 1e-3


def test_qsa_attention_env_escape_hatches(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.qwen4.qsa_attention import (
        qsa_cache_indices_enabled,
        qsa_dense_shortcut_enabled,
    )

    monkeypatch.delenv("ART_QWEN4_QSA_DENSE_SHORTCUT", raising=False)
    monkeypatch.delenv("ART_QWEN4_CACHE_QSA_INDICES", raising=False)
    assert qsa_dense_shortcut_enabled() is True
    assert qsa_cache_indices_enabled() is True

    monkeypatch.setenv("ART_QWEN4_QSA_DENSE_SHORTCUT", "0")
    monkeypatch.setenv("ART_QWEN4_CACHE_QSA_INDICES", "false")
    assert qsa_dense_shortcut_enabled() is False
    assert qsa_cache_indices_enabled() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_attention_dense_shortcut_and_ac_cache_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dense shortcut boundary (S=2051 vs 2052), flat varlen pad, and AC cache on GPU."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("transformer_engine")
    import os
    import socket

    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.models.common.embeddings.rotary_pos_embedding import (
        RotaryEmbedding,
    )
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    import torch.distributed as dist

    from art.megatron.qwen4.qsa_attention import (
        Qwen4QSAAttention,
        Qwen4QSAAttentionSubmodules,
    )

    created_pg = False
    if not dist.is_initialized():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        created_pg = True
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(42)

    try:
        device = torch.device("cuda")
        torch.manual_seed(42)
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=16,
            num_query_groups=2,
            kv_channels=256,
            ffn_hidden_size=512,
            bf16=True,
            params_dtype=torch.bfloat16,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            add_bias_linear=False,
            add_qkv_bias=False,
            qk_layernorm=True,
            masked_softmax_fusion=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
        )
        submods = Qwen4QSAAttentionSubmodules(
            q_proj=TEColumnParallelLinear,
            k_proj=TEColumnParallelLinear,
            v_proj=TEColumnParallelLinear,
            o_proj=TERowParallelLinear,
        )
        attn = Qwen4QSAAttention(
            config=cfg,
            submodules=submods,
            layer_number=4,
            attn_mask_type=AttnMaskType.causal,
        ).to(device=device, dtype=torch.bfloat16)
        rope = RotaryEmbedding(
            kv_channels=64, rotary_percent=1.0, rotary_base=10_000_000
        )

        # 1. Contiguous S=2051 skips indexer; S=2052 invokes indexer
        monkeypatch.setenv("ART_QWEN4_QSA_DENSE_SHORTCUT", "1")
        calls = [0]
        orig_contig = attn.indexer.forward_contiguous

        def _spy_contig(*a: Any, **kw: Any) -> torch.Tensor:
            calls[0] += 1
            return orig_contig(*a, **kw)

        monkeypatch.setattr(attn.indexer, "forward_contiguous", _spy_contig)
        x2051 = torch.randn(
            2051, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        out2051, _ = attn(x2051, rotary_pos_emb=rope(2051).to(device))
        out2051.float().sum().backward()
        assert calls[0] == 0

        x2052 = torch.randn(
            2052, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        out2052, _ = attn(x2052, rotary_pos_emb=rope(2052).to(device))
        out2052.float().sum().backward()
        assert calls[0] == 1

        # 2. Flat packed varlen with padding tail zeros padded positions & skips indexer
        g_flat = torch.tensor([[0] * 512 + [1] * 512 + [-1] * 64], dtype=torch.int32)
        st_flat = build_qwen4_prefix_tree_state(
            group_ids=g_flat, parent_ids=g_flat.clone(), device=device
        )
        bias_flat = SimpleNamespace(model_state={"qwen4": st_flat})
        x_flat = torch.randn(
            1088, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        out_flat, _ = attn(
            x_flat, rotary_pos_emb=rope(1088).to(device), attention_bias=bias_flat
        )
        out_flat.float().sum().backward()
        assert (out_flat[1024:] == 0).all()

        # 3. AC Recompute topk_indices cache: 1 indexer call per microbatch + 1F1B isolation
        g_sp = torch.zeros((1, 2176), dtype=torch.int32)
        st_mb0 = build_qwen4_prefix_tree_state(
            group_ids=g_sp, parent_ids=g_sp.clone(), device=device
        )
        st_mb1 = build_qwen4_prefix_tree_state(
            group_ids=g_sp, parent_ids=g_sp.clone(), device=device
        )
        b_mb0 = SimpleNamespace(model_state={"qwen4": st_mb0})
        b_mb1 = SimpleNamespace(model_state={"qwen4": st_mb1})
        r_sp = rope(2176).to(device)

        state_calls = [0]
        orig_state = attn.indexer.forward_with_state

        def _spy_state(*a: Any, **kw: Any) -> torch.Tensor:
            state_calls[0] += 1
            return orig_state(*a, **kw)

        monkeypatch.setattr(attn.indexer, "forward_with_state", _spy_state)
        monkeypatch.setenv("ART_QWEN4_CACHE_QSA_INDICES", "1")

        def _ckpt(x_in: torch.Tensor, b_obj: Any) -> torch.Tensor:
            def _fn(h: torch.Tensor) -> torch.Tensor:
                o, _ = attn(h, rotary_pos_emb=r_sp, attention_bias=b_obj)
                return o

            return tensor_parallel.checkpoint(_fn, False, x_in)

        xm0 = torch.randn(
            2176, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        xm1 = torch.randn(
            2176, 1, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        o0 = _ckpt(xm0, b_mb0)
        o1 = _ckpt(xm1, b_mb1)
        assert state_calls[0] == 2
        assert len(st_mb0._topk_cache) == 1 and len(st_mb1._topk_cache) == 1
        o0.float().sum().backward()
        assert (
            state_calls[0] == 2
            and len(st_mb0._topk_cache) == 0
            and len(st_mb1._topk_cache) == 1
        )
        o1.float().sum().backward()
        assert state_calls[0] == 2 and len(st_mb1._topk_cache) == 0
        # Outside checkpointing (`torch.no_grad()`): never populates cache
        with torch.no_grad():
            attn(xm0.detach(), rotary_pos_emb=r_sp, attention_bias=b_mb0)
        assert len(st_mb0._topk_cache) == 0
    finally:
        if created_pg and dist.is_initialized():
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


@pytest.mark.parametrize("with_state", [True, False])
def test_overlapping_checkpoints_keep_their_own_indices(with_state: bool) -> None:
    states = [Qwen4PrefixTreeState(4, (), 0) if with_state else None for _ in range(2)]
    calls = []

    def run(batch: int, phase: str) -> int:
        def compute() -> torch.Tensor:
            calls.append(batch)
            return torch.tensor(batch)

        return int(
            checkpointed_topk_indices(
                states[batch],
                phase=phase,
                layer_number=3,
                shape=(1, 2176, 256),
                device=torch.device("cpu"),
                compute=compute,
            ).item()
        )

    assert [run(i, "save") for i in range(2)] == [0, 1]
    assert [run(i, "recompute") for i in range(2)] == [0, 1]
    assert calls == ([0, 1] if with_state else [0, 1, 0, 1])
    assert all(state is None or not state._topk_cache for state in states)


@pytest.mark.parametrize("second_parent", [0, 1])
def test_qsa_terminal_padding_repeating_root(second_parent: int) -> None:
    # ART also accepts padding that repeats the initial (group, parent) pair.
    state = build_qwen4_prefix_tree_state(
        group_ids=torch.tensor([[0, 0, 1, 1, 0, 0]]),
        parent_ids=torch.tensor([[-1, -1, second_parent, second_parent, -1, -1]]),
        device=torch.device("cpu"),
    )
    row = state.rows[0]
    assert row.valid_tokens == 4
    if second_parent == 1:
        assert row.cu_seqlens is not None
        assert row.cu_seqlens.tolist() == [0, 2, row.valid_tokens]
    else:
        assert not row.is_flat_varlen


def test_overlapping_checkpoints_sharing_state_recompute_only_ambiguous_layer() -> None:
    state = Qwen4PrefixTreeState(4, (), 0)
    calls = []

    def run(batch: int, phase: str, layer: int = 3) -> int:
        def compute() -> torch.Tensor:
            calls.append((batch, layer))
            return torch.tensor(batch)

        return int(
            checkpointed_topk_indices(
                state,
                phase=phase,
                layer_number=layer,
                shape=(1, 2176, 256),
                device=torch.device("cpu"),
                compute=compute,
            ).item()
        )

    assert run(0, "save", 7) == 0
    assert run(0, "save") == 0
    assert run(1, "save") == 1
    assert run(0, "recompute") == 0
    # The first replay cannot clear the ambiguity: batch 1 is still outstanding.
    assert run(2, "save") == 2
    assert run(1, "recompute") == 1
    assert run(2, "recompute") == 2
    assert run(0, "recompute", 7) == 0
    assert calls.count((0, 7)) == 1
    assert all(entry is None for entry in state._topk_cache.values())
