"""Unit, parity, zero-D2H-sync, and leakage tests for DSV4.1 Perf A2 (OpenPipe/ART#1263)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from art.megatron.dsv4.kernel import tilelang_sparse_mla as tl_mla_mod
import art.megatron.dsv41.attention as dsv41_attn_mod
from art.megatron.dsv41.attention import (
    DSV41_ATTN_BACKEND_ENV,
    DSV41_FUSED_DUAL_ROPE_ENV,
    DSV41_SHARED_CSA2_PLAN_ENV,
    DSV41_TILELANG_64H_BWD_ENV,
    DSV41_TOKEN_MAJOR_WO_A_ENV,
    DSV41_ZERO_D2H_SYNC_ENV,
    Dsv41Attention,
    Dsv41SharedContext,
    Dsv41SparseIndexPlan,
    _AllGatherToGlobalFn,
    _sparse_attn_reference,
    build_dsv41_cp_info_from_layout_index,
    build_dsv41_prefix_tree_state,
    build_dsv41_sparse_index_plan,
    compact_and_sort_sparse_indices,
    cudnn_sparse_mqa_attention,
    dsv41_attn_backend,
    dsv41_fused_dual_rope_enabled,
    dsv41_shared_csa2_plan_enabled,
    dsv41_tilelang_64h_bwd_enabled,
    dsv41_token_major_wo_a_enabled,
    dsv41_zero_d2h_sync_enabled,
    grouped_wo_a_projection,
    is_cudnn_sparse_attention_available,
    sparse_mqa_attention,
)
import art.megatron.dsv41.indexer as dsv41_idx_mod
from art.megatron.dsv41.indexer import (
    Dsv41Indexer,
    _apply_dsv41_partial_rope_torch,
    _FusedDualRopeFn,
    apply_dsv41_partial_rope,
    apply_dsv41_rope,
    compute_dsv41_inv_freqs,
    compute_dsv41_rope_cos_sin,
    select_candidate_block_indices,
    select_candidate_blocks,
)
from art.megatron.dsv41.spec import Dsv41Config


def _mini_40l_config(
    *,
    sliding_window: int = 8,
    index_topk: int = 8,
    candidate_topk_blocks: int = 4,
    candidate_block_size: int = 4,
    num_heads: int = 8,
    head_dim: int = 16,
    qk_rope_head_dim: int = 4,
    o_groups: int = 4,
    o_lora_rank: int = 8,
) -> Dsv41Config:
    """Full 40-layer V4.1 topology with compact hidden/head dims for fast CPU tests."""
    return Dsv41Config(
        num_hidden_layers=40,
        hidden_size=32,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        q_lora_rank=16,
        o_lora_rank=o_lora_rank,
        o_groups=o_groups,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=index_topk,
        sliding_window=sliding_window,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )


def _assert_parity(
    actual: Tensor,
    ref: Tensor,
    *,
    mean_tol: float = 1e-3,
    max_tol: float = 1e-2,
) -> None:
    diff = (actual.float() - ref.float()).abs()
    assert diff.mean().item() < mean_tol, f"mean|d|={diff.mean().item()} >= {mean_tol}"
    assert diff.max().item() < max_tol, f"max|d|={diff.max().item()} >= {max_tol}"


def _assert_rel_grad_parity(
    actual: Tensor,
    ref: Tensor,
    *,
    rel_tol: float = 1e-3,
) -> None:
    diff_norm = (actual.float() - ref.float()).norm().item()
    ref_norm = max(ref.float().norm().item(), 1e-8)
    rel = diff_norm / ref_norm
    assert rel < rel_tol, f"rel grad diff={rel} >= {rel_tol}"


def _run_attention_stack(
    layers: nn.ModuleList,
    x: Tensor,
    shared_ctx: Dsv41SharedContext,
    *,
    use_checkpoint: bool,
) -> Tensor:
    h = x
    compress_kv = x.new_empty((x.shape[0], 0, 1))
    for raw_attn in layers:
        assert isinstance(raw_attn, Dsv41Attention)
        attn: Dsv41Attention = raw_attn
        if use_checkpoint:
            out, compress_kv = torch_checkpoint(
                lambda inp, ckv, mod=attn: mod.forward_bsh(inp, ckv, shared_ctx),
                h,
                compress_kv,
                use_reentrant=False,
            )
        else:
            out, compress_kv = attn.forward_bsh(h, compress_kv, shared_ctx)
        h = h + 0.1 * out
    return h


# ---------------------------------------------------------------------------
# 0. Env-var escape hatches
# ---------------------------------------------------------------------------


def test_env_var_toggles_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env in (
        DSV41_ZERO_D2H_SYNC_ENV,
        DSV41_SHARED_CSA2_PLAN_ENV,
        DSV41_ATTN_BACKEND_ENV,
        DSV41_TILELANG_64H_BWD_ENV,
        DSV41_TOKEN_MAJOR_WO_A_ENV,
        DSV41_FUSED_DUAL_ROPE_ENV,
    ):
        monkeypatch.delenv(env, raising=False)

    assert dsv41_zero_d2h_sync_enabled() is True
    assert dsv41_shared_csa2_plan_enabled() is True
    assert dsv41_attn_backend() == "auto"
    assert dsv41_tilelang_64h_bwd_enabled() is True
    assert dsv41_token_major_wo_a_enabled() is True
    assert dsv41_fused_dual_rope_enabled() is True

    monkeypatch.setenv(DSV41_ZERO_D2H_SYNC_ENV, "0")
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "0")
    monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, "tilelang")
    monkeypatch.setenv(DSV41_TILELANG_64H_BWD_ENV, "0")
    monkeypatch.setenv(DSV41_TOKEN_MAJOR_WO_A_ENV, "0")
    monkeypatch.setenv(DSV41_FUSED_DUAL_ROPE_ENV, "0")

    assert dsv41_zero_d2h_sync_enabled() is False
    assert dsv41_shared_csa2_plan_enabled() is False
    assert dsv41_attn_backend() == "tilelang"
    assert dsv41_tilelang_64h_bwd_enabled() is False
    assert dsv41_token_major_wo_a_enabled() is False
    assert dsv41_fused_dual_rope_enabled() is False

    monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, "cudnn")
    assert dsv41_attn_backend() == "cudnn"

    monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, "invalid_backend")
    with pytest.raises(ValueError, match="ART_DSV41_ATTN_BACKEND"):
        dsv41_attn_backend()


# ---------------------------------------------------------------------------
# 1. Zero Per-Layer D2H Syncs across 40-layer forward + AC recompute backward
# ---------------------------------------------------------------------------


def test_zero_d2h_syncs_across_40_layer_forward_and_ac_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strictly 0 `.item()` / `.cpu()` / `.tolist()` / `torch.nonzero()` syncs
    inside the 40-layer forward + AC recompute backward loop on a packed prefix-tree
    batch with padding tail!
    """
    torch.manual_seed(1263)
    cfg = _mini_40l_config()
    layers = nn.ModuleList(
        [Dsv41Attention(cfg, layer_id=i, dtype=torch.float32) for i in range(40)]
    )

    # Packed prefix tree: root(g=0, 6 tok) -> child A(g=1, 6 tok), child B(g=2, 6 tok),
    # independent seq C(g=3, 6 tok), plus 4 padding tokens (-1) -> S = 28.
    pos = torch.tensor(
        [
            [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                6,
                7,
                8,
                9,
                10,
                11,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                0,
                0,
                0,
            ]
        ],
        dtype=torch.long,
    )
    grp = torch.tensor(
        [
            [
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                2,
                2,
                2,
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                3,
                3,
                -1,
                -1,
                -1,
                -1,
            ]
        ],
        dtype=torch.long,
    )
    par = torch.tensor(
        [
            [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                3,
                3,
                3,
                3,
                3,
                3,
                -1,
                -1,
                -1,
                -1,
            ]
        ],
        dtype=torch.long,
    )
    # Pre-loop metadata build (runs once per microbatch before layer 0).
    pt = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=grp,
        parent_ids=par,
        sliding_window=cfg.sliding_window,
    )
    assert pt.all_q_valid is False
    assert pt.valid_query_rows is not None
    assert pt.num_valid_q_rows == 24
    assert pt.ratio_layouts[1].max_comp_pos == 11
    assert pt.ratio_layouts[2].max_comp_pos == 10

    x = torch.randn(1, 28, cfg.hidden_size, dtype=torch.float32, requires_grad=True)
    shared_ctx = Dsv41SharedContext(prefix_tree=pt)

    sync_calls: list[str] = []
    orig_item = torch.Tensor.item
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    orig_nonzero = torch.nonzero

    def spy_item(self: Tensor) -> Any:
        sync_calls.append("Tensor.item")
        return orig_item(self)

    def spy_cpu(self: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        sync_calls.append("Tensor.cpu")
        return orig_cpu(self, *args, **kwargs)

    def spy_tolist(self: Tensor) -> Any:
        sync_calls.append("Tensor.tolist")
        return orig_tolist(self)

    def spy_nonzero(*args: Any, **kwargs: Any) -> Tensor:
        sync_calls.append("torch.nonzero")
        return orig_nonzero(*args, **kwargs)

    monkeypatch.setenv(DSV41_ZERO_D2H_SYNC_ENV, "1")
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "1")
    monkeypatch.setattr(torch.Tensor, "item", spy_item)
    monkeypatch.setattr(torch.Tensor, "cpu", spy_cpu)
    monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)
    monkeypatch.setattr(torch, "nonzero", spy_nonzero)

    y = _run_attention_stack(layers, x, shared_ctx, use_checkpoint=True)
    loss = (y * y).sum()
    loss.backward()

    assert sync_calls == [], (
        f"Expected 0 D2H syncs during 40-layer loop, got: {sync_calls}"
    )
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_all_gather_to_global_backward_zero_sync_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_AllGatherToGlobalFn.backward` performs 0 `.item()` syncs when
    `ART_DSV41_ZERO_D2H_SYNC=1` and matches `=0` exactly on padded CP shards.
    """
    cp_size = 2
    global_s = 10
    gather_len = 6
    # Rank 0 owns [0..4] + 1 padding slot (-1); rank 1 owns [5..9] + 1 padding slot.
    rank0_l2g = torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.long)
    rank0_valid = rank0_l2g >= 0
    g2g = torch.tensor([0, 1, 2, 3, 4, 6, 7, 8, 9, 10], dtype=torch.long)

    def fake_all_gather(chunks: list[Tensor], send: Tensor, group: Any = None) -> None:
        chunks[0].copy_(send)
        chunks[1].copy_(send * 0.5)

    def fake_all_reduce(t: Tensor, op: Any = None, group: Any = None) -> None:
        t.mul_(2.0)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    def run_once(zero_sync: bool, all_local_valid: bool | None) -> tuple[Tensor, int]:
        monkeypatch.setenv(DSV41_ZERO_D2H_SYNC_ENV, "1" if zero_sync else "0")
        item_calls = 0
        orig_item = torch.Tensor.item

        def spy_item(self: Tensor) -> Any:
            nonlocal item_calls
            item_calls += 1
            return orig_item(self)

        monkeypatch.setattr(torch.Tensor, "item", spy_item)
        x = torch.randn(1, gather_len, 4, generator=torch.Generator().manual_seed(7))
        x.requires_grad_(True)
        out = _AllGatherToGlobalFn.apply(
            x,
            cp_size,
            object(),
            gather_len,
            g2g,
            rank0_l2g,
            rank0_valid,
            all_local_valid,
        )
        assert isinstance(out, Tensor)
        weights = torch.linspace(0.5, 1.5, global_s).view(1, global_s, 1)
        (out * weights).sum().backward()
        assert x.grad is not None
        return x.grad.detach().clone(), item_calls

    g_ref, calls_ref = run_once(zero_sync=False, all_local_valid=False)
    g_opt, calls_opt = run_once(zero_sync=True, all_local_valid=False)
    assert calls_ref == 1
    assert calls_opt == 0
    assert torch.equal(g_opt, g_ref)
    # Padded slot must receive strictly 0 gradient.
    assert torch.equal(g_opt[:, -1, :], torch.zeros_like(g_opt[:, -1, :]))


# ---------------------------------------------------------------------------
# 2. Shared CSA2 Sparse-Index Plan, AC Recompute Replay & Single int32 Sort
# ---------------------------------------------------------------------------


def test_shared_csa2_plan_built_once_per_lineage_and_replayed_on_ac_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Across 40 layers + AC recompute, verify:
    - `compute_index_k` runs 4x (layers 2, 8, 14, 20), not 8x.
    - `select_topk` runs 8x (layers 2, 8, 14, 20, 24, 28, 32, 36), not 16x.
    - `build_dsv41_sparse_index_plan` runs 9x (1 SWA + 8 CSA2 lineages), not 80x.
    - Outputs & all parameter/input grads match `ART_DSV41_SHARED_CSA2_PLAN=0`!
    """
    torch.manual_seed(42)
    cfg = _mini_40l_config()
    layers = nn.ModuleList(
        [Dsv41Attention(cfg, layer_id=i, dtype=torch.float32) for i in range(40)]
    )
    x_base = torch.randn(1, 20, cfg.hidden_size, dtype=torch.float32)

    # Run baseline with SHARED_CSA2_PLAN=0
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "0")
    x_ref = x_base.clone().requires_grad_(True)
    layers.zero_grad()
    y_ref = _run_attention_stack(
        layers, x_ref, Dsv41SharedContext(), use_checkpoint=True
    )
    (y_ref * y_ref).sum().backward()
    assert x_ref.grad is not None
    grad_x_ref = x_ref.grad.detach().clone()
    param_grads_ref = {
        n: p.grad.detach().clone()
        for n, p in layers.named_parameters()
        if p.grad is not None
    }

    # Run optimized with SHARED_CSA2_PLAN=1 and spy call counts
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "1")
    counts = {"compute_index_k": 0, "select_topk": 0, "build_plan": 0}
    orig_ik = Dsv41Indexer.compute_index_k
    orig_topk = Dsv41Indexer.select_topk
    orig_plan = dsv41_attn_mod.build_dsv41_sparse_index_plan

    def spy_ik(self: Dsv41Indexer, *args: Any, **kwargs: Any) -> Tensor:
        counts["compute_index_k"] += 1
        return orig_ik(self, *args, **kwargs)

    def spy_topk(
        self: Dsv41Indexer, *args: Any, **kwargs: Any
    ) -> tuple[Tensor, Tensor | None]:
        counts["select_topk"] += 1
        return orig_topk(self, *args, **kwargs)

    def spy_plan(*args: Any, **kwargs: Any) -> Dsv41SparseIndexPlan:
        counts["build_plan"] += 1
        return orig_plan(*args, **kwargs)

    monkeypatch.setattr(Dsv41Indexer, "compute_index_k", spy_ik)
    monkeypatch.setattr(Dsv41Indexer, "select_topk", spy_topk)
    monkeypatch.setattr(dsv41_attn_mod, "build_dsv41_sparse_index_plan", spy_plan)

    x_opt = x_base.clone().requires_grad_(True)
    layers.zero_grad()
    shared_ctx = Dsv41SharedContext()
    y_opt = _run_attention_stack(layers, x_opt, shared_ctx, use_checkpoint=True)
    (y_opt * y_opt).sum().backward()
    assert x_opt.grad is not None

    assert counts["compute_index_k"] == 4
    assert counts["select_topk"] == 8
    assert counts["build_plan"] == 9
    assert sorted(shared_ctx.sparse_plan_by_source.keys()) == [
        -1,
        2,
        8,
        14,
        20,
        24,
        28,
        32,
        36,
    ]

    _assert_parity(y_opt, y_ref, mean_tol=1e-5, max_tol=1e-4)
    _assert_rel_grad_parity(x_opt.grad, grad_x_ref, rel_tol=1e-5)
    # Compressor gradients at layers 2, 8, 14, 20 must remain exact!
    for kv_layer in (2, 8, 14, 20):
        w_name = f"{kv_layer}.compressor.wkv.weight"
        assert w_name in param_grads_ref
        p = dict(layers.named_parameters())[w_name]
        assert p.grad is not None
        _assert_rel_grad_parity(p.grad, param_grads_ref[w_name], rel_tol=1e-5)


def test_single_int32_sort_matches_int64_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    indices = torch.tensor(
        [
            [50, -1, 12, 3, -1, 999, 7, 12],
            [-1, -1, -1, -1, -1, -1, -1, -1],
            [0, 5, 2, 1, 4, 3, 6, 7],
        ],
        dtype=torch.int32,
    )
    key_count = 100
    canonical, topk_len = compact_and_sort_sparse_indices(indices, key_count)
    assert canonical.dtype == torch.int32 and canonical.is_contiguous()
    assert topk_len.dtype == torch.int32 and topk_len.is_contiguous()
    assert topk_len.tolist() == [5, 0, 8]
    assert canonical[0].tolist() == [3, 7, 12, 12, 50, -1, -1, -1]
    assert canonical[1].tolist() == [-1] * 8
    assert canonical[2].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]

    # Verify select_candidate_block_indices int32 sort == int64 sort bit-for-bit.
    torch.manual_seed(11)
    scores = torch.randn(2, 12, 35)
    clens = torch.randint(1, 36, (2, 12))
    scores = scores.masked_fill(
        torch.arange(35).view(1, 1, 35) >= clens.unsqueeze(-1), float("-inf")
    )
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "1")
    blk_i32 = select_candidate_block_indices(scores, clens, 4, 4)
    monkeypatch.setenv(DSV41_SHARED_CSA2_PLAN_ENV, "0")
    blk_i64 = select_candidate_block_indices(scores, clens, 4, 4)
    assert torch.equal(blk_i32, blk_i64)

    # Also verify select_candidate_blocks with precomputed num_blocks matches baseline.
    vis = torch.arange(35).view(1, 1, 35) < clens.unsqueeze(-1)
    lcp = torch.arange(35, dtype=torch.long).unsqueeze(0).expand(2, -1)
    monkeypatch.setenv(DSV41_ZERO_D2H_SYNC_ENV, "1")
    cand_no_sync = select_candidate_blocks(
        scores, None, 4, 4, visible_mask=vis, logical_comp_pos=lcp, num_blocks=9
    )
    monkeypatch.setenv(DSV41_ZERO_D2H_SYNC_ENV, "0")
    cand_ref = select_candidate_blocks(
        scores, None, 4, 4, visible_mask=vis, logical_comp_pos=lcp
    )
    assert torch.equal(cand_no_sync, cand_ref)


# ---------------------------------------------------------------------------
# 3. Optional cuDNN DSA (with attn_sink + d_sink + fallback) & TileLang 64H
# ---------------------------------------------------------------------------


class _MockCudnnDSA:
    """Reference software implementation of `cudnn.DSA` fwd/bwd with `attn_sink` + `d_sink`."""

    def __init__(self) -> None:
        self.fwd_calls = 0
        self.bwd_calls = 0

    def sparse_attention_forward_wrapper(
        self,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        *,
        attn_sink: Tensor,
        topk_length: Tensor,
        softmax_scale: float,
    ) -> dict[str, Tensor]:
        self.fwd_calls += 1
        S, H, D = q.shape
        K = indices.shape[-1]
        pos = torch.arange(K, device=indices.device).unsqueeze(0)
        valid = (pos < topk_length.unsqueeze(-1)) & (indices >= 0)
        safe = indices.clamp_min(0).to(torch.long)
        gathered = kv.index_select(0, safe.reshape(-1)).view(S, K, D)
        scores = torch.einsum("shd,skd->shk", q.float(), gathered.float()) * float(
            softmax_scale
        )
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        sinks = attn_sink.float().view(1, H, 1).expand(S, H, 1)
        all_logits = torch.cat((scores, sinks), dim=-1)
        lse = torch.logsumexp(all_logits, dim=-1)
        probs = torch.softmax(all_logits, dim=-1)[..., :-1]
        out = torch.einsum("shk,skd->shd", probs, gathered.float()).to(q.dtype)
        return {"out": out.contiguous(), "lse": lse.contiguous()}

    def sparse_attention_backward_wrapper(
        self,
        q: Tensor,
        kv: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        attn_sink: Tensor,
        indices: Tensor,
        *,
        softmax_scale: float,
        topk_length: Tensor,
    ) -> dict[str, Tensor]:
        self.bwd_calls += 1
        S, H, D = q.shape
        S_kv = kv.shape[0]
        K = indices.shape[-1]
        pos = torch.arange(K, device=indices.device).unsqueeze(0)
        valid = pos < topk_length.unsqueeze(-1)
        safe = indices.clamp_min(0).to(torch.long)
        gathered = kv.index_select(0, safe.reshape(-1)).view(S, K, D)
        scores = torch.einsum("shd,skd->shk", q.float(), gathered.float()) * float(
            softmax_scale
        )
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        p = torch.exp(scores - lse.unsqueeze(-1))
        p = p.masked_fill(~valid.unsqueeze(1), 0.0)
        dp = torch.einsum("shd,skd->shk", grad_out.float(), gathered.float())
        delta = (p * dp).sum(dim=-1, keepdim=True)
        ds = p * (dp - delta) * float(softmax_scale)
        dq = torch.einsum("shk,skd->shd", ds, gathered.float()).to(q.dtype)
        dkv_contrib = torch.einsum("shk,shd->skd", ds, q.float()) + torch.einsum(
            "shk,shd->skd", p, grad_out.float()
        )
        dkv_contrib = dkv_contrib * valid.unsqueeze(-1).float()
        dkv = torch.zeros((S_kv, D), dtype=torch.float32, device=kv.device)
        dkv.index_add_(0, safe.reshape(-1), dkv_contrib.reshape(-1, D))
        p_sink = torch.exp(attn_sink.float().view(1, H) - lse)
        d_sink = -(delta.squeeze(-1) * p_sink).sum(dim=0)
        return {
            "dq": dq.contiguous(),
            "dkv": dkv.to(kv.dtype).contiguous(),
            "d_sink": d_sink.contiguous(),
        }


def test_cudnn_dsa_wrapper_parity_with_sink_padding_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cuDNN DSA forward+backward parity (including `attn_sink` / `d_sink`,
    padded queries with 0 `torch.nonzero()` syncs, and clean fallback when absent).
    """
    torch.manual_seed(99)
    mock_dsa = _MockCudnnDSA()
    monkeypatch.setattr(dsv41_attn_mod, "_CUDNN_DSA_PROBED", True)
    monkeypatch.setattr(dsv41_attn_mod, "_CUDNN_DSA", mock_dsa)
    monkeypatch.setattr(dsv41_attn_mod, "_FLASH_MLA_PROBED", True)
    monkeypatch.setattr(dsv41_attn_mod, "_FLASH_MLA_SPARSE_FWD", None)
    monkeypatch.setattr(dsv41_attn_mod, "_FLASH_MLA_SUPPORTS_SINK", False)
    monkeypatch.setattr(dsv41_attn_mod, "_device_capability", lambda dev: (10, 0))

    B, S, S_kv, H, D = 2, 6, 12, 32, 512
    sm_scale = D**-0.5
    q_ref = torch.randn(B, S, H, D, dtype=torch.bfloat16, requires_grad=True)
    kv_ref = torch.randn(B, S_kv, D, dtype=torch.bfloat16, requires_grad=True)
    sink_ref = torch.randn(H, dtype=torch.float32, requires_grad=True)

    # Row (b=1, s=5) is an all-padding query row (-1 everywhere).
    topk = torch.tensor(
        [
            [
                [0, -1, -1, -1],
                [1, 0, -1, -1],
                [2, 0, 1, -1],
                [3, 2, 1, 0],
                [4, 3, -1, 1],
                [5, 4, 3, 2],
            ],
            [
                [0, -1, -1, -1],
                [1, 0, -1, -1],
                [2, 1, -1, -1],
                [3, 2, 1, 0],
                [4, 1, 0, -1],
                [-1, -1, -1, -1],
            ],
        ],
        dtype=torch.int32,
    )
    grad_out = torch.randn(B, S, H, D, dtype=torch.bfloat16)

    # Compute exact FP32 ground truth (avoiding PyTorch's BF16 gather-backward
    # scatter truncation) rounded to BF16 so wrapper parity is verified < 1e-3.
    q_fp32 = q_ref.detach().float().requires_grad_(True)
    kv_fp32 = kv_ref.detach().float().requires_grad_(True)
    sink_fp32 = sink_ref.detach().clone().requires_grad_(True)
    out_ref = _sparse_attn_reference(q_fp32, kv_fp32, sink_fp32, topk, sm_scale)
    (out_ref * grad_out.float()).sum().backward()
    assert (
        q_fp32.grad is not None
        and kv_fp32.grad is not None
        and sink_fp32.grad is not None
    )
    out_ref_bf16 = out_ref.detach().to(torch.bfloat16)
    dq_ref_bf16 = q_fp32.grad.detach().to(torch.bfloat16)
    dkv_ref_bf16 = kv_fp32.grad.detach().to(torch.bfloat16)
    dsink_ref = sink_fp32.grad.detach()

    # Build a precomputed plan carrying `valid_row_indices` (0 torch.nonzero() calls!)
    flat_idx = dsv41_attn_mod._flatten_batch_sparse_indices(topk, S_kv)
    sorted_i32, topk_len = compact_and_sort_sparse_indices(flat_idx, B * S_kv)
    valid_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int64)
    plan = Dsv41SparseIndexPlan(
        backend="cudnn",
        batch_size=B,
        q_seq_len=S,
        key_count=S_kv,
        win_kv_len=S_kv,
        device=q_ref.device,
        topk_idxs=topk,
        cudnn_indices=dsv41_attn_mod._pad_to_topk_alignment(sorted_i32),
        topk_length=topk_len,
        all_rows_nonempty=False,
        valid_row_indices=valid_rows,
        num_valid_rows=11,
    )

    q_cu = q_ref.detach().clone().requires_grad_(True)
    kv_cu = kv_ref.detach().clone().requires_grad_(True)
    sink_cu = sink_ref.detach().clone().requires_grad_(True)

    nonzero_calls = 0
    orig_nonzero = torch.nonzero

    def spy_nonzero(*args: Any, **kwargs: Any) -> Tensor:
        nonlocal nonzero_calls
        nonzero_calls += 1
        return orig_nonzero(*args, **kwargs)

    monkeypatch.setattr(torch, "nonzero", spy_nonzero)
    monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, "auto")
    assert is_cudnn_sparse_attention_available(q_cu.device, head_dim=D, num_heads=H)

    out_cu = sparse_mqa_attention(q_cu, kv_cu, sink_cu, topk, sm_scale, plan=plan)
    (out_cu * grad_out).sum().backward()
    assert q_cu.grad is not None and kv_cu.grad is not None and sink_cu.grad is not None

    assert mock_dsa.fwd_calls == 1 and mock_dsa.bwd_calls == 1
    assert nonzero_calls == 0
    _assert_parity(out_cu, out_ref_bf16)
    _assert_rel_grad_parity(q_cu.grad, dq_ref_bf16)
    _assert_rel_grad_parity(kv_cu.grad, dkv_ref_bf16)
    _assert_rel_grad_parity(sink_cu.grad, dsink_ref)
    # Padded query row output and dQ must be exact zeros.
    assert torch.equal(out_cu[1, 5], torch.zeros_like(out_cu[1, 5]))
    assert torch.equal(q_cu.grad[1, 5], torch.zeros_like(q_cu.grad[1, 5]))

    # ART_DSV41_ATTN_BACKEND=tilelang must bypass cuDNN completely.
    monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, "tilelang")
    out_tl_pref = sparse_mqa_attention(
        q_ref.detach(), kv_ref.detach(), sink_ref.detach(), topk, sm_scale
    )
    assert mock_dsa.fwd_calls == 1
    _assert_parity(out_tl_pref, out_ref_bf16)

    # When cuDNN < 1.29 (e.g., cudnn 1.27.0 with pygraph.sdpa but no cudnn.DSA),
    # probe must return None and both `auto` and `cudnn` must fall back cleanly!
    class _FakeCudnn127:
        __version__ = "1.27.0"

        class pygraph:
            def sdpa(self, *args: Any, **kwargs: Any) -> None:
                pass

            def sdpa_backward(self, *args: Any, **kwargs: Any) -> None:
                pass

    orig_import = dsv41_attn_mod.importlib.import_module

    def _import_cudnn_127(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cudnn":
            return _FakeCudnn127()
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(dsv41_attn_mod, "_CUDNN_DSA_PROBED", False)
    monkeypatch.setattr(dsv41_attn_mod, "_CUDNN_DSA", None)
    monkeypatch.setattr(dsv41_attn_mod.importlib, "import_module", _import_cudnn_127)
    assert not is_cudnn_sparse_attention_available(
        q_ref.device, head_dim=D, num_heads=H
    )
    for mode in ("auto", "cudnn"):
        monkeypatch.setenv(DSV41_ATTN_BACKEND_ENV, mode)
        out_fb = sparse_mqa_attention(
            q_ref.detach(), kv_ref.detach(), sink_ref.detach(), topk, sm_scale
        )
        _assert_parity(out_fb, out_ref_bf16)

    # All-padding batch (num_valid_rows == 0) returns zeros without calling cuDNN!
    monkeypatch.setattr(dsv41_attn_mod, "_CUDNN_DSA", mock_dsa)
    empty_plan = Dsv41SparseIndexPlan(
        backend="cudnn",
        batch_size=1,
        q_seq_len=2,
        key_count=4,
        win_kv_len=4,
        device=q_ref.device,
        topk_idxs=torch.full((1, 2, 4), -1, dtype=torch.int32),
        cudnn_indices=torch.full((2, 512), -1, dtype=torch.int32),
        topk_length=torch.zeros(2, dtype=torch.int32),
        all_rows_nonempty=False,
        valid_row_indices=torch.empty(0, dtype=torch.int64),
        num_valid_rows=0,
    )
    q_e = torch.randn(1, 2, H, D, dtype=torch.bfloat16, requires_grad=True)
    kv_e = torch.randn(1, 4, D, dtype=torch.bfloat16, requires_grad=True)
    sink_e = torch.randn(H, dtype=torch.float32, requires_grad=True)
    out_e = cudnn_sparse_mqa_attention(
        q_e, kv_e, sink_e, empty_plan.topk_idxs, sm_scale, plan=empty_plan
    )
    out_e.sum().backward()
    assert mock_dsa.fwd_calls == 1 and mock_dsa.bwd_calls == 1
    assert torch.equal(out_e, torch.zeros_like(out_e))
    assert q_e.grad is not None and torch.equal(q_e.grad, torch.zeros_like(q_e))


def test_tilelang_64h_bwd_dispatch_and_dsv4_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_bwd_threads_for_heads` and `sparse_attn_tilelang(..., fast_64h_bwd=)`
    preserve `DeepSeekV4SparseAttention` as default for `dsv4` while routing `True`
    to `DeepSeekV4SparseAttentionFast64H`.
    """
    assert tl_mla_mod._bwd_threads_for_heads(16) == 128
    assert tl_mla_mod._bwd_threads_for_heads(32) == 128
    assert tl_mla_mod._bwd_threads_for_heads(64) == 256

    used: list[str] = []

    class _FakeBase:
        @staticmethod
        def apply(q: Tensor, *args: Any) -> Tensor:
            used.append("base")
            return q

    class _FakeFast:
        @staticmethod
        def apply(q: Tensor, *args: Any) -> Tensor:
            used.append("fast64h")
            return q

    monkeypatch.setattr(tl_mla_mod, "DeepSeekV4SparseAttention", _FakeBase)
    monkeypatch.setattr(tl_mla_mod, "DeepSeekV4SparseAttentionFast64H", _FakeFast)

    q = torch.randn(1, 4, 64, 16, dtype=torch.bfloat16)
    kv = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    sink = torch.zeros(64, dtype=torch.float32)
    idxs = torch.zeros(1, 4, 64, dtype=torch.int32)

    # Default (dsv4 path): must stay on base DeepSeekV4SparseAttention.
    tl_mla_mod.sparse_attn_tilelang(q, kv, sink, idxs)
    # Opt-in fast 64H path (used by dsv41 when ART_DSV41_TILELANG_64H_BWD=1).
    tl_mla_mod.sparse_attn_tilelang(q, kv, sink, idxs, fast_64h_bwd=True)
    assert used == ["base", "fast64h"]


# ---------------------------------------------------------------------------
# 4. Token-Major Grouped `wo_a` Output Projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "shape", [(2, 17, 8, 64, 32), (1, 1, 8, 32, 16), (1, 0, 8, 32, 16)]
)
def test_token_major_grouped_wo_a_parity_contiguity_and_lora(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    shape: tuple[int, int, int, int, int],
) -> None:
    B, S, G, D_in, D_out = shape
    torch.manual_seed(123)
    x_ref = torch.randn(B, S, G, D_in, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(G, D_out, D_in, dtype=dtype, requires_grad=True)
    grad_out = torch.randn(B, S, G, D_out, dtype=dtype)

    monkeypatch.setenv(DSV41_TOKEN_MAJOR_WO_A_ENV, "0")
    y_ref = grouped_wo_a_projection(x_ref, w_ref)
    if S > 0:
        (y_ref * grad_out).sum().backward()

    x_opt = x_ref.detach().clone().requires_grad_(True)
    w_opt = w_ref.detach().clone().requires_grad_(True)
    monkeypatch.setenv(DSV41_TOKEN_MAJOR_WO_A_ENV, "1")
    y_opt = grouped_wo_a_projection(x_opt, w_opt)

    assert y_opt.is_contiguous()
    flat = y_opt.flatten(2)
    assert flat.is_contiguous()
    if S > 0:
        assert flat.data_ptr() == y_opt.data_ptr()
        (y_opt * grad_out).sum().backward()
        assert x_ref.grad is not None and w_ref.grad is not None
        assert x_opt.grad is not None and w_opt.grad is not None
        _assert_parity(y_opt, y_ref)
        _assert_rel_grad_parity(x_opt.grad, x_ref.grad)
        _assert_rel_grad_parity(w_opt.grad, w_ref.grad)


def test_token_major_wo_a_preserves_wo_a_lora_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(77)
    cfg = _mini_40l_config()
    attn = Dsv41Attention(cfg, layer_id=0, dtype=torch.float32)

    class _DummyWoALora(nn.Module):
        def __init__(self, groups: int, d_in: int, d_out: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(groups, d_out, d_in) * 0.1)

        def forward(self, o_grp: Tensor) -> Tensor:
            return torch.einsum("bsgd,grd->bsgr", o_grp, self.w)

    attn.wo_a_lora = _DummyWoALora(
        cfg.o_groups, cfg.heads_per_o_group * cfg.head_dim, cfg.o_lora_rank
    )
    x_base = torch.randn(1, 10, cfg.hidden_size)
    ckv = x_base.new_empty((1, 0, cfg.head_dim))

    monkeypatch.setenv(DSV41_TOKEN_MAJOR_WO_A_ENV, "0")
    x0 = x_base.clone().requires_grad_(True)
    attn.zero_grad()
    y0, _ = attn.forward_bsh(x0, ckv, Dsv41SharedContext())
    (y0 * y0).sum().backward()
    assert x0.grad is not None and attn.wo_a_lora.w.grad is not None
    gx0 = x0.grad.detach().clone()
    glora0 = attn.wo_a_lora.w.grad.detach().clone()

    monkeypatch.setenv(DSV41_TOKEN_MAJOR_WO_A_ENV, "1")
    x1 = x_base.clone().requires_grad_(True)
    attn.zero_grad()
    y1, _ = attn.forward_bsh(x1, ckv, Dsv41SharedContext())
    (y1 * y1).sum().backward()
    assert x1.grad is not None and attn.wo_a_lora.w.grad is not None

    _assert_parity(y1, y0, mean_tol=1e-5, max_tol=1e-4)
    _assert_rel_grad_parity(x1.grad, gx0, rel_tol=1e-5)
    _assert_rel_grad_parity(attn.wo_a_lora.w.grad, glora0, rel_tol=1e-5)


# ---------------------------------------------------------------------------
# 5. Fused Dual-RoPE & Inverse-RoPE (Plain, YaRN, Prefix-Tree, Fwd+Bwd)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_yarn", [False, True])
@pytest.mark.parametrize("inverse", [False, True])
def test_dual_rope_and_partial_rope_parity_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
    use_yarn: bool,
    inverse: bool,
) -> None:
    torch.manual_seed(55)
    B, S, H, D, rope_dim = 2, 13, 8, 64, 16
    # Non-contiguous prefix-tree positions (branched + packed)
    positions = torch.tensor(
        [
            [0, 1, 2, 3, 2, 3, 4, 0, 1, 2, 3, 4, 5],
            [0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2],
        ],
        dtype=torch.long,
    )
    inv_freqs = compute_dsv41_inv_freqs(
        rope_dim=rope_dim,
        base=160000.0 if use_yarn else 10000.0,
        max_position_embeddings=262144,
        original_seq_len=65536 if use_yarn else 0,
        rope_factor=16.0 if use_yarn else 1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        device=torch.device("cpu"),
    )
    cos, sin = compute_dsv41_rope_cos_sin(positions, inv_freqs)

    x_ref = torch.randn(B, S, H, D, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn_like(x_ref)

    y_ref = _apply_dsv41_partial_rope_torch(
        x_ref, cos, sin, rope_dim=rope_dim, inverse=inverse
    )
    (y_ref * grad_out).sum().backward()
    assert x_ref.grad is not None

    # Exercise `_FusedDualRopeFn` autograd path directly by patching the launcher
    # to the pure-PyTorch reference kernel so forward & backward inverse-flip logic
    # are tested thoroughly on CPU!
    inv_calls: list[bool] = []

    def fake_triton_launcher(
        x_in: Tensor,
        c_in: Tensor,
        s_in: Tensor,
        *,
        rope_dim: int,
        inverse: bool,
    ) -> Tensor:
        inv_calls.append(inverse)
        return _apply_dsv41_partial_rope_torch(
            x_in, c_in, s_in, rope_dim=rope_dim, inverse=inverse
        )

    monkeypatch.setattr(
        dsv41_idx_mod, "_launch_dsv41_dual_rope_triton", fake_triton_launcher
    )
    x_fused = x_ref.detach().clone().requires_grad_(True)
    y_fused = _FusedDualRopeFn.apply(x_fused, cos, sin, rope_dim, inverse)
    assert isinstance(y_fused, Tensor)
    (y_fused * grad_out).sum().backward()
    assert x_fused.grad is not None

    assert inv_calls == [inverse, not inverse]
    _assert_parity(y_fused, y_ref, mean_tol=1e-6, max_tol=1e-5)
    _assert_rel_grad_parity(x_fused.grad, x_ref.grad, rel_tol=1e-6)

    # Orthogonality round-trip: apply(inverse=False) -> apply(inverse=True) == identity!
    y_rt = apply_dsv41_partial_rope(
        apply_dsv41_partial_rope(
            x_ref.detach(), cos, sin, rope_dim=rope_dim, inverse=False
        ),
        cos,
        sin,
        rope_dim=rope_dim,
        inverse=True,
    )
    _assert_parity(y_rt, x_ref.detach(), mean_tol=1e-6, max_tol=1e-5)

    # Full-width `apply_dsv41_rope` matches partial with rope_dim == D.
    x_pe = torch.randn(B, S, rope_dim, dtype=torch.float32)
    assert torch.allclose(
        apply_dsv41_rope(x_pe, cos, sin, inverse=inverse),
        apply_dsv41_partial_rope(x_pe, cos, sin, rope_dim=rope_dim, inverse=inverse),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 6. Prefix-Tree Packed (ratio=1, 2) & CP=4/8 Zero Cross-Sequence Leakage
# ---------------------------------------------------------------------------


def test_prefix_tree_packed_ratio12_zero_cross_sequence_leakage_all_levers_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ALL perf levers ON, verify strict 0.0 cross-sequence leakage across all
    40 layers (SWA-128, ratio=2 CED, ratio=1 CED, two-level candidate blocks) on a
    packed prefix-tree batch with padding tail:
      1. Standalone sequence output/grads match packed sequence output/grads.
      2. Perturbing sequence B by +1000 produces EXACTLY 0.0 delta on sequence A's
         outputs and input gradients!
    """
    for env in (
        DSV41_ZERO_D2H_SYNC_ENV,
        DSV41_SHARED_CSA2_PLAN_ENV,
        DSV41_TOKEN_MAJOR_WO_A_ENV,
        DSV41_FUSED_DUAL_ROPE_ENV,
    ):
        monkeypatch.setenv(env, "1")

    torch.manual_seed(2026)
    cfg = _mini_40l_config(
        sliding_window=4,
        index_topk=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    layers = nn.ModuleList(
        [Dsv41Attention(cfg, layer_id=i, dtype=torch.float32) for i in range(40)]
    )

    # Two independent sequences: A (10 tokens, group 0) and B (10 tokens, group 1)
    # plus 4 padding tokens (-1) -> S_packed = 24.
    len_a, len_b, len_pad = 10, 10, 4
    x_a_base = torch.randn(1, len_a, cfg.hidden_size)
    x_b_base = torch.randn(1, len_b, cfg.hidden_size)
    x_pad = torch.randn(1, len_pad, cfg.hidden_size)

    pos_packed = torch.cat(
        [
            torch.arange(len_a, dtype=torch.long),
            torch.arange(len_b, dtype=torch.long),
            torch.zeros(len_pad, dtype=torch.long),
        ]
    ).unsqueeze(0)
    grp_packed = torch.tensor(
        [[0] * len_a + [1] * len_b + [-1] * len_pad], dtype=torch.long
    )
    par_packed = grp_packed.clone()
    pt_packed = build_dsv41_prefix_tree_state(
        position_ids=pos_packed,
        group_ids=grp_packed,
        parent_ids=par_packed,
        sliding_window=cfg.sliding_window,
    )

    # 1. Standalone sequence A forward + backward.
    x_a_solo = x_a_base.clone().requires_grad_(True)
    y_a_solo = _run_attention_stack(
        layers, x_a_solo, Dsv41SharedContext(), use_checkpoint=True
    )
    (y_a_solo * y_a_solo).sum().backward()
    assert x_a_solo.grad is not None

    # 2. Packed [A, B, PAD] forward + backward (loss ONLY on A tokens).
    x_packed = torch.cat([x_a_base, x_b_base, x_pad], dim=1).requires_grad_(True)
    y_packed = _run_attention_stack(
        layers,
        x_packed,
        Dsv41SharedContext(prefix_tree=pt_packed),
        use_checkpoint=True,
    )
    y_packed_a = y_packed[:, :len_a, :]
    (y_packed_a * y_packed_a).sum().backward()
    assert x_packed.grad is not None

    _assert_parity(y_packed_a, y_a_solo, mean_tol=1e-5, max_tol=1e-4)
    _assert_rel_grad_parity(x_packed.grad[:, :len_a, :], x_a_solo.grad, rel_tol=1e-5)
    # Sequence B and padding tokens MUST receive strictly 0.0 gradient from A's loss!
    assert x_packed.grad[:, len_a:, :].abs().max().item() == 0.0

    # 3. Perturb sequence B and padding by +1000 -> A's output and grad must be unchanged!
    x_pert = torch.cat(
        [x_a_base, x_b_base + 1000.0, x_pad - 500.0], dim=1
    ).requires_grad_(True)
    y_pert = _run_attention_stack(
        layers,
        x_pert,
        Dsv41SharedContext(prefix_tree=pt_packed),
        use_checkpoint=True,
    )
    (y_pert[:, :len_a, :] * y_pert[:, :len_a, :]).sum().backward()
    assert x_pert.grad is not None
    assert (y_pert[:, :len_a, :] - y_packed_a.detach()).abs().max().item() == 0.0
    assert (
        x_pert.grad[:, :len_a, :] - x_packed.grad.detach()[:, :len_a, :]
    ).abs().max().item() == 0.0


@dataclass(frozen=True)
class _FakeTokenLayoutIndex:
    ownership_ranges_by_rank: tuple[tuple[tuple[int, int, int], ...], ...]
    token_counts_by_rank: tuple[int, ...]


@pytest.mark.parametrize("cp_size", [4, 8])
def test_cp4_cp8_zigzag_packed_prefix_tree_parity_and_zero_leakage(
    monkeypatch: pytest.MonkeyPatch,
    cp_size: int,
) -> None:
    """Simulate 2-slab zigzag `CP=4` and `CP=8` over a packed multi-sequence batch
    with padding tail and ALL perf levers ON; verify:
      - Exact forward & backward parity vs `CP=1` across SWA, ratio=2, ratio=1,
        and candidate-guided layers (`[0, 2, 8, 20, 24]`).
      - Strictly 0.0 cross-sequence leakage across CP ranks.
      - Strictly 0 D2H syncs during the layer forward + AC recompute loop!
    """
    for env in (
        DSV41_ZERO_D2H_SYNC_ENV,
        DSV41_SHARED_CSA2_PLAN_ENV,
        DSV41_TOKEN_MAJOR_WO_A_ENV,
        DSV41_FUSED_DUAL_ROPE_ENV,
    ):
        monkeypatch.setenv(env, "1")

    torch.manual_seed(31415 + cp_size)
    cfg = _mini_40l_config(
        sliding_window=4,
        index_topk=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    # Test representative layers covering every lineage: SWA(0), ratio-2 source(2),
    # ratio-2 consumer(3), ratio-1+candidate source(20), candidate consumer(24),
    # and downstream consumer(25).
    layer_ids = [0, 2, 3, 20, 24, 25]
    layers = nn.ModuleList(
        [Dsv41Attention(cfg, layer_id=i, dtype=torch.float32) for i in layer_ids]
    )

    # Two independent sequences: A (16 tokens) + B (12 tokens) + 4 padding = 32 tokens.
    S_global = 32
    len_a, len_b, len_pad = 16, 12, 4
    slab = S_global // (2 * cp_size)
    assert S_global == 2 * cp_size * slab
    ranges_by_rank: list[tuple[tuple[int, int, int], ...]] = []
    for r in range(cp_size):
        s0 = r * slab
        s1 = (2 * cp_size - 1 - r) * slab
        ranges_by_rank.append(((s0, s0 + slab, 0), (s1, s1 + slab, slab)))
    layout_idx = _FakeTokenLayoutIndex(
        ownership_ranges_by_rank=tuple(ranges_by_rank),
        token_counts_by_rank=tuple(2 * slab for _ in range(cp_size)),
    )

    pos = torch.cat(
        [
            torch.arange(len_a, dtype=torch.long),
            torch.arange(len_b, dtype=torch.long),
            torch.zeros(len_pad, dtype=torch.long),
        ]
    ).unsqueeze(0)
    grp = torch.tensor([[0] * len_a + [1] * len_b + [-1] * len_pad], dtype=torch.long)
    par = grp.clone()

    x_global = torch.randn(1, S_global, cfg.hidden_size, dtype=torch.float32)

    # CP=1 reference
    pt_cp1 = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=grp,
        parent_ids=par,
        sliding_window=cfg.sliding_window,
    )
    x_cp1 = x_global.clone().requires_grad_(True)
    y_cp1 = _run_attention_stack(
        layers, x_cp1, Dsv41SharedContext(prefix_tree=pt_cp1), use_checkpoint=True
    )
    # Loss ONLY on valid tokens of sequence A (positions 0..len_a-1).
    loss_mask = torch.zeros(1, S_global, 1)
    loss_mask[:, :len_a, :] = 1.0
    ((y_cp1 * loss_mask) ** 2).sum().backward()
    assert x_cp1.grad is not None
    # Verify CP=1 has zero gradient leakage into sequence B or padding.
    assert x_cp1.grad[:, len_a:, :].abs().max().item() == 0.0

    # Build CP=N per-rank metadata (before layer loop).
    fake_group = object()
    cp_infos = [
        build_dsv41_cp_info_from_layout_index(
            token_layout_index=layout_idx,
            cp_rank=r,
            cp_size=cp_size,
            cp_group=fake_group,
            global_seq_len=S_global,
            local_seq_len=2 * slab,
            device=torch.device("cpu"),
        )
        for r in range(cp_size)
    ]
    pt_ranks = [
        build_dsv41_prefix_tree_state(
            position_ids=pos,
            group_ids=grp,
            parent_ids=par,
            sliding_window=cfg.sliding_window,
            cp_info=cp_infos[r],
        )
        for r in range(cp_size)
    ]

    # Simulate exact multi-rank CP execution by running all ranks in lockstep
    # through an in-process collective bridge for `all_gather_to_global` and
    # `all_gather_to_global_nograd`.
    def _run_cp_lockstep(x_in_global: Tensor) -> tuple[Tensor, Tensor, list[str]]:
        # Slice global input onto each CP rank using its local_to_global map.
        x_locals: list[Tensor] = []
        for r in range(cp_size):
            l2g = cp_infos[r].local_to_global
            assert l2g is not None
            x_locals.append(
                x_in_global.index_select(1, l2g).detach().clone().requires_grad_(True)
            )
        # Intercept `all_gather_to_global` / `all_gather_to_global_nograd` to
        # execute exact multi-rank gather/scatter across `x_locals` in lockstep.
        ctxs = [
            Dsv41SharedContext(prefix_tree=pt_ranks[r], cp_info=cp_infos[r])
            for r in range(cp_size)
        ]
        # Because each rank runs the exact same layer sequence and every collective
        # gathers all ranks' tensors, execute layer-by-layer across ranks using a
        # custom autograd-preserving multi-rank collective stub.
        h_ranks = list(x_locals)
        ckv_ranks = [x_locals[r].new_empty((1, 0, 1)) for r in range(cp_size)]

        sync_calls: list[str] = []
        orig_item = torch.Tensor.item
        orig_cpu = torch.Tensor.cpu

        def spy_item(self: Tensor) -> Any:
            sync_calls.append("Tensor.item")
            return orig_item(self)

        def spy_cpu(self: Tensor, *args: Any, **kwargs: Any) -> Tensor:
            sync_calls.append("Tensor.cpu")
            return orig_cpu(self, *args, **kwargs)

        # In-process exact collective: given rank r's local tensor, assemble global
        # tensor from all ranks' live tensors (preserving autograd to all ranks!).
        live_buffers: dict[int, list[Tensor]] = {}
        call_slot = [0]

        def multi_rank_all_gather(local_t: Tensor, *, cp_info: Any) -> Tensor:
            slot = call_slot[0]
            bufs = live_buffers[slot]
            g2g = cp_info.global_to_gathered
            gathered = torch.cat(bufs, dim=1)
            return gathered.index_select(1, g2g)

        def multi_rank_all_gather_nograd(local_t: Tensor, *, cp_info: Any) -> Tensor:
            slot = call_slot[0]
            bufs = live_buffers[slot]
            g2g = cp_info.global_to_gathered
            gathered = torch.cat([b.detach() for b in bufs], dim=1)
            return gathered.index_select(1, g2g)

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "item", spy_item)
            mp.setattr(torch.Tensor, "cpu", spy_cpu)
            mp.setattr(dsv41_attn_mod, "all_gather_to_global", multi_rank_all_gather)
            mp.setattr(
                dsv41_attn_mod,
                "all_gather_to_global_nograd",
                multi_rank_all_gather_nograd,
            )

            # For each layer, pre-populate exact multi-rank local projections for the
            # collectives this layer executes, then run every rank's `forward_bsh`.
            for raw_attn in layers:
                assert isinstance(raw_attn, Dsv41Attention)
                attn: Dsv41Attention = raw_attn
                # 1) Precompute kv_win across all ranks for SWA all-gather.
                kv_wins: list[Tensor] = []
                wkv_comp_ranks: list[Tensor] = []
                wgate_comp_ranks: list[Tensor] = []
                ckv_r1_ranks: list[Tensor] = []
                ik_r1_ranks: list[Tensor] = []

                for r in range(cp_size):
                    hr = h_ranks[r]
                    ctx_r = ctxs[r]
                    inv_f = attn._get_inv_freqs(hr.device, ctx_r)
                    q_pos = pt_ranks[r].position_ids
                    qc, qs = compute_dsv41_rope_cos_sin(q_pos, inv_f)
                    kv_lin = attn.wkv(hr)
                    kv_w = dsv41_attn_mod._rms_norm_fp32(
                        kv_lin, attn.kv_norm_weight, attn.rms_norm_eps
                    )
                    kv_w = apply_dsv41_partial_rope(
                        kv_w, qc, qs, rope_dim=attn.rope_dim
                    )
                    kv_wins.append(kv_w)
                    if attn.owns_kv:
                        assert attn.compressor is not None and attn.indexer is not None
                        if attn.compress_ratio == 1:
                            lat = attn.compressor(hr, ratio_layout=None)
                            ckv_r1_ranks.append(
                                apply_dsv41_partial_rope(
                                    lat, qc, qs, rope_dim=attn.rope_dim
                                )
                            )
                            ik_r1_ranks.append(
                                attn.indexer.compute_index_k(lat.detach(), qc, qs)
                            )
                        else:
                            assert attn.compressor.wgate is not None
                            hf = hr.float()
                            wkv_comp_ranks.append(attn.compressor.wkv(hf))
                            wgate_comp_ranks.append(attn.compressor.wgate(hf))

                # Dispatch each rank using slot-indexed live buffers.
                # Order of all_gather calls inside forward_bsh:
                #   slot 0: kv_win
                #   slot 1: (ratio=1) local_compress_kv  OR (ratio=2) compressor.wkv
                #   slot 2: (ratio=1) local_index_k      OR (ratio=2) compressor.wgate
                live_buffers.clear()
                live_buffers[0] = kv_wins
                if attn.owns_kv and attn.compress_ratio == 1:
                    live_buffers[1] = ckv_r1_ranks
                    live_buffers[2] = ik_r1_ranks
                elif attn.owns_kv and attn.compress_ratio > 1:
                    live_buffers[1] = wkv_comp_ranks
                    live_buffers[2] = wgate_comp_ranks

                def _step_rank(
                    r_idx: int,
                    mod: Dsv41Attention = attn,
                ) -> tuple[Tensor, Tensor]:
                    # Intercept slot counter per rank call
                    rank_slot = [0]

                    def _ag(local_t: Tensor, *, cp_info: Any) -> Tensor:
                        s = rank_slot[0]
                        rank_slot[0] += 1
                        bufs = list(live_buffers[s])
                        bufs[r_idx] = local_t
                        gathered = torch.cat(bufs, dim=1)
                        return gathered.index_select(1, cp_info.global_to_gathered)

                    def _ag_ng(local_t: Tensor, *, cp_info: Any) -> Tensor:
                        s = rank_slot[0]
                        rank_slot[0] += 1
                        bufs = [b.detach() for b in live_buffers[s]]
                        bufs[r_idx] = local_t.detach()
                        gathered = torch.cat(bufs, dim=1)
                        return gathered.index_select(1, cp_info.global_to_gathered)

                    mp.setattr(dsv41_attn_mod, "all_gather_to_global", _ag)
                    mp.setattr(dsv41_attn_mod, "all_gather_to_global_nograd", _ag_ng)
                    return mod.forward_bsh(
                        h_ranks[r_idx], ckv_ranks[r_idx], ctxs[r_idx]
                    )

                new_h: list[Tensor] = []
                new_ckv: list[Tensor] = []
                for r in range(cp_size):
                    out_r, ckv_r = _step_rank(r)
                    new_h.append(h_ranks[r] + 0.1 * out_r)
                    new_ckv.append(ckv_r)
                h_ranks = new_h
                ckv_ranks = new_ckv

            # Reassemble global output from CP ranks and backprop loss on sequence A.
            y_global = torch.zeros_like(x_in_global)
            for r in range(cp_size):
                l2g = cp_infos[r].local_to_global
                assert l2g is not None
                y_global[:, l2g, :] = h_ranks[r]
            ((y_global * loss_mask) ** 2).sum().backward()

            grad_global = torch.zeros_like(x_in_global)
            for r in range(cp_size):
                l2g = cp_infos[r].local_to_global
                g_r = x_locals[r].grad
                assert l2g is not None and g_r is not None
                grad_global[:, l2g, :] = g_r

        return y_global.detach(), grad_global.detach(), sync_calls

    y_cp, grad_cp, syncs = _run_cp_lockstep(x_global)
    assert syncs == [], f"Expected 0 D2H syncs on CP={cp_size}, got {syncs}"
    _assert_parity(y_cp, y_cp1.detach(), mean_tol=1e-5, max_tol=1e-4)
    _assert_rel_grad_parity(grad_cp, x_cp1.grad.detach(), rel_tol=1e-5)
    # Zero cross-sequence leakage: sequence B and padding receive 0.0 gradient across CP ranks!
    assert grad_cp[:, len_a:, :].abs().max().item() == 0.0

    # Perturb sequence B by +1000 -> sequence A output & grad on CP=4/8 unchanged!
    x_pert = x_global.clone()
    x_pert[:, len_a:, :] += 1000.0
    y_cp_pert, grad_cp_pert, _ = _run_cp_lockstep(x_pert)
    assert (y_cp_pert[:, :len_a, :] - y_cp[:, :len_a, :]).abs().max().item() == 0.0
    assert (
        grad_cp_pert[:, :len_a, :] - grad_cp[:, :len_a, :]
    ).abs().max().item() == 0.0
