"""Unit and numerical parity tests for GLM-5.3-Flash (`glm5_next`) building blocks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from art.megatron.glm53.fp8_experts import (  # noqa: E402
    dequant_block128_fp8_2d,
    dequant_block128_fp8_3d,
    quant_block128_fp8,
)
from art.megatron.glm53.kpool_indexer import (  # noqa: E402
    Glm5NextKpoolIndexer,
    aligned_kpool_topk_width,
)
from art.megatron.glm53.mhc import (  # noqa: E402
    Glm5NextFinalNorm,
    Glm5NextHyperConnection,
)


def test_mhc_doubly_stochastic_and_unweighted_mean_collapse() -> None:
    torch.manual_seed(0)
    hc = Glm5NextHyperConnection(hidden_size=64, hc_mult=4, hc_sinkhorn_iters=20)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    streams = hc.expand(x, 4)
    assert streams.shape == (2, 16, 4, 64)
    post, comb, layer_in = hc.pre(streams)
    assert layer_in.shape == (2, 16, 64)
    assert post.shape == (2, 16, 4)
    assert comb.shape == (2, 16, 4, 4)
    # Sinkhorn doubly-stochastic check (rows and cols sum to ~1)
    assert torch.allclose(
        comb.sum(dim=-1), torch.ones_like(comb.sum(dim=-1)), atol=1e-3
    )
    assert torch.allclose(
        comb.sum(dim=-2), torch.ones_like(comb.sum(dim=-2)), atol=1e-3
    )
    updated = hc.post(layer_in, streams, post, comb)
    assert updated.shape == streams.shape
    final_norm = Glm5NextFinalNorm(64, eps=1e-5)
    out = final_norm(updated)
    assert out.shape == (2, 16, 64)


def test_kpool_indexer_tail_and_causal_invariants() -> None:
    torch.manual_seed(0)
    idx = Glm5NextKpoolIndexer(
        hidden_size=64,
        q_lora_rank=32,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=16,
        index_kpool=4,
        always_select_tail=True,
    ).to(torch.bfloat16)
    assert (
        aligned_kpool_topk_width(index_topk=2048, index_kpool=4, tile_align=64) == 2112
    )
    h = torch.randn(1, 30, 64, dtype=torch.bfloat16)
    qr = torch.randn(1, 30, 32, dtype=torch.bfloat16)
    out = idx(h, qr, pad_to_tile=None)
    assert out.shape == (1, 30, 19)  # 16 + 3 tail
    # Every valid selected index must be strictly causal (<= q_pos)
    for q_pos in range(30):
        row = out[0, q_pos]
        valid = row[row >= 0]
        assert valid.numel() >= 1
        assert int(valid.max().item()) <= q_pos
        # Incomplete tail must always be included for non-multiple-of-4 positions
        tail_cnt = (q_pos + 1) % 4
        if tail_cnt > 0:
            tail_start = (q_pos + 1) - tail_cnt
            for t in range(tail_start, q_pos + 1):
                assert (valid == t).any()


def test_fp8_block128_roundtrip_cpu() -> None:
    torch.manual_seed(0)
    w = torch.randn(2, 256, 256, dtype=torch.bfloat16)
    w_q, s = quant_block128_fp8(w)
    assert w_q.dtype is torch.float8_e4m3fn
    assert s.shape == (2, 2, 2)
    deq = dequant_block128_fp8_3d(w_q, s)
    assert deq.dtype is torch.bfloat16
    assert torch.allclose(deq.float(), w.float(), atol=0.15, rtol=0.15)
    deq2 = dequant_block128_fp8_2d(w_q[0], s[0])
    assert torch.equal(deq2, deq[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fp8_dequant_and_nope_mla_parity() -> None:
    from art.megatron.glm53.tilelang_nope_mla import nope_sparse_mla

    torch.manual_seed(0)
    w = torch.randn(4, 256, 256, device="cuda", dtype=torch.bfloat16)
    w_q, s = quant_block128_fp8(w)
    deq_triton = dequant_block128_fp8_3d(w_q, s)
    deq_ref = (
        w_q.float() * s.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    ).to(torch.bfloat16)
    assert torch.equal(deq_triton, deq_ref)

    bsz, seq_len, heads, dim, topk = 1, 128, 32, 512, 128
    scale = 256**-0.5
    q = (
        (
            torch.randn(bsz, seq_len, heads, dim, device="cuda", dtype=torch.bfloat16)
            * 0.2
        )
        .detach()
        .requires_grad_(True)
    )
    kv = (
        (torch.randn(bsz, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 0.2)
        .detach()
        .requires_grad_(True)
    )
    indices = torch.full(
        (bsz, seq_len, topk), seq_len, device="cuda", dtype=torch.int32
    )
    for t in range(seq_len):
        indices[0, t, : t + 1] = torch.arange(t + 1, device="cuda", dtype=torch.int32)
    out = nope_sparse_mla(q, kv, indices, scale=scale)
    go = torch.randn_like(out)
    (out * go).sum().backward()

    q_r = q.detach().float().requires_grad_(True)
    kv_r = kv.detach().float().requires_grad_(True)
    scores = torch.einsum("bshd,bkd->bhsk", q_r, kv_r) * scale
    causal = torch.triu(
        torch.ones(seq_len, seq_len, device="cuda", dtype=torch.bool), diagonal=1
    )
    probs = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
    out_r = torch.einsum("bhsk,bkd->bshd", probs, kv_r)
    (out_r * go.float()).sum().backward()

    assert (out.float() - out_r).abs().mean() / out_r.abs().mean() < 0.01
    assert (q.grad.float() - q_r.grad).abs().mean() / q_r.grad.abs().mean() < 0.01
    assert (kv.grad.float() - kv_r.grad).abs().mean() / kv_r.grad.abs().mean() < 0.01


def test_mhc_post_accumulates_fp32_and_rounds_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`post` matches vLLM `mhc_post_tilelang`: FP32 coefficients, one BF16 rounding."""
    import art.megatron.hc_post as hc_post_mod

    # Exercise the token-chunk boundaries (21 tokens over chunks of 5).
    monkeypatch.setattr(hc_post_mod, "MHC_POST_TOKEN_CHUNK", 5)
    torch.manual_seed(0)
    hc = Glm5NextHyperConnection(hidden_size=256, hc_mult=4, hc_sinkhorn_iters=20)
    streams = torch.randn(3, 7, 4, 256).to(torch.bfloat16)
    with torch.no_grad():
        post, comb, _ = hc.pre(streams)
    assert post.dtype == torch.float32 and comb.dtype == torch.float32
    sub = torch.randn(3, 7, 256).to(torch.bfloat16)

    out = hc.post(sub, streams, post, comb)
    assert out.dtype == torch.bfloat16 and out.shape == streams.shape

    exact = post.double().unsqueeze(-1) * sub.double().unsqueeze(-2) + torch.matmul(
        comb.double().transpose(-1, -2), streams.double()
    )
    # FP32 accumulation + one rounding equals rounding the exact value except at
    # rare near-ties.
    assert (out != exact.to(torch.bfloat16)).float().mean().item() < 1e-3

    # The previous formula rounded post/comb, the product and the sum to BF16.
    old = post.to(torch.bfloat16).unsqueeze(-1) * sub.unsqueeze(-2) + torch.matmul(
        comb.to(torch.bfloat16).transpose(-1, -2), streams
    )
    err_new = (out.double() - exact).abs().mean()
    err_old = (old.double() - exact).abs().mean()
    # ~1.9x on this seed: rounding post/comb to BF16 alone is a 2^-9 relative error.
    assert err_new < 0.7 * err_old


def test_mhc_post_backward_matches_fp64_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import art.megatron.hc_post as hc_post_mod

    monkeypatch.setattr(hc_post_mod, "MHC_POST_TOKEN_CHUNK", 4)
    torch.manual_seed(1)
    sub = torch.randn(2, 5, 64).to(torch.bfloat16).requires_grad_(True)
    res = torch.randn(2, 5, 4, 64).to(torch.bfloat16).requires_grad_(True)
    post = torch.rand(2, 5, 4, requires_grad=True)
    comb = torch.rand(2, 5, 4, 4, requires_grad=True)
    grad = torch.randn(2, 5, 4, 64).to(torch.bfloat16)

    Glm5NextHyperConnection.post(sub, res, post, comb).backward(grad)

    leaves = [t.detach().double().requires_grad_(True) for t in (sub, res, post, comb)]
    s64, r64, p64, c64 = leaves
    ref = p64.unsqueeze(-1) * s64.unsqueeze(-2) + torch.matmul(
        c64.transpose(-1, -2), r64
    )
    ref.backward(grad.double())
    for got, want in zip((sub, res, post, comb), leaves, strict=True):
        assert got.grad is not None and want.grad is not None
        assert got.grad.dtype == got.dtype
        tol = 1e-2 if got.dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(got.grad.double(), want.grad, rtol=tol, atol=tol)


def test_mhc_post_works_under_torch_compile_dynamic_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: `Glm5NextHyperConnection.post` inside `torch.compile(dynamic=True)`
    must not crash TorchDynamo's `autograd_function_apply` tracer across chunk boundaries
    AND must return a viewless tensor (`_base is None`) so Megatron's `make_viewless_tensor`
    takes its fast path instead of triggering TorchInductor's 1D `aten.set_` bug."""
    import art.megatron.hc_post as hc_post_mod

    monkeypatch.setattr(hc_post_mod, "MHC_POST_TOKEN_CHUNK", 16)
    torch._dynamo.reset()

    class _MakeViewlessLike(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp: torch.Tensor, requires_grad: bool) -> torch.Tensor:  # type: ignore[override]
            out = torch.empty(
                (1,), dtype=inp.dtype, device=inp.device, requires_grad=requires_grad
            )
            out.data = inp.data
            return out

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
            return grad_output, None

    @torch.compile(dynamic=True)
    def compiled_post_with_viewless_tail(
        sub: torch.Tensor,
        res: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        h = Glm5NextHyperConnection.post(sub, res, post, comb)
        if h._base is None:
            return h
        return _MakeViewlessLike.apply(h, h.requires_grad)

    for seq_len in (8, 37):
        torch.manual_seed(seq_len)
        sub = torch.randn(seq_len, 1, 64, dtype=torch.bfloat16, requires_grad=True)
        res = torch.randn(seq_len, 1, 4, 64, dtype=torch.bfloat16, requires_grad=True)
        post = torch.rand(seq_len, 1, 4, requires_grad=True)
        comb = torch.rand(seq_len, 1, 4, 4, requires_grad=True)
        grad = torch.randn(seq_len, 1, 4, 64, dtype=torch.bfloat16)

        out = compiled_post_with_viewless_tail(sub, res, post, comb)
        assert out._base is None
        out.backward(grad)

        ref_leaves = [
            t.detach().clone().requires_grad_(True) for t in (sub, res, post, comb)
        ]
        ref_out = Glm5NextHyperConnection.post(*ref_leaves)
        assert ref_out._base is None
        ref_out.backward(grad)

        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        for got, want in zip((sub, res, post, comb), ref_leaves, strict=True):
            assert got.grad is not None and want.grad is not None
            assert got.grad._base is None
            torch.testing.assert_close(got.grad, want.grad, rtol=0, atol=0)
