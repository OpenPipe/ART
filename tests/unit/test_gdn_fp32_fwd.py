"""Unit tests for IEEE-754 FP32 chunked WY GDN forward and FP32 L2-norm."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("triton")

from art.megatron.gdn.fp32_fwd import (  # noqa: E402
    FLA_CHUNK_SIZE,
    _chunk_local_cumsum_cpu,
    fp32_chunk_fwd_h,
    fp32_chunk_fwd_intra,
    fp32_chunk_fwd_o,
    fp32_chunk_gated_delta_rule_fwd,
)
from art.megatron.gdn.l2norm import dynamic_l2norm_fp32  # noqa: E402


def _seq_gdn_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Exact FP64 step-by-step GDN recurrence for a single sequence ``[T, ...]``."""
    T, Hg, K = k.shape
    HV, V = v.shape[1], v.shape[2]
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    if Hg != HV:
        q64 = q64.repeat_interleave(HV // Hg, dim=1)
        k64 = k64.repeat_interleave(HV // Hg, dim=1)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64)

    state = (
        initial_state.to(torch.float64).clone()
        if initial_state is not None
        else torch.zeros((HV, K, V), dtype=torch.float64)
    )
    chunk_starts: list[torch.Tensor] = []
    outputs = torch.empty((T, HV, V), dtype=torch.float64)
    for t in range(T):
        if t % FLA_CHUNK_SIZE == 0:
            chunk_starts.append(state.clone())
        state = state * torch.exp(g64[t])[:, None, None]
        k_t = k64[t]  # [HV, K]
        v_pred = torch.einsum("hk,hkv->hv", k_t, state)
        delta = (v64[t] - v_pred) * b64[t][:, None]
        state = state + torch.einsum("hk,hv->hkv", k_t, delta)
        outputs[t] = torch.einsum("hk,hkv->hv", q64[t], state) * scale
    return outputs, state, chunk_starts


def test_fp32_chunk_fwd_dense_matches_fp64_reference() -> None:
    torch.manual_seed(42)
    B, T, Hg, HV, K, V = 2, 135, 2, 4, 32, 48
    scale = 1.0 / math.sqrt(K)

    q = dynamic_l2norm_fp32(torch.randn(B, T, Hg, K, dtype=torch.bfloat16))
    k = dynamic_l2norm_fp32(torch.randn(B, T, Hg, K, dtype=torch.bfloat16))
    v = torch.randn(B, T, HV, V, dtype=torch.float32) * 5.0
    g = -torch.rand(B, T, HV, dtype=torch.float32) * 0.2
    beta = torch.sigmoid(torch.randn(B, T, HV, dtype=torch.float32))
    h0 = torch.randn(B, HV, K, V, dtype=torch.float32) * 0.5

    _, out, _, final_state = fp32_chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
    )
    assert out.dtype == v.dtype
    assert final_state is not None and final_state.dtype == torch.float32

    for b in range(B):
        ref_o, ref_ht, _ = _seq_gdn_fp64(
            q[b], k[b], v[b], g[b], beta[b], scale, initial_state=h0[b]
        )
        torch.testing.assert_close(out[b].double(), ref_o, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            final_state[b].double(), ref_ht, rtol=1e-4, atol=1e-4
        )


def test_fp32_chunk_fwd_varlen_and_snapshots_match_fp64_reference() -> None:
    torch.manual_seed(7)
    lengths = [17, 0, 76, 129]
    cu_seqlens = torch.tensor([0, 17, 17, 93, 222], dtype=torch.int32)
    T = int(cu_seqlens[-1].item())
    N = len(lengths)
    Hg, HV, K, V = 2, 4, 32, 32
    scale = 1.0 / math.sqrt(K)

    q = dynamic_l2norm_fp32(torch.randn(1, T, Hg, K, dtype=torch.float32))
    k = dynamic_l2norm_fp32(torch.randn(1, T, Hg, K, dtype=torch.float32))
    v = torch.randn(1, T, HV, V, dtype=torch.float32) * 3.0
    g = -torch.rand(1, T, HV, dtype=torch.float32) * 0.15
    beta = torch.sigmoid(torch.randn(1, T, HV, dtype=torch.float32))
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32) * 0.25

    # Build snapshot slots for selected chunks and final states.
    n_chunks_per_seq = [(ln + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE for ln in lengths]
    total_chunks = sum(n_chunks_per_seq)
    snap_by_chunk = torch.full((total_chunks,), -1, dtype=torch.int32)
    snap_by_chunk[0] = 0  # seq 0 chunk 0
    snap_by_chunk[2] = 1  # seq 2 chunk 1
    snap_by_chunk[4] = 2  # seq 3 chunk 1
    final_snap_by_seq = torch.tensor([3, 4, -1, 5], dtype=torch.int32)
    num_snapshots = 6

    g_c = _chunk_local_cumsum_cpu(g, cu_seqlens=cu_seqlens)
    w, u, _ = fp32_chunk_fwd_intra(k=k, v=v, g=g_c, beta=beta, cu_seqlens=cu_seqlens)
    h, v_new, final_state, snapshots = fp32_chunk_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_c,
        initial_state=h0,
        output_final_state=True,
        save_h=True,
        save_new_value=True,
        snapshot_slot_by_chunk=snap_by_chunk,
        final_snapshot_slot_by_seq=final_snap_by_seq,
        num_snapshots=num_snapshots,
        cu_seqlens=cu_seqlens,
    )
    assert h is not None and v_new is not None and final_state is not None
    out = fp32_chunk_fwd_o(
        q=q,
        k=k,
        v_new=v_new,
        h=h,
        g=g_c,
        scale=scale,
        out_dtype=torch.float32,
        cu_seqlens=cu_seqlens,
    )

    chunk_offset = 0
    for i_n, ln in enumerate(lengths):
        bos = int(cu_seqlens[i_n].item())
        eos = int(cu_seqlens[i_n + 1].item())
        ref_o, ref_ht, ref_chunk_starts = _seq_gdn_fp64(
            q[0, bos:eos],
            k[0, bos:eos],
            v[0, bos:eos],
            g[0, bos:eos],
            beta[0, bos:eos],
            scale,
            initial_state=h0[i_n],
        )
        if ln > 0:
            torch.testing.assert_close(
                out[0, bos:eos].double(), ref_o, rtol=1e-4, atol=1e-4
            )
        torch.testing.assert_close(
            final_state[i_n].double(), ref_ht, rtol=1e-4, atol=1e-4
        )
        for c_idx, ref_c in enumerate(ref_chunk_starts):
            slot = int(snap_by_chunk[chunk_offset + c_idx].item())
            if slot >= 0:
                torch.testing.assert_close(
                    snapshots[slot].double(), ref_c, rtol=1e-4, atol=1e-4
                )
        f_slot = int(final_snap_by_seq[i_n].item())
        if f_slot >= 0:
            torch.testing.assert_close(
                snapshots[f_slot].double(), ref_ht, rtol=1e-4, atol=1e-4
            )
        chunk_offset += n_chunks_per_seq[i_n]


def test_dynamic_l2norm_fp32_forward_and_backward() -> None:
    torch.manual_seed(11)
    x_bf16 = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    y = dynamic_l2norm_fp32(x_bf16, eps=1e-6)
    assert y.dtype == torch.float32

    x_f64 = x_bf16.detach().double().requires_grad_(True)
    y_ref = x_f64 * torch.rsqrt((x_f64 * x_f64).sum(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-6, atol=1e-6)

    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    y_ref.backward(grad_out.double())
    assert x_bf16.grad is not None and x_bf16.grad.dtype == torch.bfloat16
    torch.testing.assert_close(
        x_bf16.grad.float(), x_f64.grad.float(), rtol=2e-2, atol=2e-2
    )

    x_f32 = torch.randn(2, 4, 8, dtype=torch.float32, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: dynamic_l2norm_fp32(t, eps=1e-6).double(),
        (x_f32,),
        eps=1e-3,
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dynamic_l2norm_fp32_empty_tensor(dtype: torch.dtype) -> None:
    x = torch.empty((1, 0, 8), dtype=dtype, requires_grad=True)
    y = dynamic_l2norm_fp32(x)
    assert y.shape == (1, 0, 8)
    assert y.dtype == torch.float32
    y.sum().backward()
    assert x.grad is not None and x.grad.dtype == dtype


@pytest.mark.parametrize(
    ("raw_activation", "expected"),
    [
        ("silu", "SILU_FP32"),
        ("swish", "SILU_FP32"),
        ("gelu", "gelu"),
    ],
)
def test_gdn_causal_conv_uses_silu_fp32_for_silu(
    monkeypatch: pytest.MonkeyPatch,
    raw_activation: str,
    expected: str,
) -> None:
    from types import SimpleNamespace

    from art.megatron.gdn import operator as gdn_operator
    from art.megatron.gdn.conv_gelu import PackedConvActivation

    captured: dict[str, object] = {}

    def _fake_conv(
        qkv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        conv_initial: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        activation: object,
        output_final_state: bool,
    ) -> tuple[torch.Tensor, None]:
        captured["activation"] = activation
        captured["output_final_state"] = output_final_state
        return qkv, None

    monkeypatch.setattr(gdn_operator, "packed_varlen_causal_conv", _fake_conv)
    fake_gdn = SimpleNamespace(
        activation=raw_activation,
        conv1d=SimpleNamespace(weight=torch.zeros(4, 1, 4), bias=None),
    )
    qkv = torch.zeros(1, 3, 4, dtype=torch.bfloat16)
    gdn_operator._causal_conv1d_packed_varlen_with_state(
        fake_gdn,
        qkv,
        torch.zeros(1, 4, 3, dtype=torch.bfloat16),
        torch.tensor([0, 3], dtype=torch.int32),
        output_final_state=False,
    )
    expected_val = (
        PackedConvActivation.SILU_FP32 if expected == "SILU_FP32" else expected
    )
    assert captured["activation"] == expected_val
    assert captured["output_final_state"] is False
