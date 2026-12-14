"""Unit tests for FP32 chunked WY GDN forward and fused FP32 L2-norm."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

pytest.importorskip("triton")

from art.megatron.gdn import fp32_fwd  # noqa: E402
from art.megatron.gdn.fp32_fwd import (  # noqa: E402
    FLA_CHUNK_SIZE,
    _chunk_local_cumsum_cpu,
    _get_triton_kernels,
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
    assert x_f64.grad is not None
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


@pytest.mark.parametrize(
    ("arch", "shared_limit"),
    [
        (80, 166912),
        (90, 232448),
        (100, 232448),
        (103, 232448),
        (120, 101376),
    ],
)
@pytest.mark.parametrize("width", [64, 128, 256])
def test_fp32_fwd_kernels_compile_within_shared_memory(
    arch: int, shared_limit: int, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile the actual packed launches, including the separate CP summary."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", arch, 32)
    kernels = _get_triton_kernels()
    launches: list[str] = []

    class Capture:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getitem__(self, grid: tuple[int, ...]) -> Any:
            return self.compile

        def compile(self, **kwargs: Any) -> None:
            kernel = kernels[self.name]
            signature = {}
            constants = {}
            attrs = {}
            dtypes = {
                torch.float32: "*fp32",
                torch.bfloat16: "*bf16",
                torch.int32: "*i32",
            }
            for i, name in enumerate(kernel.arg_names):
                arg = kwargs[name]
                if isinstance(arg, torch.Tensor):
                    signature[name] = dtypes[arg.dtype]
                    attrs[(i,)] = [["tt.divisibility", 16]]
                elif name == "T":
                    signature[name] = "i32"
                elif name == "scale":
                    signature[name] = "fp32"
                else:
                    constants[name] = arg

            # SMEM alone does not detect SM80's register spill cliff.
            if arch == 80 and width == 128:
                if self.name == "kkt":
                    assert constants["BK"] == 32
                if self.name == "fwd_o":
                    assert (constants["BK"], constants["BV"], kwargs["num_stages"]) == (
                        32,
                        32,
                        1,
                    )

            src = ASTSource(
                kernel, signature=signature, constexprs=constants, attrs=attrs
            )
            options = {k: kwargs[k] for k in ("num_warps", "num_stages")}
            compiled = triton.compile(src, target=target, options=options)
            assert compiled.metadata.shared <= shared_limit
            launches.append(self.name)

    capture = {k: Capture(k) for k in kernels if k != "triton"}
    monkeypatch.setattr(
        fp32_fwd, "_get_triton_kernels", lambda: {**capture, "triton": triton}
    )
    monkeypatch.setattr(
        fp32_fwd, "_device_limits", lambda device: (arch // 10, shared_limit)
    )

    # Only Q/K select the CUDA dispatch. Keep allocations on CPU so this also
    # runs on a GPU-less host with Triton's offline compiler.
    class CudaInput(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    # The packed input projection expands 16 key heads to 48 before L2 norm.
    k = torch.empty(1, 65, 48, width).as_subclass(CudaInput)
    v = torch.empty(k.shape, dtype=torch.bfloat16)
    g = torch.empty(1, 65, 48, dtype=torch.float32)
    cu = torch.tensor([0, 65], dtype=torch.int32)
    w, u, _ = fp32_chunk_fwd_intra(k=k, v=v, g=g, beta=g, cu_seqlens=cu)
    fp32_chunk_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=None,
        output_final_state=True,
        save_h=False,
        save_new_value=False,
        cu_seqlens=cu,
    )
    h, v_new, _, _ = fp32_chunk_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=torch.empty(1, 48, width, width),
        output_final_state=True,
        save_h=True,
        save_new_value=True,
        snapshot_slot_by_chunk=torch.tensor([0, 1], dtype=torch.int32),
        final_snapshot_slot_by_seq=torch.tensor([2], dtype=torch.int32),
        num_snapshots=3,
        cu_seqlens=cu,
    )
    assert h is not None and v_new is not None
    fp32_chunk_fwd_o(
        q=k,
        k=k,
        v_new=v_new,
        h=h,
        g=g,
        scale=width**-0.5,
        out_dtype=v.dtype,
        cu_seqlens=cu,
    )
    assert launches == ["kkt", "solve_tril", "recompute_w_u", "fwd_h", "fwd_h", "fwd_o"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_chunk_fwd_cuda_expanded_heads_match_fp64() -> None:
    """Match the trainer's expanded Q/K, FP32 gates and BF16 value/output."""
    torch.manual_seed(1289)
    device = torch.device("cuda")
    T, H, K = 65, 48, 128
    scale = K**-0.5
    q, k = (
        dynamic_l2norm_fp32(
            torch.randn(
                1, T, 16, K, dtype=torch.bfloat16, device=device
            ).repeat_interleave(3, dim=2)
        )
        for _ in range(2)
    )
    v = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
    g = -torch.rand(1, T, H, device=device) * 0.01
    beta = torch.randn_like(g).sigmoid()
    cu = torch.tensor([0, T], dtype=torch.long, device=device)
    g_c = _chunk_local_cumsum_cpu(g.cpu(), cu_seqlens=cu.cpu()).to(device)
    _, out, _, ht = fp32_chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g_c,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu,
        g_is_cumsum=True,
    )
    assert ht is not None and out.dtype == v.dtype
    ref_o, ref_ht, _ = _seq_gdn_fp64(
        q[0].cpu(), k[0].cpu(), v[0].cpu(), g[0].cpu(), beta[0].cpu(), scale
    )
    # Compare after the single intentional BF16 rounding at the output.
    ref_rounded = ref_o.bfloat16().double()
    assert (out[0].cpu().double() - ref_rounded).norm() / ref_o.norm() < 5e-4
    assert (ht[0].cpu().double() - ref_ht).norm() / ref_ht.norm() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_recompute_u_preserves_mixed_input_precision() -> None:
    """Check U before the final BF16 cast can hide a loss of precision."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1289)
    shape = (1, 105, 48, 128)
    k = torch.nn.functional.normalize(
        torch.randn(shape, dtype=torch.float32, device=device, generator=gen), dim=-1
    )
    # Keep V in BF16. With FP32 V the affected SM103 specialization is bypassed.
    v = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)
    beta = torch.rand(shape[:-1], dtype=torch.float32, device=device, generator=gen)
    _, u, a_inv = fp32_chunk_fwd_intra(k=k, v=v, g=torch.zeros_like(beta), beta=beta)
    assert u.dtype == torch.float32

    # Reuse the computed inverse to isolate U = A_inv @ (beta * V) from solve error.
    weighted_v = v.double() * beta.double().unsqueeze(-1)
    expected = torch.empty_like(u, dtype=torch.float64)
    for start in range(0, shape[1], FLA_CHUNK_SIZE):
        end = min(start + FLA_CHUNK_SIZE, shape[1])
        a = a_inv[:, start:end, :, : end - start].double().transpose(1, 2)
        values = weighted_v[:, start:end].transpose(1, 2)
        expected[:, start:end] = (a @ values).transpose(1, 2)

    rel_error = (u.double() - expected).norm() / expected.norm()
    assert rel_error < 1e-5, f"U relative L2 error too large: {rel_error:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("K", "V"), [(32, 48), (128, 128)])
def test_fp32_chunk_fwd_cuda_varlen_and_snapshots_match_fp64(K: int, V: int) -> None:
    torch.manual_seed(17)
    device = torch.device("cuda")
    lengths = [17, 0, 63, 76, 129]
    cu_seqlens = torch.tensor(
        [0, 17, 17, 80, 156, 285], dtype=torch.int32, device=device
    )
    T = int(cu_seqlens[-1].item())
    N = len(lengths)
    Hg, HV = 2, 6
    scale = 1.0 / math.sqrt(K)

    q = dynamic_l2norm_fp32(
        torch.randn(1, T, Hg, K, dtype=torch.bfloat16, device=device)
    )
    k = dynamic_l2norm_fp32(
        torch.randn(1, T, Hg, K, dtype=torch.bfloat16, device=device)
    )
    v = torch.randn(1, T, HV, V, dtype=torch.float32, device=device) * 10.0
    g = -torch.rand(1, T, HV, dtype=torch.float32, device=device) * 0.1
    beta = torch.sigmoid(torch.randn(1, T, HV, dtype=torch.bfloat16, device=device))
    h0 = torch.randn(N, HV, K, V, dtype=torch.float32, device=device) * 0.5

    n_chunks_per_seq = [(ln + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE for ln in lengths]
    total_chunks = sum(n_chunks_per_seq)
    snap_by_chunk = torch.full((total_chunks,), -1, dtype=torch.int32, device=device)
    snap_by_chunk[0] = 0
    snap_by_chunk[2] = 1
    snap_by_chunk[5] = 2
    final_snap_by_seq = torch.tensor([3, 4, -1, 5, 6], dtype=torch.int32, device=device)
    num_snapshots = 7

    g_c = _chunk_local_cumsum_cpu(g.cpu(), cu_seqlens=cu_seqlens.cpu()).to(device)
    w, u, a_inv = fp32_chunk_fwd_intra(
        k=k, v=v, g=g_c, beta=beta, cu_seqlens=cu_seqlens
    )
    # Verify solve_tril explicitly zeroes the strict upper triangle of every chunk.
    for i_n, ln in enumerate(lengths):
        bos = int(cu_seqlens[i_n].item())
        for start in range(0, ln, FLA_CHUNK_SIZE):
            blk_len = min(FLA_CHUNK_SIZE, ln - start)
            a_blk = a_inv[0, bos + start : bos + start + blk_len]  # [blk_len, HV, 64]
            row_idx = torch.arange(blk_len, device=device)[:, None]
            col_idx = torch.arange(FLA_CHUNK_SIZE, device=device)[None, :]
            upper = a_blk.permute(1, 0, 2)[:, row_idx < col_idx]
            assert torch.all(upper == 0.0)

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
            q[0, bos:eos].cpu(),
            k[0, bos:eos].cpu(),
            v[0, bos:eos].cpu(),
            g[0, bos:eos].cpu(),
            beta[0, bos:eos].cpu(),
            scale,
            initial_state=h0[i_n].cpu(),
        )
        if ln > 0:
            got_o = out[0, bos:eos].cpu().double()
            rel_o = (got_o - ref_o).norm().item() / max(ref_o.norm().item(), 1e-12)
            assert rel_o < 1e-5
            torch.testing.assert_close(got_o, ref_o, rtol=1e-4, atol=1e-4)
        got_ht = final_state[i_n].cpu().double()
        rel_ht = (got_ht - ref_ht).norm().item() / max(ref_ht.norm().item(), 1e-12)
        assert rel_ht < 1e-5
        torch.testing.assert_close(got_ht, ref_ht, rtol=1e-4, atol=1e-4)
        for c_idx, ref_c in enumerate(ref_chunk_starts):
            slot = int(snap_by_chunk[chunk_offset + c_idx].item())
            if slot >= 0:
                torch.testing.assert_close(
                    snapshots[slot].cpu().double(), ref_c, rtol=1e-4, atol=1e-4
                )
        f_slot = int(final_snap_by_seq[i_n].item())
        if f_slot >= 0:
            torch.testing.assert_close(
                snapshots[f_slot].cpu().double(), ref_ht, rtol=1e-4, atol=1e-4
            )
        chunk_offset += n_chunks_per_seq[i_n]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("length", "key_source"),
    [(16, "normalized"), (64, "bf16"), (64, "near_unit")],
)
def test_fp32_chunk_fwd_cuda_repeated_keys_match_fp64(
    length: int, key_source: str
) -> None:
    """Repeated keys should erase an impulse even across 16-row solve blocks."""
    device = torch.device("cuda")
    k = torch.zeros((1, length, 1, 128), dtype=torch.float32, device=device)
    if key_source == "bf16":
        k[..., :3] = torch.tensor([76, 76, 25], device=device)
        k = dynamic_l2norm_fp32(k.bfloat16())
    elif key_source == "near_unit":
        # Even IEEE dot rounds this squared norm to 1 - 2**-23.
        k[..., 0] = 1 - 2**-24
    else:
        # Exercise a nearly unit dot where TF32x3 drops the residual product.
        k[..., :3] = torch.tensor([9540, 9480, 9357], device=device) / 16384
    v = torch.zeros_like(k)
    v[0, 0, 0, 0] = 1
    g = torch.zeros_like(k[..., 0])
    beta = torch.ones_like(g)
    _, out, inv, _ = fp32_chunk_gated_delta_rule_fwd(
        q=k,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=1.0,
        initial_state=None,
        output_final_state=False,
        g_is_cumsum=True,
    )

    # Check every column of the inverse independently of the value impulse.
    keys = k[0].cpu().double()
    gram = keys[:, 0] @ keys[:, 0].T
    eye = torch.eye(length, dtype=torch.float64)
    system = eye + torch.tril(gram, diagonal=-1)
    inverse = inv[0, :, 0, :length].cpu().double()
    torch.testing.assert_close(system @ inverse, eye, rtol=0, atol=1e-5)

    ref, _, _ = _seq_gdn_fp64(
        keys, keys, v[0].cpu(), g[0].cpu(), beta[0].cpu(), scale=1.0
    )
    rel_o = (out[0].cpu().double() - ref).norm().item() / ref.norm().item()
    assert rel_o < 1e-5, f"output relative L2 error too large: {rel_o:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_chunk_fwd_cuda_vision_scale_stress_matches_fp64() -> None:
    """Verify tf32x3 stays within ~1e-6 relative L2 of FP64 under vision-scale activations."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    T, Hg, HV, K, V = 1024, 2, 6, 128, 128
    scale = 1.0 / math.sqrt(K)

    q = dynamic_l2norm_fp32(
        torch.randn(1, T, Hg, K, dtype=torch.bfloat16, device=device) * 100.0
    )
    k = dynamic_l2norm_fp32(
        torch.randn(1, T, Hg, K, dtype=torch.bfloat16, device=device) * 100.0
    )
    v = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=device) * 100.0
    g = -torch.rand(1, T, HV, dtype=torch.float32, device=device) * 1e-3
    beta = torch.sigmoid(
        torch.randn(1, T, HV, dtype=torch.bfloat16, device=device) + 1.5
    )
    h0 = torch.randn(1, HV, K, V, dtype=torch.float32, device=device) * 10.0

    g_c = _chunk_local_cumsum_cpu(g.cpu(), cu_seqlens=None).to(device)
    _, out, _, final_state = fp32_chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v.float(),
        g=g_c,
        beta=beta,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        g_is_cumsum=True,
    )
    assert final_state is not None
    ref_o, ref_ht, _ = _seq_gdn_fp64(
        q[0].cpu(),
        k[0].cpu(),
        v[0].float().cpu(),
        g[0].cpu(),
        beta[0].cpu(),
        scale,
        h0[0].cpu(),
    )
    rel_o = (out[0].cpu().double() - ref_o).norm().item() / ref_o.norm().item()
    rel_ht = (
        final_state[0].cpu().double() - ref_ht
    ).norm().item() / ref_ht.norm().item()
    assert rel_o < 1e-5, f"output relative L2 error too large: {rel_o:.3e}"
    assert rel_ht < 1e-5, f"final_state relative L2 error too large: {rel_ht:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [1, 7, 16, 48, 128, 300, 1024, 2048, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dynamic_l2norm_fp32_cuda_forward_and_backward(
    width: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(23 + width)
    device = torch.device("cuda")
    # Use a non-contiguous view (transposed) to verify contiguous handling in fwd & bwd.
    base = torch.randn(5, 3, width, dtype=dtype, device=device) * 50.0
    x = base.transpose(0, 1).detach().requires_grad_(True)
    y = dynamic_l2norm_fp32(x, eps=1e-6)
    assert y.dtype == torch.float32
    assert y.shape == x.shape

    x_f64 = x.detach().double().requires_grad_(True)
    y_ref = x_f64 * torch.rsqrt((x_f64 * x_f64).sum(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y.double(), y_ref, rtol=1e-6, atol=1e-6)

    grad_out = torch.randn(5, 3, width, dtype=torch.float32, device=device).transpose(
        0, 1
    )
    assert not grad_out.is_contiguous()
    y.backward(grad_out)
    y_ref.backward(grad_out.double())
    assert x.grad is not None and x.grad.dtype == dtype
    tol = {torch.bfloat16: 2e-2, torch.float16: 2e-3, torch.float32: 1e-5}[dtype]
    torch.testing.assert_close(x.grad.double(), x_f64.grad, rtol=tol, atol=tol)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA devices required")
def test_dynamic_l2norm_fp32_cuda_noncurrent_device() -> None:
    torch.manual_seed(31)
    with torch.cuda.device(0):
        x = torch.randn(33, 128, device="cuda:1", requires_grad=True)
        x_ref = x.detach().requires_grad_(True)
        y_ref = x_ref * torch.rsqrt(x_ref.square().sum(dim=-1, keepdim=True) + 1e-6)
        y = dynamic_l2norm_fp32(x)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(y, y_ref)

        grad = torch.randn_like(y)
        y.backward(grad)
        assert torch.cuda.current_device() == 0
        y_ref.backward(grad)
        assert x.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x.grad, x_ref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_l2norm_fp32_cuda_edge_cases() -> None:
    device = torch.device("cuda")
    # Empty tensor
    x_empty = torch.empty(
        1, 0, 16, 128, dtype=torch.bfloat16, device=device, requires_grad=True
    )
    y_empty = dynamic_l2norm_fp32(x_empty)
    assert y_empty.shape == x_empty.shape and y_empty.dtype == torch.float32
    y_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.dtype == torch.bfloat16

    # Float64 fallback path on CUDA
    x_f64 = torch.randn(4, 128, dtype=torch.float64, device=device, requires_grad=True)
    y_f64 = dynamic_l2norm_fp32(x_f64)
    assert y_f64.dtype == torch.float32
    y_f64.sum().backward()
    assert x_f64.grad is not None and x_f64.grad.dtype == torch.float64
