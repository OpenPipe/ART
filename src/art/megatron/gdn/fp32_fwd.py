"""FP32 chunked WY Gated Delta Rule forward kernels for ART.

FLA's default BF16 chunked forward truncates seven intermediate tensors to BF16
(``q_norm``, ``k_norm``, ``A = (I + L)^{-1}``, ``w``, ``u``, chunk-start ``h``,
``v_new``, and intra-chunk ``q @ k^T``), introducing ~3.5e-3 relative L2 error
per GDN layer (~15,000x larger than FP32 WY) and Blackwell autotune races.
Across 48 GDN layers on dense Qwen3.5/3.8 models with large vision embeddings
(norm ~340-560, max ~72-116), this creates significant trainer-vs-sampler drift
against vLLM's FP32 recurrent GDN sampler.

This module implements fixed-tile, zero-autotune FP32 chunked WY forward
kernels with ART's ``[K, V]`` state layout, supporting both dense and varlen
(``cu_seqlens``) batches, optional chunk-boundary FP32 snapshots, and CP
rank-summary affine offsets. Large matrix multiplications use Tensor-Core
``input_precision="tf32x3"`` with FP32 accumulation. This approximates FP32
products by omitting the product of the two low parts. The 16x16 triangular
inversion uses ``input_precision="ieee"`` for its small matrix products.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

FLA_CHUNK_SIZE = 64

_KERNELS: dict[str, Any] | None = None


def _prepare_chunk_indices(cu_seqlens: Tensor, chunk_size: int) -> Tensor:
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    pairs: list[tuple[int, int]] = []
    for seq_idx, seq_len in enumerate(seqlens):
        n_chunks = (int(seq_len) + chunk_size - 1) // chunk_size
        for chunk_idx in range(n_chunks):
            pairs.append((seq_idx, chunk_idx))
    if not pairs:
        return torch.empty((0, 2), dtype=torch.int32, device=cu_seqlens.device)
    return torch.tensor(pairs, dtype=torch.int32, device=cu_seqlens.device)


def _prepare_chunk_offsets(cu_seqlens: Tensor, chunk_size: int) -> Tensor:
    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
    n_chunks = (seqlens + chunk_size - 1) // chunk_size
    offsets = torch.empty(
        (len(cu_seqlens),), dtype=torch.int32, device=cu_seqlens.device
    )
    offsets[0] = 0
    if len(n_chunks) > 0:
        torch.cumsum(n_chunks.to(torch.int32), dim=0, out=offsets[1:])
    return offsets


def _device_limits(device: torch.device) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device)
    return int(props.major), int(props.shared_memory_per_block_optin)


def _select_kkt_bk(key_dim: int, major: int, shared_limit: int) -> int:
    # SM80 fits the larger tiles in shared memory, but ptxas spills heavily
    # for both KKT and output at K=128. Bound register pressure on SM8x.
    if major == 8:
        return 32
    return 128 if (key_dim >= 128 and shared_limit >= 131_072) else 64


def _select_fwd_h_num_stages(key_dim: int, shared_limit: int) -> int:
    return 2 if (key_dim <= 128 and shared_limit >= 131_072) else 1


def _select_fwd_o_tile(major: int, shared_limit: int) -> tuple[int, int, int]:
    """Return BK, BV and pipeline stages for the output kernel."""
    if major == 8:
        return 32, 32, 1
    return 64, 64, 2 if shared_limit >= 131_072 else 1


def _get_triton_kernels() -> dict[str, Any]:
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["T"])
    def _chunk_scaled_dot_kkt_fp32_kernel(
        k_ptr,
        beta_ptr,
        g_ptr,
        A_ptr,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // H
        i_h = i_bh % H
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
            i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
        else:
            i_t_local = i_t
            bos = i_b * T
            T_seq = tl.full([], 0, tl.int64) + T

        t0 = i_t_local * BT
        r_t = tl.arange(0, BT)
        m_t = r_t < (T_seq - t0)

        b_beta = tl.load(
            beta_ptr + (bos + t0) * H + r_t * H + i_h, mask=m_t, other=0.0
        ).to(tl.float32)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        k_head = i_h // (H // Hg)
        k_base = k_ptr + ((bos + t0) * Hg + k_head) * K
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_k = tl.load(
                k_base + r_t[:, None] * (Hg * K) + o_k[None, :],
                mask=m_t[:, None] & m_k[None, :],
                other=0.0,
            ).to(tl.float32)
            b_kb = b_k * b_beta[:, None]
            b_A += tl.dot(b_kb, tl.trans(b_k), input_precision="tf32x3")

        b_g = tl.load(g_ptr + (bos + t0) * H + r_t * H + i_h, mask=m_t, other=0.0).to(
            tl.float32
        )
        m_tri = (r_t[:, None] > r_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_g_diff = tl.where(m_tri, b_g[:, None] - b_g[None, :], 0.0)
        b_A = tl.where(m_tri, b_A * tl.exp(b_g_diff), 0.0)

        p_A = (
            A_ptr
            + ((bos + t0) * H + i_h) * BT
            + r_t[:, None] * (H * BT)
            + tl.arange(0, BT)[None, :]
        )
        tl.store(p_A, b_A, mask=m_t[:, None])

    @triton.jit
    def _inv_unit_tril_16_fp32(X):
        r = tl.arange(0, 16)
        eye = (r[:, None] == r[None, :]).to(tl.float32)
        # Powers of X grow large for repeated keys with beta near one, then
        # cancel in the polynomial inverse. Start from independent 2x2
        # inverses and merge pairs using the lower block -D^-1 C A^-1.
        # X is strictly lower triangular, so the upper cross blocks are zero.
        inv = eye - tl.where((r[:, None] // 2) == (r[None, :] // 2), X, 0.0)
        for level in tl.static_range(1, 4):
            block = r >> level
            same_pair = (block[:, None] // 2) == (block[None, :] // 2)
            cross = tl.where(same_pair & (block[:, None] > block[None, :]), X, 0.0)
            lower = tl.dot(cross, inv, input_precision="ieee")
            inv = inv - tl.dot(inv, lower, input_precision="ieee")
        return inv

    @triton.jit(do_not_specialize=["T"])
    def _solve_tril_64x64_fp32_kernel(
        L_ptr,
        A_ptr,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // H
        i_h = i_bh % H
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
            i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
        else:
            i_t_local = i_t
            bos = i_b * T
            T_seq = tl.full([], 0, tl.int64) + T

        r16 = tl.arange(0, 16)
        c16 = tl.arange(0, 16)
        base_t = i_t_local * 64

        r0 = base_t + r16
        r1 = base_t + 16 + r16
        r2 = base_t + 32 + r16
        r3 = base_t + 48 + r16
        m0 = (r0 < T_seq)[:, None]
        m1 = (r1 < T_seq)[:, None]
        m2 = (r2 < T_seq)[:, None]
        m3 = (r3 < T_seq)[:, None]

        pL0 = L_ptr + ((bos + r0[:, None]) * H + i_h) * 64
        pL1 = L_ptr + ((bos + r1[:, None]) * H + i_h) * 64
        pL2 = L_ptr + ((bos + r2[:, None]) * H + i_h) * 64
        pL3 = L_ptr + ((bos + r3[:, None]) * H + i_h) * 64

        L00 = tl.load(pL0 + c16[None, :], mask=m0, other=0.0)
        L11 = tl.load(pL1 + (16 + c16)[None, :], mask=m1, other=0.0)
        L22 = tl.load(pL2 + (32 + c16)[None, :], mask=m2, other=0.0)
        L33 = tl.load(pL3 + (48 + c16)[None, :], mask=m3, other=0.0)

        A00 = _inv_unit_tril_16_fp32(L00)
        A11 = _inv_unit_tril_16_fp32(L11)
        A22 = _inv_unit_tril_16_fp32(L22)
        A33 = _inv_unit_tril_16_fp32(L33)

        L10 = tl.load(pL1 + c16[None, :], mask=m1, other=0.0)
        L20 = tl.load(pL2 + c16[None, :], mask=m2, other=0.0)
        L21 = tl.load(pL2 + (16 + c16)[None, :], mask=m2, other=0.0)
        L30 = tl.load(pL3 + c16[None, :], mask=m3, other=0.0)
        L31 = tl.load(pL3 + (16 + c16)[None, :], mask=m3, other=0.0)
        L32 = tl.load(pL3 + (32 + c16)[None, :], mask=m3, other=0.0)

        M10 = -tl.dot(
            A11, tl.dot(L10, A00, input_precision="ieee"), input_precision="ieee"
        )
        M21 = -tl.dot(
            A22, tl.dot(L21, A11, input_precision="ieee"), input_precision="ieee"
        )
        M32 = -tl.dot(
            A33, tl.dot(L32, A22, input_precision="ieee"), input_precision="ieee"
        )
        M20 = -tl.dot(
            A22,
            tl.dot(L20, A00, input_precision="ieee")
            + tl.dot(L21, M10, input_precision="ieee"),
            input_precision="ieee",
        )
        M31 = -tl.dot(
            A33,
            tl.dot(L31, A11, input_precision="ieee")
            + tl.dot(L32, M21, input_precision="ieee"),
            input_precision="ieee",
        )
        M30 = -tl.dot(
            A33,
            tl.dot(L30, A00, input_precision="ieee")
            + tl.dot(L31, M10, input_precision="ieee")
            + tl.dot(L32, M20, input_precision="ieee"),
            input_precision="ieee",
        )

        pA0 = A_ptr + ((bos + r0[:, None]) * H + i_h) * 64
        pA1 = A_ptr + ((bos + r1[:, None]) * H + i_h) * 64
        pA2 = A_ptr + ((bos + r2[:, None]) * H + i_h) * 64
        pA3 = A_ptr + ((bos + r3[:, None]) * H + i_h) * 64

        z16 = tl.zeros([16, 16], dtype=tl.float32)
        tl.store(pA0 + c16[None, :], A00, mask=m0)
        tl.store(pA0 + (16 + c16)[None, :], z16, mask=m0)
        tl.store(pA0 + (32 + c16)[None, :], z16, mask=m0)
        tl.store(pA0 + (48 + c16)[None, :], z16, mask=m0)
        tl.store(pA1 + c16[None, :], M10, mask=m1)
        tl.store(pA1 + (16 + c16)[None, :], A11, mask=m1)
        tl.store(pA1 + (32 + c16)[None, :], z16, mask=m1)
        tl.store(pA1 + (48 + c16)[None, :], z16, mask=m1)
        tl.store(pA2 + c16[None, :], M20, mask=m2)
        tl.store(pA2 + (16 + c16)[None, :], M21, mask=m2)
        tl.store(pA2 + (32 + c16)[None, :], A22, mask=m2)
        tl.store(pA2 + (48 + c16)[None, :], z16, mask=m2)
        tl.store(pA3 + c16[None, :], M30, mask=m3)
        tl.store(pA3 + (16 + c16)[None, :], M31, mask=m3)
        tl.store(pA3 + (32 + c16)[None, :], M32, mask=m3)
        tl.store(pA3 + (48 + c16)[None, :], A33, mask=m3)

    @triton.jit(do_not_specialize=["T"])
    def _recompute_w_u_fp32_kernel(
        k_ptr,
        v_ptr,
        beta_ptr,
        w_ptr,
        u_ptr,
        A_ptr,
        g_ptr,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        i_bh = tl.program_id(1).to(tl.int64)
        i_b = i_bh // H
        i_h = i_bh % H
        if IS_VARLEN:
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
            i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
        else:
            i_t_local = i_t
            bos = i_b * T
            T_seq = tl.full([], 0, tl.int64) + T

        t0 = i_t_local * BT
        r_t = tl.arange(0, BT)
        o_A = tl.arange(0, BT)
        m_t = r_t < (T_seq - t0)
        m_A = m_t[:, None] & (o_A[None, :] < BT)

        b_beta = tl.load(
            beta_ptr + (bos + t0) * H + r_t * H + i_h, mask=m_t, other=0.0
        ).to(tl.float32)
        b_g = tl.exp(
            tl.load(g_ptr + (bos + t0) * H + r_t * H + i_h, mask=m_t, other=0.0).to(
                tl.float32
            )
        )
        p_A = (
            A_ptr + ((bos + t0) * H + i_h) * BT + r_t[:, None] * (H * BT) + o_A[None, :]
        )
        b_A = tl.load(p_A, mask=m_A, other=0.0).to(tl.float32)

        v_base = v_ptr + ((bos + t0) * H + i_h) * V
        u_base = u_ptr + ((bos + t0) * H + i_h) * V
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = m_t[:, None] & (o_v[None, :] < V)
            b_v = tl.load(
                v_base + r_t[:, None] * (H * V) + o_v[None, :],
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            b_u = tl.dot(b_A, b_v * b_beta[:, None], input_precision="tf32x3")
            tl.store(u_base + r_t[:, None] * (H * V) + o_v[None, :], b_u, mask=m_v)

        k_head = i_h // (H // Hg)
        k_base = k_ptr + ((bos + t0) * Hg + k_head) * K
        w_base = w_ptr + ((bos + t0) * H + i_h) * K
        b_bg = b_beta * b_g
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = m_t[:, None] & (o_k[None, :] < K)
            b_k = tl.load(
                k_base + r_t[:, None] * (Hg * K) + o_k[None, :],
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            b_w = tl.dot(b_A, b_k * b_bg[:, None], input_precision="tf32x3")
            tl.store(w_base + r_t[:, None] * (H * K) + o_k[None, :], b_w, mask=m_k)

    @triton.jit(do_not_specialize=["T"])
    def _chunk_fwd_h_fp32_kv_kernel(
        k_ptr,
        v_ptr,
        w_ptr,
        v_new_ptr,
        g_ptr,
        h_ptr,
        h0_ptr,
        ht_ptr,
        snapshots_ptr,
        snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq,
        cu_seqlens,
        chunk_offsets,
        T,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_H: tl.constexpr,
        STORE_V_NEW: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        HAS_SNAPSHOTS: tl.constexpr,
        HAS_FINAL_SNAPSHOT_SLOTS: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        """Propagate FP32 recurrent states in ART's ``[K, V]`` layout."""
        i_v = tl.program_id(0)
        i_nh = tl.program_id(1).to(tl.int64)
        i_n = i_nh // H
        i_h = i_nh % H
        if IS_VARLEN:
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
            NT = tl.cdiv(T_seq, BT)
            boh = tl.load(chunk_offsets + i_n).to(tl.int64)
        else:
            bos = i_n * T
            T_seq = tl.full([], 0, tl.int64) + T
            NT = tl.cdiv(T_seq, BT)
            boh = i_n * NT

        # State tiles in [K_block, BV] layout matching ART's [N, H, K, V].
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

        k_head = i_h // (H // Hg)
        v_base = v_ptr + (bos * H + i_h) * V
        k_base = k_ptr + (bos * Hg + k_head) * K
        w_base = w_ptr + (bos * H + i_h) * K
        stride_v = H * V
        stride_k = Hg * K
        stride_w = H * K

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K

        if USE_INITIAL_STATE:
            h0_base = h0_ptr + i_nh * (K * V)
            b_h1 += tl.load(
                h0_base + o_k1[:, None] * V + o_v[None, :],
                mask=m_k1[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)
            if K > 64:
                b_h2 += tl.load(
                    h0_base + o_k2[:, None] * V + o_v[None, :],
                    mask=m_k2[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
            if K > 128:
                b_h3 += tl.load(
                    h0_base + o_k3[:, None] * V + o_v[None, :],
                    mask=m_k3[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)
            if K > 192:
                b_h4 += tl.load(
                    h0_base + o_k4[:, None] * V + o_v[None, :],
                    mask=m_k4[:, None] & m_v[None, :],
                    other=0.0,
                ).to(tl.float32)

        r_t = tl.arange(0, BT)
        for i_t in range(NT):
            i_t64 = tl.full([], 0, tl.int64) + i_t
            t0 = i_t64 * BT
            m_t = r_t < (T_seq - t0)

            if STORE_H:
                h_chunk = h_ptr + ((boh + i_t64) * H + i_h) * (K * V)
                tl.store(
                    h_chunk + o_k1[:, None] * V + o_v[None, :],
                    b_h1,
                    mask=m_k1[:, None] & m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        h_chunk + o_k2[:, None] * V + o_v[None, :],
                        b_h2,
                        mask=m_k2[:, None] & m_v[None, :],
                    )
                if K > 128:
                    tl.store(
                        h_chunk + o_k3[:, None] * V + o_v[None, :],
                        b_h3,
                        mask=m_k3[:, None] & m_v[None, :],
                    )
                if K > 192:
                    tl.store(
                        h_chunk + o_k4[:, None] * V + o_v[None, :],
                        b_h4,
                        mask=m_k4[:, None] & m_v[None, :],
                    )

            if HAS_SNAPSHOTS:
                snap_slot = tl.load(snapshot_slot_by_chunk + boh + i_t64).to(tl.int64)
                if snap_slot >= 0:
                    snap_base = snapshots_ptr + (snap_slot * H + i_h) * (K * V)
                    tl.store(
                        snap_base + o_k1[:, None] * V + o_v[None, :],
                        b_h1,
                        mask=m_k1[:, None] & m_v[None, :],
                    )
                    if K > 64:
                        tl.store(
                            snap_base + o_k2[:, None] * V + o_v[None, :],
                            b_h2,
                            mask=m_k2[:, None] & m_v[None, :],
                        )
                    if K > 128:
                        tl.store(
                            snap_base + o_k3[:, None] * V + o_v[None, :],
                            b_h3,
                            mask=m_k3[:, None] & m_v[None, :],
                        )
                    if K > 192:
                        tl.store(
                            snap_base + o_k4[:, None] * V + o_v[None, :],
                            b_h4,
                            mask=m_k4[:, None] & m_v[None, :],
                        )

            # v_new = u - w @ h in FP32 (tf32x3 Tensor-Core accumulation)
            w_t = w_base + t0 * stride_w
            b_w = tl.load(
                w_t + r_t[:, None] * stride_w + o_k1[None, :],
                mask=m_t[:, None] & m_k1[None, :],
                other=0.0,
            ).to(tl.float32)
            b_v = tl.dot(b_w, b_h1, input_precision="tf32x3")
            if K > 64:
                b_w = tl.load(
                    w_t + r_t[:, None] * stride_w + o_k2[None, :],
                    mask=m_t[:, None] & m_k2[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_v += tl.dot(b_w, b_h2, input_precision="tf32x3")
            if K > 128:
                b_w = tl.load(
                    w_t + r_t[:, None] * stride_w + o_k3[None, :],
                    mask=m_t[:, None] & m_k3[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_v += tl.dot(b_w, b_h3, input_precision="tf32x3")
            if K > 192:
                b_w = tl.load(
                    w_t + r_t[:, None] * stride_w + o_k4[None, :],
                    mask=m_t[:, None] & m_k4[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_v += tl.dot(b_w, b_h4, input_precision="tf32x3")

            b_u = tl.load(
                v_base + t0 * stride_v + r_t[:, None] * stride_v + o_v[None, :],
                mask=m_t[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)
            b_v = b_u - b_v
            if STORE_V_NEW:
                v_new_t = v_new_ptr + (bos * H + i_h) * V + t0 * stride_v
                tl.store(
                    v_new_t + r_t[:, None] * stride_v + o_v[None, :],
                    b_v,
                    mask=m_t[:, None] & m_v[None, :],
                )

            last_idx = tl.minimum((i_t64 + 1) * BT, T_seq) - 1
            b_g_last = tl.load(g_ptr + (bos + last_idx) * H + i_h).to(tl.float32)
            b_g = tl.load(
                g_ptr + (bos + t0) * H + r_t * H + i_h, mask=m_t, other=0.0
            ).to(tl.float32)
            b_decay = tl.where(m_t, tl.exp(tl.where(m_t, b_g_last - b_g, 0.0)), 0.0)
            b_v_dec = b_v * b_decay[:, None]
            b_g_last_exp = tl.exp(b_g_last)

            k_t = k_base + t0 * stride_k
            b_h1 *= b_g_last_exp
            b_k = tl.load(
                k_t + o_k1[:, None] + r_t[None, :] * stride_k,
                mask=m_k1[:, None] & m_t[None, :],
                other=0.0,
            ).to(tl.float32)
            b_h1 += tl.dot(b_k, b_v_dec, input_precision="tf32x3")

            if K > 64:
                b_h2 *= b_g_last_exp
                b_k = tl.load(
                    k_t + o_k2[:, None] + r_t[None, :] * stride_k,
                    mask=m_k2[:, None] & m_t[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_h2 += tl.dot(b_k, b_v_dec, input_precision="tf32x3")
            if K > 128:
                b_h3 *= b_g_last_exp
                b_k = tl.load(
                    k_t + o_k3[:, None] + r_t[None, :] * stride_k,
                    mask=m_k3[:, None] & m_t[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_h3 += tl.dot(b_k, b_v_dec, input_precision="tf32x3")
            if K > 192:
                b_h4 *= b_g_last_exp
                b_k = tl.load(
                    k_t + o_k4[:, None] + r_t[None, :] * stride_k,
                    mask=m_k4[:, None] & m_t[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_h4 += tl.dot(b_k, b_v_dec, input_precision="tf32x3")

        if STORE_FINAL_STATE:
            ht_base = ht_ptr + i_nh * (K * V)
            tl.store(
                ht_base + o_k1[:, None] * V + o_v[None, :],
                b_h1,
                mask=m_k1[:, None] & m_v[None, :],
            )
            if K > 64:
                tl.store(
                    ht_base + o_k2[:, None] * V + o_v[None, :],
                    b_h2,
                    mask=m_k2[:, None] & m_v[None, :],
                )
            if K > 128:
                tl.store(
                    ht_base + o_k3[:, None] * V + o_v[None, :],
                    b_h3,
                    mask=m_k3[:, None] & m_v[None, :],
                )
            if K > 192:
                tl.store(
                    ht_base + o_k4[:, None] * V + o_v[None, :],
                    b_h4,
                    mask=m_k4[:, None] & m_v[None, :],
                )

        if HAS_FINAL_SNAPSHOT_SLOTS:
            f_slot = tl.load(final_snapshot_slot_by_seq + i_n).to(tl.int64)
            if f_slot >= 0:
                snap_base = snapshots_ptr + (f_slot * H + i_h) * (K * V)
                tl.store(
                    snap_base + o_k1[:, None] * V + o_v[None, :],
                    b_h1,
                    mask=m_k1[:, None] & m_v[None, :],
                )
                if K > 64:
                    tl.store(
                        snap_base + o_k2[:, None] * V + o_v[None, :],
                        b_h2,
                        mask=m_k2[:, None] & m_v[None, :],
                    )
                if K > 128:
                    tl.store(
                        snap_base + o_k3[:, None] * V + o_v[None, :],
                        b_h3,
                        mask=m_k3[:, None] & m_v[None, :],
                    )
                if K > 192:
                    tl.store(
                        snap_base + o_k4[:, None] * V + o_v[None, :],
                        b_h4,
                        mask=m_k4[:, None] & m_v[None, :],
                    )

    @triton.jit(do_not_specialize=["T"])
    def _chunk_fwd_o_fp32_kv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        h_ptr,
        g_ptr,
        o_ptr,
        cu_seqlens,
        chunk_indices,
        scale,
        T,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v = tl.program_id(0)
        i_t = tl.program_id(1).to(tl.int64)
        i_bh = tl.program_id(2).to(tl.int64)
        i_b = i_bh // H
        i_h = i_bh % H

        if IS_VARLEN:
            i_tg = i_t
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
            i_t_local = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T_seq = eos - bos
        else:
            NT = tl.cdiv(T, BT)
            i_tg = i_b * NT + i_t
            i_t_local = i_t
            bos = i_b * T
            T_seq = tl.full([], 0, tl.int64) + T

        t0 = i_t_local * BT
        k_head = i_h // (H // Hg)
        q_base = q_ptr + ((bos + t0) * Hg + k_head) * K
        k_base = k_ptr + ((bos + t0) * Hg + k_head) * K
        v_base = v_ptr + ((bos + t0) * H + i_h) * V
        o_base = o_ptr + ((bos + t0) * H + i_h) * V
        h_base = h_ptr + (i_tg * H + i_h) * (K * V)
        g_base = g_ptr + (bos + t0) * H + i_h

        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)

        r_t = tl.arange(0, BT)
        m_t = r_t < (T_seq - t0)
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V

        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_q = tl.load(
                q_base + r_t[:, None] * (Hg * K) + o_k[None, :],
                mask=m_t[:, None] & m_k[None, :],
                other=0.0,
            ).to(tl.float32)
            b_h = tl.load(
                h_base + o_k[:, None] * V + o_v[None, :],
                mask=m_k[:, None] & m_v[None, :],
                other=0.0,
            ).to(tl.float32)
            b_o += tl.dot(b_q, b_h, input_precision="tf32x3")
            b_k = tl.load(
                k_base + o_k[:, None] + r_t[None, :] * (Hg * K),
                mask=m_k[:, None] & m_t[None, :],
                other=0.0,
            ).to(tl.float32)
            b_A += tl.dot(b_q, b_k, input_precision="tf32x3")

        b_g = tl.load(g_base + r_t * H, mask=m_t, other=0.0).to(tl.float32)
        m_A = (r_t[:, None] >= r_t[None, :]) & (m_t[:, None] & m_t[None, :])
        b_o = b_o * tl.exp(b_g)[:, None]
        b_A = tl.where(
            m_A,
            b_A * tl.exp(tl.where(m_A, b_g[:, None] - b_g[None, :], 0.0)),
            0.0,
        )

        b_v = tl.load(
            v_base + r_t[:, None] * (H * V) + o_v[None, :],
            mask=m_t[:, None] & m_v[None, :],
            other=0.0,
        ).to(tl.float32)
        b_o = (b_o + tl.dot(b_A, b_v, input_precision="tf32x3")) * scale
        tl.store(
            o_base + r_t[:, None] * (H * V) + o_v[None, :],
            b_o.to(o_ptr.dtype.element_ty),
            mask=m_t[:, None] & m_v[None, :],
        )

    _KERNELS = {
        "triton": triton,
        "kkt": _chunk_scaled_dot_kkt_fp32_kernel,
        "solve_tril": _solve_tril_64x64_fp32_kernel,
        "recompute_w_u": _recompute_w_u_fp32_kernel,
        "fwd_h": _chunk_fwd_h_fp32_kv_kernel,
        "fwd_o": _chunk_fwd_o_fp32_kv_kernel,
    }
    return _KERNELS


def _chunk_local_cumsum_cpu(
    g: Tensor,
    *,
    cu_seqlens: Tensor | None,
) -> Tensor:
    g_f32 = g.to(torch.float32)
    out = torch.empty_like(g_f32)
    if cu_seqlens is None:
        _, T, _ = g_f32.shape
        for start in range(0, T, FLA_CHUNK_SIZE):
            end = min(start + FLA_CHUNK_SIZE, T)
            out[:, start:end] = torch.cumsum(g_f32[:, start:end], dim=1)
        return out
    for i_n in range(int(cu_seqlens.numel()) - 1):
        bos = int(cu_seqlens[i_n].item())
        eos = int(cu_seqlens[i_n + 1].item())
        for start in range(bos, eos, FLA_CHUNK_SIZE):
            end = min(start + FLA_CHUNK_SIZE, eos)
            out[:, start:end] = torch.cumsum(g_f32[:, start:end], dim=1)
    return out


def fp32_chunk_fwd_intra(
    *,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute FP32 WY factors ``(w, u, A)`` for 64-token chunks."""
    B, T, Hg, K = k.shape
    HV, V = int(v.shape[2]), int(v.shape[3])
    BT = FLA_CHUNK_SIZE
    device = k.device

    w = torch.empty((B, T, HV, K), dtype=torch.float32, device=device)
    u = torch.empty((B, T, HV, V), dtype=torch.float32, device=device)
    if T == 0:
        return w, u, torch.empty((B, 0, HV, BT), dtype=torch.float32, device=device)

    if not k.is_cuda:
        A_inv = torch.zeros((B, T, HV, BT), dtype=torch.float32, device=device)
        k_f32 = k.to(torch.float32)
        if Hg != HV:
            k_f32 = k_f32.repeat_interleave(HV // Hg, dim=2)
        v_f32 = v.to(torch.float32)
        g_f32 = g.to(torch.float32)
        beta_f32 = beta.to(torch.float32)
        ranges: list[tuple[int, int, int]] = []
        if cu_seqlens is None:
            for i_b in range(B):
                for start in range(0, T, BT):
                    ranges.append((i_b, start, min(start + BT, T)))
        else:
            for i_n in range(int(cu_seqlens.numel()) - 1):
                bos = int(cu_seqlens[i_n].item())
                eos = int(cu_seqlens[i_n + 1].item())
                for start in range(bos, eos, BT):
                    ranges.append((0, start, min(start + BT, eos)))
        for i_b, start, end in ranges:
            L = end - start
            kc = k_f32[i_b, start:end].transpose(0, 1)  # [HV, L, K]
            vc = v_f32[i_b, start:end].transpose(0, 1)  # [HV, L, V]
            gc = g_f32[i_b, start:end].transpose(0, 1)  # [HV, L]
            bc = beta_f32[i_b, start:end].transpose(0, 1)  # [HV, L]
            kkt = torch.matmul(kc * bc.unsqueeze(-1), kc.transpose(-1, -2))
            g_diff = gc.unsqueeze(-1) - gc.unsqueeze(-2)
            tril_strict = torch.tril(
                torch.ones((L, L), dtype=torch.bool, device=device), diagonal=-1
            )
            L_mat = torch.where(
                tril_strict, kkt * torch.exp(torch.where(tril_strict, g_diff, 0.0)), 0.0
            )
            eye = torch.eye(L, dtype=torch.float32, device=device).unsqueeze(0)
            A_blk = torch.linalg.solve_triangular(
                eye + L_mat, eye.expand(HV, L, L), upper=False
            )
            A_inv[i_b, start:end, :, :L] = A_blk.transpose(0, 1)
            u[i_b, start:end] = torch.matmul(A_blk, vc * bc.unsqueeze(-1)).transpose(
                0, 1
            )
            w[i_b, start:end] = torch.matmul(
                A_blk, kc * (bc * torch.exp(gc)).unsqueeze(-1)
            ).transpose(0, 1)
        return w, u, A_inv

    is_varlen = cu_seqlens is not None
    if is_varlen:
        if chunk_indices is None:
            chunk_indices = _prepare_chunk_indices(cu_seqlens, BT)
        NT = int(chunk_indices.shape[0])
        if NT == 0:
            return (
                w,
                u,
                torch.zeros((B, T, HV, BT), dtype=torch.float32, device=device),
            )
        grid_2d = (NT, HV)
    else:
        NT = (T + BT - 1) // BT
        grid_2d = (NT, B * HV)

    kernels = _get_triton_kernels()
    major, shared_limit = _device_limits(device)
    A_raw = torch.empty((B, T, HV, BT), dtype=torch.float32, device=device)
    A_inv = torch.empty((B, T, HV, BT), dtype=torch.float32, device=device)

    kernels["kkt"][grid_2d](
        k_ptr=k,
        beta_ptr=beta,
        g_ptr=g,
        A_ptr=A_raw,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=HV,
        Hg=Hg,
        K=K,
        BT=BT,
        BK=_select_kkt_bk(K, major, shared_limit),
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=2,
    )
    kernels["solve_tril"][grid_2d](
        L_ptr=A_raw,
        A_ptr=A_inv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=HV,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=1,
    )
    kernels["recompute_w_u"][grid_2d](
        k_ptr=k,
        v_ptr=v,
        beta_ptr=beta,
        w_ptr=w,
        u_ptr=u,
        A_ptr=A_inv,
        g_ptr=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=HV,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=32,
        BV=32,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=1,
    )
    return w, u, A_inv


def fp32_chunk_fwd_h(
    *,
    k: Tensor,
    w: Tensor,
    u: Tensor,
    g: Tensor,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    save_h: bool = True,
    save_new_value: bool = True,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    num_snapshots: int = 0,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor]:
    """Propagate chunk-boundary states in FP32 with ART's ``[K, V]`` layout."""
    B, T, Hg, K = k.shape
    HV, V = int(u.shape[2]), int(u.shape[3])
    BT = FLA_CHUNK_SIZE
    device = k.device
    if K > 256:
        raise ValueError(f"FP32 GDN forward supports K <= 256, got {K}")

    is_varlen = cu_seqlens is not None
    if is_varlen:
        assert cu_seqlens is not None
        N = int(cu_seqlens.numel()) - 1
        if chunk_indices is None:
            chunk_indices = _prepare_chunk_indices(cu_seqlens, BT)
        NT_total = int(chunk_indices.shape[0])
        chunk_offsets = _prepare_chunk_offsets(cu_seqlens, BT)
    else:
        N = B
        NT_total = (T + BT - 1) // BT if T > 0 else 0
        chunk_offsets = None

    has_snapshots = num_snapshots > 0 and snapshot_slot_by_chunk is not None
    has_final_snapshots = num_snapshots > 0 and final_snapshot_slot_by_seq is not None

    h = (
        torch.empty((B, NT_total, HV, K, V), dtype=torch.float32, device=device)
        if save_h
        else None
    )
    v_new = (
        torch.empty((B, T, HV, V), dtype=torch.float32, device=device)
        if save_new_value
        else None
    )
    final_state = (
        torch.zeros((N, HV, K, V), dtype=torch.float32, device=device)
        if output_final_state
        else None
    )
    snapshots = torch.empty(
        (max(int(num_snapshots), 0), HV, K, V), dtype=torch.float32, device=device
    )

    if N == 0:
        return h, v_new, final_state, snapshots

    if not k.is_cuda:
        k_f32 = k.to(torch.float32)
        if Hg != HV:
            k_f32 = k_f32.repeat_interleave(HV // Hg, dim=2)
        w_f32 = w.to(torch.float32)
        u_f32 = u.to(torch.float32)
        g_f32 = g.to(torch.float32)
        for i_n in range(N):
            if is_varlen:
                assert cu_seqlens is not None and chunk_offsets is not None
                bos = int(cu_seqlens[i_n].item())
                eos = int(cu_seqlens[i_n + 1].item())
                boh = int(chunk_offsets[i_n].item())
                i_b = 0
            else:
                bos = 0
                eos = T
                boh = i_n * NT_total
                i_b = i_n
            state = (
                initial_state[i_n].to(torch.float32).clone()
                if initial_state is not None
                else torch.zeros((HV, K, V), dtype=torch.float32, device=device)
            )
            T_seq = eos - bos
            n_chunks = (T_seq + BT - 1) // BT
            for c_idx in range(n_chunks):
                if h is not None:
                    h[i_b, (boh + c_idx) if is_varlen else c_idx] = state
                if has_snapshots:
                    assert snapshot_slot_by_chunk is not None
                    slot = int(snapshot_slot_by_chunk[boh + c_idx].item())
                    if slot >= 0:
                        snapshots[slot] = state
                start = bos + c_idx * BT
                end = min(start + BT, eos)
                wc = w_f32[i_b, start:end].transpose(0, 1)  # [HV, L, K]
                uc = u_f32[i_b, start:end].transpose(0, 1)  # [HV, L, V]
                kc = k_f32[i_b, start:end].transpose(0, 1)  # [HV, L, K]
                gc = g_f32[i_b, start:end].transpose(0, 1)  # [HV, L]
                v_c = uc - torch.matmul(wc, state)  # [HV, L, V]
                if v_new is not None:
                    v_new[i_b, start:end] = v_c.transpose(0, 1)
                g_last = gc[:, -1:]
                decay = torch.exp(g_last - gc).unsqueeze(-1)
                state = state * torch.exp(g_last).unsqueeze(-1) + torch.matmul(
                    kc.transpose(-1, -2), v_c * decay
                )
            if final_state is not None:
                final_state[i_n] = state
            if has_final_snapshots:
                assert final_snapshot_slot_by_seq is not None
                f_slot = int(final_snapshot_slot_by_seq[i_n].item())
                if f_slot >= 0:
                    snapshots[f_slot] = state
        return h, v_new, final_state, snapshots

    if snapshot_slot_by_chunk is not None:
        snapshot_slot_by_chunk = snapshot_slot_by_chunk.contiguous()
    if final_snapshot_slot_by_seq is not None:
        final_snapshot_slot_by_seq = final_snapshot_slot_by_seq.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()

    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    _, shared_limit = _device_limits(device)
    BV = 32
    grid = (triton.cdiv(V, BV), N * HV)
    kernels["fwd_h"][grid](
        k_ptr=k,
        v_ptr=u,
        w_ptr=w,
        v_new_ptr=v_new,
        g_ptr=g,
        h_ptr=h,
        h0_ptr=initial_state,
        ht_ptr=final_state,
        snapshots_ptr=snapshots if (has_snapshots or has_final_snapshots) else None,
        snapshot_slot_by_chunk=(snapshot_slot_by_chunk if has_snapshots else None),
        final_snapshot_slot_by_seq=(
            final_snapshot_slot_by_seq if has_final_snapshots else None
        ),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=T,
        H=HV,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        USE_INITIAL_STATE=initial_state is not None,
        STORE_H=save_h,
        STORE_V_NEW=save_new_value,
        STORE_FINAL_STATE=output_final_state,
        HAS_SNAPSHOTS=has_snapshots,
        HAS_FINAL_SNAPSHOT_SLOTS=has_final_snapshots,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=_select_fwd_h_num_stages(K, shared_limit),
    )
    return h, v_new, final_state, snapshots


def fp32_chunk_fwd_o(
    *,
    q: Tensor,
    k: Tensor,
    v_new: Tensor,
    h: Tensor,
    g: Tensor,
    scale: float,
    out_dtype: torch.dtype,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
) -> Tensor:
    """Compute chunk outputs in FP32 and cast final output to ``out_dtype``."""
    B, T, Hg, K = q.shape
    HV, V = int(v_new.shape[2]), int(v_new.shape[3])
    BT = FLA_CHUNK_SIZE
    device = q.device

    o = torch.empty((B, T, HV, V), dtype=out_dtype, device=device)
    if T == 0:
        return o

    if not q.is_cuda:
        q_f32 = q.to(torch.float32)
        k_f32 = k.to(torch.float32)
        if Hg != HV:
            q_f32 = q_f32.repeat_interleave(HV // Hg, dim=2)
            k_f32 = k_f32.repeat_interleave(HV // Hg, dim=2)
        v_f32 = v_new.to(torch.float32)
        h_f32 = h.to(torch.float32)
        g_f32 = g.to(torch.float32)
        if cu_seqlens is None:
            for i_b in range(B):
                for c_idx, start in enumerate(range(0, T, BT)):
                    end = min(start + BT, T)
                    L = end - start
                    qc = q_f32[i_b, start:end].transpose(0, 1)
                    kc = k_f32[i_b, start:end].transpose(0, 1)
                    vc = v_f32[i_b, start:end].transpose(0, 1)
                    gc = g_f32[i_b, start:end].transpose(0, 1)
                    hc = h_f32[i_b, c_idx]
                    o_inter = torch.matmul(qc, hc) * torch.exp(gc).unsqueeze(-1)
                    qk = torch.matmul(qc, kc.transpose(-1, -2))
                    g_diff = gc.unsqueeze(-1) - gc.unsqueeze(-2)
                    tril = torch.tril(
                        torch.ones((L, L), dtype=torch.bool, device=device)
                    )
                    attn = torch.where(
                        tril, qk * torch.exp(torch.where(tril, g_diff, 0.0)), 0.0
                    )
                    o[i_b, start:end] = (
                        ((o_inter + torch.matmul(attn, vc)) * float(scale))
                        .transpose(0, 1)
                        .to(out_dtype)
                    )
        else:
            tg = 0
            for i_n in range(int(cu_seqlens.numel()) - 1):
                bos = int(cu_seqlens[i_n].item())
                eos = int(cu_seqlens[i_n + 1].item())
                for start in range(bos, eos, BT):
                    end = min(start + BT, eos)
                    L = end - start
                    qc = q_f32[0, start:end].transpose(0, 1)
                    kc = k_f32[0, start:end].transpose(0, 1)
                    vc = v_f32[0, start:end].transpose(0, 1)
                    gc = g_f32[0, start:end].transpose(0, 1)
                    hc = h_f32[0, tg]
                    o_inter = torch.matmul(qc, hc) * torch.exp(gc).unsqueeze(-1)
                    qk = torch.matmul(qc, kc.transpose(-1, -2))
                    g_diff = gc.unsqueeze(-1) - gc.unsqueeze(-2)
                    tril = torch.tril(
                        torch.ones((L, L), dtype=torch.bool, device=device)
                    )
                    attn = torch.where(
                        tril, qk * torch.exp(torch.where(tril, g_diff, 0.0)), 0.0
                    )
                    o[0, start:end] = (
                        ((o_inter + torch.matmul(attn, vc)) * float(scale))
                        .transpose(0, 1)
                        .to(out_dtype)
                    )
                    tg += 1
        return o

    is_varlen = cu_seqlens is not None
    if is_varlen:
        assert cu_seqlens is not None
        if chunk_indices is None:
            chunk_indices = _prepare_chunk_indices(cu_seqlens, BT)
        NT = int(chunk_indices.shape[0])
        if NT == 0:
            return o
        grid_bh = HV
    else:
        NT = (T + BT - 1) // BT
        grid_bh = B * HV

    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    BK, BV, num_stages = _select_fwd_o_tile(*_device_limits(device))
    grid = (triton.cdiv(V, BV), NT, grid_bh)
    kernels["fwd_o"][grid](
        q_ptr=q,
        k_ptr=k,
        v_ptr=v_new,
        h_ptr=h,
        g_ptr=g,
        o_ptr=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=float(scale),
        T=T,
        H=HV,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        IS_VARLEN=is_varlen,
        num_warps=4,
        num_stages=num_stages,
    )
    return o


def fp32_chunk_gated_delta_rule_fwd(
    *,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    scale: float,
    initial_state: Tensor | None,
    output_final_state: bool,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
    g_is_cumsum: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Run the FP32 chunked WY GDN forward, returning ``(g_c, o, A, final_state)``."""
    if g_is_cumsum:
        g_c = g.to(torch.float32).contiguous()
    elif g.is_cuda:
        from fla.ops.utils import chunk_local_cumsum

        g_c = chunk_local_cumsum(
            g,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    else:
        g_c = _chunk_local_cumsum_cpu(g, cu_seqlens=cu_seqlens)

    w, u, a_inv = fp32_chunk_fwd_intra(
        k=k,
        v=v,
        g=g_c,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, final_state, _ = fp32_chunk_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_c,
        initial_state=initial_state,
        output_final_state=output_final_state,
        save_h=True,
        save_new_value=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    assert h is not None and v_new is not None
    o = fp32_chunk_fwd_o(
        q=q,
        k=k,
        v_new=v_new,
        h=h,
        g=g_c,
        scale=scale,
        out_dtype=v.dtype,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return g_c, o, a_inv, final_state
