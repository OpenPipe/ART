# ruff: noqa: E501, PLR0912, PLR0913, PLR0915
# ty: ignore[invalid-argument-type, unknown-argument, unresolved-attribute]
"""Fused chunk-boundary state snapshot and backward dh-injection kernels for GDN HLD.

Heavy-Path Decomposition (HLD) merges chains of heavy edges in a prefix tree into
single contiguous super-segments. At every 64-token chunk boundary where light
children branch off a spine, FLA's forward recurrence already holds the exact FP32
recurrent state ``b_h`` in registers:

- Forward: ``chunk_gated_delta_rule_fwd_h_with_snapshots`` writes those FP32 states
  directly to ``snapshots[slot]`` in the same pass as ``chunk_fwd_h`` (zero extra
  passes, exact FP32 parity with depth-by-depth ``final_state``).
- Backward: ``chunk_gated_delta_rule_bwd_dhu_with_snapshots`` injects upstream light-
  child gradients ``d_snapshots[slot]`` directly into ``b_dh`` at the exact chunk
  boundary ``i_t + 1`` (and optional end-of-shard boundary ``final_snapshot_slot_by_seq``
  for CP rank boundaries) before writing ``dh[i_t]`` and propagating backwards.
- CP > 1 backward summary: ``pre_process_bwd_summary_with_snapshots`` injects
  ``d_snapshots`` into the rank-local backward affine summary offset so gradients from
  interior snapshots flow accurately to all earlier CP ranks and ``dh0``.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, cast

from fla.ops.utils.op import exp, exp2
from fla.utils import USE_CUDA_GRAPH, autotune_cache_kwargs, check_shared_mem
import torch
from torch import Tensor
import triton
import triton.language as tl

from .fla_autotune import ensure_blackwell_fwd_h_configs
from .fla_tilelang import ensure_tilelang_varlen_bwd


def _fwd_h_snapshot_autotune_configs() -> list[triton.Config]:
    racy_sm100 = frozenset({(4, 2, 32), (4, 2, 64), (4, 3, 32)})
    is_sm100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
    if check_shared_mem("ada"):
        candidates = (
            (4, 3, 64),
            (2, 3, 64),
            (4, 3, 32),
            (2, 3, 32),
            (2, 2, 32),
        )
    elif check_shared_mem("ampere"):
        candidates = ((4, 3, 32), (2, 3, 32), (2, 2, 32))
    else:
        candidates = ((4, 2, 32), (2, 1, 32))
    configs = [
        triton.Config({"BV": bv}, num_warps=num_warps, num_stages=num_stages)
        for num_warps, num_stages, bv in candidates
        if not (is_sm100 and (num_warps, num_stages, bv) in racy_sm100)
    ]
    return configs or [triton.Config({"BV": 32}, num_warps=2, num_stages=2)]


def _bwd_dhu_snapshot_autotune_configs() -> list[triton.Config]:
    if check_shared_mem("ada"):
        candidates = (
            (4, 3, 64),
            (2, 3, 64),
            (4, 3, 32),
            (2, 2, 32),
        )
    elif check_shared_mem("ampere"):
        candidates = ((4, 3, 32), (2, 3, 32), (2, 2, 32))
    else:
        candidates = ((4, 1, 32), (2, 1, 32))
    return [
        triton.Config({"BV": bv}, num_warps=num_warps, num_stages=num_stages)
        for num_warps, num_stages, bv in candidates
    ]


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "HAS_SNAPSHOTS": lambda args: args["snapshot_slot_by_chunk"] is not None,
        "HAS_FINAL_SNAPSHOT_SLOTS": lambda args: (
            args["final_snapshot_slot_by_seq"] is not None
        ),
    }
)
@triton.autotune(
    configs=_fwd_h_snapshot_autotune_configs(),
    key=[
        "H",
        "HV",
        "K",
        "V",
        "BT",
        "USE_G",
        "USE_GK",
        "USE_EXP2",
        "HAS_SNAPSHOTS",
        "HAS_FINAL_SNAPSHOT_SLOTS",
    ],
    use_cuda_graph=USE_CUDA_GRAPH,
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdr_fwd_kernel_h_snapshot_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    snapshots,
    snapshot_slot_by_chunk,
    final_snapshot_slot_by_seq,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    USE_EXP2: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_SNAPSHOTS: tl.constexpr,
    HAS_FINAL_SNAPSHOT_SLOTS: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = (i_n.to(tl.int64)) * T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        boh = (i_n.to(tl.int64)) * NT.to(tl.int64)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    h += (boh * HV + i_h) * (K * V)
    v += (bos * HV + i_h) * V
    k += (bos * H + i_h // (HV // H)) * K
    w += (bos * HV + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * HV + i_h) * V

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh.to(tl.int64) * (K * V)
    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * (K * V)

    if USE_INITIAL_STATE:
        p_h0_1 = tl.make_block_ptr(h0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            p_h0_2 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            p_h0_3 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            p_h0_4 = tl.make_block_ptr(
                h0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        h_chunk = h + i_t_int64 * (HV * K * V)
        p_h1 = tl.make_block_ptr(
            h_chunk, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_h2 = tl.make_block_ptr(
                h_chunk, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_h3 = tl.make_block_ptr(
                h_chunk, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_h4 = tl.make_block_ptr(
                h_chunk, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), boundary_check=(0, 1))

        if HAS_SNAPSHOTS:
            snap_slot = tl.load(snapshot_slot_by_chunk + boh + i_t_int64).to(tl.int64)
            if snap_slot >= 0:
                snap_base = snapshots + (snap_slot * HV + i_h) * (K * V)
                p_s1 = tl.make_block_ptr(
                    snap_base, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_s1, b_h1.to(p_s1.dtype.element_ty), boundary_check=(0, 1))
                if K > 64:
                    p_s2 = tl.make_block_ptr(
                        snap_base, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                    tl.store(
                        p_s2, b_h2.to(p_s2.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 128:
                    p_s3 = tl.make_block_ptr(
                        snap_base, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                    )
                    tl.store(
                        p_s3, b_h3.to(p_s3.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 192:
                    p_s4 = tl.make_block_ptr(
                        snap_base, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                    )
                    tl.store(
                        p_s4, b_h4.to(p_s4.dtype.element_ty), boundary_check=(0, 1)
                    )

        p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w = tl.make_block_ptr(
                w, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w = tl.make_block_ptr(
                w, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w = tl.make_block_ptr(
                w, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            b_v += tl.dot(b_w, b_h4.to(b_w.dtype))

        p_v = tl.make_block_ptr(
            v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=(0, 1)) - b_v

        if SAVE_NEW_VALUE:
            p_v_new = tl.make_block_ptr(
                v_new, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            tl.store(p_v_new, b_v.to(p_v_new.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            b_g_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = tl.make_block_ptr(
                g + bos * HV + i_h, (T,), (HV,), (i_t * BT,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
            if USE_EXP2:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            gk_last_base = ((bos + last_idx.to(tl.int64)) * HV + i_h) * K
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(gk + gk_last_base + o_k1, mask=o_k1 < K, other=0.0).to(
                tl.float32
            )
            if USE_EXP2:
                b_gk_last1 = exp2(b_gk_last1)
            else:
                b_gk_last1 = exp(b_gk_last1)
            b_h1 *= b_gk_last1[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + gk_last_base + o_k2, mask=o_k2 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last2 = exp2(b_gk_last2)
                else:
                    b_gk_last2 = exp(b_gk_last2)
                b_h2 *= b_gk_last2[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + gk_last_base + o_k3, mask=o_k3 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last3 = exp2(b_gk_last3)
                else:
                    b_gk_last3 = exp(b_gk_last3)
                b_h3 *= b_gk_last3[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + gk_last_base + o_k4, mask=o_k4 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last4 = exp2(b_gk_last4)
                else:
                    b_gk_last4 = exp(b_gk_last4)
                b_h4 *= b_gk_last4[:, None]

        b_v = b_v.to(k.dtype.element_ty)

        p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h1 += tl.dot(b_k, b_v)
        if K > 64:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h2 += tl.dot(b_k, b_v)
        if K > 128:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, H * K), (128, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h3 += tl.dot(b_k, b_v)
        if K > 192:
            p_k = tl.make_block_ptr(
                k, (K, T), (1, H * K), (192, i_t * BT), (64, BT), (0, 1)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_h4 += tl.dot(b_k, b_v)

    if STORE_FINAL_STATE:
        p_ht1 = tl.make_block_ptr(ht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        tl.store(p_ht1, b_h1.to(p_ht1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_ht2 = tl.make_block_ptr(
                ht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht2, b_h2.to(p_ht2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_ht3 = tl.make_block_ptr(
                ht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht3, b_h3.to(p_ht3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_ht4 = tl.make_block_ptr(
                ht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_ht4, b_h4.to(p_ht4.dtype.element_ty), boundary_check=(0, 1))

    if HAS_FINAL_SNAPSHOT_SLOTS:
        f_slot = tl.load(final_snapshot_slot_by_seq + i_n).to(tl.int64)
        if f_slot >= 0:
            snap_base = snapshots + (f_slot * HV + i_h) * (K * V)
            p_s1 = tl.make_block_ptr(
                snap_base, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_s1, b_h1.to(p_s1.dtype.element_ty), boundary_check=(0, 1))
            if K > 64:
                p_s2 = tl.make_block_ptr(
                    snap_base, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_s2, b_h2.to(p_s2.dtype.element_ty), boundary_check=(0, 1))
            if K > 128:
                p_s3 = tl.make_block_ptr(
                    snap_base, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_s3, b_h3.to(p_s3.dtype.element_ty), boundary_check=(0, 1))
            if K > 192:
                p_s4 = tl.make_block_ptr(
                    snap_base, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_s4, b_h4.to(p_s4.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "HAS_SNAPSHOTS": lambda args: args["snapshot_slot_by_chunk"] is not None,
        "HAS_FINAL_SNAPSHOT_SLOTS": lambda args: (
            args["final_snapshot_slot_by_seq"] is not None
        ),
    }
)
@triton.autotune(
    configs=_bwd_dhu_snapshot_autotune_configs(),
    key=[
        "H",
        "HV",
        "K",
        "V",
        "BT",
        "USE_G",
        "USE_GK",
        "USE_EXP2",
        "HAS_SNAPSHOTS",
        "HAS_FINAL_SNAPSHOT_SLOTS",
    ],
    use_cuda_graph=USE_CUDA_GRAPH,
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def _chunk_gdr_bwd_kernel_dhu_snapshot_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    d_snapshots,
    snapshot_slot_by_chunk,
    final_snapshot_slot_by_seq,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_EXP2: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_SNAPSHOTS: tl.constexpr,
    HAS_FINAL_SNAPSHOT_SLOTS: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = (i_n.to(tl.int64)) * T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        boh = (i_n.to(tl.int64)) * NT.to(tl.int64)

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    w += (bos * HV + i_h) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    dv2 += (bos * HV + i_h) * V
    dh += (boh * HV + i_h) * (K * V)

    if USE_INITIAL_STATE:
        dh0 += i_nh.to(tl.int64) * (K * V)
    if USE_FINAL_STATE_GRADIENT:
        dht += i_nh.to(tl.int64) * (K * V)

    if USE_FINAL_STATE_GRADIENT:
        p_dht1 = tl.make_block_ptr(dht, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0))
        b_dh1 += tl.load(p_dht1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            p_dht2 = tl.make_block_ptr(
                dht, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            b_dh2 += tl.load(p_dht2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            p_dht3 = tl.make_block_ptr(
                dht, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            b_dh3 += tl.load(p_dht3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            p_dht4 = tl.make_block_ptr(
                dht, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            b_dh4 += tl.load(p_dht4, boundary_check=(0, 1)).to(tl.float32)

    if HAS_FINAL_SNAPSHOT_SLOTS:
        f_slot = tl.load(final_snapshot_slot_by_seq + i_n).to(tl.int64)
        if f_slot >= 0:
            dsnap_base = d_snapshots + (f_slot * HV + i_h) * (K * V)
            p_ds1 = tl.make_block_ptr(
                dsnap_base, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
            b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
            if K > 64:
                p_ds2 = tl.make_block_ptr(
                    dsnap_base, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
                b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
            if K > 128:
                p_ds3 = tl.make_block_ptr(
                    dsnap_base, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
                b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
            if K > 192:
                p_ds4 = tl.make_block_ptr(
                    dsnap_base, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
                b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        # Inject upstream gradient from any light children branching right after
        # chunk i_t (i.e. at chunk boundary i_t + 1) BEFORE writing dh[i_t] or
        # computing dv/dh for chunk i_t.
        if HAS_SNAPSHOTS:
            if i_t + 1 < NT:
                snap_slot = tl.load(snapshot_slot_by_chunk + boh + i_t_int64 + 1).to(
                    tl.int64
                )
                if snap_slot >= 0:
                    dsnap_base = d_snapshots + (snap_slot * HV + i_h) * (K * V)
                    p_ds1 = tl.make_block_ptr(
                        dsnap_base, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                    )
                    b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
                    if K > 64:
                        p_ds2 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (64, i_v * BV),
                            (64, BV),
                            (1, 0),
                        )
                        b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
                    if K > 128:
                        p_ds3 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (128, i_v * BV),
                            (64, BV),
                            (1, 0),
                        )
                        b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
                    if K > 192:
                        p_ds4 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (192, i_v * BV),
                            (64, BV),
                            (1, 0),
                        )
                        b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

        dh_chunk = dh + i_t_int64 * (HV * K * V)
        p_dh1 = tl.make_block_ptr(
            dh_chunk, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh2 = tl.make_block_ptr(
                dh_chunk, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh3 = tl.make_block_ptr(
                dh_chunk, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh4 = tl.make_block_ptr(
                dh_chunk, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = tl.make_block_ptr(
                g + bos * HV + i_h, (T,), (HV,), (i_t * BT,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
            if USE_EXP2:
                bg_last_exp = exp2(bg_last)
                b_g_exp = exp2(b_g)
            else:
                bg_last_exp = exp(bg_last)
                b_g_exp = exp(b_g)

        p_dv = tl.make_block_ptr(
            dv, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_dv2 = tl.make_block_ptr(
            dv2, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_do = tl.make_block_ptr(
            do, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_do = tl.load(p_do, boundary_check=(0, 1))

        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if K > 64:
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))
        if K > 128:
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))
        if K > 192:
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            if USE_EXP2:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
            else:
                b_dv *= tl.where(m_t, exp(bg_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1))
        tl.store(p_dv2, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(w, (K, T), (1, HV * K), (0, i_t * BT), (64, BT), (0, 1))
        p_q = tl.make_block_ptr(q, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        gk_last_base = ((bos + last_idx.to(tl.int64)) * HV + i_h) * K
        o_k1 = tl.arange(0, 64)
        if USE_GK:
            b_gk_last1 = tl.load(gk + gk_last_base + o_k1, mask=o_k1 < K, other=0.0).to(
                tl.float32
            )
            if USE_EXP2:
                b_gk_last1 = exp2(b_gk_last1)
            else:
                b_gk_last1 = exp(b_gk_last1)
            b_dh1 *= b_gk_last1[:, None]
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
            b_w, b_dv.to(b_w.dtype)
        )
        if K > 64:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, HV * K), (64, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + gk_last_base + o_k2, mask=o_k2 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last2 = exp2(b_gk_last2)
                else:
                    b_gk_last2 = exp(b_gk_last2)
                b_dh2 *= b_gk_last2[:, None]
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )
        if K > 128:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, H * K), (128, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, HV * K), (128, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + gk_last_base + o_k3, mask=o_k3 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last3 = exp2(b_gk_last3)
                else:
                    b_gk_last3 = exp(b_gk_last3)
                b_dh3 *= b_gk_last3[:, None]
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )
        if K > 192:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, H * K), (192, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, HV * K), (192, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + gk_last_base + o_k4, mask=o_k4 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last4 = exp2(b_gk_last4)
                else:
                    b_gk_last4 = exp(b_gk_last4)
                b_dh4 *= b_gk_last4[:, None]
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )

    if HAS_SNAPSHOTS:
        if NT > 0:
            snap_slot0 = tl.load(snapshot_slot_by_chunk + boh).to(tl.int64)
            if snap_slot0 >= 0:
                dsnap_base = d_snapshots + (snap_slot0 * HV + i_h) * (K * V)
                p_ds1 = tl.make_block_ptr(
                    dsnap_base, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_ds2 = tl.make_block_ptr(
                        dsnap_base, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                    b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
                if K > 128:
                    p_ds3 = tl.make_block_ptr(
                        dsnap_base, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                    )
                    b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
                if K > 192:
                    p_ds4 = tl.make_block_ptr(
                        dsnap_base, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                    )
                    b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

    if USE_INITIAL_STATE:
        p_dh0_1 = tl.make_block_ptr(
            dh0, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        tl.store(p_dh0_1, b_dh1.to(p_dh0_1.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            p_dh0_2 = tl.make_block_ptr(
                dh0, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh0_2, b_dh2.to(p_dh0_2.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            p_dh0_3 = tl.make_block_ptr(
                dh0, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh0_3, b_dh3.to(p_dh0_3.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            p_dh0_4 = tl.make_block_ptr(
                dh0, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
            )
            tl.store(p_dh0_4, b_dh4.to(p_dh0_4.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "HAS_SNAPSHOTS": lambda args: args["snapshot_slot_by_chunk"] is not None,
        "HAS_FINAL_SNAPSHOT_SLOTS": lambda args: (
            args["final_snapshot_slot_by_seq"] is not None
        ),
    }
)
@triton.jit(do_not_specialize=["T"])
def _pre_process_bwd_summary_snapshot_kernel(
    q,
    k,
    w,
    g,
    gk,
    do,
    dhm,
    dv,
    d_snapshots,
    snapshot_slot_by_chunk,
    final_snapshot_slot_by_seq,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_EXP2: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_SNAPSHOTS: tl.constexpr,
    HAS_FINAL_SNAPSHOT_SLOTS: tl.constexpr,
):
    """Compute the rank-local backward affine offset `dhm[..., :V]` with snapshot injections."""
    i_v, i_h, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos = (i_n.to(tl.int64)) * T.to(tl.int64)
        NT = tl.cdiv(T, BT)
        boh = (i_n.to(tl.int64)) * NT.to(tl.int64)

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    w += (bos * HV + i_h) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    dhm += (i_n.to(tl.int64) * HV + i_h) * (K * (V + K))
    stride_qk = H * K
    stride_w = HV * K
    stride_v = HV * V

    b_dh1 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BLOCK_SIZE], dtype=tl.float32)

    if HAS_FINAL_SNAPSHOT_SLOTS:
        f_slot = tl.load(final_snapshot_slot_by_seq + i_n).to(tl.int64)
        if f_slot >= 0:
            dsnap_base = d_snapshots + (f_slot * HV + i_h) * (K * V)
            p_ds1 = tl.make_block_ptr(
                dsnap_base,
                (K, V),
                (V, 1),
                (0, i_v * BLOCK_SIZE),
                (64, BLOCK_SIZE),
                (1, 0),
            )
            b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
            if K > 64:
                p_ds2 = tl.make_block_ptr(
                    dsnap_base,
                    (K, V),
                    (V, 1),
                    (64, i_v * BLOCK_SIZE),
                    (64, BLOCK_SIZE),
                    (1, 0),
                )
                b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
            if K > 128:
                p_ds3 = tl.make_block_ptr(
                    dsnap_base,
                    (K, V),
                    (V, 1),
                    (128, i_v * BLOCK_SIZE),
                    (64, BLOCK_SIZE),
                    (1, 0),
                )
                b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
            if K > 192:
                p_ds4 = tl.make_block_ptr(
                    dsnap_base,
                    (K, V),
                    (V, 1),
                    (192, i_v * BLOCK_SIZE),
                    (64, BLOCK_SIZE),
                    (1, 0),
                )
                b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        if HAS_SNAPSHOTS:
            if i_t + 1 < NT:
                snap_slot = tl.load(snapshot_slot_by_chunk + boh + i_t_int64 + 1).to(
                    tl.int64
                )
                if snap_slot >= 0:
                    dsnap_base = d_snapshots + (snap_slot * HV + i_h) * (K * V)
                    p_ds1 = tl.make_block_ptr(
                        dsnap_base,
                        (K, V),
                        (V, 1),
                        (0, i_v * BLOCK_SIZE),
                        (64, BLOCK_SIZE),
                        (1, 0),
                    )
                    b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
                    if K > 64:
                        p_ds2 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (64, i_v * BLOCK_SIZE),
                            (64, BLOCK_SIZE),
                            (1, 0),
                        )
                        b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
                    if K > 128:
                        p_ds3 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (128, i_v * BLOCK_SIZE),
                            (64, BLOCK_SIZE),
                            (1, 0),
                        )
                        b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
                    if K > 192:
                        p_ds4 = tl.make_block_ptr(
                            dsnap_base,
                            (K, V),
                            (V, 1),
                            (192, i_v * BLOCK_SIZE),
                            (64, BLOCK_SIZE),
                            (1, 0),
                        )
                        b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            bg_last = tl.load(g + (bos + last_idx) * HV + i_h).to(tl.float32)
            p_g = tl.make_block_ptr(
                g + bos * HV + i_h, (T,), (HV,), (i_t * BT,), (BT,), (0,)
            )
            b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
            if USE_EXP2:
                bg_last_exp = exp2(bg_last)
                b_g_exp = exp2(b_g)
            else:
                bg_last_exp = exp(bg_last)
                b_g_exp = exp(b_g)

        p_dv = tl.make_block_ptr(
            dv,
            (T, V),
            (stride_v, 1),
            (i_t * BT, i_v * BLOCK_SIZE),
            (BT, BLOCK_SIZE),
            (1, 0),
        )
        p_do = tl.make_block_ptr(
            do,
            (T, V),
            (stride_v, 1),
            (i_t * BT, i_v * BLOCK_SIZE),
            (BT, BLOCK_SIZE),
            (1, 0),
        )
        b_do = tl.load(p_do, boundary_check=(0, 1))

        p_k = tl.make_block_ptr(
            k, (T, K), (stride_qk, 1), (i_t * BT, 0), (BT, 64), (1, 0)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if K > 64:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_qk, 1), (i_t * BT, 64), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh2.to(b_k.dtype))
        if K > 128:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_qk, 1), (i_t * BT, 128), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh3.to(b_k.dtype))
        if K > 192:
            p_k = tl.make_block_ptr(
                k, (T, K), (stride_qk, 1), (i_t * BT, 192), (BT, 64), (1, 0)
            )
            b_k = tl.load(p_k, boundary_check=(0, 1))
            b_dv += tl.dot(b_k, b_dh4.to(b_k.dtype))

        if USE_G:
            m_t = (i_t * BT + tl.arange(0, BT)) < T
            if USE_EXP2:
                b_dv *= tl.where(m_t, exp2(bg_last - b_g), 0)[:, None]
            else:
                b_dv *= tl.where(m_t, exp(bg_last - b_g), 0)[:, None]
        b_dv += tl.load(p_dv, boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w, (K, T), (1, stride_w), (0, i_t * BT), (64, BT), (0, 1)
        )
        p_q = tl.make_block_ptr(
            q, (K, T), (1, stride_qk), (0, i_t * BT), (64, BT), (0, 1)
        )
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        if USE_G:
            b_dh1 *= bg_last_exp
            b_q = b_q * b_g_exp[None, :]
        gk_last_base = ((bos + last_idx.to(tl.int64)) * HV + i_h) * K
        o_k1 = tl.arange(0, 64)
        if USE_GK:
            b_gk_last1 = tl.load(gk + gk_last_base + o_k1, mask=o_k1 < K, other=0.0).to(
                tl.float32
            )
            if USE_EXP2:
                b_gk_last1 = exp2(b_gk_last1)
            else:
                b_gk_last1 = exp(b_gk_last1)
            b_dh1 *= b_gk_last1[:, None]
        b_dh1 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
            b_w, b_dv.to(b_w.dtype)
        )
        if K > 64:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_qk), (64, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_w), (64, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh2 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + gk_last_base + o_k2, mask=o_k2 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last2 = exp2(b_gk_last2)
                else:
                    b_gk_last2 = exp(b_gk_last2)
                b_dh2 *= b_gk_last2[:, None]
            b_dh2 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )
        if K > 128:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_qk), (128, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_w), (128, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh3 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + gk_last_base + o_k3, mask=o_k3 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last3 = exp2(b_gk_last3)
                else:
                    b_gk_last3 = exp(b_gk_last3)
                b_dh3 *= b_gk_last3[:, None]
            b_dh3 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )
        if K > 192:
            p_q = tl.make_block_ptr(
                q, (K, T), (1, stride_qk), (192, i_t * BT), (64, BT), (0, 1)
            )
            p_w = tl.make_block_ptr(
                w, (K, T), (1, stride_w), (192, i_t * BT), (64, BT), (0, 1)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1))
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if USE_G:
                b_dh4 *= bg_last_exp
                b_q = b_q * b_g_exp[None, :]
            if USE_GK:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + gk_last_base + o_k4, mask=o_k4 < K, other=0.0
                ).to(tl.float32)
                if USE_EXP2:
                    b_gk_last4 = exp2(b_gk_last4)
                else:
                    b_gk_last4 = exp(b_gk_last4)
                b_dh4 *= b_gk_last4[:, None]
            b_dh4 += tl.dot(b_q.to(b_q.dtype), b_do.to(b_q.dtype)) * scale - tl.dot(
                b_w, b_dv.to(b_w.dtype)
            )

    if HAS_SNAPSHOTS:
        if NT > 0:
            snap_slot0 = tl.load(snapshot_slot_by_chunk + boh).to(tl.int64)
            if snap_slot0 >= 0:
                dsnap_base = d_snapshots + (snap_slot0 * HV + i_h) * (K * V)
                p_ds1 = tl.make_block_ptr(
                    dsnap_base,
                    (K, V),
                    (V, 1),
                    (0, i_v * BLOCK_SIZE),
                    (64, BLOCK_SIZE),
                    (1, 0),
                )
                b_dh1 += tl.load(p_ds1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_ds2 = tl.make_block_ptr(
                        dsnap_base,
                        (K, V),
                        (V, 1),
                        (64, i_v * BLOCK_SIZE),
                        (64, BLOCK_SIZE),
                        (1, 0),
                    )
                    b_dh2 += tl.load(p_ds2, boundary_check=(0, 1)).to(tl.float32)
                if K > 128:
                    p_ds3 = tl.make_block_ptr(
                        dsnap_base,
                        (K, V),
                        (V, 1),
                        (128, i_v * BLOCK_SIZE),
                        (64, BLOCK_SIZE),
                        (1, 0),
                    )
                    b_dh3 += tl.load(p_ds3, boundary_check=(0, 1)).to(tl.float32)
                if K > 192:
                    p_ds4 = tl.make_block_ptr(
                        dsnap_base,
                        (K, V),
                        (V, 1),
                        (192, i_v * BLOCK_SIZE),
                        (64, BLOCK_SIZE),
                        (1, 0),
                    )
                    b_dh4 += tl.load(p_ds4, boundary_check=(0, 1)).to(tl.float32)

    p_dh1 = tl.make_block_ptr(
        dhm, (K, V), (V + K, 1), (0, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
    )
    tl.store(p_dh1, b_dh1.to(p_dh1.dtype.element_ty), boundary_check=(0, 1))
    if K > 64:
        p_dh2 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (64, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh2, b_dh2.to(p_dh2.dtype.element_ty), boundary_check=(0, 1))
    if K > 128:
        p_dh3 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (128, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh3, b_dh3.to(p_dh3.dtype.element_ty), boundary_check=(0, 1))
    if K > 192:
        p_dh4 = tl.make_block_ptr(
            dhm, (K, V), (V + K, 1), (192, i_v * BLOCK_SIZE), (64, BLOCK_SIZE), (1, 0)
        )
        tl.store(p_dh4, b_dh4.to(p_dh4.dtype.element_ty), boundary_check=(0, 1))


def chunk_gated_delta_rule_fwd_h_with_snapshots(
    *,
    k: Tensor,
    w: Tensor,
    u: Tensor,
    g: Tensor | None = None,
    gk: Tensor | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    num_snapshots: int = 0,
    chunk_size: int = 64,
    save_new_value: bool = True,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
    use_exp2: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor]:
    """Run FLA `fwd_h` while emitting exact FP32 state snapshots at selected chunk boundaries."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets

    if g is not None and gk is not None:
        raise ValueError(
            "chunk_gated_delta_rule_fwd_h_with_snapshots accepts g or gk, not both"
        )

    batch_size, token_count, num_k_heads, key_dim = k.shape
    num_v_heads = int(u.shape[2])
    value_dim = int(u.shape[-1])
    if num_snapshots <= 0 or (
        snapshot_slot_by_chunk is None and final_snapshot_slot_by_seq is None
    ):
        ensure_blackwell_fwd_h_configs()
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            use_exp2=use_exp2,
        )
        empty_snaps = k.new_empty(
            (0, num_v_heads, key_dim, value_dim), dtype=torch.float32
        )
        return h, v_new, final_state, empty_snaps

    if key_dim > 256:
        raise ValueError(
            f"GDN HLD snapshot kernel supports key_dim <= 256, got {key_dim}"
        )
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        seq_count = int(batch_size)
        num_chunks = triton.cdiv(int(token_count), chunk_size)
        chunk_offsets = None
    else:
        assert chunk_indices is not None
        seq_count = int(cu_seqlens.numel()) - 1
        num_chunks = int(len(chunk_indices))
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)

    h = k.new_empty(batch_size, num_chunks, num_v_heads, key_dim, value_dim)
    final_state = (
        k.new_zeros(seq_count, num_v_heads, key_dim, value_dim, dtype=torch.float32)
        if output_final_state
        else None
    )
    snapshots = k.new_empty(
        (int(num_snapshots), num_v_heads, key_dim, value_dim),
        dtype=torch.float32,
    )
    v_new = torch.empty_like(u) if save_new_value else None

    if snapshot_slot_by_chunk is not None:
        snapshot_slot_by_chunk = snapshot_slot_by_chunk.contiguous()
    if final_snapshot_slot_by_seq is not None:
        final_snapshot_slot_by_seq = final_snapshot_slot_by_seq.contiguous()

    def grid(meta: dict[str, Any]) -> tuple[int, int]:
        return (triton.cdiv(value_dim, meta["BV"]), seq_count * num_v_heads)

    kernel = cast(Any, _chunk_gdr_fwd_kernel_h_snapshot_blockdim64)
    kernel[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        snapshots=snapshots,
        snapshot_slot_by_chunk=snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=int(token_count),
        H=int(num_k_heads),
        HV=int(num_v_heads),
        K=int(key_dim),
        V=int(value_dim),
        BT=int(chunk_size),
        USE_EXP2=use_exp2,
    )
    return h, v_new, final_state, snapshots


def chunk_gated_delta_rule_bwd_dhu_with_snapshots(
    *,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    do: Tensor,
    dv: Tensor,
    g: Tensor | None = None,
    gk: Tensor | None = None,
    h0: Tensor | None = None,
    dht: Tensor | None = None,
    d_snapshots: Tensor | None = None,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    scale: float,
    cu_seqlens: Tensor | None = None,
    chunk_size: int = 64,
    chunk_indices: Tensor | None = None,
    use_exp2: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Run FLA `bwd_dhu` with exact `d_snapshots` injection at chunk boundaries."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
    from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets

    if g is not None and gk is not None:
        raise ValueError(
            "chunk_gated_delta_rule_bwd_dhu_with_snapshots accepts g or gk, not both"
        )

    has_active_snaps = (
        d_snapshots is not None
        and int(d_snapshots.shape[0]) > 0
        and (
            snapshot_slot_by_chunk is not None or final_snapshot_slot_by_seq is not None
        )
    )
    if not has_active_snaps:
        return chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            g=g,
            gk=gk,
            h0=h0,
            dht=dht,
            do=do,
            dv=dv,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            use_exp2=use_exp2,
        )

    assert d_snapshots is not None
    batch_size, token_count, num_k_heads, key_dim = q.shape
    num_v_heads = int(do.shape[2])
    value_dim = int(do.shape[-1])
    if key_dim > 256:
        raise ValueError(
            f"GDN HLD backward snapshot kernel supports key_dim <= 256, got {key_dim}"
        )

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        seq_count = int(batch_size)
        num_chunks = triton.cdiv(int(token_count), chunk_size)
        chunk_offsets = None
    else:
        assert chunk_indices is not None
        seq_count = int(cu_seqlens.numel()) - 1
        num_chunks = int(len(chunk_indices))
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, chunk_size)

    dh = q.new_empty(batch_size, num_chunks, num_v_heads, key_dim, value_dim)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)
    d_snapshots_f32 = d_snapshots.contiguous().float()
    if snapshot_slot_by_chunk is not None:
        snapshot_slot_by_chunk = snapshot_slot_by_chunk.contiguous()
    if final_snapshot_slot_by_seq is not None:
        final_snapshot_slot_by_seq = final_snapshot_slot_by_seq.contiguous()

    def grid(meta: dict[str, Any]) -> tuple[int, int]:
        return (triton.cdiv(value_dim, meta["BV"]), seq_count * num_v_heads)

    kernel = cast(Any, _chunk_gdr_bwd_kernel_dhu_snapshot_blockdim64)
    kernel[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        dht=dht,
        dh0=dh0,
        d_snapshots=d_snapshots_f32,
        snapshot_slot_by_chunk=snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=int(token_count),
        H=int(num_k_heads),
        HV=int(num_v_heads),
        K=int(key_dim),
        V=int(value_dim),
        BT=int(chunk_size),
        USE_EXP2=use_exp2,
    )
    return dh, dh0, dv2


def pre_process_bwd_summary_with_snapshots(
    *,
    q: Tensor,
    k: Tensor,
    w: Tensor,
    g: Tensor | None = None,
    gk: Tensor | None = None,
    do: Tensor,
    dv: Tensor,
    d_snapshots: Tensor,
    snapshot_slot_by_chunk: Tensor | None,
    final_snapshot_slot_by_seq: Tensor | None,
    cu_seqlens: Tensor | None,
    scale: float,
    chunk_size: int = 64,
    use_exp2: bool = False,
    fill_transition: bool = True,
) -> Tensor:
    """Compute CP backward summaries `[N, HV, K, V+K]` (or `[HV, K, V+K]`) with `d_snapshots`."""
    from fla.ops.utils import prepare_chunk_offsets

    from .fla_cp_kernels import fill_summary_transition

    if g is not None and gk is not None:
        raise ValueError(
            "pre_process_bwd_summary_with_snapshots accepts g or gk, not both"
        )

    _, token_count, num_k_heads, key_dim = q.shape
    num_v_heads = int(do.shape[2])
    value_dim = int(do.shape[-1])
    sequence_count = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    summary_shape = (
        (num_v_heads, key_dim, value_dim + key_dim)
        if cu_seqlens is None
        else (sequence_count, num_v_heads, key_dim, value_dim + key_dim)
    )
    summary = q.new_zeros(*summary_shape, dtype=torch.float32)
    chunk_offsets = (
        prepare_chunk_offsets(cu_seqlens, chunk_size)
        if cu_seqlens is not None
        else None
    )
    d_snapshots_f32 = d_snapshots.contiguous().float()
    if snapshot_slot_by_chunk is not None:
        snapshot_slot_by_chunk = snapshot_slot_by_chunk.contiguous()
    if final_snapshot_slot_by_seq is not None:
        final_snapshot_slot_by_seq = final_snapshot_slot_by_seq.contiguous()

    block_size = 32 if key_dim <= 64 else 64
    grid = (
        triton.cdiv(value_dim, block_size),
        num_v_heads,
        sequence_count,
    )
    kernel = cast(Any, _pre_process_bwd_summary_snapshot_kernel)
    kernel[grid](
        q=q,
        k=k,
        w=w,
        g=g,
        gk=gk,
        do=do,
        dhm=summary,
        dv=dv,
        d_snapshots=d_snapshots_f32,
        snapshot_slot_by_chunk=snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=int(token_count),
        H=int(num_k_heads),
        HV=int(num_v_heads),
        K=int(key_dim),
        V=int(value_dim),
        BT=int(chunk_size),
        BLOCK_SIZE=block_size,
        USE_EXP2=use_exp2,
    )
    if fill_transition:
        if g is None:
            raise ValueError(
                "fill_transition=True requires scalar gate g; set fill_transition=False for gk"
            )
        fill_summary_transition(
            summary, k=k, w=w, g=g, cu_seqlens=cu_seqlens, reverse=True
        )
    return summary


class _UnifiedChunkGatedDeltaRuleWithSnapshots(torch.autograd.Function):
    """Local-bucket FLA gated-delta recurrence with fused chunk-boundary FP32 snapshots."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        scale: float,
        initial_state: Tensor | None,
        output_final_state: bool,
        cu_seqlens: Tensor | None,
        cu_seqlens_cpu: Tensor | None,
        snapshot_slot_by_chunk: Tensor | None,
        final_snapshot_slot_by_seq: Tensor | None,
        num_snapshots: int,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.gated_delta_rule import chunk as fla_gdr_chunk
        from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
        from fla.ops.utils import prepare_chunk_indices

        from ..segmented_gdn import _ACTIVE as native_gdn_reductions_active

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        if initial_state is not None:
            initial_state = initial_state.contiguous()
        if cu_seqlens is not None:
            cu_seqlens = cu_seqlens.contiguous()

        chunk_local_cumsum = cast(Any, fla_gdr_chunk.chunk_local_cumsum)
        chunk_gated_delta_rule_fwd_intra_any = cast(
            Any, chunk_gated_delta_rule_fwd_intra
        )
        chunk_fwd_o_any = cast(Any, chunk_fwd_o)

        device_ctx = torch.cuda.device(q.device) if q.is_cuda else nullcontext()
        with device_ctx:
            chunk_indices = (
                prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
                if cu_seqlens is not None
                else None
            )
            g_c = chunk_local_cumsum(
                g,
                chunk_size=64,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            w, u, a_mat = chunk_gated_delta_rule_fwd_intra_any(
                k=k,
                v=v,
                g=g_c,
                beta=beta,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_exp2=False,
            )
            h, v_new, final_state, snapshots = (
                chunk_gated_delta_rule_fwd_h_with_snapshots(
                    k=k,
                    w=w,
                    u=u,
                    g=g_c,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    snapshot_slot_by_chunk=snapshot_slot_by_chunk,
                    final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
                    num_snapshots=int(num_snapshots),
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    use_exp2=False,
                )
            )
            o = chunk_fwd_o_any(
                q=q,
                k=k,
                v=v_new,
                h=h,
                g=g_c,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_exp2=False,
            )

        ctx.save_for_backward(
            q,
            k,
            v,
            g_c,
            beta,
            a_mat,
            initial_state,
            cu_seqlens,
            chunk_indices,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        )
        ctx.scale = scale
        ctx._art_native_gdn_reductions = native_gdn_reductions_active.get()
        return o.to(q.dtype), final_state, snapshots

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx: Any, *grad_outputs: Tensor | None) -> tuple[Any, ...]:
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
        from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local
        from fla.ops.gated_delta_rule import chunk as fla_gdr_chunk
        from fla.ops.gated_delta_rule.wy_fast import (
            prepare_wy_repr_bwd,
            recompute_w_u_fwd,
        )

        from ..segmented_gdn import _ACTIVE as native_gdn_reductions_active

        (
            q,
            k,
            v,
            g_c,
            beta,
            a_mat,
            init_s,
            cu_sl,
            c_idx,
            snapshot_slot_by_chunk,
            final_snapshot_slot_by_seq,
        ) = ctx.saved_tensors
        do = grad_outputs[0]
        if do is None:
            do = v.new_zeros(v.shape)
        else:
            do = do.contiguous()
        dht = grad_outputs[1]
        if dht is not None:
            dht = dht.contiguous()
        d_snapshots = grad_outputs[2]
        if d_snapshots is not None:
            d_snapshots = d_snapshots.contiguous()

        chunk_local_cumsum = cast(Any, fla_gdr_chunk.chunk_local_cumsum)
        recompute_w_u_fwd_any = cast(Any, recompute_w_u_fwd)
        chunk_bwd_dv_local_any = cast(Any, chunk_bwd_dv_local)
        chunk_bwd_dqkwg_any = cast(Any, chunk_bwd_dqkwg)
        prepare_wy_repr_bwd_any = cast(Any, prepare_wy_repr_bwd)

        token = native_gdn_reductions_active.set(
            getattr(ctx, "_art_native_gdn_reductions", False)
        )
        device_ctx = torch.cuda.device(q.device) if q.is_cuda else nullcontext()
        ensure_blackwell_fwd_h_configs()
        ensure_tilelang_varlen_bwd()
        try:
            with device_ctx:
                w, u = recompute_w_u_fwd_any(
                    k=k,
                    v=v,
                    beta=beta,
                    A=a_mat,
                    g=g_c,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    g=g_c,
                    initial_state=init_s,
                    output_final_state=False,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                dv_local = chunk_bwd_dv_local_any(
                    q=q,
                    k=k,
                    g=g_c,
                    do=do,
                    scale=ctx.scale,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu_with_snapshots(
                    q=q,
                    k=k,
                    w=w,
                    g=g_c,
                    h0=init_s,
                    dht=dht,
                    d_snapshots=d_snapshots,
                    snapshot_slot_by_chunk=snapshot_slot_by_chunk,
                    final_snapshot_slot_by_seq=final_snapshot_slot_by_seq,
                    do=do,
                    dv=dv_local,
                    scale=ctx.scale,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                dq, dk, dw, dg = chunk_bwd_dqkwg_any(
                    q=q,
                    k=k,
                    v=v_new,
                    w=w,
                    g=g_c,
                    h=h,
                    dv=dv,
                    do=do,
                    dh=dh,
                    scale=ctx.scale,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                dk2, dv, db, dg2 = prepare_wy_repr_bwd_any(
                    k=k,
                    v=v,
                    beta=beta,
                    g=g_c,
                    A=a_mat,
                    dw=dw,
                    du=dv,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                    use_exp2=False,
                )
                dk.add_(dk2)
                dg.add_(dg2)
                dg = chunk_local_cumsum(
                    dg,
                    chunk_size=64,
                    reverse=True,
                    cu_seqlens=cu_sl,
                    chunk_indices=c_idx,
                )
        finally:
            native_gdn_reductions_active.reset(token)
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(g_c),
            db.to(beta),
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunk_gated_delta_rule_with_snapshots(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    scale: float | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: Tensor | None = None,
    cu_seqlens_cpu: Tensor | None = None,
    snapshot_slot_by_chunk: Tensor | None = None,
    final_snapshot_slot_by_seq: Tensor | None = None,
    num_snapshots: int = 0,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Run local FLA gated-delta recurrence returning `(out, final_state, snapshots)`."""
    ensure_blackwell_fwd_h_configs()
    ensure_tilelang_varlen_bwd()
    if scale is None:
        scale = float(k.shape[-1] ** -0.5)
    if initial_state is not None and not initial_state.is_contiguous():
        initial_state = initial_state.contiguous()
    return _UnifiedChunkGatedDeltaRuleWithSnapshots.apply(
        q,
        k,
        v,
        g,
        beta,
        float(scale),
        initial_state,
        bool(output_final_state),
        cu_seqlens,
        cu_seqlens_cpu,
        snapshot_slot_by_chunk,
        final_snapshot_slot_by_seq,
        int(num_snapshots),
    )
