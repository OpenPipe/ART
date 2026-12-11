"""Single-Pass mHC, MoE, CED Checkpoint Carrier, and mHC Offload for DeepSeek-V4.1-Flash.

Implements:
  - `Dsv41RMSNorm`: FP32 RMSNorm with `eps=1e-20` matching `dsv41_ref/inference/model.py`.
  - `Dsv41HyperConnection`: exact Single-Pass mHC (`hc_mult=4`, `hc_sinkhorn_iters=20`,
    `hc_eps=1e-6`, `norm_eps=1e-20`, NO `hc_head`).
  - `Dsv41Router`: FP32 `sqrtsoftplus` scoring, `e_score_correction_bias`, Stage 2 VL
    `bias_vl` hook, `norm_topk_prob=True`, `routed_scaling_factor=1.5`, and `uint16`
    R3 routing replay (`40L x top-6 x 384E`).
  - `Dsv41SharedExpertMLP` & `Dsv41MoELayer`: `swiglu_limit=10.0` FP32 clamping on
    BOTH routed experts (`FrozenMxfp4TEGroupedMLP`) and shared experts.
  - `Dsv41TransformerLayer` & `Dsv41FinalNorm`: carries `(hidden_states, pre_mix,
    compress_kv)` explicitly across checkpointed layer boundaries so `full/uniform/1`
    recompute preserves exact gradients from Layers `21..39` back through Layer `20`'s
    `compress_kv` into Layers `0..19` encoder LoRA adapters!
  - `Dsv41MhcOffloadController`: pinned-host offload for the earliest `K` four-stream
    boundary layers (`K=24` on compact-HBM `8xH200`, `K=12` on high-HBM `4xB300`,
    dynamically gated to `0` on short microbatches).
  - `Dsv41Model`: full pure-PyTorch end-to-end model built from the exact same
    `Dsv41TransformerLayer` stack (used for mini-config CPU tests and GPU reference
    parity tests).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
import os
from typing import Any, Literal, cast
import weakref

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from art.megatron.dsv41.attention import (
    Dsv41Attention,
    Dsv41ContextParallelInfo,
    Dsv41PrefixTreeState,
    Dsv41SharedContext,
)
from art.megatron.dsv41.engram import (
    Dsv41Engram,
    EngramLayout,
    EngramPrefetchManager,
    EngramRecomputeCache,
    HostEngramTable,
    dsv41_async_engram_enabled,
    get_shared_engram_recompute_cache,
    set_shared_engram_recompute_cache,
)
from art.megatron.dsv41.mxfp4_experts import (
    DEFAULT_SWIGLU_LIMIT,
    Dsv41MoeTailCache,
    FrozenMxfp4TEGroupedMLP,
    apply_swiglu_with_limit,
    dsv41_fused_swiglu_enabled,
    dsv41_moe_tail_cache_enabled,
    get_active_moe_tail_context,
    is_moe_tail_combine_skip_active,
    is_moe_tail_recompute_skip_active,
    mark_moe_tail_fc2_skipped,
    moe_tail_recompute_skip_scope,
    replace_forward_value,
)
from art.megatron.dsv41.spec import Dsv41Config
from art.megatron.hc_post import HcPostFn as _HcPostFn  # noqa: F401
from art.megatron.hc_post import hc_post_fp32

try:  # pragma: no cover - optional on CPU-only macOS hosts
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = cast(Any, None)
    tl = cast(Any, None)
    _libdevice = cast(Any, None)
    _HAS_TRITON = False

DSV41_FUSED_MHC_ENV = "ART_DSV41_FUSED_MHC"
DSV41_AC_MODE_ENV = "ART_DSV41_AC_MODE"
DSV41_MHC_OFFLOAD_LAYERS_ENV = "ART_DSV41_MHC_OFFLOAD_LAYERS"
DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_COMPACT_HBM = 24  # 8xH200 (<= 160 GiB)
DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_HIGH_HBM = 12  # 4xB300 (> 160 GiB)
_COMPACT_HBM_BYTES_THRESHOLD = 160 * (1024**3)
_SHORT_MICROBATCH_MIN_BYTES = 64 * (1024**2)  # 64 MiB (~1600 tokens per rank)
_AUTO_MIN_NUM_LAYERS = 16
_OFF_VALUES = frozenset({"0", "false", "no", "off", "none"})
_AUTO_VALUES = frozenset({"", "auto"})
_AC_SAFETY_MARGIN_BYTES = 15 * (1024**3)  # 15 GiB strict HBM safety margin
_LONG_CONTEXT_FULL_AC_GLOBAL_SEQ = 80_000  # >80K (incl. 262K) forces full AC + offload

Dsv41AcMode = Literal["auto", "full", "selective"]
Dsv41LayerAcMode = Literal["full", "attn_only", "none"]


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in _OFF_VALUES


def dsv41_fused_mhc_enabled() -> bool:
    """Return True when fused Triton mHC + Sinkhorn + RMSNorm kernels are enabled."""
    return _env_flag(DSV41_FUSED_MHC_ENV, default=True)


def parse_dsv41_ac_mode(raw: str | None = None) -> Dsv41AcMode:
    """Parse `ART_DSV41_AC_MODE` (`full` | `auto` | `selective`, default `full`)."""
    val = os.environ.get(DSV41_AC_MODE_ENV, "full") if raw is None else raw
    cleaned = val.strip().lower()
    if cleaned in ("", "full"):
        return "full"
    if cleaned == "auto":
        return "auto"
    if cleaned == "selective":
        return "selective"
    raise ValueError(
        f"{DSV41_AC_MODE_ENV} must be one of 'auto', 'full', or 'selective', got {val!r}"
    )


if _HAS_TRITON:  # pragma: no cover - CUDA fast path

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D,
        eps,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            tl.store(rstd_ptr + row, rstd)
            y = w * (x * rstd)
            tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
        else:
            sum_x2 = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                sum_x2 += tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(sum_x2 / D + eps)
            tl.store(rstd_ptr + row, rstd)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                y = w * (x * rstd)
                tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        D,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * D
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_w = dy * w
            coeff = tl.sum(dy_w * x, axis=0) * (rstd * rstd) / D
            dx = rstd * (dy_w - coeff * x)
            tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        else:
            dot = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(dy * w * x, axis=0)
            coeff = dot * (rstd * rstd) / D
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                dx = rstd * (dy * w - coeff * x)
                tl.store(
                    dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                )

    @triton.jit
    def _rmsnorm_bwd_dx_dw_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        N,
        D,
        num_groups,
        NEED_DX: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        gid = tl.program_id(0).to(tl.int64)
        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
            for row in range(gid, N, num_groups):
                base = row * D
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                acc_dw += dy * (x * rstd)
                if NEED_DX:
                    dy_w = dy * w
                    coeff = tl.sum(dy_w * x, axis=0) * (rstd * rstd) / D
                    dx = rstd * (dy_w - coeff * x)
                    tl.store(
                        dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                    )
            tl.store(partial_dw_ptr + gid * D + offs, acc_dw, mask=mask)
        else:
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
                for row in range(gid, N, num_groups):
                    base = row * D
                    rstd = tl.load(rstd_ptr + row).to(tl.float32)
                    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    acc_dw += dy * (x * rstd)
                tl.store(partial_dw_ptr + gid * D + offs, acc_dw, mask=mask)

    @triton.jit
    def _hc_mix_proj_fwd_kernel(
        x_ptr,
        fn_ptr,
        raw_ptr,
        rsqrt_ptr,
        N,
        in_dim,
        out_dim,
        norm_eps,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_o = tl.arange(0, BLOCK_O).to(tl.int64)
        mask_m = offs_m < N
        mask_o = offs_o < out_dim

        acc = tl.zeros([BLOCK_M, BLOCK_O], dtype=tl.float32)
        sum_x2 = tl.zeros([BLOCK_M], dtype=tl.float32)
        for k0 in range(0, in_dim, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
            mask_k = offs_k < in_dim
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * in_dim + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            fn_t_tile = tl.load(
                fn_ptr + offs_o[None, :] * in_dim + offs_k[:, None],
                mask=mask_k[:, None] & mask_o[None, :],
                other=0.0,
            ).to(tl.float32)
            sum_x2 += tl.sum(x_tile * x_tile, axis=1)
            acc += tl.dot(x_tile, fn_t_tile, input_precision="ieee")

        r = tl.rsqrt(sum_x2 / in_dim + norm_eps)
        tl.store(rsqrt_ptr + offs_m, r, mask=mask_m)
        raw_tile = acc * r[:, None]
        tl.store(
            raw_ptr + offs_m[:, None] * out_dim + offs_o[None, :],
            raw_tile,
            mask=mask_m[:, None] & mask_o[None, :],
        )

    @triton.jit
    def _hc_mix_proj_bwd_dx_kernel(
        x_ptr,
        fn_ptr,
        gc_r_ptr,
        coeff_ptr,
        dx_ptr,
        N,
        in_dim,
        out_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_O: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        offs_o = tl.arange(0, BLOCK_O).to(tl.int64)
        mask_m = offs_m < N
        mask_k = offs_k < in_dim
        mask_o = offs_o < out_dim

        gc_r = tl.load(
            gc_r_ptr + offs_m[:, None] * out_dim + offs_o[None, :],
            mask=mask_m[:, None] & mask_o[None, :],
            other=0.0,
        ).to(tl.float32)
        fn_tile = tl.load(
            fn_ptr + offs_o[:, None] * in_dim + offs_k[None, :],
            mask=mask_o[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        dxf = tl.dot(gc_r, fn_tile, input_precision="ieee")
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * in_dim + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        coeff = tl.load(coeff_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        dxf = dxf - coeff[:, None] * x_tile
        tl.store(
            dx_ptr + offs_m[:, None] * in_dim + offs_k[None, :],
            dxf.to(dx_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _sinkhorn4_step(
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
        eps,
    ):
        # Row normalize (dim=-1)
        ir0 = 1.0 / (c00 + c01 + c02 + c03 + eps)
        ir1 = 1.0 / (c10 + c11 + c12 + c13 + eps)
        ir2 = 1.0 / (c20 + c21 + c22 + c23 + eps)
        ir3 = 1.0 / (c30 + c31 + c32 + c33 + eps)
        c00 = c00 * ir0
        c01 = c01 * ir0
        c02 = c02 * ir0
        c03 = c03 * ir0
        c10 = c10 * ir1
        c11 = c11 * ir1
        c12 = c12 * ir1
        c13 = c13 * ir1
        c20 = c20 * ir2
        c21 = c21 * ir2
        c22 = c22 * ir2
        c23 = c23 * ir2
        c30 = c30 * ir3
        c31 = c31 * ir3
        c32 = c32 * ir3
        c33 = c33 * ir3
        # Col normalize (dim=-2)
        ic0 = 1.0 / (c00 + c10 + c20 + c30 + eps)
        ic1 = 1.0 / (c01 + c11 + c21 + c31 + eps)
        ic2 = 1.0 / (c02 + c12 + c22 + c32 + eps)
        ic3 = 1.0 / (c03 + c13 + c23 + c33 + eps)
        return (
            c00 * ic0,
            c01 * ic1,
            c02 * ic2,
            c03 * ic3,
            c10 * ic0,
            c11 * ic1,
            c12 * ic2,
            c13 * ic3,
            c20 * ic0,
            c21 * ic1,
            c22 * ic2,
            c23 * ic3,
            c30 * ic0,
            c31 * ic1,
            c32 * ic2,
            c33 * ic3,
        )

    @triton.jit
    def _sinkhorn4_bwd_step(
        c00,
        c01,
        c02,
        c03,
        c10,
        c11,
        c12,
        c13,
        c20,
        c21,
        c22,
        c23,
        c30,
        c31,
        c32,
        c33,
        g00,
        g01,
        g02,
        g03,
        g10,
        g11,
        g12,
        g13,
        g20,
        g21,
        g22,
        g23,
        g30,
        g31,
        g32,
        g33,
        eps,
    ):
        # Recompute row norm -> R, col norm -> Y
        ir0 = 1.0 / (c00 + c01 + c02 + c03 + eps)
        ir1 = 1.0 / (c10 + c11 + c12 + c13 + eps)
        ir2 = 1.0 / (c20 + c21 + c22 + c23 + eps)
        ir3 = 1.0 / (c30 + c31 + c32 + c33 + eps)
        r00 = c00 * ir0
        r01 = c01 * ir0
        r02 = c02 * ir0
        r03 = c03 * ir0
        r10 = c10 * ir1
        r11 = c11 * ir1
        r12 = c12 * ir1
        r13 = c13 * ir1
        r20 = c20 * ir2
        r21 = c21 * ir2
        r22 = c22 * ir2
        r23 = c23 * ir2
        r30 = c30 * ir3
        r31 = c31 * ir3
        r32 = c32 * ir3
        r33 = c33 * ir3

        ic0 = 1.0 / (r00 + r10 + r20 + r30 + eps)
        ic1 = 1.0 / (r01 + r11 + r21 + r31 + eps)
        ic2 = 1.0 / (r02 + r12 + r22 + r32 + eps)
        ic3 = 1.0 / (r03 + r13 + r23 + r33 + eps)
        y00 = r00 * ic0
        y01 = r01 * ic1
        y02 = r02 * ic2
        y03 = r03 * ic3
        y10 = r10 * ic0
        y11 = r11 * ic1
        y12 = r12 * ic2
        y13 = r13 * ic3
        y20 = r20 * ic0
        y21 = r21 * ic1
        y22 = r22 * ic2
        y23 = r23 * ic3
        y30 = r30 * ic0
        y31 = r31 * ic1
        y32 = r32 * ic2
        y33 = r33 * ic3

        # Backward through col norm
        dc0 = g00 * y00 + g10 * y10 + g20 * y20 + g30 * y30
        dc1 = g01 * y01 + g11 * y11 + g21 * y21 + g31 * y31
        dc2 = g02 * y02 + g12 * y12 + g22 * y22 + g32 * y32
        dc3 = g03 * y03 + g13 * y13 + g23 * y23 + g33 * y33
        g00 = (g00 - dc0) * ic0
        g10 = (g10 - dc0) * ic0
        g20 = (g20 - dc0) * ic0
        g30 = (g30 - dc0) * ic0
        g01 = (g01 - dc1) * ic1
        g11 = (g11 - dc1) * ic1
        g21 = (g21 - dc1) * ic1
        g31 = (g31 - dc1) * ic1
        g02 = (g02 - dc2) * ic2
        g12 = (g12 - dc2) * ic2
        g22 = (g22 - dc2) * ic2
        g32 = (g32 - dc2) * ic2
        g03 = (g03 - dc3) * ic3
        g13 = (g13 - dc3) * ic3
        g23 = (g23 - dc3) * ic3
        g33 = (g33 - dc3) * ic3

        # Backward through row norm
        dr0 = g00 * r00 + g01 * r01 + g02 * r02 + g03 * r03
        dr1 = g10 * r10 + g11 * r11 + g12 * r12 + g13 * r13
        dr2 = g20 * r20 + g21 * r21 + g22 * r22 + g23 * r23
        dr3 = g30 * r30 + g31 * r31 + g32 * r32 + g33 * r33
        return (
            (g00 - dr0) * ir0,
            (g01 - dr0) * ir0,
            (g02 - dr0) * ir0,
            (g03 - dr0) * ir0,
            (g10 - dr1) * ir1,
            (g11 - dr1) * ir1,
            (g12 - dr1) * ir1,
            (g13 - dr1) * ir1,
            (g20 - dr2) * ir2,
            (g21 - dr2) * ir2,
            (g22 - dr2) * ir2,
            (g23 - dr2) * ir2,
            (g30 - dr3) * ir3,
            (g31 - dr3) * ir3,
            (g32 - dr3) * ir3,
            (g33 - dr3) * ir3,
        )

    @triton.jit
    def _fused_sinkhorn4_mixes_fwd_kernel(
        raw_ptr,
        base_ptr,
        scale_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        N,
        hc_eps,
        N_STEPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < N
        base_raw = offs * 24

        s_pre = tl.load(scale_ptr + 0).to(tl.float32)
        s_post = tl.load(scale_ptr + 1).to(tl.float32)
        s_comb = tl.load(scale_ptr + 2).to(tl.float32)

        # pre [N, 4]
        for j in tl.static_range(4):
            r = tl.load(raw_ptr + base_raw + j, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(base_ptr + j).to(tl.float32)
            p = tl.sigmoid(r * s_pre + b) + hc_eps
            tl.store(pre_ptr + offs * 4 + j, p, mask=mask)

        # post [N, 4]
        for j in tl.static_range(4):
            r = tl.load(raw_ptr + base_raw + 4 + j, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(base_ptr + 4 + j).to(tl.float32)
            q = 2.0 * tl.sigmoid(r * s_post + b)
            tl.store(post_ptr + offs * 4 + j, q, mask=mask)

        # comb [N, 4, 4] in 16 FP32 registers per token
        z00 = tl.load(raw_ptr + base_raw + 8, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 8
        )
        z01 = tl.load(raw_ptr + base_raw + 9, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 9
        )
        z02 = tl.load(raw_ptr + base_raw + 10, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 10
        )
        z03 = tl.load(raw_ptr + base_raw + 11, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 11
        )
        z10 = tl.load(raw_ptr + base_raw + 12, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 12
        )
        z11 = tl.load(raw_ptr + base_raw + 13, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 13
        )
        z12 = tl.load(raw_ptr + base_raw + 14, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 14
        )
        z13 = tl.load(raw_ptr + base_raw + 15, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 15
        )
        z20 = tl.load(raw_ptr + base_raw + 16, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 16
        )
        z21 = tl.load(raw_ptr + base_raw + 17, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 17
        )
        z22 = tl.load(raw_ptr + base_raw + 18, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 18
        )
        z23 = tl.load(raw_ptr + base_raw + 19, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 19
        )
        z30 = tl.load(raw_ptr + base_raw + 20, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 20
        )
        z31 = tl.load(raw_ptr + base_raw + 21, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 21
        )
        z32 = tl.load(raw_ptr + base_raw + 22, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 22
        )
        z33 = tl.load(raw_ptr + base_raw + 23, mask=mask, other=0.0) * s_comb + tl.load(
            base_ptr + 23
        )

        # Row-wise softmax + hc_eps
        m0 = tl.maximum(tl.maximum(z00, z01), tl.maximum(z02, z03))
        m1 = tl.maximum(tl.maximum(z10, z11), tl.maximum(z12, z13))
        m2 = tl.maximum(tl.maximum(z20, z21), tl.maximum(z22, z23))
        m3 = tl.maximum(tl.maximum(z30, z31), tl.maximum(z32, z33))
        e00 = tl.exp(z00 - m0)
        e01 = tl.exp(z01 - m0)
        e02 = tl.exp(z02 - m0)
        e03 = tl.exp(z03 - m0)
        e10 = tl.exp(z10 - m1)
        e11 = tl.exp(z11 - m1)
        e12 = tl.exp(z12 - m1)
        e13 = tl.exp(z13 - m1)
        e20 = tl.exp(z20 - m2)
        e21 = tl.exp(z21 - m2)
        e22 = tl.exp(z22 - m2)
        e23 = tl.exp(z23 - m2)
        e30 = tl.exp(z30 - m3)
        e31 = tl.exp(z31 - m3)
        e32 = tl.exp(z32 - m3)
        e33 = tl.exp(z33 - m3)
        is0 = 1.0 / (e00 + e01 + e02 + e03)
        is1 = 1.0 / (e10 + e11 + e12 + e13)
        is2 = 1.0 / (e20 + e21 + e22 + e23)
        is3 = 1.0 / (e30 + e31 + e32 + e33)
        c00 = e00 * is0 + hc_eps
        c01 = e01 * is0 + hc_eps
        c02 = e02 * is0 + hc_eps
        c03 = e03 * is0 + hc_eps
        c10 = e10 * is1 + hc_eps
        c11 = e11 * is1 + hc_eps
        c12 = e12 * is1 + hc_eps
        c13 = e13 * is1 + hc_eps
        c20 = e20 * is2 + hc_eps
        c21 = e21 * is2 + hc_eps
        c22 = e22 * is2 + hc_eps
        c23 = e23 * is2 + hc_eps
        c30 = e30 * is3 + hc_eps
        c31 = e31 * is3 + hc_eps
        c32 = e32 * is3 + hc_eps
        c33 = e33 * is3 + hc_eps

        # Initial column norm (iter 0)
        ic0 = 1.0 / (c00 + c10 + c20 + c30 + hc_eps)
        ic1 = 1.0 / (c01 + c11 + c21 + c31 + hc_eps)
        ic2 = 1.0 / (c02 + c12 + c22 + c32 + hc_eps)
        ic3 = 1.0 / (c03 + c13 + c23 + c33 + hc_eps)
        c00 = c00 * ic0
        c01 = c01 * ic1
        c02 = c02 * ic2
        c03 = c03 * ic3
        c10 = c10 * ic0
        c11 = c11 * ic1
        c12 = c12 * ic2
        c13 = c13 * ic3
        c20 = c20 * ic0
        c21 = c21 * ic1
        c22 = c22 * ic2
        c23 = c23 * ic3
        c30 = c30 * ic0
        c31 = c31 * ic1
        c32 = c32 * ic2
        c33 = c33 * ic3

        for _ in range(N_STEPS):
            (
                c00,
                c01,
                c02,
                c03,
                c10,
                c11,
                c12,
                c13,
                c20,
                c21,
                c22,
                c23,
                c30,
                c31,
                c32,
                c33,
            ) = _sinkhorn4_step(
                c00,
                c01,
                c02,
                c03,
                c10,
                c11,
                c12,
                c13,
                c20,
                c21,
                c22,
                c23,
                c30,
                c31,
                c32,
                c33,
                hc_eps,
            )

        base_c = offs * 16
        tl.store(comb_ptr + base_c + 0, c00, mask=mask)
        tl.store(comb_ptr + base_c + 1, c01, mask=mask)
        tl.store(comb_ptr + base_c + 2, c02, mask=mask)
        tl.store(comb_ptr + base_c + 3, c03, mask=mask)
        tl.store(comb_ptr + base_c + 4, c10, mask=mask)
        tl.store(comb_ptr + base_c + 5, c11, mask=mask)
        tl.store(comb_ptr + base_c + 6, c12, mask=mask)
        tl.store(comb_ptr + base_c + 7, c13, mask=mask)
        tl.store(comb_ptr + base_c + 8, c20, mask=mask)
        tl.store(comb_ptr + base_c + 9, c21, mask=mask)
        tl.store(comb_ptr + base_c + 10, c22, mask=mask)
        tl.store(comb_ptr + base_c + 11, c23, mask=mask)
        tl.store(comb_ptr + base_c + 12, c30, mask=mask)
        tl.store(comb_ptr + base_c + 13, c31, mask=mask)
        tl.store(comb_ptr + base_c + 14, c32, mask=mask)
        tl.store(comb_ptr + base_c + 15, c33, mask=mask)

    @triton.jit
    def _fused_sinkhorn4_mixes_bwd_kernel(
        raw_ptr,
        base_ptr,
        scale_ptr,
        g_pre_ptr,
        g_post_ptr,
        g_comb_ptr,
        d_raw_ptr,
        partial_dbase_ptr,
        partial_dscale_ptr,
        N,
        hc_eps,
        HALF_STEPS: tl.constexpr,
        REM_STEPS: tl.constexpr,
        NEEDS_PARAM_GRADS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < N
        base_raw = offs * 24

        s_pre = tl.load(scale_ptr + 0).to(tl.float32)
        s_post = tl.load(scale_ptr + 1).to(tl.float32)
        s_comb = tl.load(scale_ptr + 2).to(tl.float32)

        # pre backward
        ds_pre = tl.zeros([], dtype=tl.float32)
        for j in tl.static_range(4):
            r = tl.load(raw_ptr + base_raw + j, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(base_ptr + j).to(tl.float32)
            gp = tl.load(g_pre_ptr + offs * 4 + j, mask=mask, other=0.0).to(tl.float32)
            p = tl.sigmoid(r * s_pre + b)
            du = tl.where(mask, gp * p * (1.0 - p), 0.0)
            tl.store(d_raw_ptr + base_raw + j, du * s_pre, mask=mask)
            if NEEDS_PARAM_GRADS:
                tl.store(partial_dbase_ptr + pid * 24 + j, tl.sum(du, axis=0))
                ds_pre += tl.sum(du * r, axis=0)

        # post backward
        ds_post = tl.zeros([], dtype=tl.float32)
        for j in tl.static_range(4):
            r = tl.load(raw_ptr + base_raw + 4 + j, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(base_ptr + 4 + j).to(tl.float32)
            gq = tl.load(g_post_ptr + offs * 4 + j, mask=mask, other=0.0).to(tl.float32)
            q = tl.sigmoid(r * s_post + b)
            du = tl.where(mask, 2.0 * gq * q * (1.0 - q), 0.0)
            tl.store(d_raw_ptr + base_raw + 4 + j, du * s_post, mask=mask)
            if NEEDS_PARAM_GRADS:
                tl.store(partial_dbase_ptr + pid * 24 + 4 + j, tl.sum(du, axis=0))
                ds_post += tl.sum(du * r, axis=0)

        # comb backward: recompute C^(1) and midpoint C^(1 + HALF_STEPS) in registers
        r00 = tl.load(raw_ptr + base_raw + 8, mask=mask, other=0.0)
        r01 = tl.load(raw_ptr + base_raw + 9, mask=mask, other=0.0)
        r02 = tl.load(raw_ptr + base_raw + 10, mask=mask, other=0.0)
        r03 = tl.load(raw_ptr + base_raw + 11, mask=mask, other=0.0)
        r10 = tl.load(raw_ptr + base_raw + 12, mask=mask, other=0.0)
        r11 = tl.load(raw_ptr + base_raw + 13, mask=mask, other=0.0)
        r12 = tl.load(raw_ptr + base_raw + 14, mask=mask, other=0.0)
        r13 = tl.load(raw_ptr + base_raw + 15, mask=mask, other=0.0)
        r20 = tl.load(raw_ptr + base_raw + 16, mask=mask, other=0.0)
        r21 = tl.load(raw_ptr + base_raw + 17, mask=mask, other=0.0)
        r22 = tl.load(raw_ptr + base_raw + 18, mask=mask, other=0.0)
        r23 = tl.load(raw_ptr + base_raw + 19, mask=mask, other=0.0)
        r30 = tl.load(raw_ptr + base_raw + 20, mask=mask, other=0.0)
        r31 = tl.load(raw_ptr + base_raw + 21, mask=mask, other=0.0)
        r32 = tl.load(raw_ptr + base_raw + 22, mask=mask, other=0.0)
        r33 = tl.load(raw_ptr + base_raw + 23, mask=mask, other=0.0)

        z00 = r00 * s_comb + tl.load(base_ptr + 8)
        z01 = r01 * s_comb + tl.load(base_ptr + 9)
        z02 = r02 * s_comb + tl.load(base_ptr + 10)
        z03 = r03 * s_comb + tl.load(base_ptr + 11)
        z10 = r10 * s_comb + tl.load(base_ptr + 12)
        z11 = r11 * s_comb + tl.load(base_ptr + 13)
        z12 = r12 * s_comb + tl.load(base_ptr + 14)
        z13 = r13 * s_comb + tl.load(base_ptr + 15)
        z20 = r20 * s_comb + tl.load(base_ptr + 16)
        z21 = r21 * s_comb + tl.load(base_ptr + 17)
        z22 = r22 * s_comb + tl.load(base_ptr + 18)
        z23 = r23 * s_comb + tl.load(base_ptr + 19)
        z30 = r30 * s_comb + tl.load(base_ptr + 20)
        z31 = r31 * s_comb + tl.load(base_ptr + 21)
        z32 = r32 * s_comb + tl.load(base_ptr + 22)
        z33 = r33 * s_comb + tl.load(base_ptr + 23)

        m0 = tl.maximum(tl.maximum(z00, z01), tl.maximum(z02, z03))
        m1 = tl.maximum(tl.maximum(z10, z11), tl.maximum(z12, z13))
        m2 = tl.maximum(tl.maximum(z20, z21), tl.maximum(z22, z23))
        m3 = tl.maximum(tl.maximum(z30, z31), tl.maximum(z32, z33))
        e00 = tl.exp(z00 - m0)
        e01 = tl.exp(z01 - m0)
        e02 = tl.exp(z02 - m0)
        e03 = tl.exp(z03 - m0)
        e10 = tl.exp(z10 - m1)
        e11 = tl.exp(z11 - m1)
        e12 = tl.exp(z12 - m1)
        e13 = tl.exp(z13 - m1)
        e20 = tl.exp(z20 - m2)
        e21 = tl.exp(z21 - m2)
        e22 = tl.exp(z22 - m2)
        e23 = tl.exp(z23 - m2)
        e30 = tl.exp(z30 - m3)
        e31 = tl.exp(z31 - m3)
        e32 = tl.exp(z32 - m3)
        e33 = tl.exp(z33 - m3)
        is0 = 1.0 / (e00 + e01 + e02 + e03)
        is1 = 1.0 / (e10 + e11 + e12 + e13)
        is2 = 1.0 / (e20 + e21 + e22 + e23)
        is3 = 1.0 / (e30 + e31 + e32 + e33)
        p00 = e00 * is0
        p01 = e01 * is0
        p02 = e02 * is0
        p03 = e03 * is0
        p10 = e10 * is1
        p11 = e11 * is1
        p12 = e12 * is1
        p13 = e13 * is1
        p20 = e20 * is2
        p21 = e21 * is2
        p22 = e22 * is2
        p23 = e23 * is2
        p30 = e30 * is3
        p31 = e31 * is3
        p32 = e32 * is3
        p33 = e33 * is3

        # C^(1) = col_norm(P + eps)
        ic0 = 1.0 / (p00 + p10 + p20 + p30 + 5.0 * hc_eps)
        ic1 = 1.0 / (p01 + p11 + p21 + p31 + 5.0 * hc_eps)
        ic2 = 1.0 / (p02 + p12 + p22 + p32 + 5.0 * hc_eps)
        ic3 = 1.0 / (p03 + p13 + p23 + p33 + 5.0 * hc_eps)
        a00 = (p00 + hc_eps) * ic0
        a01 = (p01 + hc_eps) * ic1
        a02 = (p02 + hc_eps) * ic2
        a03 = (p03 + hc_eps) * ic3
        a10 = (p10 + hc_eps) * ic0
        a11 = (p11 + hc_eps) * ic1
        a12 = (p12 + hc_eps) * ic2
        a13 = (p13 + hc_eps) * ic3
        a20 = (p20 + hc_eps) * ic0
        a21 = (p21 + hc_eps) * ic1
        a22 = (p22 + hc_eps) * ic2
        a23 = (p23 + hc_eps) * ic3
        a30 = (p30 + hc_eps) * ic0
        a31 = (p31 + hc_eps) * ic1
        a32 = (p32 + hc_eps) * ic2
        a33 = (p33 + hc_eps) * ic3

        # Midpoint C^(1 + HALF_STEPS)
        b00, b01, b02, b03 = a00, a01, a02, a03
        b10, b11, b12, b13 = a10, a11, a12, a13
        b20, b21, b22, b23 = a20, a21, a22, a23
        b30, b31, b32, b33 = a30, a31, a32, a33
        for _ in range(HALF_STEPS):
            (
                b00,
                b01,
                b02,
                b03,
                b10,
                b11,
                b12,
                b13,
                b20,
                b21,
                b22,
                b23,
                b30,
                b31,
                b32,
                b33,
            ) = _sinkhorn4_step(
                b00,
                b01,
                b02,
                b03,
                b10,
                b11,
                b12,
                b13,
                b20,
                b21,
                b22,
                b23,
                b30,
                b31,
                b32,
                b33,
                hc_eps,
            )

        base_c = offs * 16
        g00 = tl.load(g_comb_ptr + base_c + 0, mask=mask, other=0.0).to(tl.float32)
        g01 = tl.load(g_comb_ptr + base_c + 1, mask=mask, other=0.0).to(tl.float32)
        g02 = tl.load(g_comb_ptr + base_c + 2, mask=mask, other=0.0).to(tl.float32)
        g03 = tl.load(g_comb_ptr + base_c + 3, mask=mask, other=0.0).to(tl.float32)
        g10 = tl.load(g_comb_ptr + base_c + 4, mask=mask, other=0.0).to(tl.float32)
        g11 = tl.load(g_comb_ptr + base_c + 5, mask=mask, other=0.0).to(tl.float32)
        g12 = tl.load(g_comb_ptr + base_c + 6, mask=mask, other=0.0).to(tl.float32)
        g13 = tl.load(g_comb_ptr + base_c + 7, mask=mask, other=0.0).to(tl.float32)
        g20 = tl.load(g_comb_ptr + base_c + 8, mask=mask, other=0.0).to(tl.float32)
        g21 = tl.load(g_comb_ptr + base_c + 9, mask=mask, other=0.0).to(tl.float32)
        g22 = tl.load(g_comb_ptr + base_c + 10, mask=mask, other=0.0).to(tl.float32)
        g23 = tl.load(g_comb_ptr + base_c + 11, mask=mask, other=0.0).to(tl.float32)
        g30 = tl.load(g_comb_ptr + base_c + 12, mask=mask, other=0.0).to(tl.float32)
        g31 = tl.load(g_comb_ptr + base_c + 13, mask=mask, other=0.0).to(tl.float32)
        g32 = tl.load(g_comb_ptr + base_c + 14, mask=mask, other=0.0).to(tl.float32)
        g33 = tl.load(g_comb_ptr + base_c + 15, mask=mask, other=0.0).to(tl.float32)

        # Second half reverse (steps HALF_STEPS + REM_STEPS - 1 down to HALF_STEPS)
        for k in range(REM_STEPS):
            step_idx = REM_STEPS - 1 - k
            c00, c01, c02, c03 = b00, b01, b02, b03
            c10, c11, c12, c13 = b10, b11, b12, b13
            c20, c21, c22, c23 = b20, b21, b22, b23
            c30, c31, c32, c33 = b30, b31, b32, b33
            for _ in range(step_idx):
                (
                    c00,
                    c01,
                    c02,
                    c03,
                    c10,
                    c11,
                    c12,
                    c13,
                    c20,
                    c21,
                    c22,
                    c23,
                    c30,
                    c31,
                    c32,
                    c33,
                ) = _sinkhorn4_step(
                    c00,
                    c01,
                    c02,
                    c03,
                    c10,
                    c11,
                    c12,
                    c13,
                    c20,
                    c21,
                    c22,
                    c23,
                    c30,
                    c31,
                    c32,
                    c33,
                    hc_eps,
                )
            (
                g00,
                g01,
                g02,
                g03,
                g10,
                g11,
                g12,
                g13,
                g20,
                g21,
                g22,
                g23,
                g30,
                g31,
                g32,
                g33,
            ) = _sinkhorn4_bwd_step(
                c00,
                c01,
                c02,
                c03,
                c10,
                c11,
                c12,
                c13,
                c20,
                c21,
                c22,
                c23,
                c30,
                c31,
                c32,
                c33,
                g00,
                g01,
                g02,
                g03,
                g10,
                g11,
                g12,
                g13,
                g20,
                g21,
                g22,
                g23,
                g30,
                g31,
                g32,
                g33,
                hc_eps,
            )

        # First half reverse (steps HALF_STEPS - 1 down to 0)
        for k in range(HALF_STEPS):
            step_idx = HALF_STEPS - 1 - k
            c00, c01, c02, c03 = a00, a01, a02, a03
            c10, c11, c12, c13 = a10, a11, a12, a13
            c20, c21, c22, c23 = a20, a21, a22, a23
            c30, c31, c32, c33 = a30, a31, a32, a33
            for _ in range(step_idx):
                (
                    c00,
                    c01,
                    c02,
                    c03,
                    c10,
                    c11,
                    c12,
                    c13,
                    c20,
                    c21,
                    c22,
                    c23,
                    c30,
                    c31,
                    c32,
                    c33,
                ) = _sinkhorn4_step(
                    c00,
                    c01,
                    c02,
                    c03,
                    c10,
                    c11,
                    c12,
                    c13,
                    c20,
                    c21,
                    c22,
                    c23,
                    c30,
                    c31,
                    c32,
                    c33,
                    hc_eps,
                )
            (
                g00,
                g01,
                g02,
                g03,
                g10,
                g11,
                g12,
                g13,
                g20,
                g21,
                g22,
                g23,
                g30,
                g31,
                g32,
                g33,
            ) = _sinkhorn4_bwd_step(
                c00,
                c01,
                c02,
                c03,
                c10,
                c11,
                c12,
                c13,
                c20,
                c21,
                c22,
                c23,
                c30,
                c31,
                c32,
                c33,
                g00,
                g01,
                g02,
                g03,
                g10,
                g11,
                g12,
                g13,
                g20,
                g21,
                g22,
                g23,
                g30,
                g31,
                g32,
                g33,
                hc_eps,
            )

        # Backward through initial col norm (C^(0) -> C^(1))
        dc0 = g00 * a00 + g10 * a10 + g20 * a20 + g30 * a30
        dc1 = g01 * a01 + g11 * a11 + g21 * a21 + g31 * a31
        dc2 = g02 * a02 + g12 * a12 + g22 * a22 + g32 * a32
        dc3 = g03 * a03 + g13 * a13 + g23 * a23 + g33 * a33
        g00 = (g00 - dc0) * ic0
        g10 = (g10 - dc0) * ic0
        g20 = (g20 - dc0) * ic0
        g30 = (g30 - dc0) * ic0
        g01 = (g01 - dc1) * ic1
        g11 = (g11 - dc1) * ic1
        g21 = (g21 - dc1) * ic1
        g31 = (g31 - dc1) * ic1
        g02 = (g02 - dc2) * ic2
        g12 = (g12 - dc2) * ic2
        g22 = (g22 - dc2) * ic2
        g32 = (g32 - dc2) * ic2
        g03 = (g03 - dc3) * ic3
        g13 = (g13 - dc3) * ic3
        g23 = (g23 - dc3) * ic3
        g33 = (g33 - dc3) * ic3

        # Backward through row-wise softmax (z -> P)
        sm0 = g00 * p00 + g01 * p01 + g02 * p02 + g03 * p03
        sm1 = g10 * p10 + g11 * p11 + g12 * p12 + g13 * p13
        sm2 = g20 * p20 + g21 * p21 + g22 * p22 + g23 * p23
        sm3 = g30 * p30 + g31 * p31 + g32 * p32 + g33 * p33
        dz00 = tl.where(mask, p00 * (g00 - sm0), 0.0)
        dz01 = tl.where(mask, p01 * (g01 - sm0), 0.0)
        dz02 = tl.where(mask, p02 * (g02 - sm0), 0.0)
        dz03 = tl.where(mask, p03 * (g03 - sm0), 0.0)
        dz10 = tl.where(mask, p10 * (g10 - sm1), 0.0)
        dz11 = tl.where(mask, p11 * (g11 - sm1), 0.0)
        dz12 = tl.where(mask, p12 * (g12 - sm1), 0.0)
        dz13 = tl.where(mask, p13 * (g13 - sm1), 0.0)
        dz20 = tl.where(mask, p20 * (g20 - sm2), 0.0)
        dz21 = tl.where(mask, p21 * (g21 - sm2), 0.0)
        dz22 = tl.where(mask, p22 * (g22 - sm2), 0.0)
        dz23 = tl.where(mask, p23 * (g23 - sm2), 0.0)
        dz30 = tl.where(mask, p30 * (g30 - sm3), 0.0)
        dz31 = tl.where(mask, p31 * (g31 - sm3), 0.0)
        dz32 = tl.where(mask, p32 * (g32 - sm3), 0.0)
        dz33 = tl.where(mask, p33 * (g33 - sm3), 0.0)

        tl.store(d_raw_ptr + base_raw + 8, dz00 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 9, dz01 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 10, dz02 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 11, dz03 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 12, dz10 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 13, dz11 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 14, dz12 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 15, dz13 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 16, dz20 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 17, dz21 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 18, dz22 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 19, dz23 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 20, dz30 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 21, dz31 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 22, dz32 * s_comb, mask=mask)
        tl.store(d_raw_ptr + base_raw + 23, dz33 * s_comb, mask=mask)

        if NEEDS_PARAM_GRADS:
            tl.store(partial_dbase_ptr + pid * 24 + 8, tl.sum(dz00, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 9, tl.sum(dz01, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 10, tl.sum(dz02, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 11, tl.sum(dz03, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 12, tl.sum(dz10, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 13, tl.sum(dz11, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 14, tl.sum(dz12, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 15, tl.sum(dz13, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 16, tl.sum(dz20, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 17, tl.sum(dz21, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 18, tl.sum(dz22, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 19, tl.sum(dz23, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 20, tl.sum(dz30, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 21, tl.sum(dz31, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 22, tl.sum(dz32, axis=0))
            tl.store(partial_dbase_ptr + pid * 24 + 23, tl.sum(dz33, axis=0))
            ds_comb = (
                tl.sum(dz00 * r00 + dz01 * r01 + dz02 * r02 + dz03 * r03, axis=0)
                + tl.sum(dz10 * r10 + dz11 * r11 + dz12 * r12 + dz13 * r13, axis=0)
                + tl.sum(dz20 * r20 + dz21 * r21 + dz22 * r22 + dz23 * r23, axis=0)
                + tl.sum(dz30 * r30 + dz31 * r31 + dz32 * r32 + dz33 * r33, axis=0)
            )
            tl.store(partial_dscale_ptr + pid * 3 + 0, ds_pre)
            tl.store(partial_dscale_ptr + pid * 3 + 1, ds_post)
            tl.store(partial_dscale_ptr + pid * 3 + 2, ds_comb)

    @triton.jit
    def _hc4_pre_fwd_kernel(
        x_ptr,
        pre_ptr,
        out_ptr,
        D,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs_d < D
        base_x = n * 4 * D
        p0 = tl.load(pre_ptr + n * 4 + 0).to(tl.float32)
        p1 = tl.load(pre_ptr + n * 4 + 1).to(tl.float32)
        p2 = tl.load(pre_ptr + n * 4 + 2).to(tl.float32)
        p3 = tl.load(pre_ptr + n * 4 + 3).to(tl.float32)
        x0 = tl.load(x_ptr + base_x + 0 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        x1 = tl.load(x_ptr + base_x + 1 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(x_ptr + base_x + 2 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        x3 = tl.load(x_ptr + base_x + 3 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        y = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3
        tl.store(out_ptr + n * D + offs_d, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc4_pre_bwd_kernel(
        x_ptr,
        pre_ptr,
        dy_ptr,
        dx_ptr,
        dpre_ptr,
        D,
        NEED_DX: tl.constexpr,
        NEED_DPRE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        base_x = n * 4 * D
        p0 = tl.load(pre_ptr + n * 4 + 0).to(tl.float32)
        p1 = tl.load(pre_ptr + n * 4 + 1).to(tl.float32)
        p2 = tl.load(pre_ptr + n * 4 + 2).to(tl.float32)
        p3 = tl.load(pre_ptr + n * 4 + 3).to(tl.float32)
        dp0 = tl.zeros([], dtype=tl.float32)
        dp1 = tl.zeros([], dtype=tl.float32)
        dp2 = tl.zeros([], dtype=tl.float32)
        dp3 = tl.zeros([], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            dy = tl.load(dy_ptr + n * D + offs, mask=mask, other=0.0).to(tl.float32)
            if NEED_DX:
                tl.store(
                    dx_ptr + base_x + 0 * D + offs,
                    (p0 * dy).to(dx_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dx_ptr + base_x + 1 * D + offs,
                    (p1 * dy).to(dx_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dx_ptr + base_x + 2 * D + offs,
                    (p2 * dy).to(dx_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dx_ptr + base_x + 3 * D + offs,
                    (p3 * dy).to(dx_ptr.dtype.element_ty),
                    mask=mask,
                )
            if NEED_DPRE:
                x0 = tl.load(x_ptr + base_x + 0 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(x_ptr + base_x + 1 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                x2 = tl.load(x_ptr + base_x + 2 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                x3 = tl.load(x_ptr + base_x + 3 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                dp0 += tl.sum(x0 * dy, axis=0)
                dp1 += tl.sum(x1 * dy, axis=0)
                dp2 += tl.sum(x2 * dy, axis=0)
                dp3 += tl.sum(x3 * dy, axis=0)
        if NEED_DPRE:
            tl.store(dpre_ptr + n * 4 + 0, dp0)
            tl.store(dpre_ptr + n * 4 + 1, dp1)
            tl.store(dpre_ptr + n * 4 + 2, dp2)
            tl.store(dpre_ptr + n * 4 + 3, dp3)

    @triton.jit
    def _hc4_post_fwd_kernel(
        x_ptr,
        res_ptr,
        post_ptr,
        comb_ptr,
        out_ptr,
        D,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs_d < D
        base_r = n * 4 * D
        base_c = n * 16

        po0 = tl.load(post_ptr + n * 4 + 0).to(tl.float32)
        po1 = tl.load(post_ptr + n * 4 + 1).to(tl.float32)
        po2 = tl.load(post_ptr + n * 4 + 2).to(tl.float32)
        po3 = tl.load(post_ptr + n * 4 + 3).to(tl.float32)

        c00 = tl.load(comb_ptr + base_c + 0).to(tl.float32)
        c01 = tl.load(comb_ptr + base_c + 1).to(tl.float32)
        c02 = tl.load(comb_ptr + base_c + 2).to(tl.float32)
        c03 = tl.load(comb_ptr + base_c + 3).to(tl.float32)
        c10 = tl.load(comb_ptr + base_c + 4).to(tl.float32)
        c11 = tl.load(comb_ptr + base_c + 5).to(tl.float32)
        c12 = tl.load(comb_ptr + base_c + 6).to(tl.float32)
        c13 = tl.load(comb_ptr + base_c + 7).to(tl.float32)
        c20 = tl.load(comb_ptr + base_c + 8).to(tl.float32)
        c21 = tl.load(comb_ptr + base_c + 9).to(tl.float32)
        c22 = tl.load(comb_ptr + base_c + 10).to(tl.float32)
        c23 = tl.load(comb_ptr + base_c + 11).to(tl.float32)
        c30 = tl.load(comb_ptr + base_c + 12).to(tl.float32)
        c31 = tl.load(comb_ptr + base_c + 13).to(tl.float32)
        c32 = tl.load(comb_ptr + base_c + 14).to(tl.float32)
        c33 = tl.load(comb_ptr + base_c + 15).to(tl.float32)

        x = tl.load(x_ptr + n * D + offs_d, mask=mask, other=0.0).to(tl.float32)
        r0 = tl.load(res_ptr + base_r + 0 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        r1 = tl.load(res_ptr + base_r + 1 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        r2 = tl.load(res_ptr + base_r + 2 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )
        r3 = tl.load(res_ptr + base_r + 3 * D + offs_d, mask=mask, other=0.0).to(
            tl.float32
        )

        # Match HcPostFn's exact evaluation order: `post * x + matmul(comb.T, res)`.
        # Summing the 4 residual terms first avoids absorbing small `-hc_eps`
        # offsets into a larger `po * x` term when rounding to BF16.
        m0 = _libdevice.fma(
            c30,
            r3,
            _libdevice.fma(
                c20, r2, _libdevice.fma(c10, r1, _libdevice.mul_rn(c00, r0))
            ),
        )
        m1 = _libdevice.fma(
            c31,
            r3,
            _libdevice.fma(
                c21, r2, _libdevice.fma(c11, r1, _libdevice.mul_rn(c01, r0))
            ),
        )
        m2 = _libdevice.fma(
            c32,
            r3,
            _libdevice.fma(
                c22, r2, _libdevice.fma(c12, r1, _libdevice.mul_rn(c02, r0))
            ),
        )
        m3 = _libdevice.fma(
            c33,
            r3,
            _libdevice.fma(
                c23, r2, _libdevice.fma(c13, r1, _libdevice.mul_rn(c03, r0))
            ),
        )
        y0 = _libdevice.add_rn(_libdevice.mul_rn(po0, x), m0)
        y1 = _libdevice.add_rn(_libdevice.mul_rn(po1, x), m1)
        y2 = _libdevice.add_rn(_libdevice.mul_rn(po2, x), m2)
        y3 = _libdevice.add_rn(_libdevice.mul_rn(po3, x), m3)

        tl.store(
            out_ptr + base_r + 0 * D + offs_d,
            y0.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            out_ptr + base_r + 1 * D + offs_d,
            y1.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            out_ptr + base_r + 2 * D + offs_d,
            y2.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            out_ptr + base_r + 3 * D + offs_d,
            y3.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _hc4_post_bwd_kernel(
        x_ptr,
        res_ptr,
        post_ptr,
        comb_ptr,
        dy_ptr,
        dx_ptr,
        dres_ptr,
        dpost_ptr,
        dcomb_ptr,
        D,
        NEED_DX: tl.constexpr,
        NEED_DRES: tl.constexpr,
        NEED_DPOST: tl.constexpr,
        NEED_DCOMB: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        base_r = n * 4 * D
        base_c = n * 16

        po0 = tl.load(post_ptr + n * 4 + 0).to(tl.float32)
        po1 = tl.load(post_ptr + n * 4 + 1).to(tl.float32)
        po2 = tl.load(post_ptr + n * 4 + 2).to(tl.float32)
        po3 = tl.load(post_ptr + n * 4 + 3).to(tl.float32)

        c00 = tl.load(comb_ptr + base_c + 0).to(tl.float32)
        c01 = tl.load(comb_ptr + base_c + 1).to(tl.float32)
        c02 = tl.load(comb_ptr + base_c + 2).to(tl.float32)
        c03 = tl.load(comb_ptr + base_c + 3).to(tl.float32)
        c10 = tl.load(comb_ptr + base_c + 4).to(tl.float32)
        c11 = tl.load(comb_ptr + base_c + 5).to(tl.float32)
        c12 = tl.load(comb_ptr + base_c + 6).to(tl.float32)
        c13 = tl.load(comb_ptr + base_c + 7).to(tl.float32)
        c20 = tl.load(comb_ptr + base_c + 8).to(tl.float32)
        c21 = tl.load(comb_ptr + base_c + 9).to(tl.float32)
        c22 = tl.load(comb_ptr + base_c + 10).to(tl.float32)
        c23 = tl.load(comb_ptr + base_c + 11).to(tl.float32)
        c30 = tl.load(comb_ptr + base_c + 12).to(tl.float32)
        c31 = tl.load(comb_ptr + base_c + 13).to(tl.float32)
        c32 = tl.load(comb_ptr + base_c + 14).to(tl.float32)
        c33 = tl.load(comb_ptr + base_c + 15).to(tl.float32)

        dp0 = tl.zeros([], dtype=tl.float32)
        dp1 = tl.zeros([], dtype=tl.float32)
        dp2 = tl.zeros([], dtype=tl.float32)
        dp3 = tl.zeros([], dtype=tl.float32)
        dc00 = tl.zeros([], dtype=tl.float32)
        dc01 = tl.zeros([], dtype=tl.float32)
        dc02 = tl.zeros([], dtype=tl.float32)
        dc03 = tl.zeros([], dtype=tl.float32)
        dc10 = tl.zeros([], dtype=tl.float32)
        dc11 = tl.zeros([], dtype=tl.float32)
        dc12 = tl.zeros([], dtype=tl.float32)
        dc13 = tl.zeros([], dtype=tl.float32)
        dc20 = tl.zeros([], dtype=tl.float32)
        dc21 = tl.zeros([], dtype=tl.float32)
        dc22 = tl.zeros([], dtype=tl.float32)
        dc23 = tl.zeros([], dtype=tl.float32)
        dc30 = tl.zeros([], dtype=tl.float32)
        dc31 = tl.zeros([], dtype=tl.float32)
        dc32 = tl.zeros([], dtype=tl.float32)
        dc33 = tl.zeros([], dtype=tl.float32)

        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            g0 = tl.load(dy_ptr + base_r + 0 * D + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            g1 = tl.load(dy_ptr + base_r + 1 * D + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            g2 = tl.load(dy_ptr + base_r + 2 * D + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            g3 = tl.load(dy_ptr + base_r + 3 * D + offs, mask=mask, other=0.0).to(
                tl.float32
            )

            if NEED_DX:
                dx = po0 * g0 + po1 * g1 + po2 * g2 + po3 * g3
                tl.store(
                    dx_ptr + n * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                )
            if NEED_DRES:
                dr0 = c00 * g0 + c01 * g1 + c02 * g2 + c03 * g3
                dr1 = c10 * g0 + c11 * g1 + c12 * g2 + c13 * g3
                dr2 = c20 * g0 + c21 * g1 + c22 * g2 + c23 * g3
                dr3 = c30 * g0 + c31 * g1 + c32 * g2 + c33 * g3
                tl.store(
                    dres_ptr + base_r + 0 * D + offs,
                    dr0.to(dres_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dres_ptr + base_r + 1 * D + offs,
                    dr1.to(dres_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dres_ptr + base_r + 2 * D + offs,
                    dr2.to(dres_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    dres_ptr + base_r + 3 * D + offs,
                    dr3.to(dres_ptr.dtype.element_ty),
                    mask=mask,
                )
            if NEED_DPOST:
                x = tl.load(x_ptr + n * D + offs, mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(g0 * x, axis=0)
                dp1 += tl.sum(g1 * x, axis=0)
                dp2 += tl.sum(g2 * x, axis=0)
                dp3 += tl.sum(g3 * x, axis=0)
            if NEED_DCOMB:
                r0 = tl.load(res_ptr + base_r + 0 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                r1 = tl.load(res_ptr + base_r + 1 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                r2 = tl.load(res_ptr + base_r + 2 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                r3 = tl.load(res_ptr + base_r + 3 * D + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                dc00 += tl.sum(r0 * g0, axis=0)
                dc01 += tl.sum(r0 * g1, axis=0)
                dc02 += tl.sum(r0 * g2, axis=0)
                dc03 += tl.sum(r0 * g3, axis=0)
                dc10 += tl.sum(r1 * g0, axis=0)
                dc11 += tl.sum(r1 * g1, axis=0)
                dc12 += tl.sum(r1 * g2, axis=0)
                dc13 += tl.sum(r1 * g3, axis=0)
                dc20 += tl.sum(r2 * g0, axis=0)
                dc21 += tl.sum(r2 * g1, axis=0)
                dc22 += tl.sum(r2 * g2, axis=0)
                dc23 += tl.sum(r2 * g3, axis=0)
                dc30 += tl.sum(r3 * g0, axis=0)
                dc31 += tl.sum(r3 * g1, axis=0)
                dc32 += tl.sum(r3 * g2, axis=0)
                dc33 += tl.sum(r3 * g3, axis=0)

        if NEED_DPOST:
            tl.store(dpost_ptr + n * 4 + 0, dp0)
            tl.store(dpost_ptr + n * 4 + 1, dp1)
            tl.store(dpost_ptr + n * 4 + 2, dp2)
            tl.store(dpost_ptr + n * 4 + 3, dp3)
        if NEED_DCOMB:
            tl.store(dcomb_ptr + base_c + 0, dc00)
            tl.store(dcomb_ptr + base_c + 1, dc01)
            tl.store(dcomb_ptr + base_c + 2, dc02)
            tl.store(dcomb_ptr + base_c + 3, dc03)
            tl.store(dcomb_ptr + base_c + 4, dc10)
            tl.store(dcomb_ptr + base_c + 5, dc11)
            tl.store(dcomb_ptr + base_c + 6, dc12)
            tl.store(dcomb_ptr + base_c + 7, dc13)
            tl.store(dcomb_ptr + base_c + 8, dc20)
            tl.store(dcomb_ptr + base_c + 9, dc21)
            tl.store(dcomb_ptr + base_c + 10, dc22)
            tl.store(dcomb_ptr + base_c + 11, dc23)
            tl.store(dcomb_ptr + base_c + 12, dc30)
            tl.store(dcomb_ptr + base_c + 13, dc31)
            tl.store(dcomb_ptr + base_c + 14, dc32)
            tl.store(dcomb_ptr + base_c + 15, dc33)


class _FusedRMSNormFn(torch.autograd.Function):
    """Fused Triton FP32 RMSNorm forward + backward (`eps=1e-20`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        weight: Tensor,
        eps: float,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        d_dim = int(orig_shape[-1])
        x_2d = x.reshape(-1, d_dim).contiguous()
        w_c = weight.contiguous()
        n_rows = int(x_2d.shape[0])
        y = torch.empty(orig_shape, dtype=x_2d.dtype, device=x.device)
        y_2d = y.view(n_rows, d_dim)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        if n_rows > 0 and d_dim > 0:
            block_d = min(4096, triton.next_power_of_2(max(d_dim, 32)))
            single_tile = d_dim <= block_d
            _rmsnorm_fwd_kernel[(n_rows,)](
                x_2d,
                w_c,
                y_2d,
                rstd,
                d_dim,
                float(eps),
                SINGLE_TILE=single_tile,
                BLOCK_D=block_d,
            )
        else:
            block_d = 32
            single_tile = True
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_d = block_d
        ctx.single_tile = single_tile
        return y

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None]:  # pragma: no cover - CUDA fast path
        grad_out: Tensor = grad_outputs[0]
        x_2d, w_c, rstd = ctx.saved_tensors
        n_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if n_rows == 0 or d_dim == 0:
            return (
                torch.zeros_like(grad_out) if need_dx else None,
                torch.zeros_like(w_c) if need_dw else None,
                None,
            )
        dy_2d = grad_out.reshape(n_rows, d_dim).contiguous()
        dx = (
            torch.empty(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device)
            if need_dx
            else None
        )
        dx_2d = dx.view(n_rows, d_dim) if dx is not None else None
        dw: Tensor | None = None
        if not need_dw:
            if dx_2d is not None:
                _rmsnorm_bwd_dx_kernel[(n_rows,)](
                    x_2d,
                    w_c,
                    dy_2d,
                    rstd,
                    dx_2d,
                    d_dim,
                    SINGLE_TILE=ctx.single_tile,
                    BLOCK_D=ctx.block_d,
                )
        else:
            num_groups = min(n_rows, 128)
            partial_dw = torch.empty(
                (num_groups, d_dim), dtype=torch.float32, device=x_2d.device
            )
            dx_arg = dx_2d if dx_2d is not None else x_2d
            _rmsnorm_bwd_dx_dw_kernel[(num_groups,)](
                x_2d,
                w_c,
                dy_2d,
                rstd,
                dx_arg,
                partial_dw,
                n_rows,
                d_dim,
                num_groups,
                NEED_DX=(need_dx and ctx.single_tile),
                SINGLE_TILE=ctx.single_tile,
                BLOCK_D=ctx.block_d,
            )
            if need_dx and not ctx.single_tile and dx_2d is not None:
                _rmsnorm_bwd_dx_kernel[(n_rows,)](
                    x_2d,
                    w_c,
                    dy_2d,
                    rstd,
                    dx_2d,
                    d_dim,
                    SINGLE_TILE=False,
                    BLOCK_D=ctx.block_d,
                )
            dw = partial_dw.sum(dim=0).to(w_c.dtype)
        return (
            dx,
            dw,
            None,
        )


class Dsv41RMSNorm(nn.Module):
    """Exact FP32 RMSNorm with `eps=1e-20` matching `dsv41_ref/inference/model.py`."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        if dsv41_fused_mhc_enabled() and _HAS_TRITON and x.is_cuda:  # pragma: no cover
            return cast(Tensor, _FusedRMSNormFn.apply(x, self.weight, self.eps))
        dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * (xf * rstd)).to(dtype)


_MHC_TOKEN_CHUNK: int = 4096


class _HcMixProjFn(torch.autograd.Function):
    """Fused Triton / chunked FP32 RMS-normalized projection for `Dsv41HyperConnection.mixes`.

    Computes `raw = F.linear(flat, fn) * rsqrt(mean(flat^2) + norm_eps)` in exact FP32
    with bounded HBM at `S_local = 32,768` (never materializing a full FP32 copy of `x`),
    and saves `raw` (`[N, 24]`) so backward avoids recomputing `x @ fn.T`.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        fn: Tensor,
        norm_eps: float,
    ) -> Tensor:
        leading = x.shape[:-2]
        hc, dim = int(x.shape[-2]), int(x.shape[-1])
        in_dim = hc * dim
        x_2d = x.reshape(-1, in_dim)
        n_tok = int(x_2d.shape[0])
        fn_f = fn.float()
        out_dim = int(fn_f.shape[0])
        raw = torch.empty((*leading, out_dim), dtype=torch.float32, device=x.device)
        raw_2d = raw.view(n_tok, out_dim)
        rsqrt_all = torch.empty((n_tok, 1), dtype=torch.float32, device=x.device)

        use_triton = (
            dsv41_fused_mhc_enabled()
            and _HAS_TRITON
            and x.is_cuda
            and fn.is_cuda
            and n_tok > 0
            and in_dim > 0
            and out_dim > 0
        )
        if use_triton:  # pragma: no cover - CUDA fast path
            x_c = x_2d.contiguous()
            fn_c = fn_f.contiguous()
            block_m = 32
            block_k = 128
            block_o = triton.next_power_of_2(max(out_dim, 16))
            grid = (triton.cdiv(n_tok, block_m),)
            _hc_mix_proj_fwd_kernel[grid](
                x_c,
                fn_c,
                raw_2d,
                rsqrt_all.view(-1),
                n_tok,
                in_dim,
                out_dim,
                float(norm_eps),
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                BLOCK_O=block_o,
            )
            ctx.use_triton = True
            ctx.save_for_backward(x_c, fn_c, rsqrt_all, raw)
        else:
            for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
                i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
                xf = x_2d[i0:i1].float()
                r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
                rsqrt_all[i0:i1] = r
                raw_2d[i0:i1] = F.linear(xf, fn_f) * r
            ctx.use_triton = False
            ctx.save_for_backward(x, fn, rsqrt_all, raw)

        ctx.orig_shape = x.shape
        ctx.fn_dtype = fn.dtype
        ctx.norm_eps = norm_eps
        return raw

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None]:
        grad_raw: Tensor = grad_outputs[0]
        x_saved, fn_saved, rsqrt_all, raw = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        hc, dim = int(orig_shape[-2]), int(orig_shape[-1])
        in_dim = hc * dim
        x_2d = x_saved.reshape(-1, in_dim)
        n_tok = int(x_2d.shape[0])
        fn_f = fn_saved.float()
        out_dim = int(fn_f.shape[0])
        g_2d = grad_raw.reshape(n_tok, out_dim).float()
        raw_2d = raw.reshape(n_tok, out_dim)

        need_dx = bool(ctx.needs_input_grad[0])
        need_dfn = bool(ctx.needs_input_grad[1])
        if n_tok == 0 or in_dim == 0 or out_dim == 0:
            return (
                torch.zeros(orig_shape, dtype=x_saved.dtype, device=x_saved.device)
                if need_dx
                else None,
                torch.zeros(
                    (out_dim, in_dim), dtype=ctx.fn_dtype, device=fn_saved.device
                )
                if need_dfn
                else None,
                None,
            )

        inv_d = 1.0 / float(in_dim)
        dfn: Tensor | None = None
        if need_dfn:
            dfn = torch.zeros_like(fn_f)
            for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
                i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
                gc_r = g_2d[i0:i1] * rsqrt_all[i0:i1]
                dfn.addmm_(gc_r.t(), x_2d[i0:i1].float())

        dx: Tensor | None = None
        if need_dx:
            dx = torch.empty(orig_shape, dtype=x_saved.dtype, device=x_saved.device)
            dx_2d = dx.view(n_tok, in_dim)
            if ctx.use_triton and _HAS_TRITON and x_2d.is_cuda:  # pragma: no cover
                gc_r = (g_2d * rsqrt_all).contiguous()
                r_flat = rsqrt_all.view(-1)
                coeff = (
                    (g_2d * raw_2d).sum(dim=-1) * (r_flat * r_flat) * inv_d
                ).contiguous()
                block_m = 32
                block_k = 128
                block_o = triton.next_power_of_2(max(out_dim, 16))
                grid = (
                    triton.cdiv(n_tok, block_m),
                    triton.cdiv(in_dim, block_k),
                )
                _hc_mix_proj_bwd_dx_kernel[grid](
                    x_2d,
                    fn_f,
                    gc_r,
                    coeff,
                    dx_2d,
                    n_tok,
                    in_dim,
                    out_dim,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    BLOCK_O=block_o,
                )
            else:
                for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
                    i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
                    xf = x_2d[i0:i1].float()
                    r = rsqrt_all[i0:i1]
                    gc = g_2d[i0:i1]
                    gc_r = gc * r
                    # y = raw = (xf @ fn^T) * r => (gc * y_no_r) * r^3 = (gc * raw) * r^2
                    dot = (gc * raw_2d[i0:i1]).sum(dim=-1, keepdim=True)
                    dxf = torch.matmul(gc_r, fn_f) - (dot * (r * r) * inv_d) * xf
                    dx_2d[i0:i1] = dxf.to(x_saved.dtype)

        dfn_out = dfn.to(ctx.fn_dtype) if dfn is not None else None
        return dx, dfn_out, None


class _FusedSinkhornMixesFn(torch.autograd.Function):
    """Single-kernel Triton 20-iter 4x4 Sinkhorn + pre/post/comb with checkpointed bwd."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        raw: Tensor,
        base: Tensor,
        scale: Tensor,
        hc_sinkhorn_iters: int,
        hc_eps: float,
    ) -> tuple[Tensor, Tensor, Tensor]:  # pragma: no cover - CUDA fast path
        leading = raw.shape[:-1]
        raw_2d = raw.reshape(-1, 24).float().contiguous()
        base_c = base.float().contiguous()
        scale_c = scale.float().contiguous()
        n_tok = int(raw_2d.shape[0])
        pre = torch.empty((*leading, 4), dtype=torch.float32, device=raw.device)
        post = torch.empty((*leading, 4), dtype=torch.float32, device=raw.device)
        comb = torch.empty((*leading, 4, 4), dtype=torch.float32, device=raw.device)
        pre_2d = pre.view(n_tok, 4)
        post_2d = post.view(n_tok, 4)
        comb_3d = comb.view(n_tok, 4, 4)
        n_steps = max(0, int(hc_sinkhorn_iters) - 1)
        if n_tok > 0:
            block_n = 64
            grid = (triton.cdiv(n_tok, block_n),)
            _fused_sinkhorn4_mixes_fwd_kernel[grid](
                raw_2d,
                base_c,
                scale_c,
                pre_2d,
                post_2d,
                comb_3d,
                n_tok,
                float(hc_eps),
                N_STEPS=n_steps,
                BLOCK_N=block_n,
                num_warps=2,
            )
        ctx.save_for_backward(raw_2d, base_c, scale_c)
        ctx.raw_shape = raw.shape
        ctx.raw_dtype = raw.dtype
        ctx.base_dtype = base.dtype
        ctx.scale_dtype = scale.dtype
        ctx.n_steps = n_steps
        ctx.hc_eps = float(hc_eps)
        return pre, post, comb

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[
        Tensor | None, Tensor | None, Tensor | None, None, None
    ]:  # pragma: no cover
        g_pre_in, g_post_in, g_comb_in = grad_outputs
        raw_2d, base_c, scale_c = ctx.saved_tensors
        n_tok = int(raw_2d.shape[0])
        need_raw = bool(ctx.needs_input_grad[0])
        need_base = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[2])
        if n_tok == 0:
            return (
                torch.zeros(ctx.raw_shape, dtype=ctx.raw_dtype, device=raw_2d.device)
                if need_raw
                else None,
                torch.zeros_like(base_c, dtype=ctx.base_dtype) if need_base else None,
                torch.zeros_like(scale_c, dtype=ctx.scale_dtype)
                if need_scale
                else None,
                None,
                None,
            )
        g_pre = (
            g_pre_in.reshape(n_tok, 4).float().contiguous()
            if g_pre_in is not None
            else torch.zeros((n_tok, 4), dtype=torch.float32, device=raw_2d.device)
        )
        g_post = (
            g_post_in.reshape(n_tok, 4).float().contiguous()
            if g_post_in is not None
            else torch.zeros((n_tok, 4), dtype=torch.float32, device=raw_2d.device)
        )
        g_comb = (
            g_comb_in.reshape(n_tok, 16).float().contiguous()
            if g_comb_in is not None
            else torch.zeros((n_tok, 16), dtype=torch.float32, device=raw_2d.device)
        )
        block_n = 64
        n_blocks = triton.cdiv(n_tok, block_n)
        d_raw = torch.empty(ctx.raw_shape, dtype=torch.float32, device=raw_2d.device)
        d_raw_2d = d_raw.view(n_tok, 24)
        need_params = need_base or need_scale
        partial_dbase = (
            torch.empty((n_blocks, 24), dtype=torch.float32, device=raw_2d.device)
            if need_params
            else base_c
        )
        partial_dscale = (
            torch.empty((n_blocks, 3), dtype=torch.float32, device=raw_2d.device)
            if need_params
            else scale_c
        )
        n_steps = int(ctx.n_steps)
        half_steps = n_steps // 2
        rem_steps = n_steps - half_steps
        _fused_sinkhorn4_mixes_bwd_kernel[(n_blocks,)](
            raw_2d,
            base_c,
            scale_c,
            g_pre,
            g_post,
            g_comb,
            d_raw_2d,
            partial_dbase,
            partial_dscale,
            n_tok,
            ctx.hc_eps,
            HALF_STEPS=half_steps,
            REM_STEPS=rem_steps,
            NEEDS_PARAM_GRADS=need_params,
            BLOCK_N=block_n,
            num_warps=2,
        )
        return (
            d_raw.to(ctx.raw_dtype) if need_raw else None,
            partial_dbase.sum(dim=0).to(ctx.base_dtype) if need_base else None,
            partial_dscale.sum(dim=0).to(ctx.scale_dtype) if need_scale else None,
            None,
            None,
        )


class _HcPreFn(torch.autograd.Function):
    """Fused Triton / chunked FP32 `hc_pre`: collapse `[..., hc, D]` -> `[..., D]`."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, pre_mix: Tensor) -> Tensor:  # type: ignore[override]
        leading = x.shape[:-2]
        hc, dim = int(x.shape[-2]), int(x.shape[-1])
        x_3d = x.reshape(-1, hc, dim)
        p_2d = pre_mix.reshape(-1, hc)
        n_tok = int(x_3d.shape[0])
        out = torch.empty((*leading, dim), dtype=x.dtype, device=x.device)
        out_2d = out.view(n_tok, dim)
        use_triton = (
            dsv41_fused_mhc_enabled()
            and _HAS_TRITON
            and x.is_cuda
            and pre_mix.is_cuda
            and hc == 4
            and n_tok > 0
            and dim > 0
        )
        if use_triton:  # pragma: no cover - CUDA fast path
            x_c = x_3d.contiguous()
            p_c = p_2d.float().contiguous()
            block_d = min(1024, triton.next_power_of_2(max(dim, 32)))
            grid = (n_tok, triton.cdiv(dim, block_d))
            _hc4_pre_fwd_kernel[grid](x_c, p_c, out_2d, dim, BLOCK_D=block_d)
            ctx.use_triton = True
            ctx.save_for_backward(x_c, p_c)
        else:
            for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
                i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
                out_2d[i0:i1] = (
                    (p_2d[i0:i1].float().unsqueeze(-1) * x_3d[i0:i1].float())
                    .sum(dim=-2)
                    .to(x.dtype)
                )
            ctx.use_triton = False
            ctx.save_for_backward(x, pre_mix)
        ctx.x_shape = x.shape
        ctx.pre_shape = pre_mix.shape
        ctx.pre_dtype = pre_mix.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, Tensor | None]:
        grad_out: Tensor = grad_outputs[0]
        x_saved, pre_saved = ctx.saved_tensors
        hc, dim = int(ctx.x_shape[-2]), int(ctx.x_shape[-1])
        x_3d = x_saved.reshape(-1, hc, dim)
        p_2d = pre_saved.reshape(-1, hc)
        n_tok = int(x_3d.shape[0])
        need_dx = bool(ctx.needs_input_grad[0])
        need_dpre = bool(ctx.needs_input_grad[1])
        if n_tok == 0 or dim == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=x_saved.dtype, device=x_saved.device)
                if need_dx
                else None,
                torch.zeros(ctx.pre_shape, dtype=ctx.pre_dtype, device=pre_saved.device)
                if need_dpre
                else None,
            )

        if ctx.use_triton and _HAS_TRITON and x_3d.is_cuda:  # pragma: no cover
            dy_c = grad_out.reshape(n_tok, dim).contiguous()
            dx = (
                torch.empty(ctx.x_shape, dtype=x_saved.dtype, device=x_saved.device)
                if need_dx
                else None
            )
            dpre = (
                torch.empty(ctx.pre_shape, dtype=torch.float32, device=x_3d.device)
                if need_dpre
                else None
            )
            dx_3d = dx.view(n_tok, hc, dim) if dx is not None else None
            dpre_2d = dpre.view(n_tok, 4) if dpre is not None else None
            block_d = min(2048, triton.next_power_of_2(max(dim, 32)))
            _hc4_pre_bwd_kernel[(n_tok,)](
                x_3d,
                p_2d,
                dy_c,
                dx_3d if dx_3d is not None else x_3d,
                dpre_2d if dpre_2d is not None else p_2d,
                dim,
                NEED_DX=need_dx,
                NEED_DPRE=need_dpre,
                BLOCK_D=block_d,
            )
            return (
                dx,
                dpre.to(ctx.pre_dtype) if dpre is not None else None,
            )

        g_2d = grad_out.reshape(-1, dim)
        dx = (
            torch.empty(ctx.x_shape, dtype=x_saved.dtype, device=x_saved.device)
            if need_dx
            else None
        )
        dpre = (
            torch.empty(ctx.pre_shape, dtype=torch.float32, device=x_3d.device)
            if need_dpre
            else None
        )
        dx_3d = dx.view(n_tok, hc, dim) if dx is not None else None
        dpre_2d = dpre.view(n_tok, hc) if dpre is not None else None
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            gf = g_2d[i0:i1].float()
            if dx_3d is not None:
                dx_3d[i0:i1] = (
                    p_2d[i0:i1].float().unsqueeze(-1) * gf.unsqueeze(-2)
                ).to(x_saved.dtype)
            if dpre_2d is not None:
                dpre_2d[i0:i1] = (x_3d[i0:i1].float() * gf.unsqueeze(-2)).sum(dim=-1)
        return (
            dx,
            dpre.to(ctx.pre_dtype) if dpre is not None else None,
        )


class _FusedHcPostFn(torch.autograd.Function):
    """Fused Triton 4-stream `hc_post` forward + backward in exact FP32."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        sublayer_out: Tensor,
        residual: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        res_shape = residual.shape
        dim = int(res_shape[-1])
        x_2d = sublayer_out.reshape(-1, dim).contiguous()
        res_3d = residual.reshape(-1, 4, dim).contiguous()
        post_2d = post.reshape(-1, 4).float().contiguous()
        comb_3d = comb.reshape(-1, 4, 4).float().contiguous()
        n_tok = int(x_2d.shape[0])
        out = torch.empty(res_shape, dtype=res_3d.dtype, device=res_3d.device)
        out_3d = out.view(-1, 4, dim)
        if n_tok > 0 and dim > 0:
            block_d = min(1024, triton.next_power_of_2(max(dim, 32)))
            grid = (n_tok, triton.cdiv(dim, block_d))
            _hc4_post_fwd_kernel[grid](
                x_2d, res_3d, post_2d, comb_3d, out_3d, dim, BLOCK_D=block_d
            )
        ctx.save_for_backward(x_2d, res_3d, post_2d, comb_3d)
        ctx.x_shape = sublayer_out.shape
        ctx.res_shape = res_shape
        ctx.post_shape = post.shape
        ctx.post_dtype = post.dtype
        ctx.comb_shape = comb.shape
        ctx.comb_dtype = comb.dtype
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[
        Tensor | None, Tensor | None, Tensor | None, Tensor | None
    ]:  # pragma: no cover
        grad_out: Tensor = grad_outputs[0]
        x_2d, res_3d, post_2d, comb_3d = ctx.saved_tensors
        n_tok, _, dim = res_3d.shape
        need_dx = bool(ctx.needs_input_grad[0])
        need_dres = bool(ctx.needs_input_grad[1])
        need_dpost = bool(ctx.needs_input_grad[2])
        need_dcomb = bool(ctx.needs_input_grad[3])
        if n_tok == 0 or dim == 0:
            return (
                torch.zeros(ctx.x_shape, dtype=x_2d.dtype, device=x_2d.device)
                if need_dx
                else None,
                torch.zeros(ctx.res_shape, dtype=res_3d.dtype, device=res_3d.device)
                if need_dres
                else None,
                torch.zeros(ctx.post_shape, dtype=ctx.post_dtype, device=post_2d.device)
                if need_dpost
                else None,
                torch.zeros(ctx.comb_shape, dtype=ctx.comb_dtype, device=comb_3d.device)
                if need_dcomb
                else None,
            )
        dy_3d = grad_out.reshape(n_tok, 4, dim).contiguous()
        dx = (
            torch.empty(ctx.x_shape, dtype=x_2d.dtype, device=x_2d.device)
            if need_dx
            else None
        )
        dres = (
            torch.empty(ctx.res_shape, dtype=res_3d.dtype, device=res_3d.device)
            if need_dres
            else None
        )
        dpost = (
            torch.empty(ctx.post_shape, dtype=torch.float32, device=x_2d.device)
            if need_dpost
            else None
        )
        dcomb = (
            torch.empty(ctx.comb_shape, dtype=torch.float32, device=x_2d.device)
            if need_dcomb
            else None
        )
        dx_2d = dx.view(n_tok, dim) if dx is not None else None
        dres_3d = dres.view(n_tok, 4, dim) if dres is not None else None
        dpost_2d = dpost.view(n_tok, 4) if dpost is not None else None
        dcomb_3d = dcomb.view(n_tok, 4, 4) if dcomb is not None else None
        block_d = min(2048, triton.next_power_of_2(max(dim, 32)))
        _hc4_post_bwd_kernel[(n_tok,)](
            x_2d,
            res_3d,
            post_2d,
            comb_3d,
            dy_3d,
            dx_2d if dx_2d is not None else x_2d,
            dres_3d if dres_3d is not None else res_3d,
            dpost_2d if dpost_2d is not None else post_2d,
            dcomb_3d if dcomb_3d is not None else comb_3d,
            dim,
            NEED_DX=need_dx,
            NEED_DRES=need_dres,
            NEED_DPOST=need_dpost,
            NEED_DCOMB=need_dcomb,
            BLOCK_D=block_d,
        )
        return (
            dx,
            dres,
            dpost.to(ctx.post_dtype) if dpost is not None else None,
            dcomb.to(ctx.comb_dtype) if dcomb is not None else None,
        )


class Dsv41HyperConnection(nn.Module):
    """Single-Pass mHC router matching `dsv41_ref/inference/model.py:909-997`.

    Stores FP32 `fn`, `base`, and `scale` for one sublayer (attention or FFN).
    Unlike V4/GLM-5.3, V4.1 pipelines `pre_mix`: sublayer `t` collapses `x` using
    the PREVIOUS sublayer's `pre_mix` while computing `(next_pre, post, comb)` from
    `x`, and mixes the sublayer output back into 4 streams in FP32!
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-20,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        self.fn = nn.Parameter(
            torch.zeros(mix_hc, self.hc_mult * self.hidden_size, dtype=torch.float32)
        )
        self.base = nn.Parameter(torch.zeros(mix_hc, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        for param in (self.fn, self.base, self.scale):
            setattr(param, "_keep_fp32", True)

    def mixes(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(pre [..., hc], post [..., hc], comb [..., hc, hc])` in FP32."""
        hc = self.hc_mult
        leading = x.shape[:-2]
        raw = cast(Tensor, _HcMixProjFn.apply(x, self.fn, self.norm_eps))
        if (
            dsv41_fused_mhc_enabled()
            and _HAS_TRITON
            and raw.is_cuda
            and hc == 4
            and self.hc_sinkhorn_iters >= 1
        ):  # pragma: no cover - CUDA fast path
            return cast(
                tuple[Tensor, Tensor, Tensor],
                _FusedSinkhornMixesFn.apply(
                    raw, self.base, self.scale, self.hc_sinkhorn_iters, self.hc_eps
                ),
            )
        m_pre, m_post, m_comb = raw.split([hc, hc, hc * hc], dim=-1)
        b_pre, b_post, b_comb = self.base.float().split([hc, hc, hc * hc])
        s_pre, s_post, s_comb = self.scale.float().unbind(0)

        pre = torch.sigmoid(m_pre * s_pre + b_pre) + self.hc_eps
        post = 2.0 * torch.sigmoid(m_post * s_post + b_post)
        comb = (
            torch.softmax(
                m_comb.view(*leading, hc, hc) * s_comb + b_comb.view(hc, hc), dim=-1
            )
            + self.hc_eps
        )
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_pre(x: Tensor, pre_mix: Tensor) -> Tensor:
        """Collapse `[..., hc, D]` -> `[..., D]` using FP32 `pre_mix [..., hc]`."""
        return cast(Tensor, _HcPreFn.apply(x, pre_mix))

    @staticmethod
    def hc_post(
        sublayer_out: Tensor,
        residual: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:
        """Mix `sublayer_out [..., D]` and `residual [..., hc, D]` in FP32 -> `[..., hc, D]`.

        Matches `dsv41_ref/inference/model.py:967`:
          `y[..., k, d] = post[..., k] * x[..., d] + sum_j comb[..., j, k] * residual[..., j, d]`
        """
        if (
            dsv41_fused_mhc_enabled()
            and _HAS_TRITON
            and sublayer_out.is_cuda
            and residual.is_cuda
            and residual.shape[-2] == 4
        ):  # pragma: no cover - CUDA fast path
            return cast(
                Tensor, _FusedHcPostFn.apply(sublayer_out, residual, post, comb)
            )
        return hc_post_fp32(sublayer_out, residual, post, comb)

    @staticmethod
    def expand(hidden_states: Tensor, hc_mult: int) -> Tensor:
        """Expand `[..., D]` -> `[..., hc_mult, D]` by replication."""
        return (
            hidden_states.unsqueeze(-2)
            .expand(*hidden_states.shape[:-1], hc_mult, hidden_states.shape[-1])
            .contiguous()
        )

    @staticmethod
    def initial_pre_mix(
        leading_shape: tuple[int, ...],
        hc_mult: int,
        device: torch.device,
    ) -> Tensor:
        """Initial one-hot `[1, 0, 0, 0]` FP32 `pre_mix` entering Layer 0."""
        pre = torch.zeros((*leading_shape, hc_mult), dtype=torch.float32, device=device)
        pre[..., 0] = 1.0
        return pre


class Dsv41Router(nn.Module):
    """DeepSeek-V4.1-Flash MoE router with `sqrtsoftplus`, `bias_vl` hook, and `uint16` R3 replay."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        topk: int,
        routed_scaling_factor: float = 1.5,
        norm_topk_prob: bool = True,
        rms_norm_eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = int(hidden_size)
        self.num_experts = int(num_experts)
        self.topk = int(topk)
        self.route_scale = float(routed_scaling_factor)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.rms_norm_eps = float(rms_norm_eps)

        self.weight = nn.Parameter(torch.empty(self.num_experts, self.dim, dtype=dtype))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        setattr(self.bias, "_keep_fp32", True)
        # Stage 2 VL hook (optional multimodal routing bias; None in Stage 1 text).
        self.register_buffer("bias_vl", None, persistent=False)

        # Optional R3 uint16 routing replay state (matches ART's `routing_replay.py`).
        self._replay_indices: Tensor | None = None
        self._recorded_indices: Tensor | None = None
        self._record_routes: bool = False

    def set_replay_routes(self, routes_uint16: Tensor | None) -> None:
        """Install `uint16` (or int) `[N, topk]` R3 replay routes for this layer."""
        self._replay_indices = routes_uint16

    def enable_route_recording(self, enabled: bool = True) -> None:
        self._record_routes = bool(enabled)
        if not enabled:
            self._recorded_indices = None

    @property
    def recorded_routes_uint16(self) -> Tensor | None:
        return self._recorded_indices

    def forward(
        self,
        x: Tensor,
        *,
        is_image_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute `(weights [N, topk] FP32, indices [N, topk] int64)` for flattened `[N, D]`."""
        logits = F.linear(x.float(), self.weight.float())
        scores = F.softplus(logits).sqrt()
        if self._replay_indices is not None:
            indices = self._replay_indices.to(device=x.device, dtype=torch.long)
            if indices.ndim == 3:
                indices = indices.reshape(-1, self.topk)
        else:
            if (
                is_image_mask is not None
                and self.bias_vl is not None
                and isinstance(self.bias_vl, Tensor)
            ):
                bias = torch.where(
                    is_image_mask.reshape(-1, 1),
                    self.bias_vl.float().unsqueeze(0),
                    self.bias.float().unsqueeze(0),
                )
            else:
                bias = self.bias.float().unsqueeze(0)
            _, indices = torch.topk(scores + bias, self.topk, dim=-1)

        if self._record_routes:
            self._recorded_indices = indices.detach().to(torch.uint16).cpu()

        weights = scores.gather(1, indices)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + self.rms_norm_eps)
        weights = weights * self.route_scale
        return weights, indices


class Dsv41SharedExpertMLP(nn.Module):
    """DeepSeek-V4.1 shared expert (`w1`, `w3`, `w2`) with `swiglu_limit=10.0`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.swiglu_limit = float(swiglu_limit)
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        # Optional LoRA hook attributes attached by `dsv41/lora.py`.
        self.w1_lora: nn.Module | None = None
        self.w3_lora: nn.Module | None = None
        self.w2_lora: nn.Module | None = None

    def forward(self, x: Tensor) -> Tensor:
        gate = self.w1(x)
        if self.w1_lora is not None:
            gate = gate + self.w1_lora(x)
        up = self.w3(x)
        if self.w3_lora is not None:
            up = up + self.w3_lora(x)
        if dsv41_fused_swiglu_enabled():
            act = apply_swiglu_with_limit(gate, up=up, limit=self.swiglu_limit)
        else:
            act = apply_swiglu_with_limit(
                torch.cat((gate, up), dim=-1), limit=self.swiglu_limit
            )
        out = self.w2(act)
        if self.w2_lora is not None:
            out = out + self.w2_lora(act)
        return out


class _AllToAllSingleFn(torch.autograd.Function):
    """Differentiable `dist.all_to_all_single` for sharded EP token dispatch/combine."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        group: Any,
        skip_forward: bool = False,
    ) -> Tensor:
        import torch.distributed as dist

        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        out_rows = sum(output_split_sizes)
        if skip_forward:
            return x.new_zeros((out_rows,) + tuple(x.shape[1:]))
        out = x.new_empty((out_rows,) + tuple(x.shape[1:]))
        dist.all_to_all_single(
            out,
            x.contiguous(),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, None, None, None, None]:
        import torch.distributed as dist

        grad_out: Tensor = grad_outputs[0]
        in_rows = sum(ctx.input_split_sizes)
        grad_in = grad_out.new_empty((in_rows,) + tuple(grad_out.shape[1:]))
        dist.all_to_all_single(
            grad_in,
            grad_out.contiguous(),
            output_split_sizes=ctx.input_split_sizes,
            input_split_sizes=ctx.output_split_sizes,
            group=ctx.group,
        )
        return grad_in, None, None, None, None


class _ReplicatedEpAllReduceFn(torch.autograd.Function):
    """Out-of-place differentiable EP sum for replicated tokens (`CP == 1`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        group: Any,
    ) -> Tensor:
        import torch.distributed as dist

        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, None]:
        grad_out: Tensor = grad_outputs[0]
        return grad_out, None


class Dsv41MoELayer(nn.Module):
    """DeepSeek-V4.1-Flash MoE layer (384 frozen MXFP4 routed experts + 1 shared expert)."""

    def __init__(
        self,
        config: Dsv41Config,
        *,
        num_local_experts: int | None = None,
        expert_offset: int = 0,
        ep_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dsv41_config = config
        self.num_experts = config.n_routed_experts
        self.num_local_experts = (
            config.n_routed_experts
            if num_local_experts is None
            else int(num_local_experts)
        )
        self.expert_offset = int(expert_offset)
        self.ep_group = ep_group
        self.topk = config.num_experts_per_tok
        self.swiglu_limit = config.swiglu_limit

        self.router = Dsv41Router(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            topk=config.num_experts_per_tok,
            routed_scaling_factor=config.routed_scaling_factor,
            norm_topk_prob=config.norm_topk_prob,
            rms_norm_eps=config.rms_norm_eps,
            dtype=dtype,
        )
        self.experts = FrozenMxfp4TEGroupedMLP(
            num_local_experts=self.num_local_experts,
            hidden_size=config.hidden_size,
            moe_intermediate_size=config.moe_intermediate_size,
            swiglu_limit=config.swiglu_limit,
        )
        self.shared_experts = Dsv41SharedExpertMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            swiglu_limit=config.swiglu_limit,
            dtype=dtype,
        )
        # Keep compatibility hooks for Megatron token dispatchers if attached.
        self.token_dispatcher: Any = None

    def _release_transient_moe_dispatcher_state(self) -> None:
        dispatcher = getattr(self, "token_dispatcher", None)
        if dispatcher is None:
            return
        for attr in (
            "hidden_shape",
            "hidden_shape_before_permute",
            "reversed_local_input_permutation_mapping",
        ):
            if hasattr(dispatcher, attr):
                setattr(dispatcher, attr, None)

    def _run_experts_bounded(
        self,
        sorted_x: Tensor,
        counts: list[int],
        sorted_probs: Tensor,
        *,
        max_chunk_tokens: int = 65_536,
    ) -> Tensor:
        """Run `self.experts`, chunking + checkpointing hot EP ranks above `max_chunk_tokens`.

        On imbalanced MoE layers at `S = 262,144` (`EP=CP=8`), a single hot EP rank (or
        even a single expert) can receive >150K-600K routed tokens. Splitting into
        chunks strictly bounded by `max_chunk_tokens` (splitting individual hot experts
        across row slices when needed) keeps `fc1`/`swiglu` peak HBM strictly bounded
        (`<= ~1.8 GiB`) with bit-exact outputs and gradients.
        """
        total_tokens = int(sorted_x.shape[0])
        if total_tokens <= max_chunk_tokens:
            out, _ = self.experts(sorted_x, counts, permuted_probs=sorted_probs)
            return out

        n_exp = len(counts)
        chunks: list[tuple[list[int], int, int]] = []  # (sub_counts, t0, t1)
        e0 = 0
        tok0 = 0
        acc = 0

        def _flush(end_e: int) -> None:
            nonlocal e0, tok0, acc
            if acc > 0:
                sc = [0] * e0 + counts[e0:end_e] + [0] * (n_exp - end_e)
                chunks.append((sc, tok0, tok0 + acc))
                tok0 += acc
                acc = 0
            e0 = end_e

        for e, c in enumerate(counts):
            if c > max_chunk_tokens:
                _flush(e)
                rem = c
                while rem > 0:
                    step = min(rem, max_chunk_tokens)
                    sc = [0] * n_exp
                    sc[e] = step
                    chunks.append((sc, tok0, tok0 + step))
                    tok0 += step
                    rem -= step
                e0 = e + 1
            elif acc > 0 and acc + c > max_chunk_tokens:
                _flush(e)
                acc = c
            else:
                acc += c
        _flush(n_exp)

        if len(chunks) <= 1:
            out, _ = self.experts(sorted_x, counts, permuted_probs=sorted_probs)
            return out

        parts: list[Tensor] = []
        use_ckpt = torch.is_grad_enabled()
        for sub_counts, t0, t1 in chunks:
            sub_x = sorted_x[t0:t1]
            sub_p = sorted_probs[t0:t1]
            if use_ckpt:

                def _make_chunk(_sc: list[int]) -> Any:
                    def _fn(_sx: Tensor, _sp: Tensor) -> Tensor:
                        _o, _ = self.experts(_sx, _sc, permuted_probs=_sp)
                        return _o

                    return _fn

                part = cast(
                    Tensor,
                    torch_checkpoint(
                        _make_chunk(sub_counts),
                        sub_x,
                        sub_p,
                        use_reentrant=False,
                    ),
                )
            else:
                part, _ = self.experts(sub_x, sub_counts, permuted_probs=sub_p)
            parts.append(part)
        return torch.cat(parts, dim=0)

    def forward(
        self,
        x: Tensor,
        *,
        is_image_mask: Tensor | None = None,
        ep_tokens_sharded: bool = False,
    ) -> Tensor:
        """Forward on `[..., D]` (supports both `[B, S, D]` and `[S, B, D]`).

        When `ep_group` has world size > 1:
        - `ep_tokens_sharded=True` (e.g. `EP=CP=8` or `EP=DP=8` where each rank holds a
          distinct token shard): performs differentiable `all_to_all_single` token
          dispatch to expert-owning ranks and combine back to token-owning ranks.
        - `ep_tokens_sharded=False` (replicated tokens across EP ranks, e.g. `CP=1`
          inference/parity): computes local experts and sums via out-of-place
          `_ReplicatedEpAllReduceFn`.
        """
        orig_shape = x.shape
        flat_x = x.reshape(-1, orig_shape[-1])
        N, D = flat_x.shape

        weights, indices = self.router(flat_x, is_image_mask=is_image_mask)
        shared_out = self.shared_experts(flat_x)

        flat_idx = indices.reshape(-1)  # [N * topk]
        flat_w = weights.reshape(-1)  # [N * topk]
        tok_ids = torch.arange(N, device=x.device).repeat_interleave(self.topk)

        ep_world = 1
        if self.ep_group is not None:
            import torch.distributed as dist

            ep_world = dist.get_world_size(self.ep_group)

        if ep_world > 1 and ep_tokens_sharded:
            import torch.distributed as dist

            dst_ranks = torch.div(
                flat_idx, self.num_local_experts, rounding_mode="floor"
            )
            local_e = flat_idx - dst_ranks * self.num_local_experts
            send_order = torch.argsort(dst_ranks, stable=True)
            send_toks = tok_ids[send_order]
            send_local_e = local_e[send_order]
            send_probs = flat_w[send_order]

            send_counts_t = torch.bincount(dst_ranks, minlength=ep_world)
            recv_counts_t = torch.empty_like(send_counts_t)
            dist.all_to_all_single(recv_counts_t, send_counts_t, group=self.ep_group)
            send_splits = send_counts_t.tolist()
            recv_splits = recv_counts_t.tolist()
            total_recv = int(sum(recv_splits))

            recv_local_e = torch.empty(
                (total_recv,), dtype=send_local_e.dtype, device=x.device
            )
            dist.all_to_all_single(
                recv_local_e,
                send_local_e.contiguous(),
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=self.ep_group,
            )
            if send_probs.requires_grad:
                recv_probs = cast(
                    Tensor,
                    _AllToAllSingleFn.apply(
                        send_probs, recv_splits, send_splits, self.ep_group
                    ),
                )
            else:
                recv_probs = torch.empty(
                    (total_recv,), dtype=send_probs.dtype, device=x.device
                )
                dist.all_to_all_single(
                    recv_probs,
                    send_probs.contiguous(),
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                    group=self.ep_group,
                )

            send_x = flat_x.index_select(0, send_toks)
            recv_x = cast(
                Tensor,
                _AllToAllSingleFn.apply(
                    send_x, recv_splits, send_splits, self.ep_group
                ),
            )
            del send_x

            if total_recv > 0:
                e_order = torch.argsort(recv_local_e, stable=True)
                sorted_e = recv_local_e[e_order]
                sorted_x = recv_x.index_select(0, e_order)
                del recv_x
                sorted_probs = recv_probs.index_select(0, e_order)
                counts = torch.bincount(
                    sorted_e, minlength=self.num_local_experts
                ).tolist()
                sorted_out = self._run_experts_bounded(sorted_x, counts, sorted_probs)
                del sorted_x
                inv_e_order = torch.empty_like(e_order)
                inv_e_order[e_order] = torch.arange(total_recv, device=x.device)
                recv_out = sorted_out.index_select(0, inv_e_order)
                del sorted_out
            else:
                recv_out = recv_x.new_empty((0, D))
                del recv_x
                if is_moe_tail_recompute_skip_active() and torch.is_grad_enabled():
                    mark_moe_tail_fc2_skipped()

            skip_combine = bool(
                is_moe_tail_combine_skip_active() and torch.is_grad_enabled()
            )
            if skip_combine:
                moe_ctx = get_active_moe_tail_context()
                if moe_ctx is not None:
                    moe_ctx[0].stats.skipped_combine_calls += 1
            returned_out = cast(
                Tensor,
                _AllToAllSingleFn.apply(
                    recv_out, send_splits, recv_splits, self.ep_group, skip_combine
                ),
            )
            del recv_out
            routed_out = torch.zeros(
                (N, D), dtype=returned_out.dtype, device=x.device
            ).index_add(0, send_toks, returned_out)
            del returned_out
        else:
            # Permute tokens for local routed experts [expert_offset, expert_offset + num_local_experts).
            local_mask = (flat_idx >= self.expert_offset) & (
                flat_idx < self.expert_offset + self.num_local_experts
            )
            local_experts = flat_idx[local_mask] - self.expert_offset
            local_toks = tok_ids[local_mask]
            local_probs = flat_w[local_mask]

            if local_experts.numel() > 0:
                order = torch.argsort(local_experts, stable=True)
                sorted_experts = local_experts[order]
                sorted_toks = local_toks[order]
                sorted_probs = local_probs[order]
                counts = torch.bincount(
                    sorted_experts, minlength=self.num_local_experts
                ).tolist()
                permuted_x = flat_x.index_select(0, sorted_toks)
                expert_out, _ = self.experts(
                    permuted_x, counts, permuted_probs=sorted_probs
                )
                routed_out = torch.zeros(
                    (N, D), dtype=expert_out.dtype, device=x.device
                ).index_add(0, sorted_toks, expert_out)
            else:
                routed_out = torch.zeros((N, D), dtype=x.dtype, device=x.device)

            if ep_world > 1:
                routed_out = cast(
                    Tensor, _ReplicatedEpAllReduceFn.apply(routed_out, self.ep_group)
                )

        self._release_transient_moe_dispatcher_state()
        return (routed_out + shared_out).reshape(orig_shape)


# ---------------------------------------------------------------------------
# Pinned-Host 4-Stream mHC Boundary Activation Offload (DSV4.1)
# ---------------------------------------------------------------------------


@dataclass
class Dsv41MhcOffloadStats:
    steps: int = 0
    last_offloaded_layers: int = 0
    last_offloaded_bytes: int = 0
    total_packs: int = 0
    total_unpacks: int = 0
    short_microbatch_skips: int = 0


def parse_dsv41_mhc_offload_layers(
    num_layers: int,
    *,
    raw: str | None = None,
    is_cuda: bool = True,
    gpu_total_bytes: int | None = None,
) -> int:
    """Resolve `K` earliest 4-stream boundary layers to offload (`24` H200 / `12` B300)."""
    if num_layers <= 1:
        return 0
    env_val = (
        os.environ.get(DSV41_MHC_OFFLOAD_LAYERS_ENV, "auto") if raw is None else raw
    )
    cleaned = env_val.strip().lower()
    if cleaned in _OFF_VALUES:
        return 0
    max_offloadable = num_layers - 1
    if cleaned in _AUTO_VALUES:
        if not is_cuda or num_layers < _AUTO_MIN_NUM_LAYERS:
            return 0
        total_b = gpu_total_bytes
        if total_b is None and torch.cuda.is_available():
            try:
                total_b = int(
                    torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).total_memory
                )
            except Exception:
                total_b = None
        default_k = (
            DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_COMPACT_HBM
            if total_b is not None and 0 < total_b <= _COMPACT_HBM_BYTES_THRESHOLD
            else DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_HIGH_HBM
        )
        return min(default_k, max_offloadable)
    count = int(cleaned)
    if count < 0:
        raise ValueError(f"{DSV41_MHC_OFFLOAD_LAYERS_ENV} must be >= 0, got {count}")
    return min(count, max_offloadable)


_ACTIVE_DSV41_OFFLOAD_SESSION: ContextVar[_Dsv41MhcOffloadSession | None] = ContextVar(
    "art_dsv41_mhc_offload_session", default=None
)


class _OffloadHandle:
    __slots__ = (
        "layer_idx",
        "host_buf",
        "device",
        "dtype",
        "shape",
        "d2h_event",
        "prefetched",
    )

    def __init__(
        self,
        layer_idx: int,
        host_buf: Tensor,
        device: torch.device,
        dtype: torch.dtype,
        shape: tuple[int, ...],
        d2h_event: Any,
    ) -> None:
        self.layer_idx = layer_idx
        self.host_buf = host_buf
        self.device = device
        self.dtype = dtype
        self.shape = shape
        self.d2h_event = d2h_event
        self.prefetched: tuple[Tensor, Any] | None = None


class _Dsv41MhcOffloadSession:
    def __init__(
        self,
        controller: Dsv41MhcOffloadController,
        offload_layers: frozenset[int],
    ) -> None:
        self.controller = controller
        self.offload_layers = offload_layers
        self._active_layer: int | None = None
        self._active_tensor: Tensor | None = None
        self.handles: dict[int, _OffloadHandle] = {}
        self.packed_count = 0
        self.packed_bytes = 0

    def register_boundary(self, layer_idx: int, hidden_states: Tensor) -> None:
        if layer_idx in self.offload_layers and hidden_states.ndim == 4:
            self._active_layer = layer_idx
            self._active_tensor = hidden_states
        else:
            self._active_layer = None
            self._active_tensor = None

    def clear_boundary(self) -> None:
        self._active_layer = None
        self._active_tensor = None

    def pack_hook(self, tensor: Tensor) -> Any:
        if self._active_layer is None or tensor is not self._active_tensor:
            return tensor
        layer_idx = self._active_layer
        existing = self.handles.get(layer_idx)
        if existing is not None:
            return existing
        nbytes = tensor.numel() * tensor.element_size()
        if tensor.is_cuda:
            stream = self.controller.get_copy_stream(tensor.device)
            host_buf = self.controller.get_host_buffer(
                layer_idx, tensor.shape, tensor.dtype, pin=True
            )
            compute_stream = torch.cuda.current_stream(tensor.device)
            stream.wait_stream(compute_stream)
            with torch.cuda.stream(stream):
                host_buf.copy_(tensor, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
            tensor.record_stream(stream)
        else:
            host_buf = self.controller.get_host_buffer(
                layer_idx, tensor.shape, tensor.dtype, pin=False
            )
            host_buf.copy_(tensor)
            ev = None

        handle = _OffloadHandle(
            layer_idx=layer_idx,
            host_buf=host_buf,
            device=tensor.device,
            dtype=tensor.dtype,
            shape=tuple(tensor.shape),
            d2h_event=ev,
        )
        self.handles[layer_idx] = handle
        self.packed_count += 1
        self.packed_bytes += nbytes
        self.controller.stats.total_packs += 1
        return handle

    def _prefetch_prev(self, layer_idx: int) -> None:
        prev = self.handles.get(layer_idx - 1)
        if prev is None or prev.prefetched is not None or prev.device.type != "cuda":
            return
        stream = self.controller.get_copy_stream(prev.device)
        compute_stream = torch.cuda.current_stream(prev.device)
        dst = torch.empty(prev.shape, dtype=prev.dtype, device=prev.device)
        stream.wait_stream(compute_stream)
        if prev.d2h_event is not None:
            stream.wait_event(prev.d2h_event)
        with torch.cuda.stream(stream):
            dst.copy_(prev.host_buf, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(stream)
        dst.record_stream(stream)
        prev.prefetched = (dst, ev)

    def unpack_hook(self, packed: Any) -> Tensor:
        if not isinstance(packed, _OffloadHandle):
            return cast(Tensor, packed)
        self.controller.stats.total_unpacks += 1
        self._prefetch_prev(packed.layer_idx)
        if packed.prefetched is not None:
            dst, ev = packed.prefetched
            packed.prefetched = None
            if ev is not None and dst.is_cuda:
                torch.cuda.current_stream(dst.device).wait_event(ev)
                dst.record_stream(torch.cuda.current_stream(dst.device))
            return dst
        if packed.device.type == "cuda":
            compute_stream = torch.cuda.current_stream(packed.device)
            if packed.d2h_event is not None:
                compute_stream.wait_event(packed.d2h_event)
            return packed.host_buf.to(device=packed.device, non_blocking=True)
        return packed.host_buf.clone()


class Dsv41MhcOffloadController:
    """Selective pinned-host 4-stream mHC boundary activation offload for DSV4.1.

    Supports both CUDA (async non-blocking D2H + 1-layer-ahead H2D prefetch) and CPU
    (for exact bitwise offload unit tests), and automatically gates offload to `0` on
    short microbatches (`hidden_bytes < min_offload_bytes`).
    """

    def __init__(
        self,
        num_layers: int,
        *,
        offload_layers_override: int | None = None,
        min_offload_bytes: int = _SHORT_MICROBATCH_MIN_BYTES,
    ) -> None:
        self.num_layers = int(num_layers)
        self.offload_layers_override = offload_layers_override
        self.min_offload_bytes = int(min_offload_bytes)
        self.stats = Dsv41MhcOffloadStats()
        self._host_buffers: dict[int, Tensor] = {}
        self._copy_streams: dict[torch.device, Any] = {}

    def get_copy_stream(self, device: torch.device) -> Any:
        s = self._copy_streams.get(device)
        if s is None and device.type == "cuda":
            s = torch.cuda.Stream(device=device)
            self._copy_streams[device] = s
        return s

    def get_host_buffer(
        self,
        layer_idx: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        pin: bool,
    ) -> Tensor:
        buf = self._host_buffers.get(layer_idx)
        if buf is None or tuple(buf.shape) != tuple(shape) or buf.dtype != dtype:
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin)
            self._host_buffers[layer_idx] = buf
        return buf

    def resolve_offload_layers(
        self,
        *,
        is_cuda: bool,
        hidden_bytes: int | None = None,
    ) -> frozenset[int]:
        if (
            hidden_bytes is not None
            and self.offload_layers_override is None
            and hidden_bytes < self.min_offload_bytes
        ):
            self.stats.short_microbatch_skips += 1
            return frozenset()
        count = (
            min(self.offload_layers_override, max(0, self.num_layers - 1))
            if self.offload_layers_override is not None
            else parse_dsv41_mhc_offload_layers(self.num_layers, is_cuda=is_cuda)
        )
        return frozenset(range(1, count + 1))

    @contextmanager
    def checkpointed_forward_scope(
        self,
        *,
        is_cuda: bool,
        hidden_bytes: int | None = None,
    ) -> Iterator[_Dsv41MhcOffloadSession | None]:
        offload_layers = self.resolve_offload_layers(
            is_cuda=is_cuda, hidden_bytes=hidden_bytes
        )
        if not offload_layers:
            self.stats.steps += 1
            self.stats.last_offloaded_layers = 0
            self.stats.last_offloaded_bytes = 0
            yield None
            return
        session = _Dsv41MhcOffloadSession(self, offload_layers)
        tok = _ACTIVE_DSV41_OFFLOAD_SESSION.set(session)
        try:
            with torch.autograd.graph.saved_tensors_hooks(
                session.pack_hook, session.unpack_hook
            ):
                yield session
        finally:
            _ACTIVE_DSV41_OFFLOAD_SESSION.reset(tok)
            self.stats.steps += 1
            self.stats.last_offloaded_layers = session.packed_count
            self.stats.last_offloaded_bytes = session.packed_bytes


# ---------------------------------------------------------------------------
# Transformer Layer, Final Norm, and Checkpoint-Safe CED Carrier
# ---------------------------------------------------------------------------


class Dsv41TransformerLayer(nn.Module):
    """Single DeepSeek-V4.1-Flash layer (optional Engram + Single-Pass mHC + CSA2 + MoE).

    Explicitly consumes and returns `(hidden_states, pre_mix, compress_kv)` so
    `torch.utils.checkpoint` preserves exact cross-layer autograd across both
    Single-Pass mHC `pre_mix` AND CED `compress_kv` (Layers `20..39` -> `0..19`)!
    """

    def __init__(
        self,
        config: Dsv41Config,
        layer_id: int,
        *,
        num_local_experts: int | None = None,
        expert_offset: int = 0,
        ep_group: Any = None,
        engram_layout: EngramLayout | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dsv41_config = config
        self.layer_id = int(layer_id)
        self.layer_number = self.layer_id + 1
        self.is_last_layer = self.layer_id == config.num_hidden_layers - 1

        self.attn_norm = Dsv41RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.ffn_norm = Dsv41RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.hc_attn = Dsv41HyperConnection(
            hidden_size=config.hidden_size,
            hc_mult=config.hc_mult,
            hc_sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps,
            norm_eps=config.rms_norm_eps,
        )
        self.hc_ffn = Dsv41HyperConnection(
            hidden_size=config.hidden_size,
            hc_mult=config.hc_mult,
            hc_sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps,
            norm_eps=config.rms_norm_eps,
        )
        self.self_attention = Dsv41Attention(
            config, layer_id=self.layer_id, dtype=dtype
        )
        self.mlp = Dsv41MoELayer(
            config,
            num_local_experts=num_local_experts,
            expert_offset=expert_offset,
            ep_group=ep_group,
            dtype=dtype,
        )

        if self.layer_id in config.engram_layer_ids:
            layout = engram_layout or EngramLayout.from_config(config)
            self.engram: Dsv41Engram | None = Dsv41Engram(
                layer_id=self.layer_id,
                hidden_size=config.hidden_size,
                hc_mult=config.hc_mult,
                n_hash_cols=layout.n_hash_cols,
                head_dim=layout.head_dim,
                eps=config.rms_norm_eps,
                dtype=dtype,
            )
        else:
            self.engram = None

    def forward_attn_bsh(
        self,
        hidden_states: Tensor,
        pre_mix: Tensor,
        compress_kv: Tensor,
        shared_ctx: Dsv41SharedContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run Engram (optional) + Single-Pass mHC Attention sublayer on `[B, S, hc, D]`."""
        x = hidden_states
        # Optional Engram injection BEFORE attention mHC (layers 1, 14).
        if self.engram is not None and self.layer_id in shared_ctx.engram_hashes:
            x = self.engram(
                x,
                shared_ctx.engram_hashes[self.layer_id],
                token_mask=shared_ctx.engram_mask,
                prefetch_manager=shared_ctx.prefetch_manager,
                recompute_cache=get_shared_engram_recompute_cache(shared_ctx),
            )

        # Single-Pass mHC Attention sublayer.
        attn_pre, attn_post, attn_comb = self.hc_attn.mixes(x)
        attn_in = Dsv41HyperConnection.hc_pre(x, pre_mix)
        attn_out, compress_kv_out = self.self_attention.forward_bsh(
            self.attn_norm(attn_in),
            compress_kv,
            shared_ctx,
        )
        x = Dsv41HyperConnection.hc_post(attn_out, x, attn_post, attn_comb)
        return x, attn_pre, compress_kv_out

    def forward_ffn_bsh(
        self,
        hidden_states: Tensor,
        attn_pre: Tensor,
        shared_ctx: Dsv41SharedContext,
        *,
        padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run Single-Pass mHC FFN/MoE sublayer on `[B, S, hc, D]` (supports `moe_tail` cache)."""
        del padding_mask
        x = hidden_states
        ffn_pre, ffn_post, ffn_comb = self.hc_ffn.mixes(x)
        ffn_in = Dsv41HyperConnection.hc_pre(x, attn_pre)
        ep_tokens_sharded = (
            shared_ctx.cp_info is not None and shared_ctx.cp_info.cp_size > 1
        )
        ffn_normed = self.ffn_norm(ffn_in)
        tail_ctx = get_active_moe_tail_context()
        if tail_ctx is not None:
            cache, layer_id = tail_ctx
            if torch.is_grad_enabled() and cache.has(layer_id):
                cached = cache.pop(layer_id)
                assert cached is not None
                with moe_tail_recompute_skip_scope():
                    recomp_out = self.mlp(
                        ffn_normed, ep_tokens_sharded=ep_tokens_sharded
                    )
                ffn_out = replace_forward_value(recomp_out, cached)
            else:
                ffn_out = self.mlp(ffn_normed, ep_tokens_sharded=ep_tokens_sharded)
                cache.store(layer_id, ffn_out)
        else:
            ffn_out = self.mlp(ffn_normed, ep_tokens_sharded=ep_tokens_sharded)
        x = Dsv41HyperConnection.hc_post(ffn_out, x, ffn_post, ffn_comb)
        return x, ffn_pre

    def forward_bsh(
        self,
        hidden_states: Tensor,
        pre_mix: Tensor,
        compress_kv: Tensor,
        shared_ctx: Dsv41SharedContext,
        *,
        padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Forward on 4-stream `[B, S, hc, D]`; returns `(hidden_states, ffn_pre, compress_kv)`."""
        del padding_mask
        x, attn_pre, compress_kv_out = self.forward_attn_bsh(
            hidden_states, pre_mix, compress_kv, shared_ctx
        )
        x, ffn_pre = self.forward_ffn_bsh(x, attn_pre, shared_ctx)
        return x, ffn_pre, compress_kv_out


@dataclass(frozen=True)
class Dsv41AcPlan:
    """Dynamic per-layer activation checkpointing + recompute cache plan for one microbatch."""

    requested_mode: Dsv41AcMode
    effective_mode: Dsv41AcMode
    layer_modes: tuple[Dsv41LayerAcMode, ...]
    use_moe_tail_cache: bool
    use_engram_recompute_cache: bool
    allow_mhc_offload: bool
    free_bytes: int | None
    safety_margin_bytes: int
    estimated_saved_bytes: int
    s_local: int
    s_global: int

    @property
    def num_full_checkpointed(self) -> int:
        return sum(1 for m in self.layer_modes if m == "full")

    @property
    def num_attn_only_checkpointed(self) -> int:
        return sum(1 for m in self.layer_modes if m == "attn_only")

    @property
    def num_uncheckpointed(self) -> int:
        return sum(1 for m in self.layer_modes if m == "none")


_DSV41_AC_CALIBRATION_SCOPE: ContextVar[bool] = ContextVar(
    "art_dsv41_ac_calibration_scope", default=False
)


@contextmanager
def dsv41_ac_calibration_scope(active: bool = True) -> Iterator[None]:
    """Disable selective AC inside memory calibration / probing scopes."""
    tok = _DSV41_AC_CALIBRATION_SCOPE.set(bool(active))
    try:
        yield
    finally:
        _DSV41_AC_CALIBRATION_SCOPE.reset(tok)


def is_memory_calibration_active() -> bool:
    """Return True when ART's fixed-slope / peak memory calibration is active."""
    if _DSV41_AC_CALIBRATION_SCOPE.get():
        return True
    try:
        from art.trainer_rank import _memory as _tr_memory

        if (
            _tr_memory._FIXED_SLOPE_PROFILES.get()
            or _tr_memory._BOUNDED_FORWARD_PEAKS.get()
            or _tr_memory._DIRECT_FORWARD.get()
        ):
            return True
    except Exception:
        pass
    return False


def is_r3_full_recompute_required() -> bool:
    """Return True when active R3 routing replay expects full-layer recompute reuse."""
    try:
        from art.megatron.routing_replay import _active_routing_replay_controller

        controller = _active_routing_replay_controller()
    except Exception:
        return False
    if controller is None:
        return False
    return bool(getattr(controller, "_expect_recompute_reuse", False))


class _BackwardCacheGuard:
    """Clears microbatch recompute caches on backward completion or graph drop/OOM."""

    def __init__(self, *caches: Any) -> None:
        self._refs = [weakref.ref(c) for c in caches if c is not None]
        self._cleared = False

    def clear(self) -> None:
        if self._cleared:
            return
        self._cleared = True
        for ref in self._refs:
            cache = ref()
            if cache is not None:
                cache.clear()

    def __del__(self) -> None:
        self.clear()


def _attach_backward_cache_cleanup(output: Tensor, *caches: Any) -> None:
    """Ensure microbatch recompute caches clear after backward finishes or aborts."""
    active = [c for c in caches if c is not None]
    if not active or not output.requires_grad:
        return
    guard = _BackwardCacheGuard(*active)

    def _on_backward_start(grad: Tensor) -> Tensor:
        try:
            torch.autograd.Variable._execution_engine.queue_callback(guard.clear)
        except Exception:
            pass
        return grad

    output.register_hook(_on_backward_start)


def query_live_free_hbm_bytes(device: torch.device) -> int | None:
    """Return live free HBM bytes on CUDA (driver free + PyTorch cached-but-unallocated)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free_driver, _total = torch.cuda.mem_get_info(device)
        cached_free = max(
            0,
            int(torch.cuda.memory_reserved(device))
            - int(torch.cuda.memory_allocated(device)),
        )
        return int(free_driver) + int(cached_free)
    except Exception:
        return None


def _group_world_size(group: Any) -> int | None:
    if hasattr(group, "size") and callable(group.size):
        try:
            return int(group.size())
        except Exception:
            pass
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size(group))
    except Exception:
        pass
    return None


def _deduplicate_sync_groups(candidates: Sequence[Any]) -> tuple[Any, ...]:
    import torch.distributed as dist

    world_group = getattr(getattr(dist, "group", None), "WORLD", None)
    filtered: list[Any] = []
    seen_ids: set[int] = set()
    for grp in candidates:
        if grp is None or (world_group is not None and grp is world_group):
            continue
        gid = id(grp)
        if gid in seen_ids:
            continue
        size = _group_world_size(grp)
        if size is not None and size <= 1:
            continue
        seen_ids.add(gid)
        filtered.append(grp)
    if len(filtered) <= 1:
        return tuple(filtered)
    rank_sets: list[tuple[Any, frozenset[int] | None]] = []
    for grp in filtered:
        ranks: frozenset[int] | None = None
        try:
            if dist.is_available() and dist.is_initialized():
                ranks = frozenset(dist.get_process_group_ranks(grp))
        except Exception:
            ranks = None
        rank_sets.append((grp, ranks))
    result: list[Any] = []
    for idx, (grp, ranks) in enumerate(rank_sets):
        if ranks is not None:
            is_subset = False
            for j, (_other_grp, other_ranks) in enumerate(rank_sets):
                if j == idx or other_ranks is None:
                    continue
                if ranks < other_ranks or (ranks == other_ranks and j < idx):
                    is_subset = True
                    break
            if is_subset:
                continue
        result.append(grp)
    return tuple(result)


def _resolve_megatron_in_stage_ac_sync_groups() -> tuple[Any, ...]:
    """Return in-stage TP/CP/EP Megatron groups (never WORLD or PP/DP)."""
    try:
        from megatron.core import parallel_state as ps

        if not ps.model_parallel_is_initialized():
            return ()
        candidates: list[Any] = []
        for getter_name in (
            "get_tensor_and_context_parallel_group",
            "get_expert_tensor_and_model_parallel_group",
            "get_expert_model_parallel_group",
            "get_context_parallel_group",
            "get_tensor_model_parallel_group",
        ):
            getter = getattr(ps, getter_name, None)
            if callable(getter):
                try:
                    candidates.append(getter(check_initialized=False))
                except TypeError:
                    candidates.append(getter())
                except Exception:
                    pass
        return _deduplicate_sync_groups(candidates)
    except Exception:
        return ()


def resolve_in_stage_ac_sync_groups(
    layers: Sequence[Any],
    shared_ctx: Dsv41SharedContext,
) -> tuple[Any, ...]:
    """Resolve in-stage model-parallel/CP/EP sync groups for AC decisions (never WORLD)."""
    candidates: list[Any] = list(_resolve_megatron_in_stage_ac_sync_groups())
    if shared_ctx.cp_info is not None and shared_ctx.cp_info.cp_group is not None:
        candidates.append(shared_ctx.cp_info.cp_group)
    if layers:
        mlp = getattr(layers[0], "mlp", None)
        ep_group = getattr(mlp, "ep_group", None)
        if ep_group is not None:
            candidates.append(ep_group)
        attn = getattr(layers[0], "self_attention", None)
        cp_group = getattr(attn, "cp_group", None)
        if cp_group is not None:
            candidates.append(cp_group)
    return _deduplicate_sync_groups(candidates)


def resolve_collective_ac_inputs(
    *,
    device: torch.device,
    s_local: int,
    free_bytes: int | None,
    sync_group: Any = None,
) -> tuple[int | None, int]:
    """Synchronize `(min_free_bytes, max_s_local)` across in-stage ranks (never WORLD).

    Collective errors propagate rather than falling back silently so EP/CP ranks
    can never diverge on `layer_modes` and hang in downstream NCCL collectives.
    """
    if free_bytes is None:
        return None, int(s_local)
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return int(free_bytes), int(s_local)

    world_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if sync_group is None:
        groups = _resolve_megatron_in_stage_ac_sync_groups()
    elif isinstance(sync_group, (list, tuple)):
        groups = tuple(sync_group)
    else:
        groups = (sync_group,)

    for grp in groups:
        if grp is None or (world_group is not None and grp is world_group):
            raise ValueError(
                "resolve_collective_ac_inputs requires an in-stage CP/TP/EP group "
                "and must never synchronize over WORLD."
            )

    if not groups:
        return int(free_bytes), int(s_local)

    backend_dev = device if device.type == "cuda" else torch.device("cpu")
    vec = torch.tensor(
        [-int(free_bytes), int(s_local)],
        dtype=torch.int64,
        device=backend_dev,
    )
    for grp in groups:
        dist.all_reduce(vec, op=dist.ReduceOp.MAX, group=grp)
    min_free = max(0, -int(vec[0].item()))
    max_s_local = int(vec[1].item())
    return min_free, max_s_local


def build_dsv41_ac_plan(
    *,
    num_layers: int,
    s_local: int,
    s_global: int,
    batch_size: int = 1,
    hidden_size: int = 5120,
    moe_intermediate_size: int = 2304,
    topk: int = 6,
    num_heads: int = 64,
    head_dim: int = 512,
    qk_rope_head_dim: int = 64,
    q_lora_rank: int = 1280,
    o_lora_rank: int = 1024,
    hc_mult: int = 4,
    engram_layer_ids: Sequence[int] = (1, 14),
    engram_hash_cols: int = 24,
    engram_head_dim: int = 256,
    free_bytes: int | None = None,
    safety_margin_bytes: int = _AC_SAFETY_MARGIN_BYTES,
    long_context_threshold: int = _LONG_CONTEXT_FULL_AC_GLOBAL_SEQ,
    mode: Dsv41AcMode | None = None,
    moe_tail_cache_requested: bool | None = None,
    engram_cache_requested: bool | None = None,
    r3_full_recompute_required: bool | None = None,
    calibration_active: bool | None = None,
) -> Dsv41AcPlan:
    """Build a memory-gated AC + recompute-cache plan preserving >=15 GiB HBM safety margin.

    In `auto` mode, packs layers from the tail upward first into `"attn_only"` (which
    eliminates expensive MoE + HybridEP recompute for ~1.59 GiB/layer at 35K/CP8) and
    then upgrades `"attn_only"` -> `"none"` with any remaining HBM budget above the
    15 GiB safety margin. At long context (`s_global > long_context_threshold`, e.g.
    262K), during fixed-slope memory calibration, when R3 routing replay expects full
    recompute reuse, or when live free HBM cannot cover `safety_margin_bytes`, cleanly
    uses `full` checkpointing + mHC host offload.
    """
    n_layers = max(1, int(num_layers))
    req_mode: Dsv41AcMode = parse_dsv41_ac_mode() if mode is None else mode
    want_moe_tail = (
        dsv41_moe_tail_cache_enabled()
        if moe_tail_cache_requested is None
        else bool(moe_tail_cache_requested)
    )
    want_engram_cache = (
        dsv41_async_engram_enabled()
        if engram_cache_requested is None
        else bool(engram_cache_requested)
    )
    cal_active = (
        is_memory_calibration_active()
        if calibration_active is None
        else bool(calibration_active)
    )
    r3_req = (
        is_r3_full_recompute_required()
        if r3_full_recompute_required is None
        else bool(r3_full_recompute_required)
    )
    b_tok = max(1, int(batch_size) * int(s_local))
    # Conservative 1.35x multiplier accounts for EP token imbalance and allocator slack.
    moe_tail_per_layer = b_tok * int(hidden_size) * 2
    engram_layers_present = [int(i) for i in engram_layer_ids if 0 <= int(i) < n_layers]
    engram_cache_per_layer = (
        b_tok
        * int(engram_hash_cols)
        * (int(engram_head_dim) + max(1, int(engram_head_dim) // 32))
    )
    engram_total_bytes = len(engram_layers_present) * engram_cache_per_layer
    # Budget 3x 4-stream tensors (un-offloaded layer boundary + post-attn + post-ffn)
    # so converting a layer from full-AC + mHC-offload to attn_only never adds
    # unbudgeted HBM.
    ffn_keep_per_layer = int(
        1.35
        * b_tok
        * (
            3 * int(hc_mult) * int(hidden_size)
            + int(topk) * (int(hidden_size) + 3 * int(moe_intermediate_size))
            + 4 * int(moe_intermediate_size)
        )
        * 2
    )
    attn_keep_extra = int(
        1.35
        * b_tok
        * (
            4 * int(hc_mult) * int(hidden_size)
            + int(num_heads) * (2 * int(head_dim) + int(qk_rope_head_dim))
            + int(q_lora_rank)
            + int(o_lora_rank)
        )
        * 2
    )
    full_keep_per_layer = ffn_keep_per_layer + attn_keep_extra

    # 1. Long-context (e.g. 262K) safety guard OR active memory calibration:
    # always uniform full AC + mHC offload with zero extra caches so fixed-slope
    # memory profilers never observe a step-discontinuity at any sequence length.
    if int(s_global) > int(long_context_threshold) or cal_active:
        return Dsv41AcPlan(
            requested_mode=req_mode,
            effective_mode="full",
            layer_modes=("full",) * n_layers,
            use_moe_tail_cache=False,
            use_engram_recompute_cache=False,
            allow_mhc_offload=True,
            free_bytes=free_bytes,
            safety_margin_bytes=int(safety_margin_bytes),
            estimated_saved_bytes=0,
            s_local=int(s_local),
            s_global=int(s_global),
        )

    # 2. Explicit full AC mode OR active R3 routing replay expecting full recompute:
    # disable attn_only/none so every MoE router executes its Pass 2 recompute reuse.
    if req_mode == "full" or r3_req:
        budget = (
            None
            if free_bytes is None
            else max(0, int(free_bytes) - int(safety_margin_bytes))
        )
        moe_tail_total = n_layers * moe_tail_per_layer
        use_tail = bool(want_moe_tail and (budget is None or moe_tail_total <= budget))
        est = moe_tail_total if use_tail else 0
        rem = None if budget is None else budget - est
        use_eng = bool(
            want_engram_cache
            and engram_total_bytes > 0
            and (rem is None or engram_total_bytes <= rem)
        )
        if use_eng:
            est += engram_total_bytes
        return Dsv41AcPlan(
            requested_mode=req_mode,
            effective_mode="full",
            layer_modes=("full",) * n_layers,
            use_moe_tail_cache=use_tail,
            use_engram_recompute_cache=use_eng,
            allow_mhc_offload=True,
            free_bytes=free_bytes,
            safety_margin_bytes=int(safety_margin_bytes),
            estimated_saved_bytes=est,
            s_local=int(s_local),
            s_global=int(s_global),
        )

    # 3. CPU / no-HBM-info fallback for auto vs selective.
    if free_bytes is None:
        if req_mode == "selective":
            return Dsv41AcPlan(
                requested_mode=req_mode,
                effective_mode="selective",
                layer_modes=("attn_only",) * n_layers,
                use_moe_tail_cache=False,
                use_engram_recompute_cache=bool(
                    want_engram_cache and engram_total_bytes > 0
                ),
                allow_mhc_offload=False,
                free_bytes=None,
                safety_margin_bytes=int(safety_margin_bytes),
                estimated_saved_bytes=0,
                s_local=int(s_local),
                s_global=int(s_global),
            )
        return Dsv41AcPlan(
            requested_mode=req_mode,
            effective_mode="full",
            layer_modes=("full",) * n_layers,
            use_moe_tail_cache=want_moe_tail,
            use_engram_recompute_cache=bool(
                want_engram_cache and engram_total_bytes > 0
            ),
            allow_mhc_offload=True,
            free_bytes=None,
            safety_margin_bytes=int(safety_margin_bytes),
            estimated_saved_bytes=0,
            s_local=int(s_local),
            s_global=int(s_global),
        )

    # 4. Live HBM-budgeted planning (`auto` or `selective`) with >= safety_margin_bytes free.
    budget = max(0, int(free_bytes) - int(safety_margin_bytes))
    if budget == 0:
        return Dsv41AcPlan(
            requested_mode=req_mode,
            effective_mode="full",
            layer_modes=("full",) * n_layers,
            use_moe_tail_cache=False,
            use_engram_recompute_cache=False,
            allow_mhc_offload=True,
            free_bytes=int(free_bytes),
            safety_margin_bytes=int(safety_margin_bytes),
            estimated_saved_bytes=0,
            s_local=int(s_local),
            s_global=int(s_global),
        )

    # In `auto` mode, if ALL layers fit completely uncheckpointed ("none"), skip caches & AC!
    if req_mode == "auto" and n_layers * full_keep_per_layer <= budget:
        return Dsv41AcPlan(
            requested_mode=req_mode,
            effective_mode="selective",
            layer_modes=("none",) * n_layers,
            use_moe_tail_cache=False,
            use_engram_recompute_cache=False,
            allow_mhc_offload=False,
            free_bytes=int(free_bytes),
            safety_margin_bytes=int(safety_margin_bytes),
            estimated_saved_bytes=n_layers * full_keep_per_layer,
            s_local=int(s_local),
            s_global=int(s_global),
        )

    est = 0
    remaining = budget
    if want_engram_cache and engram_total_bytes > 0 and engram_total_bytes <= remaining:
        use_eng_budget = True
        remaining -= engram_total_bytes
        est += engram_total_bytes
    else:
        use_eng_budget = False

    # First pack layers into "attn_only" (eliminating expensive MoE/HybridEP recompute per GiB),
    # while preserving `moe_tail` cache for any remaining "full" checkpointed layers.
    all_fit_attn_only = n_layers * ffn_keep_per_layer <= remaining
    if want_moe_tail and not all_fit_attn_only:
        base_tail = n_layers * moe_tail_per_layer
        if base_tail <= remaining:
            delta = max(1, ffn_keep_per_layer - moe_tail_per_layer)
            n_attn_only = min(n_layers, (remaining - base_tail) // delta)
            n_full = n_layers - n_attn_only
            use_tail = n_full > 0
            used_ffn = n_attn_only * ffn_keep_per_layer + (
                n_full * moe_tail_per_layer if use_tail else 0
            )
        else:
            n_attn_only = min(n_layers, remaining // max(1, ffn_keep_per_layer))
            n_full = n_layers - n_attn_only
            use_tail = False
            used_ffn = n_attn_only * ffn_keep_per_layer
    else:
        n_attn_only = min(n_layers, remaining // max(1, ffn_keep_per_layer))
        n_full = n_layers - n_attn_only
        use_tail = False
        used_ffn = n_attn_only * ffn_keep_per_layer

    remaining_after_ffn = remaining - used_ffn
    n_none = 0
    if req_mode == "auto" and n_attn_only > 0 and attn_keep_extra > 0:
        # Upgrade tail "attn_only" layers to "none" with any remaining HBM budget.
        n_none = min(n_attn_only, remaining_after_ffn // attn_keep_extra)
        n_attn_only -= n_none
        est += used_ffn + n_none * attn_keep_extra
    else:
        est += used_ffn

    layer_modes: tuple[Dsv41LayerAcMode, ...] = (
        ("full",) * n_full + ("attn_only",) * n_attn_only + ("none",) * n_none
    )
    use_eng = bool(
        use_eng_budget
        and any(layer_modes[lid] != "none" for lid in engram_layers_present)
    )
    if not use_eng and use_eng_budget:
        est -= engram_total_bytes
    return Dsv41AcPlan(
        requested_mode=req_mode,
        effective_mode="selective" if (n_none > 0 or n_attn_only > 0) else "full",
        layer_modes=layer_modes,
        use_moe_tail_cache=use_tail,
        use_engram_recompute_cache=use_eng,
        allow_mhc_offload=(n_full > 1),
        free_bytes=int(free_bytes),
        safety_margin_bytes=int(safety_margin_bytes),
        estimated_saved_bytes=est,
        s_local=int(s_local),
        s_global=int(s_global),
    )


class Dsv41FinalNorm(nn.Module):
    """Final RMSNorm (`eps=1e-20`) after Layer 39's Single-Pass mHC `hc_pre` collapse."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.norm = Dsv41RMSNorm(hidden_size, eps=eps, dtype=dtype)

    @property
    def weight(self) -> nn.Parameter:
        return self.norm.weight

    def forward(
        self,
        hidden_states: Tensor,
        pre_mix: Tensor | None = None,
    ) -> Tensor:
        x = hidden_states
        if x.ndim == 4:
            if pre_mix is None:
                raise ValueError(
                    "Dsv41FinalNorm received 4-stream hidden_states without final pre_mix."
                )
            x = Dsv41HyperConnection.hc_pre(x, pre_mix)
        return self.norm(x)


def dsv41_decoder_forward(
    layers: Sequence[Dsv41TransformerLayer],
    hidden_states: Tensor,
    shared_ctx: Dsv41SharedContext,
    *,
    recompute: bool = False,
    offload_controller: Dsv41MhcOffloadController | None = None,
    moe_tail_cache: Dsv41MoeTailCache | None = None,
    free_bytes_override: int | None = None,
    ac_plan_out: list[Dsv41AcPlan] | None = None,
) -> tuple[Tensor, Tensor]:
    """Run the 40-layer DSV4.1 decoder stack with explicit `(x, pre_mix, compress_kv)` carrier.

    Args:
      layers: sequence of `Dsv41TransformerLayer`s (`0..L-1`).
      hidden_states: `[B, S, D]` token embeddings (expanded to `[B, S, 4, D]` here).
      shared_ctx: per-forward detached non-differentiable context.
      recompute: when True, applies activation checkpointing according to
        `ART_DSV41_AC_MODE` (`auto` | `full` | `selective`), carrying
        `(x, pre_mix, compress_kv)` explicitly across checkpoint boundaries so
        Layers `21..39` backprop exact gradients through Layer `20`'s `compress_kv`
        into Layers `0..19` encoder adapters!
      offload_controller: optional `Dsv41MhcOffloadController` for pinned-host offload
        of the earliest `K` four-stream boundary inputs.
      moe_tail_cache: optional `Dsv41MoeTailCache` instance (created automatically when
        needed if not passed).
      free_bytes_override: optional override for live free HBM bytes (for unit tests).
      ac_plan_out: optional list populated with the resolved `Dsv41AcPlan`.

    Returns:
      `(hidden_states_4stream [B, S, hc, D], final_pre_mix [B, S, hc])`.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    cfg = layers[0].dsv41_config
    B, S, _ = hidden_states.shape
    x = Dsv41HyperConnection.expand(hidden_states, cfg.hc_mult)
    pre_mix = Dsv41HyperConnection.initial_pre_mix(
        (B, S), cfg.hc_mult, device=hidden_states.device
    )
    compress_kv = hidden_states.new_empty((B, 0, cfg.head_dim))

    engram_by_layer = {
        layer.layer_id: layer.engram
        for layer in layers
        if layer.engram is not None and layer.engram.host_table is not None
    }
    prefetched_layers: set[int] = set()

    engram_recompute_cache: EngramRecomputeCache | None = None

    def _prefetch_engram_layer(target_id: int) -> None:
        pm = shared_ctx.prefetch_manager
        if pm is None or target_id in prefetched_layers:
            return
        eng = engram_by_layer.get(target_id)
        if (
            eng is not None
            and eng.host_table is not None
            and target_id in shared_ctx.engram_hashes
        ):
            pm.prefetch(
                target_id,
                eng.host_table,
                shared_ctx.engram_hashes[target_id],
                x.device,
                recompute_cache=engram_recompute_cache,
            )
            prefetched_layers.add(target_id)

    def _maybe_prefetch_ahead(cur_layer_id: int) -> None:
        if dsv41_async_engram_enabled():
            _prefetch_engram_layer(cur_layer_id + 2)
        _prefetch_engram_layer(cur_layer_id + 1)

    if not recompute:
        set_shared_engram_recompute_cache(shared_ctx, None)
        pm = shared_ctx.prefetch_manager
        if pm is not None:
            pm.begin_step(cache_recompute_layers=None)
            if dsv41_async_engram_enabled():
                for lid in sorted(engram_by_layer):
                    if lid <= 2:
                        _prefetch_engram_layer(lid)
        try:
            for layer in layers:
                _maybe_prefetch_ahead(layer.layer_id)
                x, pre_mix, compress_kv = layer.forward_bsh(
                    x, pre_mix, compress_kv, shared_ctx
                )
        except BaseException:
            if pm is not None:
                pm.clear()
            raise
        return x, pre_mix

    cp_size = int(shared_ctx.cp_info.cp_size) if shared_ctx.cp_info is not None else 1
    s_global = (
        int(shared_ctx.cp_info.global_seq_len)
        if shared_ctx.cp_info is not None
        else int(S) * cp_size
    )
    req_mode = parse_dsv41_ac_mode()
    want_tail = dsv41_moe_tail_cache_enabled()
    r3_req = is_r3_full_recompute_required()
    cal_active = is_memory_calibration_active()
    needs_collective_ac = (req_mode != "full" and not r3_req and not cal_active) or (
        want_tail and not cal_active
    )
    if needs_collective_ac:
        raw_free = (
            free_bytes_override
            if free_bytes_override is not None
            else query_live_free_hbm_bytes(x.device)
        )
        sync_groups = resolve_in_stage_ac_sync_groups(layers, shared_ctx)
        free_bytes, s_local_sync = resolve_collective_ac_inputs(
            device=x.device,
            s_local=int(S),
            free_bytes=raw_free,
            sync_group=sync_groups,
        )
    else:
        free_bytes = free_bytes_override
        s_local_sync = int(S)
    s_global_sync = max(s_global, s_local_sync * cp_size)
    plan = build_dsv41_ac_plan(
        num_layers=len(layers),
        s_local=s_local_sync,
        s_global=s_global_sync,
        batch_size=int(B),
        hidden_size=cfg.hidden_size,
        moe_intermediate_size=cfg.moe_intermediate_size,
        topk=cfg.num_experts_per_tok,
        num_heads=cfg.num_attention_heads,
        head_dim=cfg.head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        q_lora_rank=cfg.q_lora_rank,
        o_lora_rank=cfg.o_lora_rank,
        hc_mult=cfg.hc_mult,
        engram_layer_ids=cfg.engram_layer_ids,
        engram_hash_cols=max(1, cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads,
        engram_head_dim=cfg.engram_head_dim,
        free_bytes=free_bytes,
        mode=req_mode,
        moe_tail_cache_requested=want_tail,
        r3_full_recompute_required=r3_req,
        calibration_active=cal_active,
    )
    if ac_plan_out is not None:
        ac_plan_out.append(plan)

    grad_active = torch.is_grad_enabled()
    active_tail_cache: Dsv41MoeTailCache | None = None
    if plan.use_moe_tail_cache and grad_active:
        active_tail_cache = (
            moe_tail_cache if moe_tail_cache is not None else Dsv41MoeTailCache()
        )
        active_tail_cache.clear()

    engram_cache_layers: set[int] = set()
    if plan.use_engram_recompute_cache and grad_active:
        for idx, layer in enumerate(layers):
            if layer.layer_id in engram_by_layer and plan.layer_modes[idx] != "none":
                engram_cache_layers.add(layer.layer_id)
    if engram_cache_layers:
        engram_recompute_cache = EngramRecomputeCache(engram_cache_layers)
    set_shared_engram_recompute_cache(shared_ctx, engram_recompute_cache)

    pm = shared_ctx.prefetch_manager
    if pm is not None:
        pm.begin_step(cache_recompute_layers=None)
        if dsv41_async_engram_enabled():
            for lid in sorted(engram_by_layer):
                if lid <= 2:
                    _prefetch_engram_layer(lid)

    hidden_bytes = x.numel() * x.element_size()
    if offload_controller is not None and plan.allow_mhc_offload:
        scope_cm: Any = offload_controller.checkpointed_forward_scope(
            is_cuda=x.is_cuda, hidden_bytes=hidden_bytes
        )
    else:
        scope_cm = nullcontext(None)

    try:
        with scope_cm as session:
            for idx, layer in enumerate(layers):
                _maybe_prefetch_ahead(layer.layer_id)
                lmode = plan.layer_modes[idx]
                if lmode == "none":
                    x, pre_mix, compress_kv = layer.forward_bsh(
                        x, pre_mix, compress_kv, shared_ctx
                    )
                    continue

                if session is not None and lmode == "full":
                    session.register_boundary(idx, x)

                if lmode == "attn_only":

                    def _make_attn_step(_layer: Dsv41TransformerLayer) -> Any:
                        def _step(
                            _x: Tensor, _pre: Tensor, _ckv: Tensor
                        ) -> tuple[Tensor, Tensor, Tensor]:
                            return _layer.forward_attn_bsh(_x, _pre, _ckv, shared_ctx)

                        return _step

                    try:
                        x, attn_pre, compress_kv = cast(
                            tuple[Tensor, Tensor, Tensor],
                            torch_checkpoint(
                                _make_attn_step(layer),
                                x,
                                pre_mix,
                                compress_kv,
                                use_reentrant=False,
                            ),
                        )
                    finally:
                        if session is not None:
                            session.clear_boundary()
                    x, pre_mix = layer.forward_ffn_bsh(x, attn_pre, shared_ctx)
                    continue

                def _make_step(
                    _layer: Dsv41TransformerLayer,
                    _cache: Dsv41MoeTailCache | None,
                ) -> Any:
                    def _step(
                        _x: Tensor, _pre: Tensor, _ckv: Tensor
                    ) -> tuple[Tensor, Tensor, Tensor]:
                        if _cache is not None:
                            with _cache.layer_scope(_layer.layer_id):
                                return _layer.forward_bsh(_x, _pre, _ckv, shared_ctx)
                        return _layer.forward_bsh(_x, _pre, _ckv, shared_ctx)

                    return _step

                try:
                    x, pre_mix, compress_kv = cast(
                        tuple[Tensor, Tensor, Tensor],
                        torch_checkpoint(
                            _make_step(layer, active_tail_cache),
                            x,
                            pre_mix,
                            compress_kv,
                            use_reentrant=False,
                        ),
                    )
                finally:
                    if session is not None:
                        session.clear_boundary()
    except BaseException:
        if engram_recompute_cache is not None:
            engram_recompute_cache.clear()
        if active_tail_cache is not None:
            active_tail_cache.clear()
        if pm is not None:
            pm.clear()
        raise

    _attach_backward_cache_cleanup(x, engram_recompute_cache, active_tail_cache)
    return x, pre_mix


class Dsv41Model(nn.Module):
    """End-to-end DeepSeek-V4.1-Flash model built on `Dsv41TransformerLayer`.

    Used for:
      - Exact forward/backward reference parity vs `dsv41_ref/inference/model.py`
      - Full-recompute CED autograd parity (`recompute=False` vs `recompute=True`,
        with and without mHC offload)
      - Packed varlen / prefix-tree zero-leakage tests and CP equivalence tests.
    """

    def __init__(
        self,
        config: Dsv41Config,
        *,
        num_local_experts: int | None = None,
        expert_offset: int = 0,
        ep_group: Any = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dsv41_config = config
        self.engram_layout = EngramLayout.from_config(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                Dsv41TransformerLayer(
                    config,
                    layer_id=i,
                    num_local_experts=num_local_experts,
                    expert_offset=expert_offset,
                    ep_group=ep_group,
                    engram_layout=self.engram_layout,
                    dtype=dtype,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = Dsv41FinalNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.output_layer = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=dtype
        )
        self.lm_head_lora: nn.Module | None = None

    def attach_engram_tables(self, tables: dict[int, HostEngramTable]) -> None:
        for layer in self.layers:
            dlayer = cast(Dsv41TransformerLayer, layer)
            if dlayer.engram is not None and dlayer.layer_id in tables:
                dlayer.engram.set_host_table(tables[dlayer.layer_id])

    def forward(
        self,
        input_ids: Tensor,
        *,
        engram_hashes: dict[int, Tensor] | None = None,
        engram_mask: Tensor | None = None,
        prefix_tree: Dsv41PrefixTreeState | None = None,
        cp_info: Dsv41ContextParallelInfo | None = None,
        recompute: bool = False,
        offload_controller: Dsv41MhcOffloadController | None = None,
        prefetch_manager: EngramPrefetchManager | None = None,
        moe_tail_cache: Dsv41MoeTailCache | None = None,
        free_bytes_override: int | None = None,
        ac_plan_out: list[Dsv41AcPlan] | None = None,
        fake_quant: bool | None = None,
        fp32_logits: bool = True,
    ) -> Tensor:
        x = self.embed(input_ids)
        shared_ctx = Dsv41SharedContext(
            engram_hashes=dict(engram_hashes) if engram_hashes else {},
            engram_mask=engram_mask,
            prefix_tree=prefix_tree,
            cp_info=cp_info,
            prefetch_manager=prefetch_manager,
            fake_quant=fake_quant,
        )
        x_4stream, final_pre = dsv41_decoder_forward(
            cast(Sequence[Dsv41TransformerLayer], list(self.layers)),
            x,
            shared_ctx,
            recompute=recompute,
            offload_controller=offload_controller,
            moe_tail_cache=moe_tail_cache,
            free_bytes_override=free_bytes_override,
            ac_plan_out=ac_plan_out,
        )
        h = self.norm(x_4stream, final_pre)
        if fp32_logits:
            logits = F.linear(h.float(), self.output_layer.weight.float())
            if self.lm_head_lora is not None:
                logits = logits + self.lm_head_lora(h).float()
            return logits
        logits = self.output_layer(h)
        if self.lm_head_lora is not None:
            logits = logits + self.lm_head_lora(h)
        return logits


__all__ = [
    "DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_COMPACT_HBM",
    "DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_HIGH_HBM",
    "DSV41_AC_MODE_ENV",
    "DSV41_FUSED_MHC_ENV",
    "DSV41_MHC_OFFLOAD_LAYERS_ENV",
    "Dsv41AcMode",
    "Dsv41AcPlan",
    "Dsv41FinalNorm",
    "Dsv41HyperConnection",
    "Dsv41LayerAcMode",
    "Dsv41MhcOffloadController",
    "Dsv41MhcOffloadStats",
    "Dsv41MoELayer",
    "Dsv41Model",
    "Dsv41RMSNorm",
    "Dsv41Router",
    "Dsv41SharedExpertMLP",
    "Dsv41TransformerLayer",
    "build_dsv41_ac_plan",
    "dsv41_ac_calibration_scope",
    "dsv41_decoder_forward",
    "dsv41_fused_mhc_enabled",
    "is_memory_calibration_active",
    "is_r3_full_recompute_required",
    "parse_dsv41_ac_mode",
    "parse_dsv41_mhc_offload_layers",
    "query_live_free_hbm_bytes",
    "resolve_collective_ac_inputs",
    "resolve_in_stage_ac_sync_groups",
]
