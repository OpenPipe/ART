"""Qwen4 normalization and HC-4 gated residual modules.

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextRMSNorm`,
`Qwen4MoeTextRMSNormGated`, and `Qwen4MoeTextGatedResidual` bit-for-bit:
  - `Qwen4RMSNorm`: zero-centered `(1 + weight)` scaling with optional
    `group_size` (used with `group_size=2048` on `8192`-dim HC-4/PLE tensors
    and `group_size=None` on Q/K/indexer norms).
  - `Qwen4RMSNormGatedWeight`: standard `weight` scaling (NO `1 + weight`;
    initialized to ones) used by GDN's sigmoid-gated output norm.
  - `Qwen4GatedResidual`: HC-4 (`hc_count=4`, `hc_lowrank=256`) pre-block
    stream mixer + injection weight generator (`use_combine=True`) and final
    stream collapse (`use_combine=False`, `Qwen4FinalMixer`).

When `ART_QWEN4_FUSED_HC=1` (default) on CUDA, hot elementwise/normalization
paths execute via single-pass fused Triton fwd+bwd kernels with viewless
outputs (`_base is None`) and zero `[S, 8192]` FP32 intermediate allocations.
Set `ART_QWEN4_FUSED_HC=0` to restore pure eager PyTorch execution.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from megatron.core.transformer.module import MegatronModule as _BaseFinalMixerModule
    from megatron.core.transformer.transformer_config import TransformerConfig
else:
    try:
        from megatron.core.transformer.module import (
            MegatronModule as _BaseFinalMixerModule,
        )
    except ImportError:
        _BaseFinalMixerModule = nn.Module
    TransformerConfig = Any

try:  # pragma: no cover - optional on CPU-only macOS hosts
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = cast(Any, None)
    tl = cast(Any, None)
    _HAS_TRITON = False

QWEN4_FUSED_HC_ENV = "ART_QWEN4_FUSED_HC"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def qwen4_fused_hc_enabled(raw: str | None = None) -> bool:
    """Return True when fused Triton HC-4 / RMSNorm / GDN-gated-norm kernels are enabled."""
    value = (
        (os.environ.get(QWEN4_FUSED_HC_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value == "" or value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(
        f"{QWEN4_FUSED_HC_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


def _num_warps_for_block(block_d: int) -> int:
    if block_d <= 128:
        return 4
    if block_d <= 512:
        return 4
    return 8


def _can_use_triton_cuda(*tensors: Tensor) -> bool:
    return _HAS_TRITON and qwen4_fused_hc_enabled() and all(t.is_cuda for t in tensors)


# ---------------------------------------------------------------------------
# Fused Triton Kernels (CUDA fast path)
# ---------------------------------------------------------------------------

if _HAS_TRITON:  # pragma: no cover - CUDA fast path

    @triton.jit
    def _qwen4_rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        G,
        D,
        eps,
        ZERO_CENTERED: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        row_idx = n * G + g
        base_x = row_idx * D
        base_w = g * D

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            tl.store(rstd_ptr + row_idx, rstd)
            y = (x * rstd) * w
            tl.store(y_ptr + base_x + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
        else:
            sum_x2 = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
                sum_x2 += tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(sum_x2 / D + eps)
            tl.store(rstd_ptr + row_idx, rstd)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                y = (x * rstd) * w
                tl.store(y_ptr + base_x + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _qwen4_rmsnorm_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        G,
        D,
        ZERO_CENTERED: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        row_idx = n * G + g
        base_x = row_idx * D
        base_w = g * D
        rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w
            dy = tl.load(dy_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
            dy_w = dy * w
            coeff = tl.sum(dy_w * x, axis=0) * (rstd * rstd) / D
            dx = rstd * (dy_w - coeff * x)
            tl.store(dx_ptr + base_x + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        else:
            dot = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                dy = tl.load(dy_ptr + base_x + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                dot += tl.sum(dy * w * x, axis=0)
            coeff = dot * (rstd * rstd) / D
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                dy = tl.load(dy_ptr + base_x + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                dx = rstd * (dy * w - coeff * x)
                tl.store(
                    dx_ptr + base_x + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                )

    @triton.jit
    def _qwen4_rmsnorm_bwd_dx_dw_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        N,
        G,
        D,
        num_ctas,
        ZERO_CENTERED: tl.constexpr,
        NEED_DX: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        base_w = g * D
        partial_base = (cid * G + g) * D

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            w = tl.load(w_ptr + base_w + offs, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w
            acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
            for n in range(cid, N, num_ctas):
                row_idx = n * G + g
                base_x = row_idx * D
                rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)
                x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base_x + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                acc_dw += dy * (x * rstd)
                if NEED_DX:
                    dy_w = dy * w
                    coeff = tl.sum(dy_w * x, axis=0) * (rstd * rstd) / D
                    dx = rstd * (dy_w - coeff * x)
                    tl.store(
                        dx_ptr + base_x + offs,
                        dx.to(dx_ptr.dtype.element_ty),
                        mask=mask,
                    )
            tl.store(partial_dw_ptr + partial_base + offs, acc_dw, mask=mask)
        else:
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
                for n in range(cid, N, num_ctas):
                    row_idx = n * G + g
                    base_x = row_idx * D
                    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)
                    x = tl.load(x_ptr + base_x + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dy = tl.load(dy_ptr + base_x + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    acc_dw += dy * (x * rstd)
                tl.store(partial_dw_ptr + partial_base + offs, acc_dw, mask=mask)

    @triton.jit
    def _scaled_silu_fwd_kernel(
        x_ptr,
        y_ptr,
        numel,
        inv_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out_ty = y_ptr.dtype.element_ty
        t = (x * inv_scale).to(out_ty).to(tl.float32)
        y = t * tl.sigmoid(t)
        tl.store(y_ptr + offs, y.to(out_ty), mask=mask)

    @triton.jit
    def _scaled_silu_bwd_kernel(
        x_ptr,
        dy_ptr,
        dx_ptr,
        numel,
        inv_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t = x * inv_scale
        s = tl.sigmoid(t)
        dx = dy * (s * (1.0 + t * (1.0 - s))) * inv_scale
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _scaled_sigmoid2_fwd_kernel(
        x_ptr,
        y_ptr,
        numel,
        inv_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out_ty = y_ptr.dtype.element_ty
        t = (x * inv_scale).to(out_ty).to(tl.float32)
        y = 2.0 * tl.sigmoid(t).to(out_ty).to(tl.float32)
        tl.store(y_ptr + offs, y.to(out_ty), mask=mask)

    @triton.jit
    def _scaled_sigmoid2_bwd_kernel(
        x_ptr,
        dy_ptr,
        dx_ptr,
        numel,
        inv_scale,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(x * inv_scale)
        dx = dy * (2.0 * s * (1.0 - s) * inv_scale)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_sigmoid_mix_mean_fwd_kernel(
        up_ptr,
        hn_ptr,
        out_ptr,
        H,
        inv_hc,
        HC_COUNT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs_h < H
        row_base = n * HC_COUNT * H
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        out_ty = out_ptr.dtype.element_ty
        for c in tl.static_range(0, HC_COUNT):
            idx = row_base + c * H + offs_h
            u = tl.load(up_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            hn = tl.load(hn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            sig_q = tl.sigmoid(u).to(out_ty).to(tl.float32)
            acc += (sig_q * hn).to(out_ty).to(tl.float32)
        y = acc * inv_hc
        tl.store(out_ptr + n * H + offs_h, y.to(out_ty), mask=mask)

    @triton.jit
    def _hc_sigmoid_mix_mean_bwd_kernel(
        up_ptr,
        hn_ptr,
        dy_ptr,
        dup_ptr,
        dhn_ptr,
        H,
        inv_hc,
        HC_COUNT: tl.constexpr,
        NEED_DUP: tl.constexpr,
        NEED_DHN: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs_h < H
        in_ty = up_ptr.dtype.element_ty
        dm = tl.load(dy_ptr + n * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        dm = (dm * inv_hc).to(in_ty).to(tl.float32)
        row_base = n * HC_COUNT * H
        for c in tl.static_range(0, HC_COUNT):
            idx = row_base + c * H + offs_h
            u = tl.load(up_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            s = tl.sigmoid(u).to(in_ty).to(tl.float32)
            if NEED_DUP:
                hn = tl.load(hn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                du = (dm * hn).to(in_ty).to(tl.float32) * s * (1.0 - s)
                tl.store(dup_ptr + idx, du.to(dup_ptr.dtype.element_ty), mask=mask)
            if NEED_DHN:
                dh = dm * s
                tl.store(dhn_ptr + idx, dh.to(dhn_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_inject_fwd_kernel(
        hyper_ptr,
        sub_ptr,
        inj_ptr,
        out_ptr,
        H,
        HC_COUNT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs_h < H
        sub = tl.load(sub_ptr + n * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        row_base = n * HC_COUNT * H
        inj_base = n * HC_COUNT
        out_ty = out_ptr.dtype.element_ty
        for c in tl.static_range(0, HC_COUNT):
            idx = row_base + c * H + offs_h
            h = tl.load(hyper_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(inj_ptr + inj_base + c).to(tl.float32)
            prod = (sub * w).to(out_ty).to(tl.float32)
            y = h + prod
            tl.store(out_ptr + idx, y.to(out_ty), mask=mask)

    @triton.jit
    def _hc_inject_bwd_kernel(
        sub_ptr,
        inj_ptr,
        dy_ptr,
        dsub_ptr,
        dinj_ptr,
        H,
        HC_COUNT: tl.constexpr,
        NEED_DSUB: tl.constexpr,
        NEED_DINJ: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        row_base = n * HC_COUNT * H
        inj_base = n * HC_COUNT

        if SINGLE_TILE:
            offs_h = tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs_h < H
            sub = tl.load(sub_ptr + n * H + offs_h, mask=mask, other=0.0).to(tl.float32)
            dsub_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for c in tl.static_range(0, HC_COUNT):
                idx = row_base + c * H + offs_h
                dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                if NEED_DSUB:
                    w = tl.load(inj_ptr + inj_base + c).to(tl.float32)
                    dsub_acc += dy * w
                if NEED_DINJ:
                    di = tl.sum(dy * sub, axis=0)
                    tl.store(dinj_ptr + inj_base + c, di.to(dinj_ptr.dtype.element_ty))
            if NEED_DSUB:
                tl.store(
                    dsub_ptr + n * H + offs_h,
                    dsub_acc.to(dsub_ptr.dtype.element_ty),
                    mask=mask,
                )
        else:
            for c in tl.static_range(0, HC_COUNT):
                if NEED_DINJ:
                    di_acc = tl.zeros([], dtype=tl.float32)
                    for h0 in range(0, H, BLOCK_H):
                        offs_h = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                        mask = offs_h < H
                        dy = tl.load(
                            dy_ptr + row_base + c * H + offs_h, mask=mask, other=0.0
                        ).to(tl.float32)
                        sub = tl.load(
                            sub_ptr + n * H + offs_h, mask=mask, other=0.0
                        ).to(tl.float32)
                        di_acc += tl.sum(dy * sub, axis=0)
                    tl.store(
                        dinj_ptr + inj_base + c, di_acc.to(dinj_ptr.dtype.element_ty)
                    )
            if NEED_DSUB:
                for h0 in range(0, H, BLOCK_H):
                    offs_h = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                    mask = offs_h < H
                    dsub_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
                    for c in tl.static_range(0, HC_COUNT):
                        dy = tl.load(
                            dy_ptr + row_base + c * H + offs_h, mask=mask, other=0.0
                        ).to(tl.float32)
                        w = tl.load(inj_ptr + inj_base + c).to(tl.float32)
                        dsub_acc += dy * w
                    tl.store(
                        dsub_ptr + n * H + offs_h,
                        dsub_acc.to(dsub_ptr.dtype.element_ty),
                        mask=mask,
                    )

    @triton.jit
    def _rmsnorm_sigmoid_gate_fwd_2d_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        N,
        D,
        eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_m = offs_m < N
        mask_d = offs_d < D
        mask = mask_m[:, None] & mask_d[None, :]
        idx = offs_m[:, None] * D + offs_d[None, :]

        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        tl.store(rstd_ptr + offs_m, rstd, mask=mask_m)
        out_ty = y_ptr.dtype.element_ty
        nhat = (x * rstd[:, None]).to(out_ty).to(tl.float32)
        w_q = w.to(out_ty).to(tl.float32)
        y_norm = (w_q[None, :] * nhat).to(out_ty).to(tl.float32)
        sig = tl.sigmoid(g).to(out_ty).to(tl.float32)
        y = y_norm * sig
        tl.store(y_ptr + idx, y.to(out_ty), mask=mask)

    @triton.jit
    def _rmsnorm_sigmoid_gate_fwd_1d_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        D,
        eps,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        base = n * D
        out_ty = y_ptr.dtype.element_ty
        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            tl.store(rstd_ptr + n, rstd)
            nhat = (x * rstd).to(out_ty).to(tl.float32)
            w_q = w.to(out_ty).to(tl.float32)
            y_norm = (w_q * nhat).to(out_ty).to(tl.float32)
            sig = tl.sigmoid(g).to(out_ty).to(tl.float32)
            y = y_norm * sig
            tl.store(y_ptr + base + offs, y.to(out_ty), mask=mask)
        else:
            sum_x2 = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                sum_x2 += tl.sum(x * x, axis=0)
            rstd = tl.rsqrt(sum_x2 / D + eps)
            tl.store(rstd_ptr + n, rstd)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                nhat = (x * rstd).to(out_ty).to(tl.float32)
                w_q = w.to(out_ty).to(tl.float32)
                y_norm = (w_q * nhat).to(out_ty).to(tl.float32)
                sig = tl.sigmoid(g).to(out_ty).to(tl.float32)
                y = y_norm * sig
                tl.store(y_ptr + base + offs, y.to(out_ty), mask=mask)

    @triton.jit
    def _rmsnorm_sigmoid_gate_bwd_2d_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dgate_ptr,
        N,
        D,
        NEED_DX: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_m = offs_m < N
        mask_d = offs_d < D
        mask = mask_m[:, None] & mask_d[None, :]
        idx = offs_m[:, None] * D + offs_d[None, :]

        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)

        in_ty = x_ptr.dtype.element_ty
        nhat = (x * rstd[:, None]).to(in_ty).to(tl.float32)
        w_q = w.to(in_ty).to(tl.float32)
        s_f = tl.sigmoid(g)
        s_q = s_f.to(in_ty).to(tl.float32)
        if NEED_DGATE:
            y_norm = (w_q[None, :] * nhat).to(in_ty).to(tl.float32)
            dg = (dy * y_norm).to(in_ty).to(tl.float32) * s_f * (1.0 - s_f)
            tl.store(dgate_ptr + idx, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
        if NEED_DX:
            d_wn = (dy * s_q).to(in_ty).to(tl.float32)
            d_nhat = (d_wn * w_q[None, :]).to(in_ty).to(tl.float32)
            coeff = tl.sum(d_nhat * x, axis=1) * (rstd * rstd) / D
            dx = rstd[:, None] * (d_nhat - coeff[:, None] * x)
            tl.store(dx_ptr + idx, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_sigmoid_gate_bwd_2d_dw_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dgate_ptr,
        partial_dw_ptr,
        N,
        D,
        num_ctas,
        NEED_DX: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        in_ty = x_ptr.dtype.element_ty
        w_q = w.to(in_ty).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        stride = num_ctas * BLOCK_M
        start = cid * BLOCK_M
        for base_m in range(start, N, stride):
            offs_m = base_m + tl.arange(0, BLOCK_M).to(tl.int64)
            mask_m = offs_m < N
            mask = mask_m[:, None] & mask_d[None, :]
            idx = offs_m[:, None] * D + offs_d[None, :]
            x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            nhat = (x * rstd[:, None]).to(in_ty).to(tl.float32)
            s_f = tl.sigmoid(g)
            s_q = s_f.to(in_ty).to(tl.float32)
            d_wn = (dy * s_q).to(in_ty).to(tl.float32)
            acc_dw += tl.sum(tl.where(mask, d_wn * nhat, 0.0), axis=0)
            if NEED_DGATE:
                y_norm = (w_q[None, :] * nhat).to(in_ty).to(tl.float32)
                dg = (dy * y_norm).to(in_ty).to(tl.float32) * s_f * (1.0 - s_f)
                tl.store(dgate_ptr + idx, dg.to(dgate_ptr.dtype.element_ty), mask=mask)
            if NEED_DX:
                d_nhat = (d_wn * w_q[None, :]).to(in_ty).to(tl.float32)
                coeff = tl.sum(d_nhat * x, axis=1) * (rstd * rstd) / D
                dx = rstd[:, None] * (d_nhat - coeff[:, None] * x)
                tl.store(dx_ptr + idx, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(partial_dw_ptr + cid * D + offs_d, acc_dw, mask=mask_d)

    @triton.jit
    def _rmsnorm_sigmoid_gate_bwd_1d_kernel(
        x_ptr,
        gate_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dgate_ptr,
        D,
        NEED_DX: tl.constexpr,
        NEED_DGATE: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        base = n * D
        rstd = tl.load(rstd_ptr + n).to(tl.float32)

        in_ty = x_ptr.dtype.element_ty
        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            nhat = (x * rstd).to(in_ty).to(tl.float32)
            w_q = w.to(in_ty).to(tl.float32)
            s_f = tl.sigmoid(g)
            s_q = s_f.to(in_ty).to(tl.float32)
            if NEED_DGATE:
                y_norm = (w_q * nhat).to(in_ty).to(tl.float32)
                dg = (dy * y_norm).to(in_ty).to(tl.float32) * s_f * (1.0 - s_f)
                tl.store(
                    dgate_ptr + base + offs,
                    dg.to(dgate_ptr.dtype.element_ty),
                    mask=mask,
                )
            if NEED_DX:
                d_wn = (dy * s_q).to(in_ty).to(tl.float32)
                d_nhat = (d_wn * w_q).to(in_ty).to(tl.float32)
                coeff = tl.sum(d_nhat * x, axis=0) * (rstd * rstd) / D
                dx = rstd * (d_nhat - coeff * x)
                tl.store(
                    dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                )
        else:
            dot = tl.zeros([], dtype=tl.float32)
            if NEED_DX:
                for d0 in range(0, D, BLOCK_D):
                    offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    mask = offs < D
                    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    w_q = (
                        tl.load(w_ptr + offs, mask=mask, other=0.0)
                        .to(in_ty)
                        .to(tl.float32)
                    )
                    s_q = tl.sigmoid(g).to(in_ty).to(tl.float32)
                    d_wn = (dy * s_q).to(in_ty).to(tl.float32)
                    d_nhat = (d_wn * w_q).to(in_ty).to(tl.float32)
                    dot += tl.sum(d_nhat * x, axis=0)
            coeff = dot * (rstd * rstd) / D
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask = offs < D
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                w_q = (
                    tl.load(w_ptr + offs, mask=mask, other=0.0).to(in_ty).to(tl.float32)
                )
                nhat = (x * rstd).to(in_ty).to(tl.float32)
                s_f = tl.sigmoid(g)
                s_q = s_f.to(in_ty).to(tl.float32)
                if NEED_DGATE:
                    y_norm = (w_q * nhat).to(in_ty).to(tl.float32)
                    dg = (dy * y_norm).to(in_ty).to(tl.float32) * s_f * (1.0 - s_f)
                    tl.store(
                        dgate_ptr + base + offs,
                        dg.to(dgate_ptr.dtype.element_ty),
                        mask=mask,
                    )
                if NEED_DX:
                    d_wn = (dy * s_q).to(in_ty).to(tl.float32)
                    d_nhat = (d_wn * w_q).to(in_ty).to(tl.float32)
                    dx = rstd * (d_nhat - coeff * x)
                    tl.store(
                        dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask
                    )

    @triton.jit
    def _rmsnorm_sigmoid_gate_bwd_1d_dw_kernel(
        x_ptr,
        gate_ptr,
        dy_ptr,
        rstd_ptr,
        partial_dw_ptr,
        N,
        D,
        num_ctas,
        BLOCK_D: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        in_ty = x_ptr.dtype.element_ty
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mask = offs < D
            acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
            for n in range(cid, N, num_ctas):
                base = n * D
                rstd = tl.load(rstd_ptr + n).to(tl.float32)
                x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                s_q = tl.sigmoid(g).to(in_ty).to(tl.float32)
                d_wn = (dy * s_q).to(in_ty).to(tl.float32)
                nhat = (x * rstd).to(in_ty).to(tl.float32)
                acc_dw += d_wn * nhat
            tl.store(partial_dw_ptr + cid * D + offs, acc_dw, mask=mask)


# ---------------------------------------------------------------------------
# Autograd Functions (all return viewless outputs `_base is None`)
# ---------------------------------------------------------------------------


class _FusedQwen4RMSNormFn(torch.autograd.Function):
    """Single-pass Triton grouped RMSNorm (`(1 + w)` or `w`) forward + backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        weight: Tensor,
        group_size: int | None,
        eps: float,
        zero_centered: bool,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        hidden_size = int(orig_shape[-1])
        d_group = hidden_size if group_size is None else int(group_size)
        num_groups = hidden_size // d_group
        n_tok = x.numel() // hidden_size if hidden_size > 0 else 0

        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        if n_tok == 0 or hidden_size == 0:
            ctx.empty = True
            ctx.orig_shape = orig_shape
            ctx.x_dtype = x.dtype
            ctx.w_shape = weight.shape
            ctx.w_dtype = weight.dtype
            ctx.device = x.device
            return out

        x_c = x.contiguous()
        w_c = weight.contiguous()
        rstd = torch.empty((n_tok, num_groups), dtype=torch.float32, device=x.device)
        block_d = min(2048, triton.next_power_of_2(max(d_group, 32)))
        single_tile = d_group <= block_d
        num_warps = _num_warps_for_block(block_d)

        with torch.cuda.device(x.device):
            _qwen4_rmsnorm_fwd_kernel[(n_tok, num_groups)](
                x_c,
                w_c,
                out,
                rstd,
                num_groups,
                d_group,
                float(eps),
                ZERO_CENTERED=bool(zero_centered),
                SINGLE_TILE=single_tile,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )

        ctx.empty = False
        ctx.orig_shape = orig_shape
        ctx.num_groups = num_groups
        ctx.d_group = d_group
        ctx.zero_centered = bool(zero_centered)
        ctx.block_d = block_d
        ctx.single_tile = single_tile
        ctx.num_warps = num_warps
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.save_for_backward(x_c, w_c, rstd)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None, None, None]:  # pragma: no cover
        grad_out: Tensor = grad_outputs[0]
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if ctx.empty:
            return (
                torch.zeros(ctx.orig_shape, dtype=ctx.x_dtype, device=ctx.device)
                if need_dx
                else None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.device)
                if need_dw
                else None,
                None,
                None,
                None,
            )
        if not need_dx and not need_dw:
            return None, None, None, None, None

        x_c, w_c, rstd = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        n_tok = int(rstd.shape[0])
        num_groups = int(ctx.num_groups)
        d_group = int(ctx.d_group)
        block_d = int(ctx.block_d)
        single_tile = bool(ctx.single_tile)
        num_warps = int(ctx.num_warps)
        zero_centered = bool(ctx.zero_centered)

        dx = (
            torch.empty(ctx.orig_shape, dtype=x_c.dtype, device=x_c.device)
            if need_dx
            else None
        )
        dw: Tensor | None = None

        with torch.cuda.device(x_c.device):
            if not need_dw:
                assert dx is not None
                _qwen4_rmsnorm_bwd_dx_kernel[(n_tok, num_groups)](
                    x_c,
                    w_c,
                    dy_c,
                    rstd,
                    dx,
                    num_groups,
                    d_group,
                    ZERO_CENTERED=zero_centered,
                    SINGLE_TILE=single_tile,
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
            else:
                num_ctas = min(n_tok, max(1, 256 // num_groups))
                partial_dw = torch.empty(
                    (num_ctas, num_groups, d_group),
                    dtype=torch.float32,
                    device=x_c.device,
                )
                if single_tile:
                    _qwen4_rmsnorm_bwd_dx_dw_kernel[(num_ctas, num_groups)](
                        x_c,
                        w_c,
                        dy_c,
                        rstd,
                        dx if dx is not None else x_c,
                        partial_dw,
                        n_tok,
                        num_groups,
                        d_group,
                        num_ctas,
                        ZERO_CENTERED=zero_centered,
                        NEED_DX=need_dx,
                        SINGLE_TILE=True,
                        BLOCK_D=block_d,
                        num_warps=num_warps,
                    )
                else:
                    if need_dx:
                        assert dx is not None
                        _qwen4_rmsnorm_bwd_dx_kernel[(n_tok, num_groups)](
                            x_c,
                            w_c,
                            dy_c,
                            rstd,
                            dx,
                            num_groups,
                            d_group,
                            ZERO_CENTERED=zero_centered,
                            SINGLE_TILE=False,
                            BLOCK_D=block_d,
                            num_warps=num_warps,
                        )
                    _qwen4_rmsnorm_bwd_dx_dw_kernel[(num_ctas, num_groups)](
                        x_c,
                        w_c,
                        dy_c,
                        rstd,
                        x_c,
                        partial_dw,
                        n_tok,
                        num_groups,
                        d_group,
                        num_ctas,
                        ZERO_CENTERED=zero_centered,
                        NEED_DX=False,
                        SINGLE_TILE=False,
                        BLOCK_D=block_d,
                        num_warps=num_warps,
                    )
                dw = (
                    partial_dw.sum(dim=0)
                    .reshape(ctx.w_shape)
                    .to(dtype=ctx.w_dtype)
                    .contiguous()
                )

        return dx, dw, None, None, None


class _FusedScaledSiLUFn(torch.autograd.Function):
    """Fused Triton `silu(x / scale)` forward + backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: Tensor, inv_scale: float
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        numel = x.numel()
        ctx.inv_scale = float(inv_scale)
        ctx.orig_shape = orig_shape
        if numel == 0:
            ctx.empty = True
            ctx.dtype = x.dtype
            ctx.device = x.device
            return out
        x_c = x.contiguous()
        block_size = 1024
        grid = (triton.cdiv(numel, block_size),)
        with torch.cuda.device(x.device):
            _scaled_silu_fwd_kernel[grid](
                x_c, out, numel, float(inv_scale), BLOCK_SIZE=block_size, num_warps=4
            )
        ctx.empty = False
        ctx.save_for_backward(x_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None]:  # pragma: no cover
        if not ctx.needs_input_grad[0]:
            return None, None
        if ctx.empty:
            return (
                torch.zeros(ctx.orig_shape, dtype=ctx.dtype, device=ctx.device),
                None,
            )
        (x_c,) = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        dx = torch.empty(ctx.orig_shape, dtype=x_c.dtype, device=x_c.device)
        numel = x_c.numel()
        block_size = 1024
        grid = (triton.cdiv(numel, block_size),)
        with torch.cuda.device(x_c.device):
            _scaled_silu_bwd_kernel[grid](
                x_c,
                dy_c,
                dx,
                numel,
                float(ctx.inv_scale),
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        return dx, None


class _FusedScaledSigmoid2Fn(torch.autograd.Function):
    """Fused Triton `2.0 * sigmoid(x / scale)` forward + backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: Tensor, inv_scale: float
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)
        numel = x.numel()
        ctx.inv_scale = float(inv_scale)
        ctx.orig_shape = orig_shape
        if numel == 0:
            ctx.empty = True
            ctx.dtype = x.dtype
            ctx.device = x.device
            return out
        x_c = x.contiguous()
        block_size = 1024
        grid = (triton.cdiv(numel, block_size),)
        with torch.cuda.device(x.device):
            _scaled_sigmoid2_fwd_kernel[grid](
                x_c, out, numel, float(inv_scale), BLOCK_SIZE=block_size, num_warps=4
            )
        ctx.empty = False
        ctx.save_for_backward(x_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None]:  # pragma: no cover
        if not ctx.needs_input_grad[0]:
            return None, None
        if ctx.empty:
            return (
                torch.zeros(ctx.orig_shape, dtype=ctx.dtype, device=ctx.device),
                None,
            )
        (x_c,) = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        dx = torch.empty(ctx.orig_shape, dtype=x_c.dtype, device=x_c.device)
        numel = x_c.numel()
        block_size = 1024
        grid = (triton.cdiv(numel, block_size),)
        with torch.cuda.device(x_c.device):
            _scaled_sigmoid2_bwd_kernel[grid](
                x_c,
                dy_c,
                dx,
                numel,
                float(ctx.inv_scale),
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
        return dx, None


class _FusedHcSigmoidMixMeanFn(torch.autograd.Function):
    """Fused Triton `(sigmoid(up) * hyper_normed).mean(dim=-2)` forward + backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        up: Tensor,
        hyper_normed: Tensor,
        hc_count: int,
        hidden_size: int,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        leading = up.shape[:-1]
        out_dtype = torch.promote_types(up.dtype, hyper_normed.dtype)
        out = torch.empty((*leading, hidden_size), dtype=out_dtype, device=up.device)
        n_tok = out.numel() // hidden_size if hidden_size > 0 else 0
        ctx.up_shape = up.shape
        ctx.hn_shape = hyper_normed.shape
        ctx.up_dtype = up.dtype
        ctx.hn_dtype = hyper_normed.dtype
        ctx.hc_count = int(hc_count)
        ctx.hidden_size = int(hidden_size)
        ctx.device = up.device
        if n_tok == 0 or hidden_size == 0:
            ctx.empty = True
            return out

        up_c = up.contiguous()
        hn_c = hyper_normed.contiguous()
        block_h = min(512, triton.next_power_of_2(max(hidden_size, 32)))
        grid = (n_tok, triton.cdiv(hidden_size, block_h))
        with torch.cuda.device(up.device):
            _hc_sigmoid_mix_mean_fwd_kernel[grid](
                up_c,
                hn_c,
                out,
                hidden_size,
                1.0 / float(hc_count),
                HC_COUNT=int(hc_count),
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.empty = False
        ctx.n_tok = n_tok
        ctx.block_h = block_h
        ctx.save_for_backward(up_c, hn_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None, None]:  # pragma: no cover
        need_dup = bool(ctx.needs_input_grad[0])
        need_dhn = bool(ctx.needs_input_grad[1])
        if ctx.empty:
            return (
                torch.zeros(ctx.up_shape, dtype=ctx.up_dtype, device=ctx.device)
                if need_dup
                else None,
                torch.zeros(ctx.hn_shape, dtype=ctx.hn_dtype, device=ctx.device)
                if need_dhn
                else None,
                None,
                None,
            )
        if not need_dup and not need_dhn:
            return None, None, None, None

        up_c, hn_c = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        d_up = (
            torch.empty(ctx.up_shape, dtype=ctx.up_dtype, device=up_c.device)
            if need_dup
            else None
        )
        d_hn = (
            torch.empty(ctx.hn_shape, dtype=ctx.hn_dtype, device=hn_c.device)
            if need_dhn
            else None
        )
        block_h = int(ctx.block_h)
        grid = (int(ctx.n_tok), triton.cdiv(int(ctx.hidden_size), block_h))
        with torch.cuda.device(up_c.device):
            _hc_sigmoid_mix_mean_bwd_kernel[grid](
                up_c,
                hn_c,
                dy_c,
                d_up if d_up is not None else up_c,
                d_hn if d_hn is not None else hn_c,
                int(ctx.hidden_size),
                1.0 / float(ctx.hc_count),
                HC_COUNT=int(ctx.hc_count),
                NEED_DUP=need_dup,
                NEED_DHN=need_dhn,
                BLOCK_H=block_h,
                num_warps=4,
            )
        return d_up, d_hn, None, None


class _FusedHcInjectFn(torch.autograd.Function):
    """Fused Triton `hyper_streams + sublayer_output[..., None, :] * injection_weights[..., None]`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hyper_streams: Tensor,
        sublayer_output: Tensor,
        injection_weights: Tensor,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = hyper_streams.shape
        hc_count = int(orig_shape[-2])
        hidden_size = int(orig_shape[-1])
        out_dtype = torch.promote_types(
            hyper_streams.dtype,
            torch.promote_types(sublayer_output.dtype, injection_weights.dtype),
        )
        out = torch.empty(orig_shape, dtype=out_dtype, device=hyper_streams.device)
        n_tok = out.numel() // (hc_count * hidden_size) if hidden_size > 0 else 0

        ctx.hyper_shape = orig_shape
        ctx.hyper_dtype = hyper_streams.dtype
        ctx.sub_shape = sublayer_output.shape
        ctx.sub_dtype = sublayer_output.dtype
        ctx.inj_shape = injection_weights.shape
        ctx.inj_dtype = injection_weights.dtype
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        ctx.device = hyper_streams.device
        if n_tok == 0 or hidden_size == 0:
            ctx.empty = True
            return out

        hyper_c = hyper_streams.contiguous()
        sub_c = sublayer_output.contiguous()
        inj_c = injection_weights.contiguous()
        block_h = min(512, triton.next_power_of_2(max(hidden_size, 32)))
        grid = (n_tok, triton.cdiv(hidden_size, block_h))
        with torch.cuda.device(hyper_streams.device):
            _hc_inject_fwd_kernel[grid](
                hyper_c,
                sub_c,
                inj_c,
                out,
                hidden_size,
                HC_COUNT=hc_count,
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.empty = False
        ctx.n_tok = n_tok
        ctx.save_for_backward(sub_c, inj_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:  # pragma: no cover
        grad_out: Tensor = grad_outputs[0]
        need_dhyper = bool(ctx.needs_input_grad[0])
        need_dsub = bool(ctx.needs_input_grad[1])
        need_dinj = bool(ctx.needs_input_grad[2])
        if ctx.empty:
            return (
                torch.zeros(ctx.hyper_shape, dtype=ctx.hyper_dtype, device=ctx.device)
                if need_dhyper
                else None,
                torch.zeros(ctx.sub_shape, dtype=ctx.sub_dtype, device=ctx.device)
                if need_dsub
                else None,
                torch.zeros(ctx.inj_shape, dtype=ctx.inj_dtype, device=ctx.device)
                if need_dinj
                else None,
            )

        if need_dhyper:
            if (
                grad_out.dtype == ctx.hyper_dtype
                and grad_out.is_contiguous()
                and grad_out._base is None
            ):
                d_hyper: Tensor | None = grad_out
            else:
                d_hyper = grad_out.to(dtype=ctx.hyper_dtype).contiguous()
        else:
            d_hyper = None

        if not need_dsub and not need_dinj:
            return d_hyper, None, None

        sub_c, inj_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        d_sub = (
            torch.empty(ctx.sub_shape, dtype=ctx.sub_dtype, device=sub_c.device)
            if need_dsub
            else None
        )
        d_inj = (
            torch.empty(ctx.inj_shape, dtype=ctx.inj_dtype, device=inj_c.device)
            if need_dinj
            else None
        )
        hidden_size = int(ctx.hidden_size)
        block_h = min(2048, triton.next_power_of_2(max(hidden_size, 32)))
        single_tile = hidden_size <= block_h
        num_warps = _num_warps_for_block(block_h)
        with torch.cuda.device(sub_c.device):
            _hc_inject_bwd_kernel[(int(ctx.n_tok),)](
                sub_c,
                inj_c,
                dy_c,
                d_sub if d_sub is not None else sub_c,
                d_inj if d_inj is not None else inj_c,
                hidden_size,
                HC_COUNT=int(ctx.hc_count),
                NEED_DSUB=need_dsub,
                NEED_DINJ=need_dinj,
                SINGLE_TILE=single_tile,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )
        return d_hyper, d_sub, d_inj


class _FusedRMSNormSigmoidGateFn(torch.autograd.Function):
    """Single-pass Triton `(weight * rmsnorm(x)) * sigmoid(gate.float())` fwd + bwd."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        gate: Tensor,
        weight: Tensor,
        eps: float,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        d_dim = int(orig_shape[-1])
        n_rows = x.numel() // d_dim if d_dim > 0 else 0
        out = torch.empty(orig_shape, dtype=x.dtype, device=x.device)

        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.gate_dtype = gate.dtype
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.d_dim = d_dim
        ctx.device = x.device
        if n_rows == 0 or d_dim == 0:
            ctx.empty = True
            return out

        x_c = x.contiguous()
        g_c = gate.contiguous()
        w_c = weight.contiguous()
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
        use_2d = d_dim <= 256

        with torch.cuda.device(x.device):
            if use_2d:
                block_d = triton.next_power_of_2(max(d_dim, 32))
                block_m = 8 if block_d <= 128 else 4
                grid = (triton.cdiv(n_rows, block_m),)
                _rmsnorm_sigmoid_gate_fwd_2d_kernel[grid](
                    x_c,
                    g_c,
                    w_c,
                    out,
                    rstd,
                    n_rows,
                    d_dim,
                    float(eps),
                    BLOCK_M=block_m,
                    BLOCK_D=block_d,
                    num_warps=4,
                )
                ctx.block_m = block_m
                ctx.block_d = block_d
                ctx.single_tile = True
            else:
                block_d = min(2048, triton.next_power_of_2(max(d_dim, 32)))
                single_tile = d_dim <= block_d
                num_warps = _num_warps_for_block(block_d)
                _rmsnorm_sigmoid_gate_fwd_1d_kernel[(n_rows,)](
                    x_c,
                    g_c,
                    w_c,
                    out,
                    rstd,
                    d_dim,
                    float(eps),
                    SINGLE_TILE=single_tile,
                    BLOCK_D=block_d,
                    num_warps=num_warps,
                )
                ctx.block_m = 1
                ctx.block_d = block_d
                ctx.single_tile = single_tile

        ctx.empty = False
        ctx.use_2d = use_2d
        ctx.n_rows = n_rows
        ctx.save_for_backward(x_c, g_c, w_c, rstd)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:  # pragma: no cover
        grad_out: Tensor = grad_outputs[0]
        need_dx = bool(ctx.needs_input_grad[0])
        need_dgate = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        if ctx.empty:
            return (
                torch.zeros(ctx.orig_shape, dtype=ctx.x_dtype, device=ctx.device)
                if need_dx
                else None,
                torch.zeros(ctx.orig_shape, dtype=ctx.gate_dtype, device=ctx.device)
                if need_dgate
                else None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.device)
                if need_dw
                else None,
                None,
            )
        if not need_dx and not need_dgate and not need_dw:
            return None, None, None, None

        x_c, g_c, w_c, rstd = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        n_rows = int(ctx.n_rows)
        d_dim = int(ctx.d_dim)
        block_d = int(ctx.block_d)
        block_m = int(ctx.block_m)

        dx = (
            torch.empty(ctx.orig_shape, dtype=ctx.x_dtype, device=x_c.device)
            if need_dx
            else None
        )
        dgate = (
            torch.empty(ctx.orig_shape, dtype=ctx.gate_dtype, device=g_c.device)
            if need_dgate
            else None
        )
        dw: Tensor | None = None

        with torch.cuda.device(x_c.device):
            if ctx.use_2d:
                if not need_dw:
                    grid = (triton.cdiv(n_rows, block_m),)
                    _rmsnorm_sigmoid_gate_bwd_2d_kernel[grid](
                        x_c,
                        g_c,
                        w_c,
                        dy_c,
                        rstd,
                        dx if dx is not None else x_c,
                        dgate if dgate is not None else g_c,
                        n_rows,
                        d_dim,
                        NEED_DX=need_dx,
                        NEED_DGATE=need_dgate,
                        BLOCK_M=block_m,
                        BLOCK_D=block_d,
                        num_warps=4,
                    )
                else:
                    num_tiles = triton.cdiv(n_rows, block_m)
                    num_ctas = min(num_tiles, 256)
                    partial_dw = torch.empty(
                        (num_ctas, d_dim), dtype=torch.float32, device=x_c.device
                    )
                    _rmsnorm_sigmoid_gate_bwd_2d_dw_kernel[(num_ctas,)](
                        x_c,
                        g_c,
                        w_c,
                        dy_c,
                        rstd,
                        dx if dx is not None else x_c,
                        dgate if dgate is not None else g_c,
                        partial_dw,
                        n_rows,
                        d_dim,
                        num_ctas,
                        NEED_DX=need_dx,
                        NEED_DGATE=need_dgate,
                        BLOCK_M=block_m,
                        BLOCK_D=block_d,
                        num_warps=4,
                    )
                    dw = (
                        partial_dw.sum(dim=0)
                        .reshape(ctx.w_shape)
                        .to(dtype=ctx.w_dtype)
                        .contiguous()
                    )
            else:
                num_warps = _num_warps_for_block(block_d)
                if need_dx or need_dgate:
                    _rmsnorm_sigmoid_gate_bwd_1d_kernel[(n_rows,)](
                        x_c,
                        g_c,
                        w_c,
                        dy_c,
                        rstd,
                        dx if dx is not None else x_c,
                        dgate if dgate is not None else g_c,
                        d_dim,
                        NEED_DX=need_dx,
                        NEED_DGATE=need_dgate,
                        SINGLE_TILE=bool(ctx.single_tile),
                        BLOCK_D=block_d,
                        num_warps=num_warps,
                    )
                if need_dw:
                    num_ctas = min(n_rows, 256)
                    partial_dw = torch.empty(
                        (num_ctas, d_dim), dtype=torch.float32, device=x_c.device
                    )
                    _rmsnorm_sigmoid_gate_bwd_1d_dw_kernel[(num_ctas,)](
                        x_c,
                        g_c,
                        dy_c,
                        rstd,
                        partial_dw,
                        n_rows,
                        d_dim,
                        num_ctas,
                        BLOCK_D=block_d,
                        num_warps=num_warps,
                    )
                    dw = (
                        partial_dw.sum(dim=0)
                        .reshape(ctx.w_shape)
                        .to(dtype=ctx.w_dtype)
                        .contiguous()
                    )

        return dx, dgate, dw, None


@torch.compiler.disable
def fused_qwen4_rmsnorm(
    x: Tensor,
    weight: Tensor,
    *,
    group_size: int | None = None,
    eps: float = 1e-6,
    zero_centered: bool = True,
) -> Tensor:
    """Apply grouped/ungrouped Qwen4 RMSNorm using Triton on CUDA when enabled."""
    if _can_use_triton_cuda(x, weight):
        return cast(
            Tensor,
            _FusedQwen4RMSNormFn.apply(
                x, weight, group_size, float(eps), bool(zero_centered)
            ),
        )
    x_float = x.float()
    if group_size is not None:
        orig_shape = x_float.shape
        num_groups = orig_shape[-1] // group_size
        grouped = x_float.reshape(*orig_shape[:-1], num_groups, group_size)
        normed = (
            grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + eps)
        ).reshape(orig_shape)
    else:
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + eps)
    if zero_centered:
        return (normed * (1.0 + weight.float())).type_as(x)
    return weight.to(x.dtype) * normed.to(x.dtype)


@torch.compiler.disable
def fused_rmsnorm_sigmoid_gate(
    x: Tensor,
    gate: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Apply `(weight * rmsnorm(x)) * sigmoid(gate.float())` in a single Triton pass."""
    if _can_use_triton_cuda(x, gate, weight) and x.shape == gate.shape:
        return cast(
            Tensor,
            _FusedRMSNormSigmoidGateFn.apply(x, gate, weight, float(eps)),
        )
    in_dtype = x.dtype
    x_float = x.float()
    normed = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + eps)
    y = weight.to(in_dtype) * normed.to(in_dtype)
    return (y * torch.sigmoid(gate.float())).to(in_dtype)


@torch.compiler.disable
def _fused_scaled_silu(x: Tensor, scale: int) -> Tensor:
    if _can_use_triton_cuda(x):
        return cast(Tensor, _FusedScaledSiLUFn.apply(x, 1.0 / float(scale)))
    return F.silu(x / scale)


@torch.compiler.disable
def _fused_scaled_sigmoid2(x: Tensor, scale: int) -> Tensor:
    if _can_use_triton_cuda(x):
        return cast(Tensor, _FusedScaledSigmoid2Fn.apply(x, 1.0 / float(scale)))
    return 2.0 * torch.sigmoid(x / scale)


@torch.compiler.disable
def _fused_hc_sigmoid_mix_mean(
    up: Tensor,
    hyper_normed: Tensor,
    *,
    hc_count: int,
    hidden_size: int,
) -> Tensor:
    if _can_use_triton_cuda(up, hyper_normed):
        return cast(
            Tensor,
            _FusedHcSigmoidMixMeanFn.apply(up, hyper_normed, hc_count, hidden_size),
        )
    mix = torch.sigmoid(up).unflatten(-1, (hc_count, hidden_size))
    return (mix * hyper_normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)


# ---------------------------------------------------------------------------
# Public Modules & Helpers
# ---------------------------------------------------------------------------


class Qwen4RMSNorm(nn.Module):
    """Zero-centered RMSNorm (`(1 + weight)`) with optional grouped variance."""

    def __init__(
        self,
        hidden_size: int,
        *,
        group_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.group_size = None if group_size is None else int(group_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hidden_size))
        if self.group_size is not None and self.hidden_size % self.group_size != 0:
            raise ValueError(
                f"Qwen4RMSNorm hidden_size ({self.hidden_size}) must be divisible "
                f"by group_size ({self.group_size})."
            )

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        if _can_use_triton_cuda(x, self.weight):
            return fused_qwen4_rmsnorm(
                x,
                self.weight,
                group_size=self.group_size,
                eps=self.eps,
                zero_centered=True,
            )
        x_float = x.float()
        if self.group_size is not None:
            orig_shape = x_float.shape
            num_groups = orig_shape[-1] // self.group_size
            grouped = x_float.reshape(*orig_shape[:-1], num_groups, self.group_size)
            normed = self._norm(grouped).reshape(orig_shape)
        else:
            normed = self._norm(x_float)
        return (normed * (1.0 + self.weight.float())).type_as(x)


class Qwen4RMSNormGatedWeight(nn.Module):
    """Standard non-zero-centered RMSNorm weight holder for Qwen4 GDN output norm.

    HuggingFace `Qwen4MoeTextRMSNormGated` computes:
        `(weight * rsqrt(var + eps).to(in_dtype)) * sigmoid(gate.float())` cast to `in_dtype`
    with `weight` initialized to ones (NOT `1 + weight`).
    """

    def __init__(
        self,
        config: Any = None,
        hidden_size: int = 128,
        eps: float = 1e-6,
        **_: Any,
    ) -> None:
        super().__init__()
        del config
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.zero_centered_gamma = False
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        if _can_use_triton_cuda(x, self.weight):
            return fused_qwen4_rmsnorm(
                x,
                self.weight,
                group_size=None,
                eps=self.eps,
                zero_centered=False,
            )
        in_dtype = x.dtype
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(in_dtype) * normed.to(in_dtype)


@torch.compiler.disable
def expand_hc_streams(hidden_states: Tensor, hc_count: int = 4) -> Tensor:
    """Expand `[S, B, H]` embeddings into `[S, B, hc_count, H]` HC-4 streams."""
    return (
        hidden_states.unsqueeze(-2)
        .expand(*hidden_states.shape[:-1], hc_count, hidden_states.shape[-1])
        .contiguous()
    )


@torch.compiler.disable
def apply_hc_inject(
    hyper_streams: Tensor,
    sublayer_output: Tensor,
    injection_weights: Tensor,
) -> Tensor:
    """Inject `[S, B, H]` sublayer output into `[S, B, hc_count, H]` streams."""
    if hyper_streams.shape[:-2] != sublayer_output.shape[:-1]:
        raise ValueError(
            f"HC inject shape mismatch: hyper_streams={tuple(hyper_streams.shape)}, "
            f"sublayer_output={tuple(sublayer_output.shape)}"
        )
    if (
        sublayer_output.shape[-1] == hyper_streams.shape[-1]
        and injection_weights.shape == hyper_streams.shape[:-1]
        and _can_use_triton_cuda(hyper_streams, sublayer_output, injection_weights)
    ):
        return cast(
            Tensor,
            _FusedHcInjectFn.apply(hyper_streams, sublayer_output, injection_weights),
        )
    return hyper_streams + sublayer_output.unsqueeze(-2) * injection_weights.unsqueeze(
        -1
    )


class Qwen4GatedResidual(nn.Module):
    """HC-4 gated residual mixer matching `Qwen4MoeTextGatedResidual`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        eps: float = 1e-6,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        self.use_combine = bool(use_combine)
        hc_hidden_size = self.hc_count * self.hidden_size

        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, self.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            self.hc_lowrank, hc_hidden_size, bias=False
        )
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False)
            if self.use_combine
            else None
        )

    @torch.compiler.disable
    def forward(self, hyper_streams: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Mix `[..., hc_count, H]` (or `[..., hc_count*H]`) streams into `[..., H]`."""
        if hyper_streams.ndim >= 2 and hyper_streams.shape[-1] == self.hidden_size:
            hyper_flat = hyper_streams.flatten(-2)
        else:
            hyper_flat = hyper_streams

        if hyper_flat.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected {self.hc_count * self.hidden_size} hyper-connection features, "
                f"got {hyper_flat.shape[-1]}."
            )

        hyper_normed = self.hc_norm(hyper_flat)
        mix = _fused_scaled_silu(
            self.input_mix_weight_down(hyper_normed), self.hc_count
        )
        up = self.input_mix_weight_up(mix)
        mixed = _fused_hc_sigmoid_mix_mean(
            up,
            hyper_normed,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )

        if not self.use_combine:
            return mixed

        assert self.block_inject_weight is not None
        injection = _fused_scaled_sigmoid2(
            self.block_inject_weight(hyper_normed), self.hc_count
        )
        return mixed, injection


class Qwen4FinalMixer(_BaseFinalMixerModule):
    """Final HC-4 stream collapse (`decoder.final_layernorm` -> `hyper_connection_mixer`).

    Matches Megatron `TransformerBlock`'s `(config, hidden_size, eps)` constructor
    signature while preserving exact `hc_norm`, `input_mix_weight_down`, and
    `input_mix_weight_up` parameter names for direct HF bridge mapping.
    """

    def __init__(
        self,
        config: TransformerConfig,
        hidden_size: int,
        eps: float,
    ) -> None:
        if _BaseFinalMixerModule is nn.Module:
            nn.Module.__init__(self)
            self.config = config
        else:
            super().__init__(config=config)
        hc_count = int(getattr(config, "qwen4_hc_count", 4))
        hc_lowrank = int(getattr(config, "qwen4_hc_lowrank", 256))
        self.hidden_size = int(hidden_size)
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        hc_hidden_size = hc_count * self.hidden_size

        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=float(eps),
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden_size, bias=False)

    @torch.compiler.disable
    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim == 4:
            hyper_flat = hidden_states.flatten(-2)
        elif hidden_states.shape[-1] == self.hidden_size:
            hyper_flat = hidden_states.repeat(
                *([1] * (hidden_states.ndim - 1)), self.hc_count
            )
        else:
            hyper_flat = hidden_states

        hyper_normed = self.hc_norm(hyper_flat)
        mix = _fused_scaled_silu(
            self.input_mix_weight_down(hyper_normed), self.hc_count
        )
        up = self.input_mix_weight_up(mix)
        return _fused_hc_sigmoid_mix_mean(
            up,
            hyper_normed,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
        )


__all__ = [
    "QWEN4_FUSED_HC_ENV",
    "Qwen4FinalMixer",
    "Qwen4GatedResidual",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGatedWeight",
    "apply_hc_inject",
    "expand_hc_streams",
    "fused_qwen4_rmsnorm",
    "fused_rmsnorm_sigmoid_gate",
    "qwen4_fused_hc_enabled",
]
