from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from typing import Any, Protocol, cast

import torch
from torch import Tensor
import torch.nn.functional as F

ATTN_RES_EPS = 1e-6
L2_CLIP_EPS = 1e-6
INKLING2_FUSED_OPS_ENV = "ART_INKLING2_FUSED_OPS"
_MAX_ATTN_RES_SOURCES = 12
_MAX_ATTN_RES_QUERIES = 4
_MAX_SCONV_WIDTH = 8


def inkling2_fused_ops_enabled(raw: str | None = None) -> bool:
    value = (
        (os.environ.get(INKLING2_FUSED_OPS_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_FUSED_OPS_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


def unweighted_rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return out.to(dtype)


# ---------------------------------------------------------------------------
# Reference implementations (CPU fallback, escape hatch, and parity oracle)
# ---------------------------------------------------------------------------


def _attn_res_mix_reference(
    sources: Sequence[Tensor],
    queries: Tensor,
    *,
    normalize_values: bool = True,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    if queries.ndim != 2:
        raise ValueError(
            f"AttnRes queries must be [H] or [Q, H], got {tuple(queries.shape)}"
        )
    values = torch.stack(list(sources), dim=0).float()
    hidden_size = int(values.shape[-1])
    if int(queries.shape[-1]) != hidden_size:
        raise ValueError(
            f"AttnRes query width {queries.shape[-1]} != hidden_size {hidden_size}"
        )
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + eps)
    eff_q = queries.float() * (hidden_size**-0.5)
    logits = torch.einsum("n...d,qd->q...n", values, eff_q) * inv_rms.movedim(
        0, -1
    ).unsqueeze(0)
    probs = torch.softmax(logits, dim=-1)
    if normalize_values:
        values = values * inv_rms.unsqueeze(-1)
    return torch.einsum("q...n,n...d->q...d", probs, values)


def _message_gate_reference(
    hidden_states: Tensor,
    message: Tensor,
    down_weight: Tensor,
    forget_weight: Tensor,
    gain_weight: Tensor,
    *,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    hf = hidden_states.float()
    mf = message.float()
    norm_h = unweighted_rms_norm(hf, eps=eps)
    norm_m = unweighted_rms_norm(mf, eps=eps)
    gate_in = torch.cat((norm_h, norm_m), dim=-1).to(down_weight.dtype)
    g_hidden = F.linear(gate_in, down_weight).float()
    forget_gate = torch.tanh(F.linear(g_hidden, forget_weight.float()))
    gain_gate = torch.tanh(F.linear(g_hidden, gain_weight.float()))
    return (1.0 - forget_gate) * hf + gain_gate * mf


def _l2_clip_reference(
    x: Tensor,
    threshold: float,
    *,
    scale: Tensor | None = None,
    output_scale: Tensor | None = None,
) -> Tensor:
    val = x.float()
    if scale is not None:
        val = val * scale.float()
    norm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
    out = (val * (threshold / (norm + L2_CLIP_EPS)).clamp(max=1.0)).to(x.dtype)
    if output_scale is not None:
        out = (out.float() * output_scale.float()[..., None, None]).to(x.dtype)
    return out


def _situ_and_mul_reference(
    inputs: Tensor,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> Tensor:
    gate, up = torch.chunk(inputs.float(), 2, dim=-1)
    sig = torch.sigmoid(gate)
    if gate_softcap > 0.0:
        gate = gate_softcap * torch.tanh(gate / gate_softcap)
    if up_softcap > 0.0:
        up = up_softcap * torch.tanh(up / up_softcap)
    return (gate * sig * up).to(inputs.dtype)


def _lagged_simple(x: Tensor, lag: int, positions: Tensor) -> Tensor:
    if lag == 0:
        return x
    shifted = torch.zeros_like(x)
    shifted[lag:] = x[:-lag]
    mask = (positions >= lag).reshape(
        *positions.shape, *([1] * (x.ndim - positions.ndim))
    )
    return torch.where(mask, shifted, 0.0)


def _static_short_conv_reference(
    x: Tensor,
    weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    channels, width = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != channels:
        raise ValueError(f"Short conv width {channels} != input width {x.shape[-1]}")
    taps = weight.to(x.dtype).float()
    current = x.float()
    extended = None if halo is None else halo.extend(current)
    acc = torch.zeros_like(current)
    for tap in range(width):
        lag = width - 1 - tap
        if extended is not None and halo is not None:
            shifted = halo.shift(extended, current, lag)
        else:
            shifted = _lagged_simple(current, lag, positions)
        acc = acc + shifted * taps[:, tap]
    return ((acc + current) * ((width + 1) ** -0.5)).to(x.dtype)


def _dynamic_short_conv_reference(
    x: Tensor,
    static_weight: Tensor,
    dynamic_weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    width, channels = int(static_weight.shape[0]), int(static_weight.shape[1])
    heads = int(dynamic_weight.shape[-2])
    if (
        int(dynamic_weight.shape[-1]) != width
        or channels % heads != 0
        or int(x.shape[-1]) != channels
    ):
        raise ValueError(
            f"Inconsistent dynamic sconv shapes: x={tuple(x.shape)}, "
            f"static={tuple(static_weight.shape)}, dynamic={tuple(dynamic_weight.shape)}"
        )
    head_dim = channels // heads
    current = x.float()
    extended = None if halo is None else halo.extend(current)
    static = static_weight.float().view(width, heads, head_dim)
    dynamic = dynamic_weight.float()
    acc: Tensor | None = None
    for lag in range(width):
        if extended is not None and halo is not None:
            shifted = halo.shift(extended, current, lag)
        else:
            shifted = _lagged_simple(current, lag, positions)
        val = shifted.unflatten(-1, (heads, head_dim))
        term = val * (static[lag] + dynamic[..., lag : lag + 1])
        acc = term if acc is None else acc + term
    assert acc is not None
    return ((acc.flatten(-2) + current) * ((2 * width + 1) ** -0.5)).to(x.dtype)


# ---------------------------------------------------------------------------
# Lazy per-family Triton kernel loaders (loaded on first CUDA call per family)
# ---------------------------------------------------------------------------

_ELEMENTWISE_KERNELS: dict[str, Any] | None = None
_ATTN_RES_KERNELS: dict[str, Any] | None = None
_SCONV_KERNELS: dict[str, Any] | None = None


def _ensure_elementwise_kernels() -> dict[str, Any]:
    global _ELEMENTWISE_KERNELS
    if _ELEMENTWISE_KERNELS is not None:
        return _ELEMENTWISE_KERNELS

    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _situ_and_mul_fwd_kernel(
        in_ptr,
        out_ptr,
        inter_size,
        gate_softcap,
        up_softcap,
        HAS_GATE_CAP: tl.constexpr,
        HAS_UP_CAP: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = offs < inter_size
        row_in = row * (2 * inter_size)
        g = tl.load(in_ptr + row_in + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(in_ptr + row_in + inter_size + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(g)
        cg = (
            gate_softcap * libdevice.tanh(tl.div_rn(g, gate_softcap))
            if HAS_GATE_CAP
            else g
        )
        cu = up_softcap * libdevice.tanh(tl.div_rn(u, up_softcap)) if HAS_UP_CAP else u
        out = cg * sig * cu
        tl.store(
            out_ptr + row * inter_size + offs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _situ_and_mul_bwd_kernel(
        in_ptr,
        grad_out_ptr,
        grad_in_ptr,
        inter_size,
        gate_softcap,
        up_softcap,
        HAS_GATE_CAP: tl.constexpr,
        HAS_UP_CAP: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = offs < inter_size
        row_in = row * (2 * inter_size)
        g = tl.load(in_ptr + row_in + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(in_ptr + row_in + inter_size + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        dout = tl.load(grad_out_ptr + row * inter_size + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(g)
        if HAS_GATE_CAP:
            th_g = libdevice.tanh(tl.div_rn(g, gate_softcap))
            cg = gate_softcap * th_g
            dcg = 1.0 - th_g * th_g
        else:
            cg = g
            dcg = 1.0
        if HAS_UP_CAP:
            th_u = libdevice.tanh(tl.div_rn(u, up_softcap))
            cu = up_softcap * th_u
            dcu = 1.0 - th_u * th_u
        else:
            cu = u
            dcu = 1.0
        d_g = dout * cu * (dcg * sig + cg * sig * (1.0 - sig))
        d_u = dout * (cg * sig) * dcu
        out_ty = grad_in_ptr.dtype.element_ty
        tl.store(grad_in_ptr + row_in + offs, d_g.to(out_ty), mask=mask)
        tl.store(grad_in_ptr + row_in + inter_size + offs, d_u.to(out_ty), mask=mask)

    @triton.jit
    def _l2_clip_fwd_kernel(
        x_ptr,
        scale_ptr,
        out_scale_ptr,
        out_ptr,
        n_rows,
        n_heads,
        dim,
        threshold,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < n_rows
        cmask = cols < dim
        mask = rmask[:, None] & cmask[None, :]

        x_val = tl.load(
            x_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        if HAS_SCALE:
            h_idx = rows % n_heads
            sc = tl.load(
                scale_ptr + h_idx[:, None] * dim + cols[None, :], mask=mask, other=1.0
            ).to(tl.float32)
            val = x_val * sc
        else:
            val = x_val

        norm = tl.sqrt_rn(tl.sum(val * val, axis=1))
        factor = tl.minimum(tl.div_rn(threshold, norm + eps), 1.0)
        out_ty = out_ptr.dtype.element_ty
        clipped = (val * factor[:, None]).to(out_ty)
        if HAS_OUT_SCALE:
            sb_idx = rows // n_heads
            osc = tl.load(out_scale_ptr + sb_idx, mask=rmask, other=1.0).to(tl.float32)
            clipped = (clipped.to(tl.float32) * osc[:, None]).to(out_ty)
        tl.store(out_ptr + rows[:, None] * dim + cols[None, :], clipped, mask=mask)

    @triton.jit
    def _l2_clip_bwd_kernel(
        x_ptr,
        scale_ptr,
        out_scale_ptr,
        grad_out_ptr,
        grad_x_ptr,
        grad_scale_ptr,
        grad_out_scale_ptr,
        n_rows,
        n_heads,
        dim,
        threshold,
        eps,
        HAS_SCALE: tl.constexpr,
        HAS_OUT_SCALE: tl.constexpr,
        NEED_SCALE_GRAD: tl.constexpr,
        NEED_OUT_SCALE_GRAD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < n_rows
        cmask = cols < dim
        mask = rmask[:, None] & cmask[None, :]

        x_val = tl.load(
            x_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        dout = tl.load(
            grad_out_ptr + rows[:, None] * dim + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        if HAS_SCALE:
            h_idx = rows % n_heads
            sc = tl.load(
                scale_ptr + h_idx[:, None] * dim + cols[None, :], mask=mask, other=1.0
            ).to(tl.float32)
            val = x_val * sc
        else:
            h_idx = rows % n_heads
            sc = 1.0
            val = x_val

        norm = tl.sqrt_rn(tl.sum(val * val, axis=1))
        raw_f = tl.div_rn(threshold, norm + eps)
        clipped_mask = raw_f < 1.0
        if HAS_OUT_SCALE:
            sb_idx = rows // n_heads
            osc = tl.load(out_scale_ptr + sb_idx, mask=rmask, other=1.0).to(tl.float32)
            if NEED_OUT_SCALE_GRAD:
                pre_y = (
                    (val * tl.minimum(raw_f, 1.0)[:, None])
                    .to(x_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                d_osc = tl.sum(dout * pre_y, axis=1)
                tl.atomic_add(grad_out_scale_ptr + sb_idx, d_osc, mask=rmask)
            dout = (dout * osc[:, None]).to(x_ptr.dtype.element_ty).to(tl.float32)

        dot_gv = tl.sum(dout * val, axis=1)
        safe_norm = tl.where(norm > 0.0, norm, 1.0)
        d_val_clipped = raw_f[:, None] * (
            dout - (dot_gv / ((norm + eps) * safe_norm))[:, None] * val
        )
        d_val = tl.where(clipped_mask[:, None], d_val_clipped, dout)
        if HAS_SCALE:
            grad_x = d_val * sc
            if NEED_SCALE_GRAD:
                d_sc = d_val * x_val
                tl.atomic_add(
                    grad_scale_ptr + h_idx[:, None] * dim + cols[None, :],
                    d_sc,
                    mask=mask,
                )
        else:
            grad_x = d_val
        tl.store(
            grad_x_ptr + rows[:, None] * dim + cols[None, :],
            grad_x.to(grad_x_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _pair_rms_norm_cat_fwd_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        inv_rms_h_ptr,
        inv_rms_m_ptr,
        hidden_size,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_h = row * hidden_size
        sum_h = 0.0
        sum_m = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < hidden_size
            hv = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            mv = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            sum_h += tl.sum(hv * hv, axis=0)
            sum_m += tl.sum(mv * mv, axis=0)
        h_f32 = hidden_size.to(tl.float32)
        inv_rh = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_h, h_f32) + eps))
        inv_rm = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_m, h_f32) + eps))
        tl.store(inv_rms_h_ptr + row, inv_rh)
        tl.store(inv_rms_m_ptr + row, inv_rm)

        out_row = row * (2 * hidden_size)
        out_ty = out_ptr.dtype.element_ty
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < hidden_size
            hv = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            mv = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + out_row + offs, (hv * inv_rh).to(out_ty), mask=mask)
            tl.store(
                out_ptr + out_row + hidden_size + offs,
                (mv * inv_rm).to(out_ty),
                mask=mask,
            )

    @triton.jit
    def _pair_rms_norm_cat_bwd_kernel(
        h_ptr,
        m_ptr,
        inv_rms_h_ptr,
        inv_rms_m_ptr,
        grad_out_ptr,
        grad_h_ptr,
        grad_m_ptr,
        hidden_size,
        inv_hidden,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_h = row * hidden_size
        out_row = row * (2 * hidden_size)
        inv_rh = tl.load(inv_rms_h_ptr + row).to(tl.float32)
        inv_rm = tl.load(inv_rms_m_ptr + row).to(tl.float32)

        dot_h = 0.0
        dot_m = 0.0
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < hidden_size
            hv = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            mv = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            gh = tl.load(grad_out_ptr + out_row + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            gm = tl.load(
                grad_out_ptr + out_row + hidden_size + offs, mask=mask, other=0.0
            ).to(tl.float32)
            dot_h += tl.sum(gh * hv, axis=0)
            dot_m += tl.sum(gm * mv, axis=0)

        ch = dot_h * inv_hidden * inv_rh * inv_rh
        cm = dot_m * inv_hidden * inv_rm * inv_rm
        gh_ty = grad_h_ptr.dtype.element_ty
        gm_ty = grad_m_ptr.dtype.element_ty
        for h_start in range(0, hidden_size, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < hidden_size
            hv = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            mv = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
            gh = tl.load(grad_out_ptr + out_row + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            gm = tl.load(
                grad_out_ptr + out_row + hidden_size + offs, mask=mask, other=0.0
            ).to(tl.float32)
            tl.store(
                grad_h_ptr + row_h + offs,
                (inv_rh * (gh - ch * hv)).to(gh_ty),
                mask=mask,
            )
            tl.store(
                grad_m_ptr + row_h + offs,
                (inv_rm * (gm - cm * mv)).to(gm_ty),
                mask=mask,
            )

    @triton.jit
    def _message_gate_blend_fwd_kernel(
        h_ptr,
        m_ptr,
        fg_ptr,
        out_ptr,
        hidden_size,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs < hidden_size
        row_h = row * hidden_size
        row_fg = row * (2 * hidden_size)
        hf = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
        mf = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
        f_log = tl.load(fg_ptr + row_fg + offs, mask=mask, other=0.0).to(tl.float32)
        g_log = tl.load(fg_ptr + row_fg + hidden_size + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        f_gate = libdevice.tanh(f_log)
        g_gate = libdevice.tanh(g_log)
        one_minus_f = libdevice.sub_rn(1.0, f_gate)
        t1 = libdevice.mul_rn(one_minus_f, hf)
        t2 = libdevice.mul_rn(g_gate, mf)
        out = libdevice.add_rn(t1, t2)
        tl.store(out_ptr + row_h + offs, out, mask=mask)

    @triton.jit
    def _message_gate_blend_bwd_kernel(
        h_ptr,
        m_ptr,
        fg_ptr,
        grad_out_ptr,
        grad_h_ptr,
        grad_m_ptr,
        grad_fg_ptr,
        hidden_size,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs < hidden_size
        row_h = row * hidden_size
        row_fg = row * (2 * hidden_size)
        hf = tl.load(h_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
        mf = tl.load(m_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
        f_log = tl.load(fg_ptr + row_fg + offs, mask=mask, other=0.0).to(tl.float32)
        g_log = tl.load(fg_ptr + row_fg + hidden_size + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        dout = tl.load(grad_out_ptr + row_h + offs, mask=mask, other=0.0).to(tl.float32)
        f_gate = libdevice.tanh(f_log)
        g_gate = libdevice.tanh(g_log)
        tl.store(
            grad_h_ptr + row_h + offs,
            (dout * (1.0 - f_gate)).to(grad_h_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            grad_m_ptr + row_h + offs,
            (dout * g_gate).to(grad_m_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            grad_fg_ptr + row_fg + offs, -dout * hf * (1.0 - f_gate * f_gate), mask=mask
        )
        tl.store(
            grad_fg_ptr + row_fg + hidden_size + offs,
            dout * mf * (1.0 - g_gate * g_gate),
            mask=mask,
        )

    _ELEMENTWISE_KERNELS = {
        "triton": triton,
        "situ_fwd": _situ_and_mul_fwd_kernel,
        "situ_bwd": _situ_and_mul_bwd_kernel,
        "l2_clip_fwd": _l2_clip_fwd_kernel,
        "l2_clip_bwd": _l2_clip_bwd_kernel,
        "pair_rms_fwd": _pair_rms_norm_cat_fwd_kernel,
        "pair_rms_bwd": _pair_rms_norm_cat_bwd_kernel,
        "msg_blend_fwd": _message_gate_blend_fwd_kernel,
        "msg_blend_bwd": _message_gate_blend_bwd_kernel,
    }
    return _ELEMENTWISE_KERNELS


def _ensure_attn_res_kernels() -> dict[str, Any]:
    global _ATTN_RES_KERNELS
    if _ATTN_RES_KERNELS is not None:
        return _ATTN_RES_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _load_src(
        n: tl.constexpr,
        row_off,
        offs,
        mask,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
    ):
        if n == 0:
            return tl.load(s0 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 1:
            return tl.load(s1 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 2:
            return tl.load(s2 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 3:
            return tl.load(s3 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 4:
            return tl.load(s4 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 5:
            return tl.load(s5 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 6:
            return tl.load(s6 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 7:
            return tl.load(s7 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 8:
            return tl.load(s8 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 9:
            return tl.load(s9 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        elif n == 10:
            return tl.load(s10 + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            return tl.load(s11 + row_off + offs, mask=mask, other=0.0).to(tl.float32)

    @triton.jit
    def _store_grad(
        n: tl.constexpr,
        row_off,
        offs,
        mask,
        val,
        g0,
        g1,
        g2,
        g3,
        g4,
        g5,
        g6,
        g7,
        g8,
        g9,
        g10,
        g11,
    ):
        if n == 0:
            tl.store(g0 + row_off + offs, val.to(g0.dtype.element_ty), mask=mask)
        elif n == 1:
            tl.store(g1 + row_off + offs, val.to(g1.dtype.element_ty), mask=mask)
        elif n == 2:
            tl.store(g2 + row_off + offs, val.to(g2.dtype.element_ty), mask=mask)
        elif n == 3:
            tl.store(g3 + row_off + offs, val.to(g3.dtype.element_ty), mask=mask)
        elif n == 4:
            tl.store(g4 + row_off + offs, val.to(g4.dtype.element_ty), mask=mask)
        elif n == 5:
            tl.store(g5 + row_off + offs, val.to(g5.dtype.element_ty), mask=mask)
        elif n == 6:
            tl.store(g6 + row_off + offs, val.to(g6.dtype.element_ty), mask=mask)
        elif n == 7:
            tl.store(g7 + row_off + offs, val.to(g7.dtype.element_ty), mask=mask)
        elif n == 8:
            tl.store(g8 + row_off + offs, val.to(g8.dtype.element_ty), mask=mask)
        elif n == 9:
            tl.store(g9 + row_off + offs, val.to(g9.dtype.element_ty), mask=mask)
        elif n == 10:
            tl.store(g10 + row_off + offs, val.to(g10.dtype.element_ty), mask=mask)
        else:
            tl.store(g11 + row_off + offs, val.to(g11.dtype.element_ty), mask=mask)

    @triton.jit
    def _attn_res_mix_fwd_kernel(
        eff_q_ptr,
        out_ptr,
        inv_rms_ptr,
        probs_ptr,
        n_rows,
        hidden_size,
        eps,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        N_SRC: tl.constexpr,
        N_PAD: tl.constexpr,
        Q_NUM: tl.constexpr,
        Q_PAD: tl.constexpr,
        NORMALIZE_VALUES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_off = row * hidden_size
        q_offs = tl.arange(0, Q_PAD).to(tl.int64)
        q_mask = q_offs < Q_NUM
        n_offs = tl.arange(0, N_PAD).to(tl.int64)
        n_mask = n_offs < N_SRC
        qn_mask = q_mask[:, None] & n_mask[None, :]
        h_f32 = hidden_size.to(tl.float32)

        inv_rms_vec = tl.zeros((N_PAD,), dtype=tl.float32)
        logits = tl.full((Q_PAD, N_PAD), -float("inf"), dtype=tl.float32)
        for n in tl.static_range(N_SRC):
            sum_sq = 0.0
            dots = tl.zeros((Q_PAD,), dtype=tl.float32)
            for h_start in range(0, hidden_size, BLOCK_H):
                h_offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
                h_mask = h_offs < hidden_size
                v = _load_src(
                    n,
                    row_off,
                    h_offs,
                    h_mask,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    s8,
                    s9,
                    s10,
                    s11,
                )
                sum_sq += tl.sum(v * v, axis=0)
                eq = tl.load(
                    eff_q_ptr + q_offs[:, None] * hidden_size + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dots += tl.sum(eq * v[None, :], axis=1)
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, h_f32) + eps))
            is_n = n_offs == n
            inv_rms_vec = tl.where(is_n, inv_r, inv_rms_vec)
            logits = tl.where(is_n[None, :], (dots * inv_r)[:, None], logits)

        max_l = tl.max(logits, axis=1)
        exp_l = tl.where(qn_mask, tl.exp(logits - max_l[:, None]), 0.0)
        probs = tl.div_rn(exp_l, tl.sum(exp_l, axis=1)[:, None])

        tl.store(inv_rms_ptr + row * N_SRC + n_offs, inv_rms_vec, mask=n_mask)
        tl.store(
            probs_ptr + (q_offs[:, None] * n_rows + row) * N_SRC + n_offs[None, :],
            probs,
            mask=qn_mask,
        )

        weights = probs * inv_rms_vec[None, :] if NORMALIZE_VALUES else probs
        for h_start in range(0, hidden_size, BLOCK_H):
            h_offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
            h_mask = h_offs < hidden_size
            acc = tl.zeros((Q_PAD, BLOCK_H), dtype=tl.float32)
            for n in tl.static_range(N_SRC):
                v = _load_src(
                    n,
                    row_off,
                    h_offs,
                    h_mask,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    s8,
                    s9,
                    s10,
                    s11,
                )
                w = tl.sum(tl.where((n_offs == n)[None, :], weights, 0.0), axis=1)
                acc += w[:, None] * v[None, :]
            tl.store(
                out_ptr
                + (q_offs[:, None] * n_rows + row) * hidden_size
                + h_offs[None, :],
                acc,
                mask=q_mask[:, None] & h_mask[None, :],
            )

    @triton.jit
    def _attn_res_mix_bwd_kernel(
        eff_q_ptr,
        inv_rms_ptr,
        probs_ptr,
        grad_out_ptr,
        dl_r_ptr,
        n_rows,
        hidden_size,
        inv_hidden,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        g0,
        g1,
        g2,
        g3,
        g4,
        g5,
        g6,
        g7,
        g8,
        g9,
        g10,
        g11,
        N_SRC: tl.constexpr,
        N_PAD: tl.constexpr,
        Q_NUM: tl.constexpr,
        Q_PAD: tl.constexpr,
        NORMALIZE_VALUES: tl.constexpr,
        SAVE_DL_R: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_off = row * hidden_size
        q_offs = tl.arange(0, Q_PAD).to(tl.int64)
        q_mask = q_offs < Q_NUM
        n_offs = tl.arange(0, N_PAD).to(tl.int64)
        n_mask = n_offs < N_SRC
        qn_mask = q_mask[:, None] & n_mask[None, :]

        inv_rms_vec = tl.load(
            inv_rms_ptr + row * N_SRC + n_offs, mask=n_mask, other=0.0
        )
        p_all = tl.load(
            probs_ptr + (q_offs[:, None] * n_rows + row) * N_SRC + n_offs[None, :],
            mask=qn_mask,
            other=0.0,
        )

        dp_all = tl.zeros((Q_PAD, N_PAD), dtype=tl.float32)
        dvq_all = tl.zeros((Q_PAD, N_PAD), dtype=tl.float32)
        duv_all = tl.zeros((N_PAD,), dtype=tl.float32)
        for n in tl.static_range(N_SRC):
            is_n = n_offs == n
            inv_r = tl.sum(tl.where(is_n, inv_rms_vec, 0.0), axis=0)
            p_n = tl.sum(tl.where(is_n[None, :], p_all, 0.0), axis=1)
            dp_n = tl.zeros((Q_PAD,), dtype=tl.float32)
            dvq_n = tl.zeros((Q_PAD,), dtype=tl.float32)
            duv_n = 0.0
            for h_start in range(0, hidden_size, BLOCK_H):
                h_offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
                h_mask = h_offs < hidden_size
                v = _load_src(
                    n,
                    row_off,
                    h_offs,
                    h_mask,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    s8,
                    s9,
                    s10,
                    s11,
                )
                go = tl.load(
                    grad_out_ptr
                    + (q_offs[:, None] * n_rows + row) * hidden_size
                    + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                eq = tl.load(
                    eff_q_ptr + q_offs[:, None] * hidden_size + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot_gv = tl.sum(go * v[None, :], axis=1)
                if NORMALIZE_VALUES:
                    dp_n += dot_gv * inv_r
                    duv_n += tl.sum(p_n * dot_gv, axis=0)
                else:
                    dp_n += dot_gv
                dvq_n += tl.sum(eq * v[None, :], axis=1)
            dp_all = tl.where(is_n[None, :], dp_n[:, None], dp_all)
            dvq_all = tl.where(is_n[None, :], dvq_n[:, None], dvq_all)
            if NORMALIZE_VALUES:
                duv_all = tl.where(is_n, duv_n, duv_all)

        p_dot_dp = tl.sum(p_all * dp_all, axis=1)
        dl_all = tl.where(qn_mask, p_all * (dp_all - p_dot_dp[:, None]), 0.0)
        dl_r_all = dl_all * inv_rms_vec[None, :]
        if SAVE_DL_R:
            tl.store(
                dl_r_ptr + (q_offs[:, None] * n_rows + row) * N_SRC + n_offs[None, :],
                dl_r_all,
                mask=qn_mask,
            )

        dr_vec = tl.sum(dl_all * dvq_all, axis=0) + (
            duv_all if NORMALIZE_VALUES else 0.0
        )
        coeff_vec = -(dr_vec * inv_rms_vec * inv_rms_vec * inv_rms_vec) * inv_hidden
        p_eff_all = p_all * inv_rms_vec[None, :] if NORMALIZE_VALUES else p_all

        for n in tl.static_range(N_SRC):
            is_n = n_offs == n
            p_eff = tl.sum(tl.where(is_n[None, :], p_eff_all, 0.0), axis=1)
            dl_r_n = tl.sum(tl.where(is_n[None, :], dl_r_all, 0.0), axis=1)
            coeff_v = tl.sum(tl.where(is_n, coeff_vec, 0.0), axis=0)
            for h_start in range(0, hidden_size, BLOCK_H):
                h_offs = h_start + tl.arange(0, BLOCK_H).to(tl.int64)
                h_mask = h_offs < hidden_size
                v = _load_src(
                    n,
                    row_off,
                    h_offs,
                    h_mask,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    s8,
                    s9,
                    s10,
                    s11,
                )
                go = tl.load(
                    grad_out_ptr
                    + (q_offs[:, None] * n_rows + row) * hidden_size
                    + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                eq = tl.load(
                    eff_q_ptr + q_offs[:, None] * hidden_size + h_offs[None, :],
                    mask=q_mask[:, None] & h_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                gv = (
                    tl.sum(p_eff[:, None] * go, axis=0)
                    + tl.sum(dl_r_n[:, None] * eq, axis=0)
                    + coeff_v * v
                )
                _store_grad(
                    n,
                    row_off,
                    h_offs,
                    h_mask,
                    gv,
                    g0,
                    g1,
                    g2,
                    g3,
                    g4,
                    g5,
                    g6,
                    g7,
                    g8,
                    g9,
                    g10,
                    g11,
                )

    _ATTN_RES_KERNELS = {
        "triton": triton,
        "fwd": _attn_res_mix_fwd_kernel,
        "bwd": _attn_res_mix_bwd_kernel,
    }
    return _ATTN_RES_KERNELS


def _ensure_sconv_kernels() -> dict[str, Any]:
    global _SCONV_KERNELS
    if _SCONV_KERNELS is not None:
        return _SCONV_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _static_sconv_fwd_kernel(
        x_ptr,
        ext_ptr,
        w_ptr,
        lag_or_pos_ptr,
        out_ptr,
        seq_len,
        batch,
        channels,
        inv_scale,
        WIDTH: tl.constexpr,
        HAS_LAG_TABLE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        total_sb = seq_len * batch
        t = sb // batch
        b = sb % batch
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < channels

        x_ty = x_ptr.dtype.element_ty
        cur = tl.load(x_ptr + sb * channels + c_offs, mask=c_mask, other=0.0).to(
            tl.float32
        )
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        pos = 0
        if not HAS_LAG_TABLE:
            pos = tl.load(lag_or_pos_ptr + sb).to(tl.int64)

        for tap in tl.static_range(WIDTH):
            lag = WIDTH - 1 - tap
            w_tap = (
                tl.load(w_ptr + c_offs * WIDTH + tap, mask=c_mask, other=0.0)
                .to(x_ty)
                .to(tl.float32)
            )
            if lag == 0:
                shifted = cur
            else:
                if HAS_LAG_TABLE:
                    src = tl.load(lag_or_pos_ptr + lag * total_sb + sb).to(tl.int64)
                else:
                    src = tl.where(pos >= lag, t - lag, -1)
                valid = (src >= 0) & c_mask
                safe_src = tl.where(src >= 0, src, 0)
                shifted = tl.load(
                    ext_ptr + (safe_src * batch + b) * channels + c_offs,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
            acc += shifted * w_tap

        out = ((acc + cur) * inv_scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + sb * channels + c_offs, out, mask=c_mask)

    @triton.jit
    def _static_sconv_bwd_simple_kernel(
        x_ptr,
        w_ptr,
        pos_ptr,
        grad_out_ptr,
        grad_x_ptr,
        grad_w_ptr,
        seq_len,
        batch,
        channels,
        inv_scale,
        WIDTH: tl.constexpr,
        NEED_W_GRAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        t = sb // batch
        b = sb % batch
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < channels
        x_ty = x_ptr.dtype.element_ty

        g_self = (
            tl.load(grad_out_ptr + sb * channels + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            * inv_scale
        )
        w_lag0 = (
            tl.load(w_ptr + c_offs * WIDTH + (WIDTH - 1), mask=c_mask, other=0.0)
            .to(x_ty)
            .to(tl.float32)
        )
        gx = g_self * (1.0 + w_lag0)
        if NEED_W_GRAD:
            x_self = tl.load(x_ptr + sb * channels + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            tl.atomic_add(
                grad_w_ptr + c_offs * WIDTH + (WIDTH - 1), g_self * x_self, mask=c_mask
            )

        for lag in tl.static_range(1, WIDTH):
            tap = WIDTH - 1 - lag
            w_tap = (
                tl.load(w_ptr + c_offs * WIDTH + tap, mask=c_mask, other=0.0)
                .to(x_ty)
                .to(tl.float32)
            )
            t_fut = t + lag
            in_bounds = t_fut < seq_len
            safe_fut_sb = tl.where(in_bounds, t_fut * batch + b, 0)
            fut_pos = tl.load(pos_ptr + safe_fut_sb, mask=in_bounds, other=-1).to(
                tl.int64
            )
            valid = in_bounds & (fut_pos >= lag)
            g_fut = (
                tl.load(
                    grad_out_ptr + safe_fut_sb * channels + c_offs,
                    mask=valid & c_mask,
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )
            gx += g_fut * w_tap
            if NEED_W_GRAD:
                cur_pos = tl.load(pos_ptr + sb).to(tl.int64)
                has_src = (cur_pos >= lag) & (t >= lag)
                safe_src = tl.where(has_src, t - lag, 0)
                x_src = tl.load(
                    x_ptr + (safe_src * batch + b) * channels + c_offs,
                    mask=has_src & c_mask,
                    other=0.0,
                ).to(tl.float32)
                tl.atomic_add(
                    grad_w_ptr + c_offs * WIDTH + tap,
                    g_self * x_src,
                    mask=has_src & c_mask,
                )

        tl.store(
            grad_x_ptr + sb * channels + c_offs,
            gx.to(grad_x_ptr.dtype.element_ty),
            mask=c_mask,
        )

    @triton.jit
    def _static_sconv_bwd_table_kernel(
        ext_ptr,
        w_ptr,
        lag_ptr,
        grad_out_ptr,
        grad_ext_fp32_ptr,
        grad_w_ptr,
        seq_len,
        batch,
        channels,
        inv_scale,
        WIDTH: tl.constexpr,
        NEED_W_GRAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        total_sb = seq_len * batch
        b = sb % batch
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = c_offs < channels
        x_ty = ext_ptr.dtype.element_ty

        g = (
            tl.load(grad_out_ptr + sb * channels + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            * inv_scale
        )
        w_lag0 = (
            tl.load(w_ptr + c_offs * WIDTH + (WIDTH - 1), mask=c_mask, other=0.0)
            .to(x_ty)
            .to(tl.float32)
        )
        tl.atomic_add(
            grad_ext_fp32_ptr + sb * channels + c_offs, g * (1.0 + w_lag0), mask=c_mask
        )
        if NEED_W_GRAD:
            x_self = tl.load(
                ext_ptr + sb * channels + c_offs, mask=c_mask, other=0.0
            ).to(tl.float32)
            tl.atomic_add(
                grad_w_ptr + c_offs * WIDTH + (WIDTH - 1), g * x_self, mask=c_mask
            )

        for lag in tl.static_range(1, WIDTH):
            tap = WIDTH - 1 - lag
            src = tl.load(lag_ptr + lag * total_sb + sb).to(tl.int64)
            if src >= 0:
                w_tap = (
                    tl.load(w_ptr + c_offs * WIDTH + tap, mask=c_mask, other=0.0)
                    .to(x_ty)
                    .to(tl.float32)
                )
                dst_row = src * batch + b
                tl.atomic_add(
                    grad_ext_fp32_ptr + dst_row * channels + c_offs,
                    g * w_tap,
                    mask=c_mask,
                )
                if NEED_W_GRAD:
                    x_src = tl.load(
                        ext_ptr + dst_row * channels + c_offs, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    tl.atomic_add(
                        grad_w_ptr + c_offs * WIDTH + tap, g * x_src, mask=c_mask
                    )

    @triton.jit
    def _dynamic_sconv_fwd_kernel(
        x_ptr,
        ext_ptr,
        static_w_ptr,
        dyn_w_ptr,
        lag_or_pos_ptr,
        out_ptr,
        seq_len,
        batch,
        heads,
        head_dim,
        inv_scale,
        WIDTH: tl.constexpr,
        HAS_LAG_TABLE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        total_sb = seq_len * batch
        t = sb // batch
        b = sb % batch
        channels = heads * head_dim
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < head_dim
        ch_offs = head * head_dim + d_offs

        cur = tl.load(x_ptr + sb * channels + ch_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        pos = 0
        if not HAS_LAG_TABLE:
            pos = tl.load(lag_or_pos_ptr + sb).to(tl.int64)

        dyn_base = (sb * heads + head) * WIDTH
        for lag in tl.static_range(WIDTH):
            sw = tl.load(
                static_w_ptr + lag * channels + ch_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            dw = tl.load(dyn_w_ptr + dyn_base + lag).to(tl.float32)
            if lag == 0:
                val = cur
            else:
                if HAS_LAG_TABLE:
                    src = tl.load(lag_or_pos_ptr + lag * total_sb + sb).to(tl.int64)
                else:
                    src = tl.where(pos >= lag, t - lag, -1)
                valid = (src >= 0) & d_mask
                safe_src = tl.where(src >= 0, src, 0)
                val = tl.load(
                    ext_ptr + (safe_src * batch + b) * channels + ch_offs,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
            acc += val * (sw + dw)

        out = ((acc + cur) * inv_scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + sb * channels + ch_offs, out, mask=d_mask)

    @triton.jit
    def _dynamic_sconv_bwd_simple_kernel(
        x_ptr,
        static_w_ptr,
        dyn_w_ptr,
        pos_ptr,
        grad_out_ptr,
        grad_x_ptr,
        grad_static_ptr,
        grad_dyn_ptr,
        seq_len,
        batch,
        heads,
        head_dim,
        inv_scale,
        WIDTH: tl.constexpr,
        NEED_STATIC_GRAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        t = sb // batch
        b = sb % batch
        channels = heads * head_dim
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < head_dim
        ch_offs = head * head_dim + d_offs

        g_self = (
            tl.load(grad_out_ptr + sb * channels + ch_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            * inv_scale
        )
        cur = tl.load(x_ptr + sb * channels + ch_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
        cur_pos = tl.load(pos_ptr + sb).to(tl.int64)
        dyn_base = (sb * heads + head) * WIDTH

        sw0 = tl.load(static_w_ptr + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw0 = tl.load(dyn_w_ptr + dyn_base).to(tl.float32)
        gx = g_self * (1.0 + sw0 + dw0)
        tl.store(
            grad_dyn_ptr + dyn_base,
            tl.sum(g_self * cur, axis=0).to(grad_dyn_ptr.dtype.element_ty),
        )
        if NEED_STATIC_GRAD:
            tl.atomic_add(grad_static_ptr + ch_offs, g_self * cur, mask=d_mask)

        for lag in tl.static_range(1, WIDTH):
            sw = tl.load(
                static_w_ptr + lag * channels + ch_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            has_src = (cur_pos >= lag) & (t >= lag)
            safe_src = tl.where(has_src, t - lag, 0)
            x_src = tl.load(
                x_ptr + (safe_src * batch + b) * channels + ch_offs,
                mask=has_src & d_mask,
                other=0.0,
            ).to(tl.float32)
            gdyn = tl.where(has_src, tl.sum(g_self * x_src, axis=0), 0.0)
            tl.store(
                grad_dyn_ptr + dyn_base + lag, gdyn.to(grad_dyn_ptr.dtype.element_ty)
            )
            if NEED_STATIC_GRAD:
                tl.atomic_add(
                    grad_static_ptr + lag * channels + ch_offs,
                    g_self * x_src,
                    mask=has_src & d_mask,
                )
            t_fut = t + lag
            in_bounds = t_fut < seq_len
            safe_fut_sb = tl.where(in_bounds, t_fut * batch + b, 0)
            fut_pos = tl.load(pos_ptr + safe_fut_sb, mask=in_bounds, other=-1).to(
                tl.int64
            )
            valid_fut = in_bounds & (fut_pos >= lag)
            g_fut = (
                tl.load(
                    grad_out_ptr + safe_fut_sb * channels + ch_offs,
                    mask=valid_fut & d_mask,
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )
            dw_fut = tl.load(
                dyn_w_ptr + (safe_fut_sb * heads + head) * WIDTH + lag,
                mask=valid_fut,
                other=0.0,
            ).to(tl.float32)
            gx += g_fut * (sw + dw_fut)

        tl.store(
            grad_x_ptr + sb * channels + ch_offs,
            gx.to(grad_x_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _dynamic_sconv_bwd_table_kernel(
        ext_ptr,
        static_w_ptr,
        dyn_w_ptr,
        lag_ptr,
        grad_out_ptr,
        grad_ext_fp32_ptr,
        grad_static_ptr,
        grad_dyn_ptr,
        seq_len,
        batch,
        heads,
        head_dim,
        inv_scale,
        WIDTH: tl.constexpr,
        NEED_STATIC_GRAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        sb = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        total_sb = seq_len * batch
        b = sb % batch
        channels = heads * head_dim
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < head_dim
        ch_offs = head * head_dim + d_offs

        g = (
            tl.load(grad_out_ptr + sb * channels + ch_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            * inv_scale
        )
        cur = tl.load(ext_ptr + sb * channels + ch_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
        dyn_base = (sb * heads + head) * WIDTH

        sw0 = tl.load(static_w_ptr + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw0 = tl.load(dyn_w_ptr + dyn_base).to(tl.float32)
        tl.atomic_add(
            grad_ext_fp32_ptr + sb * channels + ch_offs,
            g * (1.0 + sw0 + dw0),
            mask=d_mask,
        )
        tl.store(
            grad_dyn_ptr + dyn_base,
            tl.sum(g * cur, axis=0).to(grad_dyn_ptr.dtype.element_ty),
        )
        if NEED_STATIC_GRAD:
            tl.atomic_add(grad_static_ptr + ch_offs, g * cur, mask=d_mask)

        for lag in tl.static_range(1, WIDTH):
            src = tl.load(lag_ptr + lag * total_sb + sb).to(tl.int64)
            if src >= 0:
                sw = tl.load(
                    static_w_ptr + lag * channels + ch_offs, mask=d_mask, other=0.0
                ).to(tl.float32)
                dw = tl.load(dyn_w_ptr + dyn_base + lag).to(tl.float32)
                dst_row = src * batch + b
                x_src = tl.load(
                    ext_ptr + dst_row * channels + ch_offs, mask=d_mask, other=0.0
                ).to(tl.float32)
                tl.atomic_add(
                    grad_ext_fp32_ptr + dst_row * channels + ch_offs,
                    g * (sw + dw),
                    mask=d_mask,
                )
                tl.store(
                    grad_dyn_ptr + dyn_base + lag,
                    tl.sum(g * x_src, axis=0).to(grad_dyn_ptr.dtype.element_ty),
                )
                if NEED_STATIC_GRAD:
                    tl.atomic_add(
                        grad_static_ptr + lag * channels + ch_offs,
                        g * x_src,
                        mask=d_mask,
                    )
            else:
                tl.store(
                    grad_dyn_ptr + dyn_base + lag,
                    tl.zeros((), dtype=grad_dyn_ptr.dtype.element_ty),
                )

    _SCONV_KERNELS = {
        "triton": triton,
        "static_fwd": _static_sconv_fwd_kernel,
        "static_bwd_simple": _static_sconv_bwd_simple_kernel,
        "static_bwd_table": _static_sconv_bwd_table_kernel,
        "dynamic_fwd": _dynamic_sconv_fwd_kernel,
        "dynamic_bwd_simple": _dynamic_sconv_bwd_simple_kernel,
        "dynamic_bwd_table": _dynamic_sconv_bwd_table_kernel,
    }
    return _SCONV_KERNELS


# ---------------------------------------------------------------------------
# Autograd Functions wrapping the Triton kernels
# ---------------------------------------------------------------------------


def _cp_extend_no_grad(x: Tensor, plan: PrefixTreeSconvPlan) -> Tensor:
    """Exchange CP short-conv halo rows in ``x.dtype`` (forward only)."""
    if plan.cp_group is None or plan.send_indices is None:
        return x
    trailing = tuple(int(d) for d in x.shape[1:])
    send_buf = (
        x.index_select(0, plan.send_indices).contiguous()
        if plan.send_indices.numel() > 0
        else x.new_empty((0, *trailing))
    )
    recv_buf = x.new_empty((sum(plan.recv_splits), *trailing))
    torch.distributed.all_to_all_single(
        recv_buf,
        send_buf,
        output_split_sizes=list(plan.recv_splits),
        input_split_sizes=list(plan.send_splits),
        group=plan.cp_group,
    )
    return torch.cat((x, recv_buf), dim=0)


def _cp_reduce_sconv_grad_fp32(
    grad_ext_fp32: Tensor,
    *,
    local_rows: int,
    plan: PrefixTreeSconvPlan | None,
    out_dtype: torch.dtype,
) -> Tensor:
    """Accumulate local + remote CP gradients in FP32 and cast once to ``out_dtype``."""
    grad_local = grad_ext_fp32[:local_rows]
    if plan is not None and plan.cp_group is not None and plan.send_indices is not None:
        grad_recv = grad_ext_fp32[local_rows:].contiguous()
        trailing = tuple(int(d) for d in grad_recv.shape[1:])
        grad_send = grad_recv.new_empty((sum(plan.send_splits), *trailing))
        torch.distributed.all_to_all_single(
            grad_send,
            grad_recv,
            output_split_sizes=list(plan.send_splits),
            input_split_sizes=list(plan.recv_splits),
            group=plan.cp_group,
        )
        if plan.send_indices.numel() > 0:
            grad_local.index_add_(0, plan.send_indices, grad_send)
    return grad_local.to(out_dtype)


class _FusedSituAndMul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, inputs: Tensor, gate_softcap: float, up_softcap: float
    ) -> Tensor:
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        inp = inputs.contiguous()
        inter_size = int(inp.shape[-1]) // 2
        n_rows = inp.numel() // (2 * inter_size)
        out = torch.empty(
            (*inp.shape[:-1], inter_size), dtype=inp.dtype, device=inp.device
        )
        block_c = 1024
        grid = (n_rows, triton.cdiv(inter_size, block_c))
        with torch.cuda.device(inp.device):
            ops["situ_fwd"][grid](
                inp,
                out,
                inter_size,
                float(gate_softcap),
                float(up_softcap),
                HAS_GATE_CAP=gate_softcap > 0.0,
                HAS_UP_CAP=up_softcap > 0.0,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.save_for_backward(inp)
        ctx.gate_softcap = float(gate_softcap)
        ctx.up_softcap = float(up_softcap)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        (inp,) = ctx.saved_tensors
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        go = grad_out.contiguous()
        inter_size = int(inp.shape[-1]) // 2
        n_rows = inp.numel() // (2 * inter_size)
        grad_in = torch.empty_like(inp)
        block_c = 1024
        grid = (n_rows, triton.cdiv(inter_size, block_c))
        with torch.cuda.device(inp.device):
            ops["situ_bwd"][grid](
                inp,
                go,
                grad_in,
                inter_size,
                ctx.gate_softcap,
                ctx.up_softcap,
                HAS_GATE_CAP=ctx.gate_softcap > 0.0,
                HAS_UP_CAP=ctx.up_softcap > 0.0,
                BLOCK_C=block_c,
                num_warps=4,
            )
        return grad_in, None, None


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        threshold: float,
        scale: Tensor | None,
        output_scale: Tensor | None,
    ) -> Tensor:
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        xc = x.contiguous()
        dim = int(xc.shape[-1])
        n_rows = xc.numel() // dim
        n_heads = int(xc.shape[-2]) if xc.ndim >= 2 else 1
        sc_c = scale.contiguous() if scale is not None else xc
        osc_c = output_scale.contiguous() if output_scale is not None else xc
        out = torch.empty_like(xc)

        block_d = max(16, int(triton.next_power_of_2(dim)))
        block_m = 16 if block_d <= 32 else (8 if block_d <= 128 else 2)
        grid = (triton.cdiv(n_rows, block_m),)
        with torch.cuda.device(xc.device):
            ops["l2_clip_fwd"][grid](
                xc,
                sc_c,
                osc_c,
                out,
                n_rows,
                n_heads,
                dim,
                float(threshold),
                float(L2_CLIP_EPS),
                HAS_SCALE=scale is not None,
                HAS_OUT_SCALE=output_scale is not None,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(
            xc,
            sc_c if scale is not None else None,
            osc_c if output_scale is not None else None,
        )
        ctx.threshold = float(threshold)
        ctx.n_heads = n_heads
        ctx.block_m = block_m
        ctx.block_d = block_d
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        xc, sc, osc = ctx.saved_tensors
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        go = grad_out.contiguous()
        dim = int(xc.shape[-1])
        n_rows = xc.numel() // dim
        grad_x = torch.empty_like(xc)

        need_sc_grad = sc is not None and ctx.needs_input_grad[2]
        need_osc_grad = osc is not None and ctx.needs_input_grad[3]
        grad_sc_fp32 = (
            torch.zeros(sc.shape, dtype=torch.float32, device=xc.device)
            if need_sc_grad
            else grad_x
        )
        grad_osc_fp32 = (
            torch.zeros(osc.shape, dtype=torch.float32, device=xc.device)
            if need_osc_grad
            else grad_x
        )
        grid = (triton.cdiv(n_rows, ctx.block_m),)
        with torch.cuda.device(xc.device):
            ops["l2_clip_bwd"][grid](
                xc,
                sc if sc is not None else xc,
                osc if osc is not None else xc,
                go,
                grad_x,
                grad_sc_fp32,
                grad_osc_fp32,
                n_rows,
                ctx.n_heads,
                dim,
                ctx.threshold,
                float(L2_CLIP_EPS),
                HAS_SCALE=sc is not None,
                HAS_OUT_SCALE=osc is not None,
                NEED_SCALE_GRAD=need_sc_grad,
                NEED_OUT_SCALE_GRAD=need_osc_grad,
                BLOCK_M=ctx.block_m,
                BLOCK_D=ctx.block_d,
                num_warps=4,
            )
        grad_sc = grad_sc_fp32.to(sc.dtype) if need_sc_grad else None
        grad_osc = grad_osc_fp32.to(osc.dtype) if need_osc_grad else None
        return grad_x, None, grad_sc, grad_osc


class _FusedPairRmsNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: Tensor,
        m: Tensor,
        out_dtype: torch.dtype,
        eps: float,
    ) -> Tensor:
        ops = _ensure_elementwise_kernels()
        hc = h.contiguous()
        mc = m.contiguous()
        hidden_size = int(hc.shape[-1])
        n_rows = hc.numel() // hidden_size
        out = torch.empty(
            (*hc.shape[:-1], 2 * hidden_size), dtype=out_dtype, device=hc.device
        )
        inv_rh = torch.empty((n_rows,), dtype=torch.float32, device=hc.device)
        inv_rm = torch.empty((n_rows,), dtype=torch.float32, device=hc.device)
        with torch.cuda.device(hc.device):
            ops["pair_rms_fwd"][(n_rows,)](
                hc,
                mc,
                out,
                inv_rh,
                inv_rm,
                hidden_size,
                float(eps),
                BLOCK_H=1024,
                num_warps=4,
            )
        ctx.save_for_backward(hc, mc, inv_rh, inv_rm)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        hc, mc, inv_rh, inv_rm = ctx.saved_tensors
        ops = _ensure_elementwise_kernels()
        go = grad_out.contiguous()
        hidden_size = int(hc.shape[-1])
        n_rows = hc.numel() // hidden_size
        grad_h = torch.empty_like(hc)
        grad_m = torch.empty_like(mc)
        with torch.cuda.device(hc.device):
            ops["pair_rms_bwd"][(n_rows,)](
                hc,
                mc,
                inv_rh,
                inv_rm,
                go,
                grad_h,
                grad_m,
                hidden_size,
                1.0 / float(hidden_size),
                BLOCK_H=1024,
                num_warps=4,
            )
        return grad_h, grad_m, None, None


class _FusedMessageGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: Tensor, m: Tensor, fg_logits: Tensor) -> Tensor:
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        hc = h.contiguous()
        mc = m.contiguous()
        fgc = fg_logits.contiguous()
        hidden_size = int(hc.shape[-1])
        n_rows = hc.numel() // hidden_size
        out = torch.empty(hc.shape, dtype=torch.float32, device=hc.device)
        block_h = 1024
        grid = (n_rows, triton.cdiv(hidden_size, block_h))
        with torch.cuda.device(hc.device):
            ops["msg_blend_fwd"][grid](
                hc,
                mc,
                fgc,
                out,
                hidden_size,
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.save_for_backward(hc, mc, fgc)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        hc, mc, fgc = ctx.saved_tensors
        ops = _ensure_elementwise_kernels()
        triton = ops["triton"]
        go = grad_out.contiguous()
        hidden_size = int(hc.shape[-1])
        n_rows = hc.numel() // hidden_size
        grad_h = torch.empty_like(hc)
        grad_m = torch.empty_like(mc)
        grad_fg = torch.empty_like(fgc)
        block_h = 1024
        grid = (n_rows, triton.cdiv(hidden_size, block_h))
        with torch.cuda.device(hc.device):
            ops["msg_blend_bwd"][grid](
                hc,
                mc,
                fgc,
                go,
                grad_h,
                grad_m,
                grad_fg,
                hidden_size,
                BLOCK_H=block_h,
                num_warps=4,
            )
        return grad_h, grad_m, grad_fg


def _pad_sources_12(sources: Sequence[Tensor]) -> tuple[Tensor, ...]:
    first = sources[0]
    padded = list(sources)
    while len(padded) < _MAX_ATTN_RES_SOURCES:
        padded.append(first)
    return tuple(padded)


class _FusedAttnResMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        queries: Tensor,
        normalize_values: bool,
        eps: float,
        *sources: Tensor,
    ) -> Tensor:
        ops = _ensure_attn_res_kernels()
        triton = ops["triton"]
        n_src = len(sources)
        srcs_c = tuple(s.contiguous() for s in sources)
        ref_shape = srcs_c[0].shape
        hidden_size = int(ref_shape[-1])
        n_rows = srcs_c[0].numel() // hidden_size
        q_num = int(queries.shape[0])
        q_pad = 1 if q_num == 1 else int(triton.next_power_of_2(q_num))
        n_pad = int(triton.next_power_of_2(max(2, n_src)))

        eff_q = (queries.float() * (hidden_size**-0.5)).contiguous()
        out = torch.empty(
            (q_num, *ref_shape), dtype=torch.float32, device=srcs_c[0].device
        )
        inv_rms = torch.empty(
            (n_rows, n_src), dtype=torch.float32, device=srcs_c[0].device
        )
        probs = torch.empty(
            (q_num, n_rows, n_src), dtype=torch.float32, device=srcs_c[0].device
        )
        padded = _pad_sources_12(srcs_c)
        with torch.cuda.device(srcs_c[0].device):
            ops["fwd"][(n_rows,)](
                eff_q,
                out,
                inv_rms,
                probs,
                n_rows,
                hidden_size,
                float(eps),
                *padded,
                N_SRC=n_src,
                N_PAD=n_pad,
                Q_NUM=q_num,
                Q_PAD=q_pad,
                NORMALIZE_VALUES=normalize_values,
                BLOCK_H=1024,
                num_warps=4,
            )
        ctx.save_for_backward(eff_q, inv_rms, probs, *srcs_c)
        ctx.n_src = n_src
        ctx.n_pad = n_pad
        ctx.q_num = q_num
        ctx.q_pad = q_pad
        ctx.normalize_values = normalize_values
        ctx.queries_dtype = queries.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        saved = ctx.saved_tensors
        eff_q, inv_rms, probs = saved[0], saved[1], saved[2]
        srcs_c = saved[3:]
        n_src = ctx.n_src
        hidden_size = int(srcs_c[0].shape[-1])
        n_rows = srcs_c[0].numel() // hidden_size
        q_num = ctx.q_num
        need_q_grad = bool(ctx.needs_input_grad[0])

        ops = _ensure_attn_res_kernels()
        go = grad_out.contiguous()
        grad_srcs = tuple(torch.empty_like(s) for s in srcs_c)
        dl_r = (
            torch.empty((q_num, n_rows, n_src), dtype=torch.float32, device=go.device)
            if need_q_grad
            else probs
        )
        padded_s = _pad_sources_12(srcs_c)
        padded_g = _pad_sources_12(grad_srcs)
        with torch.cuda.device(go.device):
            ops["bwd"][(n_rows,)](
                eff_q,
                inv_rms,
                probs,
                go,
                dl_r,
                n_rows,
                hidden_size,
                1.0 / float(hidden_size),
                *padded_s,
                *padded_g,
                N_SRC=n_src,
                N_PAD=ctx.n_pad,
                Q_NUM=q_num,
                Q_PAD=ctx.q_pad,
                NORMALIZE_VALUES=ctx.normalize_values,
                SAVE_DL_R=need_q_grad,
                BLOCK_H=1024,
                num_warps=4,
            )

        grad_queries: Tensor | None = None
        if need_q_grad:
            gq = torch.zeros(
                (q_num, hidden_size), dtype=torch.float32, device=go.device
            )
            inv_sqrt_h = hidden_size**-0.5
            for n in range(n_src):
                gq = gq + torch.matmul(
                    dl_r[:, :, n], srcs_c[n].reshape(n_rows, hidden_size).float()
                )
            grad_queries = (gq * inv_sqrt_h).to(ctx.queries_dtype)

        return (grad_queries, None, None, *grad_srcs)


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight: Tensor,
        lag_or_pos: Tensor,
        halo: PrefixTreeSconvPlan | None,
    ) -> Tensor:
        ops = _ensure_sconv_kernels()
        triton = ops["triton"]
        xc = x.contiguous()
        ext_c = xc if halo is None else _cp_extend_no_grad(xc, halo).contiguous()
        wc = weight.contiguous()
        lp_c = lag_or_pos.contiguous()
        seq_len, batch, channels = (int(d) for d in xc.shape)
        width = int(wc.shape[1])
        inv_scale = (width + 1) ** -0.5
        out = torch.empty_like(xc)
        block_c = 512
        grid = (seq_len * batch, triton.cdiv(channels, block_c))
        with torch.cuda.device(xc.device):
            ops["static_fwd"][grid](
                xc,
                ext_c,
                wc,
                lp_c,
                out,
                seq_len,
                batch,
                channels,
                inv_scale,
                WIDTH=width,
                HAS_LAG_TABLE=halo is not None,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.save_for_backward(ext_c, wc, lp_c)
        ctx.seq_len = seq_len
        ctx.halo = halo
        ctx.width = width
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        ext_c, wc, lp_c = ctx.saved_tensors
        ops = _ensure_sconv_kernels()
        triton = ops["triton"]
        go = grad_out.contiguous()
        seq_len = int(ctx.seq_len)
        batch, channels = int(ext_c.shape[1]), int(ext_c.shape[2])
        width = ctx.width
        need_w_grad = bool(ctx.needs_input_grad[1])
        grad_w_fp32 = (
            torch.zeros(wc.shape, dtype=torch.float32, device=ext_c.device)
            if need_w_grad
            else ext_c
        )
        block_c = 512
        grid = (seq_len * batch, triton.cdiv(channels, block_c))

        if ctx.halo is None:
            grad_x = torch.empty(
                (seq_len, batch, channels), dtype=ext_c.dtype, device=ext_c.device
            )
            with torch.cuda.device(ext_c.device):
                ops["static_bwd_simple"][grid](
                    ext_c,
                    wc,
                    lp_c,
                    go,
                    grad_x,
                    grad_w_fp32,
                    seq_len,
                    batch,
                    channels,
                    ctx.inv_scale,
                    WIDTH=width,
                    NEED_W_GRAD=need_w_grad,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
            grad_w = grad_w_fp32.to(wc.dtype) if need_w_grad else None
            return grad_x, grad_w, None, None

        grad_ext_fp32 = torch.zeros(
            ext_c.shape, dtype=torch.float32, device=ext_c.device
        )
        with torch.cuda.device(ext_c.device):
            ops["static_bwd_table"][grid](
                ext_c,
                wc,
                lp_c,
                go,
                grad_ext_fp32,
                grad_w_fp32,
                seq_len,
                batch,
                channels,
                ctx.inv_scale,
                WIDTH=width,
                NEED_W_GRAD=need_w_grad,
                BLOCK_C=block_c,
                num_warps=4,
            )
        grad_x = _cp_reduce_sconv_grad_fp32(
            grad_ext_fp32,
            local_rows=seq_len,
            plan=ctx.halo,
            out_dtype=ext_c.dtype,
        )
        grad_w = grad_w_fp32.to(wc.dtype) if need_w_grad else None
        return grad_x, grad_w, None, None


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        static_weight: Tensor,
        dynamic_weight: Tensor,
        lag_or_pos: Tensor,
        halo: PrefixTreeSconvPlan | None,
    ) -> Tensor:
        ops = _ensure_sconv_kernels()
        triton = ops["triton"]
        xc = x.contiguous()
        ext_c = xc if halo is None else _cp_extend_no_grad(xc, halo).contiguous()
        sw_c = static_weight.contiguous()
        dw_c = dynamic_weight.contiguous()
        lp_c = lag_or_pos.contiguous()
        seq_len, batch, channels = (int(d) for d in xc.shape)
        width = int(sw_c.shape[0])
        heads = int(dw_c.shape[-2])
        head_dim = channels // heads
        inv_scale = (2 * width + 1) ** -0.5
        block_d = max(16, int(triton.next_power_of_2(head_dim)))

        out = torch.empty_like(xc)
        grid = (seq_len * batch, heads)
        with torch.cuda.device(xc.device):
            ops["dynamic_fwd"][grid](
                xc,
                ext_c,
                sw_c,
                dw_c,
                lp_c,
                out,
                seq_len,
                batch,
                heads,
                head_dim,
                inv_scale,
                WIDTH=width,
                HAS_LAG_TABLE=halo is not None,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(ext_c, sw_c, dw_c, lp_c)
        ctx.seq_len = seq_len
        ctx.halo = halo
        ctx.width = width
        ctx.heads = heads
        ctx.head_dim = head_dim
        ctx.inv_scale = inv_scale
        ctx.block_d = block_d
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        ext_c, sw_c, dw_c, lp_c = ctx.saved_tensors
        ops = _ensure_sconv_kernels()
        go = grad_out.contiguous()
        seq_len = int(ctx.seq_len)
        batch, channels = int(ext_c.shape[1]), int(ext_c.shape[2])
        need_static_grad = bool(ctx.needs_input_grad[1])
        grad_static_fp32 = (
            torch.zeros(sw_c.shape, dtype=torch.float32, device=ext_c.device)
            if need_static_grad
            else ext_c
        )
        grad_dyn = torch.empty_like(dw_c)
        grid = (seq_len * batch, ctx.heads)

        if ctx.halo is None:
            grad_x = torch.empty(
                (seq_len, batch, channels), dtype=ext_c.dtype, device=ext_c.device
            )
            with torch.cuda.device(ext_c.device):
                ops["dynamic_bwd_simple"][grid](
                    ext_c,
                    sw_c,
                    dw_c,
                    lp_c,
                    go,
                    grad_x,
                    grad_static_fp32,
                    grad_dyn,
                    seq_len,
                    batch,
                    ctx.heads,
                    ctx.head_dim,
                    ctx.inv_scale,
                    WIDTH=ctx.width,
                    NEED_STATIC_GRAD=need_static_grad,
                    BLOCK_D=ctx.block_d,
                    num_warps=4,
                )
            grad_static = grad_static_fp32.to(sw_c.dtype) if need_static_grad else None
            return grad_x, grad_static, grad_dyn, None, None

        grad_ext_fp32 = torch.zeros(
            ext_c.shape, dtype=torch.float32, device=ext_c.device
        )
        with torch.cuda.device(ext_c.device):
            ops["dynamic_bwd_table"][grid](
                ext_c,
                sw_c,
                dw_c,
                lp_c,
                go,
                grad_ext_fp32,
                grad_static_fp32,
                grad_dyn,
                seq_len,
                batch,
                ctx.heads,
                ctx.head_dim,
                ctx.inv_scale,
                WIDTH=ctx.width,
                NEED_STATIC_GRAD=need_static_grad,
                BLOCK_D=ctx.block_d,
                num_warps=4,
            )
        grad_x = _cp_reduce_sconv_grad_fp32(
            grad_ext_fp32,
            local_rows=seq_len,
            plan=ctx.halo,
            out_dtype=ext_c.dtype,
        )
        grad_static = grad_static_fp32.to(sw_c.dtype) if need_static_grad else None
        return grad_x, grad_static, grad_dyn, None, None


# ---------------------------------------------------------------------------
# Public API (exact signatures preserved for attention.py / layer.py / tests)
# ---------------------------------------------------------------------------


def attn_res_mix(
    sources: Sequence[Tensor],
    queries: Tensor,
    *,
    normalize_values: bool = True,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    """Mix completed blocks + current partial block with FP32 Block Attention Residuals.

    Args:
        sources: Sequence of ``N`` tensors of identical shape ``[..., H]``.
        queries: ``[H]`` or ``[Q, H]`` FP32 pseudo-queries.
        normalize_values: Multiply values by ``inv_rms`` before weighted sum.

    Returns:
        FP32 tensor of shape ``[Q, ..., H]``.
    """
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    if queries.ndim != 2:
        raise ValueError(
            f"AttnRes queries must be [H] or [Q, H], got {tuple(queries.shape)}"
        )
    src_list = list(sources)
    if not src_list:
        raise ValueError("AttnRes sources must be non-empty")
    hidden_size = int(src_list[0].shape[-1])
    if int(queries.shape[-1]) != hidden_size:
        raise ValueError(
            f"AttnRes query width {queries.shape[-1]} != hidden_size {hidden_size}"
        )
    if (
        inkling2_fused_ops_enabled()
        and src_list[0].is_cuda
        and src_list[0].numel() > 0
        and len(src_list) <= _MAX_ATTN_RES_SOURCES
        and int(queries.shape[0]) <= _MAX_ATTN_RES_QUERIES
        and all(s.is_cuda and s.shape == src_list[0].shape for s in src_list)
    ):
        return cast(
            Tensor,
            _FusedAttnResMix.apply(queries, normalize_values, eps, *src_list),
        )
    return _attn_res_mix_reference(
        src_list, queries, normalize_values=normalize_values, eps=eps
    )


def message_gate(
    hidden_states: Tensor,
    message: Tensor,
    down_weight: Tensor,
    forget_weight: Tensor,
    gain_weight: Tensor,
    *,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    if (
        inkling2_fused_ops_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.numel() > 0
    ):
        hc = hidden_states.contiguous()
        mc = message.contiguous()
        gate_in = cast(
            Tensor,
            _FusedPairRmsNormCat.apply(hc, mc, down_weight.dtype, eps),
        )
        g_hidden = F.linear(gate_in, down_weight).float()
        fg_w = torch.cat((forget_weight, gain_weight), dim=0).float()
        fg_logits = F.linear(g_hidden, fg_w)
        return cast(
            Tensor,
            _FusedMessageGateBlend.apply(hc, mc, fg_logits),
        )
    return _message_gate_reference(
        hidden_states,
        message,
        down_weight,
        forget_weight,
        gain_weight,
        eps=eps,
    )


def batched_message_gate(
    hidden_streams: Tensor,
    message_streams: Tensor,
    down_weights_t: Tensor,
    fg_weights_t_fp32: Tensor,
    *,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    """Apply K parallel message gates in 2 batched GEMMs + 2 fused Triton kernels.

    Args:
        hidden_streams: ``[K, ..., H]``
        message_streams: ``[K, ..., H]``
        down_weights_t: ``[K, 2 * H, R]`` (BF16/compute dtype)
        fg_weights_t_fp32: ``[K, R, 2 * H]`` (FP32, concat of ``[forget^T, gain^T]``)

    Returns:
        FP32 tensor of shape ``[K, ..., H]``.
    """
    if hidden_streams.numel() == 0:
        return hidden_streams.new_empty(hidden_streams.shape, dtype=torch.float32)

    k_streams = int(hidden_streams.shape[0])
    leading = hidden_streams.shape[1:-1]
    hidden_size = int(hidden_streams.shape[-1])
    m_rows = hidden_streams.numel() // (k_streams * hidden_size)

    if (
        inkling2_fused_ops_enabled()
        and hidden_streams.is_cuda
        and message_streams.is_cuda
    ):
        hc = hidden_streams.contiguous()
        mc = message_streams.contiguous()
        gate_in = cast(
            Tensor,
            _FusedPairRmsNormCat.apply(hc, mc, down_weights_t.dtype, eps),
        )
        g_hidden = torch.bmm(
            gate_in.reshape(k_streams, m_rows, 2 * hidden_size),
            down_weights_t,
        ).float()
        fg_logits = torch.bmm(g_hidden, fg_weights_t_fp32).reshape(
            k_streams, *leading, 2 * hidden_size
        )
        return cast(
            Tensor,
            _FusedMessageGateBlend.apply(hc, mc, fg_logits),
        )

    hf = hidden_streams.float()
    mf = message_streams.float()
    gate_in = torch.cat(
        (unweighted_rms_norm(hf, eps=eps), unweighted_rms_norm(mf, eps=eps)),
        dim=-1,
    ).to(down_weights_t.dtype)
    g_hidden = torch.bmm(
        gate_in.reshape(k_streams, m_rows, 2 * hidden_size),
        down_weights_t,
    ).float()
    fg_logits = torch.bmm(g_hidden, fg_weights_t_fp32).reshape(
        k_streams, *leading, 2 * hidden_size
    )
    forget_gate = torch.tanh(fg_logits[..., :hidden_size])
    gain_gate = torch.tanh(fg_logits[..., hidden_size:])
    return (1.0 - forget_gate) * hf + gain_gate * mf


def l2_clip(
    x: Tensor,
    threshold: float,
    *,
    scale: Tensor | None = None,
    output_scale: Tensor | None = None,
) -> Tensor:
    dim = int(x.shape[-1])
    can_fuse = (
        inkling2_fused_ops_enabled()
        and x.is_cuda
        and x.numel() > 0
        and dim <= 1024
        and (
            scale is None
            or (
                scale.is_cuda
                and scale.ndim == 2
                and x.ndim >= 2
                and int(scale.shape[0]) == int(x.shape[-2])
                and int(scale.shape[1]) == dim
            )
        )
        and (
            output_scale is None
            or (
                output_scale.is_cuda
                and x.ndim >= 2
                and tuple(output_scale.shape) == tuple(x.shape[:-2])
            )
        )
    )
    if can_fuse:
        return cast(Tensor, _FusedL2Clip.apply(x, threshold, scale, output_scale))
    return _l2_clip_reference(x, threshold, scale=scale, output_scale=output_scale)


def length_scaling_tau(
    positions: Tensor,
    n_floor: float = 8192.0,
    alpha: float = 0.1,
) -> Tensor:
    return 1.0 + alpha * torch.log(
        torch.clamp((positions.float() + 1.0) / float(n_floor), min=1.0)
    )


def situ_and_mul(
    inputs: Tensor,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> Tensor:
    if (
        inkling2_fused_ops_enabled()
        and inputs.is_cuda
        and inputs.numel() > 0
        and int(inputs.shape[-1]) % 2 == 0
    ):
        return cast(
            Tensor,
            _FusedSituAndMul.apply(inputs, gate_softcap, up_softcap),
        )
    return _situ_and_mul_reference(
        inputs, gate_softcap=gate_softcap, up_softcap=up_softcap
    )


class ShortConvHalo(Protocol):
    """Supplies remote CP rows needed for tree-aware causal short convolution lags."""

    def extend(self, x: Tensor) -> Tensor:
        """Return ``cat([local_x, received_halo_rows], dim=0)``."""
        ...

    def shift(self, extended: Tensor, x: Tensor, lag: int) -> Tensor:
        """Return ``x`` shifted back by ``lag`` tree steps (zero before doc root)."""
        ...


class _CpRowExchange(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        send_indices: Tensor,
        send_splits: tuple[int, ...],
        recv_splits: tuple[int, ...],
        cp_group: Any,
    ) -> Tensor:
        ctx.send_indices = send_indices
        ctx.send_splits = list(send_splits)
        ctx.recv_splits = list(recv_splits)
        ctx.cp_group = cp_group
        ctx.local_rows = int(x.shape[0])

        trailing = tuple(int(d) for d in x.shape[1:])
        total_recv = sum(ctx.recv_splits)
        send_buf = (
            x.index_select(0, send_indices).contiguous()
            if send_indices.numel() > 0
            else x.new_empty((0, *trailing))
        )
        recv_buf = x.new_empty((total_recv, *trailing))
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=ctx.recv_splits,
            input_split_sizes=ctx.send_splits,
            group=cp_group,
        )
        return recv_buf

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_recv,) = grad_outputs
        trailing = tuple(int(d) for d in grad_recv.shape[1:])
        total_send = sum(ctx.send_splits)
        grad_send = grad_recv.new_empty((total_send, *trailing))
        torch.distributed.all_to_all_single(
            grad_send,
            grad_recv.contiguous(),
            output_split_sizes=ctx.send_splits,
            input_split_sizes=ctx.recv_splits,
            group=ctx.cp_group,
        )
        grad_x = grad_recv.new_zeros((ctx.local_rows, *trailing))
        if ctx.send_indices.numel() > 0:
            grad_x.index_add_(0, ctx.send_indices, grad_send)
        return grad_x, None, None, None, None


def cp_exchange_rows(
    x: Tensor,
    *,
    send_indices: Tensor,
    send_splits: tuple[int, ...],
    recv_splits: tuple[int, ...],
    cp_group: Any,
) -> Tensor:
    return _CpRowExchange.apply(x, send_indices, send_splits, recv_splits, cp_group)


@dataclass(frozen=True)
class PrefixTreeSconvPlan:
    """Precomputed lag-index table for exact prefix-tree (and optional CP) short conv.

    ``lag_sources`` has shape ``[W, S_local, B]`` (int64) where ``lag_sources[lag, t, b]``
    is the row index into ``extended`` (``local`` when ``cp_group is None``, or
    ``cat([local, received_halos], dim=0)`` when ``cp_group is not None``) for the
    ancestor ``lag`` steps back in token ``(t, b)``'s tree chain, or ``-1`` if before
    the document root.
    """

    lag_sources: Tensor
    cp_group: Any | None = None
    send_indices: Tensor | None = None
    send_splits: tuple[int, ...] = ()
    recv_splits: tuple[int, ...] = ()

    def extend(self, x: Tensor) -> Tensor:
        if self.cp_group is None or self.send_indices is None:
            return x
        halos = cp_exchange_rows(
            x,
            send_indices=self.send_indices,
            send_splits=self.send_splits,
            recv_splits=self.recv_splits,
            cp_group=self.cp_group,
        )
        return torch.cat((x, halos), dim=0)

    def shift(self, extended: Tensor, x: Tensor, lag: int) -> Tensor:
        if lag == 0:
            return x
        sources = self.lag_sources[lag]
        seq_len, batch = sources.shape
        if batch == 1:
            row_idx = sources[:, 0]
            shifted = extended.index_select(0, row_idx.clamp(min=0))
            mask = (row_idx >= 0).view(-1, *([1] * (shifted.ndim - 1)))
            return torch.where(mask, shifted, 0.0)
        clamped = sources.clamp(min=0)
        flat_idx = clamped.reshape(-1)
        batch_idx = (
            torch.arange(batch, device=extended.device)
            .unsqueeze(0)
            .expand(seq_len, batch)
            .reshape(-1)
        )
        shifted = extended[flat_idx, batch_idx].reshape(
            seq_len, batch, *extended.shape[2:]
        )
        mask = (sources >= 0).view(seq_len, batch, *([1] * (shifted.ndim - 2)))
        return torch.where(mask, shifted, 0.0)


def compute_prefix_tree_ancestors_and_depths(
    group_ids_row: Tensor,
    parent_ids_row: Tensor,
) -> tuple[list[int], list[int], list[int]]:
    """Compute per-token ``(immediate_parent_token, depth, root_group_id)`` for one packed row.

    Follows ART's canonical prefix-tree packing semantics:
      - Trailing padding tokens receive ``parent_tok = -1, depth = 0, root = -1``.
      - Within each contiguous segment sharing ``group_id == g``, the first token's
        immediate tree parent is the LAST token of its parent segment (if any),
        and subsequent tokens have parent ``t - 1``.
    """
    from art.megatron.prefix_tree import parse_prefix_tree_row

    g_cpu = group_ids_row.detach().to(device="cpu", dtype=torch.int64)
    p_cpu = parent_ids_row.detach().to(device="cpu", dtype=torch.int64)
    seq_len = int(g_cpu.numel())
    try:
        row = parse_prefix_tree_row(group_ids=g_cpu, parent_ids=p_cpu)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    parent_tok = [-1] * seq_len
    depths = [0] * seq_len
    roots = [-1] * seq_len
    last_tok_of_group: dict[int, int] = {}

    for seg in row.segments:
        if seg.ancestors:
            anc = last_tok_of_group[seg.ancestors[-1]]
            base_depth = depths[anc] + 1
            root_id = seg.ancestors[0]
        else:
            anc = -1
            base_depth = 0
            root_id = seg.group_id

        for offset, tok in enumerate(range(seg.start, seg.end)):
            parent_tok[tok] = anc if offset == 0 else tok - 1
            depths[tok] = base_depth + offset
            roots[tok] = root_id
        last_tok_of_group[seg.group_id] = seg.end - 1

    return parent_tok, depths, roots


def build_sconv_plan_from_parents(
    *,
    group_ids: Tensor,
    parent_toks_by_row: Sequence[Sequence[int]],
    width: int,
    device: torch.device,
) -> PrefixTreeSconvPlan:
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    lags = torch.full((width, seq_len, batch), -1, dtype=torch.int64)
    g_rows = group_ids.detach().cpu().tolist()
    for b in range(batch):
        g_row = g_rows[b]
        parent_tok = parent_toks_by_row[b]
        for t in range(seq_len):
            if int(g_row[t]) < 0:
                continue
            cur = t
            for lag in range(width):
                lags[lag, t, b] = cur
                cur = parent_tok[cur] if cur >= 0 else -1
                if cur < 0:
                    break
    return PrefixTreeSconvPlan(lag_sources=lags.to(device=device))


def build_prefix_tree_sconv_plan(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    width: int,
    device: torch.device,
) -> tuple[PrefixTreeSconvPlan, Tensor]:
    """Build CP=1 exact prefix-tree lag table ``[W, S, B]`` and logical depth ``[S, B]``."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"group_ids and parent_ids must be matching 2D [B, S], got {tuple(group_ids.shape)}"
        )
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    depths_out = torch.zeros((seq_len, batch), dtype=torch.int64)
    valid_group_ids = torch.full((batch, seq_len), -1, dtype=torch.int64)
    parent_toks_by_row: list[list[int]] = []
    for b in range(batch):
        parent_tok, depths, roots = compute_prefix_tree_ancestors_and_depths(
            group_ids[b], parent_ids[b]
        )
        parent_toks_by_row.append(parent_tok)
        depths_out[:, b] = torch.tensor(depths, dtype=torch.int64)
        valid_group_ids[b] = torch.tensor(roots, dtype=torch.int64)
    plan = build_sconv_plan_from_parents(
        group_ids=valid_group_ids,
        parent_toks_by_row=parent_toks_by_row,
        width=width,
        device=device,
    )
    return plan, depths_out.to(device=device)


def static_short_conv(
    x: Tensor,
    weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    """Inkling 2 static residual short convolution: ``(x + sum w * x_{t-lag}) / sqrt(W + 1)``.

    Args:
        x: ``[S, B, C]``.
        weight: ``[C, W]`` (checkpoint ``[C, 1, W]`` squeezed along dim 1).
        positions: ``[S, B]`` document offsets (used only when ``halo is None``).
        halo: Optional :class:`PrefixTreeSconvPlan` for prefix trees / CP.
    """
    channels, width = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != channels:
        raise ValueError(f"Short conv width {channels} != input width {x.shape[-1]}")
    if (
        inkling2_fused_ops_enabled()
        and x.is_cuda
        and weight.is_cuda
        and x.ndim == 3
        and x.numel() > 0
        and 1 <= width <= _MAX_SCONV_WIDTH
        and (halo is None or isinstance(halo, PrefixTreeSconvPlan))
    ):
        if halo is None:
            if positions.is_cuda and tuple(positions.shape) == (
                int(x.shape[0]),
                int(x.shape[1]),
            ):
                return cast(
                    Tensor,
                    _FusedStaticShortConv.apply(x, weight, positions, None),
                )
        elif (
            halo.lag_sources.is_cuda
            and int(halo.lag_sources.shape[0]) >= width
            and tuple(halo.lag_sources.shape[1:]) == (int(x.shape[0]), int(x.shape[1]))
        ):
            return cast(
                Tensor,
                _FusedStaticShortConv.apply(x, weight, halo.lag_sources, halo),
            )
    return _static_short_conv_reference(x, weight, positions, halo=halo)


def dynamic_short_conv(
    x: Tensor,
    static_weight: Tensor,
    dynamic_weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    """Inkling 2 full-layer K/V dynamic short conv: ``(x + sum (s + d) * x_{t-lag}) / sqrt(2W + 1)``.

    Args:
        x: ``[S, B, Hkv * D]``.
        static_weight: ``[W, Hkv * D]``.
        dynamic_weight: ``[S, B, Hkv, W]``.
        positions: ``[S, B]`` document offsets (used only when ``halo is None``).
        halo: Optional :class:`PrefixTreeSconvPlan` for prefix trees / CP.
    """
    width, channels = int(static_weight.shape[0]), int(static_weight.shape[1])
    heads = int(dynamic_weight.shape[-2])
    if (
        int(dynamic_weight.shape[-1]) != width
        or channels % heads != 0
        or int(x.shape[-1]) != channels
    ):
        raise ValueError(
            f"Inconsistent dynamic sconv shapes: x={tuple(x.shape)}, "
            f"static={tuple(static_weight.shape)}, dynamic={tuple(dynamic_weight.shape)}"
        )
    head_dim = channels // heads
    if (
        inkling2_fused_ops_enabled()
        and x.is_cuda
        and static_weight.is_cuda
        and dynamic_weight.is_cuda
        and x.ndim == 3
        and dynamic_weight.ndim == 4
        and tuple(dynamic_weight.shape[:2]) == (int(x.shape[0]), int(x.shape[1]))
        and x.numel() > 0
        and 1 <= width <= _MAX_SCONV_WIDTH
        and head_dim <= 512
        and (halo is None or isinstance(halo, PrefixTreeSconvPlan))
    ):
        if halo is None:
            if positions.is_cuda and tuple(positions.shape) == (
                int(x.shape[0]),
                int(x.shape[1]),
            ):
                return cast(
                    Tensor,
                    _FusedDynamicShortConv.apply(
                        x, static_weight, dynamic_weight, positions, None
                    ),
                )
        elif (
            halo.lag_sources.is_cuda
            and int(halo.lag_sources.shape[0]) >= width
            and tuple(halo.lag_sources.shape[1:]) == (int(x.shape[0]), int(x.shape[1]))
        ):
            return cast(
                Tensor,
                _FusedDynamicShortConv.apply(
                    x, static_weight, dynamic_weight, halo.lag_sources, halo
                ),
            )
    return _dynamic_short_conv_reference(
        x, static_weight, dynamic_weight, positions, halo=halo
    )


__all__ = [
    "ATTN_RES_EPS",
    "INKLING2_FUSED_OPS_ENV",
    "L2_CLIP_EPS",
    "PrefixTreeSconvPlan",
    "ShortConvHalo",
    "attn_res_mix",
    "batched_message_gate",
    "build_prefix_tree_sconv_plan",
    "build_sconv_plan_from_parents",
    "compute_prefix_tree_ancestors_and_depths",
    "cp_exchange_rows",
    "dynamic_short_conv",
    "inkling2_fused_ops_enabled",
    "l2_clip",
    "length_scaling_tau",
    "message_gate",
    "situ_and_mul",
    "static_short_conv",
    "unweighted_rms_norm",
]
