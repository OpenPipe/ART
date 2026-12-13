from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


class _DynamicL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, eps: float) -> Tensor:
        from fla.modules.l2norm import l2norm_fwd_kernel, l2norm_fwd_kernel1
        import triton

        shape = x.shape
        x = x.view(-1, shape[-1])
        rows, width = x.shape
        block_width = triton.next_power_of_2(width)
        y = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        if width <= 512:
            l2norm_fwd_kernel[lambda meta: (triton.cdiv(rows, meta["BT"]),)](
                x=x,
                y=y,
                rstd=rstd,
                eps=eps,
                T=rows,
                D=width,
                BD=block_width,
                # NB is only an FLA autotune key; a fixed value keeps dynamic
                # token counts from compiling a new configuration set.
                NB=1,
            )
        else:
            l2norm_fwd_kernel1[(rows,)](
                x=x, y=y, rstd=rstd, eps=eps, D=width, BD=block_width
            )
        ctx.eps = eps
        ctx.input_shape = shape
        ctx.save_for_backward(y, rstd)
        return y.view(shape)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        from fla.modules.l2norm import l2norm_bwd_kernel, l2norm_bwd_kernel1
        import triton

        (dy,) = grad_outputs
        y, rstd = ctx.saved_tensors
        y = y.view(-1, ctx.input_shape[-1])
        dy = dy.contiguous().view_as(y)
        rows, width = y.shape
        block_width = triton.next_power_of_2(width)
        dx = torch.empty_like(y)
        if width <= 512:
            l2norm_bwd_kernel[lambda meta: (triton.cdiv(rows, meta["BT"]),)](
                y=y,
                rstd=rstd,
                dy=dy,
                dx=dx,
                eps=ctx.eps,
                T=rows,
                D=width,
                BD=block_width,
                NB=1,
            )
        else:
            l2norm_bwd_kernel1[(rows,)](
                y=y,
                rstd=rstd,
                dy=dy,
                dx=dx,
                eps=ctx.eps,
                D=width,
                BD=block_width,
            )
        return dx.view(ctx.input_shape), None


def dynamic_l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return _DynamicL2Norm.apply(x, eps)


_FP32_L2NORM_KERNELS: dict[str, Any] | None = None
_TRITON_L2NORM_MAX_WIDTH = 2048
_TRITON_L2NORM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _select_l2norm_block_rows(block_width: int) -> int:
    if block_width <= 128:
        return 32
    if block_width <= 256:
        return 16
    if block_width <= 512:
        return 8
    return 1


def _get_fp32_l2norm_kernels() -> dict[str, Any]:
    global _FP32_L2NORM_KERNELS
    if _FP32_L2NORM_KERNELS is not None:
        return _FP32_L2NORM_KERNELS

    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["T"])
    def _l2norm_fp32_fwd_kernel(
        x_ptr,
        y_ptr,
        rstd_ptr,
        eps,
        T,
        D: tl.constexpr,
        BT: tl.constexpr,
        BD: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        o_d = tl.arange(0, BD)
        m_t = o_t < T
        m_d = o_d < D
        mask = m_t[:, None] & m_d[None, :]
        b_x = tl.load(x_ptr + o_t[:, None] * D + o_d[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        b_rstd = tl.rsqrt(tl.sum(b_x * b_x, axis=1) + eps)
        b_y = b_x * b_rstd[:, None]
        tl.store(y_ptr + o_t[:, None] * D + o_d[None, :], b_y, mask=mask)
        tl.store(rstd_ptr + o_t, b_rstd, mask=m_t)

    @triton.jit(do_not_specialize=["T"])
    def _l2norm_fp32_bwd_kernel(
        y_ptr,
        rstd_ptr,
        dy_ptr,
        dx_ptr,
        T,
        D: tl.constexpr,
        BT: tl.constexpr,
        BD: tl.constexpr,
    ):
        i_t = tl.program_id(0).to(tl.int64)
        o_t = i_t * BT + tl.arange(0, BT)
        o_d = tl.arange(0, BD)
        m_t = o_t < T
        m_d = o_d < D
        mask = m_t[:, None] & m_d[None, :]
        b_y = tl.load(y_ptr + o_t[:, None] * D + o_d[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        b_dy = tl.load(
            dy_ptr + o_t[:, None] * D + o_d[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        b_rstd = tl.load(rstd_ptr + o_t, mask=m_t, other=0.0).to(tl.float32)
        b_dot = tl.sum(b_dy * b_y, axis=1)
        b_dx = b_rstd[:, None] * (b_dy - b_y * b_dot[:, None])
        tl.store(
            dx_ptr + o_t[:, None] * D + o_d[None, :],
            b_dx.to(dx_ptr.dtype.element_ty),
            mask=mask,
        )

    _FP32_L2NORM_KERNELS = {
        "triton": triton,
        "fwd": _l2norm_fp32_fwd_kernel,
        "bwd": _l2norm_fp32_bwd_kernel,
    }
    return _FP32_L2NORM_KERNELS


class _DynamicL2NormFp32(torch.autograd.Function):
    """L2 normalization with FP32 reductions and outputs for GDN."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, eps: float) -> Tensor:
        ctx.input_dtype = x.dtype
        ctx.input_shape = x.shape
        if x.numel() == 0:
            ctx.used_triton = False
            empty_y = x.new_empty(x.shape, dtype=torch.float32)
            empty_r = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
            ctx.save_for_backward(empty_y, empty_r)
            return empty_y

        width = int(x.shape[-1])
        if (
            x.is_cuda
            and width <= _TRITON_L2NORM_MAX_WIDTH
            and x.dtype in _TRITON_L2NORM_DTYPES
        ):
            kernels = _get_fp32_l2norm_kernels()
            triton = kernels["triton"]
            x_flat = x.contiguous().view(-1, width)
            rows = int(x_flat.shape[0])
            block_width = triton.next_power_of_2(width)
            block_rows = _select_l2norm_block_rows(block_width)
            y_flat = torch.empty((rows, width), dtype=torch.float32, device=x.device)
            rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
            # Triton chooses the launch stream from the current CUDA device.
            with torch.cuda.device(x.device):
                kernels["fwd"][(triton.cdiv(rows, block_rows),)](
                    x_ptr=x_flat,
                    y_ptr=y_flat,
                    rstd_ptr=rstd,
                    eps=float(eps),
                    T=rows,
                    D=width,
                    BT=block_rows,
                    BD=block_width,
                    num_warps=4,
                )
            ctx.used_triton = True
            ctx.save_for_backward(y_flat, rstd)
            return y_flat.view(x.shape)

        ctx.used_triton = False
        x_f32 = x.to(torch.float32)
        rstd = torch.rsqrt((x_f32 * x_f32).sum(dim=-1, keepdim=True) + float(eps))
        y_f32 = x_f32 * rstd
        ctx.save_for_backward(y_f32, rstd)
        return y_f32

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        (dy,) = grad_outputs
        y_f32, rstd = ctx.saved_tensors
        if y_f32.numel() == 0:
            return dy.to(dtype=ctx.input_dtype), None
        if ctx.used_triton:
            kernels = _get_fp32_l2norm_kernels()
            triton = kernels["triton"]
            rows, width = int(y_f32.shape[0]), int(y_f32.shape[1])
            dy_flat = dy.contiguous().view(rows, width)
            block_width = triton.next_power_of_2(width)
            block_rows = _select_l2norm_block_rows(block_width)
            dx_flat = torch.empty(
                (rows, width), dtype=ctx.input_dtype, device=y_f32.device
            )
            with torch.cuda.device(y_f32.device):
                kernels["bwd"][(triton.cdiv(rows, block_rows),)](
                    y_ptr=y_f32,
                    rstd_ptr=rstd,
                    dy_ptr=dy_flat,
                    dx_ptr=dx_flat,
                    T=rows,
                    D=width,
                    BT=block_rows,
                    BD=block_width,
                    num_warps=4,
                )
            return dx_flat.view(ctx.input_shape), None

        dy_f32 = dy.to(torch.float32)
        dot = (dy_f32 * y_f32).sum(dim=-1, keepdim=True)
        dx_f32 = rstd * (dy_f32 - y_f32 * dot)
        return dx_f32.to(dtype=ctx.input_dtype), None


def dynamic_l2norm_fp32(x: Tensor, eps: float = 1e-6) -> Tensor:
    return _DynamicL2NormFp32.apply(x, eps)
