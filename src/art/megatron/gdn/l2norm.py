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


class _DynamicL2NormFp32(torch.autograd.Function):
    """Exact IEEE-754 FP32 L2-normalization preserving full mantissa for FP32 GDN."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, eps: float) -> Tensor:
        ctx.input_dtype = x.dtype
        if x.numel() == 0:
            empty_y = x.new_empty(x.shape, dtype=torch.float32)
            empty_r = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
            ctx.save_for_backward(empty_y, empty_r)
            return empty_y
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
        dy_f32 = dy.to(torch.float32)
        dot = (dy_f32 * y_f32).sum(dim=-1, keepdim=True)
        dx_f32 = rstd * (dy_f32 - y_f32 * dot)
        return dx_f32.to(dtype=ctx.input_dtype), None


def dynamic_l2norm_fp32(x: Tensor, eps: float = 1e-6) -> Tensor:
    return _DynamicL2NormFp32.apply(x, eps)
