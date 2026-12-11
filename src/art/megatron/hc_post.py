"""FP32 mHC `hc_post` shared by the multi-stream hyper-connection models.

`y[..., k, :] = post[..., k] * x[..., :] + sum_j comb[..., j, k] * residual[..., j, :]`
is computed in FP32 from BF16 `x`/`residual` and FP32 `post`/`comb`, then rounded to
the residual dtype once. This is the contract of the inference kernels the trainer
must match (vLLM `mhc_post_tilelang`, DeepSeek-V4.1 `inference/model.py`): rounding
`post`/`comb` to BF16 first, or rounding the product and the sum separately, adds up to
three BF16 roundings per sublayer that the sampler never makes.

The op runs over chunks of `MHC_POST_TOKEN_CHUNK` tokens and saves only its inputs,
so it never keeps FP32 copies of the `[tokens, hc, hidden]` streams for backward.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor

MHC_POST_TOKEN_CHUNK: int = 4096


class HcPostFn(torch.autograd.Function):
    """Chunked FP32 `hc_post`: mix `sublayer_out` + `residual` without saving 15 GiB FP32 tensors."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        sublayer_out: Tensor,
        residual: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:
        hc, dim = residual.shape[-2], residual.shape[-1]
        sub_2d = sublayer_out.reshape(-1, dim)
        res_3d = residual.reshape(-1, hc, dim)
        post_2d = post.reshape(-1, hc)
        comb_3d = comb.reshape(-1, hc, hc)
        n_tok = res_3d.shape[0]
        # Allocate directly in `residual.shape` (contiguous) and write through a
        # 3D view so the returned tensor is viewless (`out._base is None`). A view
        # return causes Megatron's `make_viewless_tensor` at the end of compiled
        # `Glm53Layer.forward` to invoke `MakeViewlessTensor.apply` (`out.data = inp.data`),
        # which crashes TorchInductor with `AssertionError: wrong number of dimensions1`.
        out = torch.empty(
            residual.shape, dtype=sublayer_out.dtype, device=residual.device
        )
        out_3d = out.view(-1, hc, dim)
        for i0 in range(0, n_tok, MHC_POST_TOKEN_CHUNK):
            i1 = min(i0 + MHC_POST_TOKEN_CHUNK, n_tok)
            yc = post_2d[i0:i1].float().unsqueeze(-1) * sub_2d[i0:i1].float().unsqueeze(
                -2
            ) + torch.matmul(
                comb_3d[i0:i1].float().transpose(-1, -2),
                res_3d[i0:i1].float(),
            )
            out_3d[i0:i1] = yc.to(sublayer_out.dtype)
        ctx.save_for_backward(sublayer_out, residual, post, comb)
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        grad_out: Tensor = grad_outputs[0]
        sublayer_out, residual, post, comb = ctx.saved_tensors
        hc, dim = residual.shape[-2], residual.shape[-1]
        sub_2d = sublayer_out.reshape(-1, dim)
        res_3d = residual.reshape(-1, hc, dim)
        post_2d = post.reshape(-1, hc)
        comb_3d = comb.reshape(-1, hc, hc)
        g_3d = grad_out.reshape(-1, hc, dim)
        n_tok = res_3d.shape[0]

        dsub = (
            torch.empty(
                sublayer_out.shape,
                dtype=sublayer_out.dtype,
                device=sublayer_out.device,
            )
            if ctx.needs_input_grad[0]
            else None
        )
        dres = (
            torch.empty(
                residual.shape,
                dtype=residual.dtype,
                device=residual.device,
            )
            if ctx.needs_input_grad[1]
            else None
        )
        dpost = (
            torch.empty(post.shape, dtype=torch.float32, device=post.device)
            if ctx.needs_input_grad[2]
            else None
        )
        dcomb = (
            torch.empty(comb.shape, dtype=torch.float32, device=comb.device)
            if ctx.needs_input_grad[3]
            else None
        )
        dsub_2d = dsub.view(-1, dim) if dsub is not None else None
        dres_3d = dres.view(-1, hc, dim) if dres is not None else None
        dpost_2d = dpost.view(-1, hc) if dpost is not None else None
        dcomb_3d = dcomb.view(-1, hc, hc) if dcomb is not None else None
        for i0 in range(0, n_tok, MHC_POST_TOKEN_CHUNK):
            i1 = min(i0 + MHC_POST_TOKEN_CHUNK, n_tok)
            gf = g_3d[i0:i1].float()
            if dsub_2d is not None:
                dsub_2d[i0:i1] = (
                    (gf * post_2d[i0:i1].float().unsqueeze(-1))
                    .sum(dim=-2)
                    .to(sublayer_out.dtype)
                )
            if dres_3d is not None:
                dres_3d[i0:i1] = torch.matmul(comb_3d[i0:i1].float(), gf).to(
                    residual.dtype
                )
            if dpost_2d is not None:
                dpost_2d[i0:i1] = (gf * sub_2d[i0:i1].float().unsqueeze(-2)).sum(dim=-1)
            if dcomb_3d is not None:
                # y = comb^T @ res => dL/d(comb^T) = gf @ res^T => dL/d(comb) = res @ gf^T
                dcomb_3d[i0:i1] = torch.matmul(
                    res_3d[i0:i1].float(), gf.transpose(-1, -2)
                )
        return (
            dsub,
            dres,
            dpost.to(post.dtype) if dpost is not None else None,
            dcomb.to(comb.dtype) if dcomb is not None else None,
        )


@torch.compiler.disable
def hc_post_fp32(
    sublayer_out: Tensor, residual: Tensor, post: Tensor, comb: Tensor
) -> Tensor:
    """Mix `sublayer_out [..., D]` into `residual [..., hc, D]` in FP32 -> `[..., hc, D]`.

    Decorated with `@torch.compiler.disable` because `HcPostFn.forward` chunks over
    dynamic `n_tok` (`SymInt`), which crashes TorchDynamo's `autograd_function_apply`
    tracer (`overwrite_tensor_vt_proxy`) when called from compiled layer forwards
    such as `Glm53Layer.forward`.
    """
    return cast(Tensor, HcPostFn.apply(sublayer_out, residual, post, comb))
