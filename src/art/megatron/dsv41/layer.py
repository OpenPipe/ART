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
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
from typing import Any, cast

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
    HostEngramTable,
)
from art.megatron.dsv41.mxfp4_experts import (
    DEFAULT_SWIGLU_LIMIT,
    FrozenMxfp4TEGroupedMLP,
    apply_swiglu_with_limit,
)
from art.megatron.dsv41.spec import Dsv41Config

DSV41_MHC_OFFLOAD_LAYERS_ENV = "ART_DSV41_MHC_OFFLOAD_LAYERS"
DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_COMPACT_HBM = 24  # 8xH200 (<= 160 GiB)
DEFAULT_DSV41_MHC_OFFLOAD_LAYERS_HIGH_HBM = 12  # 4xB300 (> 160 GiB)
_COMPACT_HBM_BYTES_THRESHOLD = 160 * (1024**3)
_SHORT_MICROBATCH_MIN_BYTES = 64 * (1024**2)  # 64 MiB (~1600 tokens per rank)
_AUTO_MIN_NUM_LAYERS = 16
_OFF_VALUES = frozenset({"0", "false", "no", "off", "none"})
_AUTO_VALUES = frozenset({"", "auto"})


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
        dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * (xf * rstd)).to(dtype)


_MHC_TOKEN_CHUNK: int = 4096


class _HcMixProjFn(torch.autograd.Function):
    """Memory-efficient chunked FP32 RMS-normalized projection for `Dsv41HyperConnection.mixes`.

    Computes `raw = F.linear(flat, fn) * rsqrt(mean(flat^2) + norm_eps)` in exact FP32
    over chunks of `_MHC_TOKEN_CHUNK` tokens so `S_local = 32,768` never materializes
    multiple 2.5 GiB FP32 copies of `x [B, S, 4, 5120]` during recompute backward.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        fn: Tensor,
        norm_eps: float,
    ) -> Tensor:
        leading = x.shape[:-2]
        hc, dim = x.shape[-2], x.shape[-1]
        in_dim = hc * dim
        x_2d = x.reshape(-1, in_dim)
        n_tok = x_2d.shape[0]
        fn_f = fn.float()
        out_dim = fn_f.shape[0]
        raw = torch.empty((n_tok, out_dim), dtype=torch.float32, device=x.device)
        rsqrt_all = torch.empty((n_tok, 1), dtype=torch.float32, device=x.device)
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            xf = x_2d[i0:i1].float()
            r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
            rsqrt_all[i0:i1] = r
            raw[i0:i1] = F.linear(xf, fn_f) * r
        ctx.save_for_backward(x, fn, rsqrt_all)
        ctx.norm_eps = norm_eps
        return raw.view(*leading, out_dim)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None]:
        grad_raw: Tensor = grad_outputs[0]
        x, fn, rsqrt_all = ctx.saved_tensors
        hc, dim = x.shape[-2], x.shape[-1]
        in_dim = hc * dim
        x_2d = x.reshape(-1, in_dim)
        n_tok = x_2d.shape[0]
        fn_f = fn.float()
        g_2d = grad_raw.reshape(n_tok, fn_f.shape[0]).float()

        dx_2d = torch.empty_like(x_2d) if ctx.needs_input_grad[0] else None
        dfn = torch.zeros_like(fn_f) if ctx.needs_input_grad[1] else None
        inv_d = 1.0 / float(in_dim)
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            xf = x_2d[i0:i1].float()
            r = rsqrt_all[i0:i1]
            gc = g_2d[i0:i1]
            gc_r = gc * r
            if dfn is not None:
                dfn.addmm_(gc_r.t(), xf)
            if dx_2d is not None:
                # y = (xf @ fn^T) * r, r = (mean(xf^2) + eps)^(-1/2)
                # dL/dxf = (gc * r) @ fn - (sum(gc * y, dim=-1, keepdim=True) * r^2 / in_dim) * xf
                y_no_r = F.linear(xf, fn_f)
                dot = (gc * y_no_r).sum(dim=-1, keepdim=True)
                dxf = torch.matmul(gc_r, fn_f) - (dot * (r * r * r) * inv_d) * xf
                dx_2d[i0:i1] = dxf.to(x.dtype)

        dx = dx_2d.view_as(x) if dx_2d is not None else None
        dfn_out = dfn.to(fn.dtype) if dfn is not None else None
        return dx, dfn_out, None


class _HcPreFn(torch.autograd.Function):
    """Chunked FP32 `hc_pre`: collapse `[..., hc, D]` -> `[..., D]` without saving FP32 `x`."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, pre_mix: Tensor) -> Tensor:  # type: ignore[override]
        leading = x.shape[:-2]
        hc, dim = x.shape[-2], x.shape[-1]
        x_3d = x.reshape(-1, hc, dim)
        p_2d = pre_mix.reshape(-1, hc)
        n_tok = x_3d.shape[0]
        out = torch.empty((n_tok, dim), dtype=x.dtype, device=x.device)
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            out[i0:i1] = (
                (p_2d[i0:i1].float().unsqueeze(-1) * x_3d[i0:i1].float())
                .sum(dim=-2)
                .to(x.dtype)
            )
        ctx.save_for_backward(x, pre_mix)
        return out.view(*leading, dim)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, Tensor | None]:
        grad_out: Tensor = grad_outputs[0]
        x, pre_mix = ctx.saved_tensors
        hc, dim = x.shape[-2], x.shape[-1]
        x_3d = x.reshape(-1, hc, dim)
        p_2d = pre_mix.reshape(-1, hc)
        g_2d = grad_out.reshape(-1, dim)
        n_tok = x_3d.shape[0]
        dx = torch.empty_like(x_3d) if ctx.needs_input_grad[0] else None
        dpre = (
            torch.empty_like(p_2d, dtype=torch.float32)
            if ctx.needs_input_grad[1]
            else None
        )
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            gf = g_2d[i0:i1].float()
            if dx is not None:
                dx[i0:i1] = (p_2d[i0:i1].float().unsqueeze(-1) * gf.unsqueeze(-2)).to(
                    x.dtype
                )
            if dpre is not None:
                dpre[i0:i1] = (x_3d[i0:i1].float() * gf.unsqueeze(-2)).sum(dim=-1)
        return (
            dx.view_as(x) if dx is not None else None,
            dpre.view_as(pre_mix).to(pre_mix.dtype) if dpre is not None else None,
        )


class _HcPostFn(torch.autograd.Function):
    """Chunked FP32 `hc_post`: mix `sublayer_out` + `residual` without saving 15 GiB FP32 tensors."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        sublayer_out: Tensor,
        residual: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:
        leading = residual.shape[:-2]
        hc, dim = residual.shape[-2], residual.shape[-1]
        sub_2d = sublayer_out.reshape(-1, dim)
        res_3d = residual.reshape(-1, hc, dim)
        post_2d = post.reshape(-1, hc)
        comb_3d = comb.reshape(-1, hc, hc)
        n_tok = res_3d.shape[0]
        out = torch.empty_like(res_3d)
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            yc = post_2d[i0:i1].float().unsqueeze(-1) * sub_2d[i0:i1].float().unsqueeze(
                -2
            ) + torch.matmul(
                comb_3d[i0:i1].float().transpose(-1, -2),
                res_3d[i0:i1].float(),
            )
            out[i0:i1] = yc.to(sublayer_out.dtype)
        ctx.save_for_backward(sublayer_out, residual, post, comb)
        return out.view(*leading, hc, dim)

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

        dsub = torch.empty_like(sub_2d) if ctx.needs_input_grad[0] else None
        dres = torch.empty_like(res_3d) if ctx.needs_input_grad[1] else None
        dpost = (
            torch.empty_like(post_2d, dtype=torch.float32)
            if ctx.needs_input_grad[2]
            else None
        )
        dcomb = (
            torch.empty_like(comb_3d, dtype=torch.float32)
            if ctx.needs_input_grad[3]
            else None
        )
        for i0 in range(0, n_tok, _MHC_TOKEN_CHUNK):
            i1 = min(i0 + _MHC_TOKEN_CHUNK, n_tok)
            gf = g_3d[i0:i1].float()
            if dsub is not None:
                dsub[i0:i1] = (
                    (gf * post_2d[i0:i1].float().unsqueeze(-1))
                    .sum(dim=-2)
                    .to(sublayer_out.dtype)
                )
            if dres is not None:
                dres[i0:i1] = torch.matmul(comb_3d[i0:i1].float(), gf).to(
                    residual.dtype
                )
            if dpost is not None:
                dpost[i0:i1] = (gf * sub_2d[i0:i1].float().unsqueeze(-2)).sum(dim=-1)
            if dcomb is not None:
                # y = comb^T @ res => dL/d(comb^T) = gf @ res^T => dL/d(comb) = res @ gf^T
                dcomb[i0:i1] = torch.matmul(res_3d[i0:i1].float(), gf.transpose(-1, -2))
        return (
            dsub.view_as(sublayer_out) if dsub is not None else None,
            dres.view_as(residual) if dres is not None else None,
            dpost.view_as(post).to(post.dtype) if dpost is not None else None,
            dcomb.view_as(comb).to(comb.dtype) if dcomb is not None else None,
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
        return cast(Tensor, _HcPostFn.apply(sublayer_out, residual, post, comb))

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
    ) -> Tensor:
        import torch.distributed as dist

        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        out_rows = sum(output_split_sizes)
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
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, None, None, None]:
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
        return grad_in, None, None, None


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

            returned_out = cast(
                Tensor,
                _AllToAllSingleFn.apply(
                    recv_out, send_splits, recv_splits, self.ep_group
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
        x = hidden_states
        # Optional Engram injection BEFORE attention mHC (layers 1, 14).
        if self.engram is not None and self.layer_id in shared_ctx.engram_hashes:
            x = self.engram(
                x,
                shared_ctx.engram_hashes[self.layer_id],
                token_mask=shared_ctx.engram_mask,
                prefetch_manager=shared_ctx.prefetch_manager,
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

        # Single-Pass mHC FFN sublayer (uses attn_pre computed above).
        ffn_pre, ffn_post, ffn_comb = self.hc_ffn.mixes(x)
        ffn_in = Dsv41HyperConnection.hc_pre(x, attn_pre)
        ep_tokens_sharded = (
            shared_ctx.cp_info is not None and shared_ctx.cp_info.cp_size > 1
        )
        ffn_out = self.mlp(self.ffn_norm(ffn_in), ep_tokens_sharded=ep_tokens_sharded)
        x = Dsv41HyperConnection.hc_post(ffn_out, x, ffn_post, ffn_comb)

        return x, ffn_pre, compress_kv_out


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
) -> tuple[Tensor, Tensor]:
    """Run the 40-layer DSV4.1 decoder stack with explicit `(x, pre_mix, compress_kv)` carrier.

    Args:
      layers: sequence of `Dsv41TransformerLayer`s (`0..L-1`).
      hidden_states: `[B, S, D]` token embeddings (expanded to `[B, S, 4, D]` here).
      shared_ctx: per-forward detached non-differentiable context.
      recompute: when True, applies `full/uniform/1` activation checkpointing per layer
        carrying `(x, pre_mix, compress_kv)` explicitly across checkpoint boundaries
        so Layers `21..39` backprop exact gradients through Layer `20`'s `compress_kv`
        into Layers `0..19` encoder adapters!
      offload_controller: optional `Dsv41MhcOffloadController` for pinned-host offload
        of the earliest `K` four-stream boundary inputs.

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

    # Build quick lookup of next-layer Engram modules for 1-layer-ahead async prefetch.
    engram_by_layer = {
        layer.layer_id: layer.engram
        for layer in layers
        if layer.engram is not None and layer.engram.host_table is not None
    }

    def _maybe_prefetch_next_engram(cur_layer_id: int) -> None:
        pm = shared_ctx.prefetch_manager
        if pm is None:
            return
        nxt = cur_layer_id + 1
        eng = engram_by_layer.get(nxt)
        if (
            eng is not None
            and eng.host_table is not None
            and nxt in shared_ctx.engram_hashes
        ):
            pm.prefetch(nxt, eng.host_table, shared_ctx.engram_hashes[nxt], x.device)

    if not recompute:
        for layer in layers:
            _maybe_prefetch_next_engram(layer.layer_id)
            x, pre_mix, compress_kv = layer.forward_bsh(
                x, pre_mix, compress_kv, shared_ctx
            )
        return x, pre_mix

    hidden_bytes = x.numel() * x.element_size()
    if offload_controller is not None:
        scope_cm = offload_controller.checkpointed_forward_scope(
            is_cuda=x.is_cuda, hidden_bytes=hidden_bytes
        )
    else:
        from contextlib import nullcontext

        scope_cm = nullcontext(None)

    with scope_cm as session:
        for idx, layer in enumerate(layers):
            _maybe_prefetch_next_engram(layer.layer_id)
            if session is not None:
                session.register_boundary(idx, x)

            def _make_step(
                _layer: Dsv41TransformerLayer,
            ) -> Any:
                def _step(
                    _x: Tensor, _pre: Tensor, _ckv: Tensor
                ) -> tuple[Tensor, Tensor, Tensor]:
                    return _layer.forward_bsh(_x, _pre, _ckv, shared_ctx)

                return _step

            try:
                x, pre_mix, compress_kv = cast(
                    tuple[Tensor, Tensor, Tensor],
                    torch_checkpoint(
                        _make_step(layer),
                        x,
                        pre_mix,
                        compress_kv,
                        use_reentrant=False,
                    ),
                )
            finally:
                if session is not None:
                    session.clear_boundary()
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
    "DSV41_MHC_OFFLOAD_LAYERS_ENV",
    "Dsv41FinalNorm",
    "Dsv41HyperConnection",
    "Dsv41MhcOffloadController",
    "Dsv41MhcOffloadStats",
    "Dsv41MoELayer",
    "Dsv41Model",
    "Dsv41RMSNorm",
    "Dsv41Router",
    "Dsv41SharedExpertMLP",
    "Dsv41TransformerLayer",
    "dsv41_decoder_forward",
    "parse_dsv41_mhc_offload_layers",
]
