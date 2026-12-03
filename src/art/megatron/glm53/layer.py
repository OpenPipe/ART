"""GLM-5.3-Flash Transformer layer (mHC + hybrid KDA/MLA + Frozen-FP8 TEGroupedMLP).

Components:
  - `Glm53TransformerLayer`: wraps hybrid KDA / NoPE-MLA self-attention and Dense / MoE
    MLP with `hc_mult=4` Manifold-Constrained Hyper-Connections (`rms_norm_eps=1e-5`,
    `hc_eps=1e-6`, `hc_sinkhorn_iters=20`).
  - `Glm53FinalNorm`: unweighted mean stream collapse (`streams.mean(dim=-2)`) + RMSNorm.
  - `FrozenFp8GroupedLinear` / `FrozenFp8TEGroupedMLP` (`ART_GLM53_FP8_EXPERTS=1`):
    stores routed expert weights permanently frozen in native blockwise `[128, 128]`
    FP8 E4M3 + FP32 `scale_inv` buffers (35.4 GiB/GPU saved on EP=8, 70.9 GiB/GPU on EP=4)
    and materializes each layer's local experts on-the-fly into a single reused static BF16
    scratch buffer before TE CUTLASS BF16 grouped GEMM (forward + backward `dX` only).
"""

from __future__ import annotations

from copy import copy
import os
from typing import Any, Callable, cast

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_pg_size, make_viewless_tensor
import torch
from torch import Tensor
import torch.nn.functional as F

from art.megatron.glm53.fp8_experts import (
    StaticFp8ScratchPool,
    dequant_block128_fp8_3d,
)
from art.megatron.glm53.mhc import Glm5NextHyperConnection
from art.megatron.glm53.offload import notify_glm53_mhc_layer_enter

GLM53_FP8_EXPERTS_ENV = "ART_GLM53_FP8_EXPERTS"
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off", ""}
_MHC_PRE_CHUNK_TOKENS = 4096


def _mhc_pre_eager(
    hidden_streams: Tensor,
    fn: Tensor,
    base: Tensor,
    scale: Tensor,
    *,
    hc_mult: int,
    hidden_size: int,
    hc_rms_norm_eps: float,
    hc_eps: float,
    hc_sinkhorn_iters: int,
) -> tuple[Tensor, Tensor, Tensor]:
    dtype = hidden_streams.dtype
    leading = hidden_streams.shape[:-2]
    flat = hidden_streams.reshape(*leading, hc_mult * hidden_size).float()
    flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + hc_rms_norm_eps)
    pre_w, post_w, comb_w = F.linear(flat, fn.float()).split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_b, post_b, comb_b = base.float().split([hc_mult, hc_mult, hc_mult * hc_mult])
    pre_scale, post_scale, comb_scale = scale.float().unbind(0)

    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + hc_eps
    post = 2.0 * torch.sigmoid(post_w * post_scale + post_b)
    comb_logits = comb_w.view(*leading, hc_mult, hc_mult) * comb_scale + comb_b.view(
        hc_mult, hc_mult
    )
    comb = torch.softmax(comb_logits, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    layer_input = (pre.unsqueeze(-1) * hidden_streams).sum(dim=-2).to(dtype)
    return post, comb, layer_input


class _MhcPreChunked(torch.autograd.Function):
    """Token-chunked `_mhc_pre` avoiding multi-GiB FP32 autograd saves on long contexts."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_streams: Tensor,
        fn: Tensor,
        base: Tensor,
        scale: Tensor,
        hc_mult: int,
        hidden_size: int,
        hc_rms_norm_eps: float,
        hc_eps: float,
        hc_sinkhorn_iters: int,
        chunk_tokens: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        leading = hidden_streams.shape[:-2]
        hs_3d = hidden_streams.reshape(-1, hc_mult, hidden_size)
        total = int(hs_3d.shape[0])
        post_out = hidden_streams.new_empty((total, hc_mult), dtype=torch.float32)
        comb_out = hidden_streams.new_empty(
            (total, hc_mult, hc_mult), dtype=torch.float32
        )
        lin_out = hidden_streams.new_empty(
            (total, hidden_size), dtype=hidden_streams.dtype
        )
        for start in range(0, total, chunk_tokens):
            end = min(start + chunk_tokens, total)
            post_c, comb_c, lin_c = _mhc_pre_eager(
                hs_3d[start:end],
                fn,
                base,
                scale,
                hc_mult=hc_mult,
                hidden_size=hidden_size,
                hc_rms_norm_eps=hc_rms_norm_eps,
                hc_eps=hc_eps,
                hc_sinkhorn_iters=hc_sinkhorn_iters,
            )
            post_out[start:end] = post_c
            comb_out[start:end] = comb_c
            lin_out[start:end] = lin_c
        ctx.save_for_backward(hidden_streams, fn, base, scale)
        ctx.hc_mult = hc_mult
        ctx.hidden_size = hidden_size
        ctx.hc_rms_norm_eps = hc_rms_norm_eps
        ctx.hc_eps = hc_eps
        ctx.hc_sinkhorn_iters = hc_sinkhorn_iters
        ctx.chunk_tokens = chunk_tokens
        return (
            post_out.view(*leading, hc_mult),
            comb_out.view(*leading, hc_mult, hc_mult),
            lin_out.view(*leading, hidden_size),
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        grad_post, grad_comb, grad_lin = cast(
            tuple[Tensor | None, Tensor | None, Tensor | None], grad_outputs
        )
        hidden_streams, fn, base, scale = ctx.saved_tensors
        needs_hs, needs_fn, needs_base, needs_scale = ctx.needs_input_grad[:4]
        hc = int(ctx.hc_mult)
        hidden_size = int(ctx.hidden_size)
        chunk_tokens = int(ctx.chunk_tokens)

        hs_3d = hidden_streams.detach().reshape(-1, hc, hidden_size)
        total = int(hs_3d.shape[0])
        grad_hs_3d = torch.empty_like(hs_3d) if needs_hs else None
        grad_fn = torch.zeros_like(fn) if needs_fn else None
        grad_base = torch.zeros_like(base) if needs_base else None
        grad_scale = torch.zeros_like(scale) if needs_scale else None

        if total == 0 or not (needs_hs or needs_fn or needs_base or needs_scale):
            return (
                grad_hs_3d.reshape(hidden_streams.shape)
                if grad_hs_3d is not None
                else None,
                grad_fn,
                grad_base,
                grad_scale,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        gp_2d = grad_post.reshape(total, hc) if grad_post is not None else None
        gc_3d = grad_comb.reshape(total, hc, hc) if grad_comb is not None else None
        gl_2d = grad_lin.reshape(total, hidden_size) if grad_lin is not None else None

        for start in range(0, total, chunk_tokens):
            end = min(start + chunk_tokens, total)
            hs_c = hs_3d[start:end].detach().requires_grad_(needs_hs)
            fn_c = fn.detach().requires_grad_(needs_fn)
            base_c = base.detach().requires_grad_(needs_base)
            scale_c = scale.detach().requires_grad_(needs_scale)
            with torch.enable_grad():
                post_c, comb_c, lin_c = _mhc_pre_eager(
                    hs_c,
                    fn_c,
                    base_c,
                    scale_c,
                    hc_mult=hc,
                    hidden_size=hidden_size,
                    hc_rms_norm_eps=float(ctx.hc_rms_norm_eps),
                    hc_eps=float(ctx.hc_eps),
                    hc_sinkhorn_iters=int(ctx.hc_sinkhorn_iters),
                )
            outs: list[Tensor] = []
            g_outs: list[Tensor] = []
            if gp_2d is not None:
                outs.append(post_c)
                g_outs.append(gp_2d[start:end])
            if gc_3d is not None:
                outs.append(comb_c)
                g_outs.append(gc_3d[start:end])
            if gl_2d is not None:
                outs.append(lin_c)
                g_outs.append(gl_2d[start:end])
            if not outs:
                if grad_hs_3d is not None:
                    grad_hs_3d[start:end].zero_()
                continue
            inps: list[Tensor] = []
            inp_tags: list[str] = []
            if needs_hs:
                inps.append(hs_c)
                inp_tags.append("hs")
            if needs_fn:
                inps.append(fn_c)
                inp_tags.append("fn")
            if needs_base:
                inps.append(base_c)
                inp_tags.append("base")
            if needs_scale:
                inps.append(scale_c)
                inp_tags.append("scale")
            chunk_grads = torch.autograd.grad(outs, inps, g_outs, allow_unused=True)
            for tag, g in zip(inp_tags, chunk_grads, strict=True):
                if tag == "hs" and grad_hs_3d is not None:
                    if g is None:
                        grad_hs_3d[start:end].zero_()
                    else:
                        grad_hs_3d[start:end].copy_(g)
                elif tag == "fn" and grad_fn is not None and g is not None:
                    grad_fn.add_(g)
                elif tag == "base" and grad_base is not None and g is not None:
                    grad_base.add_(g)
                elif tag == "scale" and grad_scale is not None and g is not None:
                    grad_scale.add_(g)

        return (
            grad_hs_3d.reshape(hidden_streams.shape)
            if grad_hs_3d is not None
            else None,
            grad_fn,
            grad_base,
            grad_scale,
            None,
            None,
            None,
            None,
            None,
            None,
        )


# Process-wide static scratch pool reused across all 42 MoE layers (1.12 GiB EP=8 / 2.25 GiB EP=4).
_GLOBAL_FP8_SCRATCH_POOL = StaticFp8ScratchPool()


def glm53_fp8_experts_enabled() -> bool:
    """Return True when `ART_GLM53_FP8_EXPERTS` requests frozen FP8 routed experts."""
    raw = os.environ.get(GLM53_FP8_EXPERTS_ENV, "0").strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(f"{GLM53_FP8_EXPERTS_ENV} must be a boolean, got {raw!r}.")


def _first_tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _release_transient_moe_dispatcher_state(mlp: Any) -> None:
    """Release MCore `_HybridEPManager` transient tensor refs after combine.

    MCore `_HybridEPManager.combine` clears `handle` and `num_permuted_tokens`
    but leaves `token_probs` / `dispatched_probs` (which hold live autograd
    edges back to the layer's 4-stream mHC `hidden_states`) attached to the
    persistent manager object. Under full activation recompute across 42 MoE
    layers, leaving those refs alive pins 2x42 `[S, 1, 4, D]` tensors across
    backward (+88 GiB at 262K on CP=8, +176 GiB on CP=4).
    """
    dispatcher = getattr(mlp, "token_dispatcher", None)
    comm_manager = getattr(dispatcher, "_comm_manager", None)
    if comm_manager is None:
        return
    for attr in ("token_probs", "dispatched_probs", "routing_map", "tokens_per_expert"):
        if hasattr(comm_manager, attr):
            setattr(comm_manager, attr, None)


def _normalize_m_splits(
    tokens_per_expert: list[int] | Tensor, num_gemms: int
) -> list[int]:
    if isinstance(tokens_per_expert, Tensor):
        splits = [int(v) for v in tokens_per_expert.detach().cpu().tolist()]
    else:
        splits = [int(v) for v in tokens_per_expert]
    if len(splits) != num_gemms:
        raise ValueError(
            f"FrozenFp8GroupedLinear expected {num_gemms} expert splits, got {len(splits)}."
        )
    return splits


def _grouped_gemm_bf16(
    x: Tensor,
    w_bf16: Tensor,
    m_splits: list[int],
    *,
    trans_w: bool,
    grad: bool,
) -> Tensor:
    """Execute BF16 grouped GEMM via TE CUTLASS on CUDA (or PyTorch loop on CPU).

    - `trans_w=True` (forward): `out[e] = x[e] @ w[e].T` (`x[m_e, K]`, `w[N, K]` -> `out[m_e, N]`, TE layout `"TN"`)
    - `trans_w=False` (dgrad): `out[e] = x[e] @ w[e]` (`x[m_e, N]`, `w[N, K]` -> `out[m_e, K]`, TE layout `"NN"`)
    """
    num_gemms = int(w_bf16.shape[0])
    out_dim = int(w_bf16.shape[1] if trans_w else w_bf16.shape[2])
    total_rows = int(x.shape[0])
    if total_rows == 0 or not any(m_splits):
        return x.new_zeros((total_rows, out_dim))

    if not x.is_cuda:
        chunks = torch.split(x, m_splits, dim=0)
        parts = []
        for idx, chunk in enumerate(chunks):
            if chunk.shape[0] == 0:
                parts.append(chunk.new_empty((0, out_dim)))
            elif trans_w:
                parts.append(F.linear(chunk, w_bf16[idx]))
            else:
                parts.append(chunk @ w_bf16[idx])
        return torch.cat(parts, dim=0)

    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm

    x_contig = x.contiguous()
    out = torch.empty((total_rows, out_dim), device=x.device, dtype=x.dtype)
    w_list = list(w_bf16.unbind(0))
    x_list = list(torch.split(x_contig, m_splits, dim=0))
    out_list = list(torch.split(out, m_splits, dim=0))
    general_grouped_gemm(
        w_list,
        x_list,
        out_list,
        [None] * num_gemms,
        x.dtype,
        layout="TN" if trans_w else "NN",
        m_splits=m_splits,
        grad=grad,
        single_output=False,
    )
    return out


class _FrozenFp8GroupedGemm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight_fp8: Tensor,
        scale_inv: Tensor,
        m_splits: list[int],
        scratch_pool: StaticFp8ScratchPool,
    ) -> Tensor:
        out_features = int(weight_fp8.shape[1])
        if x.shape[0] == 0 or not any(m_splits):
            ctx.save_for_backward(weight_fp8, scale_inv)
            ctx.m_splits = m_splits
            ctx.scratch_pool = scratch_pool
            return x.new_zeros((x.shape[0], out_features))
        scratch = scratch_pool.get(
            (
                int(weight_fp8.shape[0]),
                int(weight_fp8.shape[1]),
                int(weight_fp8.shape[2]),
            ),
            device=weight_fp8.device,
        )
        w_bf16 = dequant_block128_fp8_3d(weight_fp8, scale_inv, out=scratch)
        out = _grouped_gemm_bf16(x, w_bf16, m_splits, trans_w=True, grad=False)
        ctx.save_for_backward(weight_fp8, scale_inv)
        ctx.m_splits = m_splits
        ctx.scratch_pool = scratch_pool
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        weight_fp8, scale_inv = ctx.saved_tensors
        in_features = int(weight_fp8.shape[2])
        if grad_out.shape[0] == 0 or not any(ctx.m_splits):
            return (
                grad_out.new_zeros((grad_out.shape[0], in_features)),
                None,
                None,
                None,
                None,
            )
        scratch = ctx.scratch_pool.get(
            (
                int(weight_fp8.shape[0]),
                int(weight_fp8.shape[1]),
                int(weight_fp8.shape[2]),
            ),
            device=weight_fp8.device,
        )
        w_bf16 = dequant_block128_fp8_3d(weight_fp8, scale_inv, out=scratch)
        grad_x = _grouped_gemm_bf16(
            grad_out.contiguous(), w_bf16, ctx.m_splits, trans_w=False, grad=True
        )
        return grad_x, None, None, None, None


class FrozenFp8GroupedLinear(torch.nn.Module):
    """Frozen blockwise-[128,128] FP8 E4M3 grouped linear backed by contiguous 3D storage.

    Registers per-expert buffer views `weight0..weight{E-1}` (`float8_e4m3fn`, `[M, N]`)
    and `scale_inv0..scale_inv{E-1}` (`float32`, `[M//128, N//128]`) aliased onto single
    contiguous `[E, M, N]` / `[E, M//128, N//128]` backing tensors for zero-copy Triton
    dequantization into `_GLOBAL_FP8_SCRATCH_POOL`.
    """

    def __init__(
        self,
        num_gemms: int,
        in_features: int,
        out_features: int,
        *,
        config: TransformerConfig,
        compute_dtype: torch.dtype | None = None,
        scratch_pool: StaticFp8ScratchPool | None = None,
        is_expert: bool = True,
        tp_group: Any | None = None,
        parallel_mode: str = "column",
    ) -> None:
        super().__init__()
        if in_features % 128 != 0 or out_features % 128 != 0:
            raise ValueError(
                f"FrozenFp8GroupedLinear requires dims divisible by 128, got "
                f"in_features={in_features}, out_features={out_features}."
            )
        self.config = config
        self.num_gemms = int(num_gemms)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.input_size = self.in_features
        self.output_size = self.out_features
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else torch.bfloat16
        )
        self.is_expert = bool(is_expert)
        self.tp_group = tp_group
        self.parallel_mode = parallel_mode
        self._scratch_pool = (
            scratch_pool if scratch_pool is not None else _GLOBAL_FP8_SCRATCH_POOL
        )

        # Allocate contiguous 3D backing storage; expose 2D per-expert views as buffers.
        self._weight_fp8 = torch.empty(
            (self.num_gemms, self.out_features, self.in_features),
            dtype=torch.float8_e4m3fn,
        )
        self._scale_inv = torch.ones(
            (self.num_gemms, self.out_features // 128, self.in_features // 128),
            dtype=torch.float32,
        )
        self._bind_per_expert_buffer_views()

    def _bind_per_expert_buffer_views(self) -> None:
        partition_dim = 0 if self.parallel_mode == "column" else 1
        for idx in range(self.num_gemms):
            w_view = self._weight_fp8[idx]
            s_view = self._scale_inv[idx]
            setattr(w_view, "is_expert", True)
            setattr(s_view, "is_expert", True)
            setattr(w_view, "partition_dim", partition_dim)
            setattr(s_view, "partition_dim", partition_dim)
            setattr(w_view, "_art_paired_scale_inv", s_view)
            self._buffers[f"weight{idx}"] = w_view
            self._buffers[f"scale_inv{idx}"] = s_view
            self._non_persistent_buffers_set.add(f"scale_inv{idx}")

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> "FrozenFp8GroupedLinear":
        # Preserve exact float8_e4m3fn and float32 storage across Float16Module.bfloat16()
        # without cloning 35-71 GiB of frozen expert tensors, while supporting meta->cuda
        # materialization (`to_empty`) and device moves cleanly.
        if recurse:
            for module in self.children():
                module._apply(fn)

        cur_device = self._weight_fp8.device
        probe = fn(torch.empty(0, dtype=torch.float32, device=cur_device))
        target_device = probe.device

        if cur_device.type == "meta" and target_device.type != "meta":
            self._weight_fp8 = torch.empty(
                self._weight_fp8.shape,
                dtype=torch.float8_e4m3fn,
                device=target_device,
            )
            self._scale_inv = torch.empty(
                self._scale_inv.shape,
                dtype=torch.float32,
                device=target_device,
            )
            self._bind_per_expert_buffer_views()
            return self

        if target_device != cur_device:
            self._weight_fp8 = self._weight_fp8.to(
                device=target_device, dtype=torch.float8_e4m3fn
            ).contiguous()
            self._scale_inv = self._scale_inv.to(
                device=target_device, dtype=torch.float32
            ).contiguous()
            self._bind_per_expert_buffer_views()
        return self

    def forward(self, x: Tensor, m_splits: list[int] | Tensor) -> tuple[Tensor, None]:
        splits = _normalize_m_splits(m_splits, self.num_gemms)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        out = _FrozenFp8GroupedGemm.apply(
            x,
            self._weight_fp8,
            self._scale_inv,
            splits,
            self._scratch_pool,
        )
        return cast(Tensor, out), None

    def backward_dw(self) -> None:
        return None


def _expert_tp_group(tp_group: Any | None, pg_collection: Any | None) -> Any | None:
    """Resolve the expert-TP group the way TE grouped linears do (`pg_collection.expt_tp`).

    `TEGroupedMLP` builds its fc1/fc2 with `pg_collection=` (never `tp_group=`), so
    ignoring it would silently build unsharded experts under expert tensor parallelism.
    """
    if tp_group is not None or pg_collection is None:
        return tp_group
    return pg_collection.expt_tp


class FrozenFp8ColumnParallelGroupedLinear(FrozenFp8GroupedLinear):
    """Column-parallel (`fc1`) frozen FP8 grouped linear matching TE constructor signature."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = get_pg_size(tp_group) if tp_group is not None else 1
        if output_size % etp_size != 0:
            raise ValueError(
                f"FrozenFp8ColumnParallelGroupedLinear output_size ({output_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            in_features=input_size,
            out_features=output_size // etp_size,
            config=config,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="column",
        )


class FrozenFp8RowParallelGroupedLinear(FrozenFp8GroupedLinear):
    """Row-parallel (`fc2`) frozen FP8 grouped linear matching TE constructor signature."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: TransformerConfig,
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = get_pg_size(tp_group) if tp_group is not None else 1
        if input_size % etp_size != 0:
            raise ValueError(
                f"FrozenFp8RowParallelGroupedLinear input_size ({input_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            in_features=input_size // etp_size,
            out_features=output_size,
            config=config,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="row",
        )


class FrozenFp8TEGroupedMLP(TEGroupedMLP):
    """`TEGroupedMLP` subclass storing routed experts in frozen blockwise FP8 + F32 scale."""

    def __init__(
        self,
        num_local_experts: int,
        config: TransformerConfig,
        submodules: Any,
        pg_collection: Any | None = None,
        name: str | None = None,
    ) -> None:
        fp8_submodules = copy(submodules)
        fp8_submodules.linear_fc1 = FrozenFp8ColumnParallelGroupedLinear
        fp8_submodules.linear_fc2 = FrozenFp8RowParallelGroupedLinear
        super().__init__(
            num_local_experts,
            config,
            fp8_submodules,
            pg_collection=pg_collection,
            name=name,
        )


class Glm53TransformerLayer(TransformerLayer):
    """GLM-5.3-Flash TransformerLayer with mHC (`hc_mult=4`) around hybrid KDA/MLA + MLP/MoE."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = cast(Any, self.config)
        self.hc_mult = int(getattr(cfg, "glm53_hc_mult", 4))
        self.hc_sinkhorn_iters = int(getattr(cfg, "glm53_hc_sinkhorn_iters", 20))
        self.hc_eps = float(getattr(cfg, "glm53_hc_eps", 1e-6))
        self.hc_rms_norm_eps = float(getattr(cfg, "layernorm_epsilon", 1e-5))

        hc_dim = self.hc_mult * int(self.config.hidden_size)
        mix = (2 + self.hc_mult) * self.hc_mult

        self.hc_attn_fn = torch.nn.Parameter(
            torch.empty(mix, hc_dim, dtype=torch.float32)
        )
        self.hc_attn_base = torch.nn.Parameter(torch.zeros(mix, dtype=torch.float32))
        self.hc_attn_scale = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.hc_ffn_fn = torch.nn.Parameter(
            torch.empty(mix, hc_dim, dtype=torch.float32)
        )
        self.hc_ffn_base = torch.nn.Parameter(torch.zeros(mix, dtype=torch.float32))
        self.hc_ffn_scale = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))

        self._keep_fp32_parameters = (
            "hc_attn_fn",
            "hc_attn_base",
            "hc_attn_scale",
            "hc_ffn_fn",
            "hc_ffn_base",
            "hc_ffn_scale",
        )
        for param in (
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
        ):
            setattr(param, "_keep_fp32", True)

        if self.config.perform_initialization:
            assert self.config.init_method is not None
            self.config.init_method(self.hc_attn_fn)
            self.config.init_method(self.hc_ffn_fn)
            torch.nn.init.zeros_(self.hc_attn_base)
            torch.nn.init.zeros_(self.hc_ffn_base)
            torch.nn.init.ones_(self.hc_attn_scale)
            torch.nn.init.ones_(self.hc_ffn_scale)

    @torch.compiler.disable
    def _mhc_pre(
        self,
        hidden_streams: Tensor,
        fn: Tensor,
        base: Tensor,
        scale: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden_size = int(self.config.hidden_size)
        total_tokens = int(hidden_streams.numel()) // max(1, self.hc_mult * hidden_size)
        if total_tokens <= _MHC_PRE_CHUNK_TOKENS:
            return _mhc_pre_eager(
                hidden_streams,
                fn,
                base,
                scale,
                hc_mult=self.hc_mult,
                hidden_size=hidden_size,
                hc_rms_norm_eps=self.hc_rms_norm_eps,
                hc_eps=self.hc_eps,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
            )
        if not torch.is_grad_enabled():
            leading = hidden_streams.shape[:-2]
            hs_3d = hidden_streams.reshape(total_tokens, self.hc_mult, hidden_size)
            post_out = hidden_streams.new_empty(
                (total_tokens, self.hc_mult), dtype=torch.float32
            )
            comb_out = hidden_streams.new_empty(
                (total_tokens, self.hc_mult, self.hc_mult), dtype=torch.float32
            )
            lin_out = hidden_streams.new_empty(
                (total_tokens, hidden_size), dtype=hidden_streams.dtype
            )
            for start in range(0, total_tokens, _MHC_PRE_CHUNK_TOKENS):
                end = min(start + _MHC_PRE_CHUNK_TOKENS, total_tokens)
                post_c, comb_c, lin_c = _mhc_pre_eager(
                    hs_3d[start:end],
                    fn,
                    base,
                    scale,
                    hc_mult=self.hc_mult,
                    hidden_size=hidden_size,
                    hc_rms_norm_eps=self.hc_rms_norm_eps,
                    hc_eps=self.hc_eps,
                    hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                )
                post_out[start:end] = post_c
                comb_out[start:end] = comb_c
                lin_out[start:end] = lin_c
            return (
                post_out.view(*leading, self.hc_mult),
                comb_out.view(*leading, self.hc_mult, self.hc_mult),
                lin_out.view(*leading, hidden_size),
            )
        return cast(
            tuple[Tensor, Tensor, Tensor],
            _MhcPreChunked.apply(
                hidden_streams,
                fn,
                base,
                scale,
                self.hc_mult,
                hidden_size,
                self.hc_rms_norm_eps,
                self.hc_eps,
                self.hc_sinkhorn_iters,
                _MHC_PRE_CHUNK_TOKENS,
            ),
        )

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | None = None,
        rotary_pos_cos: Tensor | None = None,
        rotary_pos_sin: Tensor | None = None,
        rotary_pos_cos_sin: Tensor | None = None,
        attention_bias: Tensor | None = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        sequence_len_offset: Tensor | None = None,
        padding_mask: Tensor | None = None,
        **_: Any,
    ):
        del context_mask
        notify_glm53_mhc_layer_enter(self, hidden_states)
        if hidden_states.ndim == 3:
            hidden_states = Glm5NextHyperConnection.expand(hidden_states, self.hc_mult)

        post, comb, attn_input = self._mhc_pre(
            hidden_states, self.hc_attn_fn, self.hc_attn_base, self.hc_attn_scale
        )
        attn_input = _first_tensor(apply_module(self.input_layernorm)(attn_input))
        attn_output = _first_tensor(
            self.self_attention(
                attn_input,
                attention_mask=attention_mask,
                inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
            )
        )
        hidden_states = Glm5NextHyperConnection.post(
            attn_output, hidden_states, post, comb
        )

        post, comb, mlp_input = self._mhc_pre(
            hidden_states, self.hc_ffn_fn, self.hc_ffn_base, self.hc_ffn_scale
        )
        mlp_input = _first_tensor(apply_module(self.pre_mlp_layernorm)(mlp_input))
        mlp_output = _first_tensor(self.mlp(mlp_input, padding_mask=padding_mask))
        _release_transient_moe_dispatcher_state(self.mlp)
        hidden_states = Glm5NextHyperConnection.post(
            mlp_output, hidden_states, post, comb
        )
        return make_viewless_tensor(
            inp=hidden_states,
            requires_grad=hidden_states.requires_grad,
            keep_graph=True,
        ), context


class Glm53FinalNorm(MegatronModule):
    """Unweighted mean mHC collapse (`mean(dim=-2)`) + RMSNorm (`eps=1e-5`)."""

    def __init__(
        self,
        config: TransformerConfig,
        hidden_size: int,
        eps: float,
    ) -> None:
        super().__init__(config=config)
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.mean(dim=-2)
        dtype = hidden_states.dtype
        normed = hidden_states.float()
        normed = normed * torch.rsqrt(normed.square().mean(-1, keepdim=True) + self.eps)
        return normed.to(dtype) * self.weight.to(dtype)


__all__ = [
    "GLM53_FP8_EXPERTS_ENV",
    "FrozenFp8ColumnParallelGroupedLinear",
    "FrozenFp8GroupedLinear",
    "FrozenFp8RowParallelGroupedLinear",
    "FrozenFp8TEGroupedMLP",
    "Glm53FinalNorm",
    "Glm53TransformerLayer",
    "glm53_fp8_experts_enabled",
]
