"""Frozen NVFP4 & MXFP8 routed experts with fast Triton CUDA dequant and StaticScratchPool.

Formats supported (matching Thinking Machines Lab's Inkling 2 checkpoints):
  - **NVFP4**: ``uint8 [E, N_out, K_in // 2]`` (low nibble = ``2i``, high nibble = ``2i+1``,
    E2M1 LUT ``(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)``),
    ``float8_e4m3fn`` ``scale [E, N_out, K_in // 16]`` (block-16 along K),
    ``float32 amax [E]``, ``float32 outer_scale_denominator [1]``.
    ``W = LUT[nib] * scale.float() * (amax[e] / denom) -> bf16``.
  - **MXFP8**: ``float8_e4m3fn [E, N_out, K_in]``,
    ``uint8`` UE8M0 ``scale [E, N_out, K_in // 32]`` (block-32 along K).
    ``W = val.float() * exp2(scale.float() - 127.0) -> bf16``.

Checkpoint ``w13_weight`` stores interleaved ``[g0, u0, g1, u1, ...]`` rows; callers
de-interleave both weights and scales into ``[gate (0..I-1); up (I..2*I-1)]`` at load time.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import Any, Literal, cast

import torch
from torch import Tensor
import torch.nn.functional as F

NVFP4_BLOCK_SIZE = 16
MXFP8_BLOCK_SIZE = 32
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_TABLE_CACHE: dict[torch.device, Tensor] = {}


def _e2m1_table(device: torch.device) -> Tensor:
    table = _E2M1_TABLE_CACHE.get(device)
    if table is None:
        table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
        _E2M1_TABLE_CACHE[device] = table
    return table


def deinterleave_w13(tensor: Tensor, *, dim: int = 1) -> Tensor:
    """De-interleave ``[g0, u0, g1, u1, ...]`` along ``dim`` into ``[gate; up]``."""
    size = int(tensor.shape[dim])
    if size % 2 != 0:
        raise ValueError(
            f"deinterleave_w13 requires even size along dim={dim}, got shape {tuple(tensor.shape)}"
        )
    shape = list(tensor.shape)
    shape[dim : dim + 1] = [size // 2, 2]
    return (
        tensor.reshape(shape).transpose(dim, dim + 1).reshape(tensor.shape).contiguous()
    )


def interleave_w13(tensor: Tensor, *, dim: int = 1) -> Tensor:
    """Inverse of :func:`deinterleave_w13`: ``[gate; up]`` -> ``[g0, u0, g1, u1, ...]``."""
    size = int(tensor.shape[dim])
    if size % 2 != 0:
        raise ValueError(
            f"interleave_w13 requires even size along dim={dim}, got shape {tuple(tensor.shape)}"
        )
    shape = list(tensor.shape)
    shape[dim : dim + 1] = [2, size // 2]
    return (
        tensor.reshape(shape).transpose(dim, dim + 1).reshape(tensor.shape).contiguous()
    )


def dequant_nvfp4_reference(
    packed: Tensor,
    scale: Tensor,
    amax: Tensor,
    denominator: Tensor,
) -> Tensor:
    """Exact FP32 reference dequantization for 2D ``[N, K//2]`` or 3D ``[E, N, K//2]`` NVFP4."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"NVFP4 expects (uint8, float8_e4m3fn), got ({packed.dtype}, {scale.dtype})"
        )
    table = _e2m1_table(packed.device)
    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((low, high), dim=-1).flatten(-2)
    values = table[codes]
    blocks = scale.float().repeat_interleave(NVFP4_BLOCK_SIZE, dim=-1)
    if blocks.shape != values.shape:
        raise ValueError(
            f"NVFP4 scale shape {tuple(scale.shape)} expanded to {tuple(blocks.shape)} "
            f"does not match values {tuple(values.shape)}"
        )
    denom = denominator.float().reshape(())
    if packed.ndim == 3:
        outer = (amax.float().reshape(packed.shape[0], 1, 1)) / denom
    elif packed.ndim == 2:
        outer = amax.float().reshape(()) / denom
    else:
        raise ValueError(f"NVFP4 packed tensor must be 2D or 3D, got {packed.ndim}D")
    return values * blocks * outer


def quant_nvfp4_like(
    weight: Tensor,
    scale: Tensor,
    amax: Tensor,
    denominator: Tensor,
) -> Tensor:
    """Quantize FP32/BF16 ``[..., N, K]`` tensor into packed NVFP4 ``uint8`` against scales."""
    denom = denominator.float().reshape(())
    if weight.ndim == 3:
        outer = amax.float().reshape(weight.shape[0], 1, 1) / denom
    else:
        outer = amax.float().reshape(()) / denom
    blocks = scale.float().repeat_interleave(NVFP4_BLOCK_SIZE, dim=-1) * outer
    wf = weight.float()
    safe_blocks = torch.where(blocks != 0, blocks, torch.ones_like(blocks))
    ratio = torch.where(blocks != 0, wf / safe_blocks, torch.zeros_like(wf))
    mags = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32, device=wf.device)
    midpoints = (mags[1:] + mags[:-1]) / 2.0
    idx = torch.bucketize(ratio.abs(), midpoints)
    on_mid = (idx < midpoints.numel()) & (
        ratio.abs() == midpoints[idx.clamp(max=midpoints.numel() - 1)]
    )
    idx = torch.where(on_mid & ((idx & 1) == 1), idx + 1, idx)
    codes = (idx | (torch.signbit(wf).to(torch.int64) << 3)).to(torch.uint8)
    pairs = codes.reshape(*codes.shape[:-1], -1, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()


def dequant_mxfp8_reference(values: Tensor, scale: Tensor) -> Tensor:
    """Exact FP32 reference dequantization for 2D ``[N, K]`` or 3D ``[E, N, K]`` MXFP8."""
    if values.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        raise ValueError(
            f"MXFP8 expects (float8_e4m3fn, uint8), got ({values.dtype}, {scale.dtype})"
        )
    exponents = torch.exp2(scale.float() - 127.0).repeat_interleave(
        MXFP8_BLOCK_SIZE, dim=-1
    )
    if exponents.shape != values.shape:
        raise ValueError(
            f"MXFP8 scale shape {tuple(scale.shape)} expanded to {tuple(exponents.shape)} "
            f"does not match values {tuple(values.shape)}"
        )
    return values.float() * exponents


def quant_mxfp8_like(weight: Tensor, scale: Tensor) -> Tensor:
    """Quantize FP32/BF16 tensor to E4M3 against UE8M0 block-32 scales."""
    exponents = torch.exp2(scale.float() - 127.0).repeat_interleave(
        MXFP8_BLOCK_SIZE, dim=-1
    )
    return (weight.float() / exponents).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


# ---------------------------------------------------------------------------
# Fast Triton CUDA kernels for 3D expert tensors
# ---------------------------------------------------------------------------

_TRITON_KERNELS_LOADED = False
_nvfp4_3d_kernel: Any = None
_mxfp8_3d_kernel: Any = None


def _ensure_triton_kernels() -> tuple[Any, Any]:
    global _TRITON_KERNELS_LOADED, _nvfp4_3d_kernel, _mxfp8_3d_kernel
    if _TRITON_KERNELS_LOADED:
        return _nvfp4_3d_kernel, _mxfp8_3d_kernel

    import triton
    import triton.language as tl

    @triton.jit
    def _dequant_nvfp4_3d_kernel(
        packed_ptr,
        scale_ptr,
        amax_ptr,
        denom_ptr,
        out_ptr,
        n_rows_per_expert,
        k_half,
        k_scales,
        total_pairs,
        BLOCK_PAIRS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pair_offs = pid * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS).to(tl.int64)
        mask = pair_offs < total_pairs

        # pair_offs indexes into [E, N, K//2]
        col_pair = pair_offs % k_half
        row_flat = pair_offs // k_half
        expert_idx = row_flat // n_rows_per_expert
        scale_col = col_pair >> 3  # 16 elements = 8 packed uint8 pairs per block

        packed = tl.load(packed_ptr + pair_offs, mask=mask, other=0).to(tl.int32)
        s_val = tl.load(
            scale_ptr + row_flat * k_scales + scale_col, mask=mask, other=0.0
        ).to(tl.float32)
        amax = tl.load(amax_ptr + expert_idx, mask=mask, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr).to(tl.float32)
        full_scale = s_val * (amax / denom)

        lo_nib = packed & 0x0F
        hi_nib = (packed >> 4) & 0x0F

        # Bit-exact E2M1 decoding without shared-memory LUT lookups:
        # mag in 0..7: exp = mag >> 1, man = mag & 1
        # exp == 0 -> man * 0.5; else (2.0 + man) * (1 << (exp - 1)) * 0.5
        lo_mag = lo_nib & 7
        lo_exp = lo_mag >> 1
        lo_man = (lo_mag & 1).to(tl.float32)
        lo_abs = tl.where(
            lo_exp == 0,
            lo_man * 0.5,
            (2.0 + lo_man) * (1 << tl.maximum(lo_exp - 1, 0)).to(tl.float32) * 0.5,
        )
        lo_val = tl.where((lo_nib & 8) != 0, -lo_abs, lo_abs) * full_scale

        hi_mag = hi_nib & 7
        hi_exp = hi_mag >> 1
        hi_man = (hi_mag & 1).to(tl.float32)
        hi_abs = tl.where(
            hi_exp == 0,
            hi_man * 0.5,
            (2.0 + hi_man) * (1 << tl.maximum(hi_exp - 1, 0)).to(tl.float32) * 0.5,
        )
        hi_val = tl.where((hi_nib & 8) != 0, -hi_abs, hi_abs) * full_scale

        out_base = pair_offs * 2
        tl.store(out_ptr + out_base, lo_val.to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + out_base + 1, hi_val.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dequant_mxfp8_3d_kernel(
        weight_ptr,
        scale_ptr,
        out_ptr,
        k_cols,
        k_scales,
        total_elems,
        BLOCK_ELEMS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
        mask = offs < total_elems

        col = offs % k_cols
        row_flat = offs // k_cols
        scale_col = col >> 5  # block-32 along K

        val = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        raw_scale = tl.load(
            scale_ptr + row_flat * k_scales + scale_col, mask=mask, other=127
        ).to(tl.float32)
        out_val = val * tl.exp2(raw_scale - 127.0)
        tl.store(out_ptr + offs, out_val.to(tl.bfloat16), mask=mask)

    _nvfp4_3d_kernel = _dequant_nvfp4_3d_kernel
    _mxfp8_3d_kernel = _dequant_mxfp8_3d_kernel
    _TRITON_KERNELS_LOADED = True
    return _nvfp4_3d_kernel, _mxfp8_3d_kernel


def dequant_nvfp4_3d_to_bf16(
    packed: Tensor,
    scale: Tensor,
    amax: Tensor,
    denominator: Tensor,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Dequantize 3D NVFP4 ``[E, N, K//2]`` -> BF16 ``[E, N, K]`` (Triton on CUDA, ref on CPU)."""
    if packed.ndim != 3:
        raise ValueError(
            f"Expected 3D NVFP4 weight [E, N, K//2], got {tuple(packed.shape)}"
        )
    e, n_out, k_half = (int(d) for d in packed.shape)
    k_in = k_half * 2
    expected_shape = (e, n_out, k_in)
    if out is None:
        out = torch.empty(expected_shape, dtype=torch.bfloat16, device=packed.device)
    elif tuple(out.shape) != expected_shape or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out must be BF16 {expected_shape}, got {out.dtype} {tuple(out.shape)}"
        )

    if not packed.is_cuda:
        out.copy_(
            dequant_nvfp4_reference(packed, scale, amax, denominator).to(torch.bfloat16)
        )
        return out

    packed_c = packed.contiguous()
    scale_c = scale.contiguous()
    amax_c = amax.contiguous()
    denom_c = denominator.contiguous()
    nvfp4_kernel, _ = _ensure_triton_kernels()
    total_pairs = e * n_out * k_half
    block_pairs = 512
    grid = ((total_pairs + block_pairs - 1) // block_pairs,)
    nvfp4_kernel[grid](
        packed_c,
        scale_c,
        amax_c,
        denom_c,
        out,
        n_out,
        k_half,
        int(scale_c.shape[2]),
        total_pairs,
        BLOCK_PAIRS=block_pairs,
        num_warps=4,
    )
    return out


def dequant_mxfp8_3d_to_bf16(
    weight: Tensor,
    scale: Tensor,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Dequantize 3D MXFP8 ``[E, N, K]`` -> BF16 ``[E, N, K]`` (Triton on CUDA, ref on CPU)."""
    if weight.ndim != 3:
        raise ValueError(
            f"Expected 3D MXFP8 weight [E, N, K], got {tuple(weight.shape)}"
        )
    e, n_out, k_in = (int(d) for d in weight.shape)
    expected_shape = (e, n_out, k_in)
    if out is None:
        out = torch.empty(expected_shape, dtype=torch.bfloat16, device=weight.device)
    elif tuple(out.shape) != expected_shape or out.dtype != torch.bfloat16:
        raise ValueError(
            f"out must be BF16 {expected_shape}, got {out.dtype} {tuple(out.shape)}"
        )

    if not weight.is_cuda:
        out.copy_(dequant_mxfp8_reference(weight, scale).to(torch.bfloat16))
        return out

    weight_c = weight.contiguous()
    scale_c = scale.contiguous()
    _, mxfp8_kernel = _ensure_triton_kernels()
    total_elems = e * n_out * k_in
    block_elems = 1024
    grid = ((total_elems + block_elems - 1) // block_elems,)
    mxfp8_kernel[grid](
        weight_c,
        scale_c,
        out,
        k_in,
        int(scale_c.shape[2]),
        total_elems,
        BLOCK_ELEMS=block_elems,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Single reused StaticScratchPool + FrozenQuantGroupedLinear / TEGroupedMLP
# ---------------------------------------------------------------------------


class StaticScratchPool:
    """Single reused BF16 scratch buffer per device sized to ``max(w13, w2)`` elements."""

    def __init__(self) -> None:
        self._buf_by_device: dict[torch.device, Tensor] = {}

    def get(self, shape: tuple[int, ...], *, device: torch.device) -> Tensor:
        numel = 1
        for dim in shape:
            numel *= int(dim)
        buf = self._buf_by_device.get(device)
        if buf is None or buf.numel() < numel:
            buf = torch.empty((numel,), dtype=torch.bfloat16, device=device)
            self._buf_by_device[device] = buf
        return buf[:numel].view(shape)

    def nbytes(self, device: torch.device | None = None) -> int:
        if device is not None:
            buf = self._buf_by_device.get(device)
            return 0 if buf is None else int(buf.numel() * buf.element_size())
        return sum(
            int(b.numel() * b.element_size()) for b in self._buf_by_device.values()
        )

    def clear(self) -> None:
        self._buf_by_device.clear()


_GLOBAL_INKLING2_SCRATCH_POOL = StaticScratchPool()


def _normalize_m_splits(
    tokens_per_expert: list[int] | Tensor, num_gemms: int
) -> list[int]:
    if isinstance(tokens_per_expert, Tensor):
        splits = [int(v) for v in tokens_per_expert.detach().cpu().tolist()]
    else:
        splits = [int(v) for v in tokens_per_expert]
    if len(splits) != num_gemms:
        raise ValueError(
            f"FrozenQuantGroupedLinear expected {num_gemms} expert splits, got {len(splits)}."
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
    """Execute BF16 grouped GEMM via TE CUTLASS on CUDA (or PyTorch loop on CPU)."""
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


class _FrozenQuantGroupedGemm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        weight_q: Tensor,
        scale: Tensor,
        amax: Tensor | None,
        denom: Tensor | None,
        quant_format: str,
        in_features: int,
        out_features: int,
        m_splits: list[int],
        scratch_pool: StaticScratchPool,
    ) -> Tensor:
        ctx.quant_format = quant_format
        ctx.in_features = in_features
        ctx.out_features = out_features
        ctx.m_splits = m_splits
        ctx.scratch_pool = scratch_pool
        if amax is not None and denom is not None:
            ctx.save_for_backward(weight_q, scale, amax, denom)
        else:
            ctx.save_for_backward(weight_q, scale)

        if x.shape[0] == 0 or not any(m_splits):
            return x.new_zeros((x.shape[0], out_features))

        scratch = scratch_pool.get(
            (int(weight_q.shape[0]), out_features, in_features),
            device=weight_q.device,
        )
        if quant_format == "nvfp4":
            assert amax is not None and denom is not None
            w_bf16 = dequant_nvfp4_3d_to_bf16(weight_q, scale, amax, denom, out=scratch)
        else:
            w_bf16 = dequant_mxfp8_3d_to_bf16(weight_q, scale, out=scratch)
        return _grouped_gemm_bf16(x, w_bf16, m_splits, trans_w=True, grad=False)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_out,) = cast(tuple[Tensor], grad_outputs)
        saved = ctx.saved_tensors
        weight_q, scale = saved[0], saved[1]
        in_features = ctx.in_features
        out_features = ctx.out_features
        if grad_out.shape[0] == 0 or not any(ctx.m_splits):
            return (
                grad_out.new_zeros((grad_out.shape[0], in_features)),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        scratch = ctx.scratch_pool.get(
            (int(weight_q.shape[0]), out_features, in_features),
            device=weight_q.device,
        )
        if ctx.quant_format == "nvfp4":
            amax, denom = saved[2], saved[3]
            w_bf16 = dequant_nvfp4_3d_to_bf16(weight_q, scale, amax, denom, out=scratch)
        else:
            w_bf16 = dequant_mxfp8_3d_to_bf16(weight_q, scale, out=scratch)
        grad_x = _grouped_gemm_bf16(
            grad_out.contiguous(), w_bf16, ctx.m_splits, trans_w=False, grad=True
        )
        return grad_x, None, None, None, None, None, None, None, None, None


class FrozenQuantGroupedLinear(torch.nn.Module):
    """Frozen NVFP4 or MXFP8 grouped expert linear backed by contiguous 3D buffers.

    Exposes ``weight0..weight{E-1}`` buffer views (and paired scale/amax/denom views
    via ``_art_paired_buffers`` for EDP > 1 broadcast in ``_fast_weight_loader.py``)
    while executing fast 3D Triton dequantization into ``_GLOBAL_INKLING2_SCRATCH_POOL``.
    """

    def __init__(
        self,
        num_gemms: int,
        in_features: int,
        out_features: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"],
        compute_dtype: torch.dtype | None = None,
        scratch_pool: StaticScratchPool | None = None,
        is_expert: bool = True,
        tp_group: Any | None = None,
        parallel_mode: str = "column",
    ) -> None:
        super().__init__()
        if quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"Unsupported quant_format={quant_format!r}")
        block = NVFP4_BLOCK_SIZE if quant_format == "nvfp4" else MXFP8_BLOCK_SIZE
        if in_features % block != 0:
            raise ValueError(
                f"FrozenQuantGroupedLinear ({quant_format}) requires in_features "
                f"divisible by {block}, got {in_features}."
            )
        self.config = config
        self.quant_format = quant_format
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
            scratch_pool if scratch_pool is not None else _GLOBAL_INKLING2_SCRATCH_POOL
        )

        if quant_format == "nvfp4":
            self._weight_q = torch.empty(
                (self.num_gemms, self.out_features, self.in_features // 2),
                dtype=torch.uint8,
            )
            self._scale = torch.empty(
                (
                    self.num_gemms,
                    self.out_features,
                    self.in_features // NVFP4_BLOCK_SIZE,
                ),
                dtype=torch.float8_e4m3fn,
            )
            self._amax: Tensor | None = torch.ones(
                (self.num_gemms,), dtype=torch.float32
            )
            self._outer_denom: Tensor | None = torch.ones((1,), dtype=torch.float32)
        else:
            self._weight_q = torch.empty(
                (self.num_gemms, self.out_features, self.in_features),
                dtype=torch.float8_e4m3fn,
            )
            self._scale = torch.full(
                (
                    self.num_gemms,
                    self.out_features,
                    self.in_features // MXFP8_BLOCK_SIZE,
                ),
                127,
                dtype=torch.uint8,
            )
            self._amax = None
            self._outer_denom = None

        self._bind_per_expert_buffer_views()

    def _bind_per_expert_buffer_views(self) -> None:
        partition_dim = 0 if self.parallel_mode == "column" else 1
        if self._outer_denom is not None:
            setattr(self._outer_denom, "is_expert", True)
            self._buffers["outer_scale_denominator"] = self._outer_denom
            self._non_persistent_buffers_set.add("outer_scale_denominator")
        for idx in range(self.num_gemms):
            w_view = self._weight_q[idx]
            s_view = self._scale[idx]
            setattr(w_view, "is_expert", True)
            setattr(s_view, "is_expert", True)
            setattr(w_view, "partition_dim", partition_dim)
            setattr(s_view, "partition_dim", partition_dim)
            paired: list[Tensor] = [s_view]
            if self._amax is not None and self._outer_denom is not None:
                a_view = self._amax[idx : idx + 1]
                setattr(a_view, "is_expert", True)
                self._buffers[f"amax{idx}"] = a_view
                self._non_persistent_buffers_set.add(f"amax{idx}")
                paired.extend((a_view, self._outer_denom))
            setattr(w_view, "_art_paired_scale_inv", s_view)
            setattr(w_view, "_art_paired_buffers", tuple(paired))
            self._buffers[f"weight{idx}"] = w_view
            self._buffers[f"scale{idx}"] = s_view
            self._non_persistent_buffers_set.add(f"scale{idx}")

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> "FrozenQuantGroupedLinear":
        """Preserve exact quantized storage dtypes across ``Float16Module.bfloat16()``."""
        if recurse:
            for module in self.children():
                module._apply(fn)

        cur_device = self._weight_q.device
        probe = fn(torch.empty(0, dtype=torch.float32, device=cur_device))
        target_device = probe.device
        w_dtype = torch.uint8 if self.quant_format == "nvfp4" else torch.float8_e4m3fn
        s_dtype = torch.float8_e4m3fn if self.quant_format == "nvfp4" else torch.uint8

        if cur_device.type == "meta" and target_device.type != "meta":
            self._weight_q = torch.empty(
                self._weight_q.shape, dtype=w_dtype, device=target_device
            )
            self._scale = torch.empty(
                self._scale.shape, dtype=s_dtype, device=target_device
            )
            if self._amax is not None:
                self._amax = torch.empty(
                    self._amax.shape, dtype=torch.float32, device=target_device
                )
            if self._outer_denom is not None:
                self._outer_denom = torch.empty(
                    self._outer_denom.shape, dtype=torch.float32, device=target_device
                )
            self._bind_per_expert_buffer_views()
            return self

        if target_device != cur_device:
            self._weight_q = self._weight_q.to(
                device=target_device, dtype=w_dtype
            ).contiguous()
            self._scale = self._scale.to(
                device=target_device, dtype=s_dtype
            ).contiguous()
            if self._amax is not None:
                self._amax = self._amax.to(
                    device=target_device, dtype=torch.float32
                ).contiguous()
            if self._outer_denom is not None:
                self._outer_denom = self._outer_denom.to(
                    device=target_device, dtype=torch.float32
                ).contiguous()
            self._bind_per_expert_buffer_views()
        return self

    def forward(self, x: Tensor, m_splits: list[int] | Tensor) -> tuple[Tensor, None]:
        splits = _normalize_m_splits(m_splits, self.num_gemms)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        out = _FrozenQuantGroupedGemm.apply(
            x,
            self._weight_q,
            self._scale,
            self._amax,
            self._outer_denom,
            self.quant_format,
            self.in_features,
            self.out_features,
            splits,
            self._scratch_pool,
        )
        return cast(Tensor, out), None

    def backward_dw(self) -> None:
        return None


def _expert_tp_group(tp_group: Any | None, pg_collection: Any | None) -> Any | None:
    if tp_group is not None or pg_collection is None:
        return tp_group
    return pg_collection.expt_tp


class FrozenQuantColumnParallelGroupedLinear(FrozenQuantGroupedLinear):
    """Column-parallel (``fc1``) frozen NVFP4/MXFP8 grouped linear."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        from megatron.core.utils import get_pg_size

        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = get_pg_size(tp_group) if tp_group is not None else 1
        if output_size % etp_size != 0:
            raise ValueError(
                f"FrozenQuantColumnParallelGroupedLinear output_size ({output_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            in_features=input_size,
            out_features=output_size // etp_size,
            config=config,
            quant_format=quant_format,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="column",
        )


class FrozenQuantRowParallelGroupedLinear(FrozenQuantGroupedLinear):
    """Row-parallel (``fc2``) frozen NVFP4/MXFP8 grouped linear."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any,
        quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        **_: Any,
    ) -> None:
        from megatron.core.utils import get_pg_size

        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = get_pg_size(tp_group) if tp_group is not None else 1
        if input_size % etp_size != 0:
            raise ValueError(
                f"FrozenQuantRowParallelGroupedLinear input_size ({input_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            in_features=input_size // etp_size,
            out_features=output_size,
            config=config,
            quant_format=quant_format,
            is_expert=is_expert,
            tp_group=tp_group,
            parallel_mode="row",
        )


def _make_quant_grouped_linear_factory(
    cls: type[FrozenQuantGroupedLinear], quant_format: Literal["nvfp4", "mxfp8"]
) -> Callable[..., FrozenQuantGroupedLinear]:
    def _factory(*args: Any, **kwargs: Any) -> FrozenQuantGroupedLinear:
        kwargs["quant_format"] = quant_format
        return cls(*args, **kwargs)

    return _factory


def _build_frozen_quant_te_grouped_mlp_base() -> type[Any]:
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    class _FrozenQuantTEGroupedMLP(TEGroupedMLP):
        """``TEGroupedMLP`` subclass backed by frozen NVFP4 or MXFP8 routed experts."""

        def __init__(
            self,
            num_local_experts: int,
            config: Any,
            submodules: Any,
            pg_collection: Any | None = None,
            name: str | None = None,
            quant_format: Literal["nvfp4", "mxfp8"] = "nvfp4",
        ) -> None:
            self.quant_format = quant_format
            q_submodules = copy(submodules)
            q_submodules.linear_fc1 = _make_quant_grouped_linear_factory(
                FrozenQuantColumnParallelGroupedLinear, quant_format
            )
            q_submodules.linear_fc2 = _make_quant_grouped_linear_factory(
                FrozenQuantRowParallelGroupedLinear, quant_format
            )
            super().__init__(
                num_local_experts,
                config,
                q_submodules,
                pg_collection=pg_collection,
                name=name,
            )

    return _FrozenQuantTEGroupedMLP


_FROZEN_QUANT_MLP_CLS: type[Any] | None = None


def FrozenQuantTEGroupedMLP(*args: Any, **kwargs: Any) -> Any:
    """Lazy wrapper constructing ``_FrozenQuantTEGroupedMLP`` without top-level Megatron import."""
    global _FROZEN_QUANT_MLP_CLS
    if _FROZEN_QUANT_MLP_CLS is None:
        _FROZEN_QUANT_MLP_CLS = _build_frozen_quant_te_grouped_mlp_base()
    return _FROZEN_QUANT_MLP_CLS(*args, **kwargs)


__all__ = [
    "FrozenQuantColumnParallelGroupedLinear",
    "FrozenQuantGroupedLinear",
    "FrozenQuantRowParallelGroupedLinear",
    "FrozenQuantTEGroupedMLP",
    "MXFP8_BLOCK_SIZE",
    "NVFP4_BLOCK_SIZE",
    "StaticScratchPool",
    "_GLOBAL_INKLING2_SCRATCH_POOL",
    "deinterleave_w13",
    "dequant_mxfp8_3d_to_bf16",
    "dequant_mxfp8_reference",
    "dequant_nvfp4_3d_to_bf16",
    "dequant_nvfp4_reference",
    "interleave_w13",
    "quant_mxfp8_like",
    "quant_nvfp4_like",
]
