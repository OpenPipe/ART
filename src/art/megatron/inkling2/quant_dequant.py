"""CPU-safe NVFP4 & MXFP8 dequantization primitives, Triton 3D kernels, and StaticScratchPool.

Formats supported (matching Thinking Machines Lab's Inkling 2 checkpoints):
  - **NVFP4**: ``uint8 [E, N_out, K_in // 2]`` (low nibble = ``2i``, high nibble = ``2i+1``,
    E2M1 LUT ``(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)``),
    ``float8_e4m3fn`` ``scale [E, N_out, K_in // 16]`` (block-16 along K),
    ``float32 amax [E]``, ``float32 outer_scale_denominator [1]``.
    ``W = LUT[nib] * scale.float() * (amax[e] / denom) -> bf16``.
  - **MXFP8**: ``float8_e4m3fn [E, N_out, K_in]``,
    ``uint8`` UE8M0 ``scale [E, N_out, K_in // 32]`` (block-32 along K).
    ``W = val.float() * exp2(scale.float() - 127.0) -> bf16``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

NVFP4_BLOCK_SIZE = 16
MXFP8_BLOCK_SIZE = 32
_NVFP4_PAIRS_PER_BLOCK_SHIFT = (NVFP4_BLOCK_SIZE // 2).bit_length() - 1
_MXFP8_BLOCK_SHIFT = MXFP8_BLOCK_SIZE.bit_length() - 1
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


_TRITON_KERNELS_LOADED = False
_nvfp4_3d_kernel: Any = None
_nvfp4_3d_baseline_kernel: Any = None
_mxfp8_3d_kernel: Any = None
_mxfp8_3d_baseline_kernel: Any = None


def _resolve_active_expert_ids(
    num_experts: int,
    m_splits: Sequence[int] | None,
    *,
    device: torch.device,
) -> tuple[Tensor | None, int]:
    """Return ``(active_ids_tensor, num_active)`` for sparse dispatches, or ``(None, num_experts)``.

    When all experts are active (or ``m_splits`` is omitted), returns ``(None, num_experts)``
    so the kernel launches directly over ``0..num_experts-1`` with zero H2D copy.
    When a subset is active (for any ``num_experts``, including 192/384 on Small),
    returns an ``int32`` tensor of active expert indices and launches only active slots.
    """
    if m_splits is None or len(m_splits) != num_experts:
        return None, num_experts
    active = [idx for idx, count in enumerate(m_splits) if int(count) > 0]
    if len(active) == num_experts:
        return None, num_experts
    if not active:
        return torch.empty((0,), dtype=torch.int32, device=device), 0
    return torch.tensor(active, dtype=torch.int32, device=device), len(active)


def _ensure_triton_kernels() -> tuple[Any, Any, Any, Any]:
    global _TRITON_KERNELS_LOADED
    global _nvfp4_3d_kernel, _nvfp4_3d_baseline_kernel
    global _mxfp8_3d_kernel, _mxfp8_3d_baseline_kernel
    if _TRITON_KERNELS_LOADED:
        return (
            _nvfp4_3d_kernel,
            _mxfp8_3d_kernel,
            _nvfp4_3d_baseline_kernel,
            _mxfp8_3d_baseline_kernel,
        )

    import triton
    import triton.language as tl

    @triton.jit
    def _decode_e2m1_nibble(nib, full_scale):
        mag = nib & 7
        exp = mag >> 1
        man = (mag & 1).to(tl.float32)
        abs_val = tl.where(
            exp == 0,
            man * 0.5,
            (2.0 + man) * (1 << tl.maximum(exp - 1, 0)).to(tl.float32) * 0.5,
        )
        return tl.where((nib & 8) != 0, -abs_val, abs_val) * full_scale

    @triton.jit
    def _dequant_nvfp4_3d_kernel(
        packed_ptr,
        scale_ptr,
        amax_ptr,
        denom_ptr,
        out_ptr,
        active_ids_ptr,
        n_rows_per_expert,
        k_half,
        k_scales,
        expert_pairs,
        USE_ACTIVE_IDS: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        SCALE_SHIFT: tl.constexpr,
    ):
        slot = tl.program_id(1)
        expert_idx = tl.load(active_ids_ptr + slot) if USE_ACTIVE_IDS else slot

        pid_x = tl.program_id(0)
        e_i64 = expert_idx.to(tl.int64)
        local_pair_offs = pid_x * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS)
        mask = local_pair_offs < expert_pairs

        col_pair = local_pair_offs % k_half
        local_row = local_pair_offs // k_half
        scale_row = e_i64 * n_rows_per_expert + local_row.to(tl.int64)
        scale_col = (col_pair >> SCALE_SHIFT).to(tl.int64)

        global_pair_offs = e_i64 * expert_pairs + local_pair_offs.to(tl.int64)
        packed = tl.load(packed_ptr + global_pair_offs, mask=mask, other=0).to(tl.int32)
        s_val = tl.load(
            scale_ptr + scale_row * k_scales + scale_col, mask=mask, other=0.0
        ).to(tl.float32)
        amax = tl.load(amax_ptr + e_i64).to(tl.float32)
        denom = tl.load(denom_ptr).to(tl.float32)
        full_scale = s_val * (amax / denom)

        lo_val = _decode_e2m1_nibble(packed & 0x0F, full_scale).to(tl.bfloat16)
        hi_val = _decode_e2m1_nibble((packed >> 4) & 0x0F, full_scale).to(tl.bfloat16)

        interleaved = tl.interleave(lo_val, hi_val)
        local_out_offs = pid_x * (2 * BLOCK_PAIRS) + tl.arange(0, 2 * BLOCK_PAIRS)
        out_mask = local_out_offs < (expert_pairs * 2)
        global_out_offs = e_i64 * (expert_pairs * 2) + local_out_offs.to(tl.int64)
        tl.store(out_ptr + global_out_offs, interleaved, mask=out_mask)

    @triton.jit
    def _dequant_nvfp4_3d_baseline(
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
        SCALE_SHIFT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pair_offs = pid * BLOCK_PAIRS + tl.arange(0, BLOCK_PAIRS).to(tl.int64)
        mask = pair_offs < total_pairs

        col_pair = pair_offs % k_half
        row_flat = pair_offs // k_half
        expert_idx = row_flat // n_rows_per_expert
        scale_col = col_pair >> SCALE_SHIFT

        packed = tl.load(packed_ptr + pair_offs, mask=mask, other=0).to(tl.int32)
        s_val = tl.load(
            scale_ptr + row_flat * k_scales + scale_col, mask=mask, other=0.0
        ).to(tl.float32)
        amax = tl.load(amax_ptr + expert_idx, mask=mask, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr).to(tl.float32)
        full_scale = s_val * (amax / denom)

        lo_val = _decode_e2m1_nibble(packed & 0x0F, full_scale)
        hi_val = _decode_e2m1_nibble((packed >> 4) & 0x0F, full_scale)

        out_base = pair_offs * 2
        tl.store(out_ptr + out_base, lo_val.to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + out_base + 1, hi_val.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dequant_mxfp8_3d_kernel(
        weight_ptr,
        scale_ptr,
        out_ptr,
        active_ids_ptr,
        n_rows_per_expert,
        k_cols,
        k_scales,
        expert_elems,
        USE_ACTIVE_IDS: tl.constexpr,
        BLOCK_ELEMS: tl.constexpr,
        SCALE_SHIFT: tl.constexpr,
    ):
        slot = tl.program_id(1)
        expert_idx = tl.load(active_ids_ptr + slot) if USE_ACTIVE_IDS else slot

        pid_x = tl.program_id(0)
        e_i64 = expert_idx.to(tl.int64)
        local_offs = pid_x * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
        mask = local_offs < expert_elems

        col = local_offs % k_cols
        local_row = local_offs // k_cols
        scale_row = e_i64 * n_rows_per_expert + local_row.to(tl.int64)
        scale_col = (col >> SCALE_SHIFT).to(tl.int64)

        global_offs = e_i64 * expert_elems + local_offs.to(tl.int64)
        val = tl.load(weight_ptr + global_offs, mask=mask, other=0.0).to(tl.float32)
        raw_scale = tl.load(
            scale_ptr + scale_row * k_scales + scale_col, mask=mask, other=127
        ).to(tl.float32)
        out_val = val * tl.exp2(raw_scale - 127.0)
        tl.store(out_ptr + global_offs, out_val.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _dequant_mxfp8_3d_baseline(
        weight_ptr,
        scale_ptr,
        out_ptr,
        k_cols,
        k_scales,
        total_elems,
        BLOCK_ELEMS: tl.constexpr,
        SCALE_SHIFT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS).to(tl.int64)
        mask = offs < total_elems

        col = offs % k_cols
        row_flat = offs // k_cols
        scale_col = col >> SCALE_SHIFT

        val = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        raw_scale = tl.load(
            scale_ptr + row_flat * k_scales + scale_col, mask=mask, other=127
        ).to(tl.float32)
        out_val = val * tl.exp2(raw_scale - 127.0)
        tl.store(out_ptr + offs, out_val.to(tl.bfloat16), mask=mask)

    _nvfp4_3d_kernel = _dequant_nvfp4_3d_kernel
    _nvfp4_3d_baseline_kernel = _dequant_nvfp4_3d_baseline
    _mxfp8_3d_kernel = _dequant_mxfp8_3d_kernel
    _mxfp8_3d_baseline_kernel = _dequant_mxfp8_3d_baseline
    _TRITON_KERNELS_LOADED = True
    return (
        _nvfp4_3d_kernel,
        _mxfp8_3d_kernel,
        _nvfp4_3d_baseline_kernel,
        _mxfp8_3d_baseline_kernel,
    )


def dequant_nvfp4_3d_to_bf16(
    packed: Tensor,
    scale: Tensor,
    amax: Tensor,
    denominator: Tensor,
    *,
    out: Tensor | None = None,
    m_splits: Sequence[int] | None = None,
    coalesced: bool = True,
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
        if coalesced and m_splits is not None and len(m_splits) == e:
            for idx, count in enumerate(m_splits):
                if int(count) > 0:
                    out[idx].copy_(
                        dequant_nvfp4_reference(
                            packed[idx], scale[idx], amax[idx], denominator
                        ).to(torch.bfloat16)
                    )
            return out
        out.copy_(
            dequant_nvfp4_reference(packed, scale, amax, denominator).to(torch.bfloat16)
        )
        return out

    packed_c = packed.contiguous()
    scale_c = scale.contiguous()
    amax_c = amax.contiguous()
    denom_c = denominator.contiguous()
    nvfp4_kernel, _, nvfp4_baseline, _ = _ensure_triton_kernels()
    with torch.cuda.device(packed_c.device):
        if not coalesced:
            total_pairs = e * n_out * k_half
            block_pairs = 512
            grid = ((total_pairs + block_pairs - 1) // block_pairs,)
            nvfp4_baseline[grid](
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
                SCALE_SHIFT=_NVFP4_PAIRS_PER_BLOCK_SHIFT,
                num_warps=4,
            )
            return out

        active_ids, num_active = _resolve_active_expert_ids(
            e, m_splits, device=packed_c.device
        )
        if num_active == 0:
            return out
        expert_pairs = n_out * k_half
        block_pairs = 1024
        grid_2d = ((expert_pairs + block_pairs - 1) // block_pairs, num_active)
        nvfp4_kernel[grid_2d](
            packed_c,
            scale_c,
            amax_c,
            denom_c,
            out,
            active_ids if active_ids is not None else packed_c,
            n_out,
            k_half,
            int(scale_c.shape[2]),
            expert_pairs,
            USE_ACTIVE_IDS=active_ids is not None,
            BLOCK_PAIRS=block_pairs,
            SCALE_SHIFT=_NVFP4_PAIRS_PER_BLOCK_SHIFT,
            num_warps=8,
        )
    return out


def dequant_mxfp8_3d_to_bf16(
    weight: Tensor,
    scale: Tensor,
    *,
    out: Tensor | None = None,
    m_splits: Sequence[int] | None = None,
    coalesced: bool = True,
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
        if coalesced and m_splits is not None and len(m_splits) == e:
            for idx, count in enumerate(m_splits):
                if int(count) > 0:
                    out[idx].copy_(
                        dequant_mxfp8_reference(weight[idx], scale[idx]).to(
                            torch.bfloat16
                        )
                    )
            return out
        out.copy_(dequant_mxfp8_reference(weight, scale).to(torch.bfloat16))
        return out

    weight_c = weight.contiguous()
    scale_c = scale.contiguous()
    _, mxfp8_kernel, _, mxfp8_baseline = _ensure_triton_kernels()
    with torch.cuda.device(weight_c.device):
        if not coalesced:
            total_elems = e * n_out * k_in
            block_elems = 1024
            grid = ((total_elems + block_elems - 1) // block_elems,)
            mxfp8_baseline[grid](
                weight_c,
                scale_c,
                out,
                k_in,
                int(scale_c.shape[2]),
                total_elems,
                BLOCK_ELEMS=block_elems,
                SCALE_SHIFT=_MXFP8_BLOCK_SHIFT,
                num_warps=4,
            )
            return out

        active_ids, num_active = _resolve_active_expert_ids(
            e, m_splits, device=weight_c.device
        )
        if num_active == 0:
            return out
        expert_elems = n_out * k_in
        block_elems = 2048
        grid_2d = ((expert_elems + block_elems - 1) // block_elems, num_active)
        mxfp8_kernel[grid_2d](
            weight_c,
            scale_c,
            out,
            active_ids if active_ids is not None else weight_c,
            n_out,
            k_in,
            int(scale_c.shape[2]),
            expert_elems,
            USE_ACTIVE_IDS=active_ids is not None,
            BLOCK_ELEMS=block_elems,
            SCALE_SHIFT=_MXFP8_BLOCK_SHIFT,
            num_warps=8,
        )
    return out


class StaticScratchPool:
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


__all__ = [
    "MXFP8_BLOCK_SIZE",
    "NVFP4_BLOCK_SIZE",
    "StaticScratchPool",
    "_E2M1_VALUES",
    "_GLOBAL_INKLING2_SCRATCH_POOL",
    "deinterleave_w13",
    "dequant_mxfp8_3d_to_bf16",
    "dequant_mxfp8_reference",
    "dequant_nvfp4_3d_to_bf16",
    "dequant_nvfp4_reference",
]
