"""MXFP8 block-32 dense dequant + frozen 3D MXFP4 routed experts for DeepSeek-V4.1-Flash.

Provides:
  1. Generalized `[block_size, block_size]` (`block_size=32` or `128`) FP8 E4M3 +
     E8M0/FP32 block dequantization (`dequant_block_fp8`) for load-time conversion of
     V4.1 dense linears to BF16 (`12.73 GiB` total).
  2. 3D on-the-fly MXFP4 (`int8`/`uint8` packed E2M1 + per-32 `float8_e8m0fnu` scale)
     dequantization (`dequant_mxfp4_3d`) into a single device-shared static BF16 scratch
     buffer (`StaticMxfp4ScratchPool`) right before grouped GEMM + `shared_outer` LoRA.
  3. `apply_swiglu_with_limit` matching `dsv41_ref/inference/model.py` (`swiglu_limit=10.0`:
     `up = clamp(up, -10.0, 10.0)`, `gate = clamp(gate, max=10.0)` in FP32).
  4. `FrozenMxfp4GroupedLinear`, `FrozenMxfp4ColumnParallelGroupedLinear`,
     `FrozenMxfp4RowParallelGroupedLinear`, and `FrozenMxfp4TEGroupedMLP` keeping all
     routed expert weights permanently frozen in MXFP4 (`33.62 GiB/GPU` on EP=8,
     `67.24 GiB/GPU` on EP=4) with zero optimizer state and zero persistent BF16 copies.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/macOS environments without triton
    triton = cast(Any, None)
    tl = cast(Any, None)
    _HAS_TRITON = False

MXFP4_GROUP_SIZE = 32
DEFAULT_SWIGLU_LIMIT = 10.0
_E2M1_LUT: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_LUT_CACHE: dict[torch.device, Tensor] = {}


def _get_e2m1_lut(device: torch.device) -> Tensor:
    lut = _LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
        _LUT_CACHE[device] = lut
    return lut


def _scale_to_fp32(scale: Tensor) -> Tensor:
    """Convert `float8_e8m0fnu`, `uint8` (raw E8M0), or floating scale to FP32."""
    if scale.dtype == torch.float32:
        return scale
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        return scale.float()
    if scale.dtype == torch.uint8:
        raw = scale.to(torch.float32)
        out = torch.exp2(raw - 127.0)
        return torch.where(scale == 255, torch.nan, out)
    return scale.float()


def _e8m0_raw_bytes(scale: Tensor) -> Tensor:
    """Return raw uint8 E8M0 exponent bytes for Triton kernels."""
    if scale.dtype == torch.uint8:
        return scale
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        return scale.view(torch.uint8)
    raise TypeError(
        f"Expected uint8 or float8_e8m0fnu scale for E8M0 raw bytes, got {scale.dtype}"
    )


if _HAS_TRITON:  # pragma: no cover - exercised on CUDA pods

    @triton.jit
    def _block_fp8_dequant_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        M,
        N,
        s_stride_m,
        s_stride_n,
        IS_E8M0: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        w = tl.load(w_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
        raw_s = tl.load(s_ptr + pid_m * s_stride_m + pid_n * s_stride_n)
        if IS_E8M0:
            s_u8 = raw_s.to(tl.uint8)
            scale = tl.where(
                s_u8 == 255, float("nan"), tl.exp2(s_u8.to(tl.float32) - 127.0)
            )
        else:
            scale = raw_s.to(tl.float32)
        y = w.to(tl.float32) * scale
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _decode_fp4_nibble(nibble):
        # Branchless IEEE E2M1 decode for 4-bit unsigned integer 0..15:
        #   0:0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0
        #   bit 3 is sign.
        sign = tl.where((nibble & 8) != 0, -1.0, 1.0)
        mag = nibble & 7
        exp = mag >> 1
        mant = (mag & 1).to(tl.float32)
        # subnormal (exp == 0): 0.5 * mant; normal: (1 + 0.5 * mant) * 2^(exp - 1)
        val = tl.where(
            exp == 0,
            0.5 * mant,
            (1.0 + 0.5 * mant) * tl.exp2((exp - 1).to(tl.float32)),
        )
        return sign * val

    @triton.jit
    def _mxfp4_3d_dequant_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        E,
        M,
        K,
        stride_we,
        stride_wm,
        stride_wk,
        stride_se,
        stride_sm,
        stride_sk,
        stride_oe,
        stride_om,
        stride_ok,
        BLOCK_M: tl.constexpr,
        GROUPS_K: tl.constexpr,
    ):
        # Use int64 index arithmetic so E >= 96 (e.g., EP=4 on 4xB300 where
        # E * 4608 * 5120 = 2.26e9 > INT32_MAX) never overflows!
        pid_e = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_g = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M

        # Process GROUPS_K groups of 32 elements (= 16 packed bytes per group).
        base_g = pid_g * GROUPS_K
        num_groups = K // 32
        for g_rel in tl.static_range(0, GROUPS_K):
            g = base_g + g_rel
            if g < num_groups:
                s_u8 = tl.load(
                    s_ptr + pid_e * stride_se + offs_m * stride_sm + g * stride_sk,
                    mask=mask_m,
                    other=127,
                ).to(tl.uint8)
                scale = tl.where(
                    s_u8 == 255,
                    float("nan"),
                    tl.exp2(s_u8.to(tl.float32) - 127.0),
                )
                offs_byte = g * 16 + tl.arange(0, 16).to(tl.int64)
                packed = tl.load(
                    w_ptr
                    + pid_e * stride_we
                    + offs_m[:, None] * stride_wm
                    + offs_byte[None, :] * stride_wk,
                    mask=mask_m[:, None],
                    other=0,
                ).to(tl.uint8)
                lo = _decode_fp4_nibble(packed & 0x0F) * scale[:, None]
                hi = _decode_fp4_nibble((packed >> 4) & 0x0F) * scale[:, None]

                offs_even = (g * 32) + tl.arange(0, 16).to(tl.int64) * 2
                offs_odd = offs_even + 1
                tl.store(
                    out_ptr
                    + pid_e * stride_oe
                    + offs_m[:, None] * stride_om
                    + offs_even[None, :] * stride_ok,
                    lo.to(out_ptr.dtype.element_ty),
                    mask=mask_m[:, None],
                )
                tl.store(
                    out_ptr
                    + pid_e * stride_oe
                    + offs_m[:, None] * stride_om
                    + offs_odd[None, :] * stride_ok,
                    hi.to(out_ptr.dtype.element_ty),
                    mask=mask_m[:, None],
                )


def dequant_block_fp8(
    weight: Tensor,
    scale: Tensor,
    *,
    block_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize 2D block-scaled FP8 weight (`[block_size, block_size]` tiles) to `dtype`.

    Supports both `block_size=32` (DeepSeek-V4.1 MXFP8 dense linears with `F8_E8M0`
    scales) and `block_size=128` (FP8 E4M3 with FP32 or E8M0 scales).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    M, N = weight.shape
    exp_sm = (M + block_size - 1) // block_size
    exp_sn = (N + block_size - 1) // block_size
    if tuple(scale.shape) != (exp_sm, exp_sn):
        raise ValueError(
            f"Scale shape {tuple(scale.shape)} does not match weight {tuple(weight.shape)} "
            f"with block_size={block_size} (expected {(exp_sm, exp_sn)})"
        )

    is_e8m0 = scale.dtype == torch.uint8 or (
        hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu
    )
    if (
        _HAS_TRITON and weight.is_cuda and scale.is_cuda and block_size in (32, 64, 128)
    ):  # pragma: no cover - CUDA fast path
        w_c = weight.contiguous()
        s_c = _e8m0_raw_bytes(scale).contiguous() if is_e8m0 else scale.contiguous()
        out = torch.empty((M, N), dtype=dtype, device=weight.device)
        grid = (exp_sm, exp_sn)
        _block_fp8_dequant_kernel[grid](
            w_c,
            s_c,
            out,
            M,
            N,
            s_c.stride(0),
            s_c.stride(1),
            IS_E8M0=is_e8m0,
            BLOCK_SIZE=block_size,
        )
        return out

    # Exact PyTorch reference / CPU fallback.
    w_f32 = weight.to(torch.float32)
    s_f32 = _scale_to_fp32(scale)
    s_expanded = s_f32.repeat_interleave(block_size, dim=0)[:M].repeat_interleave(
        block_size, dim=1
    )[:, :N]
    return (w_f32 * s_expanded).to(dtype)


def quant_block_fp8(
    weight: Tensor,
    *,
    block_size: int = 32,
    use_e8m0: bool = True,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D tensor into block-scaled FP8 E4M3 + E8M0 (or FP32) scales."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(weight.shape)}")
    M, N = weight.shape
    pad_m = (block_size - M % block_size) % block_size
    pad_n = (block_size - N % block_size) % block_size
    w = weight.float()
    if pad_m or pad_n:
        w = F.pad(w, (0, pad_n, 0, pad_m))
    bm = w.shape[0] // block_size
    bn = w.shape[1] // block_size
    blocks = w.view(bm, block_size, bn, block_size)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    raw_scale = amax / fp8_max
    if use_e8m0:
        # Round up to next power of 2 so all elements fit in [-fp8_max, fp8_max].
        exp = torch.ceil(torch.log2(raw_scale)).clamp(-127.0, 127.0)
        scale_f32 = torch.exp2(exp)
        scale_u8 = (exp + 127.0).to(torch.uint8)
        scale_out = (
            scale_u8.view(torch.float8_e8m0fnu)
            if hasattr(torch, "float8_e8m0fnu")
            else scale_u8
        )
    else:
        scale_f32 = raw_scale
        scale_out = raw_scale
    q = (blocks / scale_f32[:, None, :, None]).clamp(-fp8_max, fp8_max)
    q = q.reshape(bm * block_size, bn * block_size)[:M, :N].to(torch.float8_e4m3fn)
    return q.contiguous(), scale_out.contiguous()


def dequant_mxfp4_3d(
    packed: Tensor,
    scale: Tensor,
    *,
    out: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize 3D packed MXFP4 `[E, M, K//2]` + `[E, M, K//32]` -> `[E, M, K]`."""
    if packed.ndim != 3:
        raise ValueError(f"Expected 3D packed tensor, got {tuple(packed.shape)}")
    E, M, half_k = packed.shape
    K = half_k * 2
    if K % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"K={K} must be divisible by {MXFP4_GROUP_SIZE}")
    expected_scale = (E, M, K // MXFP4_GROUP_SIZE)
    if tuple(scale.shape) != expected_scale:
        raise ValueError(
            f"Scale shape {tuple(scale.shape)} != expected {expected_scale}"
        )

    if out is None:
        out = torch.empty((E, M, K), dtype=dtype, device=packed.device)
    elif tuple(out.shape) != (E, M, K):
        raise ValueError(
            f"Provided out shape {tuple(out.shape)} != expected {(E, M, K)}"
        )

    if E == 0 or M == 0 or K == 0:
        return out

    packed_u8 = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed
    if packed_u8.dtype != torch.uint8:
        raise TypeError(f"Expected int8/uint8 packed MXFP4, got {packed.dtype}")

    if (
        _HAS_TRITON and packed_u8.is_cuda and scale.is_cuda and out.is_cuda
    ):  # pragma: no cover
        w_c = packed_u8.contiguous()
        s_c = _e8m0_raw_bytes(scale).contiguous()
        block_m = 32
        groups_k = 4
        grid = (
            E,
            triton.cdiv(M, block_m),
            triton.cdiv(K // MXFP4_GROUP_SIZE, groups_k),
        )
        _mxfp4_3d_dequant_kernel[grid](
            w_c,
            s_c,
            out,
            E,
            M,
            K,
            w_c.stride(0),
            w_c.stride(1),
            w_c.stride(2),
            s_c.stride(0),
            s_c.stride(1),
            s_c.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_M=block_m,
            GROUPS_K=groups_k,
        )
        return out

    # Exact PyTorch reference / CPU fallback.
    lut = _get_e2m1_lut(packed_u8.device)
    lo = lut[(packed_u8 & 0x0F).to(torch.long)]
    hi = lut[((packed_u8 >> 4) & 0x0F).to(torch.long)]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(
        E, M, K // MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE
    )
    s_f32 = _scale_to_fp32(scale).unsqueeze(-1)
    dequant = (unpacked * s_f32).reshape(E, M, K).to(out.dtype)
    out.copy_(dequant)
    return out


def dequant_mxfp4_2d(
    packed: Tensor,
    scale: Tensor,
    *,
    out: Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize 2D packed MXFP4 `[M, K//2]` + `[M, K//32]` -> `[M, K]`."""
    if packed.ndim != 2:
        raise ValueError(f"Expected 2D packed tensor, got {tuple(packed.shape)}")
    out_3d = out.unsqueeze(0) if out is not None else None
    return dequant_mxfp4_3d(
        packed.unsqueeze(0),
        scale.unsqueeze(0),
        out=out_3d,
        dtype=dtype,
    ).squeeze(0)


def quant_mxfp4(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize a 2D or 3D floating tensor to packed MXFP4 (`uint8`) + E8M0 scales.

    Used by CPU/GPU unit tests to synthesize exact MXFP4 expert fixtures.
    """
    if weight.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor, got {tuple(weight.shape)}")
    K = weight.shape[-1]
    if K % MXFP4_GROUP_SIZE != 0:
        raise ValueError(f"Last dim {K} must be divisible by {MXFP4_GROUP_SIZE}")
    leading = weight.shape[:-1]
    groups = weight.float().reshape(*leading, K // MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-12)
    # E2M1 max magnitude is 6.0; choose power-of-2 scale so amax / scale <= 6.0.
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    scale_f32 = torch.exp2(exp)
    scale_u8 = (exp + 127.0).to(torch.uint8)
    scale_out = (
        scale_u8.view(torch.float8_e8m0fnu)
        if hasattr(torch, "float8_e8m0fnu")
        else scale_u8
    )

    scaled = groups / scale_f32.unsqueeze(-1)
    lut = _get_e2m1_lut(weight.device)
    # Nearest E2M1 code (preferring +0 over -0 by excluding index 8 when breaking ties).
    pos_lut = lut[:8]
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    idx = (mag.unsqueeze(-1) - pos_lut).abs().argmin(dim=-1).to(torch.uint8)
    codes = torch.where(idx == 0, torch.zeros_like(idx), (sign << 3) | idx)
    codes = codes.reshape(*leading, K // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    return packed, scale_out.contiguous()


_SWIGLU_TOKEN_CHUNK = 4096


class _SwiGLUWithLimitFn(torch.autograd.Function):
    """Chunked FP32 clamped SwiGLU (+ optional router prob scaling) for low peak HBM."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        limit: float,
        probs: Tensor | None,
    ) -> Tensor:
        leading = x.shape[:-1]
        two_h = x.shape[-1]
        half = two_h // 2
        x_2d = x.reshape(-1, two_h)
        n_tok = x_2d.shape[0]
        p_1d = probs.reshape(-1) if probs is not None else None
        out = x.new_empty((n_tok, half))
        for i0 in range(0, n_tok, _SWIGLU_TOKEN_CHUNK):
            i1 = min(i0 + _SWIGLU_TOKEN_CHUNK, n_tok)
            chunk = x_2d[i0:i1]
            g = chunk[:, :half].float().clamp(max=limit)
            u = chunk[:, half:].float().clamp(-limit, limit)
            y = F.silu(g) * u
            if p_1d is not None:
                y = y * p_1d[i0:i1].float().unsqueeze(-1)
            out[i0:i1] = y.to(x.dtype)
        ctx.limit = limit
        ctx.has_probs = probs is not None
        if probs is not None:
            ctx.save_for_backward(x, probs)
        else:
            ctx.save_for_backward(x)
        return out.view(*leading, half)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None, Tensor | None]:
        grad_out: Tensor = grad_outputs[0]
        if ctx.has_probs:
            x, probs = ctx.saved_tensors
            p_1d: Tensor | None = probs.reshape(-1)
        else:
            (x,) = ctx.saved_tensors
            probs = None
            p_1d = None
        limit: float = ctx.limit
        two_h = x.shape[-1]
        half = two_h // 2
        x_2d = x.reshape(-1, two_h)
        g_2d = grad_out.reshape(-1, half)
        n_tok = x_2d.shape[0]

        dx_2d = torch.empty_like(x_2d) if ctx.needs_input_grad[0] else None
        dp_1d = (
            torch.empty_like(p_1d)
            if (p_1d is not None and ctx.needs_input_grad[2])
            else None
        )
        for i0 in range(0, n_tok, _SWIGLU_TOKEN_CHUNK):
            i1 = min(i0 + _SWIGLU_TOKEN_CHUNK, n_tok)
            chunk = x_2d[i0:i1]
            g_raw = chunk[:, :half].float()
            u_raw = chunk[:, half:].float()
            g_c = g_raw.clamp(max=limit)
            u_c = u_raw.clamp(-limit, limit)
            sig = torch.sigmoid(g_c)
            silu_g = g_c * sig
            dy = g_2d[i0:i1].float()
            if dp_1d is not None:
                dp_1d[i0:i1] = (dy * (silu_g * u_c)).sum(dim=-1).to(dp_1d.dtype)
            if dx_2d is not None:
                dy_p = (
                    dy * p_1d[i0:i1].float().unsqueeze(-1) if p_1d is not None else dy
                )
                dsilu = sig * (1.0 + g_c * (1.0 - sig))
                dg = (dy_p * u_c * dsilu) * (g_raw <= limit)
                du = (dy_p * silu_g) * ((u_raw >= -limit) & (u_raw <= limit))
                dx_2d[i0:i1, :half] = dg.to(x.dtype)
                dx_2d[i0:i1, half:] = du.to(x.dtype)
        dx = dx_2d.view_as(x) if dx_2d is not None else None
        dp = dp_1d.view_as(probs) if (dp_1d is not None and probs is not None) else None
        return dx, None, dp


def apply_swiglu_with_limit(
    x: Tensor,
    *,
    limit: float = DEFAULT_SWIGLU_LIMIT,
    probs: Tensor | None = None,
) -> Tensor:
    """DeepSeek-V4.1 clamped SwiGLU in FP32 (`gate <= limit`, `|up| <= limit`).

    Matches `dsv41_ref/inference/model.py:828-837`:
      - `gate, up = x.chunk(2, dim=-1)`
      - `gate = gate.float().clamp(max=limit)`
      - `up = up.float().clamp(-limit, limit)`
      - `return (F.silu(gate) * up * probs).to(x.dtype)`
    Uses chunked FP32 execution (`_SWIGLU_TOKEN_CHUNK = 4096`) to avoid huge
    temporary FP32 buffers on large MoE microbatches.
    """
    return cast(Tensor, _SwiGLUWithLimitFn.apply(x, float(limit), probs))


class StaticMxfp4ScratchPool:
    """Single reusable flat BF16 scratch buffer per device for on-the-fly MXFP4 dequant.

    Because `fc1` and `fc2` grouped GEMMs never overlap within a single microbatch
    forward or backward pass, reusing one flat buffer sized to `max(fc1, fc2)` keeps
    dequant scratch HBM at `2.11 GiB/GPU` (EP=8) or `4.22 GiB/GPU` (EP=4).
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple[torch.device, torch.dtype], Tensor] = {}

    def get(
        self,
        shape: tuple[int, int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        numel = shape[0] * shape[1] * shape[2]
        key = (device, dtype)
        buf = self._buffers.get(key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty(numel, dtype=dtype, device=device)
            self._buffers[key] = buf
        return buf[:numel].view(shape)

    def clear(self) -> None:
        self._buffers.clear()


_MXFP4_SCRATCH_POOL = StaticMxfp4ScratchPool()


def get_mxfp4_scratch_pool() -> StaticMxfp4ScratchPool:
    return _MXFP4_SCRATCH_POOL


def _grouped_gemm_forward(
    x: Tensor,
    w_bf16: Tensor,
    batch_sizes: list[int],
    *,
    trans_b: bool,
    grad: bool = False,
) -> Tensor:
    """Execute BF16 grouped GEMM via TransformerEngine CUTLASS on CUDA (or PyTorch loop on CPU)."""
    num_gemms = int(w_bf16.shape[0])
    out_dim = int(w_bf16.shape[1] if trans_b else w_bf16.shape[2])
    total_rows = int(x.shape[0])
    if total_rows == 0 or not any(batch_sizes):
        return x.new_zeros((total_rows, out_dim))

    if x.is_cuda and x.dtype == torch.bfloat16:  # pragma: no cover - CUDA fast path
        from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm

        x_contig = x.contiguous()
        out = torch.empty((total_rows, out_dim), device=x.device, dtype=x.dtype)
        w_list = list(w_bf16.unbind(0))
        x_list = list(torch.split(x_contig, batch_sizes, dim=0))
        out_list = list(torch.split(out, batch_sizes, dim=0))
        general_grouped_gemm(
            w_list,
            x_list,
            out_list,
            [None] * num_gemms,
            x.dtype,
            layout="TN" if trans_b else "NN",
            m_splits=batch_sizes,
            grad=grad,
            single_output=False,
        )
        return out

    # Exact PyTorch path for CPU and FP32 parity tests.
    out = x.new_empty((total_rows, out_dim))
    offset = 0
    for e_idx, cnt in enumerate(batch_sizes):
        if cnt == 0:
            continue
        end = offset + cnt
        w_e = w_bf16[e_idx]
        torch.matmul(x[offset:end], w_e.t() if trans_b else w_e, out=out[offset:end])
        offset = end
    return out


class _FrozenMxfp4GroupedGemmFn(torch.autograd.Function):
    """Autograd-safe grouped GEMM with on-the-fly MXFP4 dequant for frozen weights.

    Saves ONLY the activation `x` and tiny integer `batch_sizes` for backward; the
    3D BF16 dequantized weights are recomputed into the static scratch pool during
    backward dgrad, keeping persistent BF16 weight HBM strictly at 0 bytes.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        packed_mxfp4: Tensor,
        scale_e8m0: Tensor,
        batch_sizes: tuple[int, ...],
    ) -> Tensor:
        E, M, half_k = packed_mxfp4.shape
        K = half_k * 2
        w_bf16 = _MXFP4_SCRATCH_POOL.get((E, M, K), device=x.device, dtype=x.dtype)
        dequant_mxfp4_3d(packed_mxfp4, scale_e8m0, out=w_bf16, dtype=x.dtype)
        out = _grouped_gemm_forward(x, w_bf16, list(batch_sizes), trans_b=True)
        ctx.save_for_backward(packed_mxfp4, scale_e8m0)
        ctx.batch_sizes = batch_sizes
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0]
        packed_mxfp4, scale_e8m0 = ctx.saved_tensors
        batch_sizes: tuple[int, ...] = ctx.batch_sizes
        E, M, half_k = packed_mxfp4.shape
        K = half_k * 2
        w_bf16 = _MXFP4_SCRATCH_POOL.get(
            (E, M, K), device=grad_out.device, dtype=ctx.x_dtype
        )
        dequant_mxfp4_3d(packed_mxfp4, scale_e8m0, out=w_bf16, dtype=ctx.x_dtype)
        dx = _grouped_gemm_forward(
            grad_out.to(ctx.x_dtype),
            w_bf16,
            list(batch_sizes),
            trans_b=False,
            grad=True,
        )
        return dx, None, None, None


class FrozenMxfp4GroupedLinear(nn.Module):
    """Frozen 3D MXFP4 grouped linear with per-expert buffer views for Bridge loading.

    Matches `glm53`'s `FrozenFp8GroupedLinear` contract so Megatron LoRA wrappers
    (`MLPExpertsLinearFC1LoRA` / `MLPExpertsLinearFC2LoRA` with `shared_outer`) wrap
    this module directly without any persistent BF16 weight storage.
    """

    _weight_mxfp4: Tensor
    _scale_e8m0: Tensor

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        parallel_mode: str = "column",
        is_expert: bool = True,
        tp_group: Any | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if input_size % MXFP4_GROUP_SIZE != 0:
            raise ValueError(
                f"input_size={input_size} must be divisible by {MXFP4_GROUP_SIZE}"
            )
        self.num_gemms = int(num_gemms)
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.parallel_mode = parallel_mode
        self.in_features = self.input_size
        self.out_features = self.output_size
        self.is_expert = bool(is_expert)
        self.tp_group = tp_group
        self.compute_dtype = compute_dtype

        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        self.register_buffer(
            "_weight_mxfp4",
            torch.zeros(
                (self.num_gemms, self.output_size, self.input_size // 2),
                dtype=torch.uint8,
                device=device,
            ),
            persistent=True,
        )
        self.register_buffer(
            "_scale_e8m0",
            torch.full(
                (self.num_gemms, self.output_size, self.input_size // MXFP4_GROUP_SIZE),
                127,
                dtype=torch.uint8,
                device=device,
            ).view(scale_dtype),
            persistent=True,
        )
        self._refresh_expert_views()

    def _refresh_expert_views(self) -> None:
        w = self._weight_mxfp4
        s = self._scale_e8m0
        partition_dim = 0 if self.parallel_mode == "column" else 1
        for idx in range(self.num_gemms):
            w_view = w[idx]
            s_view = s[idx]
            setattr(w_view, "is_expert", self.is_expert)
            setattr(s_view, "is_expert", self.is_expert)
            setattr(w_view, "partition_dim", partition_dim)
            setattr(s_view, "partition_dim", partition_dim)
            setattr(w_view, "_art_paired_scale_e8m0", s_view)
            self._buffers[f"weight{idx}"] = w_view
            self._buffers[f"scale{idx}"] = s_view

    def backward_dw(self) -> None:
        return None

    def _apply(
        self, fn: Callable[[Tensor], Tensor], recurse: bool = True
    ) -> FrozenMxfp4GroupedLinear:
        """Preserve uint8 / float8_e8m0fnu dtypes across `.bfloat16()` / `.float()` calls."""
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        w_orig = self._weight_mxfp4
        s_orig = self._scale_e8m0
        probe = fn(torch.empty(0, dtype=torch.bfloat16, device=w_orig.device))
        target_device = probe.device
        if w_orig.device != target_device:
            self._buffers["_weight_mxfp4"] = (
                torch.zeros(w_orig.shape, dtype=torch.uint8, device=target_device)
                if w_orig.is_meta
                else w_orig.to(device=target_device)
            )
            self._buffers["_scale_e8m0"] = (
                torch.full(
                    s_orig.shape, 127, dtype=torch.uint8, device=target_device
                ).view(scale_dtype)
                if s_orig.is_meta
                else s_orig.to(device=target_device)
            )
            self._refresh_expert_views()
        if recurse:
            for child in self.children():
                child._apply(fn, recurse=True)
        return self

    def load_expert_mxfp4(
        self,
        local_idx: int,
        packed: Tensor,
        scale: Tensor,
        *,
        row_slice: slice | None = None,
    ) -> None:
        """Copy one local expert's MXFP4 packed weight + E8M0 scale into the 3D store."""
        p_u8 = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed
        if p_u8.dtype != torch.uint8:
            raise TypeError(f"Expected int8/uint8 packed MXFP4, got {packed.dtype}")
        w = self._weight_mxfp4
        s = self._scale_e8m0
        if row_slice is None:
            w[local_idx].copy_(p_u8.to(device=w.device))
            s[local_idx].view(torch.uint8).copy_(
                _e8m0_raw_bytes(scale).to(device=s.device)
            )
        else:
            w[local_idx, row_slice].copy_(p_u8.to(device=w.device))
            s[local_idx, row_slice].view(torch.uint8).copy_(
                _e8m0_raw_bytes(scale).to(device=s.device)
            )

    def dequantize_all(self, dtype: torch.dtype = torch.bfloat16) -> Tensor:
        """Dequantize all local experts into a newly allocated BF16 tensor (for tests)."""
        return dequant_mxfp4_3d(
            self._weight_mxfp4,
            self._scale_e8m0,
            dtype=dtype,
        )

    def forward(
        self,
        x: Tensor,
        tokens_per_expert: list[int] | Tensor,
    ) -> tuple[Tensor, None]:
        if isinstance(tokens_per_expert, Tensor):
            batch_sizes = tuple(int(v) for v in tokens_per_expert.tolist())
        else:
            batch_sizes = tuple(int(v) for v in tokens_per_expert)
        if len(batch_sizes) != self.num_gemms:
            raise ValueError(
                f"tokens_per_expert length {len(batch_sizes)} != num_gemms {self.num_gemms}"
            )
        out = cast(
            Tensor,
            _FrozenMxfp4GroupedGemmFn.apply(
                x,
                self._weight_mxfp4,
                self._scale_e8m0,
                batch_sizes,
            ),
        )
        return out, None


class FrozenMxfp4ColumnParallelGroupedLinear(FrozenMxfp4GroupedLinear):
    """Column-parallel (`fc1`: `[2*I, D]`) frozen MXFP4 grouped linear."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size,
            output_size=output_size,
            parallel_mode="column",
            device=device,
        )


class FrozenMxfp4RowParallelGroupedLinear(FrozenMxfp4GroupedLinear):
    """Row-parallel (`fc2`: `[D, I]`) frozen MXFP4 grouped linear."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size,
            output_size=output_size,
            parallel_mode="row",
            device=device,
        )


class FrozenMxfp4TEGroupedMLP(nn.Module):
    """Frozen MXFP4 routed-expert MLP with `swiglu_limit=10.0` FP32 clamping.

    Exposes `.linear_fc1`, `.linear_fc2`, and `.num_local_experts` matching Megatron's
    `TEGroupedMLP` interface so `MLPExpertsLinearFC1LoRA` (`fused_gate_up=False`) and
    `MLPExpertsLinearFC2LoRA` attach with `LoraLayout(expert="shared_outer")` cleanly.
    """

    def __init__(
        self,
        num_local_experts: int,
        hidden_size: int,
        moe_intermediate_size: int,
        *,
        swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.num_local_experts = int(num_local_experts)
        self.hidden_size = int(hidden_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.swiglu_limit = float(swiglu_limit)
        self.linear_fc1: nn.Module = FrozenMxfp4ColumnParallelGroupedLinear(
            num_gemms=self.num_local_experts,
            input_size=self.hidden_size,
            output_size=2 * self.moe_intermediate_size,
            device=device,
        )
        self.linear_fc2: nn.Module = FrozenMxfp4RowParallelGroupedLinear(
            num_gemms=self.num_local_experts,
            input_size=self.moe_intermediate_size,
            output_size=self.hidden_size,
            device=device,
        )

    def forward(
        self,
        permuted_local_hidden_states: Tensor,
        tokens_per_expert: list[int] | Tensor,
        permuted_probs: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        fc1_out, _ = self.linear_fc1(permuted_local_hidden_states, tokens_per_expert)
        act = apply_swiglu_with_limit(
            fc1_out, limit=self.swiglu_limit, probs=permuted_probs
        )
        fc2_out, _ = self.linear_fc2(act, tokens_per_expert)
        return fc2_out, None


def _expert_tp_group(tp_group: Any | None, pg_collection: Any | None) -> Any | None:
    if tp_group is not None or pg_collection is None:
        return tp_group
    return getattr(pg_collection, "expt_tp", None)


class FrozenMxfp4MegatronColumnParallelGroupedLinear(FrozenMxfp4GroupedLinear):
    """Column-parallel (`fc1`) frozen MXFP4 grouped linear matching Megatron TE constructor."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any = None,
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        device: torch.device | str | None = None,
        **_: Any,
    ) -> None:
        del config
        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = (
            int(tp_group.size())
            if tp_group is not None and hasattr(tp_group, "size")
            else 1
        )
        if output_size % etp_size != 0:
            raise ValueError(
                f"FrozenMxfp4MegatronColumnParallelGroupedLinear output_size ({output_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size,
            output_size=output_size // etp_size,
            parallel_mode="column",
            is_expert=is_expert,
            tp_group=tp_group,
            device=device,
        )


class FrozenMxfp4MegatronRowParallelGroupedLinear(FrozenMxfp4GroupedLinear):
    """Row-parallel (`fc2`) frozen MXFP4 grouped linear matching Megatron TE constructor."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        config: Any = None,
        tp_group: Any | None = None,
        is_expert: bool = True,
        pg_collection: Any | None = None,
        device: torch.device | str | None = None,
        **_: Any,
    ) -> None:
        del config
        tp_group = _expert_tp_group(tp_group, pg_collection)
        etp_size = (
            int(tp_group.size())
            if tp_group is not None and hasattr(tp_group, "size")
            else 1
        )
        if input_size % etp_size != 0:
            raise ValueError(
                f"FrozenMxfp4MegatronRowParallelGroupedLinear input_size ({input_size}) "
                f"not divisible by ETP ({etp_size})."
            )
        super().__init__(
            num_gemms=num_gemms,
            input_size=input_size // etp_size,
            output_size=output_size,
            parallel_mode="row",
            is_expert=is_expert,
            tp_group=tp_group,
            device=device,
        )


_MEGATRON_MXFP4_TE_GROUPED_MLP_CLS: type[Any] | None = None


def get_frozen_mxfp4_megatron_te_grouped_mlp_cls() -> type[Any]:
    """Return a `TEGroupedMLP` subclass storing routed experts in frozen MXFP4 + E8M0.

    Built lazily so macOS/CPU environments without `megatron.core` can still import
    this module cleanly. On GPU nodes with `megatron.core`, plugs directly into
    Megatron `MoELayer` (supporting HybridEP, `RouterReplay`, and `MLPExpertsLinearFC*LoRA`).
    """
    global _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS
    if _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS is not None:
        return _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS

    from copy import copy as _copy

    from megatron.core.transformer.moe.experts import TEGroupedMLP

    class FrozenMxfp4MegatronTEGroupedMLP(TEGroupedMLP):
        """`TEGroupedMLP` subclass storing routed experts in frozen MXFP4 + E8M0."""

        def __init__(
            self,
            num_local_experts: int,
            config: Any,
            submodules: Any,
            pg_collection: Any | None = None,
            name: str | None = None,
        ) -> None:
            mxfp4_submodules = _copy(submodules)
            mxfp4_submodules.linear_fc1 = FrozenMxfp4MegatronColumnParallelGroupedLinear
            mxfp4_submodules.linear_fc2 = FrozenMxfp4MegatronRowParallelGroupedLinear
            super().__init__(
                num_local_experts,
                config,
                mxfp4_submodules,
                pg_collection=pg_collection,
                name=name,
            )
            self.dsv41_swiglu_limit = float(
                getattr(
                    config,
                    "dsv41_swiglu_limit",
                    getattr(config, "activation_func_clamp_value", DEFAULT_SWIGLU_LIMIT)
                    or DEFAULT_SWIGLU_LIMIT,
                )
            )

        def forward(
            self,
            permuted_local_hidden_states: Tensor,
            tokens_per_expert: Tensor,
            permuted_probs: Tensor | None = None,
        ) -> tuple[Tensor, Tensor | None]:
            fc1_out, _ = self.linear_fc1(
                permuted_local_hidden_states, tokens_per_expert
            )
            act = apply_swiglu_with_limit(
                fc1_out,
                limit=self.dsv41_swiglu_limit,
                probs=permuted_probs,
            )
            fc2_out, bias = self.linear_fc2(act, tokens_per_expert)
            return fc2_out, bias

    _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS = FrozenMxfp4MegatronTEGroupedMLP
    return _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS


__all__ = [
    "DEFAULT_SWIGLU_LIMIT",
    "FrozenMxfp4ColumnParallelGroupedLinear",
    "FrozenMxfp4GroupedLinear",
    "FrozenMxfp4MegatronColumnParallelGroupedLinear",
    "FrozenMxfp4MegatronRowParallelGroupedLinear",
    "FrozenMxfp4RowParallelGroupedLinear",
    "FrozenMxfp4TEGroupedMLP",
    "MXFP4_GROUP_SIZE",
    "StaticMxfp4ScratchPool",
    "apply_swiglu_with_limit",
    "dequant_block_fp8",
    "dequant_mxfp4_2d",
    "dequant_mxfp4_3d",
    "get_frozen_mxfp4_megatron_te_grouped_mlp_cls",
    "get_mxfp4_scratch_pool",
    "quant_block_fp8",
    "quant_mxfp4",
]
