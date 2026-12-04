"""Blockwise [128, 128] FP8 E4M3 + FP32 scale_inv dequantization for GLM-5.3-Flash.

GLM-5.3-Flash stores routed experts, shared experts, dense MLPs, and MLA projections
in blockwise FP8 (`float8_e4m3fn`) with `float32` `weight_scale_inv` of shape
`[ceil(M / 128), ceil(N / 128)]` where `W_bf16 = (W_fp8.float() * S_inv).to(bf16)`.

For memory-efficient LoRA training on 8xH200 and 4xB300, routed experts (304.4B params =
567 GiB BF16 -> 283.5 GiB FP8) remain frozen in FP8 and are materialized on-the-fly into
a single reused BF16 scratch buffer (~1.12 GiB on EP=8, ~2.25 GiB on EP=4) right before
grouped GEMM (~0.46 ms fc1 / ~0.35 ms fc2 on B300).
"""

from __future__ import annotations

from typing import Any

import torch

triton: Any
_fp8_block128_dequant_3d_kernel: Any
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fp8_block128_dequant_3d_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        M,
        N,
        stride_we,
        stride_wm,
        stride_wn,
        stride_se,
        stride_sm,
        stride_sn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_n = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        scale = tl.load(
            s_ptr
            + pid_e * stride_se
            + (pid_m * BLOCK_M // 128) * stride_sm
            + (pid_n * BLOCK_N // 128) * stride_sn
        )
        weight = tl.load(
            w_ptr
            + pid_e * stride_we
            + offs_m[:, None] * stride_wm
            + offs_n[None, :] * stride_wn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        out = (weight * scale).to(tl.bfloat16)
        tl.store(
            out_ptr + pid_e * (M * N) + offs_m[:, None] * N + offs_n[None, :],
            out,
            mask=mask,
        )

    _HAS_TRITON = True
except ModuleNotFoundError:
    triton = None
    _fp8_block128_dequant_3d_kernel = None
    _HAS_TRITON = False


def dequant_block128_fp8_3d(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize `[E, M, N]` blockwise-[128,128] FP8 E4M3 weights with FP32 `scale_inv` to BF16."""
    if weight_fp8.ndim != 3 or scale_inv.ndim != 3:
        raise ValueError(
            f"Expected 3D weight and scale_inv, got {tuple(weight_fp8.shape)} and {tuple(scale_inv.shape)}."
        )
    if weight_fp8.dtype is not torch.float8_e4m3fn:
        raise TypeError(f"Expected float8_e4m3fn weight, got {weight_fp8.dtype}.")
    e_dim, m_dim, n_dim = weight_fp8.shape
    expected_scale = (e_dim, (m_dim + 127) // 128, (n_dim + 127) // 128)
    if tuple(scale_inv.shape) != expected_scale:
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} does not match expected {expected_scale}."
        )
    if not weight_fp8.is_cuda:
        s_full = (
            scale_inv.float()
            .repeat_interleave(128, dim=1)
            .repeat_interleave(128, dim=2)[:, :m_dim, :n_dim]
        )
        res = (weight_fp8.float() * s_full).to(torch.bfloat16)
        if out is not None:
            out.copy_(res)
            return out
        return res

    if triton is None or _fp8_block128_dequant_3d_kernel is None:
        raise RuntimeError("triton is required for CUDA blockwise FP8 dequantization.")
    w = weight_fp8.contiguous()
    s = scale_inv.to(device=w.device, dtype=torch.float32).contiguous()
    if out is None:
        out = torch.empty((e_dim, m_dim, n_dim), device=w.device, dtype=torch.bfloat16)
    grid = (e_dim, triton.cdiv(m_dim, 128), triton.cdiv(n_dim, 128))
    _fp8_block128_dequant_3d_kernel[grid](
        w,
        s,
        out,
        m_dim,
        n_dim,
        *w.stride(),
        *s.stride(),
        BLOCK_M=128,
        BLOCK_N=128,
        num_warps=8,
    )
    return out


def dequant_block128_fp8_2d(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
) -> torch.Tensor:
    """Dequantize a 2D `[M, N]` blockwise-[128,128] FP8 E4M3 weight to BF16."""
    if weight_fp8.ndim != 2 or scale_inv.ndim != 2:
        raise ValueError(
            f"Expected 2D weight and scale_inv, got {tuple(weight_fp8.shape)} and {tuple(scale_inv.shape)}."
        )
    return dequant_block128_fp8_3d(
        weight_fp8.unsqueeze(0),
        scale_inv.unsqueeze(0),
    ).squeeze(0)


def quant_block128_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., M, N]` (`M, N % 128 == 0`) to blockwise-[128,128] FP8 E4M3 + FP32 scale_inv."""
    orig_shape = weight.shape
    m_dim, n_dim = int(orig_shape[-2]), int(orig_shape[-1])
    if m_dim % 128 != 0 or n_dim % 128 != 0:
        raise ValueError(
            f"quant_block128_fp8 requires dims divisible by 128, got {tuple(orig_shape)}."
        )
    blocked = weight.float().reshape(
        *orig_shape[:-2], m_dim // 128, 128, n_dim // 128, 128
    )
    amax = blocked.abs().amax(dim=(-3, -1)).clamp_min(1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    quantized = (
        (blocked / scale_inv.unsqueeze(-1).unsqueeze(-3))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(*orig_shape)
    )
    return quantized.contiguous(), scale_inv.contiguous()


class StaticFp8ScratchPool:
    """Per-device static reusable BF16 scratch buffer for on-the-fly FP8 expert dequant."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[torch.device, tuple[int, int, int]], torch.Tensor] = {}

    def get(self, shape: tuple[int, int, int], *, device: torch.device) -> torch.Tensor:
        key = (device, shape)
        buf = self._bufs.get(key)
        if buf is None:
            buf = torch.empty(shape, device=device, dtype=torch.bfloat16)
            self._bufs[key] = buf
        return buf
