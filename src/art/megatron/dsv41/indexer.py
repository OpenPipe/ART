"""Dual RoPE, optional STE fake-quant, and V4.1 two-level Indexer for DeepSeek-V4.1-Flash.

Faithfully matches `dsv41_ref/inference/model.py`:
  - Dual RoPE:
      * `compress_ratio == 0` -> plain RoPE (`theta=10000.0`, no YaRN)
      * `compress_ratio in {1, 2}` -> YaRN (`compress_rope_theta=160000.0`,
        `factor=16`, `beta_fast=32`, `beta_slow=1`, `orig=65536`)
      * Inverse RoPE on `o[..., -64:]` after sparse attention.
  - NO Hadamard `rotate_activation`, NO separate indexer compressor.
  - Pre-RoPE compressor latent feeds `k = k_norm(wk(latent))` -> RoPE on `[-64:]`,
    shared in per-forward `Dsv41SharedContext` across downstream index-source layers
    (`24, 28, 32, 36` reuse layer `20`'s `index_k`).
  - Two-level candidate block selection at `candidate_source_layer_id = 20`:
    `select_candidate_blocks` (pad to multiple of 8 with `-inf`, max-pool over 8,
    pin newest reachable block to `+inf`, top `2048` blocks `> -inf`), shared with
    `24, 28, 32, 36`, with strict zero cross-sequence leakage for packed / prefix-tree
    batches.
  - Optional `ART_DSV41_FAKE_QUANT=0|1` (default `0`) STE fake-quant helpers.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.dsv41.mxfp4_experts import _get_e2m1_lut

DSV41_FAKE_QUANT_ENV = "ART_DSV41_FAKE_QUANT"
DSV41_ZERO_D2H_SYNC_ENV = "ART_DSV41_ZERO_D2H_SYNC"
DSV41_SHARED_CSA2_PLAN_ENV = "ART_DSV41_SHARED_CSA2_PLAN"
DSV41_FUSED_DUAL_ROPE_ENV = "ART_DSV41_FUSED_DUAL_ROPE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def _env_flag_enabled(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in _TRUTHY:
        return True
    if val in _FALSY:
        return False
    return default


def dsv41_fake_quant_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return _env_flag_enabled(DSV41_FAKE_QUANT_ENV, default=False)


def dsv41_zero_d2h_sync_enabled() -> bool:
    """Toggle elimination of per-layer D2H syncs (default ON; set `0` to disable)."""
    return _env_flag_enabled(DSV41_ZERO_D2H_SYNC_ENV, default=True)


def dsv41_shared_csa2_plan_enabled() -> bool:
    """Toggle shared CSA2 sparse-index plan + AC recompute replay + int32 sort (default ON)."""
    return _env_flag_enabled(DSV41_SHARED_CSA2_PLAN_ENV, default=True)


def dsv41_fused_dual_rope_enabled() -> bool:
    """Toggle fused Triton Dual-RoPE / Inverse-RoPE kernels on CUDA (default ON)."""
    return _env_flag_enabled(DSV41_FUSED_DUAL_ROPE_ENV, default=True)


def ste_fp8_ue8m0_act_quant(x: Tensor, block_size: int = 32) -> Tensor:
    """Per-block UE8M0 FP8 E4M3 activation fake-quant with Straight-Through Estimator."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by {block_size}")
    with torch.no_grad():
        orig_shape = x.shape
        blocks = x.float().reshape(-1, block_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        exp = torch.ceil(torch.log2(amax / fp8_max)).clamp(-127.0, 127.0)
        scale = torch.exp2(exp)
        q = (blocks / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        deq = (q.float() * scale).reshape(orig_shape).to(x.dtype)
    return x + (deq - x).detach()


def ste_fp4_act_quant(
    x: Tensor,
    block_size: int = 32,
    *,
    scale_fmt: str = "ue8m0",
) -> Tensor:
    """Per-block FP4 E2M1 activation fake-quant (`ue8m0` or `e4m3fn` scale) with STE."""
    if x.shape[-1] % block_size != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by {block_size}")
    with torch.no_grad():
        orig_shape = x.shape
        blocks = x.float().reshape(-1, block_size)
        amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        if scale_fmt == "ue8m0":
            exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
            scale = torch.exp2(exp)
        else:
            fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
            scale = (amax / 6.0).clamp(1e-12, fp8_max).to(torch.float8_e4m3fn).float()
            scale = scale.clamp_min(1e-12)
        scaled = blocks / scale
        lut = _get_e2m1_lut(x.device)
        pos_lut = lut[:8]
        sign = torch.where(scaled < 0, -1.0, 1.0)
        idx = (scaled.abs().unsqueeze(-1) - pos_lut).abs().argmin(dim=-1)
        q_val = sign * pos_lut[idx]
        deq = (q_val * scale).reshape(orig_shape).to(x.dtype)
    return x + (deq - x).detach()


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_seq_len: int,
) -> float:
    return (
        dim
        * math.log(max_seq_len / (num_rotations * 2.0 * math.pi))
        / (2.0 * math.log(base))
    )


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_seq_len: int,
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_seq_len))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_seq_len))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_factor(
    min_val: float,
    max_val: float,
    dim: int,
    device: torch.device,
) -> Tensor:
    if min_val == max_val:
        max_val += 0.001
    linear_func = (torch.arange(dim, dtype=torch.float32, device=device) - min_val) / (
        max_val - min_val
    )
    return torch.clamp(linear_func, 0.0, 1.0)


def compute_dsv41_inv_freqs(
    *,
    rope_dim: int,
    base: float,
    max_position_embeddings: int,
    original_seq_len: int,
    rope_factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> Tensor:
    """Compute FP32 inverse RoPE frequencies `[rope_dim // 2]`.

    Matches `dsv41_ref/inference/model.py:249-271`:
      - Plain RoPE when `original_seq_len <= 0` or `max_position_embeddings <= original_seq_len`
      - YaRN frequency blending otherwise.
    """
    freqs = 1.0 / (
        base
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    if max_position_embeddings > original_seq_len > 0:
        low, high = _yarn_find_correction_range(
            beta_fast, beta_slow, rope_dim, base, original_seq_len
        )
        smooth = 1.0 - _yarn_linear_ramp_factor(low, high, rope_dim // 2, device)
        freqs = freqs / rope_factor * (1.0 - smooth) + freqs * smooth
    return freqs


def compute_dsv41_rope_cos_sin(
    positions: Tensor,
    inv_freqs: Tensor,
) -> tuple[Tensor, Tensor]:
    """Evaluate `(cos, sin)` in FP32 for arbitrary integer `positions` `[...]`."""
    angles = (
        positions.to(dtype=torch.float32, device=inv_freqs.device).unsqueeze(-1)
        * inv_freqs
    )
    return torch.cos(angles), torch.sin(angles)


def _apply_dsv41_rope_torch(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    inverse: bool = False,
) -> Tensor:
    """Reference FP32 interleaved complex RoPE (or inverse) on `x[..., rope_dim]`."""
    dtype = x.dtype
    x_f = x.float().view(*x.shape[:-1], -1, 2)
    x_even = x_f[..., 0]
    x_odd = x_f[..., 1]
    c = cos
    s = -sin if inverse else sin
    while c.ndim < x_even.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(dtype)


def _apply_dsv41_partial_rope_torch(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    rope_dim: int,
    inverse: bool = False,
) -> Tensor:
    """Reference partial RoPE passing through `x[..., :-rope_dim]` and rotating `x[..., -rope_dim:]`."""
    if rope_dim <= 0:
        return x
    if rope_dim == x.shape[-1]:
        return _apply_dsv41_rope_torch(x, cos, sin, inverse=inverse)
    x_nope = x[..., :-rope_dim]
    x_pe = _apply_dsv41_rope_torch(x[..., -rope_dim:], cos, sin, inverse=inverse)
    return torch.cat((x_nope, x_pe), dim=-1)


_triton: Any = None
_tl: Any = None
_libdevice: Any = None
_TRITON_DUAL_ROPE_KERNEL: Any = None
_TRITON_NEXT_POW2: Any = None
_TRITON_CDIV: Any = None
_TRITON_DUAL_ROPE_CHECKED: bool = False
_TRITON_DUAL_ROPE_AVAILABLE: bool = False


def _ensure_triton_dual_rope() -> bool:
    """Lazily compile/load the fused Triton Dual-RoPE kernel when Triton is installed."""
    global _triton
    global _tl
    global _libdevice
    global _TRITON_DUAL_ROPE_KERNEL
    global _TRITON_NEXT_POW2
    global _TRITON_CDIV
    global _TRITON_DUAL_ROPE_CHECKED
    global _TRITON_DUAL_ROPE_AVAILABLE
    if _TRITON_DUAL_ROPE_CHECKED:
        return _TRITON_DUAL_ROPE_AVAILABLE
    _TRITON_DUAL_ROPE_CHECKED = True
    try:
        _triton = importlib.import_module("triton")
        _tl = importlib.import_module("triton.language")
    except Exception:
        _TRITON_DUAL_ROPE_AVAILABLE = False
        return False
    lib_cand: Any = None
    for mod_name in (
        "triton.language.extra.cuda.libdevice",
        "triton.language.extra.libdevice",
    ):
        try:
            cand: Any = importlib.import_module(mod_name)
            if (
                hasattr(cand, "mul_rn")
                and hasattr(cand, "add_rn")
                and hasattr(cand, "sub_rn")
            ):
                lib_cand = cand
                break
        except Exception:
            continue
    _libdevice = lib_cand
    use_ieee_rn = lib_cand is not None

    @_triton.jit
    def _dsv41_dual_rope_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        y_ptr,
        S,
        H,
        sx_b,
        sx_s,
        sx_h,
        sx_d,
        sc_b,
        sc_s,
        sc_p,
        ss_b,
        ss_s,
        ss_p,
        sy_b,
        sy_s,
        sy_h,
        NOPE_DIM: _tl.constexpr,
        HALF_ROPE: _tl.constexpr,
        BLOCK_NOPE: _tl.constexpr,
        BLOCK_HALF: _tl.constexpr,
        BLOCK_H: _tl.constexpr,
        INVERSE: _tl.constexpr,
        USE_IEEE_RN: _tl.constexpr,
    ):
        pid_bs = _tl.program_id(0).to(_tl.int64)
        pid_h_blk = _tl.program_id(1).to(_tl.int64)
        b = pid_bs // S
        s = pid_bs % S

        p_offs = _tl.arange(0, BLOCK_HALF)
        p_mask = p_offs < HALF_ROPE
        p_i64 = p_offs.to(_tl.int64)
        c_base = b * sc_b + s * sc_s
        s_base = b * ss_b + s * ss_s
        c = _tl.load(cos_ptr + c_base + p_i64 * sc_p, mask=p_mask, other=1.0).to(
            _tl.float32
        )
        sn = _tl.load(sin_ptr + s_base + p_i64 * ss_p, mask=p_mask, other=0.0).to(
            _tl.float32
        )

        rope_offs = _tl.arange(0, 2 * BLOCK_HALF)
        rope_mask = rope_offs < (2 * HALF_ROPE)
        rope_idx = (NOPE_DIM + rope_offs).to(_tl.int64)

        for dh in _tl.static_range(0, BLOCK_H):
            h = pid_h_blk * BLOCK_H + dh
            if h < H:
                x_row = b * sx_b + s * sx_s + h * sx_h
                y_row = b * sy_b + s * sy_s + h * sy_h
                if NOPE_DIM > 0:
                    for n0 in _tl.static_range(0, NOPE_DIM, BLOCK_NOPE):
                        n_offs = n0 + _tl.arange(0, BLOCK_NOPE)
                        n_mask = n_offs < NOPE_DIM
                        n_i64 = n_offs.to(_tl.int64)
                        vals = _tl.load(x_ptr + x_row + n_i64 * sx_d, mask=n_mask)
                        _tl.store(y_ptr + y_row + n_i64, vals, mask=n_mask)
                x_pair = _tl.load(
                    x_ptr + x_row + rope_idx * sx_d, mask=rope_mask, other=0.0
                ).to(_tl.float32)
                x_even, x_odd = _tl.split(_tl.reshape(x_pair, (BLOCK_HALF, 2)))
                if USE_IEEE_RN:
                    # Explicit non-FMA IEEE round-to-nearest matches PyTorch's
                    # separate FP32 mul + add/sub bit-for-bit, avoiding 1-ULP
                    # midpoint tie flips across 40 MoE/sparse-index layers.
                    t1 = _libdevice.mul_rn(x_even, c)
                    t2 = _libdevice.mul_rn(x_odd, sn)
                    t3 = _libdevice.mul_rn(x_even, sn)
                    t4 = _libdevice.mul_rn(x_odd, c)
                    if INVERSE:
                        out_even = _libdevice.add_rn(t1, t2).to(y_ptr.dtype.element_ty)
                        out_odd = _libdevice.sub_rn(t4, t3).to(y_ptr.dtype.element_ty)
                    else:
                        out_even = _libdevice.sub_rn(t1, t2).to(y_ptr.dtype.element_ty)
                        out_odd = _libdevice.add_rn(t3, t4).to(y_ptr.dtype.element_ty)
                else:
                    if INVERSE:
                        out_even = (x_even * c + x_odd * sn).to(y_ptr.dtype.element_ty)
                        out_odd = (x_odd * c - x_even * sn).to(y_ptr.dtype.element_ty)
                    else:
                        out_even = (x_even * c - x_odd * sn).to(y_ptr.dtype.element_ty)
                        out_odd = (x_even * sn + x_odd * c).to(y_ptr.dtype.element_ty)
                out_pair = _tl.reshape(_tl.join(out_even, out_odd), (2 * BLOCK_HALF,))
                _tl.store(y_ptr + y_row + rope_idx, out_pair, mask=rope_mask)

    _TRITON_DUAL_ROPE_KERNEL = _dsv41_dual_rope_kernel
    _TRITON_NEXT_POW2 = _triton.next_power_of_2
    _TRITON_CDIV = _triton.cdiv
    _TRITON_DUAL_ROPE_AVAILABLE = True
    _dsv41_dual_rope_kernel._use_ieee_rn = use_ieee_rn
    return True


def _cos_sin_3d_strides(
    t: Tensor, B: int, S: int, half_rope: int
) -> tuple[int, int, int] | None:
    """Normalize `cos` / `sin` broadcast strides to `(stride_b, stride_s, stride_p)`."""
    if t.ndim == 4 and t.shape[2] == 1:
        t = t.squeeze(2)
    if t.ndim == 3:
        if t.shape[1] != S or t.shape[2] != half_rope:
            return None
        if t.shape[0] == 1:
            return (0, int(t.stride(1)), int(t.stride(2)))
        if t.shape[0] == B:
            return (int(t.stride(0)), int(t.stride(1)), int(t.stride(2)))
        return None
    if t.ndim == 2 and t.shape[0] == S and t.shape[1] == half_rope:
        return (0, int(t.stride(0)), int(t.stride(1)))
    return None


def _launch_dsv41_dual_rope_triton(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    rope_dim: int,
    inverse: bool,
) -> Tensor:
    orig_ndim = x.ndim
    x4 = x.unsqueeze(2) if orig_ndim == 3 else x
    B, S, H, D = x4.shape
    half_rope = rope_dim // 2
    nope_dim = D - rope_dim
    # Allocate directly in `x.shape` and view `y4` into the kernel so the
    # returned tensor `y` is viewless (`y._base is None`, matching ART#1268).
    y = torch.empty(x.shape, dtype=x4.dtype, device=x4.device)
    if B == 0 or S == 0 or H == 0:
        return y
    y4 = y.unsqueeze(2) if orig_ndim == 3 else y

    c_strides = _cos_sin_3d_strides(cos, B, S, half_rope)
    s_strides = _cos_sin_3d_strides(sin, B, S, half_rope)
    assert c_strides is not None and s_strides is not None

    block_half = max(16, int(_TRITON_NEXT_POW2(half_rope)))
    block_nope = (
        min(512, max(16, int(_TRITON_NEXT_POW2(nope_dim)))) if nope_dim > 0 else 16
    )
    block_h = 4 if H >= 4 else 1
    grid = (B * S, int(_TRITON_CDIV(H, block_h)))
    device_ctx = (
        torch.cuda.device(x4.device)
        if x4.device.type == "cuda"
        else contextlib.nullcontext()
    )
    with device_ctx:
        _TRITON_DUAL_ROPE_KERNEL[grid](
            x4,
            cos,
            sin,
            y4,
            S,
            H,
            int(x4.stride(0)),
            int(x4.stride(1)),
            int(x4.stride(2)),
            int(x4.stride(3)),
            c_strides[0],
            c_strides[1],
            c_strides[2],
            s_strides[0],
            s_strides[1],
            s_strides[2],
            int(y4.stride(0)),
            int(y4.stride(1)),
            int(y4.stride(2)),
            NOPE_DIM=nope_dim,
            HALF_ROPE=half_rope,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            BLOCK_H=block_h,
            INVERSE=inverse,
            USE_IEEE_RN=bool(getattr(_TRITON_DUAL_ROPE_KERNEL, "_use_ieee_rn", False)),
            num_warps=4,
        )
    return y


def _can_use_triton_dual_rope(
    x: Tensor, cos: Tensor, sin: Tensor, *, rope_dim: int
) -> bool:
    if not dsv41_fused_dual_rope_enabled():
        return False
    if not x.is_cuda or not cos.is_cuda or not sin.is_cuda:
        return False
    if x.device != cos.device or x.device != sin.device:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if x.ndim not in (3, 4) or rope_dim <= 0 or (rope_dim % 2) != 0:
        return False
    if rope_dim > int(x.shape[-1]):
        return False
    if cos.requires_grad or sin.requires_grad:
        return False
    if torch.compiler.is_compiling():
        return False
    if not _ensure_triton_dual_rope():
        return False
    B, S = int(x.shape[0]), int(x.shape[1])
    half_rope = rope_dim // 2
    return (
        _cos_sin_3d_strides(cos, B, S, half_rope) is not None
        and _cos_sin_3d_strides(sin, B, S, half_rope) is not None
    )


class _FusedDualRopeFn(torch.autograd.Function):
    """Autograd wrapper for fused Triton partial/full Dual-RoPE & Inverse-RoPE.

    Because the rotation block is orthogonal (`R(theta)^T = R(-theta)`) and the
    leading `nope_dim` block is the identity, backward invokes the exact same
    fused kernel with `inverse = not ctx.inverse`!
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        rope_dim: int,
        inverse: bool,
    ) -> Tensor:
        out = _launch_dsv41_dual_rope_triton(
            x, cos, sin, rope_dim=rope_dim, inverse=inverse
        )
        ctx.save_for_backward(cos, sin)
        ctx.rope_dim = int(rope_dim)
        ctx.inverse = bool(inverse)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0]
        cos, sin = ctx.saved_tensors
        grad_x = _launch_dsv41_dual_rope_triton(
            grad_out,
            cos,
            sin,
            rope_dim=ctx.rope_dim,
            inverse=not ctx.inverse,
        )
        return grad_x, None, None, None, None


def apply_dsv41_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    inverse: bool = False,
) -> Tensor:
    """Apply interleaved complex RoPE (or its inverse) to `x[..., rope_dim]`.

    Uses fused Triton forward/backward kernels on CUDA when
    `ART_DSV41_FUSED_DUAL_ROPE=1` (default) and falls back to exact real FP32
    PyTorch arithmetic on CPU or when disabled.
    `cos` / `sin` broadcast over head axes (shape `[B, S, rope_dim//2]` or
    `[B, S, 1, rope_dim//2]`).
    """
    rope_dim = int(x.shape[-1])
    if _can_use_triton_dual_rope(x, cos, sin, rope_dim=rope_dim):  # pragma: no cover
        out = _FusedDualRopeFn.apply(x, cos, sin, rope_dim, bool(inverse))
        assert isinstance(out, Tensor)
        return out
    return _apply_dsv41_rope_torch(x, cos, sin, inverse=inverse)


def apply_dsv41_partial_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    rope_dim: int,
    inverse: bool = False,
) -> Tensor:
    """Pass through leading `D - rope_dim` channels and apply Dual-RoPE to trailing `rope_dim`.

    Fuses slice + RoPE + concat into one Triton kernel on CUDA (both forward and
    backward) when `ART_DSV41_FUSED_DUAL_ROPE=1`, with exact PyTorch fallback on
    CPU or when `ART_DSV41_FUSED_DUAL_ROPE=0`.
    """
    if rope_dim <= 0:
        return x
    if _can_use_triton_dual_rope(x, cos, sin, rope_dim=rope_dim):  # pragma: no cover
        out = _FusedDualRopeFn.apply(x, cos, sin, int(rope_dim), bool(inverse))
        assert isinstance(out, Tensor)
        return out
    return _apply_dsv41_partial_rope_torch(
        x, cos, sin, rope_dim=rope_dim, inverse=inverse
    )


def select_candidate_blocks(
    index_score: Tensor,
    compress_lens: Tensor | None,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    *,
    visible_mask: Tensor | None = None,
    logical_comp_pos: Tensor | None = None,
    num_blocks: int | None = None,
) -> Tensor:
    """Two-level coarse block selection matching `dsv41_ref/inference/model.py:429-466`.

    Args:
      index_score: `[B, S, width]` FP32 scores (already masked to `-inf` on unreachable
        compressed keys).
      compress_lens: `[B, S]` int64 number of causally reachable compressed keys for
        contiguous sequences, or `None` when `visible_mask` specifies packed/prefix-tree
        visibility.
      candidate_topk_blocks: max coarse blocks kept per query (`2048`).
      candidate_block_size: compressed keys per coarse block (`8`).
      visible_mask: optional `[B, S, width]` bool mask for packed / prefix-tree batches.
      logical_comp_pos: optional `[B, width]` int64 logical compressed indices
        (`comp_start_pos // ratio`) so packed / prefix-tree candidate blocks align
        bit-for-bit with standalone sequences regardless of packing offset.
      num_blocks: optional precomputed block count (`max_logical_block + 1`) to avoid
        a per-call `.max().item()` D2H sync.

    Returns:
      Boolean mask `[B, S, width]` where `True` marks compressed keys inside the
      selected top-`candidate_topk_blocks` coarse blocks (strictly masked by
      `visible_mask` when provided so zero cross-sequence leakage occurs).
    """
    width = int(index_score.shape[-1])
    if width == 0:
        return torch.zeros(
            index_score.shape, dtype=torch.bool, device=index_score.device
        )

    block_size = int(candidate_block_size)
    if visible_mask is not None and logical_comp_pos is not None:
        B, S, _ = index_score.shape
        lcp = (
            logical_comp_pos
            if logical_comp_pos.device == index_score.device
            else logical_comp_pos.to(index_score.device)
        )
        logical_block = (lcp // block_size).to(torch.long)
        if num_blocks is not None and dsv41_zero_d2h_sync_enabled():
            num_blocks_val = int(num_blocks)
        else:
            num_blocks_val = int(logical_block.max().item()) + 1
        idx_exp = logical_block.unsqueeze(1).expand(B, S, width)
        block_scores = torch.full(
            (B, S, num_blocks_val),
            float("-inf"),
            dtype=index_score.dtype,
            device=index_score.device,
        )
        block_scores.scatter_reduce_(
            -1, idx_exp, index_score, reduce="amax", include_self=True
        )
        has_any = visible_mask.any(dim=-1, keepdim=True)
        newest_block = (
            torch.where(visible_mask, idx_exp, torch.full_like(idx_exp, -1))
            .amax(dim=-1, keepdim=True)
            .clamp_min(0)
        )
        block_scores = torch.where(
            torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                -1, newest_block, has_any
            ),
            torch.full_like(block_scores, float("inf")),
            block_scores,
        )
        k = min(int(candidate_topk_blocks), num_blocks_val)
        top_vals, top_idx = block_scores.topk(k, dim=-1)
        selected_blocks = torch.zeros_like(block_scores, dtype=torch.bool)
        selected_blocks.scatter_(-1, top_idx, top_vals > float("-inf"))
        return selected_blocks.gather(-1, idx_exp) & visible_mask

    padded_width = ((width + block_size - 1) // block_size) * block_size
    if padded_width > width:
        padded = F.pad(index_score, (0, padded_width - width), value=float("-inf"))
    else:
        padded = index_score

    block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks_val = int(block_scores.shape[-1])

    # Always pin each query's newest reachable block to +inf so recent context survives.
    if visible_mask is not None:
        has_any = visible_mask.any(dim=-1)
        pos_grid = torch.arange(width, device=index_score.device).view(1, 1, width)
        newest_key = torch.where(visible_mask, pos_grid, -1).amax(dim=-1)
        last_block = (newest_key.clamp_min(0) // block_size).unsqueeze(-1)
        pin_mask = has_any.unsqueeze(-1)
    else:
        assert compress_lens is not None
        last_block = ((compress_lens - 1).clamp_min(0) // block_size).unsqueeze(-1)
        pin_mask = (compress_lens > 0).unsqueeze(-1)

    block_scores = torch.where(
        torch.zeros_like(block_scores, dtype=torch.bool).scatter(
            -1, last_block, pin_mask
        ),
        torch.full_like(block_scores, float("inf")),
        block_scores,
    )

    k = min(int(candidate_topk_blocks), num_blocks_val)
    top_vals, top_idx = block_scores.topk(k, dim=-1)
    selected_blocks = torch.zeros_like(block_scores, dtype=torch.bool)
    selected_blocks.scatter_(-1, top_idx, top_vals > float("-inf"))

    candidates = selected_blocks.repeat_interleave(block_size, dim=-1)[..., :width]
    if visible_mask is not None:
        candidates = candidates & visible_mask
    return candidates


def select_candidate_block_indices(
    index_score: Tensor,
    compress_lens: Tensor | None,
    candidate_topk_blocks: int = 2048,
    candidate_block_size: int = 8,
    *,
    visible_mask: Tensor | None = None,
    logical_comp_pos: Tensor | None = None,
    num_blocks: int | None = None,
) -> Tensor:
    """Compact `int32` candidate block indices `[B, S, k_blocks]` (`-1` for invalid).

    Bitwise equivalent to `select_candidate_blocks(...)` for both single-chain and
    packed/prefix-tree (`visible_mask` + `logical_comp_pos`) modes, while using
    `256-512 MiB` instead of `8-16 GiB` at `S = 262,144`!
    """
    width = int(index_score.shape[-1])
    block_size = int(candidate_block_size)
    if width == 0:
        return torch.empty(
            (*index_score.shape[:-1], 0), dtype=torch.int32, device=index_score.device
        )

    if visible_mask is not None and logical_comp_pos is not None:
        B, S, _ = index_score.shape
        lcp = (
            logical_comp_pos
            if logical_comp_pos.device == index_score.device
            else logical_comp_pos.to(index_score.device)
        )
        logical_block = (lcp // block_size).to(torch.long)
        if num_blocks is not None and dsv41_zero_d2h_sync_enabled():
            num_blocks_val = int(num_blocks)
        else:
            num_blocks_val = int(logical_block.max().item()) + 1
        idx_exp = logical_block.unsqueeze(1).expand(B, S, width)
        block_scores = torch.full(
            (B, S, num_blocks_val),
            float("-inf"),
            dtype=index_score.dtype,
            device=index_score.device,
        )
        block_scores.scatter_reduce_(
            -1, idx_exp, index_score, reduce="amax", include_self=True
        )
        has_any = visible_mask.any(dim=-1, keepdim=True)
        newest_block = (
            torch.where(visible_mask, idx_exp, torch.full_like(idx_exp, -1))
            .amax(dim=-1, keepdim=True)
            .clamp_min(0)
        )
        block_scores = torch.where(
            torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                -1, newest_block, has_any
            ),
            torch.full_like(block_scores, float("inf")),
            block_scores,
        )
    else:
        padded_width = ((width + block_size - 1) // block_size) * block_size
        padded = (
            F.pad(index_score, (0, padded_width - width), value=float("-inf"))
            if padded_width > width
            else index_score
        )
        block_scores = padded.unflatten(-1, (-1, block_size)).amax(dim=-1)
        num_blocks_val = int(block_scores.shape[-1])
        if visible_mask is not None:
            has_any = visible_mask.any(dim=-1)
            pos_grid = torch.arange(width, device=index_score.device).view(1, 1, width)
            newest_key = torch.where(visible_mask, pos_grid, -1).amax(dim=-1)
            last_block = (newest_key.clamp_min(0) // block_size).unsqueeze(-1)
            pin_mask = has_any.unsqueeze(-1)
        else:
            assert compress_lens is not None
            last_block = ((compress_lens - 1).clamp_min(0) // block_size).unsqueeze(-1)
            pin_mask = (compress_lens > 0).unsqueeze(-1)
        block_scores = torch.where(
            torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                -1, last_block, pin_mask
            ),
            torch.full_like(block_scores, float("inf")),
            block_scores,
        )

    k = min(int(candidate_topk_blocks), num_blocks_val)
    top_vals, top_idx = block_scores.topk(k, dim=-1)
    valid = top_vals > float("-inf")
    # Sort selected block ids ascending so downstream key ordering and tie-breaking
    # match dense `select_candidate_blocks` bit-for-bit!
    sentinel = num_blocks_val + 1
    if dsv41_shared_csa2_plan_enabled():
        sort_key = torch.where(valid, top_idx.to(torch.int32), sentinel)
        sorted_idx, _ = sort_key.sort(dim=-1)
        return sorted_idx.masked_fill(sorted_idx == sentinel, -1)
    sort_key = torch.where(valid, top_idx, torch.full_like(top_idx, sentinel))
    sorted_idx, _ = sort_key.sort(dim=-1)
    return torch.where(
        sorted_idx < sentinel,
        sorted_idx.to(torch.int32),
        torch.full_like(sorted_idx, -1, dtype=torch.int32),
    )


_INDEXER_Q_CHUNK = 128
_INDEXER_K_CHUNK = 8192
_INDEXER_CAND_Q_CHUNK = 32


class Dsv41Indexer(nn.Module):
    """DeepSeek-V4.1-Flash two-level sparse attention indexer (no Hadamard rotation).

    Matches `dsv41_ref/inference/model.py:468-542`:
      - `owns_k = (layer_id in kv_source_layer_ids)` (`2, 8, 14, 20`): owns `wk` and
        `k_norm`, computes `index_k` from the pre-RoPE compressor latent, applies RoPE
        to `k[..., -64:]`, and writes `index_k` into `shared_ctx`.
      - Downstream index-source layers (`24, 28, 32, 36`) reuse layer 20's `index_k`
        AND layer 20's `candidates` mask before top-`index_topk` (`512`) selection!
      - Completely frozen (produces discrete integer `topk_idxs` and bool `candidates`).
    """

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        q_lora_rank: int,
        head_dim: int,
        n_heads: int,
        index_head_dim: int,
        qk_rope_head_dim: int,
        index_topk: int,
        owns_k: bool,
        produces_candidates: bool,
        uses_candidates: bool,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        rms_norm_eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.dim = int(hidden_size)
        self.n_heads = int(n_heads)
        self.index_head_dim = int(index_head_dim)
        self.rope_dim = int(qk_rope_head_dim)
        self.index_topk = int(index_topk)
        self.owns_k = bool(owns_k)
        self.produces_candidates = bool(produces_candidates)
        self.uses_candidates = bool(uses_candidates)
        self.candidate_topk_blocks = int(candidate_topk_blocks)
        self.candidate_block_size = int(candidate_block_size)
        self.rms_norm_eps = float(rms_norm_eps)
        self.softmax_scale = (self.index_head_dim**-0.5) * (self.n_heads**-0.5)

        self.wq_b = nn.Linear(
            q_lora_rank,
            self.n_heads * self.index_head_dim,
            bias=False,
            dtype=dtype,
        )
        self.weights_proj = nn.Linear(
            self.dim,
            self.n_heads,
            bias=False,
            dtype=dtype,
        )
        if self.owns_k:
            self.wk: nn.Linear | None = nn.Linear(
                head_dim,
                self.index_head_dim,
                bias=False,
                dtype=dtype,
            )
            self.k_norm_weight: nn.Parameter | None = nn.Parameter(
                torch.ones(self.index_head_dim, dtype=dtype)
            )
        else:
            self.wk = None
            self.k_norm_weight = None

    def _k_rms_norm(self, k: Tensor) -> Tensor:
        assert self.k_norm_weight is not None
        dtype = k.dtype
        kf = k.float()
        rstd = torch.rsqrt(kf.square().mean(-1, keepdim=True) + self.rms_norm_eps)
        return (self.k_norm_weight * (kf * rstd)).to(dtype)

    @torch.no_grad()
    def compute_index_k(
        self,
        pre_rope_latent: Tensor,
        comp_cos: Tensor,
        comp_sin: Tensor,
        *,
        fake_quant: bool | None = None,
    ) -> Tensor:
        """Project pre-RoPE compressor latent `[B, S_c, head_dim]` -> `[B, S_c, 128]`."""
        assert self.wk is not None
        k = self._k_rms_norm(self.wk(pre_rope_latent))
        k = apply_dsv41_partial_rope(k, comp_cos, comp_sin, rope_dim=self.rope_dim)
        if dsv41_fake_quant_enabled(fake_quant):
            k = ste_fp4_act_quant(k, block_size=32, scale_fmt="ue8m0")
        return k

    @torch.no_grad()
    def select_topk(
        self,
        x: Tensor,
        qr: Tensor,
        index_k: Tensor,
        q_cos: Tensor,
        q_sin: Tensor,
        *,
        compress_lens: Tensor | None,
        visible_mask: Tensor | None,
        compact_visibility: Any | None = None,
        logical_comp_pos: Tensor | None = None,
        candidates_in: Tensor | None = None,
        key_offset: int = 0,
        num_blocks: int | None = None,
        fake_quant: bool | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute top-`index_topk` compressed KV indices (sorted ascending, `-1` for invalid).

        Returns `(topk_idxs [B, S, index_topk], candidates_out [B, S, S_c] | None)`.
        """
        B, S, _ = x.shape
        S_c = int(index_k.shape[1])
        if S_c == 0:
            empty_idxs = torch.full(
                (B, S, self.index_topk), -1, dtype=torch.int32, device=x.device
            )
            empty_cand = (
                torch.empty((B, S, 0), dtype=torch.int32, device=x.device)
                if self.produces_candidates
                else None
            )
            return empty_idxs, empty_cand

        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.index_head_dim))
        q = apply_dsv41_partial_rope(q, q_cos, q_sin, rope_dim=self.rope_dim)
        if dsv41_fake_quant_enabled(fake_quant):
            q = ste_fp4_act_quant(q, block_size=32, scale_fmt="ue8m0")

        weights = self.weights_proj(x).float() * self.softmax_scale  # [B, S, H_idx]
        qf = q.float()
        kf = index_k.float()
        k_sel = min(self.index_topk, S_c)
        sentinel = S_c + 1
        use_i32_sort = dsv41_shared_csa2_plan_enabled()

        has_custom_vis = (visible_mask is not None) or (compact_visibility is not None)

        # Fast path for downstream candidate-guided layers (24, 28, 32, 36) when
        # `candidates_in` is compact int32 block indices [B, S, k_blocks]:
        # scores ONLY the <= 2048 * 8 = 16,384 candidate keys per query!
        if (
            self.uses_candidates
            and candidates_in is not None
            and candidates_in.dtype != torch.bool
            and not has_custom_vis
        ):
            assert compress_lens is not None
            out_idx = torch.full(
                (B, S, self.index_topk), -1, dtype=torch.int32, device=x.device
            )
            block_size = int(self.candidate_block_size)
            offsets = torch.arange(block_size, device=x.device, dtype=torch.int32)
            k_cand_total = int(candidates_in.shape[-1]) * block_size
            k_sel_cand = min(self.index_topk, k_cand_total)
            for s0 in range(0, S, _INDEXER_CAND_Q_CHUNK):
                s1 = min(s0 + _INDEXER_CAND_Q_CHUNK, S)
                qc = s1 - s0
                blk = candidates_in[:, s0:s1, :]  # [B, qc, k_blocks] int32
                cand_keys = (blk.unsqueeze(-1) * block_size + offsets).reshape(
                    B, qc, k_cand_total
                )
                clens = compress_lens[:, s0:s1].unsqueeze(-1)
                valid_key = (blk.unsqueeze(-1) >= 0).expand(
                    B, qc, blk.shape[-1], block_size
                ).reshape(B, qc, k_cand_total) & (cand_keys < clens)
                safe_keys = cand_keys.clamp(0, S_c - 1).to(torch.long)
                k_gather = torch.gather(
                    kf,
                    1,
                    safe_keys.reshape(B, -1)
                    .unsqueeze(-1)
                    .expand(-1, -1, self.index_head_dim),
                ).reshape(B * qc, k_cand_total, self.index_head_dim)
                q_c = qf[:, s0:s1].reshape(B * qc, self.n_heads, self.index_head_dim)
                logits_c = torch.bmm(q_c, k_gather.transpose(1, 2)).view(
                    B, qc, self.n_heads, k_cand_total
                )
                scores_c = (F.relu(logits_c) * weights[:, s0:s1].unsqueeze(-1)).sum(
                    dim=2
                )
                scores_c = scores_c.masked_fill(~valid_key, float("-inf"))
                top_vals, top_local = scores_c.topk(k_sel_cand, dim=-1)
                valid = top_vals > float("-inf")
                if use_i32_sort:
                    top_keys_i32 = cand_keys.gather(-1, top_local)
                    sort_key = torch.where(valid, top_keys_i32, sentinel)
                    sorted_idx, _ = sort_key.sort(dim=-1)
                    out_idx[:, s0:s1, :k_sel_cand] = torch.where(
                        sorted_idx < sentinel,
                        sorted_idx + int(key_offset),
                        -1,
                    )
                else:
                    top_keys = cand_keys.gather(-1, top_local).to(torch.long)
                    sort_key = torch.where(
                        valid, top_keys, torch.full_like(top_keys, sentinel)
                    )
                    sorted_idx, _ = sort_key.sort(dim=-1)
                    is_valid = sorted_idx < sentinel
                    out_idx[:, s0:s1, :k_sel_cand] = torch.where(
                        is_valid,
                        sorted_idx + int(key_offset),
                        torch.full_like(sorted_idx, -1),
                    ).to(torch.int32)
            return out_idx, None

        # Memory-bounded Q/K tiled scoring for layers 2, 8, 14, 20 (and prefix-tree mode).
        out_idx = torch.full(
            (B, S, self.index_topk), -1, dtype=torch.int32, device=x.device
        )
        logical_block: Tensor | None = None
        if has_custom_vis and logical_comp_pos is not None:
            lcp = (
                logical_comp_pos
                if logical_comp_pos.device == x.device
                else logical_comp_pos.to(x.device)
            )
            logical_block = (lcp // self.candidate_block_size).to(torch.long)
            if num_blocks is not None and dsv41_zero_d2h_sync_enabled():
                num_blocks_val = int(num_blocks)
            else:
                num_blocks_val = int(logical_block.max().item()) + 1
        else:
            num_blocks_val = (
                S_c + self.candidate_block_size - 1
            ) // self.candidate_block_size

        candidates_out: Tensor | None = None
        if self.produces_candidates:
            k_blocks = min(self.candidate_topk_blocks, num_blocks_val)
            candidates_out = torch.full(
                (B, S, k_blocks), -1, dtype=torch.int32, device=x.device
            )

        k_pos = (
            torch.arange(S_c, device=x.device).view(1, 1, S_c)
            if not has_custom_vis
            else None
        )
        for s0 in range(0, S, _INDEXER_Q_CHUNK):
            s1 = min(s0 + _INDEXER_Q_CHUNK, S)
            qc = s1 - s0
            q_c = qf[:, s0:s1]  # [B, qc, H, D]
            w_c = weights[:, s0:s1].unsqueeze(-1)  # [B, qc, H, 1]
            score_c = torch.empty((B, qc, S_c), dtype=torch.float32, device=x.device)
            for k0 in range(0, S_c, _INDEXER_K_CHUNK):
                k1 = min(k0 + _INDEXER_K_CHUNK, S_c)
                logits_ck = torch.einsum("bshd,btd->bsht", q_c, kf[:, k0:k1])
                score_c[:, :, k0:k1] = (F.relu(logits_ck) * w_c).sum(dim=2)

            vm_c: Tensor | None = None
            if compact_visibility is not None:
                vm_c = compact_visibility.slice_mask(s0, s1, x.device)
                score_c = score_c.masked_fill(~vm_c, float("-inf"))
            elif visible_mask is not None:
                vm_c = visible_mask[:, s0:s1, :]
                score_c = score_c.masked_fill(~vm_c, float("-inf"))
            else:
                assert compress_lens is not None and k_pos is not None
                clens_c = compress_lens[:, s0:s1]
                score_c = score_c.masked_fill(
                    k_pos >= clens_c.unsqueeze(-1), float("-inf")
                )

            if self.produces_candidates and candidates_out is not None:
                candidates_out[:, s0:s1, :] = select_candidate_block_indices(
                    score_c,
                    None if compress_lens is None else compress_lens[:, s0:s1],
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                    visible_mask=vm_c,
                    logical_comp_pos=logical_comp_pos,
                    num_blocks=num_blocks_val,
                )

            if self.uses_candidates and candidates_in is not None:
                if candidates_in.dtype == torch.bool:
                    cand_mask_c = candidates_in[:, s0:s1, :]
                else:
                    blk_c = candidates_in[:, s0:s1, :]
                    # Route invalid `-1` entries to a throwaway sentinel column so they
                    # can never overwrite valid block `0` during scatter_.
                    sel_blk_c = torch.zeros(
                        (B, qc, num_blocks_val + 1), dtype=torch.bool, device=x.device
                    )
                    safe_blk = torch.where(
                        blk_c >= 0,
                        blk_c.to(torch.long),
                        torch.full_like(blk_c, num_blocks_val, dtype=torch.long),
                    )
                    sel_blk_c.scatter_(-1, safe_blk, True)
                    sel_blk_c = sel_blk_c[..., :num_blocks_val]
                    if logical_block is not None:
                        cand_mask_c = sel_blk_c.gather(
                            -1, logical_block.unsqueeze(1).expand(B, qc, S_c)
                        )
                    else:
                        cand_mask_c = sel_blk_c.repeat_interleave(
                            self.candidate_block_size, dim=-1
                        )[..., :S_c]
                score_c = score_c.masked_fill(~cand_mask_c, float("-inf"))

            top_vals, top_idx = score_c.topk(k_sel, dim=-1)
            valid = top_vals > float("-inf")
            if use_i32_sort:
                sort_key = torch.where(valid, top_idx.to(torch.int32), sentinel)
                sorted_idx, _ = sort_key.sort(dim=-1)
                out_idx[:, s0:s1, :k_sel] = torch.where(
                    sorted_idx < sentinel,
                    sorted_idx + int(key_offset),
                    -1,
                )
            else:
                sort_key = torch.where(
                    valid, top_idx, torch.full_like(top_idx, sentinel)
                )
                sorted_idx, _ = sort_key.sort(dim=-1)
                is_valid = sorted_idx < sentinel
                out_idx[:, s0:s1, :k_sel] = torch.where(
                    is_valid,
                    sorted_idx + int(key_offset),
                    torch.full_like(sorted_idx, -1),
                ).to(torch.int32)

        return out_idx, candidates_out


__all__ = [
    "DSV41_FAKE_QUANT_ENV",
    "DSV41_FUSED_DUAL_ROPE_ENV",
    "DSV41_SHARED_CSA2_PLAN_ENV",
    "DSV41_ZERO_D2H_SYNC_ENV",
    "Dsv41Indexer",
    "apply_dsv41_partial_rope",
    "apply_dsv41_rope",
    "compute_dsv41_inv_freqs",
    "compute_dsv41_rope_cos_sin",
    "dsv41_fake_quant_enabled",
    "dsv41_fused_dual_rope_enabled",
    "dsv41_shared_csa2_plan_enabled",
    "dsv41_zero_d2h_sync_enabled",
    "select_candidate_block_indices",
    "select_candidate_blocks",
    "ste_fp4_act_quant",
    "ste_fp8_ue8m0_act_quant",
]
