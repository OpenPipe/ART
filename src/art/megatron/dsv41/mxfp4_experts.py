"""MXFP8 block-32 dense dequant + frozen 3D MXFP4 routed experts for DeepSeek-V4.1-Flash.

Provides:
  1. Generalized `[block_size, block_size]` (`block_size=32` or `128`) FP8 E4M3 +
     E8M0/FP32 block dequantization (`dequant_block_fp8`) for load-time conversion of
     V4.1 dense linears to BF16 (`12.73 GiB` total).
  2. 3D on-the-fly MXFP4 (`int8`/`uint8` packed E2M1 + per-32 `float8_e8m0fnu` scale)
     dequantization (`dequant_mxfp4_3d`) into a single device-shared static BF16 scratch
     buffer (`StaticMxfp4ScratchPool`) right before grouped GEMM + `shared_outer` LoRA.
     Uses vectorized `tl.interleave(lo, hi)` coalesced stores, bit-exact integer
     E2M1/E8M0 decode (no SFU `exp2`), and active-only expert skipping
     (`ART_DSV41_COALESCED_MXFP4`, default `1`).
  3. `moe_tail` AC recompute cache (`Dsv41MoeTailCache`, `ART_DSV41_MOE_TAIL_CACHE`,
     default `0`) that caches `[B, S_local, D]` FFN output during checkpointed Pass 1
     and skips `fc2` MXFP4 dequant + `fc2` BF16 grouped GEMM during Pass 2 recompute
     while preserving exact backward dgrad, LoRA grads, and router grads.
  4. Fused one-pass Triton forward + backward clamped SwiGLU (`apply_swiglu_with_limit`,
     `swiglu_limit=10.0`: `up = clamp(up, -10.0, 10.0)`, `gate = clamp(gate, max=10.0)`
     in FP32, gated by `ART_DSV41_FUSED_SWIGLU`, default `1`) with exact PyTorch fallback.
  5. `FrozenMxfp4GroupedLinear`, `FrozenMxfp4ColumnParallelGroupedLinear`,
     `FrozenMxfp4RowParallelGroupedLinear`, and `FrozenMxfp4TEGroupedMLP` keeping all
     routed expert weights permanently frozen in MXFP4 (`33.62 GiB/GPU` on EP=8,
     `67.24 GiB/GPU` on EP=4) with zero optimizer state and zero persistent BF16 copies.

SM103 (Blackwell B300) native MXFP4 grouped GEMM assessment:
  - Native `tcgen05` MXFP4 MMA requires block-32 E8M0 scales along the contracting
    dimension of BOTH operands. Forward `Y = X @ W^T` contracts along `K` (where `W`
    has K-axis scales, but `X` is BF16 and dynamically quantizing `X` to FP4 breaks
    exact BF16 parity `mean|dlogp| < 1e-3`). Backward `dX = dY @ W` contracts along `M`
    (the non-scaled axis of `W`), so stored K-scaled MXFP4 weights cannot feed native
    `tcgen05` dgrad without dequantizing and re-quantizing along `M`.
  - Therefore, coalesced + active-only MXFP4 dequant into the static BF16 scratch pool
    + TE CUTLASS BF16 grouped GEMM + `moe_tail` AC recompute caching is the cleanest
    guaranteed-exact path on both H200 (SM90) and B300 (SM103).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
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
DSV41_COALESCED_MXFP4_ENV = "ART_DSV41_COALESCED_MXFP4"
DSV41_MOE_TAIL_CACHE_ENV = "ART_DSV41_MOE_TAIL_CACHE"
DSV41_FUSED_SWIGLU_ENV = "ART_DSV41_FUSED_SWIGLU"
_FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off", "none"})


def dsv41_coalesced_mxfp4_enabled() -> bool:
    """Return True unless `ART_DSV41_COALESCED_MXFP4` is explicitly disabled."""
    raw = os.environ.get(DSV41_COALESCED_MXFP4_ENV, "1").strip().lower()
    return raw not in _FALSE_ENV_VALUES


def dsv41_moe_tail_cache_enabled() -> bool:
    """Return True only when `ART_DSV41_MOE_TAIL_CACHE` is explicitly enabled."""
    raw = os.environ.get(DSV41_MOE_TAIL_CACHE_ENV, "0").strip().lower()
    return raw not in _FALSE_ENV_VALUES


def dsv41_fused_swiglu_enabled() -> bool:
    """Return True unless `ART_DSV41_FUSED_SWIGLU` is explicitly disabled."""
    raw = os.environ.get(DSV41_FUSED_SWIGLU_ENV, "1").strip().lower()
    return raw not in _FALSE_ENV_VALUES


@dataclass
class Dsv41MoeTailCacheStats:
    stores: int = 0
    hits: int = 0
    misses: int = 0
    skipped_fc2_calls: int = 0
    skipped_combine_calls: int = 0
    cached_bytes: int = 0


class Dsv41MoeTailCache:
    """Per-forward AC recompute cache for MoE FFN outputs (`[B, S_local, D]`).

    During checkpointed Pass 1 (`no_grad`), each checkpointed layer stores its
    detached `ffn_out`. During Pass 2 recompute (`grad_enabled`), `fc2` base
    MXFP4 dequant + BF16 grouped GEMM (and standalone EP combine) are skipped
    while preserving 100% exact backward dgrad, LoRA gradients, and router
    gradients, and `ffn_out`'s forward value is restored via straight-through
    substitution right before `hc_post`.
    """

    def __init__(self) -> None:
        self._entries: dict[int, Tensor] = {}
        self.stats = Dsv41MoeTailCacheStats()

    def store(self, layer_id: int, ffn_out: Tensor) -> None:
        detached = ffn_out.detach()
        self._entries[layer_id] = detached
        self.stats.stores += 1
        self.stats.cached_bytes += detached.numel() * detached.element_size()

    def has(self, layer_id: int) -> bool:
        return layer_id in self._entries

    def pop(self, layer_id: int) -> Tensor | None:
        val = self._entries.pop(layer_id, None)
        if val is not None:
            self.stats.hits += 1
        else:
            self.stats.misses += 1
        return val

    def clear(self) -> None:
        self._entries.clear()

    @contextmanager
    def layer_scope(self, layer_id: int) -> Iterator[None]:
        tok = _ACTIVE_MOE_TAIL_CTX.set((self, int(layer_id)))
        try:
            yield
        finally:
            _ACTIVE_MOE_TAIL_CTX.reset(tok)


@dataclass
class _MoeTailSkipState:
    fc2_skipped: bool = False


_ACTIVE_MOE_TAIL_CTX: ContextVar[tuple[Dsv41MoeTailCache, int] | None] = ContextVar(
    "art_dsv41_moe_tail_ctx", default=None
)
_MOE_TAIL_SKIP_STATE: ContextVar[_MoeTailSkipState | None] = ContextVar(
    "art_dsv41_moe_tail_skip_state", default=None
)
_SKIP_FC2_BASE_FORWARD: ContextVar[bool] = ContextVar(
    "art_dsv41_skip_fc2_base_forward", default=False
)


def get_active_moe_tail_context() -> tuple[Dsv41MoeTailCache, int] | None:
    return _ACTIVE_MOE_TAIL_CTX.get()


def is_moe_tail_recompute_skip_active() -> bool:
    return _MOE_TAIL_SKIP_STATE.get() is not None


def mark_moe_tail_fc2_skipped() -> None:
    state = _MOE_TAIL_SKIP_STATE.get()
    if state is not None:
        state.fc2_skipped = True


def is_moe_tail_combine_skip_active() -> bool:
    state = _MOE_TAIL_SKIP_STATE.get()
    return state is not None and state.fc2_skipped


@contextmanager
def moe_tail_recompute_skip_scope() -> Iterator[None]:
    tok = _MOE_TAIL_SKIP_STATE.set(_MoeTailSkipState())
    try:
        yield
    finally:
        _MOE_TAIL_SKIP_STATE.reset(tok)


@contextmanager
def _skip_fc2_base_forward_scope() -> Iterator[None]:
    tok = _SKIP_FC2_BASE_FORWARD.set(True)
    try:
        yield
    finally:
        _SKIP_FC2_BASE_FORWARD.reset(tok)


def install_hybrid_ep_combine_skip_hook() -> bool:
    """Install idempotent combine-forward skip hook on HybridEPBuffer for moe_tail cache.

    During AC recompute of a cached MoE layer (after `fc2` base forward was skipped with
    `permuted_probs` applied inside experts), `HybridEPBuffer.combine` and
    `combine_with_unpermute` are purely linear in `hidden` and read-only on `handle`.
    Skipping their forward all-to-all/unpermute while preserving `FusedCombine`'s autograd
    node (`ctx.handle`) eliminates the redundant recompute combine communication while
    keeping exact backward dispatch gradients.
    """
    try:
        import importlib

        HybridEPBuffer = importlib.import_module(
            "deep_ep.hybrid_ep_buffer"
        ).HybridEPBuffer
    except Exception:
        return False

    if getattr(HybridEPBuffer, "_art_dsv41_moe_tail_hooked", False):
        return True

    orig_combine = HybridEPBuffer.combine
    orig_combine_with_unpermute = HybridEPBuffer.combine_with_unpermute

    def _wrapped_combine(
        self: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if is_moe_tail_combine_skip_active():
            hidden = args[0] if len(args) >= 1 else kwargs.get("hidden")
            probs = args[1] if len(args) >= 2 else kwargs.get("probs")
            handle = args[2] if len(args) >= 3 else kwargs.get("handle")
            if (
                hidden is not None
                and probs is None
                and handle is not None
                and hasattr(handle, "logical_num_tokens")
            ):
                ctx = get_active_moe_tail_context()
                if ctx is not None:
                    ctx[0].stats.skipped_combine_calls += 1
                return (
                    hidden.new_zeros(
                        (int(handle.logical_num_tokens), int(hidden.size(1)))
                    ),
                    None,
                )
        return orig_combine(self, *args, **kwargs)

    def _wrapped_combine_with_unpermute(
        self: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if is_moe_tail_combine_skip_active():
            hidden = args[0] if len(args) >= 1 else kwargs.get("hidden")
            probs = args[1] if len(args) >= 2 else kwargs.get("probs")
            handle = args[2] if len(args) >= 3 else kwargs.get("handle")
            if (
                hidden is not None
                and probs is None
                and handle is not None
                and hasattr(handle, "logical_num_tokens")
            ):
                ctx = get_active_moe_tail_context()
                if ctx is not None:
                    ctx[0].stats.skipped_combine_calls += 1
                return (
                    hidden.new_zeros(
                        (int(handle.logical_num_tokens), int(hidden.size(1)))
                    ),
                    None,
                )
        return orig_combine_with_unpermute(self, *args, **kwargs)

    HybridEPBuffer.combine = _wrapped_combine
    HybridEPBuffer.combine_with_unpermute = _wrapped_combine_with_unpermute
    HybridEPBuffer._art_dsv41_moe_tail_hooked = True
    return True


class _ReplaceForwardValueFn(torch.autograd.Function):
    """Return `cached` in forward while passing backward gradients identically to `recomputed`."""

    @staticmethod
    def forward(ctx: Any, recomputed: Tensor, cached: Tensor) -> Tensor:  # type: ignore[override]
        del ctx
        out = cached.to(dtype=recomputed.dtype, device=recomputed.device)
        return out.clone() if out._base is not None else out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor, None]:
        del ctx
        return grad_outputs[0], None


def replace_forward_value(recomputed: Tensor, cached: Tensor) -> Tensor:
    """Substitute `cached` forward value with exact identity backward into `recomputed`."""
    return cast(Tensor, _ReplaceForwardValueFn.apply(recomputed, cached))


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
    def _decode_e8m0_to_fp32(s_u8):
        # Bit-exact IEEE-754 E8M0 -> FP32 (0 -> 2^-127 subnormal, 255 -> NaN, else s << 23).
        # All constants fit in positive signed int32, avoiding uint32/int64 bitcast promotion.
        s_i32 = s_u8.to(tl.int32)
        s_bits = tl.where(
            s_i32 == 0,
            0x00400000,
            tl.where(s_i32 == 255, 0x7FC00000, s_i32 << 23),
        ).to(tl.int32)
        return s_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_fp4_nibble_fast(nibble):
        # Bit-exact IEEE E2M1 -> FP32 via signed int32 bit manipulation (zero SFU exp2):
        #   0:0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0; bit 3 is sign.
        n_i32 = nibble.to(tl.int32)
        mag = n_i32 & 7
        mag_bits = tl.where(
            mag == 0,
            0,
            tl.where(mag == 1, 0x3F000000, 0x3F000000 + (mag << 22)),
        ).to(tl.int32)
        val = mag_bits.to(tl.float32, bitcast=True)
        return tl.where(mag == 0, 0.0, tl.where((n_i32 & 8) != 0, -val, val))

    @triton.jit
    def _mxfp4_3d_dequant_coalesced_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        active_ptr,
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
        HAS_ACTIVE_IDS: tl.constexpr,
        HAS_ACTIVE_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GROUPS_K: tl.constexpr,
    ):
        # Use int64 index arithmetic so E >= 96 (e.g., EP=4 on 4xB300 where
        # E * 4608 * 5120 = 2.26e9 > INT32_MAX) never overflows!
        pid_0 = tl.program_id(0).to(tl.int64)
        if HAS_ACTIVE_IDS:
            pid_e = tl.load(active_ptr + pid_0).to(tl.int64)
        else:
            pid_e = pid_0

        if HAS_ACTIVE_MASK:
            if tl.load(active_ptr + pid_e) == 0:
                return

        pid_m = tl.program_id(1).to(tl.int64)
        pid_g = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < M

        base_g = pid_g * GROUPS_K
        num_groups = K // 32
        offs_g = base_g + tl.arange(0, GROUPS_K).to(tl.int64)
        mask_g = offs_g < num_groups

        s_u8 = tl.load(
            s_ptr
            + pid_e * stride_se
            + offs_m[:, None] * stride_sm
            + offs_g[None, :] * stride_sk,
            mask=mask_m[:, None] & mask_g[None, :],
            other=127,
        ).to(tl.uint8)
        scale = _decode_e8m0_to_fp32(s_u8)
        scale_exp = tl.reshape(
            tl.broadcast_to(scale[:, :, None], (BLOCK_M, GROUPS_K, 16)),
            (BLOCK_M, GROUPS_K * 16),
        )

        half_k = K // 2
        offs_byte = base_g * 16 + tl.arange(0, GROUPS_K * 16).to(tl.int64)
        mask_b = offs_byte < half_k
        packed = tl.load(
            w_ptr
            + pid_e * stride_we
            + offs_m[:, None] * stride_wm
            + offs_byte[None, :] * stride_wk,
            mask=mask_m[:, None] & mask_b[None, :],
            other=0,
        ).to(tl.uint8)

        lo = (_decode_fp4_nibble_fast(packed & 0x0F) * scale_exp).to(
            out_ptr.dtype.element_ty
        )
        hi = (_decode_fp4_nibble_fast((packed >> 4) & 0x0F) * scale_exp).to(
            out_ptr.dtype.element_ty
        )
        interleaved = tl.interleave(lo, hi)

        offs_k = base_g * 32 + tl.arange(0, GROUPS_K * 32).to(tl.int64)
        mask_k = offs_k < K
        tl.store(
            out_ptr
            + pid_e * stride_oe
            + offs_m[:, None] * stride_om
            + offs_k[None, :] * stride_ok,
            interleaved,
            mask=mask_m[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _fused_clamped_swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        probs_ptr,
        out_ptr,
        H,
        limit,
        stride_gn,
        stride_gh,
        stride_un,
        stride_uh,
        stride_on,
        stride_oh,
        HAS_PROBS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs_h < H

        g = tl.load(
            gate_ptr + pid_n * stride_gn + offs_h * stride_gh, mask=mask, other=0.0
        ).to(tl.float32)
        u = tl.load(
            up_ptr + pid_n * stride_un + offs_h * stride_uh, mask=mask, other=0.0
        ).to(tl.float32)
        g_c = tl.minimum(g, limit)
        u_c = tl.minimum(tl.maximum(u, -limit), limit)
        y = (g_c * tl.sigmoid(g_c)) * u_c
        if HAS_PROBS:
            p = tl.load(probs_ptr + pid_n).to(tl.float32)
            y = y * p
        tl.store(
            out_ptr + pid_n * stride_on + offs_h * stride_oh,
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fused_clamped_swiglu_bwd_kernel(
        gate_ptr,
        up_ptr,
        probs_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        H,
        limit,
        stride_gn,
        stride_gh,
        stride_un,
        stride_uh,
        stride_dyn,
        stride_dyh,
        stride_dgn,
        stride_dgh,
        stride_dun,
        stride_duh,
        HAS_PROBS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = offs_h < H

        g_raw = tl.load(
            gate_ptr + pid_n * stride_gn + offs_h * stride_gh, mask=mask, other=0.0
        ).to(tl.float32)
        u_raw = tl.load(
            up_ptr + pid_n * stride_un + offs_h * stride_uh, mask=mask, other=0.0
        ).to(tl.float32)
        dy = tl.load(
            dy_ptr + pid_n * stride_dyn + offs_h * stride_dyh, mask=mask, other=0.0
        ).to(tl.float32)

        g_c = tl.minimum(g_raw, limit)
        u_c = tl.minimum(tl.maximum(u_raw, -limit), limit)
        sig = tl.sigmoid(g_c)
        silu_g = g_c * sig
        if HAS_PROBS:
            p = tl.load(probs_ptr + pid_n).to(tl.float32)
            dy_p = dy * p
        else:
            dy_p = dy
        dsilu = sig * (1.0 + g_c * (1.0 - sig))
        dg = tl.where(g_raw <= limit, dy_p * u_c * dsilu, 0.0)
        du = tl.where((u_raw >= -limit) & (u_raw <= limit), dy_p * silu_g, 0.0)

        tl.store(
            dg_ptr + pid_n * stride_dgn + offs_h * stride_dgh,
            dg.to(dg_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            du_ptr + pid_n * stride_dun + offs_h * stride_duh,
            du.to(du_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fused_clamped_swiglu_bwd_dp_kernel(
        gate_ptr,
        up_ptr,
        probs_ptr,
        dy_ptr,
        dg_ptr,
        du_ptr,
        dp_ptr,
        H,
        limit,
        stride_gn,
        stride_gh,
        stride_un,
        stride_uh,
        stride_dyn,
        stride_dyh,
        stride_dgn,
        stride_dgh,
        stride_dun,
        stride_duh,
        NEED_DX: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        p = tl.load(probs_ptr + pid_n).to(tl.float32)
        dp_acc = tl.zeros([], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs_h < H
            g_raw = tl.load(
                gate_ptr + pid_n * stride_gn + offs_h * stride_gh, mask=mask, other=0.0
            ).to(tl.float32)
            u_raw = tl.load(
                up_ptr + pid_n * stride_un + offs_h * stride_uh, mask=mask, other=0.0
            ).to(tl.float32)
            dy = tl.load(
                dy_ptr + pid_n * stride_dyn + offs_h * stride_dyh, mask=mask, other=0.0
            ).to(tl.float32)

            g_c = tl.minimum(g_raw, limit)
            u_c = tl.minimum(tl.maximum(u_raw, -limit), limit)
            sig = tl.sigmoid(g_c)
            silu_g = g_c * sig
            dp_acc += tl.sum(tl.where(mask, dy * (silu_g * u_c), 0.0), axis=0)

            if NEED_DX:
                dy_p = dy * p
                dsilu = sig * (1.0 + g_c * (1.0 - sig))
                dg = tl.where(g_raw <= limit, dy_p * u_c * dsilu, 0.0)
                du = tl.where((u_raw >= -limit) & (u_raw <= limit), dy_p * silu_g, 0.0)
                tl.store(
                    dg_ptr + pid_n * stride_dgn + offs_h * stride_dgh,
                    dg.to(dg_ptr.dtype.element_ty),
                    mask=mask,
                )
                tl.store(
                    du_ptr + pid_n * stride_dun + offs_h * stride_duh,
                    du.to(du_ptr.dtype.element_ty),
                    mask=mask,
                )

        tl.store(dp_ptr + pid_n, dp_acc.to(dp_ptr.dtype.element_ty))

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
    tokens_per_expert: Sequence[int] | Tensor | None = None,
) -> Tensor:
    """Dequantize 3D packed MXFP4 `[E, M, K//2]` + `[E, M, K//32]` -> `[E, M, K]`.

    When `ART_DSV41_COALESCED_MXFP4=1` (default) and `tokens_per_expert` is provided,
    only experts with `tokens_per_expert[e] > 0` are dequantized into `out`; empty
    expert slices are skipped with zero HBM traffic.
    """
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

    use_coalesced = dsv41_coalesced_mxfp4_enabled()
    active_ids: list[int] | None = None
    active_mask_cuda: Tensor | None = None
    if use_coalesced and tokens_per_expert is not None:
        if isinstance(tokens_per_expert, Tensor) and tokens_per_expert.is_cuda:
            if int(tokens_per_expert.numel()) != E:
                raise ValueError(
                    f"tokens_per_expert length {int(tokens_per_expert.numel())} != E {E}"
                )
            active_mask_cuda = (
                (tokens_per_expert.reshape(-1) > 0).to(torch.uint8).contiguous()
            )
        else:
            counts = (
                [int(v) for v in tokens_per_expert.tolist()]
                if isinstance(tokens_per_expert, Tensor)
                else [int(v) for v in tokens_per_expert]
            )
            if len(counts) != E:
                raise ValueError(f"tokens_per_expert length {len(counts)} != E {E}")
            active_ids = [idx for idx, c in enumerate(counts) if c > 0]
            if not active_ids:
                return out

    if (
        _HAS_TRITON and packed_u8.is_cuda and scale.is_cuda and out.is_cuda
    ):  # pragma: no cover
        w_c = packed_u8.contiguous()
        s_c = _e8m0_raw_bytes(scale).contiguous()
        block_m = 32
        groups_k = 4
        if use_coalesced:
            has_active_ids = False
            has_active_mask = False
            active_ptr: Tensor = w_c
            grid_e = E
            if active_mask_cuda is not None:
                has_active_mask = True
                active_ptr = active_mask_cuda
            elif active_ids is not None and len(active_ids) < E:
                has_active_ids = True
                active_ptr = torch.tensor(
                    active_ids, dtype=torch.int32, device=packed_u8.device
                )
                grid_e = len(active_ids)
            grid = (
                grid_e,
                triton.cdiv(M, block_m),
                triton.cdiv(K // MXFP4_GROUP_SIZE, groups_k),
            )
            _mxfp4_3d_dequant_coalesced_kernel[grid](
                w_c,
                s_c,
                out,
                active_ptr,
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
                HAS_ACTIVE_IDS=has_active_ids,
                HAS_ACTIVE_MASK=has_active_mask,
                BLOCK_M=block_m,
                GROUPS_K=groups_k,
            )
            return out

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
    if use_coalesced and active_ids is not None and len(active_ids) < E:
        idx_t = torch.tensor(active_ids, dtype=torch.long, device=packed_u8.device)
        p_sel = packed_u8.index_select(0, idx_t)
        s_sel = scale.index_select(0, idx_t)
        lo = lut[(p_sel & 0x0F).to(torch.long)]
        hi = lut[((p_sel >> 4) & 0x0F).to(torch.long)]
        unpacked = torch.stack((lo, hi), dim=-1).reshape(
            len(active_ids), M, K // MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE
        )
        s_f32 = _scale_to_fp32(s_sel).unsqueeze(-1)
        dequant = (unpacked * s_f32).reshape(len(active_ids), M, K).to(out.dtype)
        out.index_copy_(0, idx_t, dequant)
        return out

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
        out = x.new_empty((*leading, half))
        out_2d = out.view(n_tok, half)
        for i0 in range(0, n_tok, _SWIGLU_TOKEN_CHUNK):
            i1 = min(i0 + _SWIGLU_TOKEN_CHUNK, n_tok)
            chunk = x_2d[i0:i1]
            g = chunk[:, :half].float().clamp(max=limit)
            u = chunk[:, half:].float().clamp(-limit, limit)
            y = F.silu(g) * u
            if p_1d is not None:
                y = y * p_1d[i0:i1].float().unsqueeze(-1)
            out_2d[i0:i1] = y.to(x.dtype)
        ctx.limit = limit
        ctx.has_probs = probs is not None
        if probs is not None:
            ctx.save_for_backward(x, probs)
        else:
            ctx.save_for_backward(x)
        return out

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

        dx = (
            torch.empty(x.shape, dtype=x.dtype, device=x.device)
            if ctx.needs_input_grad[0]
            else None
        )
        dx_2d = dx.view(n_tok, two_h) if dx is not None else None
        dp = (
            torch.empty(probs.shape, dtype=probs.dtype, device=probs.device)
            if (probs is not None and ctx.needs_input_grad[2])
            else None
        )
        dp_1d = dp.view(n_tok) if dp is not None else None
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
        return dx, None, dp


def _run_fused_swiglu_fwd_cuda(
    gate_2d: Tensor,
    up_2d: Tensor,
    probs_1d: Tensor | None,
    limit: float,
    *,
    out_shape: tuple[int, ...] | None = None,
) -> Tensor:  # pragma: no cover - CUDA Triton fast path
    n_tok, half = gate_2d.shape
    target_shape = (n_tok, half) if out_shape is None else out_shape
    out = gate_2d.new_empty(target_shape)
    if n_tok == 0 or half == 0:
        return out
    out_2d = out.view(n_tok, half)
    block_h = 1024 if half >= 1024 else triton.next_power_of_2(max(half, 32))
    grid = (n_tok, triton.cdiv(half, block_h))
    p_ptr = probs_1d.contiguous() if probs_1d is not None else gate_2d
    _fused_clamped_swiglu_fwd_kernel[grid](
        gate_2d,
        up_2d,
        p_ptr,
        out_2d,
        half,
        float(limit),
        gate_2d.stride(0),
        gate_2d.stride(1),
        up_2d.stride(0),
        up_2d.stride(1),
        out_2d.stride(0),
        out_2d.stride(1),
        HAS_PROBS=probs_1d is not None,
        BLOCK_H=block_h,
    )
    return out


def _run_fused_swiglu_bwd_cuda(
    gate_2d: Tensor,
    up_2d: Tensor,
    probs_1d: Tensor | None,
    dy_2d: Tensor,
    limit: float,
    *,
    need_dx: bool,
    need_dp: bool,
    split_out: bool,
    x_shape: tuple[int, ...] | None = None,
    probs_shape: tuple[int, ...] | None = None,
) -> tuple[
    Tensor | None, Tensor | None, Tensor | None
]:  # pragma: no cover - CUDA fast path
    n_tok, half = gate_2d.shape
    dy_c = dy_2d.contiguous()
    p_c = probs_1d.contiguous() if probs_1d is not None else gate_2d
    if need_dp and probs_1d is not None:
        dp_target_shape = (n_tok,) if probs_shape is None else probs_shape
        dp_out: Tensor | None = torch.empty(
            dp_target_shape, dtype=probs_1d.dtype, device=probs_1d.device
        )
        dp_1d: Tensor | None = dp_out.view(n_tok)
    else:
        dp_out = None
        dp_1d = None

    if split_out:
        split_target_shape = (n_tok, half) if x_shape is None else x_shape
        dg_out = (
            torch.empty(split_target_shape, dtype=gate_2d.dtype, device=gate_2d.device)
            if need_dx
            else None
        )
        du_out = (
            torch.empty(split_target_shape, dtype=up_2d.dtype, device=up_2d.device)
            if need_dx
            else None
        )
        dg_2d = dg_out.view(n_tok, half) if dg_out is not None else None
        du_2d = du_out.view(n_tok, half) if du_out is not None else None
        dx_cat: Tensor | None = None
    else:
        cat_target_shape = (n_tok, 2 * half) if x_shape is None else x_shape
        dx_cat = gate_2d.new_empty(cat_target_shape) if need_dx else None
        dx_2d = dx_cat.view(n_tok, 2 * half) if dx_cat is not None else None
        dg_out = None
        du_out = None
        dg_2d = dx_2d[:, :half] if dx_2d is not None else None
        du_2d = dx_2d[:, half:] if dx_2d is not None else None

    if n_tok == 0 or half == 0:
        if dp_out is not None:
            dp_out.zero_()
        return (dg_out, du_out, dp_out) if split_out else (dx_cat, None, dp_out)

    block_h = 1024 if half >= 1024 else triton.next_power_of_2(max(half, 32))
    dg_arg = dg_2d if dg_2d is not None else gate_2d
    du_arg = du_2d if du_2d is not None else up_2d

    if need_dp and dp_1d is not None:
        _fused_clamped_swiglu_bwd_dp_kernel[(n_tok,)](
            gate_2d,
            up_2d,
            p_c,
            dy_c,
            dg_arg,
            du_arg,
            dp_1d,
            half,
            float(limit),
            gate_2d.stride(0),
            gate_2d.stride(1),
            up_2d.stride(0),
            up_2d.stride(1),
            dy_c.stride(0),
            dy_c.stride(1),
            dg_arg.stride(0),
            dg_arg.stride(1),
            du_arg.stride(0),
            du_arg.stride(1),
            NEED_DX=need_dx,
            BLOCK_H=block_h,
        )
    elif need_dx:
        grid = (n_tok, triton.cdiv(half, block_h))
        _fused_clamped_swiglu_bwd_kernel[grid](
            gate_2d,
            up_2d,
            p_c,
            dy_c,
            dg_arg,
            du_arg,
            half,
            float(limit),
            gate_2d.stride(0),
            gate_2d.stride(1),
            up_2d.stride(0),
            up_2d.stride(1),
            dy_c.stride(0),
            dy_c.stride(1),
            dg_arg.stride(0),
            dg_arg.stride(1),
            du_arg.stride(0),
            du_arg.stride(1),
            HAS_PROBS=probs_1d is not None,
            BLOCK_H=block_h,
        )
    return (dg_out, du_out, dp_out) if split_out else (dx_cat, None, dp_out)


class _FusedSwiGLUWithLimitFn(torch.autograd.Function):
    """One-pass fused Triton forward + backward clamped SwiGLU on `[..., 2*H]`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        limit: float,
        probs: Tensor | None,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        leading = x.shape[:-1]
        two_h = x.shape[-1]
        half = two_h // 2
        x_2d = x.reshape(-1, two_h).contiguous()
        p_1d = probs.reshape(-1) if probs is not None else None
        out = _run_fused_swiglu_fwd_cuda(
            x_2d[:, :half],
            x_2d[:, half:],
            p_1d,
            limit,
            out_shape=(*leading, half),
        )
        ctx.limit = limit
        ctx.has_probs = probs is not None
        if probs is not None:
            ctx.save_for_backward(x_2d, probs)
        else:
            ctx.save_for_backward(x_2d)
        ctx.orig_shape = x.shape
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None, Tensor | None]:  # pragma: no cover - CUDA fast path
        grad_out: Tensor = grad_outputs[0]
        if ctx.has_probs:
            x_2d, probs = ctx.saved_tensors
            p_1d: Tensor | None = probs.reshape(-1)
        else:
            (x_2d,) = ctx.saved_tensors
            probs = None
            p_1d = None
        half = x_2d.shape[-1] // 2
        dy_2d = grad_out.reshape(-1, half)
        need_dx = bool(ctx.needs_input_grad[0])
        need_dp = bool(p_1d is not None and ctx.needs_input_grad[2])
        dx, _, dp = _run_fused_swiglu_bwd_cuda(
            x_2d[:, :half],
            x_2d[:, half:],
            p_1d,
            dy_2d,
            ctx.limit,
            need_dx=need_dx,
            need_dp=need_dp,
            split_out=False,
            x_shape=tuple(ctx.orig_shape),
            probs_shape=tuple(probs.shape) if probs is not None else None,
        )
        return dx, None, dp


class _SplitSwiGLUWithLimitFn(torch.autograd.Function):
    """Chunked/fused clamped SwiGLU taking separate `(gate, up)` tensors without `torch.cat`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        gate: Tensor,
        up: Tensor,
        limit: float,
        probs: Tensor | None,
        use_triton: bool,
    ) -> Tensor:
        leading = gate.shape[:-1]
        half = gate.shape[-1]
        g_2d = gate.reshape(-1, half)
        u_2d = up.reshape(-1, half)
        p_1d = probs.reshape(-1) if probs is not None else None
        if (
            use_triton and _HAS_TRITON and gate.is_cuda and up.is_cuda
        ):  # pragma: no cover
            g_c = g_2d.contiguous()
            u_c = u_2d.contiguous()
            out = _run_fused_swiglu_fwd_cuda(
                g_c, u_c, p_1d, limit, out_shape=(*leading, half)
            )
            ctx.use_triton = True
            saved_g, saved_u = g_c, u_c
        else:
            n_tok = g_2d.shape[0]
            out = gate.new_empty((*leading, half))
            out_2d = out.view(n_tok, half)
            for i0 in range(0, n_tok, _SWIGLU_TOKEN_CHUNK):
                i1 = min(i0 + _SWIGLU_TOKEN_CHUNK, n_tok)
                gc = g_2d[i0:i1].float().clamp(max=limit)
                uc = u_2d[i0:i1].float().clamp(-limit, limit)
                y = F.silu(gc) * uc
                if p_1d is not None:
                    y = y * p_1d[i0:i1].float().unsqueeze(-1)
                out_2d[i0:i1] = y.to(gate.dtype)
            ctx.use_triton = False
            saved_g, saved_u = gate, up
        ctx.limit = limit
        ctx.has_probs = probs is not None
        ctx.orig_shape = gate.shape
        if probs is not None:
            ctx.save_for_backward(saved_g, saved_u, probs)
        else:
            ctx.save_for_backward(saved_g, saved_u)
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None, Tensor | None, None]:
        grad_out: Tensor = grad_outputs[0]
        if ctx.has_probs:
            saved_g, saved_u, probs = ctx.saved_tensors
            p_1d: Tensor | None = probs.reshape(-1)
        else:
            saved_g, saved_u = ctx.saved_tensors
            probs = None
            p_1d = None
        limit: float = ctx.limit
        half = ctx.orig_shape[-1]
        dy_2d = grad_out.reshape(-1, half)
        need_dg = bool(ctx.needs_input_grad[0])
        need_du = bool(ctx.needs_input_grad[1])
        need_dp = bool(p_1d is not None and ctx.needs_input_grad[3])

        if ctx.use_triton:  # pragma: no cover - CUDA fast path
            dg, du, dp = _run_fused_swiglu_bwd_cuda(
                saved_g,
                saved_u,
                p_1d,
                dy_2d,
                limit,
                need_dx=(need_dg or need_du),
                need_dp=need_dp,
                split_out=True,
                x_shape=tuple(ctx.orig_shape),
                probs_shape=tuple(probs.shape) if probs is not None else None,
            )
            return (
                dg if need_dg else None,
                du if need_du else None,
                None,
                dp,
                None,
            )

        g_2d = saved_g.reshape(-1, half)
        u_2d = saved_u.reshape(-1, half)
        n_tok = g_2d.shape[0]
        dg = (
            torch.empty(ctx.orig_shape, dtype=saved_g.dtype, device=saved_g.device)
            if need_dg
            else None
        )
        du = (
            torch.empty(ctx.orig_shape, dtype=saved_u.dtype, device=saved_u.device)
            if need_du
            else None
        )
        dp = (
            torch.empty(probs.shape, dtype=probs.dtype, device=probs.device)
            if (need_dp and probs is not None)
            else None
        )
        dg_2d = dg.view(n_tok, half) if dg is not None else None
        du_2d = du.view(n_tok, half) if du is not None else None
        dp_1d = dp.view(n_tok) if dp is not None else None
        for i0 in range(0, n_tok, _SWIGLU_TOKEN_CHUNK):
            i1 = min(i0 + _SWIGLU_TOKEN_CHUNK, n_tok)
            g_raw = g_2d[i0:i1].float()
            u_raw = u_2d[i0:i1].float()
            g_c = g_raw.clamp(max=limit)
            u_c = u_raw.clamp(-limit, limit)
            sig = torch.sigmoid(g_c)
            silu_g = g_c * sig
            dy = dy_2d[i0:i1].float()
            if dp_1d is not None:
                dp_1d[i0:i1] = (dy * (silu_g * u_c)).sum(dim=-1).to(dp_1d.dtype)
            if dg_2d is not None or du_2d is not None:
                dy_p = (
                    dy * p_1d[i0:i1].float().unsqueeze(-1) if p_1d is not None else dy
                )
                if dg_2d is not None:
                    dsilu = sig * (1.0 + g_c * (1.0 - sig))
                    dg_val = (dy_p * u_c * dsilu) * (g_raw <= limit)
                    dg_2d[i0:i1] = dg_val.to(saved_g.dtype)
                if du_2d is not None:
                    du_val = (dy_p * silu_g) * ((u_raw >= -limit) & (u_raw <= limit))
                    du_2d[i0:i1] = du_val.to(saved_u.dtype)
        return dg, du, None, dp, None


def apply_swiglu_with_limit(
    x: Tensor,
    *,
    limit: float = DEFAULT_SWIGLU_LIMIT,
    probs: Tensor | None = None,
    up: Tensor | None = None,
) -> Tensor:
    """DeepSeek-V4.1 clamped SwiGLU in FP32 (`gate <= limit`, `|up| <= limit`).

    Matches `dsv41_ref/inference/model.py:828-837`:
      - `gate, up = x.chunk(2, dim=-1)` (or separate `x=gate, up=up` without concat)
      - `gate = gate.float().clamp(max=limit)`
      - `up = up.float().clamp(-limit, limit)`
      - `return (F.silu(gate) * up * probs).to(x.dtype)`
    Uses a one-pass fused Triton kernel on CUDA when `ART_DSV41_FUSED_SWIGLU=1`
    (default), with chunked FP32 PyTorch fallback on CPU or `ART_DSV41_FUSED_SWIGLU=0`.
    """
    use_fused = dsv41_fused_swiglu_enabled()
    if up is not None:
        return cast(
            Tensor,
            _SplitSwiGLUWithLimitFn.apply(x, up, float(limit), probs, use_fused),
        )
    if use_fused and _HAS_TRITON and x.is_cuda:  # pragma: no cover - CUDA fast path
        return cast(Tensor, _FusedSwiGLUWithLimitFn.apply(x, float(limit), probs))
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

    Saves ONLY the packed MXFP4 tensors and tiny integer `batch_sizes` for backward;
    the 3D BF16 dequantized weights are recomputed into the static scratch pool during
    backward dgrad, keeping persistent BF16 weight HBM strictly at 0 bytes. When
    `skip_forward=True` (used by `moe_tail` AC recompute cache on `fc2`), forward skips
    dequant + GEMM and returns zeros while preserving exact backward dgrad.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        packed_mxfp4: Tensor,
        scale_e8m0: Tensor,
        batch_sizes: tuple[int, ...],
        skip_forward: bool = False,
    ) -> Tensor:
        E, M, half_k = packed_mxfp4.shape
        K = half_k * 2
        ctx.save_for_backward(packed_mxfp4, scale_e8m0)
        ctx.batch_sizes = batch_sizes
        ctx.x_dtype = x.dtype
        if skip_forward:
            return x.new_zeros((int(x.shape[0]), M))
        w_bf16 = _MXFP4_SCRATCH_POOL.get((E, M, K), device=x.device, dtype=x.dtype)
        dequant_mxfp4_3d(
            packed_mxfp4,
            scale_e8m0,
            out=w_bf16,
            dtype=x.dtype,
            tokens_per_expert=batch_sizes,
        )
        return _grouped_gemm_forward(x, w_bf16, list(batch_sizes), trans_b=True)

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
        dequant_mxfp4_3d(
            packed_mxfp4,
            scale_e8m0,
            out=w_bf16,
            dtype=ctx.x_dtype,
            tokens_per_expert=batch_sizes,
        )
        dx = _grouped_gemm_forward(
            grad_out.to(ctx.x_dtype),
            w_bf16,
            list(batch_sizes),
            trans_b=False,
            grad=True,
        )
        return dx, None, None, None, None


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
        skip_forward = bool(
            self.parallel_mode == "row"
            and _SKIP_FC2_BASE_FORWARD.get()
            and torch.is_grad_enabled()
        )
        if skip_forward:
            ctx = get_active_moe_tail_context()
            if ctx is not None:
                ctx[0].stats.skipped_fc2_calls += 1
        out = cast(
            Tensor,
            _FrozenMxfp4GroupedGemmFn.apply(
                x,
                self._weight_mxfp4,
                self._scale_e8m0,
                batch_sizes,
                skip_forward,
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
        if (
            is_moe_tail_recompute_skip_active()
            and permuted_probs is not None
            and torch.is_grad_enabled()
        ):
            with _skip_fc2_base_forward_scope():
                fc2_out, _ = self.linear_fc2(act, tokens_per_expert)
            mark_moe_tail_fc2_skipped()
        else:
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
            if (
                is_moe_tail_recompute_skip_active()
                and permuted_probs is not None
                and torch.is_grad_enabled()
            ):
                with _skip_fc2_base_forward_scope():
                    fc2_out, bias = self.linear_fc2(act, tokens_per_expert)
                mark_moe_tail_fc2_skipped()
            else:
                fc2_out, bias = self.linear_fc2(act, tokens_per_expert)
            return fc2_out, bias

    _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS = FrozenMxfp4MegatronTEGroupedMLP
    return _MEGATRON_MXFP4_TE_GROUPED_MLP_CLS


__all__ = [
    "DEFAULT_SWIGLU_LIMIT",
    "DSV41_COALESCED_MXFP4_ENV",
    "DSV41_FUSED_SWIGLU_ENV",
    "DSV41_MOE_TAIL_CACHE_ENV",
    "Dsv41MoeTailCache",
    "Dsv41MoeTailCacheStats",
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
    "dsv41_coalesced_mxfp4_enabled",
    "dsv41_fused_swiglu_enabled",
    "dsv41_moe_tail_cache_enabled",
    "get_active_moe_tail_context",
    "get_frozen_mxfp4_megatron_te_grouped_mlp_cls",
    "get_mxfp4_scratch_pool",
    "install_hybrid_ep_combine_skip_hook",
    "is_moe_tail_combine_skip_active",
    "is_moe_tail_recompute_skip_active",
    "mark_moe_tail_fc2_skipped",
    "moe_tail_recompute_skip_scope",
    "quant_block_fp8",
    "quant_mxfp4",
    "replace_forward_value",
]
