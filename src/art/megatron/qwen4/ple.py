"""Qwen4 Per-Layer Embedding (PLE) with CPU-hosted 38.15 GiB n-gram table.

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextPLELayer` and
`Qwen4MoeTextNGramEmbedding` bit-for-bit:
  - Runs ONLY on layer 1 (`ple_layer_ids = [2]` 1-indexed).
  - Frozen 38.15 GiB n-gram table (`[160_003_584, 128]` BF16 across 128 HF shards)
    lives strictly in host CPU RAM (node-shared POSIX `SharedMemory` across local
    GPU ranks — 1× `38.15 GiB` per node, 0.00 GiB GPU VRAM, NOT an `nn.Parameter`
    or `nn.Buffer`, with crash-safe unlink after attach + `atexit` cleanup).
  - Exact n-gram hashing (`ngram_size=3`, `heads_per_ngram=8` -> `16` heads × `128`
    = `2048`) honoring EOS (`248044`), packed document boundaries, prefix-tree
    ancestors, and CP global token histories.
  - Exact `key_proj` (`2048 -> 8192`), `value_proj` (`2048 -> 2048`), grouped
    `Qwen4RMSNorm` (`norm_key`, `norm_query`, `norm_conv`), signed-sqrt gate,
    and 4-tap dilated (`dilation=3`) depthwise causal conv1d + SiLU (honoring
    packed document / prefix-tree / CP boundaries).

When `ART_QWEN4_PLE_OPT=1` (default):
  - Replaces the full-sequence `dist_nn.all_gather` under `CP > 1` with a lean
    cross-rank boundary halo `all_to_all_single` fetching ONLY remote ancestor
    rows for lags `{3, 6, 9}` (exact in both forward and FP32 backward).
  - Caches the frozen `@torch.no_grad()` `embeddings` tensor across AC recompute
    (PP 1F1B-safe, version-checked, weakref-auto-evicted) and gathers into a
    reusable pinned host staging buffer with async H2D DMA overlapped with
    `norm_query`.
  - Executes the PLE signed-sqrt gate and dilated causal short-conv via fused
    Triton fwd+bwd kernels on CUDA.
Set `ART_QWEN4_PLE_OPT=0` to restore the legacy eager / full-gather path.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
from typing import Any, cast
import uuid
import weakref

import numpy as np
from safetensors import safe_open
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.qwen4.hc import Qwen4RMSNorm
from art.megatron.qwen4.qsa_indexer import Qwen4PrefixTreeState, Qwen4QsaRowPlan

try:  # pragma: no cover - optional on CPU-only macOS hosts
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = cast(Any, None)
    tl = cast(Any, None)
    _HAS_TRITON = False

QWEN4_PLE_OPT_ENV = "ART_QWEN4_PLE_OPT"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_OWNED_SHM_NAMES: set[str] = set()


def qwen4_ple_opt_enabled(raw: str | None = None) -> bool:
    """Return True when lean PLE halo exchange, recompute cache, and Triton kernels are enabled."""
    value = (
        (os.environ.get(QWEN4_PLE_OPT_ENV, "1") if raw is None else raw).strip().lower()
    )
    if value == "" or value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{QWEN4_PLE_OPT_ENV} must be a boolean ('1'/'0'), got {value!r}.")


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> Tensor:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _resolve_hf_file(model_name_or_path: str, filename: str) -> Path | None:
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        candidate = local_dir / filename
        return candidate if candidate.exists() else None
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id=model_name_or_path,
                filename=filename,
                local_files_only=True,
            )
        )
    except Exception:
        return None


def _dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_name(name: str) -> torch.dtype:
    resolved = getattr(torch, name, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported PLE torch dtype name: {name!r}")
    return resolved


# ---------------------------------------------------------------------------
# Fused Triton PLE Gate & Dilated Causal Short-Conv Kernels
# ---------------------------------------------------------------------------

if _HAS_TRITON:  # pragma: no cover - CUDA fast path

    @triton.jit
    def _ple_gate_fwd_kernel(
        key_ptr,
        query_ptr,
        val_ptr,
        out_ptr,
        dot_ptr,
        sig_ptr,
        hc_count,
        H,
        inv_sqrt_h,
        SINGLE_TILE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        row_idx = n * hc_count + c
        base_kq = row_idx * H
        base_v = n * H

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < H
            k = tl.load(key_ptr + base_kq + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(query_ptr + base_kq + offs, mask=mask, other=0.0).to(tl.float32)
            dot = tl.sum(k * q, axis=0) * inv_sqrt_h
            abs_dot = tl.abs(dot)
            clamped = tl.maximum(abs_dot, 1e-6)
            sign = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
            sig = tl.sigmoid(tl.sqrt(clamped) * sign)
            tl.store(dot_ptr + row_idx, dot)
            tl.store(sig_ptr + row_idx, sig)
            v = tl.load(val_ptr + base_v + offs, mask=mask, other=0.0).to(tl.float32)
            y = sig * v
            tl.store(
                out_ptr + base_kq + offs, y.to(out_ptr.dtype.element_ty), mask=mask
            )
        else:
            dot_acc = tl.zeros([], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                mask = offs < H
                k = tl.load(key_ptr + base_kq + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                q = tl.load(query_ptr + base_kq + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                dot_acc += tl.sum(k * q, axis=0)
            dot = dot_acc * inv_sqrt_h
            abs_dot = tl.abs(dot)
            clamped = tl.maximum(abs_dot, 1e-6)
            sign = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
            sig = tl.sigmoid(tl.sqrt(clamped) * sign)
            tl.store(dot_ptr + row_idx, dot)
            tl.store(sig_ptr + row_idx, sig)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                mask = offs < H
                v = tl.load(val_ptr + base_v + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                y = sig * v
                tl.store(
                    out_ptr + base_kq + offs, y.to(out_ptr.dtype.element_ty), mask=mask
                )

    @triton.jit
    def _ple_gate_bwd_kernel(
        key_ptr,
        query_ptr,
        val_ptr,
        dy_ptr,
        dot_ptr,
        sig_ptr,
        dk_ptr,
        dq_ptr,
        dv_ptr,
        H,
        inv_sqrt_h,
        HC_COUNT: tl.constexpr,
        NEED_DK: tl.constexpr,
        NEED_DQ: tl.constexpr,
        NEED_DV: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        base_v = n * H
        row_base = n * HC_COUNT

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_H).to(tl.int64)
            mask = offs < H
            v = tl.load(val_ptr + base_v + offs, mask=mask, other=0.0).to(tl.float32)
            dv_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for c in tl.static_range(0, HC_COUNT):
                row_idx = row_base + c
                base_kq = row_idx * H
                dy = tl.load(dy_ptr + base_kq + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                sig = tl.load(sig_ptr + row_idx).to(tl.float32)
                if NEED_DV:
                    dv_acc += dy * sig
                if NEED_DK or NEED_DQ:
                    dot = tl.load(dot_ptr + row_idx).to(tl.float32)
                    d_sig = tl.sum(dy * v, axis=0)
                    d_ss = d_sig * sig * (1.0 - sig)
                    abs_dot = tl.abs(dot)
                    d_dot = tl.where(
                        abs_dot >= 1e-6,
                        d_ss * (0.5 / tl.sqrt(tl.maximum(abs_dot, 1e-6))),
                        0.0,
                    )
                    scale = d_dot * inv_sqrt_h
                    if NEED_DK:
                        q = tl.load(
                            query_ptr + base_kq + offs, mask=mask, other=0.0
                        ).to(tl.float32)
                        tl.store(
                            dk_ptr + base_kq + offs,
                            (scale * q).to(dk_ptr.dtype.element_ty),
                            mask=mask,
                        )
                    if NEED_DQ:
                        k = tl.load(key_ptr + base_kq + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        tl.store(
                            dq_ptr + base_kq + offs,
                            (scale * k).to(dq_ptr.dtype.element_ty),
                            mask=mask,
                        )
            if NEED_DV:
                tl.store(
                    dv_ptr + base_v + offs,
                    dv_acc.to(dv_ptr.dtype.element_ty),
                    mask=mask,
                )
        else:
            for c in tl.static_range(0, HC_COUNT):
                row_idx = row_base + c
                base_kq = row_idx * H
                sig = tl.load(sig_ptr + row_idx).to(tl.float32)
                if NEED_DK or NEED_DQ:
                    d_sig = tl.zeros([], dtype=tl.float32)
                    for h0 in range(0, H, BLOCK_H):
                        offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                        mask = offs < H
                        dy = tl.load(dy_ptr + base_kq + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        v = tl.load(val_ptr + base_v + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        d_sig += tl.sum(dy * v, axis=0)
                    dot = tl.load(dot_ptr + row_idx).to(tl.float32)
                    d_ss = d_sig * sig * (1.0 - sig)
                    abs_dot = tl.abs(dot)
                    d_dot = tl.where(
                        abs_dot >= 1e-6,
                        d_ss * (0.5 / tl.sqrt(tl.maximum(abs_dot, 1e-6))),
                        0.0,
                    )
                    scale = d_dot * inv_sqrt_h
                    for h0 in range(0, H, BLOCK_H):
                        offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                        mask = offs < H
                        if NEED_DK:
                            q = tl.load(
                                query_ptr + base_kq + offs, mask=mask, other=0.0
                            ).to(tl.float32)
                            tl.store(
                                dk_ptr + base_kq + offs,
                                (scale * q).to(dk_ptr.dtype.element_ty),
                                mask=mask,
                            )
                        if NEED_DQ:
                            k = tl.load(
                                key_ptr + base_kq + offs, mask=mask, other=0.0
                            ).to(tl.float32)
                            tl.store(
                                dq_ptr + base_kq + offs,
                                (scale * k).to(dq_ptr.dtype.element_ty),
                                mask=mask,
                            )
            if NEED_DV:
                for h0 in range(0, H, BLOCK_H):
                    offs = h0 + tl.arange(0, BLOCK_H).to(tl.int64)
                    mask = offs < H
                    dv_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
                    for c in tl.static_range(0, HC_COUNT):
                        row_idx = row_base + c
                        base_kq = row_idx * H
                        sig = tl.load(sig_ptr + row_idx).to(tl.float32)
                        dy = tl.load(dy_ptr + base_kq + offs, mask=mask, other=0.0).to(
                            tl.float32
                        )
                        dv_acc += dy * sig
                    tl.store(
                        dv_ptr + base_v + offs,
                        dv_acc.to(dv_ptr.dtype.element_ty),
                        mask=mask,
                    )

    @triton.jit
    def _ple_short_conv_contig_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        S,
        C,
        K: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        base_b = b * S * C

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, K):
            lag = (K - 1 - k) * DILATION
            src_s = offs_s - lag
            valid = (src_s >= 0) & mask_s
            x_val = tl.load(
                x_ptr + base_b + src_s[:, None] * C + offs_c[None, :],
                mask=valid[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc += x_val * w_val[None, :]
        out_ty = out_ptr.dtype.element_ty
        acc_q = acc.to(out_ty).to(tl.float32)
        y = acc_q * tl.sigmoid(acc_q)
        tl.store(
            out_ptr + base_b + offs_s[:, None] * C + offs_c[None, :],
            y.to(out_ty),
            mask=mask_s[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _ple_short_conv_contig_bwd_preact_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        gz_ptr,
        partial_dw_ptr,
        S,
        C,
        S_TILES,
        C_TILES: tl.constexpr,
        K: tl.constexpr,
        DILATION: tl.constexpr,
        NEED_DW: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        mask = mask_s[:, None] & mask_c[None, :]
        base_b = b * S * C

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, K):
            lag = (K - 1 - k) * DILATION
            src_s = offs_s - lag
            valid = (src_s >= 0) & mask_s
            x_val = tl.load(
                x_ptr + base_b + src_s[:, None] * C + offs_c[None, :],
                mask=valid[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc += x_val * w_val[None, :]

        dy = tl.load(
            dy_ptr + base_b + offs_s[:, None] * C + offs_c[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sig = tl.sigmoid(acc)
        gz = dy * (sig * (1.0 + acc * (1.0 - sig)))
        tl.store(
            gz_ptr + base_b + offs_s[:, None] * C + offs_c[None, :],
            gz,
            mask=mask,
        )

        if NEED_DW:
            tile_idx = (b * S_TILES + pid_s) * C_TILES + pid_c
            partial_base = tile_idx * K * BLOCK_C
            local_c = tl.arange(0, BLOCK_C).to(tl.int64)
            for k in tl.static_range(0, K):
                lag = (K - 1 - k) * DILATION
                src_s = offs_s - lag
                valid = (src_s >= 0) & mask_s
                x_val = tl.load(
                    x_ptr + base_b + src_s[:, None] * C + offs_c[None, :],
                    mask=valid[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                dw_tile = tl.sum(tl.where(mask, gz * x_val, 0.0), axis=0)
                tl.store(
                    partial_dw_ptr + partial_base + k * BLOCK_C + local_c,
                    dw_tile,
                    mask=mask_c,
                )

    @triton.jit
    def _ple_short_conv_contig_bwd_dx_kernel(
        gz_ptr,
        w_ptr,
        dx_ptr,
        S,
        C,
        K: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        base_b = b * S * C

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, K):
            lag = (K - 1 - k) * DILATION
            dst_s = offs_s + lag
            valid = (dst_s < S) & mask_s
            gz = tl.load(
                gz_ptr + base_b + dst_s[:, None] * C + offs_c[None, :],
                mask=valid[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc += gz * w_val[None, :]
        tl.store(
            dx_ptr + base_b + offs_s[:, None] * C + offs_c[None, :],
            acc.to(dx_ptr.dtype.element_ty),
            mask=mask_s[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _ple_short_conv_anc_fwd_kernel(
        src_x_ptr,
        anc_ptr,
        w_ptr,
        out_ptr,
        n_tok,
        n_src,
        C,
        K: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_t = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_t = offs_t < n_tok
        mask_c = offs_c < C

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, K):
            anc = tl.load(anc_ptr + offs_t * K + k, mask=mask_t, other=-1).to(tl.int64)
            valid_a = mask_t & (anc >= 0) & (anc < n_src)
            safe_a = tl.where(valid_a, anc, 0)
            x_val = tl.load(
                src_x_ptr + safe_a[:, None] * C + offs_c[None, :],
                mask=valid_a[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc += x_val * w_val[None, :]
        out_ty = out_ptr.dtype.element_ty
        acc_q = acc.to(out_ty).to(tl.float32)
        y = acc_q * tl.sigmoid(acc_q)
        tl.store(
            out_ptr + offs_t[:, None] * C + offs_c[None, :],
            y.to(out_ty),
            mask=mask_t[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _ple_short_conv_anc_bwd_kernel(
        src_x_ptr,
        anc_ptr,
        w_ptr,
        dy_ptr,
        dsrc_f32_ptr,
        partial_dw_ptr,
        n_tok,
        n_src,
        C,
        C_TILES: tl.constexpr,
        K: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_t = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_t = offs_t < n_tok
        mask_c = offs_c < C
        mask = mask_t[:, None] & mask_c[None, :]

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, K):
            anc = tl.load(anc_ptr + offs_t * K + k, mask=mask_t, other=-1).to(tl.int64)
            valid_a = mask_t & (anc >= 0) & (anc < n_src)
            safe_a = tl.where(valid_a, anc, 0)
            x_val = tl.load(
                src_x_ptr + safe_a[:, None] * C + offs_c[None, :],
                mask=valid_a[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            acc += x_val * w_val[None, :]

        dy = tl.load(
            dy_ptr + offs_t[:, None] * C + offs_c[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        sig = tl.sigmoid(acc)
        gz = dy * (sig * (1.0 + acc * (1.0 - sig)))

        partial_base = (pid_s * C_TILES + pid_c) * K * BLOCK_C
        local_c = tl.arange(0, BLOCK_C).to(tl.int64)
        for k in tl.static_range(0, K):
            anc = tl.load(anc_ptr + offs_t * K + k, mask=mask_t, other=-1).to(tl.int64)
            valid_a = mask_t & (anc >= 0) & (anc < n_src)
            safe_a = tl.where(valid_a, anc, 0)
            vmask = valid_a[:, None] & mask_c[None, :]
            if NEED_DW:
                x_val = tl.load(
                    src_x_ptr + safe_a[:, None] * C + offs_c[None, :],
                    mask=vmask,
                    other=0.0,
                ).to(tl.float32)
                dw_tile = tl.sum(tl.where(vmask, gz * x_val, 0.0), axis=0)
                tl.store(
                    partial_dw_ptr + partial_base + k * BLOCK_C + local_c,
                    dw_tile,
                    mask=mask_c,
                )
            if NEED_DX:
                w_val = tl.load(w_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(
                    tl.float32
                )
                contrib = gz * w_val[None, :]
                tl.atomic_add(
                    dsrc_f32_ptr + safe_a[:, None] * C + offs_c[None, :],
                    contrib,
                    mask=vmask,
                )

    @triton.jit
    def _ple_dw_reduce_kernel(
        partial_dw_ptr,
        dw_ptr,
        C,
        num_tiles,
        C_TILES: tl.constexpr,
        K: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C
        local_c = tl.arange(0, BLOCK_C).to(tl.int64)
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        t0 = 0
        while t0 < num_tiles:
            t = t0 + offs_t
            idx = ((t[:, None] * C_TILES + pid_c) * K + k) * BLOCK_C + local_c[None, :]
            acc += tl.load(
                partial_dw_ptr + idx,
                mask=(t[:, None] < num_tiles) & mask_c[None, :],
                other=0.0,
            )
            t0 += BLOCK_T
        dw_c = tl.sum(acc, axis=0)
        tl.store(
            dw_ptr + offs_c * K + k,
            dw_c.to(dw_ptr.dtype.element_ty),
            mask=mask_c,
        )


class _FusedPleGateFn(torch.autograd.Function):
    """Fused Triton PLE signed-sqrt gate: `sigmoid(ssqrt((k*q).sum/sqrt(H))) * v`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        key_normed: Tensor,
        query_normed: Tensor,
        value: Tensor,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        bsz, seq_len, hc_count, hidden_size = key_normed.shape
        out_dtype = torch.promote_types(
            torch.promote_types(key_normed.dtype, query_normed.dtype), value.dtype
        )
        out = torch.empty(
            (bsz, seq_len, hc_count * hidden_size),
            dtype=out_dtype,
            device=key_normed.device,
        )
        n_tok = bsz * seq_len
        ctx.key_shape = key_normed.shape
        ctx.query_shape = query_normed.shape
        ctx.val_shape = value.shape
        ctx.key_dtype = key_normed.dtype
        ctx.query_dtype = query_normed.dtype
        ctx.val_dtype = value.dtype
        ctx.hc_count = int(hc_count)
        ctx.hidden_size = int(hidden_size)
        ctx.device = key_normed.device
        if n_tok == 0 or hidden_size == 0:
            ctx.empty = True
            return out

        k_c = key_normed.contiguous()
        q_c = query_normed.contiguous()
        v_c = value.contiguous()
        dot = torch.empty((n_tok, hc_count), dtype=torch.float32, device=k_c.device)
        sig = torch.empty((n_tok, hc_count), dtype=torch.float32, device=k_c.device)
        block_h = min(2048, triton.next_power_of_2(max(hidden_size, 32)))
        single_tile = hidden_size <= block_h
        num_warps = 8 if block_h >= 1024 else 4
        inv_sqrt_h = 1.0 / math.sqrt(float(hidden_size))

        with torch.cuda.device(k_c.device):
            _ple_gate_fwd_kernel[(n_tok, hc_count)](
                k_c,
                q_c,
                v_c,
                out,
                dot,
                sig,
                hc_count,
                hidden_size,
                inv_sqrt_h,
                SINGLE_TILE=single_tile,
                BLOCK_H=block_h,
                num_warps=num_warps,
            )

        ctx.empty = False
        ctx.n_tok = n_tok
        ctx.block_h = block_h
        ctx.single_tile = single_tile
        ctx.num_warps = num_warps
        ctx.inv_sqrt_h = inv_sqrt_h
        ctx.save_for_backward(k_c, q_c, v_c, dot, sig)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:  # pragma: no cover
        need_dk = bool(ctx.needs_input_grad[0])
        need_dq = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        if ctx.empty:
            return (
                torch.zeros(ctx.key_shape, dtype=ctx.key_dtype, device=ctx.device)
                if need_dk
                else None,
                torch.zeros(ctx.query_shape, dtype=ctx.query_dtype, device=ctx.device)
                if need_dq
                else None,
                torch.zeros(ctx.val_shape, dtype=ctx.val_dtype, device=ctx.device)
                if need_dv
                else None,
            )
        if not need_dk and not need_dq and not need_dv:
            return None, None, None

        k_c, q_c, v_c, dot, sig = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        dk = (
            torch.empty(ctx.key_shape, dtype=ctx.key_dtype, device=k_c.device)
            if need_dk
            else None
        )
        dq = (
            torch.empty(ctx.query_shape, dtype=ctx.query_dtype, device=q_c.device)
            if need_dq
            else None
        )
        dv = (
            torch.empty(ctx.val_shape, dtype=ctx.val_dtype, device=v_c.device)
            if need_dv
            else None
        )

        with torch.cuda.device(k_c.device):
            _ple_gate_bwd_kernel[(int(ctx.n_tok),)](
                k_c,
                q_c,
                v_c,
                dy_c,
                dot,
                sig,
                dk if dk is not None else k_c,
                dq if dq is not None else q_c,
                dv if dv is not None else v_c,
                int(ctx.hidden_size),
                float(ctx.inv_sqrt_h),
                HC_COUNT=int(ctx.hc_count),
                NEED_DK=need_dk,
                NEED_DQ=need_dq,
                NEED_DV=need_dv,
                SINGLE_TILE=bool(ctx.single_tile),
                BLOCK_H=int(ctx.block_h),
                num_warps=int(ctx.num_warps),
            )
        return dk, dq, dv


class _FusedPleShortConvContiguousFn(torch.autograd.Function):
    """Fused Triton dilated causal depthwise conv1d + SiLU on contiguous `[B, S, C]`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_bsd: Tensor,
        weight: Tensor,
        dilation: int,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        bsz, seq_len, channels = x_bsd.shape
        kernel_size = int(weight.shape[1])
        out = torch.empty(x_bsd.shape, dtype=x_bsd.dtype, device=x_bsd.device)
        ctx.x_shape = x_bsd.shape
        ctx.x_dtype = x_bsd.dtype
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.dilation = int(dilation)
        ctx.kernel_size = kernel_size
        ctx.device = x_bsd.device
        if bsz == 0 or seq_len == 0 or channels == 0:
            ctx.empty = True
            return out

        x_c = x_bsd.contiguous()
        w_c = weight.contiguous()
        block_s = 32
        block_c = 128
        grid = (
            triton.cdiv(seq_len, block_s),
            triton.cdiv(channels, block_c),
            bsz,
        )
        with torch.cuda.device(x_c.device):
            _ple_short_conv_contig_fwd_kernel[grid](
                x_c,
                w_c,
                out,
                seq_len,
                channels,
                K=kernel_size,
                DILATION=int(dilation),
                BLOCK_S=block_s,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.empty = False
        ctx.block_s = block_s
        ctx.block_c = block_c
        ctx.save_for_backward(x_c, w_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, Tensor | None, None]:  # pragma: no cover
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if ctx.empty:
            return (
                torch.zeros(ctx.x_shape, dtype=ctx.x_dtype, device=ctx.device)
                if need_dx
                else None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.device)
                if need_dw
                else None,
                None,
            )
        if not need_dx and not need_dw:
            return None, None, None

        x_c, w_c = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        bsz, seq_len, channels = x_c.shape
        kernel_size = int(ctx.kernel_size)
        dilation = int(ctx.dilation)
        block_s = int(ctx.block_s)
        block_c = int(ctx.block_c)
        s_tiles = triton.cdiv(seq_len, block_s)
        c_tiles = triton.cdiv(channels, block_c)
        total_tiles = bsz * s_tiles

        gz = torch.empty(x_c.shape, dtype=torch.float32, device=x_c.device)
        partial_dw = (
            torch.empty(
                (total_tiles, c_tiles, kernel_size, block_c),
                dtype=torch.float32,
                device=x_c.device,
            )
            if need_dw
            else w_c
        )
        dx = (
            torch.empty(x_c.shape, dtype=ctx.x_dtype, device=x_c.device)
            if need_dx
            else None
        )
        dw = (
            torch.empty(ctx.w_shape, dtype=ctx.w_dtype, device=w_c.device)
            if need_dw
            else None
        )

        with torch.cuda.device(x_c.device):
            _ple_short_conv_contig_bwd_preact_kernel[(s_tiles, c_tiles, bsz)](
                x_c,
                w_c,
                dy_c,
                gz,
                partial_dw,
                seq_len,
                channels,
                s_tiles,
                C_TILES=c_tiles,
                K=kernel_size,
                DILATION=dilation,
                NEED_DW=need_dw,
                BLOCK_S=block_s,
                BLOCK_C=block_c,
                num_warps=4,
            )
            if need_dx:
                assert dx is not None
                _ple_short_conv_contig_bwd_dx_kernel[(s_tiles, c_tiles, bsz)](
                    gz,
                    w_c,
                    dx,
                    seq_len,
                    channels,
                    K=kernel_size,
                    DILATION=dilation,
                    BLOCK_S=block_s,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
            if need_dw:
                assert dw is not None
                _ple_dw_reduce_kernel[(c_tiles, kernel_size)](
                    partial_dw,
                    dw,
                    channels,
                    total_tiles,
                    C_TILES=c_tiles,
                    K=kernel_size,
                    BLOCK_C=block_c,
                    BLOCK_T=64,
                    num_warps=4,
                )
        return dx, dw, None


class _FusedPleShortConvAncestorFn(torch.autograd.Function):
    """Fused Triton dilated causal depthwise conv1d + SiLU using an ancestor table `[n_tok, K]`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        src_x: Tensor,  # [N_src, C]
        anc_idx: Tensor,  # [n_tok, K] int64 (-1 = zero)
        weight: Tensor,  # [C, K]
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        n_src, channels = src_x.shape
        n_tok, kernel_size = anc_idx.shape
        out = torch.empty((n_tok, channels), dtype=src_x.dtype, device=src_x.device)
        ctx.src_shape = src_x.shape
        ctx.src_dtype = src_x.dtype
        ctx.w_shape = weight.shape
        ctx.w_dtype = weight.dtype
        ctx.kernel_size = int(kernel_size)
        ctx.device = src_x.device
        if n_tok == 0 or channels == 0:
            ctx.empty = True
            return out

        src_c = src_x.contiguous()
        anc_c = anc_idx.contiguous()
        w_c = weight.contiguous()
        block_s = 32
        block_c = 128
        grid = (triton.cdiv(n_tok, block_s), triton.cdiv(channels, block_c))
        with torch.cuda.device(src_c.device):
            _ple_short_conv_anc_fwd_kernel[grid](
                src_c,
                anc_c,
                w_c,
                out,
                n_tok,
                n_src,
                channels,
                K=int(kernel_size),
                BLOCK_S=block_s,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.empty = False
        ctx.block_s = block_s
        ctx.block_c = block_c
        ctx.save_for_backward(src_c, anc_c, w_c)
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None, Tensor | None]:  # pragma: no cover
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[2])
        if ctx.empty:
            return (
                torch.zeros(ctx.src_shape, dtype=ctx.src_dtype, device=ctx.device)
                if need_dx
                else None,
                None,
                torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=ctx.device)
                if need_dw
                else None,
            )
        if not need_dx and not need_dw:
            return None, None, None

        src_c, anc_c, w_c = ctx.saved_tensors
        dy_c = grad_outputs[0].contiguous()
        n_src, channels = src_c.shape
        n_tok = int(anc_c.shape[0])
        kernel_size = int(ctx.kernel_size)
        block_s = int(ctx.block_s)
        block_c = int(ctx.block_c)
        s_tiles = triton.cdiv(n_tok, block_s)
        c_tiles = triton.cdiv(channels, block_c)

        dsrc_f32 = (
            torch.zeros((n_src, channels), dtype=torch.float32, device=src_c.device)
            if need_dx
            else src_c
        )
        partial_dw = (
            torch.empty(
                (s_tiles, c_tiles, kernel_size, block_c),
                dtype=torch.float32,
                device=src_c.device,
            )
            if need_dw
            else w_c
        )
        dw = (
            torch.empty(ctx.w_shape, dtype=ctx.w_dtype, device=w_c.device)
            if need_dw
            else None
        )

        with torch.cuda.device(src_c.device):
            _ple_short_conv_anc_bwd_kernel[(s_tiles, c_tiles)](
                src_c,
                anc_c,
                w_c,
                dy_c,
                dsrc_f32,
                partial_dw,
                n_tok,
                n_src,
                channels,
                C_TILES=c_tiles,
                K=kernel_size,
                NEED_DX=need_dx,
                NEED_DW=need_dw,
                BLOCK_S=block_s,
                BLOCK_C=block_c,
                num_warps=4,
            )
            if need_dw:
                assert dw is not None
                _ple_dw_reduce_kernel[(c_tiles, kernel_size)](
                    partial_dw,
                    dw,
                    channels,
                    s_tiles,
                    C_TILES=c_tiles,
                    K=kernel_size,
                    BLOCK_C=block_c,
                    BLOCK_T=64,
                    num_warps=4,
                )

        dsrc = dsrc_f32.to(dtype=ctx.src_dtype).contiguous() if need_dx else None
        return dsrc, None, dw


@torch.compiler.disable
def fused_ple_gate(
    key_normed: Tensor,
    query_normed: Tensor,
    value: Tensor,
) -> Tensor:
    """Compute PLE signed-sqrt gate output `[B, S, hc_count * H]`."""
    if (
        qwen4_ple_opt_enabled()
        and _HAS_TRITON
        and key_normed.is_cuda
        and query_normed.is_cuda
        and value.is_cuda
    ):
        return cast(Tensor, _FusedPleGateFn.apply(key_normed, query_normed, value))
    hidden_size = int(key_normed.shape[-1])
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
        float(hidden_size)
    )
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    return (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)


@torch.compiler.disable
def _ple_short_conv_with_ancestors(
    src_x: Tensor,  # [N_src, C]
    anc_idx: Tensor,  # [n_tok, K] int64 (-1 = zero)
    weight: Tensor,  # [C, K]
) -> Tensor:
    """Apply dilated depthwise conv1d + SiLU using an ancestor index table."""
    if (
        qwen4_ple_opt_enabled()
        and _HAS_TRITON
        and src_x.is_cuda
        and anc_idx.is_cuda
        and weight.is_cuda
        and anc_idx.device == src_x.device
        and weight.device == src_x.device
    ):
        return cast(
            Tensor,
            _FusedPleShortConvAncestorFn.apply(
                src_x, anc_idx, weight.to(dtype=src_x.dtype)
            ),
        )
    n_src, channels = src_x.shape
    n_tok, kernel_size = anc_idx.shape
    w = weight.to(dtype=src_x.dtype)
    if n_tok == 0:
        return src_x.new_empty((0, channels))
    zero_row = src_x.new_zeros((1, channels))
    x_with_zero = torch.cat((src_x, zero_row), dim=0)
    safe_anc = torch.where((anc_idx >= 0) & (anc_idx < n_src), anc_idx, n_src)
    acc = src_x.new_zeros((n_tok, channels))
    for k_idx in range(kernel_size):
        acc = acc + x_with_zero[safe_anc[:, k_idx]] * w[:, k_idx]
    return F.silu(acc)


# ---------------------------------------------------------------------------
# Lean CP 9-Token Boundary Halo Plan & Custom Autograd Exchange
# ---------------------------------------------------------------------------


def _evict_cp_halo_plan_entry(
    cache: dict[
        int,
        tuple[
            object,
            weakref.ReferenceType[Any],
            dict[torch.device, _PleCpHaloPlan],
        ],
    ],
    plan_id: int,
    token: object,
) -> None:
    entry = cache.get(plan_id)
    if entry is not None and entry[0] is token:
        del cache[plan_id]


@dataclass(frozen=True)
class _PleCpHaloPlan:
    """Minimal CP halo exchange plan for Layer-1 PLE dilated causal conv1d."""

    valid_n: int
    total_send: int
    total_recv: int
    send_splits: tuple[int, ...]
    recv_splits: tuple[int, ...]
    send_local_rows: Tensor  # [total_send] int64 on device
    local_anc_idx: Tensor  # [valid_n, K] int64 on device (-1 = zero, >=valid_n = halo)
    has_any_exchange: bool


class _PleCpHaloExchangeFn(torch.autograd.Function):
    """Exact lean `all_to_all_single` halo fetch (forward) + FP32 scatter-add (backward)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_valid: Tensor,  # [valid_n, C]
        send_local_rows: Tensor,  # [total_send] int64
        send_splits: tuple[int, ...],
        recv_splits: tuple[int, ...],
        cp_group: Any,
        has_any_exchange: bool,
    ) -> Tensor:
        valid_n, channels = x_valid.shape
        total_recv = sum(recv_splits)
        ctx.valid_n = int(valid_n)
        ctx.channels = int(channels)
        ctx.x_dtype = x_valid.dtype
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.cp_group = cp_group
        ctx.has_any_exchange = bool(has_any_exchange)
        ctx.save_for_backward(send_local_rows)

        if not has_any_exchange:
            return x_valid.new_empty((0, channels))

        if send_local_rows.numel() > 0:
            send_buf = x_valid.index_select(0, send_local_rows).contiguous()
        else:
            send_buf = x_valid.new_empty((0, channels))
        recv_buf = torch.empty(
            (total_recv, channels), dtype=x_valid.dtype, device=x_valid.device
        )
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=list(recv_splits),
            input_split_sizes=list(send_splits),
            group=cp_group,
        )
        return recv_buf

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[Tensor | None, None, None, None, None, None]:
        grad_recv: Tensor = grad_outputs[0]
        (send_local_rows,) = ctx.saved_tensors
        valid_n = int(ctx.valid_n)
        channels = int(ctx.channels)
        if not ctx.has_any_exchange:
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None, None
            return (
                torch.zeros(
                    (valid_n, channels), dtype=ctx.x_dtype, device=grad_recv.device
                ),
                None,
                None,
                None,
                None,
                None,
            )

        total_send = sum(ctx.send_splits)
        grad_recv_f32 = grad_recv.float().contiguous()
        grad_send_f32 = torch.empty(
            (total_send, channels), dtype=torch.float32, device=grad_recv.device
        )
        torch.distributed.all_to_all_single(
            grad_send_f32,
            grad_recv_f32,
            output_split_sizes=list(ctx.send_splits),
            input_split_sizes=list(ctx.recv_splits),
            group=ctx.cp_group,
        )
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None

        grad_x_f32 = torch.zeros(
            (valid_n, channels), dtype=torch.float32, device=grad_recv.device
        )
        if total_send > 0:
            grad_x_f32.index_add_(0, send_local_rows, grad_send_f32)
        return grad_x_f32.to(dtype=ctx.x_dtype), None, None, None, None, None


def _resolve_cp_rank(cp_state: Any, cp_group: Any) -> int:
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized() and not isinstance(cp_group, str):
        return int(dist.get_rank(group=cp_group))
    rank_attr = getattr(getattr(cp_state, "rank_plan", None), "cp_rank", None)
    if rank_attr is not None:
        return int(rank_attr)
    return 0


def _build_ple_cp_halo_plan(
    row_plan: Qwen4QsaRowPlan,
    cp_state: Any,
    device: torch.device,
) -> _PleCpHaloPlan:
    """Build exact cross-rank 9-token boundary halo plan for Layer-1 PLE short-conv."""
    assert row_plan.ple_local_to_global is not None
    assert row_plan.ple_conv_ancestors is not None
    cp_group = cp_state.cp_group
    layout_index = cp_state.rank_plan.token_layout_index
    cp_size = len(layout_index.token_counts_by_rank)
    my_rank = _resolve_cp_rank(cp_state, cp_group)
    global_seq_len = int(row_plan.ple_global_seq_len)
    valid_n = int(row_plan.ple_local_to_global.shape[0])
    anc_gpu = row_plan.ple_conv_ancestors
    kernel_size = int(anc_gpu.shape[1]) if anc_gpu.ndim == 2 else 4
    n_tok = min(valid_n, int(anc_gpu.shape[0]))

    # 1. Resolve global -> (owner_rank, owner_local_row) with ZERO comms when
    #    `ownership_ranges_by_rank` is present on `token_layout_index`.
    owner_rank = torch.full((global_seq_len,), -1, dtype=torch.int32)
    owner_local_row = torch.full((global_seq_len,), -1, dtype=torch.int64)
    ranges_by_rank = getattr(layout_index, "ownership_ranges_by_rank", None)
    if ranges_by_rank is not None and len(ranges_by_rank) == cp_size:
        for r, ranges in enumerate(ranges_by_rank):
            for g_start, g_end, l_start in ranges:
                gs = max(0, int(g_start))
                ge = min(global_seq_len, int(g_end))
                if ge <= gs:
                    continue
                owner_rank[gs:ge] = r
                owner_local_row[gs:ge] = torch.arange(
                    int(l_start) + (gs - int(g_start)),
                    int(l_start) + (ge - int(g_start)),
                    dtype=torch.int64,
                )
    else:
        # Fallback for synthetic mocks lacking `ownership_ranges_by_rank`:
        # gather only int64 global ids (`8 B/tok`, never hidden states).
        valid_t = torch.tensor([valid_n], dtype=torch.int64, device=device)
        all_valid = [torch.empty_like(valid_t) for _ in range(cp_size)]
        torch.distributed.all_gather(all_valid, valid_t, group=cp_group)
        max_n = int(max(int(v[0].item()) for v in all_valid))
        g_pad = torch.full((max_n,), -1, dtype=torch.int64, device=device)
        if valid_n > 0:
            g_pad[:valid_n].copy_(row_plan.ple_local_to_global)
        gathered_g = [torch.empty_like(g_pad) for _ in range(cp_size)]
        torch.distributed.all_gather(gathered_g, g_pad, group=cp_group)
        for r, r_g in enumerate(gathered_g):
            r_g_cpu = r_g.detach().to(device="cpu", dtype=torch.int64)
            valid_mask = (r_g_cpu >= 0) & (r_g_cpu < global_seq_len)
            if bool(valid_mask.any()):
                g_ids = r_g_cpu[valid_mask]
                l_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                owner_rank[g_ids] = r
                owner_local_row[g_ids] = l_rows

    # 2. Identify unique remote ancestor rows needed by this rank.
    if n_tok > 0 and global_seq_len > 0:
        anc_cpu = anc_gpu[:n_tok].detach().to(device="cpu", dtype=torch.int64)
        in_bounds = (anc_cpu >= 0) & (anc_cpu < global_seq_len)
        safe_g = anc_cpu.clamp(0, global_seq_len - 1)
        anc_owner = torch.where(
            in_bounds,
            owner_rank[safe_g],
            torch.full_like(safe_g, -1, dtype=torch.int32),
        )
        is_local = in_bounds & (anc_owner == my_rank)
        is_remote = in_bounds & (anc_owner >= 0) & (anc_owner != my_rank)

        if bool(is_remote.any()):
            remote_globals = torch.unique(anc_cpu[is_remote], sorted=True)
            remote_owners = owner_rank[remote_globals]
            recv_splits_list: list[int] = []
            ordered_globals_parts: list[Tensor] = []
            req_local_parts: list[Tensor] = []
            for src_r in range(cp_size):
                mask_r = remote_owners == src_r
                g_r = remote_globals[mask_r]
                recv_splits_list.append(int(g_r.numel()))
                if g_r.numel() > 0:
                    ordered_globals_parts.append(g_r)
                    req_local_parts.append(owner_local_row[g_r])
            ordered_remote_globals = torch.cat(ordered_globals_parts, dim=0)
            req_remote_local_rows = torch.cat(req_local_parts, dim=0)
        else:
            recv_splits_list = [0] * cp_size
            ordered_remote_globals = torch.empty((0,), dtype=torch.int64)
            req_remote_local_rows = torch.empty((0,), dtype=torch.int64)

        total_recv = sum(recv_splits_list)
        local_anc_cpu = torch.full_like(anc_cpu, -1)
        if bool(is_local.any()):
            local_anc_cpu = torch.where(
                is_local, owner_local_row[safe_g], local_anc_cpu
            )
        if total_recv > 0:
            global_to_slot = torch.full((global_seq_len,), -1, dtype=torch.int64)
            global_to_slot[ordered_remote_globals] = valid_n + torch.arange(
                total_recv, dtype=torch.int64
            )
            local_anc_cpu = torch.where(
                is_remote, global_to_slot[safe_g], local_anc_cpu
            )
        local_anc_idx = local_anc_cpu.to(device=device, dtype=torch.int64).contiguous()
    else:
        recv_splits_list = [0] * cp_size
        total_recv = 0
        req_remote_local_rows = torch.empty((0,), dtype=torch.int64)
        local_anc_idx = torch.empty((0, kernel_size), dtype=torch.int64, device=device)

    # 3. Exchange tiny [cp_size] request counts -> symmetric traffic matrix across ranks.
    recv_counts_gpu = torch.tensor(recv_splits_list, dtype=torch.int64, device=device)
    all_recv_counts = [torch.empty_like(recv_counts_gpu) for _ in range(cp_size)]
    torch.distributed.all_gather(all_recv_counts, recv_counts_gpu, group=cp_group)
    send_splits = tuple(
        int(all_recv_counts[dst][my_rank].item()) for dst in range(cp_size)
    )
    recv_splits = tuple(recv_splits_list)
    total_send = sum(send_splits)
    has_any_exchange = any(int(row.sum().item()) > 0 for row in all_recv_counts)

    if has_any_exchange:
        req_rows_gpu = req_remote_local_rows.to(
            device=device, dtype=torch.int64
        ).contiguous()
        send_local_rows = torch.empty((total_send,), dtype=torch.int64, device=device)
        torch.distributed.all_to_all_single(
            send_local_rows,
            req_rows_gpu,
            output_split_sizes=list(send_splits),
            input_split_sizes=list(recv_splits),
            group=cp_group,
        )
    else:
        send_local_rows = torch.empty((0,), dtype=torch.int64, device=device)

    return _PleCpHaloPlan(
        valid_n=valid_n,
        total_send=total_send,
        total_recv=total_recv,
        send_splits=send_splits,
        recv_splits=recv_splits,
        send_local_rows=send_local_rows,
        local_anc_idx=local_anc_idx,
        has_any_exchange=has_any_exchange,
    )


# ---------------------------------------------------------------------------
# AC Recompute Cache & Reusable Pinned Host Staging Buffer
# ---------------------------------------------------------------------------


@dataclass
class PleRecomputeCacheStats:
    """Counters for Layer-1 PLE frozen embedding AC recompute cache."""

    stores: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    pinned_staging_allocs: int = 0


class _PleEmbeddingRecomputeCache:
    """PP 1F1B-safe bounded cache for frozen Layer-1 PLE embeddings across AC recompute.

    Keys include `(id(input_ids), input_ids._version, id(qwen4_state), ...)` and
    validate weakrefs on lookup, with `weakref.finalize` auto-eviction so tensors
    are immediately reclaimed on GC / OOM / aborted backward.
    """

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[
            tuple[Any, ...],
            tuple[
                object,
                weakref.ReferenceType[Tensor],
                weakref.ReferenceType[Any] | None,
                Tensor,
            ],
        ] = OrderedDict()
        self.stats = PleRecomputeCacheStats()

    def _evict_key(self, key: tuple[Any, ...], token: object) -> None:
        entry = self._entries.get(key)
        if entry is not None and entry[0] is token:
            del self._entries[key]
            self.stats.evictions += 1

    def pop_match(
        self,
        key: tuple[Any, ...],
        input_ids: Tensor,
        qwen4_state: Any,
    ) -> Tensor | None:
        entry = self._entries.get(key)
        if entry is None:
            self.stats.misses += 1
            return None
        _token, ids_ref, state_ref, emb = entry
        if ids_ref() is not input_ids or (
            state_ref is not None and state_ref() is not qwen4_state
        ):
            del self._entries[key]
            self.stats.misses += 1
            return None
        del self._entries[key]
        self.stats.hits += 1
        return emb

    def store(
        self,
        key: tuple[Any, ...],
        input_ids: Tensor,
        qwen4_state: Any,
        embeddings: Tensor,
    ) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
        while len(self._entries) >= self._max_entries:
            self._entries.popitem(last=False)
            self.stats.evictions += 1
        token = object()
        ids_ref = weakref.ref(input_ids)
        state_ref = weakref.ref(qwen4_state) if qwen4_state is not None else None
        self._entries[key] = (token, ids_ref, state_ref, embeddings.detach())
        weakref.finalize(input_ids, self._evict_key, key, token)
        if qwen4_state is not None:
            try:
                weakref.finalize(qwen4_state, self._evict_key, key, token)
            except TypeError:
                pass
        self.stats.stores += 1

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


@dataclass
class _PinnedPleStagingSlot:
    buf: Tensor
    capacity_rows: int
    head_dim: int
    dtype: torch.dtype
    pinned: bool
    last_h2d_event: Any = None


def _in_non_reentrant_checkpoint() -> bool:
    """Return True when inside `torch.utils.checkpoint(..., use_reentrant=False)` forward."""
    try:
        top_hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)
        if top_hooks is not None:
            pack_hook = top_hooks[0]
            qualname = getattr(pack_hook, "__qualname__", "")
            if "_checkpoint_hook" in qualname:
                return True
    except Exception:
        pass
    return False


class HostPleTable:
    """Host-resident frozen Qwen4 PLE n-gram table (0 GiB GPU VRAM).

    Supports two backends:
      - In-memory CPU tensor (`from_tensor`) for unit tests and single-process runs.
      - Node-shared POSIX `SharedMemory` (`create_shm` / `attach_shm`), storing ONE
        single `38.15 GiB` copy per node shared read-only across all local GPU ranks
        with crash-safe unlink after attach and `atexit` cleanup.
    """

    def __init__(
        self,
        table: Tensor,
        *,
        shm: shared_memory.SharedMemory | None = None,
        owns_shm: bool = False,
    ) -> None:
        if table.device.type != "cpu" or table.ndim != 2:
            raise ValueError(
                f"HostPleTable must be a 2D CPU tensor, got {table.device}/{tuple(table.shape)}"
            )
        self.table = table
        self.num_rows = int(table.shape[0])
        self.head_dim = int(table.shape[1])
        self.dtype = table.dtype
        self._shm = shm
        self._owns_shm = owns_shm
        self._closed = False
        self._unlinked = False
        if shm is not None:
            atexit.register(self.close)

    @property
    def shm_name(self) -> str | None:
        return None if self._shm is None else self._shm.name

    @classmethod
    def from_tensor(cls, table: Tensor) -> HostPleTable:
        return cls(table.detach().to(device="cpu").contiguous())

    @staticmethod
    def _tensor_view_from_shm(
        shm: shared_memory.SharedMemory,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> Tensor:
        elem_size = torch.empty((), dtype=dtype).element_size()
        raw_np = np.ndarray(
            (num_rows, head_dim * elem_size),
            dtype=np.uint8,
            buffer=shm.buf,
        )
        return torch.from_numpy(raw_np).view(dtype).view(num_rows, head_dim)

    @classmethod
    def create_shm(
        cls,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        name_prefix: str | None = None,
    ) -> HostPleTable:
        """Allocate a new node-shared POSIX shm table (called by node leader)."""
        elem_size = torch.empty((), dtype=dtype).element_size()
        nbytes = max(1, int(num_rows) * int(head_dim) * elem_size)
        name = name_prefix or f"art_qwen4_ple_{uuid.uuid4().hex[:12]}"
        shm = shared_memory.SharedMemory(name=name, create=True, size=nbytes)
        tracked_name = getattr(shm, "_name", None)
        if tracked_name is not None:
            _OWNED_SHM_NAMES.add(tracked_name)
        try:
            tensor = cls._tensor_view_from_shm(shm, num_rows, head_dim, dtype)
        except Exception:
            if tracked_name is not None:
                _OWNED_SHM_NAMES.discard(tracked_name)
            shm.close()
            shm.unlink()
            raise
        return cls(tensor, shm=shm, owns_shm=True)

    @classmethod
    def attach_shm(
        cls,
        shm_name: str,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> HostPleTable:
        """Attach read-only to an existing node-shared POSIX shm table (local peers)."""
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
        try:
            tensor = cls._tensor_view_from_shm(shm, num_rows, head_dim, dtype)
        except Exception:
            shm.close()
            raise
        # Attaching ranks do not own the POSIX shm segment; unregister from Python's
        # resource_tracker so it does not warn after the leader unlinks the segment
        # (skip when the same process created the segment, e.g. in threaded unit tests).
        try:
            from multiprocessing import resource_tracker

            tracked_name = getattr(shm, "_name", None)
            if tracked_name is not None and tracked_name not in _OWNED_SHM_NAMES:
                resource_tracker.unregister(tracked_name, "shared_memory")
        except Exception:
            pass
        return cls(tensor, shm=shm, owns_shm=False)

    def unlink_shm(self) -> None:
        """Unlink shm name immediately after all local ranks have attached.

        On POSIX (Linux/macOS), unlinking after open keeps all existing mappings valid
        while guaranteeing the OS kernel reclaims the full 38.15 GiB even on SIGKILL.
        """
        if not self._owns_shm or self._unlinked:
            return
        self._unlinked = True
        if self._shm is not None:
            tracked_name = getattr(self._shm, "_name", None)
            if tracked_name is not None:
                _OWNED_SHM_NAMES.discard(tracked_name)
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        # Release tensor view (and underlying numpy buffer export) before closing shm.
        self.table = torch.empty((0, 0), dtype=self.dtype)
        self.unlink_shm()
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass

    def __enter__(self) -> HostPleTable:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding with CPU-hosted frozen n-gram table and GPU projections."""

    def __init__(
        self,
        *,
        layer_idx: int,
        ple_layer_index: int = 0,
        hidden_size: int = 2048,
        hc_count: int = 4,
        ple_embed_dim: int = 2048,
        vocab_size: int = 248320,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10_000_000,
        make_ngram_vocab_size_divisible_by: int = 128,
        seed: int = 42,
        eos_token_id: int = 248044,
        ple_conv_kernel_size: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.ple_layer_index = int(ple_layer_index)
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.ple_embed_dim = int(ple_embed_dim)
        self.vocab_size = int(vocab_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim_per_ngram = self.ple_embed_dim // self.ngram_heads
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.ngram_vocab_divisor = int(make_ngram_vocab_size_divisible_by)
        self.seed = int(seed)
        self.eos_token_id = int(eos_token_id)
        self.conv_kernel_size = int(ple_conv_kernel_size)
        self.conv_dilation = self.ngram_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation

        # Deterministic CPU hash tables (always kept as plain CPU tensors, safe under meta init!)
        self._init_hash_metadata()

        # Frozen CPU n-gram table `[padded_vocab_size, head_dim_per_ngram]` BF16.
        # Stored as a plain Python attribute (NOT parameter/buffer) so it stays in CPU RAM
        # (backed by node-shared POSIX SharedMemory across local GPU ranks)!
        self._host_table: HostPleTable | None = None
        self._ngram_table_cpu: Tensor | None = None
        self._ngram_table_source: str | None = None

        # AC recompute cache, reusable pinned host staging buffer, async H2D stream,
        # and cached CP halo exchange plans (keyed by weakref to row_plan).
        self._recompute_cache = _PleEmbeddingRecomputeCache()
        self._pinned_staging: _PinnedPleStagingSlot | None = None
        self._h2d_copy_stream: Any = None
        # Unbounded lifetime-tied CP halo plan cache keyed by identity (`id(row_plan)`)
        # with unique entry tokens so (a) there is no LRU cap that could cause rank-asymmetric
        # eviction & NCCL deadlock, (b) delayed finalizers on recycled `id()` never evict a live
        # entry, and (c) `Qwen4QsaRowPlan`'s Tensor fields never trigger `__eq__` ambiguity in
        # `WeakKeyDictionary`.
        self._cp_halo_plan_cache: dict[
            int,
            tuple[
                object,
                weakref.ReferenceType[Qwen4QsaRowPlan],
                dict[torch.device, _PleCpHaloPlan],
            ],
        ] = {}

        hc_hidden_size = self.hidden_size * self.hc_count
        self.key_proj = nn.Linear(self.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(self.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.norm_query = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.norm_conv = Qwen4RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=hc_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )

    @property
    def recompute_cache_stats(self) -> PleRecomputeCacheStats:
        return self._recompute_cache.stats

    def clear_recompute_cache(self) -> None:
        """Release any cached GPU PLE embeddings and CP halo plans."""
        self._recompute_cache.clear()
        self._cp_halo_plan_cache.clear()

    def _init_hash_metadata(self) -> None:
        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size
        self.total_vocab_size = total_vocab_size
        self.padded_vocab_size = (
            math.ceil(total_vocab_size / self.ngram_vocab_divisor)
            * self.ngram_vocab_divisor
        )
        self._layer_multipliers_cpu = _build_layer_multipliers(
            self.vocab_size, self.ngram_size, self.ple_layer_index, self.seed
        )
        self._head_vocab_sizes_cpu = torch.tensor(head_vocab_sizes, dtype=torch.long)
        self._head_offsets_cpu = torch.tensor(head_offsets, dtype=torch.long)

    def _set_host_table(self, host_table: HostPleTable, *, source: str) -> None:
        prev = self._host_table
        self._host_table = host_table
        self._ngram_table_cpu = host_table.table
        self._ngram_table_source = source
        self._recompute_cache.clear()
        if prev is not None and prev is not host_table:
            prev.close()

    def set_ngram_table_cpu(self, table: Tensor, *, source: str = "manual") -> None:
        """Attach an explicit CPU n-gram embedding table (e.g., for unit tests)."""
        if table.ndim != 2 or int(table.shape[1]) != self.head_dim_per_ngram:
            raise ValueError(
                f"Expected n-gram table [V, {self.head_dim_per_ngram}], got {tuple(table.shape)}."
            )
        self._set_host_table(HostPleTable.from_tensor(table), source=source)

    def _load_hf_ple_table(
        self,
        model_name_or_path: str,
        *,
        hf_prefix: str,
        create_shm: bool,
    ) -> HostPleTable:
        """Inspect headers (zero copy) and stream-load PLE table into CPU RAM or POSIX shm."""
        ple_prefix = f"{hf_prefix}.layers.{self.layer_idx}.ple.ple_embedding"
        shard_prefix = f"{ple_prefix}.ngram_embedding.shard_"
        unsharded_key = f"{ple_prefix}.ngram_embedding.weight"

        def _allocate(num_rows: int, dim: int, dtype: torch.dtype) -> HostPleTable:
            if create_shm:
                return HostPleTable.create_shm(num_rows, dim, dtype)
            return HostPleTable.from_tensor(
                torch.empty((num_rows, dim), dtype=dtype, device="cpu")
            )

        index_path = _resolve_hf_file(
            model_name_or_path, "model.safetensors.index.json"
        )
        if index_path is not None:
            weight_map: dict[str, str] = json.loads(index_path.read_text())[
                "weight_map"
            ]
            shard_keys = [
                k
                for k in weight_map
                if k.startswith(shard_prefix) and k.endswith(".weight")
            ]
            if shard_keys:
                shard_keys.sort(
                    key=lambda k: int(
                        k.removeprefix(shard_prefix).removesuffix(".weight")
                    )
                )
                files_to_keys: dict[str, list[tuple[int, str]]] = {}
                for order_idx, key in enumerate(shard_keys):
                    files_to_keys.setdefault(weight_map[key], []).append(
                        (order_idx, key)
                    )

                # Determine shard row counts & dtype from safetensors slices (no full shard copy)
                shard_shapes: list[tuple[int, int]] = [(0, 0)] * len(shard_keys)
                shard_dtype: torch.dtype | None = None
                for fname, entries in files_to_keys.items():
                    fpath = _resolve_hf_file(model_name_or_path, fname)
                    if fpath is None:
                        raise FileNotFoundError(
                            f"Missing safetensors shard {fname!r} in {model_name_or_path!r}"
                        )
                    with safe_open(fpath, framework="pt", device="cpu") as handle:
                        for order_idx, key in entries:
                            sl = handle.get_slice(key)
                            shape = tuple(int(d) for d in sl.get_shape())
                            shard_shapes[order_idx] = (shape[0], shape[1])
                            if shard_dtype is None:
                                shard_dtype = sl[:1].dtype

                total_rows = sum(r for r, _ in shard_shapes)
                dim = shard_shapes[0][1]
                assert shard_dtype is not None
                host_table = _allocate(total_rows, dim, shard_dtype)
                try:
                    offsets = [0] * len(shard_keys)
                    cur = 0
                    for idx, (rows, _) in enumerate(shard_shapes):
                        offsets[idx] = cur
                        cur += rows

                    for fname, entries in files_to_keys.items():
                        fpath = _resolve_hf_file(model_name_or_path, fname)
                        assert fpath is not None
                        with safe_open(fpath, framework="pt", device="cpu") as handle:
                            for order_idx, key in entries:
                                rows = shard_shapes[order_idx][0]
                                off = offsets[order_idx]
                                host_table.table[off : off + rows].copy_(
                                    handle.get_tensor(key)
                                )

                    for buf_name, attr in (
                        ("layer_multipliers", "_layer_multipliers_cpu"),
                        ("ngram_heads_vocab_sizes", "_head_vocab_sizes_cpu"),
                        ("ngram_heads_offsets", "_head_offsets_cpu"),
                    ):
                        full_key = f"{ple_prefix}.{buf_name}"
                        if full_key in weight_map:
                            fpath = _resolve_hf_file(
                                model_name_or_path, weight_map[full_key]
                            )
                            if fpath is not None:
                                with safe_open(
                                    fpath, framework="pt", device="cpu"
                                ) as handle:
                                    setattr(
                                        self, attr, handle.get_tensor(full_key).long()
                                    )
                except Exception:
                    host_table.close()
                    raise
                return host_table

            if unsharded_key in weight_map:
                fpath = _resolve_hf_file(model_name_or_path, weight_map[unsharded_key])
                if fpath is not None:
                    with safe_open(fpath, framework="pt", device="cpu") as handle:
                        sl = handle.get_slice(unsharded_key)
                        rows, dim = (int(d) for d in sl.get_shape())
                        dtype = sl[:1].dtype
                        host_table = _allocate(rows, dim, dtype)
                        try:
                            host_table.table.copy_(handle.get_tensor(unsharded_key))
                        except Exception:
                            host_table.close()
                            raise
                    return host_table

        single_path = _resolve_hf_file(model_name_or_path, "model.safetensors")
        if single_path is not None:
            with safe_open(single_path, framework="pt", device="cpu") as handle:
                if unsharded_key in handle.keys():
                    sl = handle.get_slice(unsharded_key)
                    rows, dim = (int(d) for d in sl.get_shape())
                    dtype = sl[:1].dtype
                    host_table = _allocate(rows, dim, dtype)
                    try:
                        host_table.table.copy_(handle.get_tensor(unsharded_key))
                    except Exception:
                        host_table.close()
                        raise
                    return host_table

        raise FileNotFoundError(
            f"Could not find PLE n-gram table ({shard_prefix}* or {unsharded_key}) "
            f"in {model_name_or_path!r}."
        )

    def load_ngram_table_from_hf(
        self,
        model_name_or_path: str,
        *,
        hf_prefix: str = "model.language_model",
        use_shm: bool = True,
        process_group: Any = None,
    ) -> None:
        """Load 128-sharded (or unsharded) PLE table once per node into POSIX shm.

        On multi-rank nodes (`torch.distributed` initialized with >1 rank on the same
        host), only the lowest rank on each node opens the HF safetensors shards and
        populates a single node-shared POSIX `SharedMemory` segment (`1× 38.15 GiB`
        per node). Local peer ranks attach zero-copy, synchronize at a barrier, and the
        node leader unlinks the shm path immediately so the kernel reclaims all 38.15 GiB
        even on SIGKILL.

        For pipeline-parallel (`PP > 1`) models where only a subset of ranks instantiate
        `Qwen4PLELayer`, call `load_qwen4_ple_tables_from_hf(model_chunks, ...)` from
        every rank instead so non-PLE stages participate cleanly without deadlocking.
        """
        load_qwen4_ple_tables_from_hf(
            [self],
            model_name_or_path,
            hf_prefix=hf_prefix,
            use_shm=use_shm,
            process_group=process_group,
        )

    def _ensure_table_ready(self, dtype: torch.dtype) -> Tensor:
        if self._ngram_table_cpu is None:
            # Random-init fallback for small synthetic unit tests
            self._ngram_table_cpu = torch.zeros(
                (self.padded_vocab_size, self.head_dim_per_ngram),
                dtype=dtype,
                device="cpu",
            )
            self._ngram_table_source = "zero_init"
        return self._ngram_table_cpu

    def _get_pinned_staging(
        self,
        num_rows: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        pin: bool,
    ) -> _PinnedPleStagingSlot:
        slot = self._pinned_staging
        if (
            slot is not None
            and slot.capacity_rows >= num_rows
            and slot.head_dim == head_dim
            and slot.dtype == dtype
            and slot.pinned == pin
        ):
            if slot.last_h2d_event is not None:
                slot.last_h2d_event.synchronize()
                slot.last_h2d_event = None
            return slot
        if slot is not None and slot.last_h2d_event is not None:
            slot.last_h2d_event.synchronize()
        cap = max(num_rows, 1)
        # The staging buffer must remain writable when training resumes.
        with torch.inference_mode(False):
            buf = torch.empty((cap, head_dim), dtype=dtype, pin_memory=pin)
        slot = _PinnedPleStagingSlot(
            buf=buf,
            capacity_rows=cap,
            head_dim=head_dim,
            dtype=dtype,
            pinned=pin,
            last_h2d_event=None,
        )
        self._pinned_staging = slot
        self._recompute_cache.stats.pinned_staging_allocs += 1
        return slot

    def _ensure_h2d_stream(self, device: torch.device) -> Any:
        if device.type != "cuda":
            return None
        if self._h2d_copy_stream is None or self._h2d_copy_stream.device != device:
            self._h2d_copy_stream = torch.cuda.Stream(device=device)
        return self._h2d_copy_stream

    def _evict_cp_halo_plan(self, plan_id: int, token: object) -> None:
        _evict_cp_halo_plan_entry(self._cp_halo_plan_cache, plan_id, token)

    def _get_or_build_cp_halo_plan(
        self,
        row_plan: Qwen4QsaRowPlan,
        cp_state: Any,
        device: torch.device,
    ) -> _PleCpHaloPlan:
        plan_id = id(row_plan)
        entry = self._cp_halo_plan_cache.get(plan_id)
        by_device: dict[torch.device, _PleCpHaloPlan] | None = None
        if entry is not None:
            _token, ref, cached_by_device = entry
            if ref() is row_plan:
                by_device = cached_by_device
            else:
                del self._cp_halo_plan_cache[plan_id]

        # Row lifetimes can differ across ranks even without LRU eviction.
        # Plan construction uses collectives, so a single miss requires every
        # peer to rebuild before entering the halo exchange.
        cached = by_device.get(device) if by_device is not None else None
        miss = torch.tensor(int(cached is None), device=device, dtype=torch.int32)
        torch.distributed.all_reduce(
            miss, op=torch.distributed.ReduceOp.MAX, group=cp_state.cp_group
        )
        if cached is not None and not miss.item():
            return cached

        plan = _build_ple_cp_halo_plan(row_plan, cp_state, device)
        if by_device is not None:
            by_device[device] = plan
            return plan

        try:
            ref = weakref.ref(row_plan)
            token = object()
            self._cp_halo_plan_cache[plan_id] = (token, ref, {device: plan})
            weakref.finalize(
                row_plan,
                _evict_cp_halo_plan_entry,
                self._cp_halo_plan_cache,
                plan_id,
                token,
            )
        except TypeError:
            pass
        return plan

    def _compute_ngram_ids_contiguous(self, input_ids_cpu: Tensor) -> Tensor:
        """Exact HF `_shift_right_ignore_eos` + XOR hash for contiguous `[B, S]` input_ids."""
        bsz, seq_len = input_ids_cpu.shape
        context_len = self.ngram_size - 1
        prev = input_ids_cpu.new_full((bsz, context_len), self.eos_token_id)
        history = torch.cat((prev, input_ids_cpu), dim=-1)
        hist_len = int(history.shape[1])

        positions = torch.arange(hist_len, dtype=torch.long)
        eos_pos = torch.where(history == self.eos_token_id, positions, -1)
        prev_eos_incl = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            (eos_pos.new_full((bsz, 1), -1), prev_eos_incl[:, :-1]), dim=1
        )
        seg_start = prev_eos + 1
        pos_in_seg = positions.unsqueeze(0) - seg_start

        shifted: list[Tensor] = [history]
        for shift in range(1, self.ngram_size):
            src_pos = positions - shift
            gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1)
            s_tok = history.gather(dim=1, index=gather_pos)
            valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
            shifted.append(
                torch.where(valid, s_tok, history.new_full((), self.eos_token_id))
            )

        blocks: list[Tensor] = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self._layer_multipliers_cpu[0]
            for pos_i in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[pos_i] * self._layer_multipliers_cpu[pos_i]
                )
            vocab_sizes = self._head_vocab_sizes_cpu[start_idx:end_idx]
            offsets = self._head_offsets_cpu[start_idx:end_idx]
            ids = torch.remainder(mixed.unsqueeze(-1), vocab_sizes.view(1, 1, -1))
            blocks.append(ids + offsets.view(1, 1, -1))

        return torch.cat(blocks, dim=-1)[:, -seq_len:]

    def _compute_ngram_ids_prefix_tree(
        self,
        global_input_ids_cpu: Tensor,  # [B, S_global] (or [1, S_local] under CP)
        state: Qwen4PrefixTreeState,
        local_seq_len: int,
        device: torch.device,
        *,
        input_ids_is_global: bool = False,
    ) -> Tensor:
        """Exact prefix-tree & EOS-respecting n-gram hashing for packed/CP batches."""
        bsz = int(global_input_ids_cpu.shape[0])
        out = torch.zeros(
            (bsz, local_seq_len, self.ngram_heads), dtype=torch.long, device="cpu"
        )
        eos = self.eos_token_id

        cp_state = state.context_parallel_state
        cp_size = (
            len(cp_state.rank_plan.token_layout_index.token_counts_by_rank)
            if cp_state is not None
            else 1
        )
        if cp_state is not None and cp_size > 1:
            row_plan = state.rows[0]
            assert row_plan.ple_local_to_global is not None
            global_seq_len = row_plan.ple_global_seq_len
            if input_ids_is_global:
                if int(global_input_ids_cpu.shape[1]) < global_seq_len:
                    raise ValueError(
                        "Qwen4PLELayer received input_ids_is_global=True with "
                        f"seq_len={int(global_input_ids_cpu.shape[1])} < "
                        f"ple_global_seq_len={global_seq_len}."
                    )
            else:
                cp_group = cp_state.cp_group
                valid_n = int(row_plan.ple_local_to_global.shape[0])
                valid_t = torch.tensor([valid_n], dtype=torch.int64, device=device)
                all_valid = [torch.empty_like(valid_t) for _ in range(cp_size)]
                torch.distributed.all_gather(all_valid, valid_t, group=cp_group)
                max_n = int(max(int(m[0].item()) for m in all_valid))
                local_ids_gpu = global_input_ids_cpu[0, :valid_n].to(
                    device=device, dtype=torch.int64
                )
                local_g_gpu = row_plan.ple_local_to_global.to(
                    device=device, dtype=torch.int64
                )
                pad_ids = torch.full((max_n,), eos, dtype=torch.int64, device=device)
                pad_g = torch.full((max_n,), -1, dtype=torch.int64, device=device)
                if valid_n > 0:
                    pad_ids[:valid_n].copy_(local_ids_gpu)
                    pad_g[:valid_n].copy_(local_g_gpu)
                g_ids_list = [torch.empty_like(pad_ids) for _ in range(cp_size)]
                g_pos_list = [torch.empty_like(pad_g) for _ in range(cp_size)]
                torch.distributed.all_gather(g_ids_list, pad_ids, group=cp_group)
                torch.distributed.all_gather(g_pos_list, pad_g, group=cp_group)
                rebuilt = torch.full(
                    (global_seq_len,), eos, dtype=torch.int64, device=device
                )
                for r_ids, r_pos in zip(g_ids_list, g_pos_list, strict=True):
                    mask = r_pos >= 0
                    if bool(mask.any()):
                        rebuilt[r_pos[mask]] = r_ids[mask]
                global_input_ids_cpu = rebuilt.unsqueeze(0).to(device="cpu")

        for row_plan in state.rows:
            b = row_plan.row_index
            anc = row_plan.ple_ngram_ancestors
            assert anc is not None
            # anc: [S_local, ngram_size] where anc[:, lag] is global token index at lag (or -1)
            row_ids = global_input_ids_cpu[b]
            n_tok = min(local_seq_len, int(anc.shape[0]))
            if n_tok == 0:
                continue
            anc_slice = anc[:n_tok]  # [n_tok, ngram_size]
            valid = anc_slice >= 0
            safe_anc = anc_slice.clamp_min(0)
            toks = torch.where(
                valid,
                row_ids[safe_anc],
                torch.full_like(safe_anc, eos),
            )
            # EOS reset along the lag chain: if lag 1 is EOS, lag 2 is masked to EOS!
            # (Note: lag 0 being EOS does NOT mask lag 0 itself, matching HF where
            # `previous_eos` is strictly `< position`!)
            for lag in range(2, self.ngram_size):
                prev_was_eos = toks[:, lag - 1] == eos
                toks[:, lag] = torch.where(
                    prev_was_eos,
                    torch.full_like(toks[:, lag], eos),
                    toks[:, lag],
                )

            blocks: list[Tensor] = []
            for ngram in range(2, self.ngram_size + 1):
                start_idx = (ngram - 2) * self.heads_per_ngram
                end_idx = start_idx + self.heads_per_ngram
                mixed = toks[:, 0] * self._layer_multipliers_cpu[0]
                for pos_i in range(1, ngram):
                    mixed = torch.bitwise_xor(
                        mixed, toks[:, pos_i] * self._layer_multipliers_cpu[pos_i]
                    )
                vocab_sizes = self._head_vocab_sizes_cpu[start_idx:end_idx]
                offsets = self._head_offsets_cpu[start_idx:end_idx]
                ids = torch.remainder(mixed.unsqueeze(-1), vocab_sizes.view(1, -1))
                blocks.append(ids + offsets.view(1, -1))
            out[b, :n_tok] = torch.cat(blocks, dim=-1)

        return out

    def _short_conv_contiguous(self, x_bsd: Tensor) -> Tensor:
        """Exact causal dilated depthwise conv1d + SiLU on contiguous `[B, S, C]`."""
        if qwen4_ple_opt_enabled() and _HAS_TRITON and x_bsd.is_cuda:
            weight = self.conv1d.weight.squeeze(1).to(dtype=x_bsd.dtype)
            return cast(
                Tensor,
                _FusedPleShortConvContiguousFn.apply(x_bsd, weight, self.conv_dilation),
            )
        x_bcs = x_bsd.transpose(1, 2)
        x_padded = F.pad(x_bcs, (self.short_conv_state_len, 0))
        conv_out = F.conv1d(
            x_padded,
            self.conv1d.weight.to(dtype=x_bcs.dtype),
            bias=None,
            stride=1,
            padding=0,
            dilation=self.conv_dilation,
            groups=x_bcs.shape[1],
        )
        return F.silu(conv_out).transpose(1, 2)

    def _short_conv_prefix_tree(
        self,
        x_bsd: Tensor,  # [B, S_local, C]
        state: Qwen4PrefixTreeState,
    ) -> Tensor:
        """Exact 4-tap dilated causal conv1d + SiLU honoring prefix-tree & CP boundaries."""
        bsz, local_seq_len, channels = x_bsd.shape
        weight = self.conv1d.weight.squeeze(1).to(dtype=x_bsd.dtype)  # [C, 4]
        cp_state = state.context_parallel_state
        cp_size = (
            len(cp_state.rank_plan.token_layout_index.token_counts_by_rank)
            if cp_state is not None
            else 1
        )
        use_opt = qwen4_ple_opt_enabled()

        if cp_state is not None and cp_size > 1:
            row_plan = state.rows[0]
            assert row_plan.ple_local_to_global is not None
            assert row_plan.ple_conv_ancestors is not None
            cp_group = cp_state.cp_group

            if use_opt:
                # Lean 9-token boundary halo exchange: fetches ONLY remote ancestor
                # rows needed for lags `{3, 6, 9}` (~144 KB vs 2.15 GiB full all_gather).
                plan = self._get_or_build_cp_halo_plan(row_plan, cp_state, x_bsd.device)
                valid_n = plan.valid_n
                x_valid = x_bsd[0, :valid_n]
                if plan.has_any_exchange:
                    recv_buf = cast(
                        Tensor,
                        _PleCpHaloExchangeFn.apply(
                            x_valid,
                            plan.send_local_rows,
                            plan.send_splits,
                            plan.recv_splits,
                            cp_group,
                            True,
                        ),
                    )
                    src_x = torch.cat((x_valid, recv_buf), dim=0)
                    # Anchor `recv_buf` into `out_valid` so even ranks with
                    # `valid_n == 0` or `total_recv == 0` execute backward's
                    # `all_to_all_single` symmetrically (preventing NCCL deadlock).
                    halo_dep = (recv_buf.sum() * 0).to(dtype=x_bsd.dtype)
                else:
                    src_x = x_valid
                    halo_dep = None

                n_tok = int(plan.local_anc_idx.shape[0])
                if n_tok > 0:
                    out_valid = _ple_short_conv_with_ancestors(
                        src_x, plan.local_anc_idx, weight
                    )
                else:
                    out_valid = x_bsd.new_zeros((0, channels)) + (weight.sum() * 0).to(
                        dtype=x_bsd.dtype
                    )
                if n_tok < local_seq_len:
                    out_valid = F.pad(out_valid, (0, 0, 0, local_seq_len - n_tok))
                if halo_dep is not None:
                    out_valid = out_valid + halo_dep
                return out_valid.unsqueeze(0)

            # Legacy fallback (`ART_QWEN4_PLE_OPT=0`): full-sequence `dist_nn.all_gather`
            import torch.distributed.nn.functional as dist_nn

            valid_n = int(row_plan.ple_local_to_global.shape[0])
            len_t = torch.tensor(
                [local_seq_len], dtype=torch.int64, device=x_bsd.device
            )
            all_lens = [torch.empty_like(len_t) for _ in range(cp_size)]
            torch.distributed.all_gather(all_lens, len_t, group=cp_group)
            max_len = int(max(int(t.item()) for t in all_lens))
            if local_seq_len < max_len:
                x_pad = F.pad(x_bsd[0].contiguous(), (0, 0, 0, max_len - local_seq_len))
            else:
                x_pad = x_bsd[0].contiguous()
            g_pad = torch.full((max_len,), -1, dtype=torch.int64, device=x_bsd.device)
            if valid_n > 0:
                g_pad[:valid_n].copy_(row_plan.ple_local_to_global)
            gathered_x = dist_nn.all_gather(x_pad, group=cp_group)
            gathered_g = [torch.empty_like(g_pad) for _ in range(cp_size)]
            torch.distributed.all_gather(gathered_g, g_pad, group=cp_group)
            all_gather_dep = gathered_x[0].reshape(-1)[:1].sum() * 0
            for shard in gathered_x[1:]:
                all_gather_dep = all_gather_dep + shard.reshape(-1)[:1].sum() * 0
            global_seq_len = row_plan.ple_global_seq_len
            global_x = x_bsd.new_zeros((global_seq_len + 1, channels))
            for rank_x, rank_g in zip(gathered_x, gathered_g, strict=True):
                valid = rank_g >= 0
                if bool(valid.any()):
                    global_x = global_x.index_put((rank_g[valid],), rank_x[valid])

            anc = row_plan.ple_conv_ancestors
            n_tok = min(local_seq_len, int(anc.shape[0]))
            acc = x_bsd.new_zeros((n_tok, channels))
            if n_tok > 0:
                safe_anc = torch.where(anc[:n_tok] >= 0, anc[:n_tok], global_seq_len)
                for k_idx in range(self.conv_kernel_size):
                    acc = acc + global_x[safe_anc[:, k_idx]] * weight[:, k_idx]
            out_valid = F.silu(acc)
            if n_tok < local_seq_len:
                out_valid = F.pad(out_valid, (0, 0, 0, local_seq_len - n_tok))
            out_valid = out_valid + all_gather_dep.to(dtype=out_valid.dtype)
            return out_valid.unsqueeze(0)

        # CP=1 packed / prefix-tree path (zero communication!)
        out_rows: list[Tensor] = []
        for row_plan in state.rows:
            b = row_plan.row_index
            anc = row_plan.ple_conv_ancestors
            assert anc is not None
            anc_slice = anc[:local_seq_len]
            if use_opt and _HAS_TRITON and x_bsd.is_cuda:
                row_out = _ple_short_conv_with_ancestors(x_bsd[b], anc_slice, weight)
                if int(row_out.shape[0]) < local_seq_len:
                    row_out = F.pad(
                        row_out, (0, 0, 0, local_seq_len - int(row_out.shape[0]))
                    )
                out_rows.append(row_out)
            else:
                zero_row = x_bsd.new_zeros((1, channels))
                x_with_zero = torch.cat((x_bsd[b], zero_row), dim=0)  # [S+1, C]
                safe_anc = torch.where(anc_slice >= 0, anc_slice, local_seq_len)
                acc = x_bsd.new_zeros((local_seq_len, channels))
                for k_idx in range(self.conv_kernel_size):
                    acc = acc + x_with_zero[safe_anc[:, k_idx]] * weight[:, k_idx]
                out_rows.append(F.silu(acc))
        return torch.stack(out_rows, dim=0)

    def _gather_embeddings_pinned_async(
        self,
        table_cpu: Tensor,
        ngram_ids: Tensor,
        *,
        bsz: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Any]:
        """Gather n-gram rows into reusable pinned host buffer and launch async H2D DMA."""
        flat_ids = ngram_ids.reshape(-1)
        num_rows = int(flat_ids.numel())
        if num_rows == 0:
            return (
                torch.empty(
                    (bsz, seq_len, self.ple_embed_dim), dtype=dtype, device=device
                ),
                None,
            )

        is_cuda = device.type == "cuda"
        slot = self._get_pinned_staging(
            num_rows, self.head_dim_per_ngram, table_cpu.dtype, pin=is_cuda
        )
        pinned_slice = slot.buf[:num_rows]
        torch.index_select(table_cpu, 0, flat_ids, out=pinned_slice)

        if not is_cuda:
            emb = pinned_slice.clone().reshape(bsz, seq_len, self.ple_embed_dim)
            if emb.dtype != dtype:
                emb = emb.to(dtype=dtype)
            return emb, None

        copy_stream = self._ensure_h2d_stream(device)
        with torch.cuda.device(device), torch.cuda.stream(copy_stream):
            emb_gpu = torch.empty(
                (bsz, seq_len, self.ple_embed_dim),
                dtype=table_cpu.dtype,
                device=device,
            )
            emb_gpu.view(num_rows, self.head_dim_per_ngram).copy_(
                pinned_slice, non_blocking=True
            )
            event = torch.cuda.Event()
            event.record(copy_stream)
        slot.last_h2d_event = event
        return emb_gpu, event

    @torch.compiler.disable
    def forward(
        self,
        hidden_streams: Tensor,  # [S, B, hc_count, H]
        input_ids: Tensor | None,  # [B, S_global] (or [B, S])
        *,
        qwen4_state: Qwen4PrefixTreeState | None = None,
        input_ids_is_global: bool = False,
    ) -> Tensor:
        """Compute `[S, B, hc_count, H]` PLE delta to add to `hidden_streams`."""
        if input_ids is None:
            raise RuntimeError(
                "Qwen4PLELayer requires `input_ids` (propagate via install_preprocess_patch "
                "or build_pipeline_microbatch_activator)."
            )

        seq_len, bsz, hc_count, hidden_size = hidden_streams.shape
        device = hidden_streams.device
        dtype = hidden_streams.dtype
        table_cpu = self._ensure_table_ready(dtype)
        use_opt = qwen4_ple_opt_enabled()

        # Transpose hidden_streams `[S, B, 4, H]` -> `[B, S, 4*H]`
        hs_bsd = hidden_streams.transpose(0, 1).flatten(-2)

        h2d_event: Any = None
        embeddings: Tensor | None = None
        cache_key: tuple[Any, ...] | None = None

        # Inference tensors have no mutation counter, even outside inference_mode.
        # Keep the optimized gather but never reuse an unversioned lookup.
        if (
            use_opt
            and not torch.is_inference_mode_enabled()
            and not torch.is_inference(input_ids)
        ):
            cache_key = (
                id(input_ids),
                input_ids._version,
                id(qwen4_state) if qwen4_state is not None else 0,
                bool(input_ids_is_global),
                seq_len,
                bsz,
                device,
                dtype,
                id(table_cpu),
            )
            embeddings = self._recompute_cache.pop_match(
                cache_key, input_ids, qwen4_state
            )

        was_cache_hit = embeddings is not None
        if embeddings is None:
            with torch.no_grad():
                ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
                if ids_cpu.ndim == 1:
                    ids_cpu = ids_cpu.unsqueeze(0)
                if qwen4_state is not None:
                    ngram_ids = self._compute_ngram_ids_prefix_tree(
                        ids_cpu,
                        qwen4_state,
                        local_seq_len=seq_len,
                        device=device,
                        input_ids_is_global=input_ids_is_global,
                    )
                else:
                    ngram_ids = self._compute_ngram_ids_contiguous(ids_cpu)

                if use_opt:
                    embeddings, h2d_event = self._gather_embeddings_pinned_async(
                        table_cpu,
                        ngram_ids,
                        bsz=bsz,
                        seq_len=seq_len,
                        device=device,
                        dtype=dtype,
                    )
                else:
                    emb_cpu = table_cpu[ngram_ids].flatten(-2)
                    embeddings = emb_cpu.to(
                        device=device, dtype=dtype, non_blocking=True
                    )

        # Overlap `norm_query(hs_bsd)` on the compute stream with the async H2D DMA!
        query_normed = self.norm_query(hs_bsd).unflatten(-1, (hc_count, hidden_size))

        if h2d_event is not None and device.type == "cuda":
            cur_stream = torch.cuda.current_stream(device)
            cur_stream.wait_event(h2d_event)
            embeddings.record_stream(cur_stream)
        if embeddings.dtype != dtype:
            embeddings = embeddings.to(dtype=dtype)

        # Store frozen `embeddings` for upcoming AC recompute when running inside a
        # checkpointed forward pass (reentrant `no_grad` or non-reentrant checkpoint).
        if (
            use_opt
            and not was_cache_hit
            and cache_key is not None
            and self.training
            and hidden_streams.requires_grad
            and (not torch.is_grad_enabled() or _in_non_reentrant_checkpoint())
        ):
            self._recompute_cache.store(cache_key, input_ids, qwen4_state, embeddings)

        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(
            -1, (hc_count, hidden_size)
        )
        value = self.value_proj(embeddings)

        gated_value_flat = fused_ple_gate(key_normed, query_normed, value)
        gated_value_normed = self.norm_conv(gated_value_flat)

        if qwen4_state is not None:
            conv_out = self._short_conv_prefix_tree(gated_value_normed, qwen4_state)
        else:
            conv_out = self._short_conv_contiguous(gated_value_normed)

        output = gated_value_flat + conv_out  # [B, S, 4*H]
        return (
            output.unflatten(-1, (hc_count, hidden_size)).transpose(0, 1).contiguous()
        )


def load_qwen4_ple_tables_from_hf(
    model_chunks: Any,
    model_name_or_path: str,
    *,
    hf_prefix: str = "model.language_model",
    use_shm: bool = True,
    process_group: Any = None,
) -> None:
    """Load all local `Qwen4PLELayer` CPU tables once per node (PP-safe).

    Every rank in `process_group` (default WORLD) participates in the lightweight
    metadata gather even on pipeline stages without a PLE layer so `PP > 1` never
    deadlocks while sharing one POSIX `SharedMemory` segment per node per PLE layer.
    """
    chunks = (
        list(model_chunks)
        if isinstance(model_chunks, (list, tuple))
        else [model_chunks]
    )
    local_ples: dict[int, Qwen4PLELayer] = {}
    for chunk in chunks:
        if isinstance(chunk, Qwen4PLELayer):
            local_ples[chunk.layer_idx] = chunk
        elif isinstance(chunk, nn.Module):
            for mod in chunk.modules():
                if isinstance(mod, Qwen4PLELayer):
                    local_ples[mod.layer_idx] = mod

    needed_local: dict[int, Qwen4PLELayer] = {
        lid: ple
        for lid, ple in local_ples.items()
        if ple._ngram_table_cpu is None or ple._ngram_table_source != model_name_or_path
    }

    dist = torch.distributed
    is_dist = (
        use_shm
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size(group=process_group) > 1
    )
    if not is_dist:
        for ple in needed_local.values():
            host_table = ple._load_hf_ple_table(
                model_name_or_path,
                hf_prefix=hf_prefix,
                create_shm=False,
            )
            ple._set_host_table(host_table, source=model_name_or_path)
        return

    node_id = os.uname().nodename
    group_rank = dist.get_rank(group=process_group)
    group_size = dist.get_world_size(group=process_group)
    gathered_nodes: list[Any] = [None] * group_size
    dist.all_gather_object(
        gathered_nodes,
        (node_id, group_rank, sorted(needed_local.keys())),
        group=process_group,
    )
    all_layer_ids = sorted({lid for _, _, lids in gathered_nodes for lid in lids})

    for layer_idx in all_layer_ids:
        need_ranks = sorted(
            r for n, r, lids in gathered_nodes if n == node_id and layer_idx in lids
        )
        ple = needed_local.get(layer_idx)
        use_node_shm = len(need_ranks) > 1
        is_node_leader = bool(need_ranks) and group_rank == need_ranks[0]
        is_node_peer = use_node_shm and group_rank in need_ranks[1:]

        host_table: HostPleTable | None = None
        payload: dict[str, Any] = {
            "node_id": node_id,
            "is_leader": is_node_leader,
            "error": None,
        }
        if is_node_leader:
            assert ple is not None
            try:
                host_table = ple._load_hf_ple_table(
                    model_name_or_path,
                    hf_prefix=hf_prefix,
                    create_shm=use_node_shm,
                )
                if use_node_shm:
                    payload.update(
                        {
                            "shm_name": host_table.shm_name,
                            "num_rows": host_table.num_rows,
                            "head_dim": host_table.head_dim,
                            "dtype_name": _dtype_to_name(host_table.dtype),
                            "layer_multipliers": ple._layer_multipliers_cpu.tolist(),
                            "head_vocab_sizes": ple._head_vocab_sizes_cpu.tolist(),
                            "head_offsets": ple._head_offsets_cpu.tolist(),
                        }
                    )
            except Exception as exc:
                if host_table is not None:
                    host_table.close()
                    host_table = None
                payload["error"] = f"{type(exc).__name__}: {exc}"

        gathered_payloads: list[Any] = [None] * group_size
        dist.all_gather_object(gathered_payloads, payload, group=process_group)

        any_error = next(
            (
                item["error"]
                for item in gathered_payloads
                if isinstance(item, dict) and item.get("error") is not None
            ),
            None,
        )
        if any_error is not None:
            if host_table is not None:
                host_table.close()
            dist.barrier(group=process_group)
            raise RuntimeError(
                f"Failed to load node-shared Qwen4 PLE table (layer {layer_idx}) "
                f"on {node_id!r}: {any_error}"
            )

        attach_err: Exception | None = None
        if is_node_peer:
            assert ple is not None
            leader_payload = next(
                (
                    item
                    for item in gathered_payloads
                    if isinstance(item, dict)
                    and item.get("node_id") == node_id
                    and item.get("is_leader")
                ),
                None,
            )
            if leader_payload is None:
                attach_err = RuntimeError(
                    f"Missing node leader payload for Qwen4 PLE layer {layer_idx} "
                    f"on {node_id!r}"
                )
            else:
                try:
                    host_table = HostPleTable.attach_shm(
                        str(leader_payload["shm_name"]),
                        int(leader_payload["num_rows"]),
                        int(leader_payload["head_dim"]),
                        _dtype_from_name(str(leader_payload["dtype_name"])),
                    )
                    ple._layer_multipliers_cpu = torch.tensor(
                        leader_payload["layer_multipliers"], dtype=torch.long
                    )
                    ple._head_vocab_sizes_cpu = torch.tensor(
                        leader_payload["head_vocab_sizes"], dtype=torch.long
                    )
                    ple._head_offsets_cpu = torch.tensor(
                        leader_payload["head_offsets"], dtype=torch.long
                    )
                except Exception as exc:
                    attach_err = exc

        dist.barrier(group=process_group)
        if is_node_leader and host_table is not None:
            host_table.unlink_shm()
        if attach_err is not None:
            raise attach_err
        if (is_node_leader or is_node_peer) and ple is not None:
            assert host_table is not None
            ple._set_host_table(host_table, source=model_name_or_path)


__all__ = [
    "HostPleTable",
    "PleRecomputeCacheStats",
    "QWEN4_PLE_OPT_ENV",
    "Qwen4PLELayer",
    "fused_ple_gate",
    "load_qwen4_ple_tables_from_hf",
    "qwen4_ple_opt_enabled",
]
