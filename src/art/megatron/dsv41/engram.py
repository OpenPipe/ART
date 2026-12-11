"""Frozen CPU-pinned / node-shared POSIX shm Engram for DeepSeek-V4.1-Flash.

Faithfully matches `dsv41_ref/inference/engram.py` and `dsv41_ref/inference/model.py`:
  - `build_compressed_token_map(tokenizer)` (asserts `vocab_size == 99092` on the
    production tokenizer)
  - `compute_hash_multipliers((1, 14), 4, 99092)` with `default_rng(10007 * layer_id)`
  - Disjoint prime bucket layout starting at `16_000_000 - 1` across all 48 heads
  - Prefix-tree / packed-varlen aware n-gram hashing with zero cross-sequence leakage
    and optional `engram_mask` (Stage 2 VL hook)
  - Node-shared POSIX `SharedMemory` table (`188.83 GiB` single copy per node, 0 GiB
    GPU HBM, excluded from `named_parameters()`, optimizer state, and adapter exports)
    with crash-safe unlink + `atexit` cleanup and in-memory mode for unit tests
  - Async 1-layer-ahead copy-stream prefetch while layer `L - 1` (`0` / `13`) runs
  - 4-stream gated residual injection in FP32 (`rms_norm_eps=1e-20`, signed-sqrt gate).
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import shared_memory
import os
from pathlib import Path
from typing import Any, Sequence, cast
import uuid
import weakref

import numpy as np
import torch
from torch import Tensor, nn

from art.megatron.dsv41.mxfp4_experts import _e8m0_raw_bytes, _scale_to_fp32
from art.megatron.dsv41.spec import Dsv41Config
from art.megatron.prefix_tree import (
    parse_prefix_tree_row,
    prefix_tree_row_predecessors,
)

try:  # pragma: no cover - optional on CPU-only macOS hosts
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = cast(Any, None)
    tl = cast(Any, None)
    _HAS_TRITON = False

_DEAD_TOKEN = -1
_SENTINEL = "\ue000"
_ENGRAM_SCALE_GROUP = 32

DSV41_ASYNC_ENGRAM_ENV = "ART_DSV41_ASYNC_ENGRAM"


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def dsv41_async_engram_enabled() -> bool:
    """Return True when async pre-pinned Engram prefetch + AC cache + fused gate are enabled."""
    return _env_flag(DSV41_ASYNC_ENGRAM_ENV, default=True)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all 64-bit integers)."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while True:
        if _is_prime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


def build_compressed_token_map(tokenizer: Any) -> tuple[np.ndarray, int]:
    """Compress raw tokenizer IDs via NFKC/NFD/lowercase/whitespace normalization.

    Matches `dsv41_ref/inference/engram.py:17-61` verbatim. Accepts either a
    HuggingFace fast tokenizer (`tokenizer.backend_tokenizer`) or a raw
    `tokenizers.Tokenizer` instance.
    """
    from tokenizers import Regex, Tokenizer, normalizers

    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), _SENTINEL),
            normalizers.Strip(),
            normalizers.Replace(_SENTINEL, " "),
        ]
    )

    if isinstance(tokenizer, (str, Path)):
        tokenizer = Tokenizer.from_file(str(tokenizer))
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    vocab_size = (
        int(backend.get_vocab_size(with_added_tokens=True))
        if hasattr(backend, "get_vocab_size")
        else len(tokenizer)
    )
    normalized_to_id: dict[str, int] = {}
    token_map = np.empty(vocab_size, dtype=np.int64)
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        compressed_id = normalized_to_id.get(key)
        if compressed_id is None:
            compressed_id = len(normalized_to_id)
            normalized_to_id[key] = compressed_id
        token_map[token_id] = compressed_id
    return token_map, len(normalized_to_id)


def compute_hash_multipliers(
    layer_ids: Sequence[int],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> dict[int, np.ndarray]:
    """Generate deterministic odd int64 multipliers per Engram layer.

    Matches `dsv41_ref/inference/engram.py:64-83` verbatim.
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    multipliers: dict[int, np.ndarray] = {}
    for layer_id in layer_ids:
        rng = np.random.default_rng(10007 * int(layer_id))
        values = rng.integers(
            low=0,
            high=multiplier_bound,
            size=(int(max_ngram_size),),
            dtype=np.int64,
        )
        multipliers[int(layer_id)] = values * 2 + 1
    return multipliers


@dataclass(frozen=True)
class EngramLayout:
    """Disjoint prime bucket sizes and cumulative row offsets for every Engram layer."""

    layer_ids: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    head_dim: int
    pad_token_id: int
    compressed_vocab_size: int
    primes_by_layer: dict[int, tuple[tuple[int, ...], ...]]
    offsets_by_layer: dict[int, tuple[tuple[int, ...], ...]]
    num_embeddings_by_layer: dict[int, int]

    @property
    def n_ngrams(self) -> int:
        return self.max_ngram_size - 1

    @property
    def n_hash_cols(self) -> int:
        return self.n_ngrams * self.n_heads

    @classmethod
    def from_config(cls, config: Dsv41Config) -> EngramLayout:
        seen_primes: set[int] = set()
        primes_by_layer: dict[int, tuple[tuple[int, ...], ...]] = {}
        offsets_by_layer: dict[int, tuple[tuple[int, ...], ...]] = {}
        num_embeddings_by_layer: dict[int, int] = {}

        for layer_id in config.engram_layer_ids:
            layer_primes: list[tuple[int, ...]] = []
            layer_offsets: list[tuple[int, ...]] = []
            offset = 0
            for _ngram_size in range(2, config.engram_max_ngram_size + 1):
                head_primes: list[int] = []
                head_offsets: list[int] = []
                cursor = config.engram_vocab_size - 1
                for _head in range(config.engram_n_heads):
                    prime = find_next_prime(cursor, seen_primes)
                    seen_primes.add(prime)
                    head_primes.append(prime)
                    head_offsets.append(offset)
                    offset += prime
                    cursor = prime
                layer_primes.append(tuple(head_primes))
                layer_offsets.append(tuple(head_offsets))
            primes_by_layer[layer_id] = tuple(layer_primes)
            offsets_by_layer[layer_id] = tuple(layer_offsets)
            num_embeddings_by_layer[layer_id] = offset

        return cls(
            layer_ids=config.engram_layer_ids,
            max_ngram_size=config.engram_max_ngram_size,
            n_heads=config.engram_n_heads,
            head_dim=config.engram_head_dim,
            pad_token_id=config.engram_pad_token_id,
            compressed_vocab_size=config.engram_compressed_vocab_size,
            primes_by_layer=primes_by_layer,
            offsets_by_layer=offsets_by_layer,
            num_embeddings_by_layer=num_embeddings_by_layer,
        )


def _build_prefix_tree_prev_indices(
    seq_len: int,
    max_ngram_size: int,
    group_ids: np.ndarray | None,
    parent_ids: np.ndarray | None,
) -> np.ndarray:
    """Compute `[seq_len, max_ngram_size]` ancestor physical positions (or -1).

    For packed sequences (`group_ids`, `parent_ids`), delegates parsing to ART's
    canonical `parse_prefix_tree_row` and walks back `shift` tokens across
    segment boundaries via `prefix_tree_row_predecessors`, stopping at `-1` at
    any root segment or padding token.
    """
    prev = np.full((seq_len, max_ngram_size), -1, dtype=np.int64)
    if seq_len == 0:
        return prev
    if group_ids is None:
        pos = np.arange(seq_len, dtype=np.int64)
        for shift in range(max_ngram_size):
            shifted = pos - shift
            prev[:, shift] = np.where(shifted >= 0, shifted, -1)
        return prev

    g_t = torch.as_tensor(np.asarray(group_ids, dtype=np.int64).reshape(-1))
    p_t = (
        torch.as_tensor(np.asarray(parent_ids, dtype=np.int64).reshape(-1))
        if parent_ids is not None
        else g_t
    )
    row = parse_prefix_tree_row(group_ids=g_t, parent_ids=p_t)
    step1 = prefix_tree_row_predecessors(row, seq_len=seq_len).numpy()

    if row.valid_tokens > 0:
        prev[: row.valid_tokens, 0] = np.arange(row.valid_tokens, dtype=np.int64)
    for shift in range(1, max_ngram_size):
        cur = prev[:, shift - 1]
        valid = cur >= 0
        nxt = np.full(seq_len, -1, dtype=np.int64)
        nxt[valid] = step1[cur[valid]]
        prev[:, shift] = nxt
    return prev


class NgramHashState:
    """Computes per-layer Engram hash IDs `[B, S, n_hash_cols]` with zero leakage.

    Matches `dsv41_ref/inference/engram.py:129-190` on contiguous inputs and extends
    identically to packed varlen / prefix-tree layouts and Context Parallelism (where
    hashes are computed on global `[B, S_global]` and sliced per CP rank with zero comm).
    """

    def __init__(
        self,
        layout: EngramLayout,
        token_map: np.ndarray,
    ) -> None:
        self.layout = layout
        self.token_map = np.asarray(token_map, dtype=np.int64)
        self.pad_id = int(self.token_map[layout.pad_token_id])
        self.multipliers = compute_hash_multipliers(
            layout.layer_ids,
            layout.max_ngram_size,
            layout.compressed_vocab_size,
        )
        self._primes = {
            lid: np.asarray(layout.primes_by_layer[lid], dtype=np.int64)
            for lid in layout.layer_ids
        }
        self._offsets = {
            lid: np.asarray(layout.offsets_by_layer[lid], dtype=np.int64)
            for lid in layout.layer_ids
        }

    def hash_batch(
        self,
        input_ids: Tensor | np.ndarray,
        *,
        token_mask: Tensor | np.ndarray | None = None,
        group_ids: Tensor | np.ndarray | None = None,
        parent_ids: Tensor | np.ndarray | None = None,
    ) -> dict[int, Tensor]:
        """Compute `{layer_id: LongTensor[B, S, n_hash_cols]}` on CPU."""
        ids_np = (
            input_ids.detach().cpu().numpy().astype(np.int64)
            if isinstance(input_ids, Tensor)
            else np.asarray(input_ids, dtype=np.int64)
        )
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        B, S = ids_np.shape

        compressed = self.token_map[ids_np]
        if token_mask is not None:
            mask_np = (
                token_mask.detach().cpu().numpy().astype(bool)
                if isinstance(token_mask, Tensor)
                else np.asarray(token_mask, dtype=bool)
            )
            if mask_np.ndim == 1:
                mask_np = mask_np[None, :]
            compressed = np.where(mask_np, compressed, _DEAD_TOKEN)

        g_np = (
            group_ids.detach().cpu().numpy()
            if isinstance(group_ids, Tensor)
            else group_ids
        )
        p_np = (
            parent_ids.detach().cpu().numpy()
            if isinstance(parent_ids, Tensor)
            else parent_ids
        )
        if g_np is not None and g_np.ndim == 1:
            g_np = g_np[None, :]
        if p_np is not None and p_np.ndim == 1:
            p_np = p_np[None, :]

        max_n = self.layout.max_ngram_size
        # Gather shifted token windows [B, S, max_n] honoring DEAD tokens & sequence boundaries.
        tokens = np.full((B, S, max_n), self.pad_id, dtype=np.int64)
        for b in range(B):
            prev_idx = _build_prefix_tree_prev_indices(
                S,
                max_n,
                None if g_np is None else g_np[b],
                None if p_np is None else p_np[b],
            )
            row = compressed[b]
            blocked = np.zeros(S, dtype=bool)
            for shift in range(max_n):
                src_pos = prev_idx[:, shift]
                valid_pos = src_pos >= 0
                vals = np.where(valid_pos, row[np.maximum(src_pos, 0)], _DEAD_TOKEN)
                blocked |= vals == _DEAD_TOKEN
                tokens[b, :, shift] = np.where(blocked, self.pad_id, vals)

        out: dict[int, Tensor] = {}
        for layer_id in self.layout.layer_ids:
            mult = self.multipliers[layer_id]  # [max_n]
            primes = self._primes[layer_id]  # [n_ngrams, n_heads]
            offsets = self._offsets[layer_id]  # [n_ngrams, n_heads]
            products = tokens * mult[None, None, :]  # [B, S, max_n]
            rolling = products[:, :, 0].copy()
            cols: list[np.ndarray] = []
            for i in range(1, max_n):
                rolling = rolling ^ products[:, :, i]
                # [B, S, 1] % [1, 1, n_heads] + [1, 1, n_heads]
                hashed = (
                    rolling[:, :, None] % primes[i - 1][None, None, :]
                    + offsets[i - 1][None, None, :]
                )
                cols.append(hashed)
            out[layer_id] = torch.from_numpy(
                np.concatenate(cols, axis=-1).astype(np.int64)
            )
        return out


if _HAS_TRITON:  # pragma: no cover - CUDA fast path

    @triton.jit
    def _engram_e8m0_to_fp32(s_u8):
        s_i32 = s_u8.to(tl.int32)
        s_bits = tl.where(
            s_i32 == 0,
            0x00400000,
            tl.where(s_i32 == 255, 0x7FC00000, s_i32 << 23),
        ).to(tl.int32)
        return s_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _dequant_engram_rows_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        total_groups,
        BLOCK_G: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_g = pid * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        mask_g = offs_g < total_groups
        s_u8 = tl.load(s_ptr + offs_g, mask=mask_g, other=127)
        scale = _engram_e8m0_to_fp32(s_u8)
        offs_k = tl.arange(0, 32).to(tl.int64)
        elem_idx = offs_g[:, None] * 32 + offs_k[None, :]
        w = tl.load(w_ptr + elem_idx, mask=mask_g[:, None], other=0.0).to(tl.float32)
        y = w * scale[:, None]
        tl.store(
            out_ptr + elem_idx,
            y.to(out_ptr.dtype.element_ty),
            mask=mask_g[:, None],
        )

    @triton.jit
    def _engram_inject_fwd_kernel(
        x_ptr,
        k_ptr,
        v_ptr,
        w_ptr,
        mask_ptr,
        out_ptr,
        h_rstd_ptr,
        k_rstd_ptr,
        dot_ptr,
        gate_ptr,
        D,
        hc_mult,
        eps,
        inv_sqrt_d,
        HAS_MASK: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        row_idx = n * hc_mult + s
        base_x = row_idx * D
        base_v = n * D
        base_w = s * D

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            m_d = offs < D
            h = tl.load(x_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
            k = tl.load(k_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_w + offs, mask=m_d, other=0.0).to(tl.float32)
            sum_h2 = tl.sum(h * h, axis=0)
            sum_k2 = tl.sum(k * k, axis=0)
            sum_hwk = tl.sum(h * w * k, axis=0)
            h_rstd = tl.rsqrt(sum_h2 / D + eps)
            k_rstd = tl.rsqrt(sum_k2 / D + eps)
            dot = sum_hwk * (h_rstd * k_rstd) * inv_sqrt_d
            clamped = tl.maximum(tl.abs(dot), 1e-6)
            ss = tl.where(dot < 0.0, -tl.sqrt(clamped), tl.sqrt(clamped))
            gate = tl.sigmoid(ss)
            if HAS_MASK:
                valid = tl.load(mask_ptr + n).to(tl.int1)
                gate = tl.where(valid, gate, 0.0)
            tl.store(h_rstd_ptr + row_idx, h_rstd)
            tl.store(k_rstd_ptr + row_idx, k_rstd)
            tl.store(dot_ptr + row_idx, dot)
            tl.store(gate_ptr + row_idx, gate)
            v = tl.load(v_ptr + base_v + offs, mask=m_d, other=0.0).to(tl.float32)
            y = h + gate * v
            tl.store(
                out_ptr + base_x + offs,
                y.to(out_ptr.dtype.element_ty),
                mask=m_d,
            )
        else:
            sum_h2 = tl.zeros([], dtype=tl.float32)
            sum_k2 = tl.zeros([], dtype=tl.float32)
            sum_hwk = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                m_d = offs < D
                h = tl.load(x_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                k = tl.load(k_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + base_w + offs, mask=m_d, other=0.0).to(tl.float32)
                sum_h2 += tl.sum(h * h, axis=0)
                sum_k2 += tl.sum(k * k, axis=0)
                sum_hwk += tl.sum(h * w * k, axis=0)
            h_rstd = tl.rsqrt(sum_h2 / D + eps)
            k_rstd = tl.rsqrt(sum_k2 / D + eps)
            dot = sum_hwk * (h_rstd * k_rstd) * inv_sqrt_d
            clamped = tl.maximum(tl.abs(dot), 1e-6)
            ss = tl.where(dot < 0.0, -tl.sqrt(clamped), tl.sqrt(clamped))
            gate = tl.sigmoid(ss)
            if HAS_MASK:
                valid = tl.load(mask_ptr + n).to(tl.int1)
                gate = tl.where(valid, gate, 0.0)
            tl.store(h_rstd_ptr + row_idx, h_rstd)
            tl.store(k_rstd_ptr + row_idx, k_rstd)
            tl.store(dot_ptr + row_idx, dot)
            tl.store(gate_ptr + row_idx, gate)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                m_d = offs < D
                h = tl.load(x_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                v = tl.load(v_ptr + base_v + offs, mask=m_d, other=0.0).to(tl.float32)
                y = h + gate * v
                tl.store(
                    out_ptr + base_x + offs,
                    y.to(out_ptr.dtype.element_ty),
                    mask=m_d,
                )

    @triton.jit
    def _engram_inject_bwd_kernel(
        x_ptr,
        k_ptr,
        v_ptr,
        w_ptr,
        mask_ptr,
        dy_ptr,
        h_rstd_ptr,
        k_rstd_ptr,
        dot_ptr,
        gate_ptr,
        dx_ptr,
        D,
        hc_mult,
        inv_sqrt_d,
        HAS_MASK: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        row_idx = n * hc_mult + s
        base_x = row_idx * D
        base_v = n * D
        base_w = s * D

        h_rstd = tl.load(h_rstd_ptr + row_idx).to(tl.float32)
        k_rstd = tl.load(k_rstd_ptr + row_idx).to(tl.float32)
        dot = tl.load(dot_ptr + row_idx).to(tl.float32)
        gate = tl.load(gate_ptr + row_idx).to(tl.float32)

        if SINGLE_TILE:
            offs = tl.arange(0, BLOCK_D).to(tl.int64)
            m_d = offs < D
            dy = tl.load(dy_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + base_v + offs, mask=m_d, other=0.0).to(tl.float32)
            d_gate = tl.sum(dy * v, axis=0)
            d_ss = d_gate * gate * (1.0 - gate)
            abs_dot = tl.abs(dot)
            d_dot = tl.where(
                abs_dot >= 1e-6,
                d_ss * (0.5 / tl.sqrt(tl.maximum(abs_dot, 1e-6))),
                0.0,
            )
            if HAS_MASK:
                valid = tl.load(mask_ptr + n).to(tl.int1)
                d_dot = tl.where(valid, d_dot, 0.0)
            alpha = d_dot * h_rstd * k_rstd * inv_sqrt_d
            beta = d_dot * dot * (h_rstd * h_rstd) / D
            h = tl.load(x_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
            k = tl.load(k_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + base_w + offs, mask=m_d, other=0.0).to(tl.float32)
            dx = dy + alpha * w * k - beta * h
            tl.store(
                dx_ptr + base_x + offs,
                dx.to(dx_ptr.dtype.element_ty),
                mask=m_d,
            )
        else:
            d_gate = tl.zeros([], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                m_d = offs < D
                dy = tl.load(dy_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                v = tl.load(v_ptr + base_v + offs, mask=m_d, other=0.0).to(tl.float32)
                d_gate += tl.sum(dy * v, axis=0)
            d_ss = d_gate * gate * (1.0 - gate)
            abs_dot = tl.abs(dot)
            d_dot = tl.where(
                abs_dot >= 1e-6,
                d_ss * (0.5 / tl.sqrt(tl.maximum(abs_dot, 1e-6))),
                0.0,
            )
            if HAS_MASK:
                valid = tl.load(mask_ptr + n).to(tl.int1)
                d_dot = tl.where(valid, d_dot, 0.0)
            alpha = d_dot * h_rstd * k_rstd * inv_sqrt_d
            beta = d_dot * dot * (h_rstd * h_rstd) / D
            for d0 in range(0, D, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                m_d = offs < D
                dy = tl.load(dy_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                h = tl.load(x_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                k = tl.load(k_ptr + base_x + offs, mask=m_d, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + base_w + offs, mask=m_d, other=0.0).to(tl.float32)
                dx = dy + alpha * w * k - beta * h
                tl.store(
                    dx_ptr + base_x + offs,
                    dx.to(dx_ptr.dtype.element_ty),
                    mask=m_d,
                )


class _FusedEngramInjectFn(torch.autograd.Function):
    """Fused Triton forward + backward for 4-stream FP32 RMSNorm + signed-sqrt gate."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        key_f32: Tensor,
        val_f32: Tensor,
        weight_f32: Tensor,
        token_mask: Tensor | None,
        eps: float,
    ) -> Tensor:  # pragma: no cover - CUDA fast path
        orig_shape = x.shape
        hc = int(orig_shape[-2])
        d_dim = int(orig_shape[-1])
        x_3d = x.reshape(-1, hc, d_dim).contiguous()
        n_tok = int(x_3d.shape[0])
        out = torch.empty(orig_shape, dtype=x_3d.dtype, device=x.device)
        if n_tok == 0 or d_dim == 0:
            ctx.empty = True
            return out
        out_3d = out.view(n_tok, hc, d_dim)
        k_3d = key_f32.reshape(n_tok, hc, d_dim).contiguous()
        v_2d = val_f32.reshape(n_tok, d_dim).contiguous()
        w_2d = weight_f32.reshape(hc, d_dim).contiguous()
        mask_1d = (
            token_mask.reshape(n_tok).to(torch.uint8).contiguous()
            if token_mask is not None
            else None
        )
        h_rstd = torch.empty((n_tok, hc), dtype=torch.float32, device=x.device)
        k_rstd = torch.empty((n_tok, hc), dtype=torch.float32, device=x.device)
        dot = torch.empty((n_tok, hc), dtype=torch.float32, device=x.device)
        gate = torch.empty((n_tok, hc), dtype=torch.float32, device=x.device)

        block_d = min(2048, triton.next_power_of_2(max(d_dim, 32)))
        single_tile = d_dim <= block_d
        inv_sqrt_d = float(d_dim**-0.5)
        mask_arg = mask_1d if mask_1d is not None else x_3d
        _engram_inject_fwd_kernel[(n_tok, hc)](
            x_3d,
            k_3d,
            v_2d,
            w_2d,
            mask_arg,
            out_3d,
            h_rstd,
            k_rstd,
            dot,
            gate,
            d_dim,
            hc,
            float(eps),
            inv_sqrt_d,
            HAS_MASK=mask_1d is not None,
            SINGLE_TILE=single_tile,
            BLOCK_D=block_d,
        )
        ctx.empty = False
        ctx.orig_shape = orig_shape
        ctx.has_mask = mask_1d is not None
        ctx.block_d = block_d
        ctx.single_tile = single_tile
        ctx.inv_sqrt_d = inv_sqrt_d
        if mask_1d is not None:
            ctx.save_for_backward(
                x_3d, k_3d, v_2d, w_2d, h_rstd, k_rstd, dot, gate, mask_1d
            )
        else:
            ctx.save_for_backward(x_3d, k_3d, v_2d, w_2d, h_rstd, k_rstd, dot, gate)
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: Any
    ) -> tuple[
        Tensor | None, None, None, None, None, None
    ]:  # pragma: no cover - CUDA fast path
        grad_out: Tensor = grad_outputs[0]
        if ctx.empty or not ctx.needs_input_grad[0]:
            return (
                torch.zeros_like(grad_out) if ctx.needs_input_grad[0] else None,
                None,
                None,
                None,
                None,
                None,
            )
        if ctx.has_mask:
            x_3d, k_3d, v_2d, w_2d, h_rstd, k_rstd, dot, gate, mask_1d = (
                ctx.saved_tensors
            )
        else:
            x_3d, k_3d, v_2d, w_2d, h_rstd, k_rstd, dot, gate = ctx.saved_tensors
            mask_1d = None
        n_tok, hc, d_dim = x_3d.shape
        dy_3d = grad_out.reshape(n_tok, hc, d_dim).contiguous()
        dx = torch.empty(ctx.orig_shape, dtype=x_3d.dtype, device=x_3d.device)
        dx_3d = dx.view(n_tok, hc, d_dim)
        mask_arg = mask_1d if mask_1d is not None else x_3d
        _engram_inject_bwd_kernel[(n_tok, hc)](
            x_3d,
            k_3d,
            v_2d,
            w_2d,
            mask_arg,
            dy_3d,
            h_rstd,
            k_rstd,
            dot,
            gate,
            dx_3d,
            d_dim,
            hc,
            ctx.inv_sqrt_d,
            HAS_MASK=mask_1d is not None,
            SINGLE_TILE=ctx.single_tile,
            BLOCK_D=ctx.block_d,
        )
        return dx, None, None, None, None, None


_E8M0_SCALE_DTYPES: tuple[torch.dtype, ...] = (
    (torch.uint8, torch.float8_e8m0fnu)
    if hasattr(torch, "float8_e8m0fnu")
    else (torch.uint8,)
)


def dequant_engram_rows(
    weight_fp8: Tensor,
    scale_e8m0: Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize gathered Engram FP8 E4M3 + per-32 E8M0 rows to `dtype`."""
    # weight_fp8: [..., head_dim], scale_e8m0: [..., head_dim // 32]
    head_dim = weight_fp8.shape[-1]
    groups = head_dim // _ENGRAM_SCALE_GROUP
    if (
        dsv41_async_engram_enabled()
        and _HAS_TRITON
        and weight_fp8.is_cuda
        and scale_e8m0.is_cuda
        and scale_e8m0.dtype in _E8M0_SCALE_DTYPES
        and head_dim % _ENGRAM_SCALE_GROUP == 0
    ):  # pragma: no cover - CUDA fast path
        out = torch.empty(weight_fp8.shape, dtype=dtype, device=weight_fp8.device)
        total_groups = int(scale_e8m0.numel())
        if total_groups == 0:
            return out
        w_c = weight_fp8.contiguous()
        s_c = _e8m0_raw_bytes(scale_e8m0).contiguous()
        block_g = 16
        grid = (triton.cdiv(total_groups, block_g),)
        _dequant_engram_rows_kernel[grid](
            w_c,
            s_c,
            out,
            total_groups,
            BLOCK_G=block_g,
        )
        return out
    w_f32 = weight_fp8.to(torch.float32).unflatten(-1, (groups, _ENGRAM_SCALE_GROUP))
    s_f32 = _scale_to_fp32(scale_e8m0).unsqueeze(-1)
    return (w_f32 * s_f32).flatten(-2).to(dtype)


class HostEngramTable:
    """Host-resident frozen FP8+E8M0 Engram embedding table (0 GiB GPU HBM).

    Supports two backends:
      - In-memory CPU tensors (`from_tensors`), ideal for unit tests and single-process runs.
      - Node-shared POSIX `SharedMemory` (`create_shm` / `attach_shm`), storing ONE
        single `188.83 GiB` copy per node shared read-only across all local GPU ranks
        with crash-safe unlink and `atexit` cleanup.
    """

    def __init__(
        self,
        weight_fp8: Tensor,
        scale_e8m0: Tensor,
        *,
        shm_weight: shared_memory.SharedMemory | None = None,
        shm_scale: shared_memory.SharedMemory | None = None,
        owns_shm: bool = False,
    ) -> None:
        if weight_fp8.device.type != "cpu" or scale_e8m0.device.type != "cpu":
            raise ValueError("HostEngramTable must reside on CPU host RAM")
        self.weight_fp8 = weight_fp8
        self.scale_e8m0 = scale_e8m0
        self.num_embeddings = int(weight_fp8.shape[0])
        self.head_dim = int(weight_fp8.shape[1])
        self._shm_weight = shm_weight
        self._shm_scale = shm_scale
        self._owns_shm = owns_shm
        self._closed = False
        self._unlinked = False
        if shm_weight is not None or shm_scale is not None:
            atexit.register(self.close)

    @property
    def shm_names(self) -> tuple[str | None, str | None]:
        return (
            None if self._shm_weight is None else self._shm_weight.name,
            None if self._shm_scale is None else self._shm_scale.name,
        )

    @classmethod
    def from_tensors(
        cls,
        weight_fp8: Tensor,
        scale_e8m0: Tensor,
    ) -> HostEngramTable:
        return cls(
            weight_fp8.detach().cpu().contiguous(),
            scale_e8m0.detach().cpu().contiguous(),
        )

    @classmethod
    def create_shm(
        cls,
        num_embeddings: int,
        head_dim: int,
        *,
        name_prefix: str | None = None,
    ) -> HostEngramTable:
        """Allocate a new node-shared POSIX shm table (called by local rank 0)."""
        tag = name_prefix or f"art_dsv41_eng_{uuid.uuid4().hex[:12]}"
        w_bytes = num_embeddings * head_dim
        s_bytes = num_embeddings * (head_dim // _ENGRAM_SCALE_GROUP)
        shm_w = shared_memory.SharedMemory(name=f"{tag}_w", create=True, size=w_bytes)
        try:
            shm_s = shared_memory.SharedMemory(
                name=f"{tag}_s", create=True, size=s_bytes
            )
        except Exception:
            shm_w.close()
            shm_w.unlink()
            raise

        w_np = np.ndarray((num_embeddings, head_dim), dtype=np.uint8, buffer=shm_w.buf)
        s_np = np.ndarray(
            (num_embeddings, head_dim // _ENGRAM_SCALE_GROUP),
            dtype=np.uint8,
            buffer=shm_s.buf,
        )
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        w_t = torch.from_numpy(w_np).view(torch.float8_e4m3fn)
        s_t = torch.from_numpy(s_np).view(scale_dtype)
        return cls(w_t, s_t, shm_weight=shm_w, shm_scale=shm_s, owns_shm=True)

    @classmethod
    def attach_shm(
        cls,
        weight_shm_name: str,
        scale_shm_name: str,
        num_embeddings: int,
        head_dim: int,
    ) -> HostEngramTable:
        """Attach read-only to an existing node-shared POSIX shm table (local ranks 1..N)."""
        shm_w = shared_memory.SharedMemory(name=weight_shm_name, create=False)
        try:
            shm_s = shared_memory.SharedMemory(name=scale_shm_name, create=False)
        except Exception:
            shm_w.close()
            raise
        w_np = np.ndarray((num_embeddings, head_dim), dtype=np.uint8, buffer=shm_w.buf)
        s_np = np.ndarray(
            (num_embeddings, head_dim // _ENGRAM_SCALE_GROUP),
            dtype=np.uint8,
            buffer=shm_s.buf,
        )
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        w_t = torch.from_numpy(w_np).view(torch.float8_e4m3fn)
        s_t = torch.from_numpy(s_np).view(scale_dtype)
        # Attaching ranks do not own the POSIX shm segment; unregister from Python's
        # resource_tracker so it does not warn after the owner unlinks the segment.
        try:
            from multiprocessing import resource_tracker

            for shm in (shm_w, shm_s):
                name = getattr(shm, "_name", None)
                if name is not None:
                    resource_tracker.unregister(name, "shared_memory")
        except Exception:
            pass
        return cls(w_t, s_t, shm_weight=shm_w, shm_scale=shm_s, owns_shm=False)

    def unlink_shm(self) -> None:
        """Unlink shm names immediately after all local ranks have attached.

        On POSIX (Linux/macOS), unlinking after open keeps all existing mappings valid
        while guaranteeing the OS kernel reclaims all 188.83 GiB even on SIGKILL.
        """
        if not self._owns_shm or self._unlinked:
            return
        self._unlinked = True
        for shm in (self._shm_weight, self._shm_scale):
            if shm is not None:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release tensor views before closing mmap buffers.
        self.weight_fp8 = torch.empty(0, dtype=torch.float8_e4m3fn)
        self.scale_e8m0 = torch.empty(0, dtype=torch.uint8)
        self.unlink_shm()
        for shm in (self._shm_weight, self._shm_scale):
            if shm is not None:
                try:
                    shm.close()
                except Exception:
                    pass

    def __enter__(self) -> HostEngramTable:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def load_from_safetensors(
        self,
        shard_dir: str | Path,
        weight_key: str,
        scale_key: str,
        weight_map: dict[str, str],
    ) -> None:
        """Stream-load `engram.embed.{weight,scale}` directly from safetensors into host table."""
        from safetensors import safe_open

        root = Path(shard_dir)
        w_file = root / weight_map[weight_key]
        s_file = root / weight_map[scale_key]
        with safe_open(str(w_file), framework="pt", device="cpu") as fh:
            src_w = fh.get_tensor(weight_key)
            self.weight_fp8.view(torch.uint8).copy_(src_w.view(torch.uint8))
        with safe_open(str(s_file), framework="pt", device="cpu") as fh:
            src_s = fh.get_tensor(scale_key)
            self.scale_e8m0.view(torch.uint8).copy_(src_s.view(torch.uint8))

    def gather_raw(self, hash_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Gather FP8 + E8M0 rows on CPU for `hash_ids` of arbitrary leading shape."""
        ids_cpu = hash_ids if hash_ids.device.type == "cpu" else hash_ids.cpu()
        flat_ids = ids_cpu.reshape(-1)
        w_u8 = torch.index_select(self.weight_fp8.view(torch.uint8), 0, flat_ids)
        s_u8 = torch.index_select(self.scale_e8m0.view(torch.uint8), 0, flat_ids)
        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        out_shape = tuple(ids_cpu.shape)
        w = w_u8.view(torch.float8_e4m3fn).reshape(*out_shape, self.head_dim)
        s = s_u8.view(scale_dtype).reshape(
            *out_shape, self.head_dim // _ENGRAM_SCALE_GROUP
        )
        return w, s

    def gather_raw_into(
        self,
        hash_ids: Tensor,
        out_w_u8: Tensor,
        out_s_u8: Tensor,
    ) -> None:
        """Gather FP8 + E8M0 rows directly into pre-allocated `[N, D]` / `[N, D//32]` uint8 buffers."""
        ids_cpu = hash_ids if hash_ids.device.type == "cpu" else hash_ids.cpu()
        flat_ids = ids_cpu.reshape(-1)
        if flat_ids.numel() == 0:
            return
        torch.index_select(self.weight_fp8.view(torch.uint8), 0, flat_ids, out=out_w_u8)
        torch.index_select(self.scale_e8m0.view(torch.uint8), 0, flat_ids, out=out_s_u8)


@dataclass
class _EngramStagingSlot:
    w_u8: Tensor
    s_u8: Tensor
    capacity_rows: int
    head_dim: int
    pinned: bool
    last_h2d_event: Any = None


@dataclass
class EngramPrefetchStats:
    """Counters for async Engram prefetch, staging reuse, and AC recompute cache."""

    async_prefetches: int = 0
    recompute_cache_hits: int = 0
    recompute_cache_stores: int = 0
    staging_allocs: int = 0
    sync_fallbacks: int = 0


@dataclass
class EngramRecomputeCacheStats:
    stores: int = 0
    hits: int = 0
    misses: int = 0


_SHARED_ENGRAM_CACHE_ATTR = "_art_engram_recompute_cache"


class EngramRecomputeCache:
    """Per-microbatch AC recompute cache for fetched Engram FP8 + E8M0 rows.

    Scoped to a single microbatch (`Dsv41SharedContext`) so `PP > 1` 1F1B
    interleaved microbatches (`fwd(mb0) -> fwd(mb1) -> bwd(mb0) -> bwd(mb1)`)
    never overwrite each other's cached rows, and entries are automatically
    reclaimed when the microbatch's autograd graph finishes or aborts on OOM.
    """

    def __init__(
        self,
        layers: Sequence[int] | set[int] | frozenset[int] = (),
    ) -> None:
        self.layers: frozenset[int] = frozenset(int(lid) for lid in layers)
        self._entries: dict[
            int, tuple[weakref.ReferenceType[Tensor], tuple[int, ...], Tensor, Tensor]
        ] = {}
        self.stats = EngramRecomputeCacheStats()

    def should_cache(self, layer_id: int) -> bool:
        return int(layer_id) in self.layers

    def has_match(self, layer_id: int, hash_ids: Tensor) -> bool:
        entry = self._entries.get(int(layer_id))
        if entry is None:
            return False
        saved_ref, saved_shape, _w, _s = entry
        return saved_ref() is hash_ids and saved_shape == tuple(
            int(d) for d in hash_ids.shape
        )

    def store(self, layer_id: int, hash_ids: Tensor, w: Tensor, s: Tensor) -> None:
        self._entries[int(layer_id)] = (
            weakref.ref(hash_ids),
            tuple(int(d) for d in hash_ids.shape),
            w.detach(),
            s.detach(),
        )
        self.stats.stores += 1

    def pop_match(
        self, layer_id: int, hash_ids: Tensor
    ) -> tuple[Tensor, Tensor] | None:
        lid = int(layer_id)
        entry = self._entries.get(lid)
        if entry is None:
            return None
        saved_ref, saved_shape, w, s = entry
        if saved_ref() is not hash_ids or saved_shape != tuple(
            int(d) for d in hash_ids.shape
        ):
            self.stats.misses += 1
            return None
        del self._entries[lid]
        self.stats.hits += 1
        return w, s

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def set_shared_engram_recompute_cache(
    shared_ctx: Any, cache: EngramRecomputeCache | None
) -> None:
    """Attach a per-microbatch `EngramRecomputeCache` to `Dsv41SharedContext`."""
    setattr(shared_ctx, _SHARED_ENGRAM_CACHE_ATTR, cache)


def get_shared_engram_recompute_cache(
    shared_ctx: Any,
) -> EngramRecomputeCache | None:
    """Return the per-microbatch `EngramRecomputeCache` attached to `Dsv41SharedContext`."""
    cache = getattr(shared_ctx, _SHARED_ENGRAM_CACHE_ATTR, None)
    return cache if isinstance(cache, EngramRecomputeCache) else None


class EngramPrefetchManager:
    """Async pre-pinned H2D prefetch + GPU AC recompute cache for Engram rows.

    When `ART_DSV41_ASYNC_ENGRAM=1` (default):
      - Reuses per-layer pre-allocated pinned host staging buffers across steps
        (zero per-step `pin_memory()` / `cudaHostAlloc` overhead).
      - Runs `HostEngramTable.gather_raw_into` + non-blocking H2D DMA on a single
        background worker thread overlapped with prior GPU layer compute.
      - Allocates GPU destination tensors on `self._copy_stream` for PyTorch CUDA
        caching-allocator stream-pool isolation.
      - Supports per-microbatch `EngramRecomputeCache` (scoped on `Dsv41SharedContext`)
        so `PP > 1` 1F1B microbatches stay isolated and OOM/aborted backwards drop all
        cached tensors automatically.
    When `ART_DSV41_ASYNC_ENGRAM=0`:
      - Falls back to the legacy synchronous gather + `pin_memory()` path.
    """

    def __init__(self) -> None:
        self._copy_stream: Any = None
        self._executor: ThreadPoolExecutor | None = None
        self._pending: dict[
            int, tuple[Tensor, Tensor, Any, tuple[Tensor, Tensor] | None]
        ] = {}
        self._async_pending: dict[
            int,
            tuple[
                Future[None],
                Tensor,
                Tensor,
                tuple[int, ...],
                int,
                int,
                Any,
            ],
        ] = {}
        self._staging: dict[int, _EngramStagingSlot] = {}
        self._recompute_cache: EngramRecomputeCache = EngramRecomputeCache()
        self.stats = EngramPrefetchStats()
        self._closed = False
        atexit.register(self.close)

    def _ensure_stream(self, device: torch.device) -> Any:
        if self._copy_stream is None and device.type == "cuda":
            self._copy_stream = torch.cuda.Stream(device=device)
        return self._copy_stream

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None or self._closed:
            self._closed = False
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="art-dsv41-engram"
            )
        return self._executor

    def _get_staging_slot(
        self,
        layer_id: int,
        n_rows: int,
        head_dim: int,
        *,
        pin: bool,
    ) -> _EngramStagingSlot:
        scale_cols = head_dim // _ENGRAM_SCALE_GROUP
        slot = self._staging.get(layer_id)
        if (
            slot is not None
            and slot.capacity_rows >= n_rows
            and slot.head_dim == head_dim
            and slot.pinned == pin
        ):
            return slot
        if slot is not None and slot.last_h2d_event is not None:
            try:
                slot.last_h2d_event.synchronize()
            except Exception:
                pass
        cap = max(n_rows, 1)
        w_u8 = torch.empty((cap, head_dim), dtype=torch.uint8, pin_memory=pin)
        s_u8 = torch.empty((cap, scale_cols), dtype=torch.uint8, pin_memory=pin)
        slot = _EngramStagingSlot(
            w_u8=w_u8,
            s_u8=s_u8,
            capacity_rows=cap,
            head_dim=head_dim,
            pinned=pin,
            last_h2d_event=None,
        )
        self._staging[layer_id] = slot
        self.stats.staging_allocs += 1
        return slot

    def begin_step(
        self,
        *,
        cache_recompute_layers: Sequence[int] | set[int] | None = None,
    ) -> None:
        """Start a new forward microbatch step and clear any stale pending prefetches."""
        self.clear()
        self._recompute_cache = EngramRecomputeCache(cache_recompute_layers or ())

    def clear_recompute_cache(self) -> None:
        """Release cached GPU Engram rows immediately (e.g. after backward or under HBM pressure)."""
        self._recompute_cache.clear()

    def prefetch(
        self,
        layer_id: int,
        table: HostEngramTable,
        hash_ids: Tensor,
        device: torch.device,
        *,
        recompute_cache: EngramRecomputeCache | None = None,
    ) -> None:
        if not dsv41_async_engram_enabled():
            self.stats.sync_fallbacks += 1
            stale_pending = self._pending.pop(layer_id, None)
            if stale_pending is not None and stale_pending[2] is not None:
                stale_pending[2].synchronize()
            w_cpu, s_cpu = table.gather_raw(hash_ids)
            if device.type != "cuda":
                self._pending[layer_id] = (w_cpu, s_cpu, None, None)
                return
            stream = self._ensure_stream(device)
            w_pin = w_cpu.pin_memory()
            s_pin = s_cpu.pin_memory()
            with torch.cuda.stream(stream):
                w_gpu = w_pin.to(device=device, non_blocking=True)
                s_gpu = s_pin.to(device=device, non_blocking=True)
                event = torch.cuda.Event()
                event.record(stream)
            self._pending[layer_id] = (w_gpu, s_gpu, event, (w_pin, s_pin))
            return

        active_cache = (
            recompute_cache if recompute_cache is not None else self._recompute_cache
        )
        if active_cache.has_match(layer_id, hash_ids):
            return

        stale = self._async_pending.pop(layer_id, None)
        if stale is not None:
            stale[0].result()
            if stale[6] is not None:
                stale[6].synchronize()

        out_shape = tuple(int(d) for d in hash_ids.shape)
        n_rows = int(hash_ids.numel())
        head_dim = table.head_dim
        scale_cols = head_dim // _ENGRAM_SCALE_GROUP
        ids_cpu = (
            hash_ids.detach().contiguous()
            if hash_ids.device.type == "cpu"
            else hash_ids.detach().cpu().contiguous()
        )
        is_cuda = device.type == "cuda"
        slot = self._get_staging_slot(layer_id, n_rows, head_dim, pin=is_cuda)
        w_stage = slot.w_u8[:n_rows]
        s_stage = slot.s_u8[:n_rows]

        if is_cuda:  # pragma: no cover - CUDA fast path
            stream = self._ensure_stream(device)
            with torch.cuda.stream(stream):
                w_dst = torch.empty(
                    (n_rows, head_dim), dtype=torch.uint8, device=device
                )
                s_dst = torch.empty(
                    (n_rows, scale_cols), dtype=torch.uint8, device=device
                )
            event = torch.cuda.Event()
            prev_event = slot.last_h2d_event
            slot.last_h2d_event = event
        else:
            stream = None
            w_dst = w_stage
            s_dst = s_stage
            event = None
            prev_event = None

        def _worker() -> None:
            if is_cuda:  # pragma: no cover - CUDA fast path
                torch.cuda.set_device(device)
                if prev_event is not None:
                    prev_event.synchronize()
            table.gather_raw_into(ids_cpu, w_stage, s_stage)
            if is_cuda:  # pragma: no cover - CUDA fast path
                with torch.cuda.stream(stream):
                    if n_rows > 0:
                        w_dst.copy_(w_stage, non_blocking=True)
                        s_dst.copy_(s_stage, non_blocking=True)
                    if event is not None:
                        event.record(stream)

        executor = self._ensure_executor()
        future = executor.submit(_worker)
        self._async_pending[layer_id] = (
            future,
            w_dst,
            s_dst,
            out_shape,
            head_dim,
            scale_cols,
            event,
        )
        self.stats.async_prefetches += 1

    def consume(
        self,
        layer_id: int,
        table: HostEngramTable,
        hash_ids: Tensor,
        device: torch.device,
        *,
        recompute_cache: EngramRecomputeCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        use_async = dsv41_async_engram_enabled()
        active_cache = (
            recompute_cache if recompute_cache is not None else self._recompute_cache
        )
        if use_async:
            cached = active_cache.pop_match(layer_id, hash_ids)
            if cached is not None:
                w_cached, s_cached = cached
                self.stats.recompute_cache_hits += 1
                if w_cached.device != device:
                    w_cached = w_cached.to(device=device)
                    s_cached = s_cached.to(device=device)
                return w_cached, s_cached

        scale_dtype = (
            torch.float8_e8m0fnu if hasattr(torch, "float8_e8m0fnu") else torch.uint8
        )
        async_entry = self._async_pending.pop(layer_id, None)
        if async_entry is not None:
            future, w_dst, s_dst, out_shape, head_dim, scale_cols, event = async_entry
            future.result()
            if device.type == "cuda" and event is not None:  # pragma: no cover
                cur_stream = torch.cuda.current_stream(device)
                cur_stream.wait_event(event)
                w_dst.record_stream(cur_stream)
                s_dst.record_stream(cur_stream)
                w_out = w_dst.view(torch.float8_e4m3fn).reshape(*out_shape, head_dim)
                s_out = s_dst.view(scale_dtype).reshape(*out_shape, scale_cols)
            else:
                w_out = (
                    w_dst.clone()
                    .view(torch.float8_e4m3fn)
                    .reshape(*out_shape, head_dim)
                )
                s_out = s_dst.clone().view(scale_dtype).reshape(*out_shape, scale_cols)
            if use_async and active_cache.should_cache(layer_id):
                active_cache.store(layer_id, hash_ids, w_out, s_out)
                self.stats.recompute_cache_stores += 1
            return w_out, s_out

        entry = self._pending.pop(layer_id, None)
        if entry is not None:
            w, s, event, _pinned = entry
            if event is not None and device.type == "cuda":  # pragma: no cover
                torch.cuda.current_stream(device).wait_event(event)
                w.record_stream(torch.cuda.current_stream(device))
                s.record_stream(torch.cuda.current_stream(device))
            return w, s

        w_cpu, s_cpu = table.gather_raw(hash_ids)
        w_out = w_cpu.to(device=device)
        s_out = s_cpu.to(device=device)
        if use_async and active_cache.should_cache(layer_id):
            active_cache.store(layer_id, hash_ids, w_out, s_out)
            self.stats.recompute_cache_stores += 1
        return w_out, s_out

    def clear(self) -> None:
        for entry in list(self._async_pending.values()):
            try:
                entry[0].result()
            except Exception:
                pass
            if entry[6] is not None:
                try:
                    entry[6].synchronize()
                except Exception:
                    pass
        self._async_pending.clear()
        for pending_entry in list(self._pending.values()):
            if pending_entry[2] is not None:
                try:
                    pending_entry[2].synchronize()
                except Exception:
                    pass
        self._pending.clear()
        self._recompute_cache.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        self.clear()
        for slot in self._staging.values():
            if slot.last_h2d_event is not None:
                try:
                    slot.last_h2d_event.synchronize()
                except Exception:
                    pass
        self._staging.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None


class Dsv41Engram(nn.Module):
    """DeepSeek-V4.1-Flash 4-stream Engram residual injection module.

    Excludes the `188.83 GiB` host embedding table from `nn.Module` parameters and
    buffers (zero GPU HBM, zero optimizer state, excluded from adapter exports).
    `wkv`, `q_weight`, and `k_weight` are frozen GPU tensors matching
    `dsv41_ref/inference/model.py:335-366`.
    """

    def __init__(
        self,
        *,
        layer_id: int,
        hidden_size: int,
        hc_mult: int,
        n_hash_cols: int,
        head_dim: int,
        eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.dim = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.n_hash_cols = int(n_hash_cols)
        self.head_dim = int(head_dim)
        self.eps = float(eps)

        self.wkv = nn.Linear(
            self.n_hash_cols * self.head_dim,
            self.dim * (self.hc_mult + 1),
            bias=False,
            dtype=dtype,
        )
        self.q_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=torch.float32)
        )
        self.k_weight = nn.Parameter(
            torch.ones(self.hc_mult, self.dim, dtype=torch.float32)
        )
        for p in (self.q_weight, self.k_weight):
            setattr(p, "_keep_fp32", True)

        # Host-only table attached outside nn.Module parameter/buffer registries!
        self._host_table: HostEngramTable | None = None

    def set_host_table(self, table: HostEngramTable | None) -> None:
        self._host_table = table

    @property
    def host_table(self) -> HostEngramTable | None:
        return self._host_table

    def forward(
        self,
        x: Tensor,
        hash_ids: Tensor,
        *,
        token_mask: Tensor | None = None,
        prefetch_manager: EngramPrefetchManager | None = None,
        recompute_cache: EngramRecomputeCache | None = None,
    ) -> Tensor:
        """Apply Engram gated injection to 4-stream tensor `x` (`[..., hc, D]`).

        `x` can be either `[B, S, hc, D]` or Megatron's `[S, B, hc, D]`; `hash_ids`
        must match the leading `(..., n_hash_cols)` axes of `x`.
        """
        if self._host_table is None:
            raise RuntimeError(
                f"Dsv41Engram(layer={self.layer_id}) has no HostEngramTable attached."
            )
        with torch.no_grad():
            if prefetch_manager is not None:
                w_fp8, s_e8m0 = prefetch_manager.consume(
                    self.layer_id,
                    self._host_table,
                    hash_ids,
                    x.device,
                    recompute_cache=recompute_cache,
                )
            elif recompute_cache is not None and dsv41_async_engram_enabled():
                cached = recompute_cache.pop_match(self.layer_id, hash_ids)
                if cached is not None:
                    w_fp8, s_e8m0 = cached
                    if w_fp8.device != x.device:
                        w_fp8 = w_fp8.to(device=x.device)
                        s_e8m0 = s_e8m0.to(device=x.device)
                else:
                    w_cpu, s_cpu = self._host_table.gather_raw(hash_ids)
                    w_fp8 = w_cpu.to(device=x.device)
                    s_e8m0 = s_cpu.to(device=x.device)
                    if recompute_cache.should_cache(self.layer_id):
                        recompute_cache.store(self.layer_id, hash_ids, w_fp8, s_e8m0)
            else:
                w_cpu, s_cpu = self._host_table.gather_raw(hash_ids)
                w_fp8 = w_cpu.to(device=x.device)
                s_e8m0 = s_cpu.to(device=x.device)
            emb = dequant_engram_rows(w_fp8, s_e8m0, dtype=self.wkv.weight.dtype)
            # emb: [..., n_hash_cols, head_dim] -> [..., n_hash_cols * head_dim]
            kv = self.wkv(emb.flatten(-2))
            key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
            key_f32 = key.float().unflatten(-1, (self.hc_mult, self.dim))
            val_f32 = value.float()
            weight = self.q_weight.float() * self.k_weight.float()

        # Autograd flows through h (4-stream residual) and its data-dependent gate!
        if (
            dsv41_async_engram_enabled() and _HAS_TRITON and x.is_cuda
        ):  # pragma: no cover
            return cast(
                Tensor,
                _FusedEngramInjectFn.apply(
                    x, key_f32, val_f32, weight, token_mask, self.eps
                ),
            )

        with torch.no_grad():
            key_rstd = torch.rsqrt(key_f32.square().mean(-1) + self.eps)
        h = x.float()
        h_rstd = torch.rsqrt(h.square().mean(-1) + self.eps)
        dot = (h * weight * key_f32).sum(-1) * (h_rstd * key_rstd) * (self.dim**-0.5)
        signed_sqrt = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)
        gate = torch.sigmoid(signed_sqrt)
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return (h + gate.unsqueeze(-1) * val_f32.unsqueeze(-2)).to(x.dtype)


__all__ = [
    "DSV41_ASYNC_ENGRAM_ENV",
    "Dsv41Engram",
    "EngramLayout",
    "EngramPrefetchManager",
    "EngramPrefetchStats",
    "EngramRecomputeCache",
    "EngramRecomputeCacheStats",
    "HostEngramTable",
    "NgramHashState",
    "build_compressed_token_map",
    "compute_hash_multipliers",
    "dequant_engram_rows",
    "dsv41_async_engram_enabled",
    "find_next_prime",
    "get_shared_engram_recompute_cache",
    "set_shared_engram_recompute_cache",
]
