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

import math
import os
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.dsv41.mxfp4_experts import _get_e2m1_lut

DSV41_FAKE_QUANT_ENV = "ART_DSV41_FAKE_QUANT"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def dsv41_fake_quant_enabled(override: bool | None = None) -> bool:
    if override is not None:
        return bool(override)
    return os.environ.get(DSV41_FAKE_QUANT_ENV, "0").strip().lower() in _TRUTHY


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


def apply_dsv41_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    inverse: bool = False,
) -> Tensor:
    """Apply interleaved complex RoPE (or its inverse) to `x[..., rope_dim]`.

    Algebraically identical to `dsv41_ref/inference/model.py:274-285` using real FP32
    arithmetic so autograd and `torch.compile` stay complex-free.
    `cos` / `sin` broadcast over head axes (shape `[B, S, rope_dim//2]` or
    `[B, S, 1, rope_dim//2]`).
    """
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


def select_candidate_blocks(
    index_score: Tensor,
    compress_lens: Tensor | None,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    *,
    visible_mask: Tensor | None = None,
    logical_comp_pos: Tensor | None = None,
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
        logical_block = (logical_comp_pos.to(index_score.device) // block_size).to(
            torch.long
        )
        num_blocks = int(logical_block.max().item()) + 1
        idx_exp = logical_block.unsqueeze(1).expand(B, S, width)
        block_scores = torch.full(
            (B, S, num_blocks),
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
        k = min(int(candidate_topk_blocks), num_blocks)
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
    num_blocks = int(block_scores.shape[-1])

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

    k = min(int(candidate_topk_blocks), num_blocks)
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
        logical_block = (logical_comp_pos.to(index_score.device) // block_size).to(
            torch.long
        )
        num_blocks = int(logical_block.max().item()) + 1
        idx_exp = logical_block.unsqueeze(1).expand(B, S, width)
        block_scores = torch.full(
            (B, S, num_blocks),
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
        num_blocks = int(block_scores.shape[-1])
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

    k = min(int(candidate_topk_blocks), num_blocks)
    top_vals, top_idx = block_scores.topk(k, dim=-1)
    valid = top_vals > float("-inf")
    # Sort selected block ids ascending so downstream key ordering and tie-breaking
    # match dense `select_candidate_blocks` bit-for-bit!
    sentinel = num_blocks + 1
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
        k_nope = k[..., : -self.rope_dim]
        k_pe = apply_dsv41_rope(k[..., -self.rope_dim :], comp_cos, comp_sin)
        k = torch.cat((k_nope, k_pe), dim=-1)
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
        q_nope = q[..., : -self.rope_dim]
        q_pe = apply_dsv41_rope(q[..., -self.rope_dim :], q_cos, q_sin)
        q = torch.cat((q_nope, q_pe), dim=-1)
        if dsv41_fake_quant_enabled(fake_quant):
            q = ste_fp4_act_quant(q, block_size=32, scale_fmt="ue8m0")

        weights = self.weights_proj(x).float() * self.softmax_scale  # [B, S, H_idx]
        qf = q.float()
        kf = index_k.float()
        k_sel = min(self.index_topk, S_c)
        sentinel = S_c + 1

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
                top_keys = cand_keys.gather(-1, top_local).to(torch.long)
                valid = top_vals > float("-inf")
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
            logical_block = (
                logical_comp_pos.to(x.device) // self.candidate_block_size
            ).to(torch.long)
            num_blocks = int(logical_block.max().item()) + 1
        else:
            num_blocks = (
                S_c + self.candidate_block_size - 1
            ) // self.candidate_block_size

        candidates_out: Tensor | None = None
        if self.produces_candidates:
            k_blocks = min(self.candidate_topk_blocks, num_blocks)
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
                )

            if self.uses_candidates and candidates_in is not None:
                if candidates_in.dtype == torch.bool:
                    cand_mask_c = candidates_in[:, s0:s1, :]
                else:
                    blk_c = candidates_in[:, s0:s1, :]
                    # Route invalid `-1` entries to a throwaway sentinel column so they
                    # can never overwrite valid block `0` during scatter_.
                    sel_blk_c = torch.zeros(
                        (B, qc, num_blocks + 1), dtype=torch.bool, device=x.device
                    )
                    safe_blk = torch.where(
                        blk_c >= 0,
                        blk_c.to(torch.long),
                        torch.full_like(blk_c, num_blocks, dtype=torch.long),
                    )
                    sel_blk_c.scatter_(-1, safe_blk, True)
                    sel_blk_c = sel_blk_c[..., :num_blocks]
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
            sort_key = torch.where(valid, top_idx, torch.full_like(top_idx, sentinel))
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
    "Dsv41Indexer",
    "apply_dsv41_rope",
    "compute_dsv41_inv_freqs",
    "compute_dsv41_rope_cos_sin",
    "dsv41_fake_quant_enabled",
    "select_candidate_blocks",
    "ste_fp4_act_quant",
    "ste_fp8_ue8m0_act_quant",
]
