"""CED + CSA2 Attention, Compressor, Prefix-Tree `(1, 2)` Layouts, and CP Primitives.

Faithfully matches `dsv41_ref/inference/model.py:368-793`:
  - NO per-head Q RMSNorm after `wq_b`, NO compressor `ape`, NO Hadamard rotation.
  - Ratio > 1 (`2, 8, 14`): FP32 `compressor.wkv` + `wgate` softmax over 2-token group
    -> cast back to BF16 -> `compressor.norm`.
  - Ratio == 1 (`20`): BF16 `norm(wkv(x))` (no `wgate`).
  - Pre-RoPE latent feeds `indexer.compute_index_k` FIRST; RoPE is applied to
    `compress_kv[..., -64:]` at group start positions `j * ratio` (or `comp_start_pos`
    for prefix-tree packed layouts).
  - Sparse attention calls `sparse_attn_tilelang` on CUDA BF16 (`block_I=64`,
    `topk = 128 + 512 = 640`, `640 % 64 == 0` -> zero padding!) and falls back to
    exact FP32 `_sparse_attn_torch` on CPU / FP32.
  - Inverse RoPE applied to `o[..., -64:]` after sparse attention, followed by grouped
    `wo_a` (`8` groups of `8` heads -> `8 * 1024`) and `wo_b` (`8192 -> 5120`).
  - Context Parallelism (`CP=4/8`):
      * SWA-128: exchange 128-token left halo of post-RoPE `kv_window` from CP rank
        `r - 1` (with reverse halo gradient addition in backward).
      * CSA2 `compress_kv` & `index_k`: all-gather ONLY at the 4 KV-source layers
        `[2, 8, 14, 20]` with `reduce_scatter` of `d(compress_kv)` in backward.
      * `sparse_attn_tilelang` and indexer scoring remain 100% local per CP rank.
  - Prefix-Tree / Varlen Packing: ratio `(1, 2)` layouts with strict zero
    cross-sequence leakage across SWA-128, ratio-2 pairs, indexer visibility, and
    candidate blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import Tensor, nn
import torch.distributed as dist
import torch.nn.functional as F

from art.megatron.dsv41.engram import EngramPrefetchManager
from art.megatron.dsv41.indexer import (
    Dsv41Indexer,
    apply_dsv41_rope,
    compute_dsv41_inv_freqs,
    compute_dsv41_rope_cos_sin,
    dsv41_fake_quant_enabled,
    ste_fp4_act_quant,
    ste_fp8_ue8m0_act_quant,
)
from art.megatron.dsv41.spec import Dsv41Config


def _rms_norm_fp32(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    dtype = x.dtype
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight * (xf * rstd)).to(dtype)


def _sparse_attn_reference(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
) -> Tensor:
    """Exact FP32 sparse MQA reference matching TileLang and `dsv41_ref`."""
    B, S, H, D = q.shape
    if kv.shape[1] == 0:
        return torch.zeros_like(q)
    safe_idxs = topk_idxs.clamp_min(0).to(torch.long)
    # Gather [B, S, K, D] from kv [B, S_kv, D].
    flat_idx = safe_idxs.reshape(B, -1)
    gathered = torch.gather(
        kv,
        1,
        flat_idx.unsqueeze(-1).expand(-1, -1, D),
    ).reshape(B, S, topk_idxs.shape[-1], D)
    scores = torch.einsum("bshd,bskd->bshk", q.float(), gathered.float()) * float(
        sm_scale
    )
    scores = scores.masked_fill((topk_idxs < 0).unsqueeze(2), float("-inf"))
    sinks = attn_sink.float().view(1, 1, H, 1).expand(B, S, H, 1)
    probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
    attn_probs = probs[..., :-1]
    out = torch.einsum("bshk,bskd->bshd", attn_probs, gathered.float())
    return out.to(q.dtype)


_TILELANG_SPARSE_MQA_SMEM_BYTES = 196608
_CHUNKED_SPARSE_MQA_Q_CHUNK = 256


def _tilelang_sparse_mqa_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        props = torch.cuda.get_device_properties(device)
        optin = int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                getattr(props, "shared_memory_per_block", 0),
            )
        )
        return optin >= _TILELANG_SPARSE_MQA_SMEM_BYTES
    except Exception:
        return False


class _ChunkedSparseMqaFn(torch.autograd.Function):
    """Memory-bounded cuBLAS Flash-Sparse-MQA (`O(Q_chunk * K * D)` peak memory).

    Matches `_sparse_attn_reference` and TileLang sparse MQA with exact FP32
    softmax + `attn_sink` in both forward and backward, while keeping peak
    intermediate memory `< 256 MiB` even at `S = 262,144` on SM120 GPUs where
    TileLang's 192 KiB SMEM kernel cannot launch.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: Tensor,
        kv: Tensor,
        attn_sink: Tensor,
        topk_idxs: Tensor,
        sm_scale: float,
        q_chunk: int = _CHUNKED_SPARSE_MQA_Q_CHUNK,
    ) -> Tensor:
        B, S, H, D = q.shape
        K = int(topk_idxs.shape[-1])
        out = torch.empty_like(q)
        compute_dtype = q.dtype
        kv_compute = kv.to(compute_dtype)
        sinks_h = attn_sink.float().view(1, 1, H, 1)
        scale = float(sm_scale)

        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            qc = s1 - s0
            idx_c = topk_idxs[:, s0:s1, :]
            valid_c = idx_c >= 0
            safe_c = idx_c.clamp_min(0).to(torch.long)
            gathered = torch.gather(
                kv_compute,
                1,
                safe_c.reshape(B, -1).unsqueeze(-1).expand(-1, -1, D),
            ).reshape(B * qc, K, D)
            q_c = q[:, s0:s1].reshape(B * qc, H, D)
            scores = torch.bmm(q_c, gathered.transpose(1, 2)).float() * scale
            scores = scores.view(B, qc, H, K).masked_fill(
                ~valid_c.unsqueeze(2), float("-inf")
            )
            sinks = sinks_h.expand(B, qc, H, 1)
            probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
            attn_probs = probs[..., :-1].to(compute_dtype).reshape(B * qc, H, K)
            out_c = torch.bmm(attn_probs, gathered).reshape(B, qc, H, D)
            out[:, s0:s1] = out_c.to(q.dtype)

        ctx.save_for_backward(q, kv, attn_sink, topk_idxs)
        ctx.sm_scale = scale
        ctx.q_chunk = int(q_chunk)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out = grad_outputs[0]
        q, kv, attn_sink, topk_idxs = ctx.saved_tensors
        scale = float(ctx.sm_scale)
        q_chunk = int(ctx.q_chunk)

        B, S, H, D = q.shape
        S_kv = int(kv.shape[1])
        K = int(topk_idxs.shape[-1])
        compute_dtype = q.dtype
        kv_compute = kv.to(compute_dtype)
        sinks_h = attn_sink.float().view(1, 1, H, 1)

        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dkv_fp32 = (
            torch.zeros((B * S_kv, D), dtype=torch.float32, device=kv.device)
            if ctx.needs_input_grad[1]
            else None
        )
        d_sink = (
            torch.zeros(H, dtype=torch.float32, device=attn_sink.device)
            if ctx.needs_input_grad[2]
            else None
        )
        batch_offsets = (
            torch.arange(B, device=kv.device, dtype=torch.long).view(B, 1, 1) * S_kv
        )

        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            qc = s1 - s0
            idx_c = topk_idxs[:, s0:s1, :]
            valid_c = idx_c >= 0
            safe_c = idx_c.clamp_min(0).to(torch.long)
            gathered = torch.gather(
                kv_compute,
                1,
                safe_c.reshape(B, -1).unsqueeze(-1).expand(-1, -1, D),
            ).reshape(B * qc, K, D)
            q_c = q[:, s0:s1].reshape(B * qc, H, D)
            do_c = grad_out[:, s0:s1].to(compute_dtype).reshape(B * qc, H, D)

            scores = torch.bmm(q_c, gathered.transpose(1, 2)).float() * scale
            scores = scores.view(B, qc, H, K).masked_fill(
                ~valid_c.unsqueeze(2), float("-inf")
            )
            sinks = sinks_h.expand(B, qc, H, 1)
            probs = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1)
            attn_probs_f = probs[..., :-1]
            sink_prob_f = probs[..., -1]

            d_probs = (
                torch.bmm(do_c, gathered.transpose(1, 2)).float().view(B, qc, H, K)
            )
            dot = (attn_probs_f * d_probs).sum(dim=-1, keepdim=True)
            d_scores = (attn_probs_f * (d_probs - dot) * scale).to(compute_dtype)
            d_scores_flat = d_scores.reshape(B * qc, H, K)

            if d_sink is not None:
                d_sink.add_(-(sink_prob_f * dot.squeeze(-1)).sum(dim=(0, 1)))
            if dq is not None:
                dq[:, s0:s1] = (
                    torch.bmm(d_scores_flat, gathered).reshape(B, qc, H, D).to(q.dtype)
                )
            if dkv_fp32 is not None:
                attn_probs_c = attn_probs_f.to(compute_dtype).reshape(B * qc, H, K)
                d_kv_c = (
                    torch.bmm(attn_probs_c.transpose(1, 2), do_c).float()
                    + torch.bmm(d_scores_flat.transpose(1, 2), q_c).float()
                )
                d_kv_c = d_kv_c.view(B, qc, K, D) * valid_c.unsqueeze(-1).float()
                flat_kv_idx = (safe_c + batch_offsets).reshape(-1)
                dkv_fp32.index_add_(0, flat_kv_idx, d_kv_c.reshape(-1, D))

        dkv = dkv_fp32.view(B, S_kv, D).to(kv.dtype) if dkv_fp32 is not None else None
        d_sink_out = d_sink.to(attn_sink.dtype) if d_sink is not None else None
        return dq, dkv, d_sink_out, None, None, None


def sparse_mqa_attention(
    q: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    sm_scale: float,
) -> Tensor:
    """Dispatch TileLang sparse MQA on SM90/SM100 CUDA BF16, chunked Flash-MQA on CUDA otherwise."""
    if kv.shape[1] == 0:
        return torch.zeros_like(q)
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and _tilelang_sparse_mqa_supported(q.device)
    ):  # pragma: no cover
        try:
            from art.megatron.dsv4.kernel.tilelang_sparse_mla import (
                sparse_attn_tilelang,
            )

            return sparse_attn_tilelang(
                q,
                kv,
                attn_sink.float(),
                topk_idxs.to(torch.int32),
                sm_scale=sm_scale,
            ).to(q.dtype)
        except Exception:
            pass
    if q.is_cuda or int(q.shape[1]) > _CHUNKED_SPARSE_MQA_Q_CHUNK:
        out = _ChunkedSparseMqaFn.apply(
            q, kv, attn_sink, topk_idxs, float(sm_scale), _CHUNKED_SPARSE_MQA_Q_CHUNK
        )
        assert isinstance(out, Tensor)
        return out
    return _sparse_attn_reference(q, kv, attn_sink, topk_idxs, sm_scale)


@dataclass(frozen=True)
class Dsv41CompactVisibility:
    """O(S) packed/prefix-tree visibility representation (zero O(S^2) materialization)."""

    q_group_idx: Tensor  # [B, S_q] int64
    q_pos: Tensor  # [B, S_q] int64
    q_valid: Tensor  # [B, S_q] bool
    comp_group_idx: Tensor  # [B, S_c] int64
    comp_end_pos: Tensor  # [B, S_c] int64
    comp_valid: Tensor  # [B, S_c] bool
    group_visible: Tensor  # [B, G, G] bool

    def slice_mask(self, s0: int, s1: int, device: torch.device) -> Tensor:
        qg = self.q_group_idx[:, s0:s1].to(device)
        qp = self.q_pos[:, s0:s1].to(device)
        qv = self.q_valid[:, s0:s1].to(device)
        cg = self.comp_group_idx.to(device)
        ce = self.comp_end_pos.to(device)
        cv = self.comp_valid.to(device)
        gv = self.group_visible.to(device)
        B = int(qg.shape[0])
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        anc_ok = gv[b_idx, qg.unsqueeze(-1), cg.unsqueeze(1)]
        pos_ok = ce.unsqueeze(1) <= qp.unsqueeze(-1)
        return anc_ok & pos_ok & qv.unsqueeze(-1) & cv.unsqueeze(1)


@dataclass(frozen=True)
class Dsv41RatioLayout:
    """Prefix-tree / packed compression layout for a single compression ratio (`1` or `2`)."""

    ratio: int
    pair_indices: Tensor  # [B, S_c, ratio] int64 physical token indices
    comp_start_pos: Tensor  # [B, S_c] int64 logical start position for RoPE
    visible_mask: Tensor | None = None  # [B, S, S_c] bool (small S only)
    compact_visibility: Dsv41CompactVisibility | None = None


@dataclass(frozen=True)
class Dsv41PrefixTreeState:
    """Packed / prefix-tree metadata ensuring zero cross-sequence leakage."""

    position_ids: Tensor  # [B, S_q] int64 logical token positions (local when CP > 1)
    group_ids: Tensor  # [B, S_global] int64 segment ids
    parent_ids: Tensor  # [B, S_global] int64 parent segment ids (-1 for root)
    swa_indices: (
        Tensor  # [B, S_q, W] int32 exact SWA-128 physical key indices (-1 masked)
    )
    ratio_layouts: dict[int, Dsv41RatioLayout]
    is_single_causal_chain: bool = False
    local_valid_mask: Tensor | None = None  # [S_q] bool (True for non-padding rows)


def build_dsv41_cp_info_from_layout_index(
    *,
    token_layout_index: Any,
    cp_rank: int,
    cp_size: int,
    cp_group: Any,
    global_seq_len: int,
    local_seq_len: int,
    device: torch.device | None = None,
) -> Dsv41ContextParallelInfo:
    """Build exact general-layout CP metadata from ART's `TokenLayoutIndex`.

    Handles arbitrary contiguous, 2-slab zigzag, packed prefix-tree, padded,
    and uneven per-rank causal-ramp token counts (padding to `max_local_len`
    across ranks before `all_gather`).
    """
    ranges_by_rank = token_layout_index.ownership_ranges_by_rank
    max_rank_end = int(local_seq_len)
    max_global_end = int(global_seq_len)
    for rank in range(int(cp_size)):
        for g_start, g_end, l_start in ranges_by_rank[rank]:
            end_l = int(l_start) + max(0, int(g_end) - int(g_start))
            if end_l > max_rank_end:
                max_rank_end = end_l
            if int(g_end) > max_global_end:
                max_global_end = int(g_end)
    global_seq_len = max_global_end
    if getattr(token_layout_index, "token_counts_by_rank", None):
        max_rank_end = max(
            max_rank_end,
            max(int(c) for c in token_layout_index.token_counts_by_rank),
        )
    # Use a uniform `gather_seq_len` shared across ALL CP ranks for `all_gather`.
    # If `local_seq_len` exceeds `max_rank_end` due to per-rank padding, synchronize
    # via `all_reduce(MAX)` when `cp_group` is live.
    gather_seq_len = max_rank_end
    if cp_group is not None and int(cp_size) > 1 and dist.is_initialized():
        len_dev = device if device is not None else torch.device("cpu")
        t_len = torch.tensor([gather_seq_len], dtype=torch.long, device=len_dev)
        dist.all_reduce(t_len, op=dist.ReduceOp.MAX, group=cp_group)
        gather_seq_len = int(t_len.item())

    local_to_global_all = torch.full(
        (int(cp_size), gather_seq_len), -1, dtype=torch.long
    )
    global_to_gathered = torch.zeros(int(global_seq_len), dtype=torch.long)
    for rank in range(int(cp_size)):
        for g_start, g_end, l_start in ranges_by_rank[rank]:
            length = int(g_end) - int(g_start)
            if length <= 0:
                continue
            g_range = torch.arange(int(g_start), int(g_end), dtype=torch.long)
            l_range = torch.arange(
                int(l_start), int(l_start) + length, dtype=torch.long
            )
            local_to_global_all[rank, l_range] = g_range
            global_to_gathered[g_range] = rank * gather_seq_len + l_range
    my_l2g = local_to_global_all[int(cp_rank), : int(local_seq_len)].contiguous()
    my_valid = my_l2g >= 0
    dev = device if device is not None else torch.device("cpu")
    local_start = (
        int(my_l2g[0].item()) if int(local_seq_len) > 0 and bool(my_valid[0]) else 0
    )
    return Dsv41ContextParallelInfo(
        cp_rank=int(cp_rank),
        cp_size=int(cp_size),
        cp_group=cp_group,
        global_seq_len=int(global_seq_len),
        local_start=local_start,
        local_len=int(local_seq_len),
        gather_seq_len=int(gather_seq_len),
        local_to_global=my_l2g.to(dev),
        global_to_gathered=global_to_gathered.to(dev),
        local_valid_mask=my_valid.to(dev),
    )


def build_dsv41_prefix_tree_state(
    *,
    position_ids: Tensor,
    group_ids: Tensor,
    parent_ids: Tensor,
    sliding_window: int = 128,
    ratios: tuple[int, ...] = (1, 2),
    device: torch.device | None = None,
    cp_info: Dsv41ContextParallelInfo | None = None,
) -> Dsv41PrefixTreeState:
    """Build exact ratio `(1, 2)` compression layouts and SWA-128 window indices.

    Guarantees ZERO cross-sequence leakage for arbitrary packed sequences and
    prefix trees, and scales in O(S) memory/time up to 262K+ tokens on CP=1..8
    (both contiguous and 2-slab zigzag CP layouts).
    """
    dev = device if device is not None else position_ids.device
    pos = position_ids.detach().cpu().to(torch.long)
    grp = group_ids.detach().cpu().to(torch.long)
    par = parent_ids.detach().cpu().to(torch.long)
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    if grp.ndim == 1:
        grp = grp.unsqueeze(0)
    if par.ndim == 1:
        par = par.unsqueeze(0)
    B, S = pos.shape

    use_cp_map = (
        cp_info is not None
        and cp_info.cp_size > 1
        and cp_info.local_to_global is not None
    )
    if use_cp_map:
        assert cp_info is not None and cp_info.local_to_global is not None
        my_l2g_cpu = cp_info.local_to_global.detach().cpu().to(torch.long)
        my_valid_cpu = my_l2g_cpu >= 0
        S_q = int(my_l2g_cpu.shape[0])
    else:
        my_l2g_cpu = torch.arange(S, dtype=torch.long)
        my_valid_cpu = torch.ones(S, dtype=torch.bool)
        S_q = S

    # O(S) fast path for unbranched single causal sequence (e.g. 262K stress,
    # parity captures, single-rollout microbatches). Avoids any O(S^2) mask or
    # Python loop over S while preserving small-S CP=1 unit-test dense layouts.
    expected_pos = torch.arange(S, dtype=torch.long)
    is_root_par = (par < 0) | (par == grp)
    is_single_chain = bool(
        torch.all(pos == expected_pos.unsqueeze(0)).item()
        and torch.all(is_root_par).item()
        and torch.all(grp == grp[:, :1]).item()
        and bool((grp[:, :1] >= 0).all().item())
    )
    if is_single_chain and (use_cp_map or S > 2048):
        local_pos = my_l2g_cpu.clamp_min(0).unsqueeze(0).expand(B, -1).contiguous()
        deltas = torch.arange(sliding_window - 1, -1, -1, dtype=torch.long)
        cand = my_l2g_cpu.unsqueeze(-1) - deltas.unsqueeze(0)
        valid_w = (my_l2g_cpu.unsqueeze(-1) >= 0) & (cand >= 0)
        swa_local = (
            torch.where(valid_w, cand, torch.full_like(cand, -1))
            .to(torch.int32)
            .unsqueeze(0)
            .expand(B, -1, -1)
            .contiguous()
        )
        return Dsv41PrefixTreeState(
            position_ids=local_pos.to(dev),
            group_ids=grp.to(dev),
            parent_ids=par.to(dev),
            swa_indices=swa_local.to(dev),
            ratio_layouts={},
            is_single_causal_chain=True,
            local_valid_mask=my_valid_cpu.to(dev),
        )

    swa_all = torch.full((B, S_q, sliding_window), -1, dtype=torch.int32)
    per_ratio_pairs: dict[int, list[list[list[int]]]] = {r: [] for r in ratios}
    per_ratio_start: dict[int, list[list[int]]] = {r: [] for r in ratios}
    per_ratio_end: dict[int, list[list[int]]] = {r: [] for r in ratios}
    per_ratio_comp_gidx: dict[int, list[list[int]]] = {r: [] for r in ratios}
    per_ratio_vis: dict[int, list[Tensor | None]] = {r: [] for r in ratios}
    q_gidx_rows: list[list[int]] = []
    q_pos_rows: list[list[int]] = []
    q_valid_rows: list[list[bool]] = []
    group_vis_rows: list[Tensor] = []

    my_l2g_list = my_l2g_cpu.tolist()
    materialize_dense = (not use_cp_map) and (S * S <= 4_194_304)

    for b in range(B):
        pos_b = pos[b].tolist()
        grp_b = grp[b].tolist()
        par_b = par[b].tolist()

        # Map segment -> compact index 0..G-1, parent, and physical token indices.
        # ART's prefix-tree convention marks root segments with EITHER `parent_id < 0`
        # OR self-parent `parent_id == group_id` (e.g. `group_id=0, parent_id=0`),
        # and uses negative `group_id` (`-1`) for padding tokens.
        seg_parent: dict[int, int] = {}
        seg_tokens: dict[int, list[int]] = {}
        seg_to_idx: dict[int, int] = {}
        for t in range(S):
            g = int(grp_b[t])
            if g < 0:
                continue
            if g not in seg_parent:
                seg_to_idx[g] = len(seg_to_idx)
                raw_p = int(par_b[t])
                seg_parent[g] = -1 if (raw_p < 0 or raw_p == g) else raw_p
                seg_tokens[g] = []
            seg_tokens[g].append(t)

        G = max(len(seg_to_idx), 1)
        ancestors: dict[int, set[int]] = {}
        gv_b = torch.zeros((G, G), dtype=torch.bool)
        for g, g_idx in seg_to_idx.items():
            anc: set[int] = set()
            cur = g
            while cur >= 0 and cur not in anc:
                anc.add(cur)
                if cur in seg_to_idx:
                    gv_b[g_idx, seg_to_idx[cur]] = True
                cur = seg_parent.get(cur, -1)
            ancestors[g] = anc
        group_vis_rows.append(gv_b)

        # Build 1-step physical predecessor along prefix tree (strictly causal: prev < t).
        step1 = [-1] * S
        for t in range(S):
            g = int(grp_b[t])
            if g < 0:
                continue
            if t > 0 and grp_b[t] == grp_b[t - 1]:
                step1[t] = t - 1
            else:
                pg = seg_parent[g]
                if pg >= 0 and pg != g and pg in seg_tokens and seg_tokens[pg]:
                    cand_prev = seg_tokens[pg][-1]
                    if cand_prev < t:
                        step1[t] = cand_prev

        # Exact SWA-128 window indices [S_q, W] for THIS rank's local queries.
        q_gidx_b: list[int] = []
        q_pos_b: list[int] = []
        q_valid_b: list[bool] = []
        for q_row, g_t in enumerate(my_l2g_list):
            if g_t < 0 or int(grp_b[g_t]) < 0:
                q_gidx_b.append(0)
                q_pos_b.append(0)
                q_valid_b.append(False)
                continue
            q_gidx_b.append(seg_to_idx[int(grp_b[g_t])])
            q_pos_b.append(int(pos_b[g_t]))
            q_valid_b.append(True)
            chain: list[int] = []
            cur = g_t
            while cur >= 0 and len(chain) < sliding_window:
                chain.append(cur)
                cur = step1[cur]
            chain.reverse()
            start_col = sliding_window - len(chain)
            for offset_i, phys_k in enumerate(chain):
                swa_all[b, q_row, start_col + offset_i] = phys_k
        q_gidx_rows.append(q_gidx_b)
        q_pos_rows.append(q_pos_b)
        q_valid_rows.append(q_valid_b)

        # Build global compression pairs & compact visibility for each ratio.
        for r in ratios:
            pairs_b: list[list[int]] = []
            starts_b: list[int] = []
            ends_b: list[int] = []
            comp_gidx_b: list[int] = []
            comp_grps_b: list[int] = []

            if r == 1:
                for t in range(S):
                    g = int(grp_b[t])
                    if g < 0:
                        continue
                    pairs_b.append([t])
                    starts_b.append(int(pos_b[t]))
                    ends_b.append(int(pos_b[t]))
                    comp_grps_b.append(g)
                    comp_gidx_b.append(seg_to_idx[g])
            elif r == 2:
                for t in range(S):
                    g = int(grp_b[t])
                    if g < 0:
                        continue
                    p_t = int(pos_b[t])
                    if p_t % 2 == 1:
                        prev_t = step1[t]
                        if prev_t >= 0 and int(pos_b[prev_t]) == p_t - 1:
                            pairs_b.append([prev_t, t])
                            starts_b.append(p_t - 1)
                            ends_b.append(p_t)
                            comp_grps_b.append(g)
                            comp_gidx_b.append(seg_to_idx[g])
            else:
                raise ValueError(f"Unsupported compression ratio {r}; expected 1 or 2")

            S_c = len(pairs_b)
            vis_b: Tensor | None = None
            if materialize_dense:
                vis_b = torch.zeros((S_q, S_c), dtype=torch.bool)
                for q_row, g_t in enumerate(my_l2g_list):
                    if g_t < 0 or int(grp_b[g_t]) < 0:
                        continue
                    q_anc = ancestors[int(grp_b[g_t])]
                    q_pos = int(pos_b[g_t])
                    for c_idx in range(S_c):
                        if comp_grps_b[c_idx] in q_anc and ends_b[c_idx] <= q_pos:
                            vis_b[q_row, c_idx] = True

            per_ratio_pairs[r].append(pairs_b)
            per_ratio_start[r].append(starts_b)
            per_ratio_end[r].append(ends_b)
            per_ratio_comp_gidx[r].append(comp_gidx_b)
            per_ratio_vis[r].append(vis_b)

    max_G = max(int(gv.shape[0]) for gv in group_vis_rows)
    gv_t = torch.zeros((B, max_G, max_G), dtype=torch.bool)
    for b, gv_b in enumerate(group_vis_rows):
        g_b = int(gv_b.shape[0])
        gv_t[b, :g_b, :g_b] = gv_b
    q_gidx_t = torch.tensor(q_gidx_rows, dtype=torch.long)
    q_pos_t = torch.tensor(q_pos_rows, dtype=torch.long)
    q_valid_t = torch.tensor(q_valid_rows, dtype=torch.bool)

    ratio_layouts: dict[int, Dsv41RatioLayout] = {}
    for r in ratios:
        max_sc = max((len(p) for p in per_ratio_pairs[r]), default=0)
        pair_t = torch.zeros((B, max_sc, r), dtype=torch.long)
        start_t = torch.zeros((B, max_sc), dtype=torch.long)
        end_t = torch.zeros((B, max_sc), dtype=torch.long)
        cgidx_t = torch.zeros((B, max_sc), dtype=torch.long)
        cvalid_t = torch.zeros((B, max_sc), dtype=torch.bool)
        vis_t: Tensor | None = (
            torch.zeros((B, S_q, max_sc), dtype=torch.bool)
            if materialize_dense
            else None
        )
        for b in range(B):
            sc = len(per_ratio_pairs[r][b])
            if sc > 0:
                pair_t[b, :sc] = torch.tensor(per_ratio_pairs[r][b], dtype=torch.long)
                start_t[b, :sc] = torch.tensor(per_ratio_start[r][b], dtype=torch.long)
                end_t[b, :sc] = torch.tensor(per_ratio_end[r][b], dtype=torch.long)
                cgidx_t[b, :sc] = torch.tensor(
                    per_ratio_comp_gidx[r][b], dtype=torch.long
                )
                cvalid_t[b, :sc] = True
                if vis_t is not None and per_ratio_vis[r][b] is not None:
                    vis_t[b, :, :sc] = per_ratio_vis[r][b]
        compact_vis = Dsv41CompactVisibility(
            q_group_idx=q_gidx_t.to(dev),
            q_pos=q_pos_t.to(dev),
            q_valid=q_valid_t.to(dev),
            comp_group_idx=cgidx_t.to(dev),
            comp_end_pos=end_t.to(dev),
            comp_valid=cvalid_t.to(dev),
            group_visible=gv_t.to(dev),
        )
        ratio_layouts[r] = Dsv41RatioLayout(
            ratio=r,
            pair_indices=pair_t.to(dev),
            comp_start_pos=start_t.to(dev),
            visible_mask=None if vis_t is None else vis_t.to(dev),
            compact_visibility=compact_vis,
        )

    return Dsv41PrefixTreeState(
        position_ids=q_pos_t.to(dev),
        group_ids=grp.to(dev),
        parent_ids=par.to(dev),
        swa_indices=swa_all.to(dev),
        ratio_layouts=ratio_layouts,
        is_single_causal_chain=False,
        local_valid_mask=my_valid_cpu.to(dev),
    )


@dataclass
class Dsv41ContextParallelInfo:
    """Context Parallelism metadata (contiguous or general TokenLayoutIndex)."""

    cp_rank: int = 0
    cp_size: int = 1
    cp_group: Any = None
    global_seq_len: int = 0
    local_start: int = 0
    local_len: int = 0
    gather_seq_len: int = 0
    local_to_global: Tensor | None = None  # [S_local] int64 (-1 for padding)
    global_to_gathered: Tensor | None = None  # [S_global] int64
    local_valid_mask: Tensor | None = None  # [S_local] bool


@dataclass
class Dsv41SharedContext:
    """Per-forward detached non-differentiable context shared across layers.

    IMPORTANT: Differentiable cross-layer tensors (`hidden_states`, `pre_mix`,
    `compress_kv`) are NEVER stored here: they are carried explicitly through
    checkpointed `TransformerLayer` boundaries so `full/uniform/1` recompute
    preserves exact gradients back into Layers `0..19`!

    This context holds ONLY non-differentiable / frozen metadata:
      - `index_k`: detached `[B, S_c, 128]` produced at KV-source layers `[2, 8, 14, 20]`
      - `candidates`: bool `[B, S_local, S_c]` produced at layer 20, shared with `24, 28, 32, 36`
      - `topk_idxs_by_layer`: cached int32 `[B, S_local, 512]` per index-source layer
      - `engram_hashes`: pre-computed `{layer_id: LongTensor[B, S_local, 24]}`
      - `engram_mask`: optional Stage 2 VL bool `[B, S_local]` mask
      - `prefix_tree`: optional `Dsv41PrefixTreeState` for packed varlen / prefix-tree runs
      - `cp_info`: optional `Dsv41ContextParallelInfo` for `CP > 1`
      - `prefetch_manager`: optional `EngramPrefetchManager` for async 1-layer-ahead prefetch
    """

    index_k_by_source: dict[int, Tensor] = field(default_factory=dict)
    candidates: Tensor | None = None
    topk_idxs_by_source: dict[int, Tensor] = field(default_factory=dict)
    engram_hashes: dict[int, Tensor] = field(default_factory=dict)
    engram_mask: Tensor | None = None
    prefix_tree: Dsv41PrefixTreeState | None = None
    cp_info: Dsv41ContextParallelInfo | None = None
    prefetch_manager: EngramPrefetchManager | None = None
    fake_quant: bool | None = None
    # RoPE inv_freq caches keyed by (ratio > 0, device).
    _inv_freq_cache: dict[tuple[bool, torch.device], Tensor] = field(
        default_factory=dict
    )


class _SwaHaloExchangeFn(torch.autograd.Function):
    """Exchange `W` left-halo post-RoPE `kv_window` tokens across contiguous CP ranks.

    Forward:
      - Rank `r < cp_size - 1` sends `kv[:, -W:, :]` to rank `r + 1`.
      - Rank `r > 0` receives `halo [B, W, D]` from rank `r - 1` and prepends it.
    Backward:
      - Rank `r > 0` sends `grad_halo` back to rank `r - 1`.
      - Rank `r < cp_size - 1` receives `grad_from_next` and adds it to `grad[:, -W:, :]`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        kv_local: Tensor,
        halo_len: int,
        cp_rank: int,
        cp_size: int,
        cp_group: Any,
    ) -> Tensor:
        B, S_local, D = kv_local.shape
        W = min(int(halo_len), S_local)
        ctx.halo_len = W
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        if cp_size <= 1 or cp_group is None or W == 0:
            ctx.has_halo = False
            return kv_local

        ops: list[Any] = []
        send_buf: Tensor | None = None
        recv_buf: Tensor | None = None
        if cp_rank < cp_size - 1:
            send_buf = kv_local[:, -W:, :].contiguous()
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_buf,
                    dist.get_global_rank(cp_group, cp_rank + 1),
                    group=cp_group,
                )
            )
        if cp_rank > 0:
            recv_buf = torch.empty(
                (B, W, D), dtype=kv_local.dtype, device=kv_local.device
            )
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_buf,
                    dist.get_global_rank(cp_group, cp_rank - 1),
                    group=cp_group,
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        if recv_buf is not None:
            ctx.has_halo = True
            return torch.cat((recv_buf, kv_local), dim=1)
        ctx.has_halo = False
        return kv_local

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_cat = grad_outputs[0]
        W = ctx.halo_len
        cp_rank = ctx.cp_rank
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        if cp_size <= 1 or cp_group is None or W == 0:
            return grad_cat, None, None, None, None

        if ctx.has_halo:
            grad_halo = grad_cat[:, :W, :].contiguous()
            grad_local = grad_cat[:, W:, :].clone()
        else:
            grad_halo = None
            grad_local = grad_cat.clone()

        ops: list[Any] = []
        recv_grad: Tensor | None = None
        if cp_rank > 0 and grad_halo is not None:
            ops.append(
                dist.P2POp(
                    dist.isend,
                    grad_halo,
                    dist.get_global_rank(cp_group, cp_rank - 1),
                    group=cp_group,
                )
            )
        if cp_rank < cp_size - 1:
            recv_grad = torch.empty_like(grad_local[:, -W:, :])
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_grad,
                    dist.get_global_rank(cp_group, cp_rank + 1),
                    group=cp_group,
                )
            )
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        if recv_grad is not None:
            grad_local[:, -W:, :].add_(recv_grad)
        return grad_local, None, None, None, None


class _CompressKvAllGatherFn(torch.autograd.Function):
    """All-gather `compress_kv` at the 4 KV-source layers; `reduce_scatter` in backward."""

    @staticmethod
    def forward(
        ctx: Any,
        local_kv: Tensor,
        cp_rank: int,
        cp_size: int,
        cp_group: Any,
    ) -> Tensor:
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        if cp_size <= 1 or cp_group is None:
            return local_kv
        chunks = [torch.empty_like(local_kv) for _ in range(cp_size)]
        dist.all_gather(chunks, local_kv.contiguous(), group=cp_group)
        return torch.cat(chunks, dim=1)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_global = grad_outputs[0]
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        if cp_size <= 1 or cp_group is None:
            return grad_global, None, None, None
        chunks = [c.contiguous() for c in grad_global.chunk(cp_size, dim=1)]
        grad_local = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_local, chunks, op=dist.ReduceOp.SUM, group=cp_group)
        return grad_local, None, None, None


def exchange_swa_left_halo(
    kv_local: Tensor,
    *,
    sliding_window: int,
    cp_info: Dsv41ContextParallelInfo | None,
) -> tuple[Tensor, int]:
    """Return `(kv_with_halo, halo_len)` for SWA-128 on this CP rank."""
    if cp_info is None or cp_info.cp_size <= 1 or cp_info.cp_group is None:
        return kv_local, 0
    W = min(int(sliding_window), int(kv_local.shape[1]))
    kv_cat = cast(
        Tensor,
        _SwaHaloExchangeFn.apply(
            kv_local, W, cp_info.cp_rank, cp_info.cp_size, cp_info.cp_group
        ),
    )
    halo_len = W if cp_info.cp_rank > 0 else 0
    return kv_cat, halo_len


def all_gather_compress_kv(
    local_kv: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """All-gather `compress_kv` across CP ranks (with `reduce_scatter` in backward)."""
    if cp_info is None or cp_info.cp_size <= 1 or cp_info.cp_group is None:
        return local_kv
    return cast(
        Tensor,
        _CompressKvAllGatherFn.apply(
            local_kv, cp_info.cp_rank, cp_info.cp_size, cp_info.cp_group
        ),
    )


class _AllGatherToGlobalFn(torch.autograd.Function):
    """Differentiable general-CP all-gather + reorder to global token order `[B, S_global, ...]`."""

    @staticmethod
    def forward(
        ctx: Any,
        local_tensor: Tensor,
        cp_size: int,
        cp_group: Any,
        gather_seq_len: int,
        global_to_gathered: Tensor,
        local_to_global: Tensor,
        local_valid_mask: Tensor,
    ) -> Tensor:
        ctx.cp_size = cp_size
        ctx.cp_group = cp_group
        ctx.save_for_backward(local_to_global, local_valid_mask)
        if cp_size <= 1 or cp_group is None:
            return local_tensor
        send_t = local_tensor.contiguous()
        cur_len = int(send_t.shape[1])
        target_len = int(gather_seq_len) if int(gather_seq_len) > 0 else cur_len
        if cur_len < target_len:
            pad_shape = (send_t.shape[0], target_len - cur_len, *send_t.shape[2:])
            send_t = torch.cat((send_t, send_t.new_zeros(pad_shape)), dim=1)
        chunks = [torch.empty_like(send_t) for _ in range(cp_size)]
        dist.all_gather(chunks, send_t, group=cp_group)
        gathered = torch.cat(chunks, dim=1)
        g2g = global_to_gathered.to(device=gathered.device, dtype=torch.long)
        return gathered.index_select(1, g2g)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_global = grad_outputs[0]
        cp_size = ctx.cp_size
        cp_group = ctx.cp_group
        local_to_global, local_valid_mask = ctx.saved_tensors
        if cp_size <= 1 or cp_group is None:
            return grad_global, None, None, None, None, None, None
        grad_sum = grad_global.contiguous()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=cp_group)
        l2g = local_to_global.to(device=grad_sum.device, dtype=torch.long)
        valid = local_valid_mask.to(device=grad_sum.device)
        grad_local = grad_sum.index_select(1, l2g.clamp_min(0))
        if not bool(valid.all().item()):
            view_shape = [1, int(valid.shape[0])] + [1] * (grad_local.ndim - 2)
            grad_local = grad_local * valid.view(*view_shape).to(grad_local.dtype)
        return grad_local, None, None, None, None, None, None


def all_gather_to_global(
    local_tensor: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """Differentiable all-gather & reorder `[B, S_local, ...]` -> `[B, S_global, ...]`."""
    if (
        cp_info is None
        or cp_info.cp_size <= 1
        or cp_info.cp_group is None
        or cp_info.global_to_gathered is None
        or cp_info.local_to_global is None
        or cp_info.local_valid_mask is None
    ):
        return local_tensor
    return cast(
        Tensor,
        _AllGatherToGlobalFn.apply(
            local_tensor,
            cp_info.cp_size,
            cp_info.cp_group,
            cp_info.gather_seq_len,
            cp_info.global_to_gathered,
            cp_info.local_to_global,
            cp_info.local_valid_mask,
        ),
    )


@torch.no_grad()
def all_gather_to_global_nograd(
    local_tensor: Tensor,
    *,
    cp_info: Dsv41ContextParallelInfo | None,
) -> Tensor:
    """Non-differentiable all-gather & reorder `[B, S_local, ...]` -> `[B, S_global, ...]`."""
    if (
        cp_info is None
        or cp_info.cp_size <= 1
        or cp_info.cp_group is None
        or cp_info.global_to_gathered is None
    ):
        return local_tensor
    send_t = local_tensor.contiguous()
    cur_len = int(send_t.shape[1])
    target_len = (
        int(cp_info.gather_seq_len) if int(cp_info.gather_seq_len) > 0 else cur_len
    )
    if cur_len < target_len:
        pad_shape = (send_t.shape[0], target_len - cur_len, *send_t.shape[2:])
        send_t = torch.cat((send_t, send_t.new_zeros(pad_shape)), dim=1)
    chunks = [torch.empty_like(send_t) for _ in range(cp_info.cp_size)]
    dist.all_gather(chunks, send_t, group=cp_info.cp_group)
    gathered = torch.cat(chunks, dim=1)
    g2g = cp_info.global_to_gathered.to(device=gathered.device, dtype=torch.long)
    return gathered.index_select(1, g2g)


class Dsv41Compressor(nn.Module):
    """CED KV compressor matching `dsv41_ref/inference/model.py:368-426`.

    - `ratio == 1` (Layer 20): BF16 `norm(wkv(x))`, NO `wgate`.
    - `ratio == 2` (Layers 2, 8, 14): FP32 `wkv(x)` & `wgate(x)` softmax pooling
      over 2-token groups -> cast back to BF16 -> `norm(...)`.
    - NO `ape` positional bias (removed in V4.1).
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        rms_norm_eps: float = 1e-20,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = int(hidden_size)
        self.head_dim = int(head_dim)
        self.ratio = int(compress_ratio)
        self.rms_norm_eps = float(rms_norm_eps)
        w_dtype = torch.float32 if self.ratio > 1 else dtype
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False, dtype=w_dtype)
        if self.ratio > 1:
            wgate = nn.Linear(self.dim, self.head_dim, bias=False, dtype=torch.float32)
            setattr(self.wkv.weight, "_keep_fp32", True)
            setattr(wgate.weight, "_keep_fp32", True)
            self.wgate: nn.Linear | None = wgate
        else:
            self.wgate = None
        self.norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=dtype))

    def forward(
        self,
        x: Tensor,
        *,
        ratio_layout: Dsv41RatioLayout | None = None,
    ) -> Tensor:
        """Compress `[B, S, D]` -> pre-RoPE latent `[B, S_c, head_dim]`."""
        B, S, _ = x.shape
        out_dtype = x.dtype
        if self.ratio == 1:
            if ratio_layout is not None:
                # pair_indices: [B, S_c, 1]
                idx = ratio_layout.pair_indices.squeeze(-1)
                x_sel = torch.gather(
                    x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                )
                return _rms_norm_fp32(
                    self.wkv(x_sel), self.norm_weight, self.rms_norm_eps
                )
            return _rms_norm_fp32(self.wkv(x), self.norm_weight, self.rms_norm_eps)

        assert self.wgate is not None
        if ratio_layout is not None:
            # pair_indices: [B, S_c, ratio]
            S_c = int(ratio_layout.pair_indices.shape[1])
            if S_c == 0:
                return x.new_empty((B, 0, self.head_dim))
            x_f = x.float()
            kv_all = self.wkv(x_f)  # [B, S, head_dim] FP32
            score_all = self.wgate(x_f)  # [B, S, head_dim] FP32
            flat_idx = ratio_layout.pair_indices.reshape(B, S_c * self.ratio)
            kv_grp = torch.gather(
                kv_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.head_dim)
            ).reshape(B, S_c, self.ratio, self.head_dim)
            sc_grp = torch.gather(
                score_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.head_dim)
            ).reshape(B, S_c, self.ratio, self.head_dim)
            pooled = (kv_grp * sc_grp.softmax(dim=2)).sum(dim=2).to(out_dtype)
            return _rms_norm_fp32(pooled, self.norm_weight, self.rms_norm_eps)

        n_groups = S // self.ratio
        if n_groups == 0:
            return x.new_empty((B, 0, self.head_dim))
        used = n_groups * self.ratio
        x_f = x[:, :used, :].float()
        kv_f = self.wkv(x_f).unflatten(1, (n_groups, self.ratio))
        sc_f = self.wgate(x_f).unflatten(1, (n_groups, self.ratio))
        pooled = (kv_f * sc_f.softmax(dim=2)).sum(dim=2).to(out_dtype)
        return _rms_norm_fp32(pooled, self.norm_weight, self.rms_norm_eps)


class Dsv41Attention(nn.Module):
    """DeepSeek-V4.1-Flash CED + CSA2 Attention module.

    Supports both standalone `[B, S, D]` forward (via `forward_bsh`) and Megatron's
    `[S, B, D]` interface (`forward`). Returns `(output, compress_kv_out)` so the
    caller carries `compress_kv` explicitly across checkpointed layer boundaries!
    """

    def __init__(
        self,
        config: Dsv41Config,
        layer_id: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dsv41_config = config
        self.layer_id = int(layer_id)
        self.dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.o_groups = config.o_groups
        self.heads_per_group = config.heads_per_o_group
        self.sliding_window = config.sliding_window
        self.rms_norm_eps = config.rms_norm_eps
        self.compress_ratio = config.compress_ratios[self.layer_id]
        self.kv_source_layer = config.kv_source_for_layer(self.layer_id)
        self.index_source_layer = config.index_source_for_layer(self.layer_id)
        self.owns_kv = self.layer_id in config.kv_source_layer_ids
        self.owns_index = self.layer_id in config.index_source_layer_ids
        self.softmax_scale = self.head_dim**-0.5

        # Query path (NO per-head Q RMSNorm after wq_b in V4.1!).
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False, dtype=dtype)
        self.q_norm_weight = nn.Parameter(torch.ones(self.q_lora_rank, dtype=dtype))
        self.wq_b = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False, dtype=dtype
        )

        # Shared single-head SWA KV path.
        self.wkv = nn.Linear(self.dim, self.head_dim, bias=False, dtype=dtype)
        self.kv_norm_weight = nn.Parameter(torch.ones(self.head_dim, dtype=dtype))

        # Learnable FP32 attention sink per Q head.
        self.attn_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        setattr(self.attn_sink, "_keep_fp32", True)

        # Grouped output projection: wo_a ([o_groups * o_lora_rank, heads_per_group * head_dim]) + wo_b.
        self.wo_a = nn.Linear(
            self.heads_per_group * self.head_dim,
            self.o_groups * self.o_lora_rank,
            bias=False,
            dtype=dtype,
        )
        self.wo_b = nn.Linear(
            self.o_groups * self.o_lora_rank,
            self.dim,
            bias=False,
            dtype=dtype,
        )

        # Optional CED compressor (layers 2, 8, 14, 20).
        self.compressor: Dsv41Compressor | None = (
            Dsv41Compressor(
                hidden_size=self.dim,
                head_dim=self.head_dim,
                compress_ratio=self.compress_ratio,
                rms_norm_eps=self.rms_norm_eps,
                dtype=dtype,
            )
            if self.owns_kv
            else None
        )

        # Optional two-level indexer (layers 2, 8, 14, 20, 24, 28, 32, 36).
        self.indexer: Dsv41Indexer | None = (
            Dsv41Indexer(
                layer_id=self.layer_id,
                hidden_size=self.dim,
                q_lora_rank=self.q_lora_rank,
                head_dim=self.head_dim,
                n_heads=config.index_n_heads,
                index_head_dim=config.index_head_dim,
                qk_rope_head_dim=self.rope_dim,
                index_topk=config.index_topk,
                owns_k=self.owns_kv,
                produces_candidates=(self.layer_id == config.candidate_source_layer_id),
                uses_candidates=config.uses_candidate_blocks(self.layer_id),
                candidate_topk_blocks=config.candidate_topk_blocks,
                candidate_block_size=config.candidate_block_size,
                rms_norm_eps=self.rms_norm_eps,
                dtype=dtype,
            )
            if self.owns_index
            else None
        )

        # Optional LoRA hook attributes attached by `dsv41/lora.py`.
        self.wq_a_lora: nn.Module | None = None
        self.wq_b_lora: nn.Module | None = None
        self.wkv_lora: nn.Module | None = None
        self.wo_a_lora: nn.Module | None = None
        self.wo_b_lora: nn.Module | None = None

    def _get_inv_freqs(
        self,
        device: torch.device,
        shared_ctx: Dsv41SharedContext,
    ) -> Tensor:
        is_compressed = self.compress_ratio > 0
        key = (is_compressed, device)
        cached = shared_ctx._inv_freq_cache.get(key)
        if cached is not None:
            return cached
        cfg = self.dsv41_config
        if is_compressed:
            inv = compute_dsv41_inv_freqs(
                rope_dim=self.rope_dim,
                base=cfg.compress_rope_theta,
                max_position_embeddings=cfg.max_position_embeddings,
                original_seq_len=cfg.rope_original_max_position_embeddings,
                rope_factor=cfg.rope_scaling_factor,
                beta_fast=cfg.rope_beta_fast,
                beta_slow=cfg.rope_beta_slow,
                device=device,
            )
        else:
            inv = compute_dsv41_inv_freqs(
                rope_dim=self.rope_dim,
                base=cfg.rope_theta,
                max_position_embeddings=cfg.max_position_embeddings,
                original_seq_len=0,
                rope_factor=1.0,
                beta_fast=cfg.rope_beta_fast,
                beta_slow=cfg.rope_beta_slow,
                device=device,
            )
        shared_ctx._inv_freq_cache[key] = inv
        return inv

    def _build_swa_window_idxs(
        self,
        B: int,
        S_local: int,
        halo_len: int,
        local_start: int,
        device: torch.device,
        prefix_tree: Dsv41PrefixTreeState | None,
    ) -> Tensor:
        if prefix_tree is not None and halo_len == 0 and local_start == 0:
            return prefix_tree.swa_indices.to(device=device, dtype=torch.int32)
        # Contiguous sequence window: global query pos = local_start + t;
        # key at local index `halo_len + t - delta` corresponds to global pos `local_start + t - delta`.
        q_local = torch.arange(S_local, device=device, dtype=torch.int64).unsqueeze(-1)
        deltas = torch.arange(
            self.sliding_window - 1, -1, -1, device=device, dtype=torch.int64
        ).unsqueeze(0)
        global_k = local_start + q_local - deltas
        local_k = halo_len + q_local - deltas
        valid = (global_k >= 0) & (local_k >= 0)
        idxs = torch.where(valid, local_k, torch.full_like(local_k, -1)).to(torch.int32)
        return idxs.unsqueeze(0).expand(B, -1, -1)

    def forward_bsh(
        self,
        x: Tensor,
        compress_kv_in: Tensor,
        shared_ctx: Dsv41SharedContext,
    ) -> tuple[Tensor, Tensor]:
        """Run CSA2 attention on `[B, S_local, D]`; returns `(out [B, S_local, D], compress_kv_out)`."""
        B, S_local, _ = x.shape
        device = x.device
        cp_info = shared_ctx.cp_info
        local_start = 0 if cp_info is None else cp_info.local_start
        prefix_tree = shared_ctx.prefix_tree
        use_fq = dsv41_fake_quant_enabled(shared_ctx.fake_quant)

        inv_freqs = self._get_inv_freqs(device, shared_ctx)
        if prefix_tree is not None:
            q_positions = prefix_tree.position_ids.to(device)
        else:
            q_positions = (
                torch.arange(local_start, local_start + S_local, device=device)
                .unsqueeze(0)
                .expand(B, -1)
            )
        q_cos, q_sin = compute_dsv41_rope_cos_sin(q_positions, inv_freqs)

        # Query projection + LoRA (NO per-head Q RMSNorm in V4.1!).
        qr_lin = self.wq_a(x)
        if self.wq_a_lora is not None:
            qr_lin = qr_lin + self.wq_a_lora(x)
        qr = _rms_norm_fp32(qr_lin, self.q_norm_weight, self.rms_norm_eps)
        q_flat = self.wq_b(qr)
        if self.wq_b_lora is not None:
            q_flat = q_flat + self.wq_b_lora(qr)
        q = q_flat.unflatten(-1, (self.n_heads, self.head_dim))
        q_nope = q[..., : -self.rope_dim]
        q_pe = apply_dsv41_rope(q[..., -self.rope_dim :], q_cos, q_sin)
        q = torch.cat((q_nope, q_pe), dim=-1)

        # Local SWA KV projection + LoRA + RoPE.
        kv_lin = self.wkv(x)
        if self.wkv_lora is not None:
            kv_lin = kv_lin + self.wkv_lora(x)
        kv_win = _rms_norm_fp32(kv_lin, self.kv_norm_weight, self.rms_norm_eps)
        kv_win_nope = kv_win[..., : -self.rope_dim]
        kv_win_pe = apply_dsv41_rope(kv_win[..., -self.rope_dim :], q_cos, q_sin)
        kv_win = torch.cat((kv_win_nope, kv_win_pe), dim=-1)
        if use_fq:
            kv_win = ste_fp8_ue8m0_act_quant(kv_win, block_size=32)

        # CP SWA-128 window assembly:
        # - General TokenLayoutIndex CP (contiguous, 2-slab zigzag, packed, padded):
        #   differentiable all-gather to exact global order + exact `prefix_tree.swa_indices`.
        # - Legacy contiguous-only CP without layout index: left-halo P2P exchange.
        general_cp = (
            cp_info is not None
            and cp_info.cp_size > 1
            and cp_info.cp_group is not None
            and cp_info.global_to_gathered is not None
        )
        if general_cp:
            kv_win_with_halo = all_gather_to_global(kv_win, cp_info=cp_info)
            assert prefix_tree is not None
            win_idxs = prefix_tree.swa_indices.to(device=device, dtype=torch.int32)
        else:
            kv_win_with_halo, halo_len = exchange_swa_left_halo(
                kv_win, sliding_window=self.sliding_window, cp_info=cp_info
            )
            win_idxs = self._build_swa_window_idxs(
                B, S_local, halo_len, local_start, device, prefix_tree
            )

        # CED compression + 4-layer CP all-gather + Indexer.
        compress_kv_out = compress_kv_in
        if self.compress_ratio == 0:
            kv_all = kv_win_with_halo
            topk_idxs = win_idxs
        else:
            ratio_layout = (
                prefix_tree.ratio_layouts.get(self.compress_ratio)
                if prefix_tree is not None and not prefix_tree.is_single_causal_chain
                else None
            )
            if self.owns_kv:
                assert self.compressor is not None
                assert self.indexer is not None
                if general_cp:
                    if self.compress_ratio == 1:
                        latent_local = self.compressor(x, ratio_layout=None)
                        comp_cos, comp_sin = compute_dsv41_rope_cos_sin(
                            q_positions, inv_freqs
                        )
                        local_index_k = self.indexer.compute_index_k(
                            latent_local,
                            comp_cos,
                            comp_sin,
                            fake_quant=shared_ctx.fake_quant,
                        )
                        ck_nope = latent_local[..., : -self.rope_dim]
                        ck_pe = apply_dsv41_rope(
                            latent_local[..., -self.rope_dim :], comp_cos, comp_sin
                        )
                        local_compress_kv = torch.cat((ck_nope, ck_pe), dim=-1)
                        if use_fq:
                            local_compress_kv = ste_fp4_act_quant(
                                local_compress_kv, block_size=16, scale_fmt="e4m3fn"
                            )
                        compress_kv_out = all_gather_to_global(
                            local_compress_kv, cp_info=cp_info
                        )
                        global_index_k = all_gather_to_global_nograd(
                            local_index_k, cp_info=cp_info
                        )
                    else:
                        assert self.compressor.wgate is not None
                        x_f = x.float()
                        kv_global = all_gather_to_global(
                            self.compressor.wkv(x_f), cp_info=cp_info
                        )
                        score_global = all_gather_to_global(
                            self.compressor.wgate(x_f), cp_info=cp_info
                        )
                        if ratio_layout is not None:
                            S_c_g = int(ratio_layout.pair_indices.shape[1])
                            if S_c_g == 0:
                                latent_global = x.new_empty((B, 0, self.head_dim))
                            else:
                                flat_idx = ratio_layout.pair_indices.to(
                                    device=device
                                ).reshape(B, S_c_g * self.compress_ratio)
                                kv_grp = torch.gather(
                                    kv_global,
                                    1,
                                    flat_idx.unsqueeze(-1).expand(
                                        -1, -1, self.head_dim
                                    ),
                                ).reshape(B, S_c_g, self.compress_ratio, self.head_dim)
                                sc_grp = torch.gather(
                                    score_global,
                                    1,
                                    flat_idx.unsqueeze(-1).expand(
                                        -1, -1, self.head_dim
                                    ),
                                ).reshape(B, S_c_g, self.compress_ratio, self.head_dim)
                                pooled = (
                                    (kv_grp * sc_grp.softmax(dim=2))
                                    .sum(dim=2)
                                    .to(x.dtype)
                                )
                                latent_global = _rms_norm_fp32(
                                    pooled,
                                    self.compressor.norm_weight,
                                    self.rms_norm_eps,
                                )
                            comp_pos = ratio_layout.comp_start_pos.to(device)
                        else:
                            S_g = int(kv_global.shape[1])
                            n_groups = S_g // self.compress_ratio
                            if n_groups == 0:
                                latent_global = x.new_empty((B, 0, self.head_dim))
                            else:
                                used = n_groups * self.compress_ratio
                                kv_f = kv_global[:, :used, :].unflatten(
                                    1, (n_groups, self.compress_ratio)
                                )
                                sc_f = score_global[:, :used, :].unflatten(
                                    1, (n_groups, self.compress_ratio)
                                )
                                pooled = (
                                    (kv_f * sc_f.softmax(dim=2)).sum(dim=2).to(x.dtype)
                                )
                                latent_global = _rms_norm_fp32(
                                    pooled,
                                    self.compressor.norm_weight,
                                    self.rms_norm_eps,
                                )
                            comp_pos = (
                                (
                                    torch.arange(n_groups, device=device)
                                    * self.compress_ratio
                                )
                                .unsqueeze(0)
                                .expand(B, -1)
                            )
                        comp_cos, comp_sin = compute_dsv41_rope_cos_sin(
                            comp_pos, inv_freqs
                        )
                        global_index_k = self.indexer.compute_index_k(
                            latent_global,
                            comp_cos,
                            comp_sin,
                            fake_quant=shared_ctx.fake_quant,
                        )
                        ck_nope = latent_global[..., : -self.rope_dim]
                        ck_pe = apply_dsv41_rope(
                            latent_global[..., -self.rope_dim :], comp_cos, comp_sin
                        )
                        compress_kv_out = torch.cat((ck_nope, ck_pe), dim=-1)
                        if use_fq:
                            compress_kv_out = ste_fp4_act_quant(
                                compress_kv_out, block_size=16, scale_fmt="e4m3fn"
                            )
                    shared_ctx.index_k_by_source[self.layer_id] = global_index_k
                else:
                    latent = self.compressor(x, ratio_layout=ratio_layout)
                    S_c_local = int(latent.shape[1])
                    if ratio_layout is not None:
                        comp_pos = ratio_layout.comp_start_pos.to(device)
                    else:
                        comp_start_token = local_start // self.compress_ratio
                        comp_pos = (
                            (
                                torch.arange(
                                    comp_start_token,
                                    comp_start_token + S_c_local,
                                    device=device,
                                )
                                * self.compress_ratio
                            )
                            .unsqueeze(0)
                            .expand(B, -1)
                        )
                    comp_cos, comp_sin = compute_dsv41_rope_cos_sin(comp_pos, inv_freqs)

                    # Indexer K derived from PRE-RoPE compressor latent!
                    local_index_k = self.indexer.compute_index_k(
                        latent, comp_cos, comp_sin, fake_quant=shared_ctx.fake_quant
                    )

                    # Apply RoPE to compress_kv after pre-RoPE latent fed indexer.
                    ck_nope = latent[..., : -self.rope_dim]
                    ck_pe = apply_dsv41_rope(
                        latent[..., -self.rope_dim :], comp_cos, comp_sin
                    )
                    local_compress_kv = torch.cat((ck_nope, ck_pe), dim=-1)
                    if use_fq:
                        local_compress_kv = ste_fp4_act_quant(
                            local_compress_kv, block_size=16, scale_fmt="e4m3fn"
                        )

                    # All-gather across CP ranks ONLY at the 4 KV-source layers [2, 8, 14, 20]!
                    compress_kv_out = all_gather_compress_kv(
                        local_compress_kv, cp_info=cp_info
                    )
                    if (
                        cp_info is not None
                        and cp_info.cp_size > 1
                        and cp_info.cp_group is not None
                    ):
                        k_chunks = [
                            torch.empty_like(local_index_k)
                            for _ in range(cp_info.cp_size)
                        ]
                        dist.all_gather(
                            k_chunks, local_index_k.contiguous(), group=cp_info.cp_group
                        )
                        global_index_k = torch.cat(k_chunks, dim=1)
                    else:
                        global_index_k = local_index_k
                    shared_ctx.index_k_by_source[self.layer_id] = global_index_k

            assert self.kv_source_layer is not None
            assert self.index_source_layer is not None
            win_kv_len = int(kv_win_with_halo.shape[1])

            if self.owns_index:
                assert self.indexer is not None
                index_k = shared_ctx.index_k_by_source[self.kv_source_layer]
                if ratio_layout is None:
                    compress_lens = (q_positions + 1) // self.compress_ratio
                    if (
                        prefix_tree is not None
                        and prefix_tree.local_valid_mask is not None
                    ):
                        q_valid = prefix_tree.local_valid_mask.to(device).unsqueeze(0)
                        compress_lens = torch.where(
                            q_valid, compress_lens, torch.zeros_like(compress_lens)
                        )
                    visible_mask = None
                    compact_vis = None
                    logical_comp_pos = None
                else:
                    compress_lens = None
                    visible_mask = (
                        None
                        if ratio_layout.visible_mask is None
                        else ratio_layout.visible_mask.to(device)
                    )
                    compact_vis = (
                        None
                        if visible_mask is not None
                        else ratio_layout.compact_visibility
                    )
                    logical_comp_pos = (
                        ratio_layout.comp_start_pos.to(device) // self.compress_ratio
                    )
                comp_idxs, cand_out = self.indexer.select_topk(
                    x,
                    qr,
                    index_k,
                    q_cos,
                    q_sin,
                    compress_lens=compress_lens,
                    visible_mask=visible_mask,
                    compact_visibility=compact_vis,
                    logical_comp_pos=logical_comp_pos,
                    candidates_in=shared_ctx.candidates,
                    key_offset=win_kv_len,
                    fake_quant=shared_ctx.fake_quant,
                )
                if cand_out is not None:
                    shared_ctx.candidates = cand_out
                shared_ctx.topk_idxs_by_source[self.layer_id] = comp_idxs
            else:
                comp_idxs = shared_ctx.topk_idxs_by_source[self.index_source_layer]

            kv_all = torch.cat((kv_win_with_halo, compress_kv_out), dim=1)
            topk_idxs = torch.cat((win_idxs, comp_idxs), dim=-1)

        # Sparse MQA attention + inverse RoPE on o[..., -64:]!
        o = sparse_mqa_attention(
            q, kv_all, self.attn_sink, topk_idxs, sm_scale=self.softmax_scale
        )
        o_nope = o[..., : -self.rope_dim]
        o_pe = apply_dsv41_rope(o[..., -self.rope_dim :], q_cos, q_sin, inverse=True)
        o = torch.cat((o_nope, o_pe), dim=-1)
        if use_fq:
            o = ste_fp8_ue8m0_act_quant(o, block_size=32)

        # Grouped output projection: wo_a ([o_groups, o_lora_rank, heads_per_group*head_dim]) + wo_b.
        o_grp = o.view(B, S_local, self.o_groups, self.heads_per_group * self.head_dim)
        wo_a_w = self.wo_a.weight.view(
            self.o_groups, self.o_lora_rank, self.heads_per_group * self.head_dim
        )
        o_mid = torch.einsum("bsgd,grd->bsgr", o_grp, wo_a_w)
        if self.wo_a_lora is not None:
            o_mid = o_mid + self.wo_a_lora(o_grp)
        o_flat = o_mid.flatten(2)
        out = self.wo_b(o_flat)
        if self.wo_b_lora is not None:
            out = out + self.wo_b_lora(o_flat)
        return out, compress_kv_out

    def forward(
        self,
        hidden_states: Tensor,
        *,
        compress_kv: Tensor,
        shared_ctx: Dsv41SharedContext,
    ) -> tuple[Tensor, Tensor]:
        """Megatron `[S, B, D]` interface wrapping `forward_bsh`."""
        x_bsh = hidden_states.transpose(0, 1).contiguous()
        out_bsh, compress_kv_out = self.forward_bsh(x_bsh, compress_kv, shared_ctx)
        return out_bsh.transpose(0, 1).contiguous(), compress_kv_out


__all__ = [
    "Dsv41Attention",
    "Dsv41Compressor",
    "Dsv41ContextParallelInfo",
    "Dsv41PrefixTreeState",
    "Dsv41RatioLayout",
    "Dsv41SharedContext",
    "all_gather_compress_kv",
    "build_dsv41_prefix_tree_state",
    "exchange_swa_left_halo",
    "sparse_mqa_attention",
]
