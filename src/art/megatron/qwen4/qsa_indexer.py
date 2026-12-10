"""Qwen4 QSA block indexer, M-RoPE helper, and prefix-tree / CP state (`OpenPipe/ART#1236`).

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextQSAIndexer` bit-for-bit:
  - `index_qk_proj`: `Linear(hidden_size=2048, (4 + 1) * 128 = 640, bias=False)`
  - `q_layernorm` / `k_layernorm`: `Qwen4RMSNorm(128, eps=1e-6)` (`1 + weight`)
  - `q`: `[B, S, 4, 128]` -> `q_layernorm` -> partial M-RoPE (`rotary_dim=64`)
  - `k`: `[B, S, 128]` -> non-overlapping groups of `compress_ratio=4` ->
    FP32 mean cast back to `k.dtype` -> `k_layernorm` -> group-start M-RoPE (`cos_groups[:,:,0]`)
  - Scores: `relu(q_f32 @ k_comp_f32^T).sum(head) / sqrt(128)` (tiled over Q rows)
  - Causal top-`token_budget // compress_ratio` (`512`) complete blocks (`2048` tokens)
    + incomplete tail (`0..3` tokens) -> `[B, S, 2051]` `int32` indices (`-1` for masked).

Also precomputes exact packed-document / prefix-tree / CP routing tables for BOTH:
  - QSA 4-token compression blocks & incomplete tails (identical tree structure to
    `glm53/mla_attention.py`), and
  - PLE layer-1 token ancestors (`t-1`, `t-2` for n-gram hashing; `t-3`, `t-6`, `t-9`
    for dilated causal conv1d) so packed batches & branching prefix trees have zero
    cross-document leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from art.megatron.prefix_tree import parse_prefix_tree
from art.megatron.qwen4.hc import Qwen4RMSNorm

if TYPE_CHECKING:
    from art.megatron.context_parallel.types import ArtContextParallelState


def rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_qwen4_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> Tensor:
    """Apply partial rotary embedding to the first `rotary_dim` channels of `x`.

    `cos` and `sin` must broadcast against `x[..., :rotary_dim]` (e.g.
    `x: [B, S, H, D]`, `cos/sin: [B, S, 1, rotary_dim]`, or
    `x: [B, G, D]`, `cos/sin: [B, G, rotary_dim]`).
    """
    rotary_dim = int(cos.shape[-1])
    x_rope = x[..., :rotary_dim]
    x_nope = x[..., rotary_dim:]
    cos_t = cos.to(dtype=x.dtype)
    sin_t = sin.to(dtype=x.dtype)
    rotated = (x_rope * cos_t) + (rotate_half(x_rope) * sin_t)
    if x_nope.shape[-1] == 0:
        return rotated
    return torch.cat((rotated, x_nope), dim=-1)


@dataclass(frozen=True)
class Qwen4QsaQueryGroup:
    """One prefix-tree segment's query rows and eligible compressed K blocks."""

    owner_q_rows: Tensor  # [M] int64 local query row indices
    q_end_ids: Tensor  # [M] int32 logical position of each query
    pool_indices: Tensor  # [P] int64 candidate block indices in this row's pool table
    pool_end_ids: Tensor  # [P] int32 logical end position of each block (4*g + 3)


@dataclass(frozen=True)
class Qwen4QsaRowPlan:
    """Exact QSA block + tail + PLE ancestor plan for one packed batch row."""

    row_index: int
    valid_tokens: int
    pool_token_routes: Tensor  # [num_pools, 4] int64 indices into combined KV rows
    tail_token_routes: (
        Tensor  # [S_local, 3] int32 indices into combined KV rows (-1 masked)
    )
    query_groups: tuple[Qwen4QsaQueryGroup, ...]
    # PLE exact ancestor indices into the GLOBAL (unsharded) token sequence (-1 = doc start)
    ple_ngram_ancestors: Tensor | None = (
        None  # [S_local, ngram_size] int64 (lags 0, 1, 2)
    )
    ple_conv_ancestors: Tensor | None = None  # [S_local, 4] int64 (lags 9, 6, 3, 0)
    ple_local_to_global: Tensor | None = (
        None  # [S_local] int64 global index per local token
    )
    ple_global_seq_len: int = 0


@dataclass(frozen=True)
class Qwen4PrefixTreeState:
    """Precomputed QSA + PLE prefix-tree / CP routing state stored in `attention_bias.model_state["qwen4"]`."""

    compress_ratio: int
    rows: tuple[Qwen4QsaRowPlan, ...]
    combined_k_rows: int
    context_parallel_state: ArtContextParallelState | None = None


def _build_logical_pools_and_ancestors_for_row(
    group_ids_row: Tensor,
    parent_ids_row: Tensor,
    *,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int = 3,
) -> tuple[
    list[tuple[int, ...]],
    list[int],
    dict[int, list[int]],
    list[tuple[int, int, int, tuple[int, ...]]],
    list[list[int]],
    list[list[int]],
    list[list[int]],
]:
    """Enumerate exact 4-token blocks, tails, and PLE ancestors along a row's prefix tree."""
    seq_len = int(group_ids_row.shape[0])
    kp = int(compress_ratio)
    tail_slots = max(0, kp - 1)
    spec = parse_prefix_tree(
        group_ids=group_ids_row.unsqueeze(0),
        parent_ids=parent_ids_row.unsqueeze(0),
    )[0]
    by_gid = {seg.group_id: seg for seg in spec.segments}
    ordered = sorted(spec.segments, key=lambda s: s.start)

    chain_by_gid: dict[int, tuple[int, ...]] = {}
    anc_len_by_gid: dict[int, int] = {}
    for seg in ordered:
        chain: list[int] = []
        cur = seg.group_id
        seen: set[int] = set()
        while cur >= 0 and cur in by_gid and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            cur = by_gid[cur].parent_id
        chain.reverse()
        chain_by_gid[seg.group_id] = tuple(chain)
        anc_len_by_gid[seg.group_id] = sum(
            by_gid[g].end - by_gid[g].start for g in chain[:-1]
        )

    pool_tokens: list[tuple[int, ...]] = []
    pool_end_pos: list[int] = []
    pools_by_segment: dict[int, list[int]] = {}
    segment_info: list[tuple[int, int, int, tuple[int, ...]]] = []
    tails_by_token: list[list[int]] = [[-1] * tail_slots for _ in range(seq_len)]
    ngram_ancestors: list[list[int]] = [[-1] * ngram_size for _ in range(seq_len)]
    conv_ancestors: list[list[int]] = [[-1] * conv_kernel_size for _ in range(seq_len)]

    for seg in ordered:
        chain_tuple = chain_by_gid[seg.group_id]
        anc_len = anc_len_by_gid[seg.group_id]
        segment_info.append((seg.start, seg.end, anc_len, chain_tuple))
        seg_pools: list[int] = []

        # Flat ancestor token list for this segment's prefix chain (only built lazily
        # when walking back across segment boundaries).
        anc_segments = [by_gid[g] for g in chain_tuple[:-1]]

        def _ancestor_at_offset_from_anc_end(back: int) -> int:
            """Return physical token index `back` steps before end of ancestors (1 = last anc token)."""
            rem = back
            for aseg in reversed(anc_segments):
                alen = aseg.end - aseg.start
                if rem <= alen:
                    return aseg.end - rem
                rem -= alen
            return -1

        def _ancestor_tail(count: int) -> list[int]:
            out: list[int] = []
            rem = count
            for aseg in reversed(anc_segments):
                if rem <= 0:
                    break
                alen = aseg.end - aseg.start
                take = min(rem, alen)
                out = list(range(aseg.end - take, aseg.end)) + out
                rem -= take
            return out

        def _token_at_lag(local_i: int, tok: int, lag: int) -> int:
            if lag == 0:
                return tok
            if local_i >= lag:
                return tok - lag
            return _ancestor_at_offset_from_anc_end(lag - local_i)

        for local_i, tok in enumerate(range(seg.start, seg.end)):
            logical_pos = anc_len + local_i

            # Complete 4-token QSA block ending at `tok`
            if (logical_pos + 1) % kp == 0:
                if local_i + 1 >= kp:
                    toks = tuple(range(tok - kp + 1, tok + 1))
                else:
                    need = kp - (local_i + 1)
                    toks = tuple(_ancestor_tail(need) + list(range(seg.start, tok + 1)))
                if len(toks) == kp:
                    pid = len(pool_tokens)
                    pool_tokens.append(toks)
                    pool_end_pos.append(logical_pos)
                    seg_pools.append(pid)

            # Incomplete tail (`0..3` tokens)
            tail_cnt = (logical_pos + 1) % kp
            if tail_cnt > 0 and tail_slots > 0:
                if local_i + 1 >= tail_cnt:
                    t_toks = list(range(tok - tail_cnt + 1, tok + 1))
                else:
                    need = tail_cnt - (local_i + 1)
                    t_toks = _ancestor_tail(need) + list(range(seg.start, tok + 1))
                for slot_i, t_id in enumerate(t_toks[:tail_slots]):
                    tails_by_token[tok][slot_i] = int(t_id)

            # PLE n-gram ancestors (lags 0, 1, ..., ngram_size - 1)
            for lag in range(ngram_size):
                ngram_ancestors[tok][lag] = _token_at_lag(local_i, tok, lag)

            # PLE dilated conv1d taps: kernel idx 0..3 corresponds to lags 9, 6, 3, 0
            for k_idx in range(conv_kernel_size):
                lag = (conv_kernel_size - 1 - k_idx) * conv_dilation
                conv_ancestors[tok][k_idx] = _token_at_lag(local_i, tok, lag)

        pools_by_segment[seg.group_id] = seg_pools

    return (
        pool_tokens,
        pool_end_pos,
        pools_by_segment,
        segment_info,
        tails_by_token,
        ngram_ancestors,
        conv_ancestors,
    )


def build_qwen4_prefix_tree_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    device: torch.device,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int | None = None,
) -> Qwen4PrefixTreeState:
    """Precompute exact QSA block/tail and PLE ancestor tables for CP=1 packed batches."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"Qwen4 prefix-tree expects matching 2D group_ids/parent_ids, got {tuple(group_ids.shape)}."
        )
    kp = int(compress_ratio)
    ng = int(ngram_size)
    ck = int(conv_kernel_size)
    cd = ng if conv_dilation is None else int(conv_dilation)
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    rows: list[Qwen4QsaRowPlan] = []

    for row_idx in range(int(group_ids_cpu.shape[0])):
        g_row = group_ids_cpu[row_idx]
        p_row = parent_ids_cpu[row_idx]
        seq_len = int(g_row.shape[0])
        (
            pool_tokens,
            pool_end_pos,
            pools_by_segment,
            segment_info,
            tails_by_token,
            ngram_anc,
            conv_anc,
        ) = _build_logical_pools_and_ancestors_for_row(
            g_row,
            p_row,
            compress_ratio=kp,
            ngram_size=ng,
            conv_kernel_size=ck,
            conv_dilation=cd,
        )
        pool_routes = (
            torch.tensor(pool_tokens, dtype=torch.int64, device=device)
            if pool_tokens
            else torch.empty((0, kp), dtype=torch.int64, device=device)
        )
        tail_routes = torch.tensor(tails_by_token, dtype=torch.int32, device=device)

        logical_pos_by_tok = [-1] * seq_len
        groups: list[Qwen4QsaQueryGroup] = []
        for start, end, anc_len, chain_gids in segment_info:
            seg_len = end - start
            for j in range(seg_len):
                logical_pos_by_tok[start + j] = anc_len + j
            cand_pools: list[int] = []
            for gid in chain_gids:
                cand_pools.extend(pools_by_segment.get(gid, ()))
            if not cand_pools or seg_len == 0:
                continue
            groups.append(
                Qwen4QsaQueryGroup(
                    owner_q_rows=torch.arange(
                        start, end, dtype=torch.int64, device=device
                    ),
                    q_end_ids=torch.tensor(
                        [logical_pos_by_tok[t] for t in range(start, end)],
                        dtype=torch.int32,
                        device=device,
                    ),
                    pool_indices=torch.tensor(
                        cand_pools, dtype=torch.int64, device=device
                    ),
                    pool_end_ids=torch.tensor(
                        [pool_end_pos[p] for p in cand_pools],
                        dtype=torch.int32,
                        device=device,
                    ),
                )
            )
        valid_tokens = int((g_row >= 0).sum().item())
        rows.append(
            Qwen4QsaRowPlan(
                row_index=row_idx,
                valid_tokens=valid_tokens,
                pool_token_routes=pool_routes,
                tail_token_routes=tail_routes,
                query_groups=tuple(groups),
                ple_ngram_ancestors=torch.tensor(
                    ngram_anc, dtype=torch.int64, device="cpu"
                ),
                ple_conv_ancestors=torch.tensor(
                    conv_anc, dtype=torch.int64, device=device
                ),
                ple_local_to_global=torch.arange(
                    seq_len, dtype=torch.int64, device=device
                ),
                ple_global_seq_len=seq_len,
            )
        )

    return Qwen4PrefixTreeState(
        compress_ratio=kp,
        rows=tuple(rows),
        combined_k_rows=int(group_ids_cpu.shape[1]),
        context_parallel_state=None,
    )


def build_qwen4_context_parallel_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    context_parallel_state: ArtContextParallelState,
    device: torch.device,
    compress_ratio: int = 4,
    ngram_size: int = 3,
    conv_kernel_size: int = 4,
    conv_dilation: int | None = None,
) -> Qwen4PrefixTreeState:
    """Precompute CP-exact QSA block/tail and PLE ancestor tables for ART CP KV stages."""
    kp = int(compress_ratio)
    ng = int(ngram_size)
    ck = int(conv_kernel_size)
    cd = ng if conv_dilation is None else int(conv_dilation)
    rank_plan = context_parallel_state.rank_plan
    orig_seq_len = int(rank_plan.original_seq_len)
    route_by_global_id = torch.full((orig_seq_len,), -1, dtype=torch.int32)
    owner_q_by_global_id: dict[int, int] = {}
    combined_k_start = 0

    for stage in rank_plan.stage_plans:
        q_len = sum(r.size() for r in stage.owner_local_q_ranges)
        k_len = sum(r.size() for r in stage.owner_local_k_ranges)
        metadata = stage.mask_metadata
        if metadata is None and (q_len or k_len):
            raise RuntimeError(
                f"Qwen4 CP stage {stage.stage_index} is missing exact token ids."
            )
        if metadata is not None:
            k_ids_cpu = metadata.k_token_indices[:k_len].to(torch.int64)
            routes_cpu = torch.arange(
                combined_k_start, combined_k_start + k_len, dtype=torch.int32
            )
            route_by_global_id[k_ids_cpu] = routes_cpu
            q_ids_cpu = metadata.q_token_indices[:q_len].tolist()
            local_q_rows = [
                row
                for r in stage.owner_local_q_ranges
                for row in range(int(r.start), int(r.end))
            ]
            for local_row, global_q in zip(local_q_rows, q_ids_cpu, strict=True):
                owner_q_by_global_id[int(global_q)] = int(local_row)
        combined_k_start += k_len

    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    if int(group_ids_cpu.shape[0]) != 1:
        raise ValueError("Qwen4 context parallel supports one packed row (B=1).")

    (
        pool_tokens,
        pool_end_pos,
        pools_by_segment,
        segment_info,
        tails_by_token,
        ngram_anc_global,
        conv_anc_global,
    ) = _build_logical_pools_and_ancestors_for_row(
        group_ids_cpu[0],
        parent_ids_cpu[0],
        compress_ratio=kp,
        ngram_size=ng,
        conv_kernel_size=ck,
        conv_dilation=cd,
    )

    route_list = route_by_global_id.tolist()
    local_pool_routes: list[list[int]] = []
    global_to_local_pool: dict[int, int] = {}
    for global_pid, toks in enumerate(pool_tokens):
        mapped = [route_list[t] for t in toks]
        if all(m >= 0 for m in mapped):
            global_to_local_pool[global_pid] = len(local_pool_routes)
            local_pool_routes.append(mapped)

    local_q_total = int(sum(rank_plan.local_valid_lengths))
    tail_slots = max(0, kp - 1)
    local_tails = [[-1] * tail_slots for _ in range(local_q_total)]
    local_ngram_anc = [[-1] * ng for _ in range(local_q_total)]
    local_conv_anc = [[-1] * ck for _ in range(local_q_total)]
    local_to_global = [-1] * local_q_total
    for global_q, local_row in owner_q_by_global_id.items():
        if 0 <= local_row < local_q_total:
            local_to_global[local_row] = global_q
            local_ngram_anc[local_row] = list(ngram_anc_global[global_q])
            local_conv_anc[local_row] = list(conv_anc_global[global_q])
            for slot_i, t_id in enumerate(tails_by_token[global_q]):
                if t_id >= 0:
                    local_tails[local_row][slot_i] = route_list[t_id]

    logical_pos_by_tok = [-1] * orig_seq_len
    groups: list[Qwen4QsaQueryGroup] = []
    for start, end, anc_len, chain_gids in segment_info:
        for j in range(end - start):
            logical_pos_by_tok[start + j] = anc_len + j
        owned_rows: list[int] = []
        owned_ends: list[int] = []
        for global_q in range(start, end):
            local_row = owner_q_by_global_id.get(global_q)
            if local_row is not None and 0 <= local_row < local_q_total:
                owned_rows.append(local_row)
                owned_ends.append(logical_pos_by_tok[global_q])
        if not owned_rows:
            continue
        cand_local_pools: list[int] = []
        cand_ends: list[int] = []
        for gid in chain_gids:
            for g_pid in pools_by_segment.get(gid, ()):
                l_pid = global_to_local_pool.get(g_pid)
                if l_pid is not None:
                    cand_local_pools.append(l_pid)
                    cand_ends.append(pool_end_pos[g_pid])
        if not cand_local_pools:
            continue
        groups.append(
            Qwen4QsaQueryGroup(
                owner_q_rows=torch.tensor(owned_rows, dtype=torch.int64, device=device),
                q_end_ids=torch.tensor(owned_ends, dtype=torch.int32, device=device),
                pool_indices=torch.tensor(
                    cand_local_pools, dtype=torch.int64, device=device
                ),
                pool_end_ids=torch.tensor(cand_ends, dtype=torch.int32, device=device),
            )
        )

    pool_routes_t = (
        torch.tensor(local_pool_routes, dtype=torch.int64, device=device)
        if local_pool_routes
        else torch.empty((0, kp), dtype=torch.int64, device=device)
    )
    tail_routes_t = (
        torch.tensor(local_tails, dtype=torch.int32, device=device)
        if local_tails
        else torch.empty((0, kp - 1), dtype=torch.int32, device=device)
    )
    ngram_anc_t = (
        torch.tensor(local_ngram_anc, dtype=torch.int64, device="cpu")
        if local_ngram_anc
        else torch.empty((0, ng), dtype=torch.int64, device="cpu")
    )
    conv_anc_t = (
        torch.tensor(local_conv_anc, dtype=torch.int64, device=device)
        if local_conv_anc
        else torch.empty((0, ck), dtype=torch.int64, device=device)
    )
    row_plan = Qwen4QsaRowPlan(
        row_index=0,
        valid_tokens=local_q_total,
        pool_token_routes=pool_routes_t,
        tail_token_routes=tail_routes_t,
        query_groups=tuple(groups),
        ple_ngram_ancestors=ngram_anc_t,
        ple_conv_ancestors=conv_anc_t,
        ple_local_to_global=torch.tensor(
            local_to_global, dtype=torch.int64, device=device
        ),
        ple_global_seq_len=orig_seq_len,
    )
    return Qwen4PrefixTreeState(
        compress_ratio=kp,
        rows=(row_plan,),
        combined_k_rows=combined_k_start,
        context_parallel_state=context_parallel_state,
    )


class Qwen4QSAIndexer(nn.Module):
    """QSA 4-token compressed-block indexer matching HF `Qwen4MoeTextQSAIndexer`."""

    _QUERY_TILE = 1024

    def __init__(
        self,
        *,
        hidden_size: int,
        index_n_heads: int = 4,
        index_kv_heads: int = 1,
        index_head_dim: int = 128,
        token_budget: int = 2048,
        compress_ratio: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.index_n_heads = int(index_n_heads)
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.token_budget = int(token_budget)
        self.compress_ratio = int(compress_ratio)
        if self.index_kv_heads != 1:
            raise ValueError(
                f"Qwen4QSAIndexer expects index_kv_heads=1, got {self.index_kv_heads}."
            )
        if self.token_budget % self.compress_ratio != 0:
            raise ValueError(
                f"token_budget ({self.token_budget}) must be divisible by "
                f"compress_ratio ({self.compress_ratio})."
            )
        self.group_budget = self.token_budget // self.compress_ratio
        self.scale = 1.0 / math.sqrt(float(self.index_head_dim))

        self.index_qk_proj = nn.Linear(
            self.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=eps)
        self.k_layernorm = Qwen4RMSNorm(self.index_head_dim, eps=eps)

    @torch.no_grad()
    def project_qk(
        self,
        hidden_states: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project `[B, S, H]` into RoPE-applied `q: [B, S, 4, 128]` and raw `k: [B, S, 128]`."""
        bsz, seq_len, _ = hidden_states.shape
        qk = self.index_qk_proj(hidden_states)
        q_dim = self.index_n_heads * self.index_head_dim
        q_raw, k_raw = torch.split(qk, [q_dim, self.index_head_dim], dim=-1)
        q = self.q_layernorm(
            q_raw.view(bsz, seq_len, self.index_n_heads, self.index_head_dim)
        )
        q = apply_qwen4_rope(q, cos.unsqueeze(2), sin.unsqueeze(2))
        return q, k_raw

    @torch.no_grad()
    def _compress_blocks(
        self,
        k_blocks: Tensor,  # [..., num_blocks, 4, 128]
        cos_start: Tensor,  # [..., num_blocks, rotary_dim]
        sin_start: Tensor,  # [..., num_blocks, rotary_dim]
    ) -> Tensor:
        k_mean = k_blocks.float().mean(dim=-2).to(dtype=k_blocks.dtype)
        k_normed = self.k_layernorm(k_mean)
        return apply_qwen4_rope(k_normed, cos_start, sin_start)

    @torch.compiler.disable
    @torch.no_grad()
    def forward_contiguous(
        self,
        hidden_states: Tensor,  # [B, S, H]
        cos: Tensor,  # [B, S, rotary_dim]
        sin: Tensor,  # [B, S, rotary_dim]
    ) -> Tensor:
        """Exact QSA selection for contiguous unpadded `[B, S, H]` sequences."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        kp = self.compress_ratio
        tail_slots = kp - 1
        total_slots = self.token_budget + tail_slots

        q, k = self.project_qk(hidden_states, cos, sin)
        num_complete = seq_len // kp

        out = torch.full(
            (bsz, seq_len, total_slots), -1, dtype=torch.int32, device=device
        )

        # Fill incomplete tail tokens for every query position `p`:
        # `tail_cnt = (p + 1) % 4`, tokens `[4*((p+1)//4) .. p]`.
        pos = torch.arange(seq_len, device=device, dtype=torch.int32)
        complete_for_q = (pos + 1) // kp  # [S]
        tail_offsets = torch.arange(tail_slots, device=device, dtype=torch.int32)  # [3]
        tail_idx = complete_for_q[:, None] * kp + tail_offsets[None, :]  # [S, 3]
        tail_idx = tail_idx.masked_fill(tail_idx > pos[:, None], -1)
        out[:, :, self.token_budget :] = tail_idx.unsqueeze(0).expand(bsz, -1, -1)

        if num_complete == 0:
            return out

        # Compress complete 4-token blocks
        usable = num_complete * kp
        k_groups = k[:, :usable].view(bsz, num_complete, kp, self.index_head_dim)
        cos_start = cos[:, :usable:kp, :]  # [B, num_complete, rotary_dim]
        sin_start = sin[:, :usable:kp, :]
        k_comp = self._compress_blocks(
            k_groups, cos_start, sin_start
        ).float()  # [B, G, D]

        q_f = q.float()  # [B, S, 4, D]
        k_budget = min(self.group_budget, num_complete)
        block_offsets = torch.arange(kp, device=device, dtype=torch.int32)  # [4]
        cand_ids = torch.arange(num_complete, device=device, dtype=torch.int32)  # [G]

        for q_start in range(0, seq_len, self._QUERY_TILE):
            q_end = min(q_start + self._QUERY_TILE, seq_len)
            # [B, T, 4, D] @ [B, 1, D, G] -> [B, T, 4, G] -> relu -> sum(head) -> [B, T, G]
            scores = torch.einsum("bthd,bgd->bthg", q_f[:, q_start:q_end], k_comp)
            scores = scores.relu().sum(dim=-2) * self.scale
            invalid = cand_ids[None, :] >= complete_for_q[q_start:q_end, None]
            scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
            top_scores, top_groups = torch.topk(scores, k_budget, dim=-1)
            top_groups = top_groups.to(torch.int32).masked_fill(
                top_scores == float("-inf"), -1
            )
            expanded = (top_groups.unsqueeze(-1) * kp + block_offsets).flatten(-2)
            expanded = torch.where(
                top_groups.repeat_interleave(kp, dim=-1) >= 0,
                expanded,
                torch.full_like(expanded, -1),
            )
            out[:, q_start:q_end, : k_budget * kp] = expanded

        return out

    @torch.compiler.disable
    @torch.no_grad()
    def forward_with_state(
        self,
        *,
        q_local: Tensor,  # [B, S_q, 4, 128]
        k_combined: Tensor,  # [B, S_kv, 128]
        cos_combined: Tensor,  # [B, S_kv, rotary_dim]
        sin_combined: Tensor,  # [B, S_kv, rotary_dim]
        state: Qwen4PrefixTreeState,
    ) -> Tensor:
        """Exact QSA selection for packed prefix-tree or CP combined KV stages."""
        bsz, q_len, _, _ = q_local.shape
        device = q_local.device
        kp = self.compress_ratio
        tail_slots = kp - 1
        total_slots = self.token_budget + tail_slots

        out = torch.full(
            (bsz, q_len, total_slots), -1, dtype=torch.int32, device=device
        )
        q_f = q_local.float()

        for row_plan in state.rows:
            b = row_plan.row_index
            if tail_slots > 0:
                out[b, : row_plan.tail_token_routes.shape[0], self.token_budget :] = (
                    row_plan.tail_token_routes
                )
            num_pools = int(row_plan.pool_token_routes.shape[0])
            if num_pools == 0:
                continue

            pool_routes = row_plan.pool_token_routes  # [P, 4] int64
            k_blocks = k_combined[b, pool_routes]  # [P, 4, 128]
            cos_start = cos_combined[b, pool_routes[:, 0]]  # [P, rotary_dim]
            sin_start = sin_combined[b, pool_routes[:, 0]]
            k_comp = self._compress_blocks(
                k_blocks, cos_start, sin_start
            ).float()  # [P, 128]

            for grp in row_plan.query_groups:
                q_rows = grp.owner_q_rows
                p_idx = grp.pool_indices
                num_cand = int(p_idx.shape[0])
                if num_cand == 0 or int(q_rows.shape[0]) == 0:
                    continue
                k_cand = k_comp[p_idx]  # [C, 128]
                k_budget = min(self.group_budget, num_cand)
                cand_routes = pool_routes[p_idx].to(torch.int32)  # [C, 4]

                num_q = int(q_rows.shape[0])
                for start in range(0, num_q, self._QUERY_TILE):
                    end = min(start + self._QUERY_TILE, num_q)
                    qr = q_rows[start:end]
                    qe = grp.q_end_ids[start:end]  # [T]
                    scores = torch.einsum("thd,cd->thc", q_f[b, qr], k_cand)
                    scores = scores.relu().sum(dim=-2) * self.scale  # [T, C]
                    invalid = grp.pool_end_ids[None, :] > qe[:, None]
                    scores = scores.masked_fill(invalid, float("-inf"))
                    top_scores, top_pos = torch.topk(scores, k_budget, dim=-1)
                    valid_mask = top_scores != float("-inf")
                    gathered = cand_routes[top_pos]  # [T, k_budget, 4]
                    gathered = gathered.masked_fill(~valid_mask.unsqueeze(-1), -1)
                    out[b, qr, : k_budget * kp] = gathered.flatten(-2)

        return out


__all__ = [
    "Qwen4PrefixTreeState",
    "Qwen4QSAIndexer",
    "Qwen4QsaQueryGroup",
    "Qwen4QsaRowPlan",
    "apply_qwen4_rope",
    "build_qwen4_context_parallel_state",
    "build_qwen4_prefix_tree_state",
    "rotate_half",
]
