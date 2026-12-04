"""NoPE DSA-MLA + Compressed KPool Indexer (`index_kpool=4`, `D=512`) for GLM-5.3-Flash.

Implements production single-rank and Context-Parallel (`CP > 1`) prefix-tree attention
for the 11 `deepseek_sparse_attention` layers of `zai-org/GLM-5.3-Flash`:
  - NoPE (`qk_rope_head_dim = 0`, `kv_lora_rank = 512`, `qk_nope_head_dim = 256`,
    `v_head_dim = 256`, `softmax_scale = 256**-0.5`)
  - `q_a_layernorm` and `kv_a_layernorm` with `eps = 1e-5` (from `config.layernorm_epsilon`)
  - Statically absorbed frozen `kv_b_proj` (`linear_kv_up_proj`)
  - Prefix-tree & CP-exact `kpool=4 + tail` NoPE indexer using unified int64 tie-breaking
    keys `(ordered_f32_bits << 32) | (0xFFFF_FFFF - global_pool_id)` so CP=1/2/4/8 select
    identical pools & tokens
  - `context_parallel_nope_sparse_mla` over `art.megatron.glm53.tilelang_nope_mla`.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from functools import partial
from typing import Any, cast

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module, not_none
from megatron.core.utils import get_pg_size
from pydantic import BaseModel, ConfigDict
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.context_parallel.types import ArtContextParallelState
from art.megatron.glm52.cp_stage import (
    drain_stage_fetches,
    launch_remote_stage_fetches,
    launch_remote_stage_reduce,
    reduce_local_stage_rows_,
    stage_kv_rows,
)
from art.megatron.glm52.indexer import (
    _canonicalize_topk_,
    _index_score_keys,
)
from art.megatron.glm52.sparse_mla import reduce_tensor_parallel_dkv
from art.megatron.glm53 import tilelang_nope_mla
from art.megatron.glm53.kpool_indexer import aligned_kpool_topk_width
from art.megatron.prefix_tree import parse_prefix_tree

_LATENT_DIM = 512
_TOPK_TILE_ALIGN = 64
_MAX_SCORE_WORKSPACE_BYTES = 256 * 1024 * 1024
_MAX_POOL_CHUNK = 32 * 1024


class Glm53RoutedTopk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    indices: Tensor


class Glm53KpoolQueryGroup(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    owner_q_rows: Tensor  # [Q] int64 local query row indices
    q_end_ids: (
        Tensor  # [Q] int32 global causal cutoff (pool visible iff pool_end <= q_end)
    )
    pool_indices: Tensor  # [P_cand] int64 indices into local pool table
    pool_end_ids: (
        Tensor  # [P_cand] int32 global pool end id (monotonic along logical path)
    )
    pool_global_ids: Tensor  # [P_cand] int32 unique global pool id for tie-breaking


class Glm53KpoolRowPlan(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    row_index: int
    valid_tokens: int
    pool_token_routes: (
        Tensor  # [P, kp] int64 indices into [valid_tokens] (or [combined_k_rows] in CP)
    )
    tail_token_routes: (
        Tensor  # [valid_tokens, kp - 1] int32 route indices (-1 when unused)
    )
    query_groups: tuple[Glm53KpoolQueryGroup, ...]


class Glm53PrefixTreeState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    index_kpool: int = 4
    always_select_tail: bool = True
    rows: tuple[Glm53KpoolRowPlan, ...] = ()
    combined_k_rows: int = 0
    context_parallel_state: Any | None = None


def _build_logical_pools_and_tails_for_row(
    group_ids_row: Tensor,
    parent_ids_row: Tensor,
    *,
    index_kpool: int,
    always_select_tail: bool,
) -> tuple[
    list[tuple[int, ...]],
    list[int],
    dict[int, list[int]],
    list[tuple[int, int, int, tuple[int, ...]]],
    list[list[int]],
]:
    """Derive exact logical kpool definitions and per-token tails for one packed prefix-tree row.

    Returns:
      - `pool_tokens`: list of `kp`-tuples of packed token indices for every complete pool
      - `pool_end_pos`: list of logical 0-based end positions (`4p + 3`) for each pool
      - `pools_by_segment`: mapping `group_id -> list[pool_id]` of pools ending in that segment
      - `segment_info`: list of `(start, end, logical_offset, ancestor_group_ids_plus_self)` per segment
      - `tails_by_token`: per packed token `t`, list of up to `kp - 1` trailing token indices (`-1` pad)
    """
    kp = int(index_kpool)
    seq_len = int(group_ids_row.shape[0])
    parsed = parse_prefix_tree(
        group_ids=group_ids_row.unsqueeze(0),
        parent_ids=parent_ids_row.unsqueeze(0),
    )[0]
    seg_by_gid = {seg.group_id: seg for seg in parsed.segments}

    pool_tokens: list[tuple[int, ...]] = []
    pool_end_pos: list[int] = []
    pools_by_segment: dict[int, list[int]] = {}
    segment_info: list[tuple[int, int, int, tuple[int, ...]]] = []
    tail_slots = max(0, kp - 1)
    tails_by_token: list[list[int]] = [[-1] * tail_slots for _ in range(seq_len)]

    # Propagate exact logical token offsets in O(1) per segment (parents precede children).
    seg_offset: dict[int, int] = {}
    for seg in parsed.segments:
        if not seg.ancestors:
            offset = 0
        else:
            parent_seg = seg_by_gid[seg.parent_id]
            offset = seg_offset[seg.parent_id] + (parent_seg.end - parent_seg.start)
        seg_offset[seg.group_id] = offset
        chain_gids = (*seg.ancestors, seg.group_id)
        segment_info.append((seg.start, seg.end, offset, chain_gids))

        # Retrieve the last `count` packed token indices on the ancestor path before `seg.start`.
        def _ancestor_tail(
            count: int, ancestors: tuple[int, ...] = seg.ancestors
        ) -> list[int]:
            if count <= 0:
                return []
            collected: list[int] = []
            remaining = count
            for anc_gid in reversed(ancestors):
                anc = seg_by_gid[anc_gid]
                take = min(remaining, anc.end - anc.start)
                if take > 0:
                    collected = list(range(anc.end - take, anc.end)) + collected
                    remaining -= take
                if remaining == 0:
                    break
            return collected

        seg_pools: list[int] = []
        for local_i, tok in enumerate(range(seg.start, seg.end)):
            logical_pos = offset + local_i
            if (logical_pos + 1) % kp == 0:
                if local_i >= kp - 1:
                    toks = tuple(range(tok - kp + 1, tok + 1))
                else:
                    need_from_anc = kp - 1 - local_i
                    anc_toks = _ancestor_tail(need_from_anc)
                    toks = tuple(anc_toks + list(range(seg.start, tok + 1)))
                if len(toks) == kp:
                    pid = len(pool_tokens)
                    pool_tokens.append(toks)
                    pool_end_pos.append(logical_pos)
                    seg_pools.append(pid)

            if always_select_tail and tail_slots > 0:
                tail_cnt = (logical_pos + 1) % kp
                if tail_cnt > 0:
                    if local_i + 1 >= tail_cnt:
                        t_toks = list(range(tok - tail_cnt + 1, tok + 1))
                    else:
                        need_from_anc = tail_cnt - (local_i + 1)
                        t_toks = _ancestor_tail(need_from_anc) + list(
                            range(seg.start, tok + 1)
                        )
                    for slot_i, t_id in enumerate(t_toks[:tail_slots]):
                        tails_by_token[tok][slot_i] = int(t_id)
        pools_by_segment[seg.group_id] = seg_pools

    return pool_tokens, pool_end_pos, pools_by_segment, segment_info, tails_by_token


def build_glm53_prefix_tree_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    device: torch.device,
    index_kpool: int = 4,
    always_select_tail: bool = True,
) -> Glm53PrefixTreeState:
    """Precompute exact prefix-tree kpool tables once per packed batch (CP=1)."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"GLM-5.3 prefix-tree expects matching 2D group_ids/parent_ids, got {tuple(group_ids.shape)}."
        )
    kp = int(index_kpool)
    group_ids_cpu = group_ids.detach().to(device="cpu", dtype=torch.int64)
    parent_ids_cpu = parent_ids.detach().to(device="cpu", dtype=torch.int64)
    rows: list[Glm53KpoolRowPlan] = []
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
        ) = _build_logical_pools_and_tails_for_row(
            g_row, p_row, index_kpool=kp, always_select_tail=always_select_tail
        )
        pool_routes = (
            torch.tensor(pool_tokens, dtype=torch.int64, device=device)
            if pool_tokens
            else torch.empty((0, kp), dtype=torch.int64, device=device)
        )
        tail_routes = torch.tensor(tails_by_token, dtype=torch.int32, device=device)
        groups: list[Glm53KpoolQueryGroup] = []
        # Compute logical position per packed token for causal cutoff (`pool_end_pos <= q_logical_pos`)
        logical_pos_by_tok = [-1] * seq_len
        for start, end, anc_len, chain_gids in segment_info:
            seg_len = end - start
            for j in range(seg_len):
                logical_pos_by_tok[start + j] = anc_len + j
            cand_pools: list[int] = []
            for gid in chain_gids:
                cand_pools.extend(pools_by_segment.get(gid, ()))
            if not cand_pools or seg_len == 0:
                continue
            q_rows = torch.arange(start, end, dtype=torch.int64, device=device)
            q_ends = torch.tensor(
                [logical_pos_by_tok[t] for t in range(start, end)],
                dtype=torch.int32,
                device=device,
            )
            p_idx = torch.tensor(cand_pools, dtype=torch.int64, device=device)
            p_ends = torch.tensor(
                [pool_end_pos[p] for p in cand_pools],
                dtype=torch.int32,
                device=device,
            )
            p_gids = torch.tensor(cand_pools, dtype=torch.int32, device=device)
            groups.append(
                Glm53KpoolQueryGroup(
                    owner_q_rows=q_rows,
                    q_end_ids=q_ends,
                    pool_indices=p_idx,
                    pool_end_ids=p_ends,
                    pool_global_ids=p_gids,
                )
            )
        valid_tokens = int((g_row >= 0).sum().item())
        rows.append(
            Glm53KpoolRowPlan(
                row_index=row_idx,
                valid_tokens=valid_tokens,
                pool_token_routes=pool_routes,
                tail_token_routes=tail_routes,
                query_groups=tuple(groups),
            )
        )
    return Glm53PrefixTreeState(
        index_kpool=kp,
        always_select_tail=bool(always_select_tail),
        rows=tuple(rows),
        combined_k_rows=int(group_ids_cpu.shape[1]),
        context_parallel_state=None,
    )


def build_glm53_context_parallel_state(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    context_parallel_state: ArtContextParallelState,
    device: torch.device,
    index_kpool: int = 4,
    always_select_tail: bool = True,
) -> Glm53PrefixTreeState:
    """Precompute CP-exact kpool routing tables for the union of ART CP KV stages."""
    kp = int(index_kpool)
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
                f"GLM-5.3 CP stage {stage.stage_index} is missing exact token ids."
            )
        if metadata is not None:
            k_ids_cpu = metadata.k_token_indices[:k_len].to(torch.int64)
            routes_cpu = torch.arange(
                combined_k_start, combined_k_start + k_len, dtype=torch.int32
            )
            existing = route_by_global_id[k_ids_cpu]
            if bool(((existing >= 0) & (existing != routes_cpu)).any()):
                raise RuntimeError(
                    "GLM-5.3 CP stages assign one global KV id to multiple routes."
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
        raise ValueError("GLM-5.3 context parallel supports one packed row (B=1).")
    (
        pool_tokens,
        pool_end_pos,
        pools_by_segment,
        segment_info,
        tails_by_token,
    ) = _build_logical_pools_and_tails_for_row(
        group_ids_cpu[0],
        parent_ids_cpu[0],
        index_kpool=kp,
        always_select_tail=always_select_tail,
    )

    route_list = route_by_global_id.tolist()
    # Keep only pools whose tokens are all present in this rank's combined KV stages
    local_pool_routes: list[tuple[int, ...]] = []
    global_to_local_pool: dict[int, int] = {}
    for g_pid, toks in enumerate(pool_tokens):
        mapped = tuple(route_list[t] for t in toks)
        if all(r >= 0 for r in mapped):
            global_to_local_pool[g_pid] = len(local_pool_routes)
            local_pool_routes.append(mapped)

    valid_tokens = int(sum(rank_plan.local_valid_lengths))
    tail_slots = max(0, kp - 1)
    local_tail_routes = [[-1] * tail_slots for _ in range(valid_tokens)]
    for global_q, local_q in owner_q_by_global_id.items():
        if 0 <= local_q < valid_tokens:
            for slot_i, t_gid in enumerate(tails_by_token[global_q]):
                if t_gid >= 0:
                    local_tail_routes[local_q][slot_i] = route_list[t_gid]

    logical_pos_by_tok = [-1] * int(group_ids_cpu.shape[1])
    for start, end, anc_len, _chain_gids in segment_info:
        for j in range(end - start):
            logical_pos_by_tok[start + j] = anc_len + j

    groups: list[Glm53KpoolQueryGroup] = []
    for start, end, _anc_len, chain_gids in segment_info:
        owned_pairs = [
            (owner_q_by_global_id[t], logical_pos_by_tok[t])
            for t in range(start, end)
            if t in owner_q_by_global_id
        ]
        if not owned_pairs:
            continue
        owned_pairs.sort(key=lambda item: item[0])
        cand_global_pools = [
            g_pid
            for gid in chain_gids
            for g_pid in pools_by_segment.get(gid, ())
            if g_pid in global_to_local_pool
        ]
        if not cand_global_pools:
            continue
        groups.append(
            Glm53KpoolQueryGroup(
                owner_q_rows=torch.tensor(
                    [r for r, _ in owned_pairs], dtype=torch.int64, device=device
                ),
                q_end_ids=torch.tensor(
                    [p for _, p in owned_pairs], dtype=torch.int32, device=device
                ),
                pool_indices=torch.tensor(
                    [global_to_local_pool[p] for p in cand_global_pools],
                    dtype=torch.int64,
                    device=device,
                ),
                pool_end_ids=torch.tensor(
                    [pool_end_pos[p] for p in cand_global_pools],
                    dtype=torch.int32,
                    device=device,
                ),
                pool_global_ids=torch.tensor(
                    cand_global_pools, dtype=torch.int32, device=device
                ),
            )
        )

    pool_routes_t = (
        torch.tensor(local_pool_routes, dtype=torch.int64, device=device)
        if local_pool_routes
        else torch.empty((0, kp), dtype=torch.int64, device=device)
    )
    tail_routes_t = torch.tensor(local_tail_routes, dtype=torch.int32, device=device)
    row_plan = Glm53KpoolRowPlan(
        row_index=0,
        valid_tokens=valid_tokens,
        pool_token_routes=pool_routes_t,
        tail_token_routes=tail_routes_t,
        query_groups=tuple(groups),
    )
    return Glm53PrefixTreeState(
        index_kpool=kp,
        always_select_tail=bool(always_select_tail),
        rows=(row_plan,),
        combined_k_rows=combined_k_start,
        context_parallel_state=context_parallel_state,
    )


def require_glm53_state(attention_bias: Any) -> Glm53PrefixTreeState | None:
    model_state = getattr(attention_bias, "model_state", None)
    state = model_state.get("glm53") if isinstance(model_state, dict) else None
    if state is None:
        return None
    if not isinstance(state, Glm53PrefixTreeState):
        raise TypeError(f"Expected Glm53PrefixTreeState, got {type(state).__name__}.")
    return state


def _causal_fallback_state(
    *,
    batch: int,
    seq_len: int,
    device: torch.device,
    index_kpool: int,
    always_select_tail: bool,
) -> Glm53PrefixTreeState:
    group_ids = torch.zeros((batch, seq_len), dtype=torch.int64)
    parent_ids = torch.full((batch, seq_len), -1, dtype=torch.int64)
    return build_glm53_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=device,
        index_kpool=index_kpool,
        always_select_tail=always_select_tail,
    )


def _tensor(value: Any) -> Tensor:
    return value[0] if isinstance(value, tuple) else value


def _latent_rms_norm(x: Tensor, weight: Tensor, *, eps: float) -> Tensor:
    x_float = x.float()
    normalized = x_float * torch.rsqrt(x_float.square().mean(-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype)


def _combined_stage_tensor(
    local_tensor: Tensor,
    cp_state: ArtContextParallelState,
) -> tuple[Tensor, tuple[int, ...]]:
    fetches = launch_remote_stage_fetches(local_tensor, cp_state)
    parts = tuple(
        stage_kv_rows(local_tensor, stage, cp_state, fetches)
        for stage in cp_state.rank_plan.stage_plans
    )
    drain_stage_fetches(fetches)
    if not parts:
        raise RuntimeError("GLM-5.3 CP plan has no KV stages.")
    return (
        parts[0] if len(parts) == 1 else torch.cat(parts, dim=0),
        tuple(int(p.shape[0]) for p in parts),
    )


def _score_kpool_groups(
    q_row: Tensor,  # [S, H, D] bf16
    pool_k: Tensor,  # [P, D] bf16
    weights_row: Tensor,  # [S, H] fp32 (already scaled by (H*D)**-0.5)
    row_plan: Glm53KpoolRowPlan,
    *,
    select_k: int,
    index_kpool: int,
    always_select_tail: bool,
    out_width: int,
    sentinel: int,
) -> Tensor:
    """Exact bounded-workspace kpool scoring + top-k + tail append for one packed row."""
    seq_len = int(q_row.shape[0])
    device = q_row.device
    kp = int(index_kpool)
    pool_count = int(pool_k.shape[0])
    select_pools = min(select_k, pool_count)

    # Use int64 ranking keys `(ordered_f32 << 32) | (0xFFFF_FFFF - global_pool_id)`
    # for deterministic tie-breaking identical across CP=1/2/4/8.
    invalid_key = torch.iinfo(torch.int64).min
    use_triton = (
        q_row.is_cuda
        and q_row.dtype is torch.bfloat16
        and pool_k.dtype is torch.bfloat16
        and int(q_row.shape[1]) > 0
        and 128 % int(q_row.shape[1]) == 0
        and int(q_row.shape[2]) >= 16
        and (int(q_row.shape[2]) & (int(q_row.shape[2]) - 1)) == 0
    )

    if select_pools > 0 and row_plan.query_groups:
        best_local_pools = torch.full(
            (seq_len, select_pools), -1, device=device, dtype=torch.int64
        )
        max_elems = _MAX_SCORE_WORKSPACE_BYTES // torch.int64.itemsize
        for group in row_plan.query_groups:
            q_rows = group.owner_q_rows
            cand_pool_idx = group.pool_indices
            cand_k = pool_k.index_select(0, cand_pool_idx).contiguous()
            cand_end = group.pool_end_ids
            cand_gid = group.pool_global_ids
            num_q = int(q_rows.shape[0])
            num_p = int(cand_k.shape[0])
            if num_q == 0 or num_p == 0:
                continue
            k_chunk = min(num_p, _MAX_POOL_CHUNK)
            q_chunk = max(1, max_elems // max(k_chunk, 1))

            # Build global_id -> local_pool_idx lookup via dense index for selected results
            # (cand_gid fits in int32; map chunk-local positions directly using int64 key!)
            for qs in range(0, num_q, q_chunk):
                qe = min(qs + q_chunk, num_q)
                qr = q_rows[qs:qe]
                q_sub = q_row.index_select(0, qr).contiguous()
                w_sub = weights_row.index_select(0, qr).contiguous()
                q_end_sub = group.q_end_ids[qs:qe]
                best_keys = torch.full(
                    (qe - qs, select_pools),
                    invalid_key,
                    device=device,
                    dtype=torch.int64,
                )
                best_pos = torch.full(
                    (qe - qs, select_pools), -1, device=device, dtype=torch.int64
                )
                for ks in range(0, num_p, k_chunk):
                    ke = min(ks + k_chunk, num_p)
                    k_sub = cand_k[ks:ke].contiguous()
                    p_end_sub = cand_end[ks:ke]
                    if use_triton:
                        # `_index_score_keys` enforces `k_id <= q_id` and encodes
                        # `(score_bits << 32) | (0xFFFF_FFFF - k_id)`.
                        # Pass `p_end_sub` as causal cutoff; since logical `p_end_sub` is
                        # strictly unique along any ancestor+self path, tie-break by `p_end_sub`
                        # is ALSO identical across CP=1/2/4/8!
                        cand_keys = _index_score_keys(
                            q_sub, k_sub, w_sub, q_end_sub, p_end_sub
                        )
                    else:
                        dots = torch.einsum("qhd,kd->qhk", q_sub.float(), k_sub.float())
                        scores = (F.relu(dots) * w_sub.unsqueeze(-1)).sum(dim=1)
                        valid = p_end_sub[None, :] <= q_end_sub[:, None]
                        scores = scores.masked_fill(~valid, float("-inf"))
                        canon = torch.where(
                            scores == 0.0, torch.zeros_like(scores), scores
                        )
                        bits = canon.view(torch.int32).to(torch.int64) & 0xFFFF_FFFF
                        ordered = torch.where(
                            (bits >> 31) != 0,
                            (~bits) & 0xFFFF_FFFF,
                            bits ^ 0x8000_0000,
                        )
                        primary = ordered - 0x8000_0000
                        cand_keys = (primary << 32) | (
                            0xFFFF_FFFF - p_end_sub[None, :].to(torch.int64)
                        )
                        cand_keys = torch.where(valid, cand_keys, invalid_key)
                    keep = min(select_pools, ke - ks)
                    top_keys, top_idx = torch.topk(cand_keys, keep, dim=1, sorted=False)
                    top_local = cand_pool_idx[ks + top_idx]
                    top_local = torch.where(
                        top_keys == invalid_key,
                        torch.full_like(top_local, -1),
                        top_local,
                    )
                    merged_keys = torch.cat((best_keys, top_keys), dim=1)
                    merged_pos = torch.cat((best_pos, top_local), dim=1)
                    best_keys, sel = torch.topk(
                        merged_keys, select_pools, dim=1, sorted=False
                    )
                    best_pos = torch.gather(merged_pos, 1, sel)
                best_pos = torch.where(
                    best_keys == invalid_key,
                    torch.full_like(best_pos, -1),
                    best_pos,
                )
                best_local_pools.index_copy_(0, qr, best_pos)

        # Expand selected local pools -> raw token routes [seq_len, select_pools * kp]
        valid_pool = best_local_pools >= 0
        safe_pool = best_local_pools.clamp_min(0)
        expanded = row_plan.pool_token_routes[safe_pool].to(
            torch.int32
        )  # [S, P_sel, kp]
        expanded = expanded.masked_fill(~valid_pool.unsqueeze(-1), -1).flatten(1)
    else:
        expanded = torch.empty((seq_len, 0), device=device, dtype=torch.int32)

    if always_select_tail and kp > 1:
        tail = row_plan.tail_token_routes[:seq_len]
        out = torch.cat((expanded, tail), dim=-1)
    else:
        out = expanded

    if out.shape[-1] < out_width:
        out = F.pad(out, (0, out_width - out.shape[-1]), value=-1)
    elif out.shape[-1] > out_width:
        out = out[:, :out_width]
    if out.is_cuda and out.numel() > 0:
        _canonicalize_topk_(out)
    out.masked_fill_(out < 0, int(sentinel))
    return out.contiguous()


class Glm53KpoolIndexer(nn.Module):
    """Frozen NoPE `kpool=4 + tail` DSA indexer for GLM-5.3-Flash."""

    def __init__(
        self,
        config: MLATransformerConfig,
        *,
        linear_builder: Any,
        norm_builder: Any,
        tp_group: Any,
    ) -> None:
        super().__init__()
        self.config = config
        self.tp_group = tp_group
        self.heads = int(not_none(config.dsa_indexer_n_heads))
        self.head_dim = int(not_none(config.dsa_indexer_head_dim))
        self.topk = int(not_none(config.dsa_indexer_topk))
        self.index_kpool = int(getattr(config, "glm53_index_kpool", 4))
        self.always_select_tail = bool(
            getattr(config, "glm53_index_kpool_always_select_tail", True)
        )
        if self.topk % self.index_kpool != 0:
            raise ValueError(
                f"GLM-5.3 index_topk ({self.topk}) must be divisible by index_kpool ({self.index_kpool})."
            )
        linear_kwargs = {
            "config": config,
            "init_method": config.init_method,
            "bias": False,
            "skip_bias_add": False,
            "skip_weight_param_allocation": False,
            "parallel_mode": "duplicated",
        }
        self.linear_wq_b: Any = build_module(
            linear_builder,
            config.q_lora_rank,
            self.heads * self.head_dim,
            tp_comm_buffer_name="glm53_index_q",
            **linear_kwargs,
        )
        self.linear_wk: Any = build_module(
            linear_builder,
            config.hidden_size,
            self.head_dim,
            tp_comm_buffer_name="glm53_index_k",
            **linear_kwargs,
        )
        norm_config = deepcopy(config)
        norm_config.normalization = "LayerNorm"
        self.k_norm: Any = build_module(
            norm_builder,
            config=norm_config,
            hidden_size=self.head_dim,
            eps=1e-6,
        )
        self.linear_weights_proj: Any = build_module(
            linear_builder,
            config.hidden_size,
            self.heads,
            tp_comm_buffer_name="glm53_index_weights",
            **linear_kwargs,
        )
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.index_kpool, self.head_dim)
        )
        self.index_kpool_compress_gate = nn.Parameter(
            torch.zeros(self.head_dim, config.hidden_size)
        )
        self.requires_grad_(False)

    def _gather_sequence(self, tensor: Tensor) -> Tensor:
        if not self.config.sequence_parallel or get_pg_size(self.tp_group) == 1:
            return tensor
        return gather_from_sequence_parallel_region(
            tensor,
            tensor_parallel_output_grad=False,
            group=self.tp_group,
        )

    def _compress_pools(
        self,
        k_flat: Tensor,  # [K_total, D]
        gate_flat: Tensor,  # [K_total, D]
        pool_routes: Tensor,  # [P, kp]
    ) -> Tensor:
        if pool_routes.shape[0] == 0:
            return k_flat.new_empty((0, self.head_dim))
        k_p = k_flat[pool_routes]  # [P, kp, D]
        g_p = gate_flat[pool_routes]  # [P, kp, D]
        probs = (
            (g_p.float() + self.index_kpool_compress_ape.float().unsqueeze(0))
            .softmax(dim=1)
            .to(k_flat.dtype)
        )
        return (probs * k_p).sum(dim=1).contiguous()

    @torch.no_grad()
    def forward(
        self,
        hidden_states: Tensor,  # [S_sp, B, H_model]
        q_residual: Tensor,  # [S_sp, B, q_lora_rank]
        state: Glm53PrefixTreeState | None,
    ) -> Tensor | Glm53RoutedTopk:
        q = _tensor(self.linear_wq_b(q_residual)).view(
            q_residual.shape[0], q_residual.shape[1], self.heads, self.head_dim
        )
        k = _tensor(self.linear_wk(hidden_states))
        k = _tensor(apply_module(self.k_norm)(k)).to(q.dtype)
        gate = F.linear(
            hidden_states.to(self.index_kpool_compress_gate.dtype),
            self.index_kpool_compress_gate,
        ).to(q.dtype)
        weights = _tensor(self.linear_weights_proj(hidden_states)).float()

        q = self._gather_sequence(q).permute(1, 0, 2, 3).contiguous()  # [B, S, H, D]
        k = self._gather_sequence(k).permute(1, 0, 2).contiguous()  # [B, S, D]
        gate = self._gather_sequence(gate).permute(1, 0, 2).contiguous()  # [B, S, D]
        weights = (
            self._gather_sequence(weights).permute(1, 0, 2).contiguous()
        )  # [B, S, H]
        weights *= (self.heads * self.head_dim) ** -0.5

        batch, seq_len = q.shape[:2]
        if state is None:
            state = _causal_fallback_state(
                batch=batch,
                seq_len=seq_len,
                device=q.device,
                index_kpool=self.index_kpool,
                always_select_tail=self.always_select_tail,
            )

        out_width = aligned_kpool_topk_width(
            index_topk=self.topk,
            index_kpool=self.index_kpool if self.always_select_tail else 1,
            tile_align=_TOPK_TILE_ALIGN,
        )
        select_k = self.topk // self.index_kpool

        if state.context_parallel_state is not None:
            cp_state = cast(ArtContextParallelState, state.context_parallel_state)
            valid = int(sum(cp_state.rank_plan.local_valid_lengths))
            row_plan = state.rows[0]
            local_kg = torch.cat((k[0, :valid], gate[0, :valid]), dim=-1).contiguous()
            combined_kg, _ = _combined_stage_tensor(local_kg, cp_state)
            comb_k, comb_gate = combined_kg.split(self.head_dim, dim=-1)
            pool_k = self._compress_pools(comb_k, comb_gate, row_plan.pool_token_routes)
            indices = _score_kpool_groups(
                q[0, :valid].contiguous(),
                pool_k,
                weights[0, :valid].contiguous(),
                row_plan,
                select_k=select_k,
                index_kpool=self.index_kpool,
                always_select_tail=self.always_select_tail,
                out_width=out_width,
                sentinel=state.combined_k_rows,
            ).unsqueeze(0)
            return Glm53RoutedTopk(indices=indices)

        out_rows = []
        for row_idx, row_plan in enumerate(state.rows):
            pool_k = self._compress_pools(
                k[row_idx], gate[row_idx], row_plan.pool_token_routes
            )
            row_indices = _score_kpool_groups(
                q[row_idx],
                pool_k,
                weights[row_idx],
                row_plan,
                select_k=select_k,
                index_kpool=self.index_kpool,
                always_select_tail=self.always_select_tail,
                out_width=out_width,
                sentinel=seq_len,
            )
            out_rows.append(row_indices)
        return torch.stack(out_rows, dim=0)


class Glm53SparseCore(nn.Module):
    def __init__(
        self,
        *,
        config: MLATransformerConfig,
        layer_number: int,
        pg_collection: ProcessGroupCollection,
        linear_builder: Any,
        norm_builder: Any,
        **_: Any,
    ) -> None:
        super().__init__()
        self.layer_number = int(layer_number)
        self.indexer = Glm53KpoolIndexer(
            config,
            linear_builder=linear_builder,
            norm_builder=norm_builder,
            tp_group=pg_collection.tp,
        )

    def topk(
        self,
        hidden_states: Tensor,
        q_residual: Tensor,
        state: Glm53PrefixTreeState | None,
    ) -> Tensor | Glm53RoutedTopk:
        return self.indexer(hidden_states.detach(), q_residual.detach(), state)


def glm53_core_builder(linear_builder: Any, norm_builder: Any):
    return partial(
        Glm53SparseCore,
        linear_builder=linear_builder,
        norm_builder=norm_builder,
    )


class _NoPESparseMlaTp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        scale: float,
        tp_group: Any | None,
    ) -> Tensor:
        out, lse = tilelang_nope_mla.forward(
            q.contiguous(), kv.contiguous(), indices.contiguous(), float(scale)
        )
        ctx.save_for_backward(
            q.contiguous(),
            kv.contiguous(),
            indices.contiguous(),
            out.contiguous(),
            lse.contiguous(),
        )
        ctx.scale = float(scale)
        ctx.tp_group = tp_group
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output,) = cast(tuple[Tensor], grad_outputs)
        q, kv, indices, out, lse = ctx.saved_tensors
        grad_q, grad_kv = tilelang_nope_mla.backward(
            q, kv, indices, out, lse, grad_output.contiguous(), ctx.scale
        )
        grad_kv = reduce_tensor_parallel_dkv(
            grad_kv, tp_group=ctx.tp_group, dtype=kv.dtype
        )
        return grad_q, grad_kv, None, None, None


def nope_sparse_mla_tp(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    *,
    scale: float,
    tp_group: Any | None = None,
) -> Tensor:
    return _NoPESparseMlaTp.apply(
        q.contiguous(), kv.contiguous(), indices.contiguous(), float(scale), tp_group
    )


def _cp_nope_forward(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    state: Glm53PrefixTreeState,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    cp_state = cast(ArtContextParallelState, state.context_parallel_state)
    valid = int(sum(cp_state.rank_plan.local_valid_lengths))
    kv_flat = kv[0, :valid].contiguous()
    combined_kv, _ = _combined_stage_tensor(kv_flat, cp_state)
    combined_out, lse = tilelang_nope_mla.forward(
        q[:, :valid].contiguous(),
        combined_kv.unsqueeze(0),
        indices[:, :valid].contiguous(),
        float(scale),
    )
    if valid == q.shape[1]:
        return combined_out, combined_out[0], lse[0]
    output = q.new_zeros((q.shape[0], q.shape[1], q.shape[2], _LATENT_DIM))
    output[:, :valid].copy_(combined_out)
    return output, combined_out[0], lse[0]


def _cp_nope_backward(
    grad_output: Tensor,
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    global_out: Tensor,
    global_lse: Tensor,
    state: Glm53PrefixTreeState,
    scale: float,
    tp_group: Any | None,
) -> tuple[Tensor, Tensor]:
    cp_state = cast(ArtContextParallelState, state.context_parallel_state)
    valid = int(sum(cp_state.rank_plan.local_valid_lengths))
    kv_flat = kv[0, :valid].contiguous()
    dkv = torch.zeros_like(kv_flat)
    combined_kv, stage_sizes = _combined_stage_tensor(kv_flat, cp_state)
    dq, combined_dkv = tilelang_nope_mla.backward(
        q[:, :valid].contiguous(),
        combined_kv.unsqueeze(0),
        indices[:, :valid].contiguous(),
        global_out.unsqueeze(0),
        global_lse.unsqueeze(0),
        grad_output[:, :valid].contiguous(),
        float(scale),
    )
    combined_dkv = reduce_tensor_parallel_dkv(
        combined_dkv, tp_group=tp_group, dtype=kv.dtype
    )
    stage_starts = [0]
    for size in stage_sizes:
        stage_starts.append(stage_starts[-1] + size)
    reductions = []
    for stage_index in cp_state.rank_plan.backward_stage_indices:
        stage_plan = cp_state.rank_plan.stage_plans[int(stage_index)]
        start, end = stage_starts[int(stage_index) : int(stage_index) + 2]
        dkv_stage = combined_dkv[0, start:end]
        if stage_plan.is_local_stage:
            reduce_local_stage_rows_(dkv, dkv_stage, stage_plan, cp_state)
        else:
            reductions.append(
                launch_remote_stage_reduce(dkv_stage, stage_plan, cp_state, dkv)
            )
    for reduction in reductions:
        reduction.wait_post_process()
    if valid == q.shape[1]:
        return dq, dkv.unsqueeze(0)
    dq_padded, dkv_padded = torch.zeros_like(q), torch.zeros_like(kv)
    dq_padded[:, :valid].copy_(dq)
    dkv_padded[0, :valid].copy_(dkv)
    return dq_padded, dkv_padded


class _ContextParallelNoPESparseMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        kv: Tensor,
        indices: Tensor,
        state: Glm53PrefixTreeState,
        scale: float,
        tp_group: Any | None,
    ) -> Tensor:
        output, global_out, global_lse = _cp_nope_forward(q, kv, indices, state, scale)
        ctx.save_for_backward(q, kv, indices, global_out, global_lse)
        ctx.state = state
        ctx.scale = float(scale)
        ctx.tp_group = tp_group
        return output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_output,) = cast(tuple[Tensor], grad_outputs)
        q, kv, indices, global_out, global_lse = ctx.saved_tensors
        dq, dkv = _cp_nope_backward(
            grad_output,
            q,
            kv,
            indices,
            global_out,
            global_lse,
            ctx.state,
            ctx.scale,
            ctx.tp_group,
        )
        return dq, dkv, None, None, None, None


def context_parallel_nope_sparse_mla(
    q: Tensor,
    kv: Tensor,
    topk: Glm53RoutedTopk,
    state: Glm53PrefixTreeState,
    *,
    scale: float,
    tp_group: Any | None = None,
) -> Tensor:
    if q.ndim != 4 or kv.ndim != 3 or q.shape[:2] != kv.shape[:2]:
        raise ValueError("GLM-5.3 CP NoPE MLA expects q[B,S,H,512], kv[B,S,512].")
    if q.shape[0] != 1:
        raise ValueError("GLM-5.3 context parallel supports one packed row.")
    return _ContextParallelNoPESparseMla.apply(
        q.contiguous(),
        kv.contiguous(),
        topk.indices.contiguous(),
        state,
        float(scale),
        tp_group,
    )


class Glm53SelfAttention(Attention):
    """Absorbed NoPE Sparse MLA attention layer (`D=512`, `rms_norm_eps=1e-5`)."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: Any,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str = "self",
        cp_comm_type: str | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__(
            config,
            submodules,
            layer_number,
            attn_mask_type,
            attention_type,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )
        self.config: MLATransformerConfig
        self.rms_norm_eps = float(getattr(config, "layernorm_epsilon", 1e-5))
        if int(getattr(config, "qk_pos_emb_head_dim", 0)) != 0:
            raise ValueError(
                f"GLM-5.3 NoPE MLA requires qk_pos_emb_head_dim=0, got {config.qk_pos_emb_head_dim}."
            )
        dup_kwargs = {
            "parallel_mode": "duplicated",
            "skip_weight_param_allocation": False,
        }
        self.linear_q_down_proj: Any = build_module(
            submodules.linear_q_down_proj,
            config.hidden_size,
            config.q_lora_rank,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            tp_comm_buffer_name="q_down_proj",
            **dup_kwargs,
        )
        self.linear_q_up_proj: Any = build_module(
            submodules.linear_q_up_proj,
            config.q_lora_rank,
            config.num_attention_heads * config.qk_head_dim,
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="q_up_proj",
            tp_group=self.tp_group,
        )
        self.linear_kv_down_proj: Any = build_module(
            submodules.linear_kv_down_proj,
            config.hidden_size,
            config.kv_lora_rank,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            tp_comm_buffer_name="kv_down_proj",
            **dup_kwargs,
        )
        self.linear_kv_up_proj: Any = build_module(
            submodules.linear_kv_up_proj,
            config.kv_lora_rank,
            config.num_attention_heads * (config.qk_head_dim + config.v_head_dim),
            config=config,
            init_method=config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="kv_up_proj",
            tp_group=self.tp_group,
        )
        self.q_layernorm: Any = build_module(
            submodules.q_layernorm,
            config=config,
            hidden_size=config.q_lora_rank,
            eps=self.rms_norm_eps,
        )
        self.kv_layernorm: Any = build_module(
            submodules.kv_layernorm,
            config=config,
            hidden_size=config.kv_lora_rank,
            eps=self.rms_norm_eps,
        )
        self.softmax_scale = float(config.qk_head_dim) ** -0.5
        self.q_a_lora: Any = None
        self.q_b_lora: Any = None
        self.kv_a_lora: Any = None

    def get_query_key_value_tensors(self, *args: Any, **kwargs: Any):
        del args, kwargs
        raise RuntimeError("GLM-5.3 uses its absorbed NoPE sparse-MLA forward path.")

    def _gather_replicated_sequence(self, tensor: Tensor) -> Tensor:
        if not self.config.sequence_parallel or get_pg_size(self.tp_group) == 1:
            return tensor
        return gather_from_sequence_parallel_region(
            tensor,
            tensor_parallel_output_grad=False,
            group=self.tp_group,
        )

    def _column_lora_input(self, tensor: Tensor) -> Tensor:
        if get_pg_size(self.tp_group) == 1:
            return tensor
        if self.config.sequence_parallel:
            return gather_from_sequence_parallel_region(tensor, group=self.tp_group)
        return copy_to_tensor_model_parallel_region(tensor, group=self.tp_group)

    @torch.compiler.disable
    def forward(  # ty: ignore[invalid-method-override]
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        attention_bias: Any = None,
        **_: Any,
    ) -> tuple[Tensor, None]:
        del attention_mask
        state = require_glm53_state(attention_bias)
        config_cp_size = int(getattr(self.config, "context_parallel_size", 1) or 1)
        if state is None:
            if config_cp_size > 1:
                raise RuntimeError(
                    "GLM-5.3 MLA received no Glm53PrefixTreeState in attention_bias "
                    f"while context_parallel_size={config_cp_size} "
                    f"(layer={self.layer_number}, "
                    f"attention_bias={type(attention_bias).__name__}); "
                    "refusing to silently fall back to local causal MLA."
                )
            if (
                attention_bias is not None
                and getattr(attention_bias, "group_ids", None) is not None
            ):
                raise RuntimeError(
                    "GLM-5.3 MLA received a prefix-tree attention_bias without "
                    f"model_state['glm53'] (layer={self.layer_number}, "
                    f"attention_bias={type(attention_bias).__name__}); "
                    "refusing to silently fall back to plain causal MLA."
                )
        elif config_cp_size > 1 and state.context_parallel_state is None:
            raise RuntimeError(
                "GLM-5.3 MLA received a CP=1 Glm53PrefixTreeState while "
                f"context_parallel_size={config_cp_size} "
                f"(layer={self.layer_number}); refusing to run without "
                "context-parallel KV stage gathering."
            )

        q_compressed = _tensor(self.linear_q_down_proj(hidden_states))
        if self.q_a_lora is not None:
            q_compressed = q_compressed + self.q_a_lora(hidden_states)
        q_residual = _latent_rms_norm(
            q_compressed, self.q_layernorm.weight, eps=self.rms_norm_eps
        )
        q = _tensor(self.linear_q_up_proj(q_residual))
        if self.q_b_lora is not None:
            q = q + self.q_b_lora(self._column_lora_input(q_residual))

        kv_compressed = _tensor(self.linear_kv_down_proj(hidden_states))
        if self.kv_a_lora is not None:
            kv_compressed = kv_compressed + self.kv_a_lora(hidden_states)
        kv_compressed = _latent_rms_norm(
            kv_compressed, self.kv_layernorm.weight, eps=self.rms_norm_eps
        )
        kv_compressed = self._gather_replicated_sequence(kv_compressed)

        seq_len, batch = kv_compressed.shape[:2]
        heads = self.num_attention_heads_per_partition
        q_nope = q.view(seq_len, batch, heads, self.config.qk_head_dim)

        kv_weight = self.linear_kv_up_proj.weight.view(
            heads,
            self.config.qk_head_dim + self.config.v_head_dim,
            self.config.kv_lora_rank,
        )
        key_weight, value_weight = kv_weight.split(
            (self.config.qk_head_dim, self.config.v_head_dim), dim=1
        )
        q_absorbed = torch.einsum("sbhd,hdm->sbhm", q_nope, key_weight)
        core = self.core_attention
        if not isinstance(core, Glm53SparseCore):
            raise TypeError(f"Expected Glm53SparseCore, got {type(core).__name__}.")
        topk = core.topk(hidden_states, q_residual, state)

        q_absorbed = q_absorbed.permute(1, 0, 2, 3).contiguous()
        kv_absorbed = kv_compressed.permute(1, 0, 2).contiguous()
        tp_group = self.tp_group if get_pg_size(self.tp_group) > 1 else None

        if isinstance(topk, Glm53RoutedTopk):
            assert state is not None
            latent_out = context_parallel_nope_sparse_mla(
                q_absorbed,
                kv_absorbed,
                topk,
                state,
                scale=self.softmax_scale,
                tp_group=tp_group,
            )
        else:
            latent_out = nope_sparse_mla_tp(
                q_absorbed,
                kv_absorbed,
                topk,
                scale=self.softmax_scale,
                tp_group=tp_group,
            )

        value_out = torch.einsum("bshm,hdm->bshd", latent_out, value_weight)
        value_out = value_out.permute(1, 0, 2, 3).reshape(
            seq_len, batch, heads * self.config.v_head_dim
        )
        output, _bias = self.linear_proj(value_out)
        return output, None

    def backward_dw(self) -> None:
        self.linear_q_down_proj.backward_dw()
        self.linear_q_up_proj.backward_dw()
        self.linear_kv_down_proj.backward_dw()
        self.linear_proj.backward_dw()


__all__ = [
    "Glm53KpoolIndexer",
    "Glm53PrefixTreeState",
    "Glm53RoutedTopk",
    "Glm53SelfAttention",
    "Glm53SparseCore",
    "build_glm53_context_parallel_state",
    "build_glm53_prefix_tree_state",
    "context_parallel_nope_sparse_mla",
    "glm53_core_builder",
    "nope_sparse_mla_tp",
    "require_glm53_state",
]
