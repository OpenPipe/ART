"""Compressed kpool=4 NoPE DSA indexer for GLM-5.3-Flash (`glm5_next`).

Matches `transformers 5.20.2` (`Glm5NextTextIndexer`) and `vllm 0.33.0` (`Glm5Next`
`Indexer` + `SparseAttnIndexerKpool`):
  - NoPE (`qk_rope_head_dim = 0`): no rotary embedding on indexer Q or K
  - `k_norm`: LayerNorm(`index_head_dim=128`, `eps=1e-6`)
  - Non-overlapping `index_kpool = 4` pools weighted via
    `softmax(gate_scores + index_kpool_compress_ape, dim=pool_slot)`
  - Selects `index_topk // index_kpool` (`2048 // 4 = 512`) complete visible pools,
    expands to `2048` raw token indices, and appends up to `index_kpool - 1 = 3`
    incomplete trailing tail tokens (`index_kpool_always_select_tail=True`)
  - Pads output width up to a multiple of 64 (`2051 -> 2112`) with sentinel `S` for
    `art.megatron.glm53.tilelang_nope_mla`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def aligned_kpool_topk_width(
    *, index_topk: int, index_kpool: int, tile_align: int = 64
) -> int:
    raw = int(index_topk) + max(0, int(index_kpool) - 1)
    return ((raw + tile_align - 1) // tile_align) * tile_align


class Glm5NextKpoolIndexer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 4096,
        q_lora_rank: int = 1536,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        index_kpool: int = 4,
        always_select_tail: bool = True,
    ) -> None:
        super().__init__()
        if index_topk % index_kpool != 0:
            raise ValueError(
                f"index_topk ({index_topk}) must be divisible by index_kpool ({index_kpool})."
            )
        self.hidden_size = int(hidden_size)
        self.q_lora_rank = int(q_lora_rank)
        self.n_heads = int(index_n_heads)
        self.head_dim = int(index_head_dim)
        self.index_topk = int(index_topk)
        self.index_kpool = int(index_kpool)
        self.always_select_tail = bool(always_select_tail)
        self.softmax_scale = self.head_dim**-0.5

        self.wq_b = nn.Linear(
            self.q_lora_rank, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.index_kpool, self.head_dim)
        )
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, self.hidden_size)
        )
        nn.init.normal_(self.index_kpool_compress_gate, mean=0.0, std=0.02)
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        hidden_states: Tensor,
        q_resid: Tensor,
        *,
        pad_to_tile: int | None = 64,
        sentinel: int | None = None,
    ) -> Tensor:
        """Compute causal kpool top-k indices for unpadded `[B, S, D]` sequences.

        Returns `[B, S, width]` int32 indices with invalid slots set to `-1` (or `sentinel`).
        """
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        kp = self.index_kpool

        q = self.wq_b(q_resid).view(bsz, seq_len, self.n_heads, self.head_dim)
        k_raw = self.wk(hidden_states)
        k = F.layer_norm(
            k_raw.float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            1e-6,
        ).to(q.dtype)
        gate_scores = F.linear(hidden_states, self.index_kpool_compress_gate)
        weights = F.linear(hidden_states.float(), self.weights_proj.weight.float()) * (
            self.n_heads**-0.5
        )

        n_pools = seq_len // kp
        q_pos = torch.arange(seq_len, device=device)
        if n_pools > 0:
            gk = k[:, : n_pools * kp].view(bsz, n_pools, kp, self.head_dim)
            gs = gate_scores[:, : n_pools * kp].view(bsz, n_pools, kp, self.head_dim)
            probs = (
                (gs.float() + self.index_kpool_compress_ape.float()[None, None])
                .softmax(dim=2)
                .to(k.dtype)
            )
            pool_k = (probs * gk).sum(dim=2)  # [B, n_pools, D]

            # Chunked score computation to keep workspace bounded on long sequences
            select_k = min(self.index_topk // kp, n_pools)
            pool_end = torch.arange(n_pools, device=device) * kp + (kp - 1)
            tok_ids = torch.full(
                (bsz, seq_len, select_k * kp), -1, device=device, dtype=torch.int32
            )
            offs = torch.arange(kp, device=device, dtype=torch.int32)
            q_chunk = max(
                1, min(seq_len, (16 * 1024 * 1024) // max(1, n_pools * self.n_heads))
            )
            pool_k_f = pool_k.transpose(-1, -2).float().unsqueeze(1)
            for qs in range(0, seq_len, q_chunk):
                qe = min(qs + q_chunk, seq_len)
                scores = torch.matmul(q[:, qs:qe].float(), pool_k_f)
                scores = F.relu(scores * self.softmax_scale)
                idx_scores = torch.matmul(
                    weights[:, qs:qe].unsqueeze(-2), scores
                ).squeeze(-2)
                vis = pool_end[None, :] <= q_pos[qs:qe, None]
                idx_scores = idx_scores.masked_fill(~vis[None], float("-inf"))
                sel = idx_scores.topk(select_k, dim=-1).indices
                sel_vis = vis[None].expand(bsz, -1, -1).gather(-1, sel)
                expanded = (sel.to(torch.int32).unsqueeze(-1) * kp + offs).flatten(-2)
                expanded = expanded.masked_fill(
                    ~sel_vis.unsqueeze(-1).expand(-1, -1, -1, kp).flatten(-2), -1
                )
                tok_ids[:, qs:qe] = expanded
        else:
            tok_ids = torch.empty((bsz, seq_len, 0), device=device, dtype=torch.int32)

        if self.always_select_tail and kp > 1:
            vis_cnt = q_pos + 1
            tail_cnt = vis_cnt % kp
            tail_start = vis_cnt - tail_cnt
            t_offs = torch.arange(kp - 1, device=device)
            tail_ids = (tail_start[:, None] + t_offs[None, :]).to(torch.int32)
            tail_ids = tail_ids.masked_fill(t_offs[None, :] >= tail_cnt[:, None], -1)
            tail_ids = tail_ids.unsqueeze(0).expand(bsz, -1, -1)
            out = torch.cat((tok_ids, tail_ids), dim=-1)
        else:
            out = tok_ids

        out_width = (
            aligned_kpool_topk_width(
                index_topk=self.index_topk,
                index_kpool=kp if self.always_select_tail else 1,
                tile_align=pad_to_tile,
            )
            if pad_to_tile is not None
            else self.index_topk + (kp - 1 if self.always_select_tail else 0)
        )
        if out.shape[-1] < out_width:
            out = F.pad(out, (0, out_width - out.shape[-1]), value=-1)
        elif out.shape[-1] > out_width:
            out = out[..., :out_width]
        if sentinel is not None:
            out = torch.where(out >= 0, out, torch.full_like(out, int(sentinel)))
        return out.contiguous()
