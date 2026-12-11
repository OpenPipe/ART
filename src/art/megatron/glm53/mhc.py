"""Manifold-Constrained Hyper-Connections (mHC) for GLM-5.3-Flash (`glm5_next`).

Matches `transformers 5.20.2` (`Glm5NextTextHyperConnection` / `Glm5NextTextHyperHead`)
and `vllm 0.33.0` (`vllm/models/glm5next/common/model.py`):
  - `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`, `rms_norm_eps = 1e-5`
  - Layer 0 expands `[S, B, D]` -> `[S, B, 4, D]` by replication
  - Final norm collapses `[S, B, 4, D]` -> `[S, B, D]` by unweighted mean (`mean(dim=2)`)
    (unlike DeepSeek-V4 which uses a learned `hc_head` projection).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.hc_post import hc_post_fp32


def _unweighted_rms_norm(x: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype)


class Glm5NextHyperConnection(nn.Module):
    """Exact mHC pre/post stream router matching `Glm5NextTextHyperConnection`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_mult = int(hc_mult)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.hc_eps = float(hc_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = nn.Parameter(
            torch.empty(mix, self.hc_mult * self.hidden_size, dtype=torch.float32)
        )
        nn.init.normal_(self.fn, mean=0.0, std=0.02)
        self.base = nn.Parameter(torch.zeros(mix, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        for param in (self.fn, self.base, self.scale):
            setattr(param, "_keep_fp32", True)

    def pre(self, hidden_streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Collapse `[..., hc, D]` -> `(post, comb, layer_input[..., D])`."""
        dtype = hidden_streams.dtype
        hc = self.hc_mult
        leading = hidden_streams.shape[:-2]
        flat = _unweighted_rms_norm(
            hidden_streams.reshape(*leading, hc * self.hidden_size).float(),
            self.rms_norm_eps,
        )
        pre_w, post_w, comb_w = F.linear(flat, self.fn.float()).split(
            [hc, hc, hc * hc], dim=-1
        )
        pre_b, post_b, comb_b = self.base.float().split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.scale.float().unbind(0)

        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
        post = 2.0 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*leading, hc, hc) * comb_scale + comb_b.view(hc, hc)
        comb = torch.softmax(comb_logits, dim=-1) + self.hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)

        layer_input = (pre.unsqueeze(-1) * hidden_streams).sum(dim=-2).to(dtype)
        return post, comb, layer_input

    @staticmethod
    @torch.compiler.disable
    def post(
        sublayer_out: Tensor,
        residual: Tensor,
        post: Tensor,
        comb: Tensor,
    ) -> Tensor:
        """Mix sublayer output `[..., D]` back into `[..., hc, D]` streams.

        Accumulates in FP32 with FP32 `post`/`comb` and rounds once, as vLLM's
        `mhc_post_tilelang` does.
        """
        return hc_post_fp32(sublayer_out, residual, post, comb)

    @staticmethod
    def expand(hidden_states: Tensor, hc_mult: int) -> Tensor:
        """Expand `[..., D]` -> `[..., hc_mult, D]` by replication."""
        return (
            hidden_states.unsqueeze(-2)
            .expand(*hidden_states.shape[:-1], hc_mult, hidden_states.shape[-1])
            .contiguous()
        )


class Glm5NextFinalNorm(nn.Module):
    """Unweighted mean mHC collapse + RMSNorm (`eps=1e-5`) for GLM-5.3-Flash."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim == 4:
            # S, B, hc, D -> S, B, D (unweighted mean over hc axis=-2)
            hidden_states = hidden_states.mean(dim=-2)
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x.to(dtype) * self.weight.to(dtype)
