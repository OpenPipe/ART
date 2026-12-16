"""Kimi Delta Attention (KDA) linear-attention layer for GLM-5.3-Flash (`glm5_next`).

Matches `transformers 5.20.2` (`Glm5NextTextLinearAttention`) and `vllm 0.33.0`
(`vllm/models/glm5next/common/kda.py`):
  - Separate `q_proj`, `k_proj`, `v_proj` (`4096 -> 8192`) + channel-independent
    depthwise `q_conv1d`, `k_conv1d`, `v_conv1d` (`kernel_size=4`, SiLU activation)
  - Bounded safe forget gate: `g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))`
    with `lower_bound = -5.0` computed fused inside `fla.ops.kda.chunk_kda`
  - Input gate: `beta = sigmoid(b_proj(x))`
  - Output gated RMSNorm (`o_norm`, `eps = 1e-5`, **sigmoid** activation — NOT SiLU!)
    gated by `g_b(g_a(x))`, followed by `o_proj` (`8192 -> 4096`).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

# FLA 0.5.0's safe_gate fast path scales each 16-token tile around a
# midpoint gate. That scale depends on future tokens and does not cancel
# after rounding. Use token-parallel differences of causal gates instead.
# lower_bound independently selects GLM's bounded sigmoid in both passes.
FLA_SAFE_GATE = False


def validated_gate_lower_bound(value: float) -> float:
    # Keep GLM's existing configuration range even though only FLA's
    # midpoint fast path requires it for numerical stability.
    if not -5.0 <= value < 0.0:
        raise ValueError("GLM-5.3 KDA gate lower bound must be in [-5, 0).")
    return value


class Glm5NextKdaAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 4096,
        num_heads: int = 64,
        head_dim: int = 128,
        conv_kernel_size: int = 4,
        gate_lower_bound: float = -5.0,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.qkv_dim = self.num_heads * self.head_dim
        self.conv_kernel_size = int(conv_kernel_size)
        self.gate_lower_bound = validated_gate_lower_bound(float(gate_lower_bound))
        self.rms_norm_eps = float(rms_norm_eps)

        self.q_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.qkv_dim, bias=False)

        self.q_conv1d = nn.Conv1d(
            self.qkv_dim,
            self.qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.k_conv1d = nn.Conv1d(
            self.qkv_dim,
            self.qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.v_conv1d = nn.Conv1d(
            self.qkv_dim,
            self.qkv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.qkv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )

        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.qkv_dim, dtype=torch.float32))
        setattr(self.A_log, "_keep_fp32", True)
        setattr(self.dt_bias, "_keep_fp32", True)

        self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_dim))
        self.o_proj = nn.Linear(self.qkv_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        cu_seqlens: Tensor | None = None,
        initial_state: Tensor | None = None,
        output_final_state: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        from fla.ops.kda import chunk_kda

        bsz, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        mixed = torch.cat((q, k, v), dim=-1).transpose(1, 2)
        conv_w = torch.cat(
            (self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight), dim=0
        )
        mixed = (
            F.silu(
                F.conv1d(
                    mixed.to(conv_w.dtype),
                    conv_w,
                    padding=self.conv_kernel_size - 1,
                    groups=3 * self.qkv_dim,
                )[:, :, :seq_len]
            )
            .to(dtype)
            .transpose(1, 2)
        )
        q, k, v = mixed.split(self.qkv_dim, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim)

        g_raw = self.f_b_proj(self.f_a_proj(hidden_states)).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        beta = torch.sigmoid(self.b_proj(hidden_states).float()).to(dtype)

        core_out, final_state = chunk_kda(
            q,
            k,
            v,
            g_raw,
            beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=FLA_SAFE_GATE,
            lower_bound=self.gate_lower_bound,
            cu_seqlens=cu_seqlens,
        )

        gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(
            bsz, seq_len, self.num_heads, self.head_dim
        )
        cf = core_out.float()
        cf = (
            cf
            * torch.rsqrt(cf.square().mean(-1, keepdim=True) + self.rms_norm_eps)
            * self.o_norm_weight.float()
        )
        out = (
            (cf * torch.sigmoid(gate.float()))
            .to(dtype)
            .reshape(bsz, seq_len, self.qkv_dim)
        )
        return self.o_proj(out), final_state
