"""Qwen4 Gated DeltaNet (`Qwen4GatedDeltaNet`).

Subclasses Megatron-Core's `GatedDeltaNet` so 100% of ART's GDN prefix-tree,
HLD, FLA `chunk_gated_delta_rule`, causal_conv1d, CP all-to-all, and R3
routing-replay layout machinery works automatically, with the two Qwen4
architecture differences handled cleanly:
  1. `submodules.in_proj` is `TEColumnParallelLinear` (NO fused `input_layernorm`
     because HC-4's `attn_hyper_connection` already normalizes).
  2. `_apply_gated_norm` uses Qwen4's `Qwen4MoeTextRMSNormGated` formula:
     `(weight * rsqrt(var + eps).to(in_dtype)) * sigmoid(gate.float())` cast to `in_dtype`
     (standard `weight` with NO `1 + weight`, and **`sigmoid(gate)`** instead of `silu(gate)`!),
     executed via a single-pass fused Triton fwd+bwd kernel when `ART_QWEN4_FUSED_HC=1`.
"""

from __future__ import annotations

from typing import Any

from megatron.core.ssm.gated_delta_net import GatedDeltaNet
import torch
from torch import Tensor

from art.megatron.qwen4.hc import (
    Qwen4RMSNormGatedWeight,
    fused_rmsnorm_sigmoid_gate,
    qwen4_fused_hc_enabled,
)


class Qwen4GatedDeltaNet(GatedDeltaNet):
    """MCore `GatedDeltaNet` subclass with Qwen4 sigmoid-gated RMSNorm output."""

    _art_custom_gated_norm: bool = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._art_custom_gated_norm = True
        self._keep_fp32_parameters = ("A_log",)
        if hasattr(self, "A_log") and isinstance(self.A_log, torch.Tensor):
            setattr(self.A_log, "_keep_fp32", True)

    def _apply_gated_norm(self, x: Tensor, gate: Tensor) -> Tensor:
        """Exact HF `Qwen4MoeTextRMSNormGated`: `(w * rmsnorm(x)) * sigmoid(gate)`."""
        if (
            qwen4_fused_hc_enabled()
            and isinstance(self.out_norm, Qwen4RMSNormGatedWeight)
            and x.is_cuda
            and gate.is_cuda
            and x.shape == gate.shape
        ):
            return fused_rmsnorm_sigmoid_gate(
                x, gate, self.out_norm.weight, self.out_norm.eps
            )
        in_dtype = x.dtype
        orig_shape = x.shape
        y = self.out_norm(x.flatten(0, -2)).reshape(orig_shape)
        y = y * torch.sigmoid(gate.float())
        return y.to(in_dtype)


__all__ = ["Qwen4GatedDeltaNet"]
