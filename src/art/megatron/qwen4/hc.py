"""Qwen4 normalization and HC-4 gated residual modules.

Matches HuggingFace `transformers==5.26.0` `Qwen4MoeTextRMSNorm`,
`Qwen4MoeTextRMSNormGated`, and `Qwen4MoeTextGatedResidual` bit-for-bit:
  - `Qwen4RMSNorm`: zero-centered `(1 + weight)` scaling with optional
    `group_size` (used with `group_size=2048` on `8192`-dim HC-4/PLE tensors
    and `group_size=None` on Q/K/indexer norms).
  - `Qwen4RMSNormGatedWeight`: standard `weight` scaling (NO `1 + weight`;
    initialized to ones) used by GDN's sigmoid-gated output norm.
  - `Qwen4GatedResidual`: HC-4 (`hc_count=4`, `hc_lowrank=256`) pre-block
    stream mixer + injection weight generator (`use_combine=True`) and final
    stream collapse (`use_combine=False`, `Qwen4FinalMixer`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from megatron.core.transformer.module import MegatronModule as _BaseFinalMixerModule
    from megatron.core.transformer.transformer_config import TransformerConfig
else:
    try:
        from megatron.core.transformer.module import (
            MegatronModule as _BaseFinalMixerModule,
        )
    except ImportError:
        _BaseFinalMixerModule = nn.Module
    TransformerConfig = Any


class Qwen4RMSNorm(nn.Module):
    """Zero-centered RMSNorm (`(1 + weight)`) with optional grouped variance."""

    def __init__(
        self,
        hidden_size: int,
        *,
        group_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.group_size = None if group_size is None else int(group_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hidden_size))
        if self.group_size is not None and self.hidden_size % self.group_size != 0:
            raise ValueError(
                f"Qwen4RMSNorm hidden_size ({self.hidden_size}) must be divisible "
                f"by group_size ({self.group_size})."
            )

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        x_float = x.float()
        if self.group_size is not None:
            orig_shape = x_float.shape
            num_groups = orig_shape[-1] // self.group_size
            grouped = x_float.reshape(*orig_shape[:-1], num_groups, self.group_size)
            normed = self._norm(grouped).reshape(orig_shape)
        else:
            normed = self._norm(x_float)
        return (normed * (1.0 + self.weight.float())).type_as(x)


class Qwen4RMSNormGatedWeight(nn.Module):
    """Standard non-zero-centered RMSNorm weight holder for Qwen4 GDN output norm.

    HuggingFace `Qwen4MoeTextRMSNormGated` computes:
        `(weight * rsqrt(var + eps).to(in_dtype)) * sigmoid(gate.float())` cast to `in_dtype`
    with `weight` initialized to ones (NOT `1 + weight`).
    """

    def __init__(
        self,
        config: Any = None,
        hidden_size: int = 128,
        eps: float = 1e-6,
        **_: Any,
    ) -> None:
        super().__init__()
        del config
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.zero_centered_gamma = False
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        in_dtype = x.dtype
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(in_dtype) * normed.to(in_dtype)


@torch.compiler.disable
def expand_hc_streams(hidden_states: Tensor, hc_count: int = 4) -> Tensor:
    """Expand `[S, B, H]` embeddings into `[S, B, hc_count, H]` HC-4 streams."""
    return (
        hidden_states.unsqueeze(-2)
        .expand(*hidden_states.shape[:-1], hc_count, hidden_states.shape[-1])
        .contiguous()
    )


@torch.compiler.disable
def apply_hc_inject(
    hyper_streams: Tensor,
    sublayer_output: Tensor,
    injection_weights: Tensor,
) -> Tensor:
    """Inject `[S, B, H]` sublayer output into `[S, B, hc_count, H]` streams."""
    if hyper_streams.shape[:-2] != sublayer_output.shape[:-1]:
        raise ValueError(
            f"HC inject shape mismatch: hyper_streams={tuple(hyper_streams.shape)}, "
            f"sublayer_output={tuple(sublayer_output.shape)}"
        )
    return hyper_streams + sublayer_output.unsqueeze(-2) * injection_weights.unsqueeze(
        -1
    )


class Qwen4GatedResidual(nn.Module):
    """HC-4 gated residual mixer matching `Qwen4MoeTextGatedResidual`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        eps: float = 1e-6,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        self.use_combine = bool(use_combine)
        hc_hidden_size = self.hc_count * self.hidden_size

        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, self.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            self.hc_lowrank, hc_hidden_size, bias=False
        )
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False)
            if self.use_combine
            else None
        )

    @torch.compiler.disable
    def forward(self, hyper_streams: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        """Mix `[..., hc_count, H]` (or `[..., hc_count*H]`) streams into `[..., H]`."""
        if hyper_streams.ndim >= 2 and hyper_streams.shape[-1] == self.hidden_size:
            hyper_flat = hyper_streams.flatten(-2)
        else:
            hyper_flat = hyper_streams

        if hyper_flat.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected {self.hc_count * self.hidden_size} hyper-connection features, "
                f"got {hyper_flat.shape[-1]}."
            )

        hyper_normed = self.hc_norm(hyper_flat)
        mix = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (
            mix * hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)

        if not self.use_combine:
            return mixed

        assert self.block_inject_weight is not None
        injection = 2.0 * torch.sigmoid(
            self.block_inject_weight(hyper_normed) / self.hc_count
        )
        return mixed, injection


class Qwen4FinalMixer(_BaseFinalMixerModule):
    """Final HC-4 stream collapse (`decoder.final_layernorm` -> `hyper_connection_mixer`).

    Matches Megatron `TransformerBlock`'s `(config, hidden_size, eps)` constructor
    signature while preserving exact `hc_norm`, `input_mix_weight_down`, and
    `input_mix_weight_up` parameter names for direct HF bridge mapping.
    """

    def __init__(
        self,
        config: TransformerConfig,
        hidden_size: int,
        eps: float,
    ) -> None:
        if _BaseFinalMixerModule is nn.Module:
            nn.Module.__init__(self)
            self.config = config
        else:
            super().__init__(config=config)
        hc_count = int(getattr(config, "qwen4_hc_count", 4))
        hc_lowrank = int(getattr(config, "qwen4_hc_lowrank", 256))
        self.hidden_size = int(hidden_size)
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        hc_hidden_size = hc_count * self.hidden_size

        self.hc_norm = Qwen4RMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=float(eps),
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(hc_lowrank, hc_hidden_size, bias=False)

    @torch.compiler.disable
    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim == 4:
            hyper_flat = hidden_states.flatten(-2)
        elif hidden_states.shape[-1] == self.hidden_size:
            hyper_flat = hidden_states.repeat(
                *([1] * (hidden_states.ndim - 1)), self.hc_count
            )
        else:
            hyper_flat = hidden_states

        hyper_normed = self.hc_norm(hyper_flat)
        mix = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        return (
            mix * hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)


__all__ = [
    "Qwen4FinalMixer",
    "Qwen4GatedResidual",
    "Qwen4RMSNorm",
    "Qwen4RMSNormGatedWeight",
    "apply_hc_inject",
    "expand_hc_streams",
]
