"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math
from typing import Any, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch

from art import dev


class FIPOConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    enabled: bool = False
    decay_rate: float | None = Field(default=32.0, gt=0)
    gamma: float | None = Field(default=None, ge=0, le=1)
    alpha: float = Field(default=1.0, ge=0)
    kl_mode: Literal["k1", "k2", "k3"] = "k1"
    clip_low: float | None = Field(default=1.0, ge=0)
    clip_high: float | None = Field(default=1.2, ge=0)
    safety_threshold: float | None = Field(default=2.0, gt=0)
    safety_min_weight: float = Field(default=0.8, ge=0, le=1)
    participation_ratio_cap: float | None = Field(default=None, gt=0)
    max_future_kl: float = Field(default=20.0, gt=0)
    chunk_size: int = Field(default=256, gt=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if (self.decay_rate is None) == (self.gamma is None):
            raise ValueError("Specify exactly one of decay_rate and gamma.")
        if (
            self.clip_low is not None
            and self.clip_high is not None
            and self.clip_low > self.clip_high
        ):
            raise ValueError("clip_low must not exceed clip_high.")
        return self

    @property
    def effective_gamma(self) -> float:
        if self.gamma is not None:
            return float(self.gamma)
        assert self.decay_rate is not None
        return 2.0 ** (-1.0 / float(self.decay_rate))

    @classmethod
    def from_train_config(cls, config: dev.TrainConfig) -> "FIPOConfig":
        enabled = config.get("fipo_enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("fipo_enabled must be a bool.")
        if not enabled:
            return cls(enabled=False)

        # Preserve explicit None overrides while letting the model supply defaults.
        options = {
            name: config.get(key)
            for name in cls.model_fields
            if (key := f"fipo_{name}") in config
        }
        if config.get("fipo_gamma") is not None:
            if config.get("fipo_decay_rate") is not None:
                raise ValueError(
                    "Specify either 'fipo_gamma' or 'fipo_decay_rate', not both."
                )
            options["decay_rate"] = None
        return cls.model_validate(options)

    def to_train_config(self) -> dev.TrainConfig:
        return cast(
            dev.TrainConfig,
            {f"fipo_{key}": value for key, value in self.model_dump().items()},
        )


def _compute_dtype(values: torch.Tensor) -> torch.dtype:
    return torch.float64 if values.dtype == torch.float64 else torch.float32


def _check_shapes(values: torch.Tensor, **tensors: torch.Tensor | None) -> None:
    if values.ndim != 2:
        raise ValueError("Expected a 2D tensor with shape [batch, sequence].")
    for name, tensor in tensors.items():
        if tensor is not None and tensor.shape != values.shape:
            raise ValueError(f"{name} must have shape {tuple(values.shape)}.")


def compute_per_token_kl(
    logprob_diff: torch.Tensor,
    *,
    kl_mode: Literal["k1", "k2", "k3"] = "k1",
    log_ratio_bound: float = 20.0,
) -> torch.Tensor:
    """Estimate policy drift from current minus old log probabilities."""
    if (
        not isinstance(log_ratio_bound, (float, int))
        or isinstance(log_ratio_bound, bool)
        or not math.isfinite(log_ratio_bound)
        or log_ratio_bound <= 0
    ):
        raise ValueError("log_ratio_bound must be positive and finite.")
    with torch.autocast(device_type=logprob_diff.device.type, enabled=False):
        dtype = _compute_dtype(logprob_diff)
        bound = min(log_ratio_bound, torch.finfo(dtype).max)
        delta = logprob_diff.to(dtype).clamp(-bound, bound)
        match kl_mode:
            case "k1":
                return delta
            case "k2":
                return 0.5 * delta * delta
            case "k3":
                return (torch.expm1(delta) - delta).clamp_min(0.0)
            case _:
                raise ValueError(f"Unknown kl_mode: {kl_mode!r}")


def compute_discounted_future_kl(
    values: torch.Tensor,
    assistant_mask: torch.Tensor,
    *,
    group_ids: torch.Tensor | None = None,
    decay_rate: float | None = 32.0,
    gamma: float | None = None,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Inclusive discounted suffix sums, resetting only at trajectory boundaries."""
    config = FIPOConfig(decay_rate=decay_rate, gamma=gamma, chunk_size=chunk_size)
    _check_shapes(
        values,
        assistant_mask=assistant_mask,
        group_ids=group_ids,
        participation_mask=participation_mask,
    )
    active = assistant_mask > 0
    contrib = (
        active if participation_mask is None else active & (participation_mask > 0)
    )
    with torch.autocast(device_type=values.device.type, enabled=False):
        return _discounted_scan(values, active, contrib, group_ids, config)


def _discounted_scan(
    values: torch.Tensor,
    active: torch.Tensor,
    contrib: torch.Tensor,
    group_ids: torch.Tensor | None,
    config: FIPOConfig,
) -> torch.Tensor:
    batch_size, seq_len = values.shape
    device = values.device
    dtype = _compute_dtype(values)
    delta = torch.where(contrib, values, 0.0).to(dtype)
    if config.gamma == 0.0 or values.numel() == 0:
        return torch.where(active, delta, 0.0)
    if config.gamma is None:
        assert config.decay_rate is not None
        # Avoid 0 * -inf on the diagonal for subnormal half-lives.
        log_gamma = max(-math.log(2.0) / config.decay_rate, -torch.finfo(dtype).max)
    else:
        log_gamma = math.log(config.gamma)

    block = min(config.chunk_size, seq_len)
    positions = torch.arange(block, device=device, dtype=dtype)
    distance = positions.unsqueeze(0) - positions.unsqueeze(1)
    decay = (distance.clamp_min(0) * log_gamma).exp().triu()
    tail_pow = ((block - positions) * log_gamma).exp()

    # IDs are categorical, including zero. A repeated ID after a separator starts
    # a new run even when the separator contains no trainable tokens.
    run_ids = None
    if group_ids is not None:
        if seq_len == 1:
            run_ids = torch.zeros((batch_size, 1), device=device, dtype=torch.int64)
        else:
            boundaries = (group_ids[:, 1:] != group_ids[:, :-1]).to(torch.int64)
            run_ids = torch.nn.functional.pad(boundaries.cumsum(dim=1), (1, 0), value=0)

    result = torch.empty_like(delta)
    carry = delta.new_zeros(batch_size)
    carry_run_id = (
        torch.full((batch_size,), -1, device=device, dtype=torch.int64)
        if run_ids is not None
        else None
    )
    for end in range(seq_len, 0, -block):
        start = max(0, end - block)
        width = end - start
        kernel = decay[:width, :width]
        tail = carry.unsqueeze(1) * tail_pow[-width:]
        if run_ids is None:
            local = torch.matmul(delta[:, start:end], kernel.transpose(0, 1))
            chunk = local + tail
        else:
            assert carry_run_id is not None
            chunk_runs = run_ids[:, start:end]
            same_run = chunk_runs.unsqueeze(2) == chunk_runs.unsqueeze(1)
            kernel = torch.where(same_run, kernel.unsqueeze(0), 0.0)
            local = torch.bmm(kernel, delta[:, start:end].unsqueeze(-1)).squeeze(-1)
            carry_valid = chunk_runs == carry_run_id.unsqueeze(1)
            chunk = local + torch.where(carry_valid, tail, 0.0)
            carry_run_id = chunk_runs[:, 0]
        # Keep the unmasked carry so gaps count toward the discount distance.
        carry = chunk[:, 0]
        result[:, start:end] = chunk
    return torch.where(active, result, 0.0)


class FIPODiagnostics(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    future_kl_sum: torch.Tensor
    influence_weight_sum: torch.Tensor
    clipped_count: torch.Tensor
    safety_triggered_count: torch.Tensor
    participating_count: torch.Tensor
    token_count: torch.Tensor

    def _vector(self) -> torch.Tensor:
        return (
            torch.stack(
                [
                    self.future_kl_sum,
                    self.influence_weight_sum,
                    self.clipped_count,
                    self.safety_triggered_count,
                    self.participating_count,
                    self.token_count,
                ]
            )
            .detach()
            .float()
        )

    def to_metrics(self, *, group: Any | None = None) -> dict[str, float]:
        return _metrics(self._vector(), group)


class FIPODiagnosticsAccumulator(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    totals: torch.Tensor | None = None

    def add(self, diagnostics: FIPODiagnostics | None) -> None:
        if diagnostics is None:
            return
        vector = diagnostics._vector()
        self.totals = (
            vector if self.totals is None else (self.totals + vector).nan_to_num()
        )

    def to_metrics(self, *, group: Any | None = None) -> dict[str, float]:
        if self.totals is None:
            return {}
        # all_reduce operates in place. Keep local totals for subsequent reports.
        return _metrics(
            self.totals.clone() if group is not None else self.totals, group
        )


def _metrics(vector: torch.Tensor, group: Any | None) -> dict[str, float]:
    if group is not None:
        torch.distributed.all_reduce(vector, group=group)  # ty: ignore[possibly-missing-attribute]
        vector.nan_to_num_()
    future, influence, clipped, triggered, participating, count = vector.tolist()
    denom = max(count, 1.0)
    return {
        "loss/fipo_future_kl_mean": future / denom,
        "loss/fipo_influence_weight_mean": influence / denom,
        "loss/fipo_clipped_token_fraction": clipped / denom,
        "loss/fipo_safety_keep_ratio": 1.0 - triggered / denom,
        "loss/fipo_participating_token_fraction": participating / denom,
    }


def _diagnostic_sum(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Narrow only after summation so large signed contributions can cancel.
    limit = torch.finfo(torch.float32).max
    total = torch.where(mask, values, 0.0).sum(dtype=_compute_dtype(values))
    return total.clamp(-limit, limit).float()


@torch.no_grad()
def compute_fipo_influence(
    logprob_diff: torch.Tensor,
    prob_ratio: torch.Tensor,
    advantages: torch.Tensor,
    assistant_mask: torch.Tensor,
    config: FIPOConfig,
    *,
    group_ids: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    log_ratio_bound: float | None = None,
    policy_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, FIPODiagnostics]:
    """Return detached token multipliers and statistics over loss-bearing tokens."""
    if not logprob_diff.is_floating_point():
        raise ValueError("logprob_diff must be a floating-point tensor.")
    _check_shapes(
        logprob_diff,
        prob_ratio=prob_ratio,
        advantages=advantages,
        assistant_mask=assistant_mask,
        group_ids=group_ids,
        weights=weights,
    )
    with torch.autocast(device_type=logprob_diff.device.type, enabled=False):
        active = assistant_mask > 0
        safe_ratio = torch.where(active, prob_ratio, 0.0)
        safe_advantages = torch.where(active, advantages, 0.0)
        participating = active
        if config.participation_ratio_cap is not None:
            participating = active & (safe_ratio <= config.participation_ratio_cap)

        bound = 20.0 if log_ratio_bound is None else log_ratio_bound
        per_token_kl = compute_per_token_kl(
            torch.where(participating, logprob_diff, 0.0),
            kl_mode=config.kl_mode,
            log_ratio_bound=bound,
        )
        if bound > 20.0:
            # Custom bounds can overflow k2/k3. Even masked matrix entries
            # would then contribute 0 * inf across packed run boundaries.
            limit = torch.finfo(per_token_kl.dtype).max / (per_token_kl.size(1) + 1)
            per_token_kl = per_token_kl.clamp(-limit, limit)
        future_kl = _discounted_scan(
            per_token_kl, active, participating, group_ids, config
        )
        out_dtype = logprob_diff.dtype
        # Packed old logprobs may promote the difference beyond the policy's
        # gradient dtype. Leave headroom for the surrogate's other factors.
        target_max = min(
            torch.finfo(out_dtype).max, torch.finfo(policy_dtype or out_dtype).max
        )
        upper = min(config.max_future_kl, 0.5 * math.log(target_max))
        dtype_max = torch.finfo(future_kl.dtype).max
        scaled = min(config.alpha, dtype_max) * future_kl
        raw = scaled.clamp(-min(config.max_future_kl, dtype_max), upper).exp()
        weight = raw
        if config.clip_low is not None:
            weight = weight.clamp_min(min(config.clip_low, target_max))
        if config.clip_high is not None:
            weight = weight.clamp_max(min(config.clip_high, target_max))
        clipped = active & (weight != raw)

        triggered = torch.zeros_like(active)
        if config.safety_threshold is not None:
            triggered = (
                active & (safe_advantages < 0) & (safe_ratio > config.safety_threshold)
            )
            weight = torch.where(
                triggered, weight.clamp(config.safety_min_weight, 1.0), weight
            )
        weight = torch.where(active, weight, 1.0).to(out_dtype)
        diag_mask = active if weights is None else active & (weights != 0)
        diagnostics = FIPODiagnostics(
            future_kl_sum=_diagnostic_sum(future_kl, diag_mask),
            influence_weight_sum=_diagnostic_sum(weight, diag_mask),
            clipped_count=(clipped & diag_mask).sum(dtype=torch.float32),
            safety_triggered_count=(triggered & diag_mask).sum(dtype=torch.float32),
            participating_count=(participating & diag_mask).sum(dtype=torch.float32),
            token_count=diag_mask.sum(dtype=torch.float32),
        )
        return weight, diagnostics
