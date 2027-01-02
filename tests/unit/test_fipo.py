"""CPU references and integration tests for Future-KL advantage modulation."""

import math
import random
from typing import Literal, cast
from unittest.mock import Mock, patch

from pydantic import ValidationError
import pytest
import torch

from art import Trajectory, dev
from art.fipo import (
    FIPOConfig,
    FIPODiagnostics,
    FIPODiagnosticsAccumulator,
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_per_token_kl,
)
from art.loss import AlignedLossInputs, Loss, LossInputs, loss_fn
from art.megatron.context_parallel.loss_inputs import ContextParallelLossInputs
from art.megatron.runtime.specs import ExperimentalTrainConfig
from art.preprocessing.pack import packed_tensors_from_tokenized_results
from art.preprocessing.tokenize import TokenizedResult

Level = Literal["token", "sequence", "average", "geometric_average"]
Reduction = Literal["mean", "sum"]
Mode = Literal["k1", "k2", "k3"]
LEVELS = ("token", "sequence", "average", "geometric_average")
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
CHUNKS = (1, 2, 3, 5, 7, 16, 64, 256)


def _matrix_reference(
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    groups: torch.Tensor | None = None,
    participation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct each row of the full kernel, stopping at the first ID change."""
    batch, length = values.shape
    kernel = torch.zeros(batch, length, length, dtype=torch.float64)
    for b in range(batch):
        ids = groups[b].tolist() if groups is not None else [0] * length
        for i in range(length):
            for j in range(i, length):
                if ids[j] != ids[i]:
                    break
                kernel[b, i, j] = gamma ** (j - i)
    contrib = mask > 0
    if participation is not None:
        contrib = contrib & participation
    delta = torch.where(contrib, values.double(), 0.0)
    sums = (kernel * delta[:, None, :]).sum(-1)
    return torch.where(mask > 0, sums, 0.0)


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("gamma", [0.0, 0.72, 1.0])
def test_suffix_matrix_parity(chunk_size: int, packed: bool, gamma: float) -> None:
    values = torch.randn(
        4, 13, generator=torch.Generator().manual_seed(11), dtype=torch.float64
    )
    mask = torch.tensor(
        [
            [1] * 13,
            [1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0],
            [0] * 13,
        ]
    )
    groups = (
        torch.tensor(
            [
                [0] * 13,
                [5, 5, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, -1],
                [1, 1, 1, -1, 1, 1, 2, 2, 1, 1, -1, -1, -1],
                [-1] * 13,
            ]
        )
        if packed
        else None
    )
    actual = compute_discounted_future_kl(
        values,
        mask,
        group_ids=groups,
        decay_rate=None,
        gamma=gamma,
        chunk_size=chunk_size,
    )
    expected = _matrix_reference(values, mask, gamma, groups)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize(
    "ids",
    [
        [5, 5, 2, 2, 0, 0],
        [1, 1, 2, 2, 1, 1],
        [1, 1, -1, -1, 1, 1],
        [0, 0, -1, -1, 0, 0],
    ],
)
def test_separate_runs_cannot_influence_each_other(
    ids: list[int], chunk_size: int
) -> None:
    groups = torch.tensor([ids])
    mask = groups >= 0
    values = torch.arange(1, 7).float()[None]

    def scan(x: torch.Tensor) -> torch.Tensor:
        return compute_discounted_future_kl(
            x, mask, group_ids=groups, gamma=0.5, decay_rate=None, chunk_size=chunk_size
        )

    actual = scan(values)
    assert torch.equal(actual[:, :2], torch.tensor([[2.0, 2.0]]))
    assert torch.equal(actual[:, 4:], torch.tensor([[8.0, 6.0]]))
    for perturbation in (1000.0, -1000.0):
        other = values.clone()
        other[:, 2:] += perturbation
        assert torch.equal(scan(other)[:, :2], actual[:, :2])


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 8])
def test_gap_counts_toward_token_distance(chunk_size: int) -> None:
    values = torch.tensor([[1.0, math.nan, math.inf, -math.inf, 16.0]])
    mask = torch.tensor([[1, 0, 1, -1, 1]])
    actual = compute_discounted_future_kl(
        values,
        mask,
        group_ids=torch.zeros_like(mask),
        participation_mask=torch.tensor([[True, True, False, True, True]]),
        decay_rate=1.0,
        chunk_size=chunk_size,
    )
    assert torch.equal(actual, torch.tensor([[2.0, 0.0, 4.0, 0.0, 16.0]]))


@pytest.mark.parametrize("shape", [(0, 8), (2, 0), (0, 0), (2, 1), (2, 9)])
@pytest.mark.parametrize("packed", [True, False])
def test_empty_and_all_padding(shape: tuple[int, int], packed: bool) -> None:
    values = torch.full(shape, math.nan, dtype=torch.float16)
    mask = torch.zeros(shape, dtype=torch.bool)
    groups = torch.full(shape, -1) if packed else None
    actual = compute_discounted_future_kl(values, mask, group_ids=groups)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, torch.zeros(shape))
    weight, diag = compute_fipo_influence(
        values, values, values, mask, FIPOConfig(enabled=True), group_ids=groups
    )
    assert torch.equal(weight, torch.ones_like(values))
    assert diag.to_metrics() == _EMPTY_METRICS


def test_single_token_rows_are_selected_only_by_mask() -> None:
    values = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    groups = torch.tensor([[0], [-1], [2], [0]])
    mask = torch.tensor([[1], [1], [1], [0]])
    assert torch.equal(
        compute_discounted_future_kl(values, mask, group_ids=groups), values * mask
    )


@pytest.mark.parametrize("length", [4096, 8192])
@pytest.mark.parametrize("packed", [False, True])
def test_long_context_against_recurrence(length: int, packed: bool) -> None:
    generator = torch.Generator().manual_seed(length)
    values = torch.randn(1, length, generator=generator, dtype=torch.float64)
    mask = torch.rand(1, length, generator=generator) > 0.3
    groups = torch.arange(length)[None] // 1027 if packed else None
    ids = groups[0].tolist() if groups is not None else [0] * length
    expected = [0.0] * length
    delta = values[0].tolist()
    active = mask[0].tolist()
    carry = 0.0
    gamma = 2.0 ** (-1.0 / 32.0)
    for i in reversed(range(length)):
        if i + 1 < length and ids[i] != ids[i + 1]:
            carry = 0.0
        carry = gamma * carry + (delta[i] if active[i] else 0.0)
        if active[i]:
            expected[i] = carry
    actual = compute_discounted_future_kl(values, mask, group_ids=groups)
    torch.testing.assert_close(
        actual, torch.tensor([expected], dtype=values.dtype), atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("half_life", [5e-324, 1e-300, 1.0, 32.0, 1e9])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_half_life_matches_direct_gamma(half_life: float, dtype: torch.dtype) -> None:
    values = torch.tensor([[2.0, 3.0, -1.0, 0.5]], dtype=dtype)
    mask = torch.ones_like(values)
    gamma = 2.0 ** (-1.0 / half_life)
    assert FIPOConfig(decay_rate=half_life).effective_gamma == gamma
    assert FIPOConfig(decay_rate=None, gamma=gamma).effective_gamma == gamma
    actual = compute_discounted_future_kl(
        values, mask, decay_rate=half_life, chunk_size=3
    )
    direct = compute_discounted_future_kl(values, mask, decay_rate=None, gamma=gamma)
    torch.testing.assert_close(actual, direct)
    torch.testing.assert_close(actual, _matrix_reference(values, mask, gamma).to(dtype))


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_kl_estimators_under_autocast(mode: Mode, dtype: torch.dtype) -> None:
    delta = torch.tensor([[-30.0, -0.25, 0, 0.5, 30.0]], dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        kl = compute_per_token_kl(delta, kl_mode=mode, log_ratio_bound=2.0)
        future = compute_discounted_future_kl(kl, torch.ones_like(kl))
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    bounded = torch.tensor([[-2.0, -0.25, 0, 0.5, 2.0]], dtype=expected_dtype)
    expected = {
        "k1": bounded,
        "k2": bounded.square() / 2,
        "k3": bounded.exp() - 1 - bounded,
    }[mode]
    torch.testing.assert_close(kl, expected)
    assert future.dtype == expected_dtype
    torch.testing.assert_close(
        future,
        _matrix_reference(expected, torch.ones_like(kl), 2 ** (-1 / 32)).to(
            expected_dtype
        ),
    )


def test_k3_small_delta_is_nonnegative_and_accurate() -> None:
    values = torch.tensor([-1e-5, 0, 1e-5], dtype=torch.float64)
    expected = values.square() / 2 + values**3 / 6 + values**4 / 24
    actual = compute_per_token_kl(values, kl_mode="k3")
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=0)
    assert (compute_per_token_kl(values.float(), kl_mode="k3") >= 0).all()


@pytest.mark.parametrize("bound", [True, False, 0, -1, math.nan, math.inf, -math.inf])
def test_invalid_log_ratio_bound(bound: float) -> None:
    with pytest.raises(ValueError, match="log_ratio_bound"):
        compute_per_token_kl(torch.ones(1), log_ratio_bound=bound)


def test_unknown_estimator() -> None:
    with pytest.raises(ValueError, match="kl_mode"):
        compute_per_token_kl(torch.ones(1), kl_mode=cast(Mode, "k4"))


@pytest.mark.parametrize(
    "low,high",
    [
        (1.0, 1.2),
        (0.8, 1.2),
        (0.9, 1.35),
        (None, 1.2),
        (0.8, None),
        (None, None),
        (0.0, 0.0),
    ],
)
def test_influence_clipping(low: float | None, high: float | None) -> None:
    ratio = torch.tensor([[0.4, 0.85, 1.0, 1.25, 2.0]], dtype=torch.float64)
    config = FIPOConfig(
        enabled=True, clip_low=low, clip_high=high, gamma=0.0, decay_rate=None
    )
    weight, diag = compute_fipo_influence(
        ratio.log(), ratio, torch.ones_like(ratio), torch.ones_like(ratio), config
    )
    expected = (
        ratio.clamp(min=low, max=high) if low is not None or high is not None else ratio
    )
    torch.testing.assert_close(weight, expected)
    assert diag.clipped_count == (expected != ratio).sum()
    assert diag.influence_weight_sum.item() == pytest.approx(expected.sum().item())


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_influence_includes_current_token_and_detaches(
    gamma: float, alpha: float
) -> None:
    delta = torch.tensor([[-0.1, 0.2, 0.4]], dtype=torch.float64, requires_grad=True)
    config = FIPOConfig(
        enabled=True,
        gamma=gamma,
        decay_rate=None,
        alpha=alpha,
        clip_low=None,
        clip_high=None,
    )
    weight, diag = compute_fipo_influence(
        delta, delta.exp(), delta, torch.ones_like(delta), config
    )
    expected = torch.tensor(
        [[-0.1 + gamma * 0.2 + gamma**2 * 0.4, 0.2 + gamma * 0.4, 0.4]],
        dtype=delta.dtype,
    )
    torch.testing.assert_close(weight, (alpha * expected).exp())
    assert not weight.requires_grad
    assert weight.grad_fn is None
    for _, scalar in diag:
        assert scalar.ndim == 0 and scalar.dtype == torch.float32
        assert not scalar.requires_grad


def test_safety_uses_strict_threshold_and_negative_advantage_only() -> None:
    ratio = torch.tensor([[3.0, 2.0, 1.9, 3.0, 3.0, 3.0, math.inf]])
    advantages = torch.tensor([[1.0, -1, -1, -1, -1, 0, math.nan]])
    # Sequence-level ratios can be large even when token drift is negative.
    delta = torch.tensor([[0.5, 0.5, 0.5, 0.5, -2.0, 0.5, math.nan]])
    config = FIPOConfig(enabled=True, gamma=0, decay_rate=None, clip_low=None)
    weight, diag = compute_fipo_influence(
        delta, ratio, advantages, torch.isfinite(delta), config
    )
    torch.testing.assert_close(
        weight, torch.tensor([[1.2, 1.2, 1.2, 1.0, 0.8, 1.2, 1.0]])
    )
    assert diag.safety_triggered_count == 2
    assert diag.clipped_count == 5
    assert diag.to_metrics()["loss/fipo_safety_keep_ratio"] == pytest.approx(2 / 3)
    assert all(math.isfinite(v) for v in diag.to_metrics().values())


def test_participation_excludes_only_contribution() -> None:
    delta = torch.tensor([[0.0, math.nan, 0.4]])
    ratio = torch.tensor([[1.0, 4.0, 3.0]])
    config = FIPOConfig(
        enabled=True, participation_ratio_cap=3.0, decay_rate=1.0, clip_high=None
    )
    weight, diag = compute_fipo_influence(
        delta, ratio, torch.ones_like(delta), torch.ones_like(delta), config
    )
    torch.testing.assert_close(weight, torch.tensor([[0.1, 0.2, 0.4]]).exp())
    assert diag.participating_count == 2
    assert diag.token_count == 3
    assert diag.future_kl_sum.item() == pytest.approx(0.7)


def test_influence_rejects_integer_logprob_diff() -> None:
    values = torch.ones(1, 2)
    with pytest.raises(ValueError, match="logprob_diff.*floating"):
        compute_fipo_influence(
            values.long(), values, values, values, FIPOConfig(enabled=True)
        )


def test_inactive_nonfinite_values_do_not_affect_influence_or_loss() -> None:
    delta = torch.tensor([[0.0, math.nan, math.inf, -math.inf, 0.4]])
    mask = torch.isfinite(delta)
    config = FIPOConfig(
        enabled=True, decay_rate=1.0, participation_ratio_cap=3.0, clip_high=None
    )
    weight, diag = compute_fipo_influence(delta, delta.exp(), -delta, mask, config)
    torch.testing.assert_close(weight, torch.tensor([[0.025, 0, 0, 0, 0.4]]).exp())
    assert diag.participating_count == diag.token_count == 2
    assert diag.safety_triggered_count == 0
    inputs = _inputs(torch.full_like(delta, -2))
    inputs.assistant_mask = mask
    inputs.advantages = -delta
    inputs.weights[~mask] = math.nan
    new = (inputs.old_logprobs + delta).requires_grad_()
    loss = loss_fn(inputs, new, None, None, config.to_train_config())
    assert torch.isfinite(loss.policy_loss)
    grad = torch.autograd.grad(loss.policy_loss, new)[0]
    assert torch.isfinite(grad).all() and (grad[~mask] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["k2", "k3"])
def test_extreme_custom_bound_cannot_poison_neighboring_runs(
    dtype: torch.dtype, mode: Mode
) -> None:
    delta = torch.tensor([[0.0, 0.0, torch.finfo(dtype).max]], dtype=dtype)
    config = FIPOConfig(enabled=True, kl_mode=mode, clip_high=None, max_future_kl=100.0)
    weight, diag = compute_fipo_influence(
        delta,
        delta.exp(),
        delta,
        torch.ones_like(delta),
        config,
        group_ids=torch.tensor([[0, 0, 1]]),
        log_ratio_bound=1e300,
    )
    assert torch.isfinite(weight).all() and (weight[:, :2] == 1).all()
    assert all(math.isfinite(v) for v in diag.to_metrics().values())


@pytest.mark.parametrize("sign", [-1, 1])
def test_double_diagnostics_saturate_only_after_summing(sign: int) -> None:
    delta = torch.tensor([[1e100, -1e100, sign * 1e99]], dtype=torch.float64)
    config = FIPOConfig(
        enabled=True, gamma=0, decay_rate=None, clip_high=None, max_future_kl=100
    )
    _, diag = compute_fipo_influence(
        delta,
        delta.exp(),
        torch.ones_like(delta),
        torch.ones_like(delta),
        config,
        log_ratio_bound=1e100,
    )
    limit = torch.finfo(torch.float32).max
    assert diag.future_kl_sum.item() == sign * limit
    assert diag.influence_weight_sum.item() == limit
    accumulator = FIPODiagnosticsAccumulator()
    accumulator.add(diag)
    accumulator.add(diag)
    assert all(math.isfinite(v) for v in accumulator.to_metrics().values())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_extreme_unclipped_influence_is_finite(dtype: torch.dtype, mode: Mode) -> None:
    delta = torch.full((2, 32), 1e4, dtype=dtype)
    delta[1].neg_()
    config = FIPOConfig(
        enabled=True,
        kl_mode=mode,
        clip_low=None,
        clip_high=None,
        max_future_kl=100.0,
        safety_threshold=None,
        decay_rate=None,
        gamma=1.0,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        weight, diag = compute_fipo_influence(
            delta,
            delta.exp(),
            -torch.ones_like(delta),
            torch.ones_like(delta),
            config,
            group_ids=torch.zeros_like(delta, dtype=torch.long),
        )
    assert weight.dtype == dtype
    assert torch.isfinite(weight).all()
    limit = min(100.0, 0.5 * math.log(torch.finfo(dtype).max))
    assert weight[0, 0].item() == pytest.approx(math.exp(limit), rel=0.005)
    assert all(math.isfinite(v) for v in diag.to_metrics().values())


def _inputs(old: torch.Tensor) -> AlignedLossInputs:
    return AlignedLossInputs(
        assistant_mask=torch.ones_like(old, dtype=torch.bool),
        old_logprobs=old,
        advantages=torch.ones_like(old),
        weights=torch.ones_like(old),
        group_ids=torch.zeros_like(old, dtype=torch.long),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed_fp32", [False, True])
@pytest.mark.parametrize("ppo", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_extreme_unclipped_loss_and_backward(
    dtype: torch.dtype, packed_fp32: bool, ppo: bool, reduction: Reduction
) -> None:
    old = torch.full((2, 32), -20000, dtype=torch.float32 if packed_fp32 else dtype)
    inputs = _inputs(old)
    inputs.advantages[1].neg_()
    new = torch.full(old.shape, -10000, dtype=dtype, requires_grad=True)
    config: dev.TrainConfig = {
        "ppo": ppo,
        "fipo_enabled": True,
        "fipo_clip_low": None,
        "fipo_clip_high": None,
        "fipo_max_future_kl": 100.0,
    }
    loss = loss_fn(inputs, new, None, None, config, reduction)
    assert torch.isfinite(loss.policy_loss) and torch.isfinite(loss.policy_loss_sum)
    loss.policy_loss.backward()
    assert new.grad is not None and torch.isfinite(new.grad).all()
    if not ppo:
        assert (new.grad != 0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_empty_microbatch_keeps_zero_gradient(dtype: torch.dtype) -> None:
    inputs = _inputs(torch.zeros(2, 8, dtype=dtype))
    inputs.assistant_mask.zero_()
    new = torch.full_like(inputs.old_logprobs, math.nan, requires_grad=True)
    loss = loss_fn(
        inputs, new, new.detach(), None, {"fipo_enabled": True, "kl_penalty_coef": 0.2}
    )
    assert loss.policy_loss == 0 and loss.policy_loss.requires_grad
    assert loss.kl_policy_ref == 0
    loss.policy_loss.backward()
    assert new.grad is not None and (new.grad == 0).all()


def _assert_same_loss(left: Loss, right: Loss) -> None:
    assert left.reduction == right.reduction
    for key in (
        "policy_loss",
        "policy_loss_sum",
        "probs_corr",
        "entropy",
        "kl_policy_ref",
    ):
        a, b = getattr(left, key), getattr(right, key)
        if a is None:
            assert b is None
        else:
            assert torch.equal(a, b)
    assert left.offpolicy_diagnostics is not None
    assert right.offpolicy_diagnostics is not None
    for key, scalar in left.offpolicy_diagnostics:
        assert torch.equal(scalar, getattr(right.offpolicy_diagnostics, key))


@pytest.mark.parametrize("ppo", [False, True])
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_disabled_and_zero_alpha_are_exact_identities(
    ppo: bool, level: Level, reduction: Reduction
) -> None:
    rng = torch.Generator().manual_seed(193)
    for size in [(2, 13), (4, 19)]:
        old = torch.randn(size, generator=rng) - 3.0
        inputs = _inputs(old)
        inputs.assistant_mask = torch.rand(size, generator=rng) > 0.2
        inputs.group_ids = torch.randint(1, 5, size, generator=rng)
        inputs.advantages = torch.randn(size, generator=rng)
        inputs.weights = torch.rand(size, generator=rng)
        new = (old + torch.randn(size, generator=rng)).requires_grad_()
        ref = torch.randn(size, generator=rng)
        entropy = torch.rand(size, generator=rng)
        config: dev.TrainConfig = {
            "ppo": ppo,
            "importance_sampling_level": level,
            "kl_penalty_coef": 0.1,
        }
        with patch("art.loss.compute_fipo_influence") as influence:
            default = loss_fn(inputs, new, ref, entropy, config, reduction)
            disabled = loss_fn(
                inputs, new, ref, entropy, {**config, "fipo_enabled": False}, reduction
            )
            influence.assert_not_called()
        assert default.fipo_diagnostics is disabled.fipo_diagnostics is None
        neutral = loss_fn(
            inputs,
            new,
            ref,
            entropy,
            {
                **config,
                "fipo_enabled": True,
                "fipo_alpha": 0.0,
                "fipo_clip_low": None,
                "fipo_clip_high": None,
                "fipo_safety_threshold": None,
            },
            reduction,
        )
        assert neutral.fipo_diagnostics is not None
        expected_grad = torch.autograd.grad(default.policy_loss, new)[0]
        for actual in (disabled, neutral):
            _assert_same_loss(actual, default)
            assert torch.equal(
                torch.autograd.grad(actual.policy_loss, new)[0], expected_grad
            )


@pytest.mark.parametrize("ppo", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_closed_form_loss_and_gradients(ppo: bool, reduction: Reduction) -> None:
    ratios = torch.tensor([[1.1, 1.5, 0.6, 0.9]], dtype=torch.float64)
    inputs = _inputs(torch.full_like(ratios, -3.0))
    inputs.advantages = torch.tensor([[1.0, 2.0, -2.0, -1.0]], dtype=ratios.dtype)
    inputs.weights = torch.tensor([[2.0, 0.5, 1.5, 1.0]], dtype=ratios.dtype)
    new = (inputs.old_logprobs + ratios.log()).requires_grad_()
    result = loss_fn(
        inputs,
        new,
        None,
        None,
        {
            "ppo": ppo,
            "fipo_enabled": True,
            "epsilon": 0.2,
            "epsilon_high": 0.2,
            "fipo_gamma": 1.0,
            "fipo_clip_low": None,
            "fipo_clip_high": None,
        },
        reduction,
    )
    suffix_products = torch.tensor(
        [[1.1 * 1.5 * 0.6 * 0.9, 1.5 * 0.6 * 0.9, 0.6 * 0.9, 0.9]], dtype=ratios.dtype
    )
    coefficient = -inputs.advantages * inputs.weights * suffix_products
    effective = torch.tensor([[1.1, 1.2, 0.8, 0.9]], dtype=ratios.dtype)
    per_token = coefficient * effective
    if ppo:
        grad = coefficient * torch.tensor([[1.1, 0, 0, 0.9]], dtype=ratios.dtype)
    else:
        grad = per_token
        per_token = per_token * new.detach()
    denominator = 4 if reduction == "mean" else 1
    torch.testing.assert_close(result.policy_loss_sum, per_token.sum())
    torch.testing.assert_close(result.policy_loss, per_token.sum() / denominator)
    torch.testing.assert_close(
        torch.autograd.grad(result.policy_loss, new)[0], grad / denominator
    )


@pytest.mark.parametrize("ppo", [False, True])
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("source", ["sample", "current_learner"])
def test_composition_with_existing_loss_controls(
    ppo: bool,
    level: Level,
    reduction: Reduction,
    source: Literal["sample", "current_learner"],
) -> None:
    old = torch.full((1, 6), -3.0, dtype=torch.float64)
    inputs = _inputs(old)
    inputs.group_ids = torch.tensor([[1, 1, 1, 2, 2, 2]])
    inputs.weights = old.new_tensor([[1, 0.5, 0, 1, 2, 1]])
    inputs.advantages = old.new_tensor([[0.01, 0.5, -1, 1, 0.1, -0.1]])
    inputs.original_logprobs = old - old.new_tensor([[1, -1, 0, 0.4, 0.1, 0.2]])
    new = (old + old.new_tensor([[0.8, 0.1, 0.2, -1, 0.7, -0.2]])).requires_grad_()
    ref = old + old.new_tensor([[-1, 0, 0, -0.5, -2, 0]])
    config: dev.TrainConfig = {
        "ppo": ppo,
        "importance_sampling_level": level,
        "epsilon": 0.4,
        "epsilon_high": 0.6,
        "mask_prob_ratio": True,
        "max_negative_advantage_importance_sampling_weight": 1.4,
        "kimi_k2_tau": 0.2,
        "kl_penalty_coef": 0.3,
        "kl_penalty_source": source,
        "truncated_importance_sampling": 1.1,
        "fipo_enabled": True,
        "fipo_gamma": 0.5,
        "fipo_clip_low": 0.7,
        "fipo_clip_high": 1.5,
        "fipo_safety_threshold": 1.45,
        "fipo_participation_ratio_cap": 1.9,
    }
    actual = loss_fn(inputs, new, ref, None, config, reduction)
    diff = new - old
    token = diff.exp()
    sequence = diff.reshape(2, 3).mean(1).exp().repeat_interleave(3)[None]
    raw = {
        "token": token,
        "sequence": sequence,
        "average": (token + sequence) / 2,
        "geometric_average": (token * sequence).sqrt(),
    }[level]
    kl = (old if source == "sample" else new.detach()) - ref
    adjusted = inputs.advantages - 0.2 * diff.detach() + 0.3 * (kl.mean() - kl)
    future = _matrix_reference(
        diff.detach(), inputs.assistant_mask, 0.5, inputs.group_ids, raw <= 1.9
    )
    influence = future.exp().clamp(0.7, 1.5)
    guarded = (adjusted < 0) & (raw > 1.45)
    influence = torch.where(guarded, influence.clamp(0.8, 1.0), influence)
    adjusted = adjusted * influence
    ratio = raw.clamp_max(1.4)
    ratio = torch.where((ratio > 0.6) & (ratio < 1.6), ratio, 0.0)
    clipped = ratio.clamp(0.6, 1.6)
    if ppo:
        surrogate = torch.minimum(ratio * adjusted, clipped * adjusted)
    else:
        surrogate = clipped.detach() * adjusted * new
    correction = (old - inputs.original_logprobs).exp().clamp_max(1.1)
    expected = -(surrogate * inputs.weights * correction).sum()
    if reduction == "mean":
        expected = expected / 6
    torch.testing.assert_close(actual.kl_policy_ref, kl.mean())
    torch.testing.assert_close(actual.policy_loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.policy_loss, new)[0],
        torch.autograd.grad(expected, new)[0],
    )
    assert actual.fipo_diagnostics is not None
    assert (
        actual.fipo_diagnostics.safety_triggered_count
        == (guarded & (inputs.weights != 0)).sum()
    )


@pytest.mark.parametrize("ppo", [False, True])
def test_gradcheck_with_frozen_influence(ppo: bool) -> None:
    old = torch.full((1, 3), -3.0, dtype=torch.float64)
    inputs = _inputs(old)
    inputs.advantages = old.new_tensor([[1.0, -0.5, 2.0]])
    new = (old + old.new_tensor([[0.02, -0.09, 0.15]])).requires_grad_()
    config: dev.TrainConfig = {"ppo": ppo, "fipo_enabled": True, "fipo_clip_low": None}
    # Finite differences must hold stop-gradient quantities fixed, including
    # CISPO's ratio. Use the true gradient at the base point for comparison.
    actual = loss_fn(inputs, new, None, None, config).policy_loss
    frozen, _ = compute_fipo_influence(
        new - old,
        (new - old).exp(),
        inputs.advantages,
        inputs.assistant_mask,
        FIPOConfig.from_train_config(config),
        group_ids=inputs.group_ids,
    )
    fixed_ratio = (new.detach() - old).exp()

    def surrogate(x: torch.Tensor) -> torch.Tensor:
        term = (x - old).exp() if ppo else fixed_ratio * x
        return -(term * frozen * inputs.advantages).mean()

    assert torch.autograd.gradcheck(surrogate, (new,))
    torch.testing.assert_close(actual, surrogate(new))
    torch.testing.assert_close(
        torch.autograd.grad(actual, new)[0], torch.autograd.grad(surrogate(new), new)[0]
    )

    # Also check loss_fn directly where clipping keeps the detached factors
    # constant under perturbations. PPO still differentiates the negative sample.
    config.update(fipo_clip_high=1.1, epsilon_high=0.2)
    point = (old + 0.4).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x: loss_fn(inputs, x, None, None, config).policy_loss, (point,)
    )


def _multi_turn_result(index: int) -> TokenizedResult:
    prompt = list(range(66))
    tokens = prompt + [100 + index, 200, 201, 202, 300 + index]
    return TokenizedResult(
        advantage=1.0 if index == 0 else -1.0,
        weight=1.0,
        chat="",
        token_ids=tokens,
        input_pos=list(range(len(tokens))),
        assistant_mask=[0] * len(prompt) + [1, 1, 0, 0, 1],
        logprobs=[math.nan] * len(prompt) + [-2.0, -2.0, math.nan, math.nan, -2.0],
        pixel_values=None,
        image_grid_thw=None,
        trajectory=Trajectory(),
        choice_offsets=[len(prompt), len(prompt) + 4],
        extra_logprobs={},
        _tokenizer=Mock(),
        prompt_id=42,
        prompt_length=len(prompt),
    )


@pytest.mark.parametrize("ppo", [False, True])
def test_real_prefix_tree_pack_preserves_turns_and_isolates_gradients(
    ppo: bool,
) -> None:
    packed = packed_tensors_from_tokenized_results(
        [_multi_turn_result(i) for i in range(3)], seq_len=96, verbosity=0
    )
    assert packed["tokens"].shape == (1, 96)
    assert (packed["tokens"] == 0).sum() == 1  # shared prompt stored once
    inputs = LossInputs(inputs=packed)
    aligned = inputs.align_inputs()
    active = aligned.assistant_mask
    groups = aligned.group_ids
    assert groups[active].unique().numel() == 3
    first = groups[active][0]
    target = (groups == first) & active
    assert target.sum() == 3
    config: dev.TrainConfig = {
        "ppo": ppo,
        "fipo_enabled": True,
        "fipo_gamma": 0.5,
        "fipo_chunk_size": 3,
        "fipo_clip_high": None,
        "fipo_clip_low": None,
    }

    def run(perturbation: float) -> torch.Tensor:
        new = aligned.old_logprobs.clone()
        new[target] += torch.tensor([0.0, 0.0, 0.125])
        new[active & ~target] += perturbation
        new.requires_grad_()
        loss = loss_fn(inputs, new, None, None, config, "sum")
        other = loss_fn(aligned, new, None, None, config, "sum")
        _assert_same_loss(loss, other)
        assert loss.fipo_diagnostics is not None and other.fipo_diagnostics is not None
        assert loss.fipo_diagnostics.to_metrics() == other.fipo_diagnostics.to_metrics()
        grad = torch.autograd.grad(loss.policy_loss, new)[0]
        assert (grad[~active] == 0).all()
        return grad[target]

    baseline = run(0.0)
    expected = torch.tensor([0.125 / 16, 0.125 / 8, 0.125 + 0.125]).exp()
    torch.testing.assert_close(baseline, -aligned.advantages[target] * expected)
    for change in (1000.0, -1000.0):
        assert torch.equal(baseline, run(change))


_EMPTY_METRICS = {
    "loss/fipo_future_kl_mean": 0.0,
    "loss/fipo_influence_weight_mean": 0.0,
    "loss/fipo_clipped_token_fraction": 0.0,
    "loss/fipo_safety_keep_ratio": 1.0,
    "loss/fipo_participating_token_fraction": 0.0,
}


def _diagnostics(ratios: list[float], weights: list[float]) -> FIPODiagnostics:
    ratio = torch.tensor([ratios])
    _, diag = compute_fipo_influence(
        ratio.log(),
        ratio,
        -torch.ones_like(ratio),
        torch.ones_like(ratio),
        FIPOConfig(
            enabled=True, gamma=0.0, decay_rate=None, participation_ratio_cap=4.0
        ),
        weights=torch.tensor([weights]),
    )
    return diag


def test_accumulator_weights_by_trainable_tokens() -> None:
    accumulator = FIPODiagnosticsAccumulator()
    accumulator.add(None)
    assert accumulator.to_metrics() == {}
    accumulator.add(_diagnostics([3.0, 2.0], [1.0, 0.0]))
    accumulator.add(None)
    accumulator.add(_diagnostics([0.5, 1.0, 5.0], [2.0, 1.0, 1.0]))
    expected = {
        "loss/fipo_future_kl_mean": math.log(1.5) / 4,
        "loss/fipo_influence_weight_mean": 1.0,
        "loss/fipo_clipped_token_fraction": 0.5,
        "loss/fipo_safety_keep_ratio": 0.5,
        "loss/fipo_participating_token_fraction": 0.75,
    }
    assert accumulator.to_metrics() == pytest.approx(expected)
    combined = _diagnostics([3, 2, 0.5, 1, 5], [1, 0, 2, 1, 1])
    assert combined.to_metrics() == pytest.approx(expected)


def test_zero_weight_batch_has_empty_metrics() -> None:
    diag = _diagnostics([3.0, 0.1], [0.0, 0.0])
    assert diag.to_metrics() == _EMPTY_METRICS
    accumulator = FIPODiagnosticsAccumulator()
    accumulator.add(diag)
    assert accumulator.to_metrics() == _EMPTY_METRICS


@pytest.mark.parametrize("accumulate", [False, True])
def test_single_distributed_reduction_does_not_mutate_totals(accumulate: bool) -> None:
    local = _diagnostics([0.5], [1.0])
    accumulator = FIPODiagnosticsAccumulator()
    accumulator.add(local)
    source = accumulator if accumulate else local
    process_group = object()

    def reduce(vector: torch.Tensor, *, group: object) -> None:
        assert vector.shape == (6,) and vector.dtype == torch.float32
        assert group is process_group
        # Other rank has ratios [3, 1, 5], with 5 excluded from the signal.
        vector.add_(torch.tensor([math.log(3), 3, 1, 2, 2, 3]))

    before = source.to_metrics()
    with patch("torch.distributed.all_reduce", side_effect=reduce) as collective:
        metrics = source.to_metrics(group=process_group)
        collective.assert_called_once()
    assert source.to_metrics() == before
    expected = _diagnostics([0.5, 3, 1, 5], [1, 1, 1, 1])
    assert metrics == pytest.approx(expected.to_metrics())


def test_context_parallel_requires_full_trajectory_order() -> None:
    old = torch.tensor([[-1.0, -1.5, -2.0]])
    new = (old + 0.05).requires_grad_()
    inputs = _inputs(old)
    cp = ContextParallelLossInputs(**inputs.model_dump())
    config: dev.TrainConfig = {
        "fipo_enabled": True,
        "importance_sampling_level": "sequence",
    }
    baseline = loss_fn(inputs, new, None, None, config)
    actual = loss_fn(cp, new, None, None, config)
    _assert_same_loss(baseline, actual)
    assert actual.fipo_diagnostics is not None and baseline.fipo_diagnostics is not None
    assert (
        actual.fipo_diagnostics.to_metrics() == baseline.fipo_diagnostics.to_metrics()
    )
    assert torch.equal(
        torch.autograd.grad(baseline.policy_loss, new)[0],
        torch.autograd.grad(actual.policy_loss, new)[0],
    )
    cp.loss_all_reduce_group = object()
    with (
        patch("torch.distributed.all_reduce") as reduce,
        patch("torch.distributed.all_gather") as gather,
        pytest.raises(
            ValueError, match="sharded ContextParallelLossInputs.*fipo_enabled=False"
        ),
    ):
        loss_fn(cp, new, None, None, config)
    reduce.assert_not_called()
    gather.assert_not_called()
    disabled = loss_fn(cp, new, None, None, {"fipo_enabled": False}, reduction="sum")
    _assert_same_loss(disabled, loss_fn(inputs, new, None, None, {}, reduction="sum"))


@pytest.mark.parametrize(
    "key", sorted(FIPOConfig.model_fields.keys() - {"enabled", "kl_mode"})
)
@pytest.mark.parametrize("bad", [True, False, math.inf, -math.inf, math.nan])
def test_strict_numeric_validation(key: str, bad: float) -> None:
    fields: dict[str, object] = {key: bad}
    if key == "gamma":
        fields["decay_rate"] = None
    with pytest.raises(ValidationError):
        FIPOConfig.model_validate(fields)
    train = cast(dev.TrainConfig, {"fipo_enabled": True, f"fipo_{key}": bad})
    with pytest.raises(ValidationError):
        FIPOConfig.from_train_config(train)


@pytest.mark.parametrize(
    "fields",
    [
        {"decay_rate": 0},
        {"decay_rate": -1},
        {"decay_rate": None},
        {"gamma": 0.5},
        {"gamma": -0.1, "decay_rate": None},
        {"gamma": 1.1, "decay_rate": None},
        {"alpha": -1},
        {"kl_mode": "unknown"},
        {"clip_low": -0.1},
        {"clip_high": -0.1},
        {"clip_low": 1.3, "clip_high": 1.2},
        {"safety_threshold": 0},
        {"safety_min_weight": -0.1},
        {"safety_min_weight": 1.1},
        {"participation_ratio_cap": 0},
        {"max_future_kl": 0},
        {"chunk_size": 0},
        {"chunk_size": 128.5},
        {"chunk_size": 128.0},
        {"chunk_size": "128"},
        {"unknown": 1},
    ],
)
def test_invalid_config(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        FIPOConfig.model_validate(fields)


@pytest.mark.parametrize("bad", [0, 1, None, "true", "false", "0", 1.0])
def test_enabled_cannot_be_coerced(bad: object) -> None:
    with pytest.raises(ValidationError):
        FIPOConfig.model_validate({"enabled": bad})
    config = cast(dev.TrainConfig, {"fipo_enabled": bad})
    with pytest.raises(ValueError, match="fipo_enabled"):
        FIPOConfig.from_train_config(config)
    old = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="fipo_enabled"):
        loss_fn(_inputs(old), old, None, None, config)


def test_disabled_config_ignores_options_and_enabled_validates_decay() -> None:
    assert FIPOConfig.from_train_config({}) == FIPOConfig()
    assert (
        FIPOConfig.from_train_config({"fipo_enabled": False, "fipo_alpha": -1})
        == FIPOConfig()
    )
    assert FIPOConfig.from_train_config({"fipo_enabled": True}) == FIPOConfig(
        enabled=True
    )
    with pytest.raises(
        ValueError, match="Specify either 'fipo_gamma' or 'fipo_decay_rate', not both"
    ):
        FIPOConfig.from_train_config(
            {"fipo_enabled": True, "fipo_gamma": 0.0, "fipo_decay_rate": 1.0}
        )
    with pytest.raises(ValueError, match="exactly one"):
        FIPOConfig.from_train_config(
            {"fipo_enabled": True, "fipo_gamma": None, "fipo_decay_rate": None}
        )
    config = FIPOConfig.from_train_config({"fipo_enabled": True, "fipo_gamma": None})
    assert config.decay_rate == 32
    with pytest.raises(ValidationError):
        setattr(config, "enabled", False)


def test_train_config_round_trip_preserves_explicit_none_in_megatron_jobs() -> None:
    config = FIPOConfig(
        enabled=True,
        gamma=0.75,
        decay_rate=None,
        alpha=2.5,
        kl_mode="k3",
        clip_low=None,
        clip_high=None,
        safety_threshold=None,
        safety_min_weight=0.25,
        participation_ratio_cap=None,
        max_future_kl=10.0,
        chunk_size=3,
    )
    train = config.to_train_config()
    assert FIPOConfig.from_train_config(train) == config
    job = ExperimentalTrainConfig.from_train_config({**train, "ppo": True})
    restored = ExperimentalTrainConfig.model_validate_json(job.model_dump_json())
    assert restored.to_train_config()["ppo"]
    assert FIPOConfig.from_train_config(restored.to_train_config()) == config


def test_disabled_fipo_is_absent_from_job_payload() -> None:
    default = ExperimentalTrainConfig()
    assert "fipo" not in default.model_dump()
    for config in (
        ExperimentalTrainConfig.from_train_config({"fipo_enabled": False}),
        ExperimentalTrainConfig(fipo=FIPOConfig(enabled=False)),
    ):
        assert config.model_dump() == default.model_dump()
        assert config.model_dump_json() == default.model_dump_json()
        assert config.to_train_config() == default.to_train_config()


@pytest.mark.parametrize(
    "key", ["assistant_mask", "prob_ratio", "advantages", "group_ids", "weights"]
)
def test_influence_rejects_broadcasting(key: str) -> None:
    values = torch.ones(2, 4)
    inputs = {
        name: values
        for name in (
            "assistant_mask",
            "prob_ratio",
            "advantages",
            "group_ids",
            "weights",
        )
    }
    inputs[key] = torch.ones(1, 4)
    with pytest.raises(ValueError, match=key):
        compute_fipo_influence(
            values,
            inputs["prob_ratio"],
            inputs["advantages"],
            inputs["assistant_mask"],
            FIPOConfig(enabled=True),
            group_ids=inputs["group_ids"],
            weights=inputs["weights"],
        )


def test_scan_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(torch.ones(8), torch.ones(8))
    with pytest.raises(ValueError, match="participation_mask"):
        compute_discounted_future_kl(
            torch.ones(2, 4), torch.ones(2, 4), participation_mask=torch.ones(4)
        )


@pytest.mark.parametrize("seed", range(50))
def test_random_packed_invariants(seed: int) -> None:
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    shape = (rng.randint(1, 3), rng.randint(6, 31))
    old = torch.full(shape, -3.0, dtype=torch.float64)
    inputs = _inputs(old)
    groups = torch.randint(-1, 4, shape, generator=generator)
    groups[:, :5] = torch.tensor([0, 0, 2, 0, 0])
    inputs.group_ids = groups
    mask = (torch.rand(shape, generator=generator) > 0.25) & (groups >= 0)
    mask[:, :5] = True
    inputs.assistant_mask = mask
    inputs.advantages = torch.randn(shape, generator=generator, dtype=old.dtype)
    inputs.weights = torch.rand(shape, generator=generator, dtype=old.dtype)
    delta = torch.randn(shape, generator=generator, dtype=old.dtype)
    ratio = delta.exp()
    gamma = rng.choice([0.0, 1.0, rng.random()])
    mode: Mode = rng.choice(["k1", "k2", "k3"])
    config = FIPOConfig(
        enabled=True,
        decay_rate=None,
        gamma=gamma,
        chunk_size=rng.choice(CHUNKS),
        alpha=rng.uniform(0.1, 1.5),
        kl_mode=mode,
        participation_ratio_cap=3.0,
        clip_low=0.7,
        clip_high=1.35,
        safety_threshold=1.5,
    )
    kl = {"k1": delta, "k2": 0.5 * delta.square(), "k3": ratio - 1 - delta}[mode]
    expected = _matrix_reference(kl, mask, gamma, groups, ratio <= 3)
    actual = compute_discounted_future_kl(
        kl,
        mask,
        gamma=gamma,
        decay_rate=None,
        group_ids=groups,
        participation_mask=ratio <= 3,
        chunk_size=config.chunk_size,
    )
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    weight, _ = compute_fipo_influence(
        delta, ratio, inputs.advantages, mask, config, group_ids=groups
    )
    guard = mask & (inputs.advantages < 0) & (ratio > 1.5)
    predicted = (expected * config.alpha).exp().clamp(0.7, 1.35)
    predicted = torch.where(guard, predicted.clamp(0.8, 1.0), predicted)
    torch.testing.assert_close(weight, predicted)
    assert ((weight >= 0.7) & (weight <= 1.35)).all()
    assert ((weight[guard] >= 0.8) & (weight[guard] <= 1.0)).all()
    train = config.to_train_config()
    train["ppo"] = rng.choice([True, False])

    def gradient(diff: torch.Tensor) -> torch.Tensor:
        new = (old + diff).requires_grad_()
        loss = loss_fn(inputs, new, None, None, train)
        assert torch.isfinite(loss.policy_loss)
        grad = torch.autograd.grad(loss.policy_loss, new)[0]
        assert torch.isfinite(grad).all()
        assert (grad[~mask] == 0).all()
        return grad

    baseline = gradient(delta)
    changed = delta.clone()
    changed[:, 2:] += rng.choice([-1000.0, 1000.0])
    assert torch.equal(gradient(changed)[:, :2], baseline[:, :2])
