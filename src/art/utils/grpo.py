from collections.abc import Sequence
import math


def rewards_have_zero_variance(rewards: Sequence[float]) -> bool:
    if len(rewards) <= 1:
        return True
    first = rewards[0]
    return all(abs(reward - first) <= 1e-12 for reward in rewards[1:])


def require_finite_rewards(rewards: Sequence[float]) -> None:
    """Raise if any reward is NaN or infinite.

    A single non-finite reward makes every advantage in its group NaN, and the
    NaN then reaches the loss and gradients of the whole training step.
    """
    for reward in rewards:
        if not math.isfinite(reward):
            raise ValueError(
                f"Trajectory rewards must be finite, got {reward!r}. Check the "
                "reward function for NaN or infinite values."
            )
