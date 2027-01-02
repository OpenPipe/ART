"""Optional Nytro-accelerated RL/GRPO helpers for OpenPipe ART.

Zero hard dependency: if ``nytro`` is not installed, all helpers report
unavailable and callers fall back transparently to pure Python/NumPy.
"""

from __future__ import annotations

from collections.abc import Sequence

try:
    import numpy as np
    from nytro.stdlib.stats import (
        group_advantage_norm_f64 as _nytro_group_advantage_norm_f64,
    )

    HAS_NYTRO_RL = True
except Exception:  # pragma: no cover - optional acceleration
    np = None  # type: ignore[assignment]
    _nytro_group_advantage_norm_f64 = None
    HAS_NYTRO_RL = False


def batch_grpo_advantages(
    groups_rewards: Sequence[Sequence[float]],
    *,
    eps: float = 1e-6,
) -> list[list[float]] | None:
    """Compute segmented GRPO advantages ``(r - mean) / (std + eps)`` across all groups.

    Returns ``None`` if Nytro is unavailable or inputs are too small/non-finite
    so callers fall back cleanly to the exact Python loop.
    """
    if not HAS_NYTRO_RL or _nytro_group_advantage_norm_f64 is None or np is None:
        return None
    total = sum(len(g) for g in groups_rewards)
    if total < 32:
        return None
    rewards_flat = np.empty(total, dtype=np.float64)
    offsets = np.empty(len(groups_rewards) + 1, dtype=np.int64)
    offsets[0] = 0
    pos = 0
    for i, g in enumerate(groups_rewards):
        gl = len(g)
        if gl > 0:
            rewards_flat[pos : pos + gl] = g
        pos += gl
        offsets[i + 1] = pos
    if not np.all(np.isfinite(rewards_flat)):
        return None
    adv_flat = _nytro_group_advantage_norm_f64(rewards_flat, offsets, eps=eps)
    out: list[list[float]] = []
    for i in range(len(groups_rewards)):
        s, e = int(offsets[i]), int(offsets[i + 1])
        out.append(adv_flat[s:e].tolist())
    return out
