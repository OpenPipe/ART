"""Coarse geometric capacity bucketing for HybridEP communication buffers.

HybridEP templates its CUDA kernels (preprocess, dispatch, combine) on
``BufferConfig.max_num_of_tokens_per_rank`` verbatim. Stepping capacity in
fine 1024-token increments causes every slightly longer batch to miss the
disk JIT cache and trigger five synchronous ``nvcc`` compilations (~11.6 s).

Mapping requested token capacities onto a coarse half-octave geometric ladder
(``4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, ...``) keeps
only two buckets per doubling while strictly bounding worst-case VRAM overhead
above raw demand to ``< 1.5x`` (vs ``2.0x`` for pure powers of two).
"""

from __future__ import annotations

import math
import os

# Minimum bucket size: 4096 tokens/rank (~85 MiB/rank on H=2048 E=256 EP=4,
# ~280 MiB/rank on H=4096 E=128 EP=8, ~495 MiB/rank on H=7168 E=256 EP=8).
# Consolidates short-context RL / smoke workloads into a single JIT bucket.
HYBRIDEP_MIN_BUCKET_TOKENS = 4096

# Multi-node DOCA IB QP TX depth constants mirrored from
# ``src/art/megatron/_hybrid_ep/csrc/hybrid_ep/config.cuh``.
HYBRIDEP_DOCA_IB_QP_MAX_TX_DEPTH = 65536
HYBRIDEP_DOCA_DISPATCH_TX_DEPTH_TOKEN_FACTOR = 3
HYBRIDEP_DOCA_DISPATCH_TX_DEPTH_EXTRA = 1
HYBRIDEP_DEFAULT_COMBINE_CHUNK_TOKENS = 64


def hybridep_doca_max_tokens_per_rank(
    combine_chunk_size: int = HYBRIDEP_DEFAULT_COMBINE_CHUNK_TOKENS,
) -> int:
    """Return the largest ``max_num_of_tokens_per_rank`` accepted in DOCA multi-node mode.

    Mirrors ``hybrid_ep_token_capacity_is_valid`` and
    ``hybrid_ep_pad_num_of_tokens_per_rank`` in ``config.cuh`` so bucketing
    never rounds a valid request past the multi-node IB QP TX depth limit
    (``21824`` for the default 64-token combine chunk).
    """
    raw_max = (
        HYBRIDEP_DOCA_IB_QP_MAX_TX_DEPTH - 1 - HYBRIDEP_DOCA_DISPATCH_TX_DEPTH_EXTRA
    ) // HYBRIDEP_DOCA_DISPATCH_TX_DEPTH_TOKEN_FACTOR
    chunk = max(1, int(combine_chunk_size))
    return (raw_max // chunk) * chunk


def hybridep_multinode_max_capacity(
    *,
    group_size: int,
    ranks_per_node: int,
    use_nixl: bool,
    combine_chunk_size: int = HYBRIDEP_DEFAULT_COMBINE_CHUNK_TOKENS,
) -> int | None:
    """Return the upper bucket clamp for multi-node DOCA mode, or ``None`` if unclamped."""
    if use_nixl or group_size <= 0 or ranks_per_node <= 0:
        return None
    if group_size <= ranks_per_node:
        return None
    return hybridep_doca_max_tokens_per_rank(combine_chunk_size)


def raw_hybridep_token_capacity(
    packed_sequence_length: int,
    context_parallel_size: int,
    *,
    planner_chunk_size: int = 512,
) -> int:
    """Unbucketed near-balanced per-rank token capacity before coarse bucketing."""
    seq_len = int(packed_sequence_length)
    if seq_len <= 0:
        return 0
    cp = max(1, int(context_parallel_size))
    chunk = max(1, int(planner_chunk_size))
    mean_rank_load = math.ceil(seq_len / (chunk * cp)) * chunk
    return min(seq_len, 2 * mean_rank_load)


def bucket_hybridep_token_capacity(
    required_tokens: int,
    *,
    max_capacity: int | None = None,
) -> int:
    """Round ``required_tokens`` up onto the coarse half-octave bucket ladder.

    Ladder: ``4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, ...``
    (``2^k`` and ``1.5 * 2^k = 3 * 2^(k-1)`` for ``k >= 12``).

    Properties:
    - Monotone: ``a <= b`` implies ``bucket(a) <= bucket(b)``.
    - Idempotent: ``bucket(bucket(x)) == bucket(x)``.
    - Bounded overhead: for all ``x > 4096``, ``bucket(x) / x < 1.5``.
    - Alignment: every bucket is a multiple of ``2048`` (hence aligned to
      ``512``, ``64``, ``16``, and ``4``).
    - Upper-bound clamp: when ``max_capacity`` is provided and
      ``required_tokens <= max_capacity``, clamps the rounded bucket to
      ``max_capacity``; when ``required_tokens > max_capacity``, returns
      ``required_tokens`` unchanged so downstream validation fails loudly
      instead of silently under-allocating.
    """
    req = int(required_tokens)
    if req <= 0:
        return 0
    if max_capacity is not None and max_capacity > 0 and req >= max_capacity:
        return req
    if req <= HYBRIDEP_MIN_BUCKET_TOKENS:
        bucket = HYBRIDEP_MIN_BUCKET_TOKENS
    else:
        high = 1 << (req - 1).bit_length()
        mid = (high >> 2) * 3
        bucket = mid if req <= mid else high
    if max_capacity is not None and max_capacity > 0:
        return min(bucket, int(max_capacity))
    return bucket


def resolve_hybridep_token_capacity(
    base_capacity: int,
    required_capacity: int = 0,
    *,
    max_capacity: int | None = None,
) -> int:
    """Combine bucketed base capacity with an optional skewed-CP ``required_capacity``.

    When ``required_capacity <= base_capacity``, returns ``base_capacity``
    unchanged (avoiding redundant re-bucketing and preserving unit-test hooks
    on ``_hybridep_token_capacity``). When ``required_capacity > base_capacity``
    (e.g. a cost-aware CP plan puts more rows on one rank than the balanced
    baseline), rounds ``required_capacity`` onto the same coarse bucket ladder
    so skewed plans also avoid per-step ``nvcc`` JIT storms.
    """
    base = int(base_capacity)
    req = int(required_capacity)
    if req <= base:
        return base
    return bucket_hybridep_token_capacity(req, max_capacity=max_capacity)


def resolve_env_use_nixl() -> bool:
    return os.environ.get("USE_NIXL", "0").strip().lower() in {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
    }


def resolve_env_combine_chunk_size() -> int:
    raw = os.environ.get("NUM_OF_TOKENS_PER_CHUNK_COMBINE_API", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return HYBRIDEP_DEFAULT_COMBINE_CHUNK_TOKENS


def resolve_env_ranks_per_node(fallback_ranks: int) -> int:
    for env_name in ("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", "LOCAL_WORLD_SIZE"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    return max(1, int(fallback_ranks))
