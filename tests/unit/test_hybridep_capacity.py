"""Unit tests for coarse HybridEP token-capacity bucketing and buffer reuse."""

from __future__ import annotations

import pytest

from art.megatron.hybridep_capacity import (
    HYBRIDEP_MIN_BUCKET_TOKENS,
    bucket_hybridep_token_capacity,
    hybridep_doca_max_tokens_per_rank,
    hybridep_multinode_max_capacity,
    raw_hybridep_token_capacity,
    resolve_hybridep_token_capacity,
)


def test_bucket_ladder_boundaries_and_bonnie_steps() -> None:
    # Small capacities consolidate into the 4096-token floor bucket.
    assert bucket_hybridep_token_capacity(0) == 0
    assert bucket_hybridep_token_capacity(-10) == 0
    for n in (1, 25, 512, 1024, 2048, 3477, 4096):
        assert bucket_hybridep_token_capacity(n) == HYBRIDEP_MIN_BUCKET_TOKENS

    # Half-octave ladder: 2^k and 1.5 * 2^k (3 * 2^(k-1)).
    expected_transitions = [
        (4097, 6144),
        (5120, 6144),
        (6144, 6144),
        (6145, 8192),
        (8192, 8192),
        (8193, 12288),
        (9523, 12288),
        (12288, 12288),
        (12289, 16384),
        (16384, 16384),
        (16385, 24576),
        (24576, 24576),
        (24577, 32768),
        (29696, 32768),  # Bonnie cold step 0 (packed=58,246, CP=4)
        (32768, 32768),
        (32769, 49152),
        (38912, 49152),  # Bonnie step 1/2 (packed=77,676 / 77,707, CP=4)
        (39936, 49152),  # Bonnie step 3 (packed=78,781, CP=4) -> SAME bucket!
        (49152, 49152),
        (49153, 65536),
        (65536, 65536),
        (65537, 98304),
        (98304, 98304),
        (98305, 131072),
    ]
    for raw, expected in expected_transitions:
        assert bucket_hybridep_token_capacity(raw) == expected


def test_bucket_monotonicity_idempotency_alignment_and_overhead_bound() -> None:
    probe_points = sorted(
        {
            *range(1, 5000, 137),
            *(
                b + delta
                for b in (
                    4096,
                    6144,
                    8192,
                    12288,
                    16384,
                    24576,
                    32768,
                    49152,
                    65536,
                    98304,
                    131072,
                )
                for delta in (-2, -1, 0, 1, 2)
            ),
            *range(5000, 140000, 1021),
        }
    )
    prev = 0
    for n in probe_points:
        b = bucket_hybridep_token_capacity(n)
        assert b >= n
        assert b >= prev
        assert bucket_hybridep_token_capacity(b) == b
        assert b % 2048 == 0
        assert b % 64 == 0
        if n > HYBRIDEP_MIN_BUCKET_TOKENS:
            assert b / n < 1.5
        prev = b


def test_required_capacity_above_base_is_also_bucketed() -> None:
    # Balanced baseline for packed=30000 CP=4: raw=15360 -> base bucket=16384.
    base = bucket_hybridep_token_capacity(raw_hybridep_token_capacity(30000, 4))
    assert base == 16384

    # Skewed cost-aware CP plan puts 18000 rows on one rank (> base 16384):
    # required_capacity must land on the coarse ladder (24576), not 18000.
    assert resolve_hybridep_token_capacity(base, 18000) == 24576
    assert resolve_hybridep_token_capacity(base, 19500) == 24576
    assert resolve_hybridep_token_capacity(base, 24576) == 24576
    assert resolve_hybridep_token_capacity(base, 24577) == 32768

    # Within base bucket: returns base unchanged (including non-bucket monkeypatch values).
    assert resolve_hybridep_token_capacity(base, 12000) == 16384
    assert resolve_hybridep_token_capacity(1000, 600) == 1000


def test_multinode_doca_upper_bound_clamping() -> None:
    # Default combine chunk = 64 -> floor(21844 / 64) * 64 = 21824.
    doca_max = hybridep_doca_max_tokens_per_rank()
    assert doca_max == 21824
    assert 3 * doca_max + 1 < 65536
    assert 3 * (doca_max + 64) + 1 >= 65536

    # Single-node and NIXL multi-node are unclamped.
    assert (
        hybridep_multinode_max_capacity(group_size=4, ranks_per_node=4, use_nixl=False)
        is None
    )
    assert (
        hybridep_multinode_max_capacity(group_size=8, ranks_per_node=8, use_nixl=False)
        is None
    )
    assert (
        hybridep_multinode_max_capacity(group_size=16, ranks_per_node=8, use_nixl=True)
        is None
    )

    # Non-NIXL multi-node clamps buckets <= doca_max to doca_max instead of overshooting.
    clamp = hybridep_multinode_max_capacity(
        group_size=16, ranks_per_node=8, use_nixl=False
    )
    assert clamp == 21824
    assert bucket_hybridep_token_capacity(16384, max_capacity=clamp) == 16384
    assert bucket_hybridep_token_capacity(16385, max_capacity=clamp) == 21824
    assert bucket_hybridep_token_capacity(20000, max_capacity=clamp) == 21824
    assert bucket_hybridep_token_capacity(21824, max_capacity=clamp) == 21824
    # Caller demand genuinely exceeding doca_max is never shrunk silently.
    assert bucket_hybridep_token_capacity(22000, max_capacity=clamp) == 22000
    assert resolve_hybridep_token_capacity(16384, 20000, max_capacity=clamp) == 21824
    assert resolve_hybridep_token_capacity(16384, 25000, max_capacity=clamp) == 25000


def test_hybridep_buffer_reuse_across_varying_bonnie_packed_lengths() -> None:
    """Simulate a realistic multi-step Bonnie + YNM sequence on CP=4 EP=4.

    Before bucketing, steps (58246, 77676, 77707, 78781, 79900, 81100) triggered
    5 separate HybridEP buffer resets + 5x5=25 nvcc compilations. With half-octave
    bucketing, steps 77676..98304 all reuse the single 49152-token buffer with
    zero resets after initial allocation.
    """
    held = 0
    allocations: list[int] = []

    def simulate_ensure(
        packed_seq_len: int, cp: int = 4, required_rows: int = 0
    ) -> None:
        nonlocal held
        base = bucket_hybridep_token_capacity(
            raw_hybridep_token_capacity(packed_seq_len, cp)
        )
        target = resolve_hybridep_token_capacity(base, required_rows)
        if held >= target:
            return
        held = target
        allocations.append(target)

    # Short YNM steps (packed 1547..3477) -> single 4096 allocation.
    for packed in (3477, 2856, 2535, 2005, 1547, 25):
        simulate_ensure(packed)
    assert allocations == [4096]

    # Bonnie step 0 (mb=2, packed=58246 -> raw=29696 -> 32768).
    simulate_ensure(58246)
    assert allocations == [4096, 32768]

    # Bonnie steps 1..6 across 77k..96k packed tokens -> ONE 49152 allocation, zero resets!
    for packed in (77676, 77707, 78781, 78359, 82000, 96000):
        simulate_ensure(packed)
    assert allocations == [4096, 32768, 49152]

    # Skewed CP step with 48000 rows on one rank still reuses 49152.
    simulate_ensure(77676, required_rows=48000)
    assert allocations == [4096, 32768, 49152]

    # Skewed CP step pushing past 49152 allocates 65536 once and reuses it.
    simulate_ensure(77676, required_rows=52000)
    simulate_ensure(77676, required_rows=60000)
    assert allocations == [4096, 32768, 49152, 65536]


@pytest.mark.parametrize(
    ("combine_chunk", "expected"),
    [(64, 21824), (32, 21824), (128, 21760)],
)
def test_doca_max_respects_combine_chunk_alignment(
    combine_chunk: int, expected: int
) -> None:
    assert hybridep_doca_max_tokens_per_rank(combine_chunk) == expected
