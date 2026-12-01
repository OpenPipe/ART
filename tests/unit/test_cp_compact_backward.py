"""Unit tests for compact ArtContextParallelFn direct-backward helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from art.megatron.context_parallel import block_mask as cp_block_mask  # noqa: E402
from art.megatron.context_parallel import executor as cp_exec  # noqa: E402
from art.megatron.context_parallel.types import (  # noqa: E402
    AttnMaskKind,
    AttnSlice,
    ExactMaskMetadata,
    FlexMaskSpec,
    TokenRange,
)
from art.megatron.flex_attn import compiled as flex_compiled  # noqa: E402


@pytest.mark.parametrize("sliding_window", [None, 4])
def test_interval_mask_graph_matches_mask_mod_and_attaches_buffers(
    sliding_window: int | None,
) -> None:
    group_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int64)
    parent_ids = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1], dtype=torch.int64)
    input_pos = torch.tensor([0, 1, 2, 3, 4, 3, 4, 5], dtype=torch.int64)
    context = cp_block_mask.prepare_block_mask_context(
        group_ids=group_ids,
        parent_ids=parent_ids,
        input_pos=input_pos,
    )
    q_indices = torch.arange(8, dtype=torch.int64)
    k_indices = torch.arange(8, dtype=torch.int64)
    spec = FlexMaskSpec(
        q_len=8,
        k_len=8,
        block_size=(4, 4),
        slices=(
            AttnSlice(TokenRange(0, 8), TokenRange(0, 8), AttnMaskKind.CAUSAL, 0, 0),
        ),
        exact_mask=ExactMaskMetadata(
            q_token_indices=q_indices,
            k_token_indices=k_indices,
            cache_key=f"unit_{sliding_window}",
        ),
    )
    bm = cp_block_mask.build_block_mask_from_context(
        spec,
        context=context,
        device=torch.device("cpu"),
        sliding_window=sliding_window,
        validate=False,
    )
    assert bm is not None
    buffers = getattr(bm.mask_mod, "_art_interval_mask_buffers", None)
    assert buffers is not None
    assert len(buffers) == (5 if sliding_window is None else 7)
    assert getattr(bm.mask_mod, "_art_sliding_window", "missing") == sliding_window

    submods = flex_compiled._get_interval_mask_backward_submods(sliding_window)
    mask_gm = submods["mask_graph"][0]
    qi = torch.arange(8)[:, None].expand(8, 8)
    ki = torch.arange(8)[None, :].expand(8, 8)
    zero = torch.zeros((), dtype=torch.int64)
    expected = bm.mask_mod(zero, zero, qi, ki)
    actual = mask_gm(zero, zero, qi, ki, *buffers)
    assert torch.equal(actual, expected)


def test_interval_mask_submods_restore_force_dynamic_after_mutation() -> None:
    submods = flex_compiled._get_interval_mask_backward_submods(None)
    for pair in submods.values():
        assert getattr(pair[0], "torchdynamo_force_dynamic", False) is True
        setattr(pair[0], "torchdynamo_force_dynamic", False)

    refetched = flex_compiled._get_interval_mask_backward_submods(None)
    assert refetched is submods
    for pair in refetched.values():
        assert getattr(pair[0], "torchdynamo_force_dynamic", False) is True


def test_pad_and_stage_lse_tensor_helpers() -> None:
    lse = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]])
    padded = cp_exec._pad_stage_lse_tensor(lse, target_len=6, fill_value=0.0)
    assert padded.shape == (2, 6)
    assert torch.equal(padded[:, :4], lse)
    assert torch.equal(padded[:, 4:], torch.zeros(2, 2))
    assert cp_exec._pad_stage_lse_tensor(lse, target_len=4) is lse

    cache = SimpleNamespace(range_indices={})
    state = cast(Any, SimpleNamespace(execution_cache=cache))
    full_plan = cast(
        Any, SimpleNamespace(q_len=4, owner_local_q_ranges=(TokenRange(0, 4),))
    )
    assert (
        cp_exec._stage_lse_tensor(lse_flat=lse, state=state, stage_plan=full_plan)
        is lse
    )

    partial_plan = cast(
        Any,
        SimpleNamespace(
            q_len=2,
            owner_local_q_ranges=(TokenRange(1, 2), TokenRange(3, 4)),
        ),
    )
    gathered = cp_exec._stage_lse_tensor(
        lse_flat=lse, state=state, stage_plan=partial_plan
    )
    assert torch.equal(gathered, lse[:, [1, 3]])

    empty_plan = cast(Any, SimpleNamespace(q_len=0, owner_local_q_ranges=()))
    empty = cp_exec._stage_lse_tensor(lse_flat=lse, state=state, stage_plan=empty_plan)
    assert empty.shape == (2, 0)


def test_softmax_offset_backward_compact_bf16_matches_fp32() -> None:
    gen = torch.Generator().manual_seed(77)
    grad_out = torch.randn(4, 16, 64, generator=gen, dtype=torch.bfloat16)
    accum_out_fp32 = torch.randn(4, 16, 64, generator=gen, dtype=torch.float32)
    accum_out_bf16 = accum_out_fp32.to(dtype=torch.bfloat16)
    accum_lse = torch.randn(4, 16, generator=gen, dtype=torch.float32)
    sink = torch.linspace(-0.3, 0.4, 4, dtype=torch.float32)

    g_out_32, g_lse_32, g_sink_32 = cp_exec._softmax_offset_backward_values(
        grad_output=grad_out,
        accum_out=accum_out_fp32,
        accum_lse=accum_lse,
        softmax_offset=sink,
    )
    g_out_16, g_lse_16, g_sink_16 = cp_exec._softmax_offset_backward_values(
        grad_output=grad_out,
        accum_out=accum_out_bf16,
        accum_lse=accum_lse,
        softmax_offset=sink,
    )
    assert g_out_16.dtype == torch.float32
    assert g_lse_16 is not None and g_lse_32 is not None
    assert g_sink_16 is not None and g_sink_32 is not None
    torch.testing.assert_close(g_out_16, g_out_32, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_lse_16, g_lse_32, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(g_sink_16, g_sink_32, rtol=2e-2, atol=2e-2)


def test_can_use_compact_direct_backward_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.randn(8, 1, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(8, 1, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(8, 1, 2, 64, dtype=torch.bfloat16)
    state = cast(
        Any,
        SimpleNamespace(
            rank_plan=SimpleNamespace(stage_plans=()),
            execution_cache=SimpleNamespace(block_masks={}),
        ),
    )
    # CPU tensors are always routed to the recorded-tape fallback.
    assert not cp_exec._can_use_compact_direct_backward(
        query=q, key=k, value=v, state=state, compile_enabled=True, sliding_window=None
    )
    # Patched internal hooks disable compact direct backward even on CUDA-like inputs.
    fake_cuda = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(8, 1, 4, 64),
        device=torch.device("cpu"),
    )
    assert cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=True,
        sliding_window=None,
    )
    assert not cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=False,
        sliding_window=None,
    )
    monkeypatch.setattr(
        cp_exec, "_run_context_parallel_forward_recorded", lambda **kw: None
    )
    assert not cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=True,
        sliding_window=None,
    )
