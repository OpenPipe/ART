"""Exact token and sparse block coverage for Gemma 4 sliding attention."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch


def _dense(mask):
    """Evaluate the actual sparse tables, including implicit full blocks."""
    q, k = mask.shape[-2:]
    qi = torch.arange(q)[:, None]
    ki = torch.arange(k)[None, :]
    qb, kb = mask.BLOCK_SIZE

    def table(counts, indices):
        blocks = torch.zeros_like(indices, dtype=torch.bool)
        for row, count in enumerate(counts[0, 0]):
            blocks[0, 0, row, indices[0, 0, row, :count].long()] = True
        return blocks[0, 0][qi // qb, ki // kb]

    partial = table(mask.kv_num_blocks, mask.kv_indices)
    full = table(mask.full_kv_num_blocks, mask.full_kv_indices)
    assert not (partial & full).any()
    return full | (partial & mask.mask_mod(0, 0, qi, ki))


def _state(spans, *, enabled=True):
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from art.megatron.flex_attn.attention import create_prefix_tree_attention_state

    group = torch.ones_like(spans)
    return create_prefix_tree_attention_state(
        group,
        group,
        input_pos=torch.arange(spans.numel())[None],
        sliding_windows=(1024,),
        image_span_id=spans if enabled else None,
    )


def test_hf_boundary_and_text_only_graph(monkeypatch) -> None:
    from transformers.models.gemma4 import modeling_gemma4
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4TextConfig,
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )
    from transformers.models.gemma4.processing_gemma4 import Gemma4Processor

    from art.transformers.patches import _preprocess_mask_arguments

    # Use HF's original helper. ART's mRoPE wrapper predates the cache= keyword.
    monkeypatch.setattr(
        modeling_gemma4, "_preprocess_mask_arguments", _preprocess_mask_arguments
    )
    tokens = [[7, 255999, 258880, 258880, 258882, 255999, 258880, 258880, 258882, 9]]
    processor = object.__new__(Gemma4Processor)
    processor.image_token_id = 258880
    processor.video_token_id = 258884
    processor.audio_token_id = 258881
    types = torch.tensor(processor.create_mm_token_type_ids(tokens))
    blocks = get_block_sequence_ids_for_mask(types, torch.device("cpu"))
    spans = torch.tensor([[0, 0, 1, 1, 0, 0, 2, 2, 0, 0]], dtype=torch.int32)
    assert torch.equal(blocks + 1, spans)
    config = Gemma4TextConfig(sliding_window=1024, use_bidirectional_attention="vision")
    config._attn_implementation = "eager"
    masks = create_masks_for_vision_model(
        config,
        torch.zeros(1, spans.numel(), 8),
        None,
        None,
        torch.arange(spans.numel())[None],
        blocks,
    )
    state = _state(spans)
    plain = _state(spans, enabled=False)
    assert torch.equal(_dense(state.block_mask), masks["full_attention"][0, 0] == 0)
    assert torch.equal(
        _dense(state.block_mask_for_window(1024)), masks["sliding_attention"][0, 0] == 0
    )
    assert torch.equal(
        _dense(plain.block_mask_for_window(1024)), _dense(plain.block_mask)
    )
    assert state.block_mask.mask_mod.__code__ is plain.block_mask.mask_mod.__code__
    assert (
        len(plain.block_mask_for_window(1024).mask_mod._art_interval_mask_buffers) == 7
    )
    bidi_mask_mod = state.block_mask_for_window(1024).mask_mod
    assert bidi_mask_mod._art_sliding_window == 1024
    assert len(bidi_mask_mod._art_interval_mask_buffers) == 10


def test_sibling_images_and_shared_prefix() -> None:
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from art.megatron.flex_attn.attention import create_prefix_tree_attention_state

    groups = torch.tensor([[1, 1, 1, 2, 2, 3, 3]])
    state = create_prefix_tree_attention_state(
        groups,
        torch.ones_like(groups),
        input_pos=torch.tensor([[0, 1, 2, 3, 4, 3, 4]]),
        image_span_id=torch.tensor([[0, 1, 1, 2, 2, 3, 3]]),
        sliding_windows=(1024,),
    )
    result = _dense(state.block_mask_for_window(1024))
    assert result[1, 2] and result[3, 4] and result[5, 6]
    assert result[3:, :3].all()
    assert not result[:3, 3:].any()
    assert not result[3:5, 5:].any() and not result[5:, 3:5].any()


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_image_straddles_cp_ranks_and_sliding_window(cp: int) -> None:
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.core_attention import (
        prepare_vision_sliding_masks,
    )
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.context_parallel.types import (
        ArtContextParallelState,
        ContextParallelConfig,
        CpBlockMaskVariant,
        RankRuntimePlan,
    )

    # Repeated adjacent images without a delimiter must not merge.
    spans = torch.tensor([[0, *([1] * 1120), *([2] * 150), 0]], dtype=torch.int32)
    length = spans.numel()
    pos = torch.arange(length)
    delta = pos[:, None] - pos[None, :]
    same = (spans.T == spans) & (spans.T != 0)
    expected = ((delta >= 0) | same) & (delta.abs() < 1024)
    if cp == 1:
        state = _state(spans)
        assert torch.equal(_dense(state.block_mask_for_window(1024)), expected)
        assert torch.equal(_dense(state.block_mask), delta >= 0)
        return
    # Uneven, non-monotonic ownership and collective padding.
    chunks = torch.tensor_split(pos, [i * (length // cp) + 1 for i in range(1, cp)])[
        ::-1
    ]
    counts = tuple(chunk.numel() for chunk in chunks)
    layout = TokenLayoutIndex(
        tuple(((int(idx[0]), int(idx[-1]) + 1, 0),) for idx in chunks),
        counts,
    )
    for rank, queries in enumerate(chunks):
        cp_state = ArtContextParallelState(
            rank_plan=cast(
                RankRuntimePlan, SimpleNamespace(token_layout_index=layout, rank=rank)
            ),
            cp_group=None,
            config=ContextParallelConfig(),
            group_ids=torch.ones_like(pos),
            parent_ids=torch.ones_like(pos),
            input_pos=pos,
            block_mask_variants=(CpBlockMaskVariant((128, 64), 1024),),
        )
        prepare_vision_sliding_masks(
            cp_state, spans, queries[None], torch.device("cpu")
        )
        mask = cp_state.execution_cache.block_masks["vision", 1024]
        actual = _dense(mask).reshape(len(queries), cp, max(counts))
        for peer, keys in enumerate(chunks):
            assert torch.equal(actual[:, peer, : len(keys)], expected[queries][:, keys])
            assert not actual[:, peer, len(keys) :].any()


def test_compiled_mask_reuses_graph_across_batches() -> None:
    from torch._dynamo.testing import CompileCounter
    from torch.nn.attention.flex_attention import flex_attention

    counter = CompileCounter()

    @torch.compile(backend=counter, fullgraph=True)
    def attend(q, mask):
        return flex_attention(q, q, q, block_mask=mask)

    q = torch.randn(1, 1, 128, 16)
    spans = torch.ones((1, 128), dtype=torch.int32)
    plain = _state(spans, enabled=False).block_mask_for_window(1024)
    first = _state(spans).block_mask_for_window(1024)
    spans[:, 64:] = 2
    second = _state(spans).block_mask_for_window(1024)
    causal = attend(q, plain)
    bidi = attend(q, first)
    warm_count = counter.frame_count
    split = attend(q, second)
    torch.testing.assert_close(attend(q, plain), causal)
    assert not torch.equal(bidi, causal)
    assert not torch.equal(split, bidi)
    assert counter.frame_count == warm_count


def test_vision_precision_restores_operator_state() -> None:
    from art.megatron.vision import _ieee_fp32_compute

    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    if not hasattr(matmul, "fp32_precision") or not hasattr(cudnn, "conv"):
        pytest.skip("Requires operator-specific PyTorch precision settings")

    # Reading the old cudnn.allow_tf32 flag can itself raise in this state.
    def current():
        return (
            matmul.fp32_precision,
            cudnn.conv.fp32_precision,
            cudnn.rnn.fp32_precision,
        )

    saved = current()
    try:
        matmul.fp32_precision = "none"
        cudnn.conv.fp32_precision = "ieee"
        cudnn.rnn.fp32_precision = "tf32"
        before = current()
        with pytest.raises(RuntimeError, match="projection failed"):
            with _ieee_fp32_compute():
                with _ieee_fp32_compute():
                    assert current() == ("ieee", "ieee", "tf32")
                assert matmul.fp32_precision == "ieee"
                raise RuntimeError("projection failed")
        assert current() == before
    finally:
        matmul.fp32_precision, cudnn.conv.fp32_precision, cudnn.rnn.fp32_precision = (
            saved
        )
