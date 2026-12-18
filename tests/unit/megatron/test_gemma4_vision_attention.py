"""Exact token and sparse block coverage for Gemma 4 sliding attention."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from art.megatron.model_support.gemma4_parity import (
    Gemma4ParityTrace,
    active_trace,
    compare_prompt_scores,
    expert_combine_reference,
    restore_packed_rows,
    rms_norm_probe,
    sliding_mask_row_ends,
)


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
    ends = sliding_mask_row_ends(state.block_mask_for_window(1024), window=1024)
    assert ends is not None and ends.tolist() == [1, 2, 4, 4, 5, 6, 8, 8, 9, 10]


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
    assert sliding_mask_row_ends(state.block_mask_for_window(1024), window=1024) is None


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
        ends = sliding_mask_row_ends(state.block_mask_for_window(1024), window=1024)
        assert ends is not None and ends.dtype == torch.int32
        assert torch.equal((delta < 1024) & (pos[None, :] < ends[:, None]), expected)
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


@pytest.mark.parametrize(
    ("length", "spans"),
    [
        (546, ((5, 261), (263, 523))),
        (554, ((9, 265), (271, 531))),
        (546, ((5, 265), (267, 523))),
        (554, ((9, 269), (275, 531))),
    ],
)
def test_unified_eoi_scores(length, spans):
    scores = [None] + [-1.0] * (length - 1)
    ends = [end for _, end in spans]
    for start, end in spans:
        scores[start:end] = [-9999.0] * (end - start)
        scores[end] = -float("inf")
    warm = scores.copy()
    warm[ends[-1] + 1] = -1.25
    gaps = dict(compare_prompt_scores(scores, warm, image_spans=spans))
    assert len(gaps) == length - 3 - 516
    assert gaps[ends[-1] + 1] == 0.25
    for bad in (None, -1.0, float("nan"), float("inf")):
        warm[ends[0]] = bad
        with pytest.raises(ValueError, match=f"position {ends[0]}"):
            compare_prompt_scores(scores, warm, image_spans=spans)
    warm = scores.copy()
    warm[ends[0] - 1] = -float("inf")
    with pytest.raises(ValueError, match=f"position {ends[0] - 1}"):
        compare_prompt_scores(scores, warm, image_spans=spans)
    scores[ends[0] + 1] = -float("inf")
    with pytest.raises(ValueError, match=f"position {ends[0] + 1}"):
        compare_prompt_scores(scores, scores, image_spans=spans)


def test_norm_probe_distinguishes_cast_order():
    x = torch.tensor([[1, 1, 1], [1, 2, 3]], dtype=torch.bfloat16)
    w = torch.tensor([1, 1.5, 1.625], dtype=x.dtype)
    normalized = torch.nn.functional.rms_norm(x.float(), (3,), eps=1e-6)
    once = (normalized * w.float()).to(x.dtype)
    twice = normalized.to(x.dtype) * w
    assert not torch.equal(once, twice)
    a = rms_norm_probe(x, w, 1e-6, once)
    b = rms_norm_probe(x, w, 1e-6, twice)
    assert a["fp32"] == b["round_before_scale"] == {"first_row": None, "max_abs": 0.0}
    assert a["round_before_scale"] == b["fp32"]
    assert b["fp32"]["first_row"] == 1
    assert b["fp32"]["max_abs"] == (once - twice).abs().max().item()


def test_cp_merge_on_first_bonnie_boundary():
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.executor import _stage_merge_values

    # H200 layer 0, packed row 3072, head 0, channel 0. Rank 1 attends
    # to one local key and 1023 remote keys. The stages return BF16
    # values and natural-log FP32 LSE. Isolate the two rounding sites.
    stage = torch.tensor([-0.1376953125, 0.6953125], dtype=torch.bfloat16)
    reference = torch.tensor([-0.1376953125, 0.694658100605011])
    lse = torch.tensor([13.694514274597168, 20.03003692626953])
    reference_lse = torch.tensor([13.6945161819458, 20.030044555664062])
    for logs in (lse, reference_lse):
        for values, expected in ((stage, 0.6953125), (reference, 0.69140625)):
            out, total = _stage_merge_values(
                values[:1, None].float(), logs[:1], values[1:, None], logs[1:]
            )
            assert out.dtype == total.dtype == torch.float32
            torch.testing.assert_close(total[0], logs.logsumexp(0))
            torch.testing.assert_close(out[0, 0], logs.softmax(0) @ values.float())
            assert out.bfloat16().item() == expected


def test_expert_combine_rounding_on_first_bonnie_row():
    # H200, 26B-A4B layer 0, row 0, channel 0. The same eight weighted
    # expert outputs entered both combines with the CP layout held fixed.
    ids = torch.tensor([[19, 46, 54, 58, 79, 84, 102, 114]])
    weighted = torch.tensor(
        [
            -0.01220703125,
            0.009765625,
            0.03564453125,
            -0.006988525390625,
            -0.259765625,
            -0.000881195068359375,
            0.2177734375,
            -0.00677490234375,
        ],
        dtype=torch.bfloat16,
    ).view(1, 8, 1)
    reference, ep1 = expert_combine_reference(weighted, ids, experts_per_rank=128)
    other, ep4 = expert_combine_reference(weighted, ids, experts_per_rank=32)
    assert other.item() == reference.item() == -0.023433685302734375
    assert ep1.item() == reference.bfloat16().item() == -0.0234375
    assert ep4.item() == -0.022705078125
    flat, unrounded = expert_combine_reference(
        weighted, ids, experts_per_rank=32, round_partials=False
    )
    assert torch.equal(flat, reference)
    assert torch.equal(unrounded, ep1)
    with pytest.raises(ValueError, match="one expert ID"):
        expert_combine_reference(weighted, ids[:, :-1], experts_per_rank=32)


def test_fp32_exchange_preserves_expert_partition():
    # The second rank loses a unit even in FP32. Removing a BF16 conversion
    # cannot in general make the partitioned reduction a flat FP32 sum.
    ids = torch.tensor([[0, 32, 33]])
    values = torch.tensor([2**24, -(2**24), -1], dtype=torch.bfloat16).view(1, 3, 1)
    flat, partitioned = expert_combine_reference(
        values, ids, experts_per_rank=32, round_partials=False
    )
    assert flat.item() == -1
    assert partitioned.dtype == torch.bfloat16
    assert partitioned.item() == 0


def test_dense_trace_separates_down_projection_from_its_input():
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    up = torch.nn.Linear(2, 2, bias=False)
    down = torch.nn.Linear(2, 1, bias=False)
    layer.mlp.add_module("linear_fc1", up)
    layer.mlp.add_module("linear_fc2", down)
    model = torch.nn.Sequential(layer)
    events = []
    tensors = {}
    trace = Gemma4ParityTrace(events.append, tensor_sink=tensors.__setitem__)
    with torch.no_grad():
        up.weight.copy_(torch.eye(2))
        down.weight.fill_(1)
    x = torch.tensor([[2.0, 3.0], [-1.0, 1.0]])
    for key in ("first", "second"):
        with trace.capture(model, key):
            activation = up(x).relu()
            output = down(activation)
        with torch.no_grad():
            down.weight.add_(1)
    assert events[0]["sha256"] == events[2]["sha256"]
    assert events[1]["input_sha256"] == events[3]["input_sha256"]
    assert events[1]["sha256"] != events[3]["sha256"]
    assert torch.equal(tensors["0.mlp.linear_fc2.input"], activation)
    assert torch.equal(tensors["0.mlp.linear_fc2"], output)
    assert not up._forward_hooks and not down._forward_hooks


def test_expert_trace_preserves_dispatch_keys_and_autograd():
    class Experts(torch.nn.Module):
        def forward(self, hidden, counts, probabilities):
            return hidden * probabilities[:, None], None

    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    experts = Experts()
    layer.mlp.add_module("experts", experts)
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    probabilities = torch.tensor([0.25, 0.75])
    tensors = {}
    trace = Gemma4ParityTrace(lambda _: None, tensor_sink=tensors.__setitem__)
    with trace.capture(torch.nn.Sequential(layer), "ep"):
        weighted, _ = experts(hidden, [0, 2], probabilities)
    prefix = "0.mlp.experts."
    assert torch.equal(tensors[prefix + "input"], hidden)
    assert tensors[prefix + "counts"].tolist() == [0, 2]
    assert torch.equal(tensors[prefix + "probs"], probabilities)
    assert torch.equal(tensors[prefix + "weighted"], weighted)
    assert all(not t.requires_grad for t in tensors.values())
    assert not experts._forward_hooks
    weighted.sum().backward()
    torch.testing.assert_close(hidden.grad, probabilities[:, None].expand_as(hidden))


def test_route_trace_uses_actual_dispatch_and_restores_on_error():
    class Router(torch.nn.Module):
        def gating(self, x):
            return x

        def forward(self, x):
            return self.routing(self.gating(x))

        def routing(self, logits):
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:, 0] = False
            return logits.softmax(-1), mask

    model = torch.nn.Module()
    router = Router()
    model.add_module("router", router)
    norm = torch.nn.RMSNorm(9, eps=1e-6)
    model.add_module("input_layernorm", norm)
    model = torch.nn.Sequential(model)
    logits = torch.arange(9.0)[None].repeat(2, 1)
    logits[1, 0] = 1.5
    events = []
    tensors = {}
    trace = Gemma4ParityTrace(events.append, tensor_sink=tensors.__setitem__)
    expected = router(logits)
    replay = router.routing
    with pytest.raises(RuntimeError, match="abort"):
        with trace.capture(model, "first"):
            norm(logits)
            # Simulate the first replay session binding during capture.
            setattr(router, "routing", replay)
            torch.testing.assert_close(router(logits), expected)
            raise RuntimeError("abort")
    assert active_trace() is None
    assert router.routing is replay
    assert "gating" not in vars(router)
    assert not router._forward_hooks
    assert not norm._forward_hooks
    assert torch.equal(tensors["0.router.logits"], logits)
    assert torch.equal(tensors["0.router.probs"], expected[0])
    assert events[0]["fp32"]["max_abs"] == 0
    assert events[1]["agrees"] == [True, False]
    assert events[1]["margin"] == [1.0, 0.5]
    assert events[1]["selected"] == [[r, i] for r in range(2) for i in range(1, 9)]
    with trace.capture(model, "after-swap"):
        router(logits)
    assert events[-1]["call"] == events[1]["call"] + 1
    assert events[-1]["case"] == "after-swap"


def test_trace_hashes_image_boundaries():
    class Attention(torch.nn.Module):
        art_sliding_window = 1024

        def forward(self, q, k, v, attention_bias):
            return v

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core_attention = Attention()

    layer = Layer()
    q = torch.ones(4, 1, 1, 8)
    events = []
    trace = Gemma4ParityTrace(events.append)
    for spans in ([1, 1, 2, 2], [1, 1, 1, 1], [1, 1, 2, 2]):
        state = _state(torch.tensor([spans], dtype=torch.int32))
        with trace.capture(torch.nn.Sequential(layer), "mask"):
            layer.core_attention(q, q, q, attention_bias=state)
    first, second, again = [e["mask_sha256"] for e in events]
    assert first == again and first != second


def test_cross_rank_parity_uses_packed_rows_not_rotary_positions():
    class Attention(torch.nn.Module):
        art_sliding_window = 1024

        def forward(self, q, k, v, attention_bias):
            return v

    model = torch.nn.Module()
    attention = Attention()
    model.add_module("core_attention", attention)
    model = torch.nn.Sequential(model)
    sink = {}
    trace = Gemma4ParityTrace(
        lambda _: None, tensor_sink=lambda name, t: sink.update({name: t.clone()})
    )
    layout = SimpleNamespace(
        ownership_ranges_by_rank=(((0, 1, 0), (4, 6, 1)), ((1, 4, 0),))
    )
    # Two sibling branches can contain the same positions. Only the packed
    # indices, including the non-contiguous ownership of rank 0, are unique.
    positions = torch.tensor([0, 1, 2, 3, 2, 3])
    inputs = torch.arange(12.0).view(6, 1, 1, 2).requires_grad_()
    shards = []
    for rank, order in enumerate(([0, 4, 5, 0], [1, 2, 3])):
        bias = SimpleNamespace(
            rank_plan=SimpleNamespace(rank=rank, token_layout_index=layout),
            execution_cache=SimpleNamespace(block_masks={}),
        )
        local = inputs[order]
        with trace.capture(model, "packed"):
            trace.decoder(positions[order][None], local)
            attention(local, local, local, attention_bias=bias)
        assert not sink["0.core_attention.v"].requires_grad
        assert torch.equal(sink["0.core_attention.v"], sink["0.core_attention"])
        shards.append((sink["packed_rows"], sink["0.core_attention"]))
    assert shards[0][0].tolist() == [0, 4, 5, -1]
    assert torch.equal(restore_packed_rows(shards[::-1], row_count=6), inputs)
    for bad in (shards[:1], [shards[0], shards[0]], [(positions, inputs)]):
        with pytest.raises(ValueError, match="exactly once"):
            restore_packed_rows(bad, row_count=6)
    with pytest.raises(ValueError, match="one int64"):
        restore_packed_rows([(positions[:2], inputs)], row_count=6)


def test_vision_precision_restores_operator_state():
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


@pytest.mark.parametrize("width", [2816, 3840])
def test_embedding_multiplier_rounded_before_product(monkeypatch, width):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.gemma.gemma3_provider import (
        Gemma3LanguageModelEmbedding,
    )
    from megatron.core.models.common.embeddings.language_model_embedding import (
        LanguageModelEmbedding,
    )

    from art.megatron.model_support.gemma4_parity import sampler_embedding_scale

    raw = torch.linspace(-0.125, 0.125, width, dtype=torch.float32).bfloat16()
    embedding = Gemma3LanguageModelEmbedding.__new__(Gemma3LanguageModelEmbedding)
    torch.nn.Module.__init__(embedding)
    embedding.config = SimpleNamespace(hidden_size=width)
    embedding.word_embeddings = torch.nn.Embedding.from_pretrained(raw[None])
    monkeypatch.setattr(LanguageModelEmbedding, "forward", lambda self: raw)
    # FP32 multiplication, with the same representable constant as the sampler.
    rounded = torch.tensor(width**0.5).bfloat16().float()
    reference = (raw.float() * rounded).bfloat16()
    assert not torch.equal(reference, (raw.float() * (width**0.5)).bfloat16())
    with sampler_embedding_scale(embedding):
        torch.testing.assert_close(embedding(), reference, atol=0, rtol=0)
    assert "forward" not in vars(embedding)


def test_image_trace_detects_stale_rows_and_separates_patch_layouts():
    events = []
    trace = Gemma4ParityTrace(events.append, image_cache={})
    layout = torch.tensor([[0, 0], [1, 0]])
    first = torch.ones((2, 3))
    changed = first.clone()
    changed[1, 2] = 4
    trace.image("image", layout, first, first)
    cached = trace.image("image", layout, changed, changed)
    assert torch.equal(cached, first)
    assert events[-1]["cache_hit"] and events[-1]["first_row"] == 1
    assert events[-1]["max_abs"] == 3
    trace.image("image", layout.flip(0), changed, changed)
    assert not events[-1]["cache_hit"]


def test_vision_attention_reference_gqa_and_masked_padding():
    from art.megatron.model_support.gemma4_parity import vision_attention_reference

    # First two rows are one bidirectional image, the third can only see
    # the last image row and itself. The fourth is CP padding.
    mask = torch.tensor(
        [
            [True, True, False],
            [True, True, False],
            [False, True, True],
            [False, False, False],
        ]
    )
    q = torch.zeros(1, 2, 4, 1, dtype=torch.bfloat16)
    q[0, 1, 0] = 1
    k = torch.tensor([[[[1.0], [0.0], [0.0]]]], dtype=torch.bfloat16)
    v = torch.tensor([[[[4.0], [2.0], [6.0]]]], dtype=torch.bfloat16)
    actual = vision_attention_reference(
        q,
        k,
        v,
        block_mask=SimpleNamespace(mask_mod=lambda b, h, i, j: mask[i, j]),
        scale=1.0,
    )
    expected = torch.tensor([3.0, 3.0, 4.0, 0.0]).repeat(1, 2, 1)
    expected[0, 1, 0] = 2 + 2 * torch.sigmoid(torch.tensor(1.0))
    torch.testing.assert_close(actual[..., 0], expected)
