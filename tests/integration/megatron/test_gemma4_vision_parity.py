"""H200 gates. Run pytest -s -k embeddings, then torchrun --standalone
--nproc-per-node={1,4} -m pytest -s -k logits on this file.

The VLM test uses the HF language model as a harness. Only sliding attention
is replaced, keeping the text weights, full layers and prompt identical.
"""

import hashlib
import io
import os
import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
from PIL import Image
import pytest
import torch
import torch.distributed as dist

from art.megatron.vision import (
    ImageInput,
    _ieee_fp32_compute,
    load_vision_sidecar,
    packed_image_span_ids,
)


def _sample(processor, budget, size, offset=1):
    rgb = Image.fromarray(
        np.random.default_rng(42).integers(256, size=(*size, 3), dtype=np.uint8)
    )
    data = io.BytesIO()
    rgb.save(data, format="PNG")
    raw = data.getvalue()
    inputs = processor(images=[rgb], max_soft_tokens=budget, return_tensors="pt")
    length = int(inputs.pop("num_soft_tokens_per_image")[0])
    image = ImageInput(
        raw, hashlib.sha256(raw).hexdigest(), length, offset, (1, 1, length)
    )
    return image, inputs


def _check_embedding_scale(model, device):
    """Exercise the Bridge embedding on checkpoint text and boundary rows."""
    from megatron.bridge.models.gemma.gemma3_provider import (
        Gemma3LanguageModelEmbedding,
    )

    from art.megatron.model_support.gemma4_parity import sampler_embedding_scale

    weights = model.get_input_embeddings().weight[[2, 255999, 258882, 1001]].bfloat16()
    width = weights.size(-1)
    # Avoid initializing a process group for four local vocabulary rows.
    embedding = Gemma3LanguageModelEmbedding.__new__(Gemma3LanguageModelEmbedding)
    torch.nn.Module.__init__(embedding)
    embedding.config = SimpleNamespace(
        hidden_size=width,
        use_mup=False,
        fp32_residual_connection=False,
        sequence_parallel=False,
    )
    embedding.word_embeddings = torch.nn.Embedding.from_pretrained(weights)
    embedding.tokentype_embeddings = None
    embedding.add_position_embedding = False
    embedding.reduce_scatter_embeddings = False
    embedding.embedding_dropout = torch.nn.Identity()
    ids = torch.arange(4, device=device)[None]
    original = embedding(input_ids=ids, position_ids=None)
    with sampler_embedding_scale(embedding):
        actual = embedding(input_ids=ids, position_ids=None)
    torch.testing.assert_close(
        embedding(input_ids=ids, position_ids=None), original, atol=0, rtol=0
    )
    scale = torch.tensor(width**0.5, dtype=torch.bfloat16, device=device)
    reference = (weights.float() * scale.float()).bfloat16()
    torch.testing.assert_close(actual[:, 0], reference, atol=0, rtol=0)
    assert not torch.equal(reference, (weights.float() * (width**0.5)).bfloat16())


@pytest.mark.parametrize("variant", ["26B-A4B", "31B", "12B", "E4B"])
@torch.no_grad()
def test_embeddings(variant):
    from transformers import AutoImageProcessor, AutoModelForImageTextToText

    name = f"google/gemma-4-{variant}-it"
    device = torch.device("cuda", 0)
    model = AutoModelForImageTextToText.from_pretrained(
        name,
        dtype=torch.float32,
        device_map=device,
    ).eval()
    processor = AutoImageProcessor.from_pretrained(name)
    sidecar = load_vision_sidecar(name, device=device)
    assert sidecar is not None
    if variant in ("26B-A4B", "12B"):
        _check_embedding_scale(model, device)
    for budget in (70, 280, 560, 1120):
        for size in ((384, 640), (512, 512)):
            image, inputs = _sample(processor, budget, size)
            with _ieee_fp32_compute():
                expected = model.get_image_features(
                    **inputs.to(device), return_dict=True
                ).pooler_output[0]
            actual = sidecar.encode_images([image], device=device, dtype=torch.float32)[
                image.sha256
            ]
            cosine = torch.nn.functional.cosine_similarity(
                actual.flatten().double(), expected.flatten().double(), dim=0
            ).item()
            maximum = (actual - expected).abs().max().item()
            print(
                variant,
                size,
                budget,
                image.num_tokens,
                "cosine",
                cosine,
                "max_abs",
                maximum,
            )
            assert cosine > 0.999999
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _attention_state(spans, cp, device, head_dim):
    from art.megatron.context_parallel.core_attention import (
        prepare_vision_sliding_masks,
    )
    from art.megatron.context_parallel.executor import (
        prepare_context_parallel_execution_state,
    )
    from art.megatron.context_parallel.runtime import (
        _dispatch_tensor,
        prepare_megatron_context_parallel_state,
    )
    from art.megatron.context_parallel.types import (
        ContextParallelConfig,
        CpBlockMaskVariant,
        ParallelTopology,
    )
    from art.megatron.flex_attn.compiled import flash_sparse_block_size_for_head_dim
    from art.megatron.prefix_tree_state import create_prefix_tree_state

    group = torch.ones_like(spans, dtype=torch.long)
    pos = torch.arange(group.numel())[None]
    if cp == 1:
        state = create_prefix_tree_state(
            group,
            group,
            input_pos=pos,
            target_device=device,
            sliding_windows=(1024,),
            image_span_id=spans if spans.any() else None,
            attention_head_dim=head_dim,
        )
        return state, pos[0].to(device)

    block_size = flash_sparse_block_size_for_head_dim(
        head_dim=head_dim, head_dim_v=head_dim, device=device
    )
    state, plan, _, multiple = prepare_megatron_context_parallel_state(
        micro=dict(
            tokens=pos,
            input_pos=pos,
            group_ids=group,
            parent_ids=group,
            assistant_mask=group.bool(),
            logprobs=group.float(),
            advantages=group.float(),
            weights=group.float(),
            pixel_values=[None],
            image_grid_thw=[None],
            moe_routing_replay=None,
        ),
        topology=ParallelTopology(cp=cp),
        config=ContextParallelConfig(planner_chunk_size=128),
        cp_group=dist.group.WORLD,
        cp_rank=dist.get_rank(),
        block_mask_variants=(CpBlockMaskVariant(block_size, 1024),),
        target_device=device,
    )
    local = _dispatch_tensor(pos, rank_plan=plan, pad_value=-1, pad_multiple=multiple)
    assert local.min() >= 0
    if spans.any():
        prepare_vision_sliding_masks(state, spans, local, device)
    else:
        prepare_context_parallel_execution_state(state=state, device=device)
    return state, local[0].to(device)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or os.getenv("LOCAL_WORLD_SIZE") != "4"
    or os.getenv("WORLD_SIZE") != "4",
    reason="Requires torchrun --standalone --nproc-per-node=4 on one NVLink node",
)
@torch.no_grad()
def test_hybridep_combine_rounding(request):
    """Isolate the 26B expert reduction from attention and CP query layout."""
    from art.megatron.model_support.gemma4_parity import expert_combine_reference

    hybrid = pytest.importorskip("deep_ep.hybrid_ep_buffer")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
        request.addfinalizer(dist.destroy_process_group)
    rng = torch.Generator(device=device).manual_seed(1321 + dist.get_rank())
    buffer = hybrid.HybridEPBuffer(
        dist.group.WORLD,
        2816,
        512,
        32,
        num_sms_dispatch_api=24,
        num_sms_combine_api=24,
    )
    # 1,633 prompt tokens + 63 generated inputs split over eight CP ranks.
    # The next two shapes exercise buffer reuse across an uneven length change.
    for n in (212, 339, 170):
        buffer.set_num_tokens_per_rank(n)
        x = torch.randn(n, 2816, dtype=torch.bfloat16, device=device, generator=rng)
        top = torch.randn(n, 128, device=device, generator=rng).topk(8)
        weights = top.values.softmax(dim=1)
        probs = torch.zeros(n, 128, device=device).scatter_(1, top.indices, weights)
        rows, p, _, _, handle = buffer.dispatch_with_permute(
            hidden=x,
            routing_map=probs != 0,
            probs=probs,
            num_of_experts_per_rank=32,
        )
        # Each expert returns its input weighted by its route probability.
        # The independent oracle never consumes the dispatcher's mappings.
        weighted = (rows.float() * p[:, None]).bfloat16()
        actual, _ = buffer.combine_with_unpermute(hidden=weighted, handle=handle)
        local = (x[:, None].float() * weights[:, :, None]).bfloat16()
        flat, rounded = expert_combine_reference(
            local, top.indices, experts_per_rank=32
        )
        _, unrounded = expert_combine_reference(
            local, top.indices, experts_per_rank=32, round_partials=False
        )
        assert torch.equal(unrounded, flat.bfloat16())
        assert not torch.equal(rounded, unrounded)
        assert torch.equal(actual, rounded)


@pytest.mark.parametrize("variant", ["31B", "12B"])
@torch.no_grad()
def test_logits(variant, monkeypatch, request):
    from megatron.core.transformer.enums import AttnMaskType
    from transformers import AutoImageProcessor, AutoModelForImageTextToText
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from art.megatron.context_parallel.core_attention import (
        ArtContextParallelCoreAttention,
    )
    from art.transformers.patches import _preprocess_mask_arguments

    # Each deployment has one geometry. Sharing a Dynamo cache between 31B
    # and 12B promotes a mask scalar to a SymInt unsupported by FLASH.
    torch.compiler.reset()
    cp = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if cp > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
        request.addfinalizer(dist.destroy_process_group)
    name = f"google/gemma-4-{variant}-it"
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
    ).eval()
    processor = AutoImageProcessor.from_pretrained(name)
    sidecar = load_vision_sidecar(name, device=device)
    assert sidecar is not None
    model.model.embed_vision.float()
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower.float()
    ids = [2]
    images = []
    pixels = []
    for size in ((480, 672), (672, 480)):
        image, inputs = _sample(processor, 560, size, len(ids) + 1)
        pixels.append(inputs)
        ids.extend([255999, *([258880] * image.num_tokens), 258882])
        images.append(image)
    ids.extend([1001, 2345, 674, 456, 235, 179, 456, 108])
    assert len(ids) > 1024
    embeddings = sidecar.encode_images(images, device=device)
    tokens = torch.tensor([ids], device=device)
    spans = packed_image_span_ids([torch.arange(len(ids))], [images], len(ids))
    assert spans is not None

    # Unified's raw forward in HF 5.26 applies a generic block overlay to
    # global layers too. Its generation path uses the Gemma-specific masks.
    # Restore HF's cache= signature for the reference instead of ART's
    # legacy mRoPE wrapper, which accepts past_key_values=.
    monkeypatch.setattr(
        sys.modules[type(model).__module__],
        "_preprocess_mask_arguments",
        _preprocess_mask_arguments,
    )
    types = (tokens == 258880).long()
    masks = model.create_masks_for_generate(
        model.config,
        model.get_input_embeddings()(tokens),
        None,
        None,
        None,
        mm_token_type_ids=types,
    )

    def logits(keep=8, **vision):
        return model(
            input_ids=tokens,
            attention_mask=masks,
            mm_token_type_ids=types,
            **vision,
            use_cache=False,
            logits_to_keep=keep,
        ).logits.float()

    with _ieee_fp32_compute():
        # Use the row predicting EOI for each image, independently of the
        # final eight text scores used in the attention comparison.
        ends = [image.offset + image.num_tokens for image in images]
        keep = torch.tensor(
            [e - 1 for e in ends] + list(range(len(ids) - 8, len(ids))), device=device
        )
        reference = logits(
            keep=keep if variant == "12B" else 8,
            pixel_values=torch.cat([p.pixel_values for p in pixels]).to(device),
            image_position_ids=torch.cat([p.image_position_ids for p in pixels]).to(
                device
            ),
        )
    if variant == "12B":
        from transformers.generation.logits_process import SuppressTokensLogitsProcessor

        raw = reference[0, :2]
        suppress = SuppressTokensLogitsProcessor(
            model.generation_config.suppress_tokens, device=str(device)
        )
        masked = suppress(tokens, raw.clone())
        assert torch.isfinite(raw[:, 258882]).all()
        assert torch.isneginf(masked[:, 258882]).all()
        assert torch.equal(raw[:, 1001], masked[:, 1001])
        reference = reference[:, 2:]
    outputs = SimpleNamespace(pooler_output=tuple(embeddings[i.sha256] for i in images))
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    config = model.config.text_config
    assert config.sliding_window == 1024
    sliding = config.per_layer_config["sliding_attention"]
    attention = ArtContextParallelCoreAttention(
        cast(
            Any,
            SimpleNamespace(
                tensor_model_parallel_size=1,
                kv_channels=sliding.head_dim,
                num_attention_heads=config.num_attention_heads,
                num_query_groups=sliding.num_key_value_heads,
                softmax_type="vanilla",
            ),
        ),
        1,
        AttnMaskType.causal,
        "self",
        softmax_scale=1.0,
    )
    attention.art_sliding_window = config.sliding_window

    def flex(module, q, k, v, mask, **kwargs):
        if not getattr(module, "is_sliding", False):
            return sdpa(module, q, k, v, mask, **kwargs)
        local = attention(
            *(x.permute(2, 0, 1, 3)[indices] for x in (q, k, v)),
            attention_mask=None,
            attention_bias=state,
        )
        result = q.new_zeros(q.size(2), 1, q.size(1), q.size(3))
        result[indices] = local.view(len(indices), 1, q.size(1), q.size(3))
        if cp > 1:
            dist.all_reduce(result)
        return result.transpose(0, 1), None

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", flex)
    errors = []
    for enabled in (False, True):
        state, indices = _attention_state(
            spans if enabled else torch.zeros_like(spans), cp, device, sliding.head_dim
        )
        actual = logits(mm_encoder_outputs={"image": outputs})
        diff = (actual - reference).abs()
        errors.append(diff.mean().item())
        cosine = torch.nn.functional.cosine_similarity(actual, reference, dim=-1).mean()
        if cp == 1 or dist.get_rank() == 0:
            print(
                f"{variant} CP={cp} bidi={enabled} length={len(ids)} "
                f"mean_abs={errors[-1]} max_abs={diff.max().item()} cosine={cosine.item()}"
            )
    assert errors[1] < errors[0]
    assert cosine > 0.999


@torch.no_grad()
def test_unified_adjacent_images():
    """Reproduce 12B's unequal spans, numbered and reversed, with real HF processing."""
    from PIL import ImageDraw
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedVisionConfig,
    )
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import (
        Gemma4UnifiedImageProcessor,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedVisionEmbedder,
    )

    from art.megatron.model_support.gemma4_parity import Gemma4ParityTrace
    from art.megatron.vision import Gemma4UnifiedVisionSidecar
    from art.trainer_rank._impl import _build_vision_scatter

    device = torch.device("cpu")
    # A small projection keeps this regression runnable offline. The same test
    # accepts a local 12B snapshot with the original vision weights.
    snapshot = os.environ.get("ART_GEMMA4_UNIFIED_SNAPSHOT")
    if snapshot:
        sidecar = load_vision_sidecar(snapshot, device=device)
        assert isinstance(sidecar, Gemma4UnifiedVisionSidecar)
    else:
        cfg = Gemma4UnifiedVisionConfig(mm_embed_dim=16, output_proj_dims=16)
        text = SimpleNamespace(hidden_size=16, use_bidirectional_attention="vision")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            model = Gemma4UnifiedVisionEmbedder(cfg, cast(Any, text)).eval()
        sidecar = Gemma4UnifiedVisionSidecar(
            SimpleNamespace(
                image_token_id=258880,
                boi_token_id=255999,
                eoi_token_id=258882,
                text_config=text,
            ),
            Gemma4UnifiedImageProcessor(),
            model,
        )
    red = Image.new("RGB", (256, 256), "red")
    blue = Image.new("RGB", (240, 160), "yellow")
    ImageDraw.Draw(blue).ellipse(
        (60, 20, 180, 140), fill="blue", outline="black", width=3
    )
    events = []
    trace = Gemma4ParityTrace(events.append, image_cache={})
    reference = {}
    for rgb, length in ((red, 256), (blue, 260)):
        inputs = sidecar.image_processor(
            images=[rgb], max_soft_tokens=280, return_tensors="pt"
        )
        positions = inputs["image_position_ids"]
        pooled = sidecar.vision_model(
            inputs["pixel_values"], positions, return_dict=True
        ).pooler_output
        # Independent reference strips only the trailing padded patches.
        assert (positions[0, :length] >= 0).all() and (
            positions[0, length:] == -1
        ).all()
        reference[id(rgb)] = pooled[0, :length].clone()

    for reverse in (False, True):
        for numbered in (False, True):
            images = []
            offset = 4
            order = (blue, red) if reverse else (red, blue)
            for rgb in order:
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                data = buf.getvalue()
                length = len(reference[id(rgb)])
                offset += 5 if numbered else 1  # Optional four-token label and BOI.
                images.append(
                    ImageInput(
                        data,
                        hashlib.sha256(data).hexdigest(),
                        length,
                        offset,
                        (1, 1, length),
                    )
                )
                offset += length + 1
            n = offset + 22
            assert n == (554 if numbered else 546)
            with trace.capture(torch.nn.Identity(), f"{reverse}/{numbered}"):
                # One shared prefix and an extra occurrence, encoded only once.
                embeddings = sidecar.encode_images(
                    [*images, images[0]],
                    device=device,
                    dtype=torch.float32,
                )
            spans = packed_image_span_ids([torch.arange(n)], [images], n)
            assert spans is not None
            # Exercise the same row mapping as TrainerRank, in nonmonotonic CP order.
            uids = torch.arange(n).roll(128)
            scatter = _build_vision_scatter(
                batch=cast(
                    Any,
                    SimpleNamespace(
                        tokens=torch.zeros(1, n),
                        segments=[
                            SimpleNamespace(
                                sequence_indices=[0], start=0, end=n, packed_start=0
                            )
                        ],
                    ),
                ),
                items=[cast(Any, SimpleNamespace(images=images))],
                vision_embeddings=embeddings,
                local_token_uids=uids,
                sequence_parallel=False,
                tp_size=1,
                tp_rank=0,
                device=device,
            )
            dst = uids[scatter.dst_rows]
            assert torch.equal(dst.sort().values, spans[0].nonzero().flatten())
            actual = scatter.packed_embeddings[scatter.src_rows[dst.argsort()]]
            expected = torch.cat([reference[id(rgb)] for rgb in order])
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            for i, img in enumerate(images, 1):
                end = img.offset + img.num_tokens
                assert (spans[0, img.offset : end] == i).all()
                assert spans[0, end] == spans[0, img.offset - 1] == 0
    projects = [e for e in events if e["op"] == "project"]
    assert len(projects) == 8
    for i, e in enumerate(projects):
        assert e["max_abs"] == 0.0 and e["sha256"] == e["recomputed_sha256"]
        assert e["cache_hit"] == (i >= 2)
        assert e["previous_sha256"] == (None if i < 2 else e["sha256"])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper FLASH query blocks",
)
@torch.no_grad()
def test_hopper_vision_query_block_boundaries():
    """Replay CP8 rank 4, including the first changed row in both Core models."""
    from art.megatron.context_parallel.core_attention import (
        prepare_vision_sliding_masks,
    )
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.context_parallel.types import (
        ArtContextParallelState,
        ContextParallelConfig,
        CpBlockMaskVariant,
    )
    from art.megatron.flex_attn.attention import FlexAttentionWrapper
    from art.megatron.flex_attn.compiled import flash_sparse_block_size_for_head_dim
    from art.megatron.model_support.gemma4_parity import vision_attention_reference

    device = torch.device("cuda")
    block = flash_sparse_block_size_for_head_dim(
        head_dim=256, head_dim_v=256, device=device
    )
    pos = torch.arange(1696)
    spans = torch.zeros_like(pos, dtype=torch.int32)[None]
    spans[:, 1059:1315] = 1
    spans[:, 1320:1576] = 2
    layout = TokenLayoutIndex(
        tuple(((i * 212, (i + 1) * 212, 0),) for i in range(8)), (212,) * 8
    )
    state = ArtContextParallelState(
        rank_plan=cast(Any, SimpleNamespace(token_layout_index=layout, rank=4)),
        cp_group=None,
        config=ContextParallelConfig(),
        group_ids=torch.ones_like(pos),
        parent_ids=torch.ones_like(pos),
        input_pos=pos,
        block_mask_variants=(CpBlockMaskVariant(block, 1024),),
    )
    kernel = FlexAttentionWrapper()
    rng = torch.Generator(device=device).manual_seed(1321)

    def tensor(heads):
        x = torch.randn(1696, 1, heads, 256, device=device, generator=rng)
        return (x * 0.25).bfloat16().permute(1, 2, 0, 3)

    q, k, v = tensor(16), tensor(8), tensor(8)
    lo, hi = 848, 1060

    def run(start, end):
        prepare_vision_sliding_masks(state, spans, pos[None, start:end], device)
        mask = state.execution_cache.block_masks["vision", 1024]
        # Only the rank's own queries contain data. The extra rows restore
        # CP1's full vs partial KV block classification without gathering Q.
        local = torch.zeros_like(q[:, :, start:end])
        local[:, :, lo - start : hi - start] = q[:, :, lo:hi]
        y = kernel(local, k, v, block_mask=mask, scale=1.0, enable_gqa=True)
        return y[:, :, lo - start : hi - start], mask

    torch.compiler.reset()
    try:
        full, _ = run(0, len(pos))
        native, mask = run(lo, hi)
        aligned, _ = run(lo - lo % block[0], hi + (-hi) % block[0])
        torch.testing.assert_close(aligned, full, atol=0, rtol=0)
        ref = vision_attention_reference(
            q[:, :, lo:hi], k, v, block_mask=mask, scale=1.0
        )
        for out in (native, aligned):
            assert (out.float() - ref).square().mean().sqrt() < 0.002
    finally:
        torch.compiler.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper global Triton attention",
)
@torch.no_grad()
def test_hopper_global_partial_query_block():
    """CP8 rank 0 has 212 real rows and 44 padding rows at global layer 5."""
    from torch.nn.attention.flex_attention import create_block_mask

    from art.megatron.context_parallel.executor import FlexAttentionKernel
    from art.megatron.flex_attn.attention import FlexAttentionWrapper
    from art.megatron.model_support.gemma4_parity import vision_attention_reference

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(1321)
    n, padded, total = 212, 256, 1696

    def tensor(heads):
        t = torch.randn(total, 1, heads, 512, device=device, generator=rng)
        return (t * 0.25).bfloat16().permute(1, 2, 0, 3)

    q, k, v = tensor(16), tensor(1), tensor(1)
    stage = FlexAttentionKernel(
        compile_enabled=True, triton_num_stages_2_head_dims=(512,)
    )
    dense = FlexAttentionWrapper(triton_num_stages_2_head_dims=(512,))

    def mask(size, queries, keys):
        def causal(b, h, i, j):
            return (i >= j) & (i < queries) & (j < keys)

        return create_block_mask(
            causal, None, None, size, size, device="cuda", BLOCK_SIZE=128
        )

    def run(m):
        local = [
            torch.nn.functional.pad(x[:, :, :n], (0, 0, 0, padded - n)).contiguous()
            for x in (q, k, v)
        ]
        out, lse = stage.run(*local, block_mask=m, scale=1.0, enable_gqa=True)
        return out[:, :, :n], lse[:, :, :n]

    torch.compiler.reset()
    try:
        whole = dense(
            q, k, v, block_mask=mask(total, total, total), scale=1.0, enable_gqa=True
        )[:, :, :n]
        # Change visibility only for the discarded padding queries. Block
        # [128:256, 0:128] then moves from partial to full. No remote stage
        # contributes to rank 0 or changes any valid row's causal key set.
        native, extended = mask(padded, n, n), mask(padded, padded, n)
        assert native.full_kv_num_blocks is not None
        assert extended.full_kv_num_blocks is not None
        assert native.full_kv_num_blocks[0, 0, 1] == 0
        assert extended.full_kv_num_blocks[0, 0, 1] == 1
        orig, lse = run(native)
        aligned, other_lse = run(extended)
        ref = vision_attention_reference(
            q[:, :, :n], k[:, :, :n], v[:, :, :n], block_mask=native, scale=1.0
        )
        assert torch.equal(orig[:, :, :128], whole[:, :, :128])
        assert torch.equal(aligned, whole)
        torch.testing.assert_close(lse, other_lse, atol=2e-5, rtol=0)
        for out in (orig, aligned):
            assert (out.float() - ref).square().mean().sqrt() < 0.002
    finally:
        torch.compiler.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper FLASH sliding attention",
)
def test_hopper_moe_image_backward_repeats_with_matching_forward():
    """Use the first r64 update's two image spans and prefill geometry."""
    from art.megatron.flex_attn.attention import FlexAttentionWrapper
    from art.megatron.model_support.gemma4_parity import sliding_mask_row_ends
    from art.megatron.model_support.handlers.gemma4 import (
        _gemma4_flex_core_attention_wrapper,
    )
    from art.megatron.prefix_tree_state import create_prefix_tree_state

    class Attention(torch.nn.Module):
        def __init__(self, config, layer_number):
            super().__init__()
            self.flex_attention = FlexAttentionWrapper()

    provider = SimpleNamespace(
        context_parallel_size=1,
        num_moe_experts=128,
        window_size=1024,
        art_gemma4_layer_types=("sliding_attention",),
    )
    cls = _gemma4_flex_core_attention_wrapper(provider, Attention)
    kernel = cls(provider, 1).flex_attention
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(1321)
    n = 608
    group = torch.ones(1, n, dtype=torch.int32)
    spans = torch.zeros_like(group)
    spans[:, 8:264] = 1
    spans[:, 269:525] = 2
    state = create_prefix_tree_state(
        group,
        group,
        target_device=device,
        input_pos=torch.arange(n)[None],
        sliding_windows=(1024,),
        attention_head_dim=256,
        image_span_id=spans,
    )
    opts = dict(
        block_mask=state.block_mask_for_window(1024), scale=1.0, enable_gqa=True
    )

    def tensor(heads):
        t = torch.randn(n, 1, heads, 256, device=device, generator=rng)
        return (t * 0.25).to(torch.bfloat16).permute(1, 2, 0, 3)

    inputs = tuple(tensor(h).requires_grad_() for h in (16, 8, 8))
    grad = tensor(16)
    torch.compiler.reset()
    try:
        with torch.no_grad():
            original = FlexAttentionWrapper()(*inputs, **opts)
            assert torch.equal(kernel(*inputs, **opts), original)
        for trial in range(4):
            y = kernel(*inputs, **opts)
            assert torch.equal(y, original)
            actual = torch.autograd.grad(y, inputs, grad)
            if not trial:
                first = actual
            else:
                for a, b in zip(first, actual, strict=True):
                    assert torch.equal(a, b)
        # Independent IEEE FP32 backward using the explicit two image spans.
        with _ieee_fp32_compute():
            q, k, v = (x.detach().float().requires_grad_() for x in inputs)
            same_image = (spans.T == spans) & (spans.T != 0)
            allowed = (torch.ones(n, n, dtype=torch.bool).tril() | same_image).to(
                device
            )
            ends = sliding_mask_row_ends(state.block_mask_for_window(1024), window=1024)
            assert ends is not None
            assert torch.equal(torch.arange(n, device=device) < ends[:, None], allowed)
            scores = q @ k.repeat_interleave(2, dim=1).transpose(-1, -2)
            probs = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            reference = probs @ v.repeat_interleave(2, dim=1)
            expected = torch.autograd.grad(reference, (q, k, v), grad.float())
            for a, b in zip(actual, expected, strict=True):
                assert (a.float() - b).norm() < 0.01 * b.norm()
    finally:
        torch.compiler.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell SM100/103 Triton specialization",
)
@torch.no_grad()
def test_blackwell_vision_shape_order():
    """Exercise the gathered CP4 sliding kernel without loading a checkpoint."""
    from art.megatron.context_parallel.core_attention import (
        prepare_vision_sliding_masks,
    )
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.context_parallel.types import (
        ArtContextParallelState,
        ContextParallelConfig,
        CpBlockMaskVariant,
    )
    from art.megatron.flex_attn.attention import FlexAttentionWrapper
    from art.megatron.model_support.gemma4_parity import vision_attention_reference
    from art.megatron.model_support.handlers.gemma4 import (
        _gemma4_flex_core_attention_wrapper,
    )

    class Attention(torch.nn.Module):
        def __init__(self, config, layer_number):
            super().__init__()
            self.dense_kernel = FlexAttentionWrapper()

    provider = SimpleNamespace(
        context_parallel_size=4,
        window_size=1024,
        art_gemma4_layer_types=("sliding_attention",),
    )
    cls = _gemma4_flex_core_attention_wrapper(provider, Attention)
    kernel = cls(provider, 1).dense_kernel
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(1321)

    def sample(width):
        layout = TokenLayoutIndex(
            tuple(((i * width, (i + 1) * width, 0),) for i in range(4)), (width,) * 4
        )
        pos = torch.arange(4 * width)
        state = ArtContextParallelState(
            rank_plan=cast(Any, SimpleNamespace(token_layout_index=layout, rank=1)),
            cp_group=None,
            config=ContextParallelConfig(),
            group_ids=torch.ones_like(pos),
            parent_ids=torch.ones_like(pos),
            input_pos=pos,
            block_mask_variants=(CpBlockMaskVariant((128, 128), 1024),),
        )
        spans = torch.zeros_like(pos, dtype=torch.int32)[None]
        spans[:, 2 * width - 96 : 2 * width + 160] = 1
        prepare_vision_sliding_masks(state, spans, pos[None, width : 2 * width], device)
        mask = state.execution_cache.block_masks["vision", 1024]

        def tensor(n, h):
            return torch.randn(
                n, 1, h, 256, device=device, dtype=torch.bfloat16, generator=rng
            ).permute(1, 2, 0, 3)

        return (tensor(width, 16), tensor(4 * width, 8), tensor(4 * width, 8)), dict(
            block_mask=mask, scale=1 / 16, enable_gqa=True
        )

    long, opts = sample(512)
    short, warm = sample(256)
    torch.compiler.reset()
    try:
        cold = kernel(*long, **opts)
        torch.compiler.reset()
        kernel(*short, **warm)
        after = kernel(*long, **opts)
        torch.testing.assert_close(cold, after, atol=0, rtol=0)
        ref = vision_attention_reference(
            *long, block_mask=opts["block_mask"], scale=opts["scale"]
        )
        assert (ref - cold.float()).square().mean().sqrt() < 0.002
    finally:
        torch.compiler.reset()
