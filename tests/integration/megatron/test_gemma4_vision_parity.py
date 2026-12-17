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

    def logits(**vision):
        return model(
            input_ids=tokens,
            attention_mask=masks,
            mm_token_type_ids=types,
            **vision,
            use_cache=False,
            logits_to_keep=8,
        ).logits.float()

    with _ieee_fp32_compute():
        reference = logits(
            pixel_values=torch.cat([p.pixel_values for p in pixels]).to(device),
            image_position_ids=torch.cat([p.image_position_ids for p in pixels]).to(
                device
            ),
        )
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
