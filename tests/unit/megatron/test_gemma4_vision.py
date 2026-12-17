"""Gemma 4 safetensors, processor and occurrence identity contracts."""

import io
from pathlib import Path

from PIL import Image
import pytest
import torch

from art.megatron.prefix_tree_packing import prefix_tree_pack
from art.megatron.vision import (
    ImageInput,
    load_vision_sidecar,
    packed_image_span_ids,
)


@pytest.mark.parametrize("variant", ["standardized", "clipped", "unified"])
def test_sidecar_against_hf(tmp_path: Path, variant: str) -> None:
    from safetensors.torch import save_file
    from transformers import (
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4ImageProcessor,
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedImageProcessor,
    )

    text = dict(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        use_bidirectional_attention=None if variant == "clipped" else "vision",
    )
    if variant == "unified":
        config = Gemma4UnifiedConfig(
            text_config=text, vision_config=dict(mm_embed_dim=32, output_proj_dims=32)
        )
        reference = Gemma4UnifiedForConditionalGeneration(config)
        processor = Gemma4UnifiedImageProcessor()
    else:
        config = Gemma4Config(
            text_config=dict(**text, hidden_size_per_layer_input=0),
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                position_embedding_size=128,
                standardize=variant == "standardized",
                use_clipped_linears=variant == "clipped",
            ),
        )
        reference = Gemma4ForConditionalGeneration(config)
        processor = Gemma4ImageProcessor()
    reference.eval().requires_grad_(False)
    processor.save_pretrained(tmp_path)
    config.save_pretrained(tmp_path)
    state = {}
    for key, value in reference.state_dict().items():
        if "vision" not in key:
            continue
        if variant == "unified":
            key = key.replace("model.embed_vision.", "model.vision_embedder.").replace(
                "model.vision_embedder.multimodal_embedder.", "model.embed_vision."
            )
        state[key] = value
    save_file(state, tmp_path / "model.safetensors")
    sidecar = load_vision_sidecar(str(tmp_path), device="cpu")
    assert sidecar is not None
    assert not sidecar.uses_mrope
    assert sidecar.use_vision_bidirectional_sliding_attention == (variant != "clipped")
    assert (
        sidecar.vision_start_token_id,
        sidecar.image_token_id,
        sidecar.vision_end_token_id,
    ) == (255999, 258880, 258882)
    rgb = Image.new("RGB", (128, 64), (12, 120, 240))
    stream = io.BytesIO()
    rgb.save(stream, format="PNG")
    inputs = processor(images=[rgb], max_soft_tokens=70, return_tensors="pt")
    count = int(inputs.pop("num_soft_tokens_per_image")[0])
    expected = reference.get_image_features(**inputs, return_dict=True).pooler_output[0]
    image = ImageInput(stream.getvalue(), "a", count, 1, (1, 1, count))
    actual = sidecar.encode_images(
        [image, image], device=torch.device("cpu"), dtype=torch.float32
    )
    assert list(actual) == ["a"]
    assert not actual["a"].requires_grad
    assert torch.equal(expected, actual["a"])
    assert torch.equal(
        sidecar.encode_images([image], device=torch.device("cpu"))["a"],
        expected.bfloat16(),
    )


def test_image_occurrences_follow_packed_positions() -> None:
    def image(offset):
        return ImageInput(b"", "same", 2, offset, (1, 1, 2))

    images = [(image(1), image(4), image(6))] * 2
    rows = [
        torch.tensor([255999, 258880, 258880, text, *([258880] * 4), 258882])
        for text in (7, 8)
    ]
    pack = prefix_tree_pack(rows, max_depth=2, images=images)
    spans = packed_image_span_ids(
        pack.positions_by_sequence, images, pack.tokens.numel()
    )
    assert spans is not None and spans.dtype == torch.int32
    a, b = [spans[0, idx].tolist() for idx in pack.positions_by_sequence]
    assert a == [0, 1, 1, 0, 2, 2, 3, 3, 0]
    assert b == [0, 1, 1, 0, 4, 4, 5, 5, 0]
    assert (
        packed_image_span_ids(pack.positions_by_sequence, [(), ()], pack.tokens.numel())
        is None
    )
    # Tail-only overlap or truncated shared image span must fail loudly.
    with pytest.raises(ValueError, match="split a shared image span"):
        packed_image_span_ids(
            [torch.tensor([0, 1, 2, 3]), torch.tensor([4, 2, 3, 5])],
            [[image(1)], [image(0)]],
            6,
        )
    with pytest.raises(ValueError, match="split a shared image span"):
        packed_image_span_ids(
            [torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 2])],
            [
                [ImageInput(b"", "same", 3, 1, (1, 1, 3))],
                [ImageInput(b"", "same", 2, 1, (1, 1, 2))],
            ],
            4,
        )
