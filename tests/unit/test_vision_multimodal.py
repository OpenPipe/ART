"""CPU unit tests for Phase 1 frozen sidecar ViT, image-aware prefix-tree packing,
3D mRoPE parity, interleaved mRoPE CP guard, and TrainerRank multimodal forward/backward.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from art.megatron.model_support.handlers.qwen3_5 import (
    Qwen35DenseHandler,
    _apply_interleaved_mrope,
    _ensure_interleaved_mrope_rotary_embedding,
)
from art.megatron.prefix_tree_packing import (
    estimate_prefix_tree_packed_tokens,
    prefix_tree_pack,
)
from art.megatron.vision import (
    Glm5NextVisionSidecar,
    ImageInput,
    Qwen35VisionSidecar,
    VisionSidecar,
    _load_glm5next_image_processor,
    compute_mrope_position_ids,
    encode_image_aware_token_rows,
    get_vision_sidecar_factory,
    load_vision_sidecar,
    pack_mrope_position_ids,
    register_vision_sidecar,
    registered_vision_sidecar_model_types,
    validate_sequence_images,
)
from art.trainer_rank import ForwardInput, TrainerRank
from art.trainer_rank._impl import _build_vision_scatter, _pad_packed_batch
from art.trainer_rank._prefix_tree_materializer import materialize_prefix_tree_layout
from art.trainer_rank._prefix_tree_planner import (
    build_canonical_prefix_tree,
    canonical_token_row_fingerprint,
    plan_prefix_tree_layout,
)

IMAGE_TOKEN_ID = 248056
VISION_START_ID = 248053
VISION_END_ID = 248054


def _make_solid_png(
    color: tuple[int, int, int], size: tuple[int, int] = (64, 64)
) -> tuple[bytes, str]:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def _make_image_input(
    *,
    tag: str,
    offset: int,
    grid_thw: tuple[int, int, int] = (1, 16, 16),
    spatial_merge_size: int = 2,
    image_bytes: bytes | None = None,
) -> ImageInput:
    num_tokens = (
        grid_thw[0]
        * (grid_thw[1] // spatial_merge_size)
        * (grid_thw[2] // spatial_merge_size)
    )
    raw = image_bytes if image_bytes is not None else tag.encode("utf-8")
    return ImageInput(
        image_bytes=raw,
        sha256=hashlib.sha256(raw).hexdigest(),
        num_tokens=num_tokens,
        offset=offset,
        grid_thw=grid_thw,
    )


def _hf_qwen35_get_rope_index(
    tokens: torch.Tensor,
    images: tuple[ImageInput, ...],
    *,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Invoke real HF ``Qwen3_5Model.get_rope_index`` as ground-truth oracle."""
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5VisionConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    dummy = Qwen3_5Model.__new__(Qwen3_5Model)
    dummy.config = Qwen3_5Config(
        vision_config=Qwen3_5VisionConfig(spatial_merge_size=spatial_merge_size)
    )
    seq_len = int(tokens.numel())
    mm_token_type_ids = torch.zeros((1, seq_len), dtype=torch.int32)
    grids: list[list[int]] = []
    for img in sorted(images, key=lambda x: x.offset):
        mm_token_type_ids[0, img.offset : img.offset + img.num_tokens] = 1
        grids.append(list(img.grid_thw))
    image_grid_thw = torch.tensor(grids, dtype=torch.long) if grids else None
    pos_ids, _deltas = Qwen3_5Model.get_rope_index(
        dummy,
        input_ids=cast(torch.LongTensor, tokens.unsqueeze(0)),
        mm_token_type_ids=cast(torch.IntTensor, mm_token_type_ids),
        image_grid_thw=cast(torch.LongTensor | None, image_grid_thw),
    )
    return pos_ids[:, 0, :]


# ---------------------------------------------------------------------------
# 1. Exact 3D mRoPE parity with HF Qwen3_5Model.get_rope_index
# ---------------------------------------------------------------------------


def test_mrope_position_ids_exact_coordinates_without_hf_dependency() -> None:
    # 2 text tokens, then 2x3 merged image (grid_thw=(1, 4, 6), 6 tokens, advances by max(4,6)//2=3),
    # then 2 trailing text tokens (positions 5, 6).
    img = _make_image_input(tag="pure_math", offset=2, grid_thw=(1, 4, 6))
    pos = compute_mrope_position_ids(10, (img,), spatial_merge_size=2)
    assert pos.shape == (3, 10)
    assert pos[0].tolist() == [0, 1, 2, 2, 2, 2, 2, 2, 5, 6]
    assert pos[1].tolist() == [0, 1, 2, 2, 2, 3, 3, 3, 5, 6]
    assert pos[2].tolist() == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]


def test_mrope_position_ids_matches_hf_single_square_image() -> None:
    img = _make_image_input(tag="sq", offset=3, grid_thw=(1, 16, 16))
    tokens = torch.tensor(
        [10, 11, VISION_START_ID]
        + [IMAGE_TOKEN_ID] * img.num_tokens
        + [VISION_END_ID, 20, 21, 22],
        dtype=torch.long,
    )
    ours = compute_mrope_position_ids(int(tokens.numel()), (img,), spatial_merge_size=2)
    expected = _hf_qwen35_get_rope_index(tokens, (img,), spatial_merge_size=2)
    assert ours.shape == (3, int(tokens.numel()))
    assert torch.equal(ours, expected)
    # Post-image token (<|vision_end|>) must advance by max(16, 16) // 2 = 8 -> 3 + 8 = 11.
    assert ours[:, 3 + img.num_tokens].tolist() == [11, 11, 11]


def test_mrope_position_ids_matches_hf_nonsquare_and_multi_image() -> None:
    # Wide image (4x6=24 tokens, advances by max(8,12)//2=6) +
    # Tall image (7x3=21 tokens, advances by max(14,6)//2=7) +
    # Square image (2x2=4 tokens, advances by 2).
    img1 = _make_image_input(tag="wide", offset=2, grid_thw=(1, 8, 12))
    offset2 = 2 + img1.num_tokens + 5
    img2 = _make_image_input(tag="tall", offset=offset2, grid_thw=(1, 14, 6))
    offset3 = offset2 + img2.num_tokens + 2
    img3 = _make_image_input(tag="small", offset=offset3, grid_thw=(1, 4, 4))
    total_len = offset3 + img3.num_tokens + 7

    tokens = torch.arange(total_len, dtype=torch.long)
    for img in (img1, img2, img3):
        tokens[img.offset : img.offset + img.num_tokens] = IMAGE_TOKEN_ID

    ours = compute_mrope_position_ids(
        total_len, (img3, img1, img2), spatial_merge_size=2
    )
    expected = _hf_qwen35_get_rope_index(
        tokens, (img1, img2, img3), spatial_merge_size=2
    )
    assert torch.equal(ours, expected)


def test_mrope_position_ids_text_only_matches_hf() -> None:
    tokens = torch.arange(15, dtype=torch.long)
    ours = compute_mrope_position_ids(15, (), spatial_merge_size=2)
    expected = _hf_qwen35_get_rope_index(tokens, (), spatial_merge_size=2)
    assert torch.equal(ours, expected)


def test_packed_mrope_position_ids_matches_hf_shared_and_distinct_images() -> None:
    img_shared = _make_image_input(
        tag="shared_screenshot", offset=2, grid_thw=(1, 8, 12)
    )
    img_a = _make_image_input(tag="branch_img_a", offset=2 + 24 + 3, grid_thw=(1, 6, 4))
    img_b = _make_image_input(tag="branch_img_b", offset=2 + 24 + 3, grid_thw=(1, 6, 4))

    def _build_seq(
        second_img: ImageInput, tail: list[int]
    ) -> tuple[torch.Tensor, tuple[ImageInput, ...]]:
        toks = (
            [100, VISION_START_ID]
            + [IMAGE_TOKEN_ID] * img_shared.num_tokens
            + [VISION_END_ID, 200, VISION_START_ID]
            + [IMAGE_TOKEN_ID] * second_img.num_tokens
            + [VISION_END_ID]
            + tail
        )
        return torch.tensor(toks, dtype=torch.long), (img_shared, second_img)

    seq0, imgs0 = _build_seq(img_a, [301, 302, 303])
    seq1, imgs1 = _build_seq(img_a, [301, 999])
    seq2, imgs2 = _build_seq(img_b, [301, 302, 303])

    pack = prefix_tree_pack(
        (seq0, seq1, seq2),
        max_depth=4,
        images=(imgs0, imgs1, imgs2),
        uses_mrope=True,
        spatial_merge_size=2,
    )
    assert pack.mrope_position_ids is not None
    assert pack.mrope_position_ids.shape == (3, 1, int(pack.tokens.shape[1]))
    assert pack.position_ids.shape == (1, int(pack.tokens.shape[1]))

    for seq, imgs, positions in zip(
        (seq0, seq1, seq2),
        (imgs0, imgs1, imgs2),
        pack.positions_by_sequence,
        strict=True,
    ):
        unpacked = pack.mrope_position_ids[:, 0, positions]
        expected = _hf_qwen35_get_rope_index(seq, imgs, spatial_merge_size=2)
        assert torch.equal(unpacked, expected)


# ---------------------------------------------------------------------------
# 2. Image-hash-aware prefix_tree_pack & canonical prefix tree
# ---------------------------------------------------------------------------


def test_prefix_tree_pack_never_merges_distinct_images_of_same_size() -> None:
    img_red = _make_image_input(tag="red_256x256", offset=2, grid_thw=(1, 16, 16))
    img_blue = _make_image_input(tag="blue_256x256", offset=2, grid_thw=(1, 16, 16))

    # Identical token IDs on both sequences!
    toks = torch.tensor(
        [10, VISION_START_ID] + [IMAGE_TOKEN_ID] * 64 + [VISION_END_ID, 42, 43],
        dtype=torch.long,
    )
    pack = prefix_tree_pack(
        (toks, toks.clone()),
        max_depth=4,
        images=((img_red,), (img_blue,)),
        uses_mrope=True,
    )
    # Only the 2 pre-image text tokens [10, VISION_START_ID] can be shared;
    # the 64 image tokens + 3 suffix tokens MUST remain unshared (2 + 67 + 67 = 136).
    assert int(pack.tokens.shape[1]) == 2 + 67 + 67
    assert estimate_prefix_tree_packed_tokens(
        (toks, toks.clone()),
        max_depth=4,
        images=((img_red,), (img_blue,)),
    ) == int(pack.tokens.shape[1])
    for seg in pack.segments:
        if len(seg.sequence_indices) > 1:
            assert seg.end <= 2


def test_prefix_tree_pack_shares_identical_sha256_images() -> None:
    img_same_1 = _make_image_input(
        tag="same_screenshot", offset=2, grid_thw=(1, 16, 16)
    )
    img_same_2 = _make_image_input(
        tag="same_screenshot", offset=2, grid_thw=(1, 16, 16)
    )

    seq0 = torch.tensor(
        [10, VISION_START_ID] + [IMAGE_TOKEN_ID] * 64 + [VISION_END_ID, 42, 100],
        dtype=torch.long,
    )
    seq1 = torch.tensor(
        [10, VISION_START_ID] + [IMAGE_TOKEN_ID] * 64 + [VISION_END_ID, 42, 200],
        dtype=torch.long,
    )
    pack = prefix_tree_pack(
        (seq0, seq1),
        max_depth=4,
        images=((img_same_1,), (img_same_2,)),
        uses_mrope=True,
    )
    # Shared prefix = 2 + 64 + 2 = 68 tokens, plus 1 diverging token each = 70 total!
    assert int(pack.tokens.shape[1]) == 70
    assert (
        estimate_prefix_tree_packed_tokens(
            (seq0, seq1),
            max_depth=4,
            images=((img_same_1,), (img_same_2,)),
        )
        == 70
    )


def test_prefix_tree_pack_never_merges_image_with_literal_image_token_id_text() -> None:
    img = _make_image_input(tag="real_img", offset=2, grid_thw=(1, 4, 4))
    toks = torch.tensor(
        [10, VISION_START_ID] + [IMAGE_TOKEN_ID] * 4 + [VISION_END_ID, 99],
        dtype=torch.long,
    )
    pack = prefix_tree_pack(
        (toks, toks.clone()),
        max_depth=4,
        images=((img,), ()),
        uses_mrope=False,
    )
    assert pack.mrope_position_ids is None
    assert int(pack.tokens.shape[1]) == 2 + 6 + 6


def test_canonical_prefix_tree_and_materializer_image_aware_and_chunk_aligned() -> None:
    # 64-token GDN CP chunk alignment splits a shared 80-token image at token 64.
    img_same = _make_image_input(
        tag="shared_big", offset=4, grid_thw=(1, 16, 20)
    )  # 80 tok
    img_other = _make_image_input(
        tag="distinct_big", offset=4, grid_thw=(1, 16, 20)
    )  # 80 tok

    prefix = [1, 2, 3, VISION_START_ID] + [IMAGE_TOKEN_ID] * 80 + [VISION_END_ID]
    seq0 = torch.tensor(prefix + [10, 11], dtype=torch.long)
    seq1 = torch.tensor(prefix + [10, 22], dtype=torch.long)
    seq2 = torch.tensor(prefix + [10, 11], dtype=torch.long)

    tree = build_canonical_prefix_tree(
        (seq0, seq1, seq2),
        chunk_size=64,
        images=((img_same,), (img_same,), (img_other,)),
    )
    # Row fingerprints must distinguish seq0 (img_same) from seq2 (img_other)
    # even though their token IDs are identical!
    assert tree.row_fingerprints[0] != tree.row_fingerprints[2]
    # Text-only fingerprint must remain completely unchanged.
    assert canonical_token_row_fingerprint(seq0) == canonical_token_row_fingerprint(
        seq0, images=()
    )
    assert canonical_token_row_fingerprint(
        seq0, images=(img_same,)
    ) != canonical_token_row_fingerprint(seq0)

    layout = plan_prefix_tree_layout(tree, tree.decision_indices)
    packed = materialize_prefix_tree_layout(
        (seq0, seq1, seq2),
        tree,
        layout,
        verify_shared_tokens=True,
        images=((img_same,), (img_same,), (img_other,)),
        uses_mrope=True,
        spatial_merge_size=2,
    )
    assert packed.mrope_position_ids is not None
    # seq0 and seq1 share prefix aligned to 64 tokens (mid-image!); seq2 shares 0 (chunk_size=64 floors 4 -> 0).
    for seq, imgs, pos in zip(
        (seq0, seq1, seq2),
        ((img_same,), (img_same,), (img_other,)),
        packed.positions_by_sequence,
        strict=True,
    ):
        assert torch.equal(packed.tokens[0, pos], seq)
        assert torch.equal(
            packed.mrope_position_ids[:, 0, pos],
            _hf_qwen35_get_rope_index(seq, imgs, spatial_merge_size=2),
        )


def test_pad_packed_batch_pads_3d_mrope_position_ids() -> None:
    img = _make_image_input(tag="pad_img", offset=1, grid_thw=(1, 4, 4))
    seq = torch.tensor([5] + [IMAGE_TOKEN_ID] * 4 + [6, 7], dtype=torch.long)
    pack = prefix_tree_pack((seq,), max_depth=1, images=((img,),), uses_mrope=True)
    assert int(pack.tokens.shape[1]) == 7
    padded = _pad_packed_batch(pack, multiple=4)
    assert padded.tokens.shape == (1, 8)
    assert padded.position_ids.shape == (1, 8)
    assert pack.mrope_position_ids is not None
    assert padded.mrope_position_ids is not None
    assert padded.mrope_position_ids.shape == (3, 1, 8)
    assert torch.equal(padded.mrope_position_ids[:, :, :7], pack.mrope_position_ids)
    assert padded.mrope_position_ids[:, :, 7].tolist() == [[0], [0], [0]]


# ---------------------------------------------------------------------------
# 3. Interleaved mRoPE & Qwen3.5 CP preprocess_hook guard
# ---------------------------------------------------------------------------


def test_interleaved_mrope_matches_hf_qwen35_text_rotary_embedding() -> None:
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    text_cfg = Qwen3_5TextConfig(
        hidden_size=256,
        num_attention_heads=4,
        head_dim=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    )
    hf_rope = Qwen3_5TextRotaryEmbedding(text_cfg)

    # Build a fake MCore MultimodalRotaryEmbedding with matching inv_freq.
    class FakeMCoreMultimodalRotary(nn.Module):
        def __init__(self, inv_freq: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("inv_freq", inv_freq.clone())
            self.rotary_interleaved = False
            self.seq_len_interpolation_factor = None
            self.cp_group = None

        def forward(self, position_ids, mrope_section, cp_group=None):
            raise AssertionError("chunked forward should have been replaced")

    fake_gpt = SimpleNamespace(
        position_embedding_type="mrope",
        rotary_pos_emb=FakeMCoreMultimodalRotary(hf_rope.inv_freq),
        mrope_section=[11, 11, 10],
    )
    _ensure_interleaved_mrope_rotary_embedding(fake_gpt)

    img = _make_image_input(tag="rot_img", offset=2, grid_thw=(1, 8, 12))
    pos_3d = compute_mrope_position_ids(32, (img,), spatial_merge_size=2).unsqueeze(1)
    emb = fake_gpt.rotary_pos_emb(pos_3d, fake_gpt.mrope_section)  # (S, B, 1, 64)
    assert emb.shape == (32, 1, 1, 64)

    dummy_x = torch.zeros((1, 32, 256), dtype=torch.float32)
    hf_cos, hf_sin = hf_rope(dummy_x, pos_3d)  # (1, 32, 64)
    our_cos = emb.cos()[:, :, 0, :].transpose(0, 1)
    our_sin = emb.sin()[:, :, 0, :].transpose(0, 1)

    assert torch.allclose(our_cos, hf_cos, atol=1e-6, rtol=0.0)
    assert torch.allclose(our_sin, hf_sin, atol=1e-6, rtol=0.0)

    # Confirm chunked mRoPE would NOT have matched on non-text 3D positions!
    assert not torch.equal(pos_3d[0], pos_3d[1])
    assert not torch.equal(pos_3d[1], pos_3d[2])


def test_qwen35_preprocess_hook_does_not_double_slice_3d_cp_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify qwen3_5.py guards BOTH 2D and 3D position_ids under CP > 1."""
    import sys
    from types import ModuleType

    class FakeCpGroup:
        def size(self) -> int:
            return 4

    class FakeRotaryWithCpGroup(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.linspace(0.01, 1.0, 32))
            self.rotary_interleaved = False
            self.seq_len_interpolation_factor = None
            self.cp_group: Any = FakeCpGroup()
            self.seen_cp_group_in_forward: list[Any] = []

        def apply_interleaved_mrope(self, freqs, mrope_section):
            return _apply_interleaved_mrope(freqs, mrope_section)

        def forward(self, position_ids, mrope_section, cp_group=None):
            self.seen_cp_group_in_forward.append(self.cp_group)
            assert self.cp_group is None, (
                "3D CP position_ids must not be double-sliced!"
            )
            return torch.zeros((position_ids.shape[-1], 1, 1, 64))

    class FakeGPTModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(context_parallel_size=4)
            self.position_embedding_type = "mrope"
            self.mrope_section = [11, 11, 10]
            self.rotary_pos_emb = FakeRotaryWithCpGroup()
            self.seen_positions_shape: tuple[int, ...] | None = None

        def _preprocess(
            self, *, input_ids, position_ids, decoder_input=None, packed_seq_params=None
        ):
            self.seen_positions_shape = tuple(position_ids.shape)
            rot = self.rotary_pos_emb(position_ids, self.mrope_section)
            dec = (
                decoder_input
                if decoder_input is not None
                else torch.zeros((input_ids.shape[1], 1, 8))
            )
            return dec, rot, None, None, None, None

    # Patch GPTModel & GDN hooks locally so this test works with or without megatron.core.
    fake_ps_mod: Any = ModuleType("megatron.core.parallel_state")
    fake_ps_mod.model_parallel_is_initialized = lambda: True
    fake_ps_mod.get_context_parallel_world_size = lambda: 4
    fake_gpt_mod: Any = ModuleType("megatron.core.models.gpt.gpt_model")
    fake_gpt_mod.GPTModel = FakeGPTModel
    fake_gdn_mod: Any = ModuleType("art.megatron.gdn.operator")
    fake_gdn_mod.install_gdn_island_hooks = lambda chunks: None
    fake_gdn_mod.install_prefix_tree_gdn_hooks = lambda chunks: None

    for pkg in (
        "megatron",
        "megatron.core",
        "megatron.core.models",
        "megatron.core.models.gpt",
    ):
        if pkg not in sys.modules:
            monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_ps_mod)
    monkeypatch.setattr(
        sys.modules["megatron.core"], "parallel_state", fake_ps_mod, raising=False
    )
    monkeypatch.setitem(sys.modules, "megatron.core.models.gpt.gpt_model", fake_gpt_mod)
    monkeypatch.setitem(sys.modules, "art.megatron.gdn.operator", fake_gdn_mod)

    model = FakeGPTModel()
    handler = Qwen35DenseHandler()
    handler.install_preprocess_patch([model])

    pos_3d = torch.arange(16, dtype=torch.long).view(1, 1, 16).expand(3, 1, 16).clone()
    pos_3d[1] += 10
    pos_3d[2] += 20
    tokens = torch.zeros((1, 16), dtype=torch.long)

    out = model._preprocess(input_ids=tokens, position_ids=pos_3d)
    assert model.seen_positions_shape == (3, 1, 16)
    assert model.rotary_pos_emb.seen_cp_group_in_forward == [None]
    assert model.rotary_pos_emb.cp_group is not None  # restored in finally!
    assert out[0].requires_grad is True


# ---------------------------------------------------------------------------
# 4. 3D _dispatch_tensor across CP=1, 2, 4, 8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
def test_dispatch_tensor_3d_mrope_across_cp_ranks(cp_size: int) -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.context_parallel.builder import (
        build_prefix_tree_attention_spec,
    )
    from art.megatron.context_parallel.runtime import (
        _build_runtime_plan,
        _dispatch_tensor,
    )
    from art.megatron.context_parallel.types import (
        ContextParallelConfig,
        ParallelTopology,
    )

    img = _make_image_input(tag="cp_img", offset=4, grid_thw=(1, 16, 16))  # 64 tokens
    seq_len = 256
    tokens = torch.arange(seq_len, dtype=torch.long)
    tokens[img.offset : img.offset + img.num_tokens] = IMAGE_TOKEN_ID
    mrope_pos = compute_mrope_position_ids(
        seq_len, (img,), spatial_merge_size=2
    ).unsqueeze(1)
    assert mrope_pos.shape == (3, 1, seq_len)

    group_ids = torch.ones((1, seq_len), dtype=torch.int64)
    parent_ids = torch.ones((1, seq_len), dtype=torch.int64)
    spec = build_prefix_tree_attention_spec(group_ids=group_ids, parent_ids=parent_ids)
    plans = _build_runtime_plan(
        spec,
        topology=ParallelTopology(cp=cp_size),
        config=ContextParallelConfig(block_size=16),
        original_seq_len=seq_len,
    )
    assert len(plans) == cp_size

    reconstructed = torch.full((3, 1, seq_len), -1, dtype=torch.long)
    seen_counts = torch.zeros((seq_len,), dtype=torch.long)
    global_uids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

    for rank_plan in plans:
        local_uids = _dispatch_tensor(
            global_uids, rank_plan=rank_plan, pad_value=-1, pad_multiple=2
        )
        local_mrope = _dispatch_tensor(
            mrope_pos, rank_plan=rank_plan, pad_value=0, pad_multiple=2
        )
        assert local_mrope.shape == (3, 1, int(local_uids.shape[1]))
        valid = local_uids[0] >= 0
        # Padding positions must be filled with pad_value=0.
        if (~valid).any():
            assert (local_mrope[:, 0, ~valid] == 0).all()
        valid_uids = local_uids[0, valid]
        reconstructed[:, 0, valid_uids] = local_mrope[:, 0, valid]
        seen_counts[valid_uids] += 1

    assert (seen_counts == 1).all()
    assert torch.equal(reconstructed, mrope_pos)


# ---------------------------------------------------------------------------
# 5. VisionSidecar registry, lazy load on text-only, BF16 safetensors load & dedup
# ---------------------------------------------------------------------------


def test_vision_sidecar_registry_and_text_only_returns_none(tmp_path: Path) -> None:
    registered = registered_vision_sidecar_model_types()
    assert "qwen3_5" in registered
    assert "qwen3_5_moe" in registered
    assert "glm5_next" in registered
    assert (
        get_vision_sidecar_factory("glm5_next")
        == Glm5NextVisionSidecar.from_hf_pretrained
    )
    assert Glm5NextVisionSidecar.uses_mrope is False
    assert Qwen35VisionSidecar.uses_mrope is True

    # Text-only config (no vision_config) -> returns None with zero HBM cost!
    text_cfg = SimpleNamespace(model_type="qwen3", hidden_size=64)
    assert load_vision_sidecar(str(tmp_path), hf_config=text_cfg, device="cpu") is None

    # Custom registration hook works.
    register_vision_sidecar("_test_custom_vlm", lambda *a, **kw: _FakeVisionSidecar(8))
    assert get_vision_sidecar_factory("_test_custom_vlm") is not None


def test_qwen35_vision_sidecar_loads_safetensors_bf16_and_deduplicates(
    tmp_path: Path,
) -> None:
    pytest.importorskip("transformers.models.qwen3_5")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5VisionConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    vis_cfg = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=32,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
    )
    hf_cfg = Qwen3_5Config(vision_config=vis_cfg)
    hf_cfg.model_type = "qwen3_5"

    torch.manual_seed(7)
    ref_vit = Qwen3_5VisionModel(vis_cfg)
    # Save ONLY model.visual.* + one dummy language tensor into a safetensors checkpoint.
    tensors = {
        f"model.visual.{k}": v.to(dtype=torch.bfloat16).contiguous()
        for k, v in ref_vit.state_dict().items()
    }
    tensors["model.language_model.embed_tokens.weight"] = torch.zeros(
        (8, 32), dtype=torch.bfloat16
    )
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "preprocessor_config.json").write_text(
        '{"image_processor_type": "Qwen2VLImageProcessor", '
        '"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, '
        '"size": {"shortest_edge": 4096, "longest_edge": 65536}, '
        '"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}',
        encoding="utf-8",
    )

    sidecar = load_vision_sidecar(
        str(tmp_path),
        hf_config=hf_cfg,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert isinstance(sidecar, Qwen35VisionSidecar)
    assert sidecar.uses_mrope is True
    assert not sidecar.vision_model.training
    assert all(not p.requires_grad for p in sidecar.vision_model.parameters())
    assert all(p.dtype == torch.float32 for p in sidecar.vision_model.parameters())
    # Non-persistent rotary inv_freq must stay fp32!
    # transformers >= 5.26 renamed `rotary_pos_emb` -> `rotary_emb` on Qwen3_5VisionModel.
    rotary_emb: Any = getattr(
        sidecar.vision_model,
        "rotary_emb",
        getattr(sidecar.vision_model, "rotary_pos_emb", None),
    )
    assert rotary_emb is not None
    assert rotary_emb.inv_freq.dtype == torch.float32

    red_bytes, red_sha = _make_solid_png((255, 0, 0), size=(64, 64))
    blue_bytes, blue_sha = _make_solid_png((0, 0, 255), size=(64, 64))
    red_img = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=4,
        offset=1,
        grid_thw=(1, 4, 4),
    )
    blue_img = ImageInput(
        image_bytes=blue_bytes,
        sha256=blue_sha,
        num_tokens=4,
        offset=1,
        grid_thw=(1, 4, 4),
    )

    # Count actual ViT forward calls across 32 duplicated rollouts (16 red + 16 blue).
    encoded_image_counts: list[int] = []
    seen_pixel_dtypes: list[torch.dtype] = []
    seen_tf32_states: list[tuple[bool | None, bool | None]] = []
    orig_forward = sidecar.vision_model.forward

    def _counting_forward(pixel_values, *, grid_thw, **kwargs):
        encoded_image_counts.append(int(grid_thw.shape[0]))
        seen_pixel_dtypes.append(pixel_values.dtype)
        seen_tf32_states.append(
            (
                getattr(torch.backends.cuda.matmul, "allow_tf32", None),
                getattr(torch.backends.cudnn, "allow_tf32", None),
            )
        )
        return orig_forward(pixel_values, grid_thw=grid_thw, **kwargs)

    sidecar.vision_model.forward = _counting_forward  # type: ignore[method-assign]
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        embeds = sidecar.encode_images(
            [red_img] * 16 + [blue_img] * 16,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    assert sum(encoded_image_counts) == 2
    assert seen_pixel_dtypes and all(dt == torch.float32 for dt in seen_pixel_dtypes)
    assert seen_tf32_states and all(st == (False, False) for st in seen_tf32_states)
    assert embeds[red_sha].shape == (4, 32)
    assert embeds[blue_sha].shape == (4, 32)
    assert embeds[red_sha].dtype == torch.bfloat16
    assert embeds[blue_sha].dtype == torch.bfloat16
    assert not torch.equal(embeds[red_sha], embeds[blue_sha])

    # Micro-chunking (max_chunk_images=1) must remain consistent and deterministic.
    embeds_chunked = sidecar.encode_images(
        [red_img, blue_img],
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        max_chunk_images=1,
    )
    assert torch.allclose(embeds[red_sha], embeds_chunked[red_sha], atol=1e-2)
    assert torch.allclose(embeds[blue_sha], embeds_chunked[blue_sha], atol=1e-2)


class _StubGlm5NextVisionModel(nn.Module):
    """Lightweight CPU stand-in for HF ``Glm5NextVisionModel``."""

    def __init__(self, vision_config: Any) -> None:
        super().__init__()
        self.config = vision_config
        self.spatial_merge_size = int(getattr(vision_config, "spatial_merge_size", 2))
        self.proj = nn.Linear(3, 16, bias=False)
        self.register_buffer(
            "inv_freq",
            torch.linspace(0.01, 1.0, 8, dtype=torch.float32),
            persistent=False,
        )
        self.forward_image_counts: list[int] = []

    def forward(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
        return_dict: bool = True,
    ) -> Any:
        del return_dict
        self.forward_image_counts.append(int(grid_thw.shape[0]))
        merge_sq = self.spatial_merge_size * self.spatial_merge_size
        merged = pixel_values.reshape(-1, merge_sq, pixel_values.shape[-1]).mean(dim=1)
        return SimpleNamespace(pooler_output=self.proj(merged))


class _StubGlm5NextImageProcessor:
    """Deterministic RGB-based processor stub returning configurable ``image_grid_thw``."""

    def __init__(self, grid_thw: tuple[int, int, int] = (1, 4, 4)) -> None:
        self.grid_thw = grid_thw
        self.call_count = 0

    def __call__(
        self, *, images: list[Any], return_tensors: str = "pt"
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        self.call_count += 1
        patches_per_image = self.grid_thw[0] * self.grid_thw[1] * self.grid_thw[2]
        rows: list[torch.Tensor] = []
        grids: list[list[int]] = []
        for pil_img in images:
            r, g, b = pil_img.getpixel((0, 0))
            rgb = torch.tensor([r, g, b], dtype=torch.float32) / 255.0
            rows.append(rgb.unsqueeze(0).expand(patches_per_image, -1).clone())
            grids.append(list(self.grid_thw))
        return {
            "pixel_values": torch.cat(rows, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


def test_glm5next_vision_sidecar_from_hf_pretrained_sets_sdpa_and_resolves_token_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("safetensors")
    import sys
    from types import ModuleType

    from safetensors.torch import save_file
    import transformers
    import transformers.models  # noqa: F401

    torch.manual_seed(11)
    ref_model = _StubGlm5NextVisionModel(SimpleNamespace(spatial_merge_size=2))
    tensors = {
        f"model.visual.{k}": v.to(dtype=torch.bfloat16).contiguous()
        for k, v in ref_model.state_dict().items()
    }
    tensors["model.language_model.embed_tokens.weight"] = torch.zeros(
        (8, 16), dtype=torch.bfloat16
    )
    save_file(tensors, str(tmp_path / "model.safetensors"))

    fast_loaded_paths: list[str] = []
    fake_proc = _StubGlm5NextImageProcessor(grid_thw=(1, 4, 4))

    class _FakeFastGlm5NextProcessor:
        @classmethod
        def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> Any:
            del kwargs
            fast_loaded_paths.append(model_name_or_path)
            return fake_proc

    glm5_pkg = ModuleType("transformers.models.glm5_next")
    fast_mod: Any = ModuleType(
        "transformers.models.glm5_next.image_processing_glm5_next"
    )
    fast_mod.Glm5NextImageProcessor = _FakeFastGlm5NextProcessor

    # Trigger any lazy-module replacement in transformers before patching sys.modules["transformers"].
    _ = getattr(transformers, "Glm5NextVisionModel", None)
    monkeypatch.setattr(
        sys.modules["transformers"],
        "Glm5NextVisionModel",
        _StubGlm5NextVisionModel,
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next", glm5_pkg)
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.glm5_next.image_processing_glm5_next",
        fast_mod,
    )

    # 1) GLM-5.3-Flash config: _attn_implementation=None -> "sdpa",
    #    image_start_token_id=154830, image_end_token_id=154831, image_token_id=154854.
    vis_cfg = SimpleNamespace(spatial_merge_size=2, _attn_implementation=None)
    hf_cfg = SimpleNamespace(
        model_type="glm5_next",
        vision_config=vis_cfg,
        image_token_id=154854,
        image_start_token_id=154830,
        image_end_token_id=154831,
    )
    sidecar = load_vision_sidecar(
        str(tmp_path),
        hf_config=hf_cfg,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert isinstance(sidecar, Glm5NextVisionSidecar)
    assert sidecar.uses_mrope is False
    assert vis_cfg._attn_implementation == "sdpa"
    assert cast(Any, sidecar.vision_model).config._attn_implementation == "sdpa"
    assert sidecar.image_token_id == 154854
    assert sidecar.vision_start_token_id == 154830
    assert sidecar.vision_end_token_id == 154831
    assert sidecar.image_processor is fake_proc
    assert fast_loaded_paths == [str(tmp_path)]
    assert not sidecar.vision_model.training
    assert all(not p.requires_grad for p in sidecar.vision_model.parameters())
    assert all(p.dtype == torch.float32 for p in sidecar.vision_model.parameters())
    assert cast(torch.Tensor, sidecar.vision_model.inv_freq).dtype == torch.float32

    # 2) Explicit _attn_implementation is preserved; image_*_token_id wins over vision_*_token_id.
    vis_cfg_fa2 = SimpleNamespace(
        spatial_merge_size=2, _attn_implementation="flash_attention_2"
    )
    hf_cfg_both = SimpleNamespace(
        model_type="glm5_next",
        vision_config=vis_cfg_fa2,
        image_token_id=154854,
        image_start_token_id=154830,
        image_end_token_id=154831,
        vision_start_token_id=999990,
        vision_end_token_id=999991,
    )
    sidecar_fa2 = Glm5NextVisionSidecar.from_hf_pretrained(
        str(tmp_path), hf_config=hf_cfg_both, device="cpu", dtype=torch.bfloat16
    )
    assert vis_cfg_fa2._attn_implementation == "flash_attention_2"
    assert sidecar_fa2.vision_start_token_id == 154830
    assert sidecar_fa2.vision_end_token_id == 154831

    # 3) Missing/empty _attn_implementation defaults to "sdpa", and vision_*_token_id works as fallback.
    vis_cfg_empty = SimpleNamespace(spatial_merge_size=2, _attn_implementation="")
    hf_cfg_fallback = SimpleNamespace(
        model_type="glm5_next",
        vision_config=vis_cfg_empty,
        image_token_id=154854,
        vision_start_token_id=12345,
        vision_end_token_id=12346,
    )
    sidecar_fb = Glm5NextVisionSidecar.from_hf_pretrained(
        str(tmp_path), hf_config=hf_cfg_fallback, device="cpu", dtype=torch.bfloat16
    )
    assert vis_cfg_empty._attn_implementation == "sdpa"
    assert sidecar_fb.vision_start_token_id == 12345
    assert sidecar_fb.vision_end_token_id == 12346


def test_load_glm5next_image_processor_prefers_fast_and_falls_back_to_pil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    import transformers.models  # noqa: F401

    fast_calls: list[str] = []
    pil_calls: list[str] = []
    fast_sentinel = object()
    pil_sentinel = object()

    class _FastProcessor:
        @classmethod
        def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> Any:
            del kwargs
            fast_calls.append(model_name_or_path)
            return fast_sentinel

    class _PilProcessor:
        @classmethod
        def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> Any:
            del kwargs
            pil_calls.append(model_name_or_path)
            return pil_sentinel

    glm5_pkg = ModuleType("transformers.models.glm5_next")
    fast_mod: Any = ModuleType(
        "transformers.models.glm5_next.image_processing_glm5_next"
    )
    fast_mod.Glm5NextImageProcessor = _FastProcessor
    pil_mod: Any = ModuleType(
        "transformers.models.glm5_next.image_processing_pil_glm5_next"
    )
    pil_mod.Glm5NextImageProcessorPil = _PilProcessor

    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next", glm5_pkg)
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.glm5_next.image_processing_glm5_next",
        fast_mod,
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.glm5_next.image_processing_pil_glm5_next",
        pil_mod,
    )

    # 1) Fast torchvision processor available -> preferred over PIL.
    loaded_fast = _load_glm5next_image_processor("/fake/glm53")
    assert loaded_fast is fast_sentinel
    assert fast_calls == ["/fake/glm53"]
    assert pil_calls == []

    # 2) Fast module unavailable (e.g. torchvision not installed -> ModuleNotFoundError) -> PIL fallback.
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.glm5_next.image_processing_glm5_next",
        cast(Any, None),
    )
    loaded_pil_missing_mod = _load_glm5next_image_processor("/fake/glm53-no-tv")
    assert loaded_pil_missing_mod is pil_sentinel
    assert pil_calls == ["/fake/glm53-no-tv"]

    # 3) Fast processor raises ImportError inside from_pretrained -> PIL fallback.
    class _FailingFastProcessor:
        @classmethod
        def from_pretrained(cls, model_name_or_path: str, **kwargs: Any) -> Any:
            del model_name_or_path, kwargs
            raise ImportError("torchvision is required for Glm5NextImageProcessor")

    failing_fast_mod: Any = ModuleType(
        "transformers.models.glm5_next.image_processing_glm5_next"
    )
    failing_fast_mod.Glm5NextImageProcessor = _FailingFastProcessor
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.glm5_next.image_processing_glm5_next",
        failing_fast_mod,
    )
    loaded_pil_import_err = _load_glm5next_image_processor("/fake/glm53-err")
    assert loaded_pil_import_err is pil_sentinel
    assert pil_calls == ["/fake/glm53-no-tv", "/fake/glm53-err"]


def test_glm5next_vision_sidecar_encode_images_dedup_conflict_and_grid_parity() -> None:
    torch.manual_seed(17)
    vision_model = _StubGlm5NextVisionModel(SimpleNamespace(spatial_merge_size=2)).to(
        dtype=torch.bfloat16
    )
    processor = _StubGlm5NextImageProcessor(grid_thw=(1, 4, 4))
    sidecar = Glm5NextVisionSidecar(
        vision_model=vision_model,
        image_processor=processor,
        spatial_merge_size=2,
        image_token_id=154854,
        vision_start_token_id=154830,
        vision_end_token_id=154831,
    )

    assert sidecar.encode_images([], device=torch.device("cpu")) == {}
    assert vision_model.forward_image_counts == []

    red_bytes, red_sha = _make_solid_png((255, 0, 0), size=(64, 64))
    blue_bytes, blue_sha = _make_solid_png((0, 0, 255), size=(64, 64))
    red_img_a = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=4,
        offset=1,
        grid_thw=(1, 4, 4),
    )
    red_img_b = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=4,
        offset=25,
        grid_thw=(1, 4, 4),
    )
    blue_img = ImageInput(
        image_bytes=blue_bytes,
        sha256=blue_sha,
        num_tokens=4,
        offset=1,
        grid_thw=(1, 4, 4),
    )

    # 1) Identical sha256 entries (including at different sequence offsets) deduplicate cleanly.
    embeds = sidecar.encode_images(
        [red_img_a] * 8 + [red_img_b] * 8 + [blue_img] * 16,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert sum(vision_model.forward_image_counts) == 2
    assert set(embeds) == {red_sha, blue_sha}
    assert embeds[red_sha].shape == (4, 16)
    assert embeds[blue_sha].shape == (4, 16)
    assert embeds[red_sha].dtype == torch.bfloat16
    assert not torch.equal(embeds[red_sha], embeds[blue_sha])

    embeds_chunked = sidecar.encode_images(
        [red_img_a, blue_img],
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        max_chunk_images=1,
    )
    assert torch.allclose(embeds[red_sha], embeds_chunked[red_sha], atol=1e-2)
    assert torch.allclose(embeds[blue_sha], embeds_chunked[blue_sha], atol=1e-2)

    # 2) Duplicate sha256 with conflicting num_tokens raises ValueError before ViT forward.
    vision_model.forward_image_counts.clear()
    red_bad_tokens = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=9,
        offset=10,
        grid_thw=(1, 4, 4),
    )
    with pytest.raises(ValueError, match="Conflicting ImageInput metadata"):
        sidecar.encode_images(
            [red_img_a, red_bad_tokens],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
    assert vision_model.forward_image_counts == []

    # 3) Duplicate sha256 with conflicting grid_thw (even with matching num_tokens) raises ValueError.
    img_4x8 = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=8,
        offset=1,
        grid_thw=(1, 4, 8),
    )
    img_8x4 = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=8,
        offset=20,
        grid_thw=(1, 8, 4),
    )
    with pytest.raises(ValueError, match="Conflicting ImageInput metadata"):
        sidecar.encode_images(
            [img_4x8, img_8x4],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
    assert vision_model.forward_image_counts == []

    # 4) Processor image_grid_thw mismatch against ImageInput.grid_thw raises ValueError before ViT forward.
    processor.grid_thw = (1, 8, 8)
    with pytest.raises(
        ValueError,
        match=r"Image processor grid_thw \(1, 8, 8\) does not match ImageInput\.grid_thw \(1, 4, 4\)",
    ):
        sidecar.encode_images(
            [red_img_a],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
    assert vision_model.forward_image_counts == []


def test_glm5next_vision_sidecar_real_hf_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("transformers.models.glm5_next")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextVisionConfig,
    )
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

    vis_cfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=32,
        projection_intermediate_size=64,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    hf_cfg = Glm5NextConfig(vision_config=vis_cfg)

    torch.manual_seed(13)
    ref_vit = Glm5NextVisionModel(vis_cfg)
    tensors = {
        f"model.visual.{k}": v.to(dtype=torch.bfloat16).contiguous()
        for k, v in ref_vit.state_dict().items()
    }
    tensors["model.language_model.embed_tokens.weight"] = torch.zeros(
        (8, 32), dtype=torch.bfloat16
    )
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "processor_config.json").write_text(
        '{"image_processor": {"image_processor_type": "Glm5NextImageProcessor", '
        '"patch_size": 14, "temporal_patch_size": 2, "merge_size": 2, '
        '"patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": 8000, '
        '"do_rescale": true, '
        '"image_mean": [0.48145466, 0.4578275, 0.40821073], '
        '"image_std": [0.26862954, 0.26130258, 0.27577711]}}',
        encoding="utf-8",
    )

    sidecar = load_vision_sidecar(
        str(tmp_path),
        hf_config=hf_cfg,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert isinstance(sidecar, Glm5NextVisionSidecar)
    assert sidecar.uses_mrope is False
    assert hf_cfg.vision_config._attn_implementation == "sdpa"
    assert cast(Any, sidecar.vision_model).config._attn_implementation == "sdpa"
    assert sidecar.image_token_id == 154854
    assert sidecar.vision_start_token_id == 154830
    assert sidecar.vision_end_token_id == 154831
    try:
        import torchvision  # noqa: F401
    except ImportError:
        assert type(sidecar.image_processor).__name__ == "Glm5NextImageProcessorPil"
    else:
        assert type(sidecar.image_processor).__name__ == "Glm5NextImageProcessor"
    assert not sidecar.vision_model.training
    assert all(not p.requires_grad for p in sidecar.vision_model.parameters())
    assert all(p.dtype == torch.float32 for p in sidecar.vision_model.parameters())
    # transformers >= 5.26 renamed `rotary_pos_emb` -> `rotary_emb` on Glm5NextVisionModel.
    vision_rotary = getattr(
        cast(Any, sidecar.vision_model),
        "rotary_emb",
        getattr(cast(Any, sidecar.vision_model), "rotary_pos_emb", None),
    )
    assert vision_rotary is not None
    assert vision_rotary.inv_freq.dtype == torch.float32
    # Block norm1/norm2 eps aligned to 1e-6 (matching vLLM); q/k/post norms remain 1e-5.
    for block in cast(Any, sidecar.vision_model).blocks:
        assert block.norm1.variance_epsilon == pytest.approx(1e-6)
        assert block.norm2.variance_epsilon == pytest.approx(1e-6)
        assert block.attn.q_norm.variance_epsilon == pytest.approx(1e-5)
        assert block.attn.k_norm.variance_epsilon == pytest.approx(1e-5)
    assert cast(
        Any, sidecar.vision_model
    ).post_layernorm.variance_epsilon == pytest.approx(1e-5)

    red_bytes, red_sha = _make_solid_png((255, 0, 0), size=(64, 64))
    blue_bytes, blue_sha = _make_solid_png((0, 0, 255), size=(64, 64))
    red_img = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=16,
        offset=1,
        grid_thw=(1, 8, 8),
    )
    blue_img = ImageInput(
        image_bytes=blue_bytes,
        sha256=blue_sha,
        num_tokens=16,
        offset=1,
        grid_thw=(1, 8, 8),
    )
    encoded_image_counts: list[int] = []
    seen_pixel_dtypes: list[torch.dtype] = []
    seen_tf32_states: list[tuple[bool | None, bool | None]] = []
    orig_forward = sidecar.vision_model.forward

    def _counting_forward(pixel_values, *, grid_thw, **kwargs):
        encoded_image_counts.append(int(grid_thw.shape[0]))
        seen_pixel_dtypes.append(pixel_values.dtype)
        seen_tf32_states.append(
            (
                getattr(torch.backends.cuda.matmul, "allow_tf32", None),
                getattr(torch.backends.cudnn, "allow_tf32", None),
            )
        )
        return orig_forward(pixel_values, grid_thw=grid_thw, **kwargs)

    sidecar.vision_model.forward = _counting_forward  # type: ignore[method-assign]
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        embeds = sidecar.encode_images(
            [red_img] * 4 + [blue_img] * 4,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    assert sum(encoded_image_counts) == 2
    assert seen_pixel_dtypes and all(dt == torch.float32 for dt in seen_pixel_dtypes)
    assert seen_tf32_states and all(st == (False, False) for st in seen_tf32_states)
    assert embeds[red_sha].shape == (16, 32)
    assert embeds[blue_sha].shape == (16, 32)
    assert embeds[red_sha].dtype == torch.bfloat16
    assert embeds[blue_sha].dtype == torch.bfloat16
    assert not torch.equal(embeds[red_sha], embeds[blue_sha])

    wrong_grid_img = ImageInput(
        image_bytes=red_bytes,
        sha256=red_sha,
        num_tokens=4,
        offset=1,
        grid_thw=(1, 4, 4),
    )
    with pytest.raises(ValueError, match="Image processor grid_thw"):
        sidecar.encode_images(
            [wrong_grid_img],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )


def test_glm5next_block_norm_eps_alignment_and_ieee_fp32_context() -> None:
    """Verify block norm1/norm2 alignment fails loudly on drift and TF32 restores on error."""
    from art.megatron.vision import (
        _align_glm5next_vision_block_norm_eps,
        _ieee_fp32_compute,
    )

    good_blocks = [
        SimpleNamespace(
            norm1=SimpleNamespace(variance_epsilon=1e-5),
            norm2=SimpleNamespace(variance_epsilon=1e-5),
            attn=SimpleNamespace(
                q_norm=SimpleNamespace(variance_epsilon=1e-5),
                k_norm=SimpleNamespace(variance_epsilon=1e-5),
            ),
        )
        for _ in range(2)
    ]
    good_model = SimpleNamespace(
        blocks=good_blocks,
        post_layernorm=SimpleNamespace(variance_epsilon=1e-5),
    )
    assert _align_glm5next_vision_block_norm_eps(cast(Any, good_model)) == 4
    for blk in good_blocks:
        assert blk.norm1.variance_epsilon == pytest.approx(1e-6)
        assert blk.norm2.variance_epsilon == pytest.approx(1e-6)
        assert blk.attn.q_norm.variance_epsilon == pytest.approx(1e-5)
        assert blk.attn.k_norm.variance_epsilon == pytest.approx(1e-5)
    assert good_model.post_layernorm.variance_epsilon == pytest.approx(1e-5)

    drifted_model = SimpleNamespace(
        blocks=[
            SimpleNamespace(
                norm1=SimpleNamespace(eps=1e-5),
                norm2=SimpleNamespace(variance_epsilon=1e-5),
            )
        ]
    )
    with pytest.raises(RuntimeError, match="missing variance_epsilon"):
        _align_glm5next_vision_block_norm_eps(cast(Any, drifted_model))

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with _ieee_fp32_compute():
                assert torch.backends.cuda.matmul.allow_tf32 is False
                assert torch.backends.cudnn.allow_tf32 is False
                raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ---------------------------------------------------------------------------
# 6. End-to-end TrainerRank multimodal forward/backward + SP scatter + zero-overhead text
# ---------------------------------------------------------------------------


class _FakeVisionSidecar(VisionSidecar):
    model_type = "qwen3_5"
    uses_mrope = True
    spatial_merge_size = 2

    def __init__(self, hidden_size: int) -> None:
        self.hidden_size = hidden_size
        self.encode_calls: list[list[str]] = []

    def encode_images(
        self,
        images,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_chunk_images: int = 8,
        max_chunk_patches: int = 65_536,
    ) -> dict[str, torch.Tensor]:
        unique: dict[str, ImageInput] = {}
        for img in images:
            unique.setdefault(img.sha256, img)
        self.encode_calls.append(list(unique.keys()))
        out: dict[str, torch.Tensor] = {}
        for sha, img in unique.items():
            seed = int(sha[:8], 16)
            gen = torch.Generator().manual_seed(seed)
            out[sha] = torch.randn(
                (img.num_tokens, self.hidden_size),
                generator=gen,
                dtype=torch.float32,
            ).to(device=device, dtype=dtype)
        return out


class _TinyMultimodalGPT(nn.Module):
    """Minimal GPTModel stand-in with frozen word_embeddings, activation checkpointing,
    and trainable LoRA projection + lm_head to verify end-to-end autograd flow."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.position_embedding_type = "mrope"
        self.share_embeddings_and_output_weights = False
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_layers=1,
            padded_vocab_size=vocab_size,
            params_dtype=torch.float32,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            sequence_parallel=False,
            fp32_residual_connection=False,
            bias_activation_fusion=False,
            use_te_activation_func=False,
            activation_func_clamp_value=None,
            attention_output_gate=False,
            kv_channels=8,
        )
        # Frozen base word embeddings (matching language-only LoRA LORA-03).
        self.word_emb = nn.Embedding(vocab_size, hidden_size)
        self.word_emb.weight.requires_grad_(False)

        class _EmbeddingWrapper(nn.Module):
            add_position_embedding = False

            def __init__(self, word_emb: nn.Embedding) -> None:
                super().__init__()
                self.word_embeddings = word_emb

            def forward(
                self, input_ids: torch.Tensor, position_ids: Any = None
            ) -> torch.Tensor:
                # Match Megatron LanguageModelEmbedding: [B, S, H] -> [S, B, H]
                return self.word_embeddings(input_ids).transpose(0, 1).contiguous()

        self.embedding = _EmbeddingWrapper(self.word_emb)

        # Trainable LoRA-like language layer & Megatron-style output_layer.
        self.lora_a = nn.Linear(hidden_size, 4, bias=False)
        self.lora_b = nn.Linear(4, hidden_size, bias=False)
        nn.init.normal_(self.lora_b.weight, std=0.2)

        class _OutputLayer(nn.Module):
            def __init__(self, hidden: int, vocab: int) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.randn(vocab, hidden) * 0.1)

            def forward(
                self,
                x: torch.Tensor,
                weight: torch.Tensor | None = None,
                runtime_gather_output: Any = None,
            ) -> tuple[torch.Tensor, None]:
                del runtime_gather_output
                w = self.weight if weight is None else weight
                return torch.nn.functional.linear(x, w), None

        self.output_layer = _OutputLayer(hidden_size, vocab_size)

        self.seen_decoder_input_overrides: list[bool] = []
        self.seen_position_ids_shapes: list[tuple[int, ...]] = []

    def _scale_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def _preprocess(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        decoder_input: torch.Tensor | None = None,
        packed_seq_params: Any = None,
    ):
        self.seen_decoder_input_overrides.append(decoder_input is not None)
        self.seen_position_ids_shapes.append(tuple(position_ids.shape))
        if decoder_input is None:
            decoder_input = self.embedding(input_ids=input_ids, position_ids=None)
            if (
                torch.is_grad_enabled()
                and decoder_input.is_leaf
                and not decoder_input.requires_grad
            ):
                decoder_input.requires_grad_(True)
        return decoder_input, position_ids, None, None, None, None

    def decoder(
        self, *, hidden_states: torch.Tensor, rotary_pos_emb: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        def _block(h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            # Make decoder depend on both hidden_states (including vision embeds) AND 2D/3D mRoPE!
            pos_2d = pos.float().mean(dim=0) if pos.ndim == 3 else pos.float()
            pos_scale = 1.0 + 0.01 * pos_2d.transpose(0, 1).unsqueeze(-1)
            return h * pos_scale + self.lora_b(self.lora_a(h))

        if torch.is_grad_enabled():
            return ckpt.checkpoint(
                _block, hidden_states, rotary_pos_emb, use_reentrant=False
            )
        return _block(hidden_states, rotary_pos_emb)


def _make_fake_trainer(model: _TinyMultimodalGPT) -> TrainerRank:
    handler = SimpleNamespace(
        build_gdn_execution_spec=False,
        get_forward_kwargs=lambda m, **kw: {},
        build_prefix_tree_model_state=lambda ctx: {},
    )
    provider = SimpleNamespace(
        num_layers=1,
        hidden_size=model.config.hidden_size,
        kv_channels=8,
        position_embedding_type="mrope",
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        sequence_parallel=False,
    )
    runtime: Any = SimpleNamespace(
        model=[model],
        optimizer=None,
        provider=provider,
        model_support_handler=handler,
        model_support_spec=SimpleNamespace(is_moe=False),
    )
    trainer = TrainerRank(runtime)
    # Bypass megatron-only create_prefix_tree_state in pure-CPU test without megatron.core.
    orig_prep = trainer._prepare_packed_forward

    def _cpu_prep(batch, *, items=None, vision_embeddings=None):
        from art.trainer_rank._impl import _PreparedPackedForward

        token_uids = torch.arange(batch.tokens.numel(), dtype=torch.int64).unsqueeze(0)
        model_pos = (
            batch.mrope_position_ids
            if batch.mrope_position_ids is not None
            else batch.position_ids
        )
        scatter = (
            _build_vision_scatter(
                batch=batch,
                items=items,
                vision_embeddings=vision_embeddings,
                local_token_uids=token_uids,
                sequence_parallel=False,
                tp_rank=0,
                tp_size=1,
                device=trainer.device,
            )
            if vision_embeddings is not None
            and items is not None
            and any(item.images for item in items)
            else None
        )
        return _PreparedPackedForward(
            tokens=batch.tokens.to(trainer.device),
            token_uids=token_uids,
            position_ids=model_pos.to(trainer.device),
            attention_state=cast(Any, None),
            packed_seq_params=None,
            positions_by_item=batch.positions_by_sequence,
            source_positions_by_item=tuple(
                torch.arange(int(p.numel()), dtype=torch.long)
                for p in batch.positions_by_sequence
            ),
            vision_scatter=scatter,
        )

    del orig_prep
    trainer_any: Any = trainer
    trainer_any._prepare_packed_forward = _cpu_prep
    trainer_any._topology = lambda: SimpleNamespace(dp=1, tp=1, cp=1, pp=1)
    trainer_any._configure_hybridep = lambda *a, **kw: None
    trainer_any._gather_sequence_parallel_hidden = lambda hidden: hidden.squeeze(1)
    trainer_any._gather_tensor_parallel_logits = lambda logits: logits
    return trainer


def test_trainer_rank_text_only_zero_overhead_and_multimodal_autograd_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from dataclasses import dataclass
    import sys
    from types import ModuleType

    from art.trainer_rank import _impl

    @dataclass(frozen=True)
    class _FakeLoRASlotRef:
        kind: str = "checkpoint"
        name: str | None = None

    lora_mod: Any = ModuleType("art.megatron.lora")
    lora_mod.LoRASlotRef = _FakeLoRASlotRef
    lora_mod.use_lora_slot = lambda _slot: nullcontext()
    train_mod: Any = ModuleType("art.megatron.train")
    train_mod._placeholder_attention_mask = lambda device: None
    train_mod._infer_parallel_topology = lambda _model: SimpleNamespace(
        dp=1, tp=1, cp=1, pp=1
    )
    monkeypatch.setattr(
        _impl, "_vocab_range", lambda local_logits: (0, int(local_logits.shape[-1]))
    )
    monkeypatch.setattr(_impl, "_all_reduce_tensor_parallel_max", lambda tensor: tensor)
    monkeypatch.setattr(_impl, "_all_reduce_tensor_parallel_sum", lambda tensor: tensor)
    monkeypatch.setitem(sys.modules, "art.megatron.lora", lora_mod)
    monkeypatch.setitem(sys.modules, "art.megatron.train", train_mod)

    torch.manual_seed(0)
    model = _TinyMultimodalGPT(vocab_size=64, hidden_size=16)
    trainer = _make_fake_trainer(model)
    sidecar = _FakeVisionSidecar(hidden_size=16)
    trainer.set_vision_sidecar(sidecar)

    # 1) Text-only forward: sidecar NEVER called, 2D position_ids, no decoder_input override.
    text_in = ForwardInput(
        input_tokens=torch.tensor([1, 2, 3, 4, 5], dtype=torch.long),
        target_tokens=torch.tensor([2, 3, 4, 5, 6], dtype=torch.long),
    )
    text_out = trainer.dp_rank_forward([text_in])
    assert sidecar.encode_calls == []
    assert model.seen_decoder_input_overrides == [False]
    assert model.seen_position_ids_shapes == [(1, 5)]
    assert text_out[0].target_logprobs.shape == (5,)

    # 2) Multimodal forward + backward with 8 byte-identical image datums:
    #    - ViT runs ONCE (dedup!)
    #    - 0.000000 max pairwise logprob diff (DET-13!)
    #    - Non-zero finite LoRA grads under activation checkpointing while word_emb stays frozen!
    img_a = _make_image_input(tag="img_red", offset=2, grid_thw=(1, 4, 4))
    toks = torch.tensor([1, 2, 30, 30, 30, 30, 3, 4, 5], dtype=torch.long)
    targets = torch.tensor([2, 30, 0, 0, 0, 0, 4, 5, 6], dtype=torch.long)
    batch_identical = [
        ForwardInput(input_tokens=toks, target_tokens=targets, images=(img_a,))
        for _ in range(8)
    ]
    outs_identical = trainer.dp_rank_forward(batch_identical)
    assert len(sidecar.encode_calls) == 1
    assert sidecar.encode_calls[-1] == [img_a.sha256]
    assert model.seen_decoder_input_overrides[-1] is True
    assert model.seen_position_ids_shapes[-1][0] == 3  # 3D mRoPE!

    for idx in range(1, 8):
        max_diff = (
            (outs_identical[idx].target_logprobs - outs_identical[0].target_logprobs)
            .abs()
            .max()
            .item()
        )
        assert max_diff == 0.0

    # Include positions 2..5 (image positions) + text positions in loss so grads flow from image tokens too.
    loss = torch.stack([-o.target_logprobs.mean() for o in outs_identical]).sum()
    loss.backward()
    assert model.word_emb.weight.grad is None
    assert (
        model.lora_a.weight.grad is not None
        and model.lora_a.weight.grad.abs().sum() > 0
    )
    assert (
        model.lora_b.weight.grad is not None
        and model.lora_b.weight.grad.abs().sum() > 0
    )
    assert (
        model.output_layer.weight.grad is not None
        and model.output_layer.weight.grad.abs().sum() > 0
    )
    grad_a = model.lora_a.weight.grad.clone()

    # 3) Distinct image (img_b) with IDENTICAL tokens gives distinct logits AND distinct grads!
    model.zero_grad(set_to_none=True)
    img_b = _make_image_input(tag="img_blue", offset=2, grid_thw=(1, 4, 4))
    outs_pair = trainer.dp_rank_forward(
        [
            ForwardInput(input_tokens=toks, target_tokens=targets, images=(img_a,)),
            ForwardInput(input_tokens=toks, target_tokens=targets, images=(img_b,)),
        ]
    )
    assert set(sidecar.encode_calls[-1]) == {img_a.sha256, img_b.sha256}
    # Image-token hidden states differ -> logprobs differ strictly!
    assert (
        outs_pair[0].target_logprobs - outs_pair[1].target_logprobs
    ).abs().max().item() > 1e-3

    (-outs_pair[1].target_logprobs.mean()).backward()
    assert model.lora_a.weight.grad is not None
    assert not torch.allclose(grad_a / 8.0, model.lora_a.weight.grad)


def test_build_vision_scatter_handles_sequence_parallel_tp_ranks() -> None:
    img = _make_image_input(
        tag="sp_img", offset=2, grid_thw=(1, 4, 4)
    )  # positions 2,3,4,5
    seq = torch.tensor([1, 2, 30, 30, 30, 30, 3, 4], dtype=torch.long)  # len=8
    pack = prefix_tree_pack((seq,), max_depth=1, images=((img,),), uses_mrope=True)
    item: Any = SimpleNamespace(images=(img,))
    embed = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3)
    local_uids = torch.arange(8, dtype=torch.int64).unsqueeze(0)

    # TP=2, SP=True -> rank 0 owns [0,1,2,3] (img local offsets 0,1 at rows 2,3);
    #                  rank 1 owns [4,5,6,7] (img local offsets 2,3 at rows 0,1).
    scatter0 = _build_vision_scatter(
        batch=pack,
        items=(item,),
        vision_embeddings={img.sha256: embed},
        local_token_uids=local_uids,
        sequence_parallel=True,
        tp_rank=0,
        tp_size=2,
        device=torch.device("cpu"),
    )
    scatter1 = _build_vision_scatter(
        batch=pack,
        items=(item,),
        vision_embeddings={img.sha256: embed},
        local_token_uids=local_uids,
        sequence_parallel=True,
        tp_rank=1,
        tp_size=2,
        device=torch.device("cpu"),
    )
    assert scatter0.dst_rows.tolist() == [2, 3]
    assert scatter0.src_rows.tolist() == [0, 1]
    assert scatter1.dst_rows.tolist() == [0, 1]
    assert scatter1.src_rows.tolist() == [2, 3]


def test_validate_sequence_images_rejects_overlap_and_oob() -> None:
    img1 = _make_image_input(tag="a", offset=2, grid_thw=(1, 4, 4))  # [2, 6)
    img_overlap = _make_image_input(tag="b", offset=5, grid_thw=(1, 4, 4))  # [5, 9)
    with pytest.raises(ValueError, match="Overlapping"):
        validate_sequence_images((img1, img_overlap), seq_len=16)

    with pytest.raises(ValueError, match="exceeds sequence length"):
        validate_sequence_images((img1,), seq_len=5)

    assert encode_image_aware_token_rows((torch.tensor([1, 2, 3]),), ((),))[
        0
    ].tolist() == [
        1,
        2,
        3,
    ]
    assert pack_mrope_position_ids((), (), ()).shape == (3, 1, 0)
