"""Offline checks for Qwen3.5-2B using full checkpoint shapes on the meta device."""

from types import SimpleNamespace

import pytest
import torch

from art.megatron.model_support import (
    QWEN3_5_DENSE_SPEC,
    default_target_modules_for_model,
    get_model_support_handler,
    get_model_support_spec,
)
from art.megatron.model_support.lora_disk import with_model_attention_dimensions

MODEL = "Qwen/Qwen3.5-2B"


def test_qwen35_2b_dense_targets() -> None:
    assert get_model_support_spec(MODEL) is QWEN3_5_DENSE_SPEC
    handler = get_model_support_handler(MODEL)
    assert handler.key == "qwen3_5_dense"
    assert handler.build_gdn_execution_spec
    assert default_target_modules_for_model(MODEL) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


def test_qwen35_2b_gated_query_roundtrip() -> None:
    handler = get_model_support_handler(MODEL)
    config = with_model_attention_dimensions(
        {"base_model_name_or_path": MODEL},
        SimpleNamespace(
            num_attention_heads=8, num_query_groups=2, kv_channels=256, hidden_size=2048
        ),
    )
    key = "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"
    serving_key = key.replace(".layers.", ".language_model.layers.")
    weight = torch.arange(4096 * 2).reshape(4096, 2)
    exported, config = handler.to_vllm_lora_tensors(
        {key: weight}, adapter_config=config
    )
    # In each KV group Megatron stores four queries followed by four gates.
    # vLLM pairs each query and its gate, preserving the group boundary.
    blocks = weight.split(256)
    order = [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15]
    assert torch.equal(exported[serving_key], torch.cat([blocks[i] for i in order]))
    restored = handler.from_vllm_lora_tensors(exported, adapter_config=config)
    assert torch.equal(restored[key], weight)


def test_qwen35_2b_tied_lora_parameter_counts() -> None:
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers import AutoModelForCausalLM, Qwen3_5Config

    handler = get_model_support_handler(MODEL)
    config = Qwen3_5Config(
        tie_word_embeddings=True,
        text_config=dict(
            hidden_size=2048,
            intermediate_size=6144,
            vocab_size=248_320,
            num_hidden_layers=24,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=256,
            linear_num_key_heads=16,
            linear_num_value_heads=16,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=True,
        ),
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            handler.identity_lora_model_config(config)
        )
    assert model.lm_head.weight is model.model.embed_tokens.weight
    targets = default_target_modules_for_model(MODEL)
    names = handler.identity_lora_target_parameters(model, target_modules=targets)
    assert sum(name.endswith("linear_attn.in_proj_qkv.weight") for name in names) == 18
    assert sum(name.endswith("self_attn.q_proj.weight") for name in names) == 6
    assert model.model.layers[0].linear_attn.in_proj_qkv.weight.shape == (6144, 2048)
    assert model.model.layers[0].linear_attn.in_proj_z.weight.shape == (2048, 2048)

    def lora_params(keys: list[str], rank: int) -> int:
        return sum(rank * sum(model.get_parameter(key).shape) for key in keys)

    assert lora_params(names, 8) == 976_896 * 8
    with_head = handler.identity_lora_target_parameters(
        model, target_modules=[*targets, "lm_head"]
    )
    assert set(with_head) - set(names) == {"lm_head.weight"}
    assert lora_params(with_head, 8) == 1_227_264 * 8


def test_qwen35_2b_vision_sidecar(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("transformers.models.qwen3_5")
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    from art.megatron import vision

    config = Qwen3_5Config(
        image_token_id=248056,
        vision_config=dict(
            depth=24,
            hidden_size=1024,
            intermediate_size=4096,
            num_heads=16,
            out_hidden_size=2048,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=2304,
        ),
    )
    with torch.device("meta"):
        reference = Qwen3_5VisionModel(config.vision_config).bfloat16().state_dict()
        assert sum(t.nbytes for t in reference.values()) == 662_833_152
        monkeypatch.setattr(
            vision,
            "_load_visual_state_dict",
            lambda *args, dtype, **kwargs: {
                k: v.to(dtype) for k, v in reference.items()
            },
        )
        monkeypatch.setattr(
            vision, "_load_qwen2vl_image_processor", lambda path: object()
        )
        sidecar = vision.load_vision_sidecar(
            MODEL, hf_config=config, device="meta", dtype=torch.bfloat16
        )
    assert isinstance(sidecar, vision.Qwen35VisionSidecar)
    assert sidecar.image_token_id == 248056
    tower = sidecar.vision_model
    assert len(tower.blocks) == 24
    assert tower.merger.linear_fc2.out_features == 2048
    assert all(
        p.dtype == torch.float32 and not p.requires_grad for p in tower.parameters()
    )
    rotary = getattr(tower, "rotary_emb", getattr(tower, "rotary_pos_emb", None))
    assert rotary.inv_freq.dtype == torch.float32
