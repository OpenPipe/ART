from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from art.megatron.inkling2.lora_vllm import (
    inkling2_from_vllm_lora_tensors,
    inkling2_to_vllm_lora_tensors,
)
from art.megatron.inkling2.quant_dequant import (
    _E2M1_VALUES,
    deinterleave_w13,
    dequant_mxfp8_reference,
    dequant_nvfp4_reference,
)
from art.megatron.inkling2.spec import (
    INKLING2_DEFAULT_TARGET_MODULES,
    Inkling2LoopSpec,
    Inkling2TextSpec,
    inkling2_expected_lora_params_per_rank,
    inkling2_visit_schedule,
    parse_inkling2_hf_quant_config,
    parse_inkling2_text_spec,
)
from art.megatron.model_support import (
    INKLING2_MODELS,
    INKLING2_SPEC,
    get_model_support_handler,
    get_model_support_spec,
)
from art.megatron.model_support.handlers.inkling2 import INKLING2_HANDLER
from art.megatron.vision import get_vision_sidecar_factory
from art.megatron.weights.param_name_canonicalization import (
    canonical_art_param_name,
    is_art_adapter_param_name,
)


def _mini_config_dict() -> dict:
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "sliding_window_size": 1024,
            "d_rel": 16,
            "rel_extent": 1024,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "conv_kernel_size": 4,
            "moe_intermediate_size": 1152,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
            },
            "layer_types": [
                "hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(24)
            ],
        },
    }


def _small_config_dict() -> dict:
    return {
        "model_type": "inkling2",
        "text_config": {
            "model_type": "inkling2_text",
            "hidden_size": 4608,
            "num_hidden_layers": 48,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "d_rel": 16,
            "rel_extent": 1024,
            "log_scaling_n_floor": 128000,
            "log_scaling_alpha": 0.1,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "conv_kernel_size": 4,
            "moe_intermediate_size": 2304,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "route_scale": 8.0,
            "use_gate_bias": True,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": True,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "layer_types": [
                "hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(48)
            ],
        },
    }


def test_registry_and_handler_lookup() -> None:
    assert "thinkingmachines/Inkling-2-Mini" in INKLING2_MODELS
    assert "thinkingmachines/Inkling-2-Small" in INKLING2_MODELS
    assert "thinkingmachines/Inkling-2-Small-MXFP8" in INKLING2_MODELS
    assert INKLING2_SPEC.default_target_modules == INKLING2_DEFAULT_TARGET_MODULES
    assert "experts" in INKLING2_DEFAULT_TARGET_MODULES
    for name in INKLING2_MODELS:
        spec = get_model_support_spec(name)
        assert spec == INKLING2_SPEC
        handler = get_model_support_handler(name)
        assert handler is INKLING2_HANDLER
        assert handler.cp_supported is True
        assert handler.is_moe is True
        assert handler.supports_lora_layout is True
    assert get_vision_sidecar_factory("inkling2") is not None
    assert get_vision_sidecar_factory("inkling2_loop") is not None


def test_spec_parsing_quant_config_and_exact_lora_param_counts(tmp_path: Path) -> None:
    mini = parse_inkling2_text_spec(_mini_config_dict())
    small = parse_inkling2_text_spec(_small_config_dict())

    assert isinstance(mini, Inkling2TextSpec)
    assert mini.is_looped is True
    assert mini.loop == Inkling2LoopSpec(
        core_start=6, core_end=18, num_passes=3, gate_rank=64
    )
    assert mini.num_hidden_layers == 24
    assert mini.num_layer_visits == 48
    assert mini.local_layer_ids == tuple(
        i for i in range(24) if i not in {5, 11, 17, 23}
    )
    assert small.is_looped is False
    assert small.loop is None
    assert small.num_hidden_layers == 48
    assert small.num_layer_visits == 48
    assert small.local_layer_ids == tuple(
        i for i in range(48) if i not in {5, 11, 17, 23, 29, 35, 41, 47}
    )

    schedule = inkling2_visit_schedule(
        num_layers=mini.num_hidden_layers,
        loop=mini.loop,
    )
    assert len(schedule) == 48
    assert [v.layer_index for v in schedule[:6]] == [0, 1, 2, 3, 4, 5]
    assert [v.layer_index for v in schedule[6:18]] == list(range(6, 18))
    assert [v.pass_index for v in schedule[6:18]] == [0] * 12
    assert [v.pass_index for v in schedule[18:30]] == [1] * 12
    assert [v.pass_index for v in schedule[30:42]] == [2] * 12
    assert [v.layer_index for v in schedule[42:48]] == list(range(18, 24))

    assert inkling2_expected_lora_params_per_rank(mini)["total"] == 11_597_376
    assert inkling2_expected_lora_params_per_rank(small)["total"] == 130_618_176

    synthetic_quant = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "nvfp4",
                    "tensors": [
                        f"model.llm.layers.{i}.mlp.experts.w13_weight"
                        for i in range(40)
                    ],
                },
                {
                    "compute_dtype": "mxfp8",
                    "tensors": [
                        f"model.llm.layers.{i}.mlp.experts.w13_weight"
                        for i in range(40, 48)
                    ],
                },
            ]
        }
    }
    assert (
        parse_inkling2_hf_quant_config(synthetic_quant, num_hidden_layers=48)
        == ("nvfp4",) * 40 + ("mxfp8",) * 8
    )
    (tmp_path / "config.json").write_text(json.dumps(_small_config_dict()))
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(synthetic_quant))
    disk_spec = parse_inkling2_text_spec(tmp_path)
    assert disk_spec.expert_quant_by_layer == ("nvfp4",) * 40 + ("mxfp8",) * 8


def test_quant_expert_dequant_and_deinterleave() -> None:
    n_out, k_in = 2, 32
    nib_lo = torch.tensor(3, dtype=torch.uint8)
    nib_hi = torch.tensor(12, dtype=torch.uint8)
    packed = torch.full(
        (n_out, k_in // 2), int((nib_hi << 4) | nib_lo), dtype=torch.uint8
    )
    scale = torch.ones((n_out, k_in // 16), dtype=torch.float8_e4m3fn)
    amax = torch.tensor(6.0, dtype=torch.float32)
    denom = torch.tensor(3.0, dtype=torch.float32)
    out = dequant_nvfp4_reference(packed, scale, amax, denom)
    assert out.shape == (n_out, k_in)
    assert torch.allclose(out[:, 0::2], torch.full((n_out, k_in // 2), 3.0))
    assert torch.allclose(out[:, 1::2], torch.full((n_out, k_in // 2), -4.0))
    assert float(_E2M1_VALUES[3]) == 1.5 and float(_E2M1_VALUES[12]) == -2.0

    w_fp8 = torch.full((n_out, k_in), 1.5, dtype=torch.float8_e4m3fn)
    ue8m0 = torch.full((n_out, k_in // 32), 128, dtype=torch.uint8)
    out_mx = dequant_mxfp8_reference(w_fp8, ue8m0)
    assert torch.allclose(out_mx, torch.full((n_out, k_in), 3.0))

    w13 = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    deint = deinterleave_w13(w13, dim=0)
    assert torch.equal(deint[:3], w13[0::2])
    assert torch.equal(deint[3:], w13[1::2])


def test_lora_vllm_roundtrip_and_param_canonicalization() -> None:
    rank, hidden, inter, num_experts, vocab = 8, 16, 12, 4, 32
    prefix = "base_model.model.model.llm.layers.0"

    w1_a = torch.randn(1, rank, hidden)
    w3_a = torch.randn(1, rank, hidden) + 5.0
    w1_b = torch.randn(num_experts, inter, rank)
    w3_b = torch.randn(num_experts, inter, rank)
    w2_a = torch.randn(num_experts, rank, inter)
    w2_b = torch.randn(1, hidden, rank)
    lm_a = torch.randn(rank, hidden)
    lm_b = torch.randn(vocab, rank)
    attn_a = torch.randn(rank, hidden)
    attn_b = torch.randn(hidden, rank)

    packed_tensors = {
        f"{prefix}.attn.wq_du.lora_A.weight": attn_a,
        f"{prefix}.attn.wq_du.lora_B.weight": attn_b,
        f"{prefix}.mlp.experts.w1.lora_A.weight": w1_a.expand(num_experts, -1, -1)
        .reshape(num_experts * rank, hidden)
        .contiguous(),
        f"{prefix}.mlp.experts.w1.lora_B.weight": w1_b.permute(1, 2, 0)
        .reshape(inter, rank * num_experts)
        .contiguous(),
        f"{prefix}.mlp.experts.w3.lora_A.weight": w3_a.expand(num_experts, -1, -1)
        .reshape(num_experts * rank, hidden)
        .contiguous(),
        f"{prefix}.mlp.experts.w3.lora_B.weight": w3_b.permute(1, 2, 0)
        .reshape(inter, rank * num_experts)
        .contiguous(),
        f"{prefix}.mlp.experts.w2.lora_A.weight": w2_a.reshape(
            num_experts * rank, inter
        ).contiguous(),
        f"{prefix}.mlp.experts.w2.lora_B.weight": w2_b.expand(num_experts, -1, -1)
        .permute(1, 2, 0)
        .reshape(hidden, rank * num_experts)
        .contiguous(),
        "base_model.model.lm_head.lora_A.weight": lm_a,
        "base_model.model.lm_head.lora_B.weight": lm_b,
    }
    cfg = {"r": rank, "art_lora_layout": {"expert": "shared_outer"}}

    exported, _ = inkling2_to_vllm_lora_tensors(packed_tensors, adapter_config=cfg)
    assert exported[f"{prefix}.mlp.experts.w1.lora_A.weight"].shape == (1, rank, hidden)
    assert exported[f"{prefix}.mlp.experts.w3.lora_A.weight"].shape == (1, rank, hidden)
    assert exported[f"{prefix}.mlp.experts.w1.lora_B.weight"].shape == (
        num_experts,
        inter,
        rank,
    )
    assert exported[f"{prefix}.mlp.experts.w2.lora_A.weight"].shape == (
        num_experts,
        rank,
        inter,
    )
    assert exported[f"{prefix}.mlp.experts.w2.lora_B.weight"].shape == (1, hidden, rank)
    assert not torch.allclose(
        exported[f"{prefix}.mlp.experts.w1.lora_A.weight"],
        exported[f"{prefix}.mlp.experts.w3.lora_A.weight"],
    )

    restored = inkling2_from_vllm_lora_tensors(exported, adapter_config=cfg)
    for e in range(num_experts):
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.gate_proj.lora_A.weight"], w1_a[0]
        )
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.up_proj.lora_A.weight"], w3_a[0]
        )
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.gate_proj.lora_B.weight"], w1_b[e]
        )
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.up_proj.lora_B.weight"], w3_b[e]
        )
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.down_proj.lora_A.weight"], w2_a[e]
        )
        assert torch.allclose(
            restored[f"{prefix}.mlp.experts.{e}.down_proj.lora_B.weight"], w2_b[0]
        )

    reexported, _ = inkling2_to_vllm_lora_tensors(restored, adapter_config=cfg)
    for k, v in exported.items():
        assert torch.allclose(reexported[k], v)

    with pytest.raises(RuntimeError):
        inkling2_from_vllm_lora_tensors(packed_tensors, adapter_config={"r": 0})

    unembed_alias = {
        "base_model.model.model.llm.unembed.lora_A.weight": lm_a,
        "base_model.model.model.llm.unembed.lora_B.weight": lm_b,
    }
    imported_unembed = inkling2_from_vllm_lora_tensors(
        unembed_alias, adapter_config=cfg
    )
    assert torch.equal(imported_unembed["base_model.model.lm_head.lora_A.weight"], lm_a)
    assert torch.equal(imported_unembed["base_model.model.lm_head.lora_B.weight"], lm_b)

    for seg in (
        "decoder.layers.0.self_attention.wq_du_lora.A_T",
        "decoder.layers.0.self_attention.wr_du_lora.A_T",
        "decoder.layers.0.self_attention.gate_attn_lora.A_T",
        "decoder.layers.0.self_attention.wk_dv_lora.A_T",
        "decoder.layers.0.self_attention.wv_dv_lora.A_T",
        "decoder.layers.0.self_attention.wo_ud.lora.A_T",
    ):
        assert is_art_adapter_param_name(seg)
    assert (
        canonical_art_param_name(
            "module.decoder.layers.0.self_attention.wo_ud.linear_proj.weight"
        )
        == "decoder.layers.0.self_attention.wo_ud.weight"
    )


def test_per_expert_lora_vllm_roundtrip_preserves_distinct_experts_without_layout_key() -> (
    None
):
    torch.manual_seed(11)
    rank, hidden, inter, num_experts = 4, 16, 12, 4
    prefix = "base_model.model.model.llm.layers.0"

    w1_a = torch.randn(num_experts, rank, hidden)
    w3_a = torch.randn(num_experts, rank, hidden)
    w1_b = torch.randn(num_experts, inter, rank)
    w3_b = torch.randn(num_experts, inter, rank)
    w2_a = torch.randn(num_experts, rank, inter)
    w2_b = torch.randn(num_experts, hidden, rank)

    # 1) Packed 2D input with NO "art_lora_layout" key (default LoraLayout() per_expert).
    packed_tensors = {
        f"{prefix}.mlp.experts.w1.lora_A.weight": w1_a.reshape(
            num_experts * rank, hidden
        ).contiguous(),
        f"{prefix}.mlp.experts.w1.lora_B.weight": w1_b.permute(1, 2, 0)
        .reshape(inter, rank * num_experts)
        .contiguous(),
        f"{prefix}.mlp.experts.w3.lora_A.weight": w3_a.reshape(
            num_experts * rank, hidden
        ).contiguous(),
        f"{prefix}.mlp.experts.w3.lora_B.weight": w3_b.permute(1, 2, 0)
        .reshape(inter, rank * num_experts)
        .contiguous(),
        f"{prefix}.mlp.experts.w2.lora_A.weight": w2_a.reshape(
            num_experts * rank, inter
        ).contiguous(),
        f"{prefix}.mlp.experts.w2.lora_B.weight": w2_b.permute(1, 2, 0)
        .reshape(hidden, rank * num_experts)
        .contiguous(),
    }
    cfg_no_layout = {"r": rank}

    exported, _ = inkling2_to_vllm_lora_tensors(
        packed_tensors, adapter_config=cfg_no_layout
    )
    assert exported[f"{prefix}.mlp.experts.w1.lora_A.weight"].shape == (
        num_experts,
        rank,
        hidden,
    )
    assert exported[f"{prefix}.mlp.experts.w3.lora_A.weight"].shape == (
        num_experts,
        rank,
        hidden,
    )
    assert exported[f"{prefix}.mlp.experts.w2.lora_B.weight"].shape == (
        num_experts,
        hidden,
        rank,
    )

    restored = inkling2_from_vllm_lora_tensors(exported, adapter_config=cfg_no_layout)
    for e in range(num_experts):
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.gate_proj.lora_A.weight"], w1_a[e]
        )
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.up_proj.lora_A.weight"], w3_a[e]
        )
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.down_proj.lora_B.weight"], w2_b[e]
        )
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.gate_proj.lora_B.weight"], w1_b[e]
        )
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.up_proj.lora_B.weight"], w3_b[e]
        )
        assert torch.equal(
            restored[f"{prefix}.mlp.experts.{e}.down_proj.lora_A.weight"], w2_a[e]
        )

    # 2) Re-export from per-expert dict with NO "art_lora_layout" key (and explicit per_expert).
    for cfg in (
        cfg_no_layout,
        {"r": rank, "art_lora_layout": {"expert": "per_expert"}},
    ):
        reexported, _ = inkling2_to_vllm_lora_tensors(restored, adapter_config=cfg)
        for k, v in exported.items():
            assert torch.equal(reexported[k], v)

    # 3) Identical expert slices without "art_lora_layout" still collapse to [1, ...].
    shared_restored = dict(restored)
    for e in range(num_experts):
        shared_restored[f"{prefix}.mlp.experts.{e}.gate_proj.lora_A.weight"] = w1_a[0]
        shared_restored[f"{prefix}.mlp.experts.{e}.up_proj.lora_A.weight"] = w3_a[0]
        shared_restored[f"{prefix}.mlp.experts.{e}.down_proj.lora_B.weight"] = w2_b[0]
    collapsed, _ = inkling2_to_vllm_lora_tensors(
        shared_restored, adapter_config=cfg_no_layout
    )
    assert collapsed[f"{prefix}.mlp.experts.w1.lora_A.weight"].shape == (
        1,
        rank,
        hidden,
    )
    assert collapsed[f"{prefix}.mlp.experts.w3.lora_A.weight"].shape == (
        1,
        rank,
        hidden,
    )
    assert collapsed[f"{prefix}.mlp.experts.w2.lora_B.weight"].shape == (
        1,
        hidden,
        rank,
    )


def test_spec_validation_and_max_position_embeddings_fallback() -> None:
    # model_max_length falls back to max_position_embeddings when absent.
    cfg = _small_config_dict()
    cfg["text_config"]["max_position_embeddings"] = 262144
    cfg["text_config"].pop("model_max_length", None)
    assert parse_inkling2_text_spec(cfg).model_max_length == 262144

    # Explicit model_max_length wins over max_position_embeddings.
    cfg["text_config"]["model_max_length"] = 65536
    assert parse_inkling2_text_spec(cfg).model_max_length == 65536

    # Explicit null max_position_embeddings without model_max_length falls back to 1048576.
    cfg["text_config"].pop("model_max_length", None)
    cfg["text_config"]["max_position_embeddings"] = None
    assert parse_inkling2_text_spec(cfg).model_max_length == 1048576

    # gate_rank must be positive.
    with pytest.raises(ValueError, match="gate_rank"):
        Inkling2LoopSpec(core_start=6, core_end=18, num_passes=2, gate_rank=0)

    # loop.core_end must not exceed num_hidden_layers.
    bad_end = _mini_config_dict()
    bad_end["text_config"]["loop_config"]["core_end"] = 30
    with pytest.raises(ValueError, match="core_end"):
        parse_inkling2_text_spec(bad_end)

    # loop.core_start must be aligned to n_layers_per_attn_res_block.
    bad_start = _mini_config_dict()
    bad_start["text_config"]["loop_config"]["core_start"] = 5
    with pytest.raises(ValueError, match="n_layers_per_attn_res_block"):
        parse_inkling2_text_spec(bad_start)
