"""CPU unit tests for Inkling 2 (`inkling2` / `inkling2_loop`) support."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from art.megatron.inkling2.ops import (
    attn_res_mix,
    build_prefix_tree_sconv_plan,
    compute_prefix_tree_ancestors_and_depths,
    dynamic_short_conv,
    l2_clip,
    message_gate,
    situ_and_mul,
    static_short_conv,
)
from art.megatron.inkling2.quant_experts import (
    _E2M1_VALUES,
    deinterleave_w13,
    dequant_mxfp8_reference,
    dequant_nvfp4_reference,
)
from art.megatron.inkling2.spec import (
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
from art.megatron.model_support.handlers.inkling2 import (
    INKLING2_HANDLER,
    _inkling2_from_vllm_lora_tensors,
    _inkling2_to_vllm_lora_tensors,
)
from art.megatron.routed_experts import (
    RoutingContext,
    capture_routes,
    use_route_visit,
    use_routes,
    validate_routes,
)
from art.megatron.vision import (
    _decode_preserving_alpha_image,
    _remap_inkling2_visual_state_dict,
    get_vision_sidecar_factory,
)
from art.megatron.weights.param_name_canonicalization import is_art_adapter_param_name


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
    for name in INKLING2_MODELS:
        spec = get_model_support_spec(name)
        assert spec == INKLING2_SPEC
        handler = get_model_support_handler(name)
        assert handler is INKLING2_HANDLER
        assert handler.cp_supported is True
        assert handler.is_moe is True
    assert get_vision_sidecar_factory("inkling2") is not None
    assert get_vision_sidecar_factory("inkling2_loop") is not None


def test_spec_parsing_and_exact_lora_param_counts() -> None:
    mini = parse_inkling2_text_spec(_mini_config_dict())
    small = parse_inkling2_text_spec(_small_config_dict())

    assert isinstance(mini, Inkling2TextSpec)
    assert mini.is_looped is True
    assert mini.num_hidden_layers == 24
    assert mini.num_layer_visits == 48
    assert mini.local_layer_ids == tuple(
        i for i in range(24) if i not in {5, 11, 17, 23}
    )
    assert small.is_looped is False
    assert small.num_hidden_layers == 48
    assert small.num_layer_visits == 48
    assert small.local_layer_ids == tuple(
        i for i in range(48) if i not in {5, 11, 17, 23, 29, 35, 41, 47}
    )

    schedule = inkling2_visit_schedule(
        num_layers=mini.num_hidden_layers,
        core_start=mini.loop_core_start,
        core_end=mini.loop_core_end,
        num_passes=mini.loop_num_passes,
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

    mini_cfg = Path("/tmp/inkling2-refs/configs/mini_config.json")
    mini_q = Path("/tmp/inkling2-refs/configs/mini_quant.json")
    if mini_cfg.is_file() and mini_q.is_file():
        mini_disk = parse_inkling2_text_spec(json.loads(mini_cfg.read_text()))
        assert inkling2_expected_lora_params_per_rank(mini_disk)["total"] == 11_597_376
        fmts = parse_inkling2_hf_quant_config(
            mini_q, num_hidden_layers=mini_disk.num_hidden_layers
        )
        assert fmts == ("nvfp4",) * 20 + ("mxfp8",) * 4


def test_quant_expert_dequant_and_deinterleave() -> None:
    # Check low/high nibble packing & E2M1 LUT decode
    n_out, k_in = 2, 32
    nib_lo = torch.tensor(3, dtype=torch.uint8)  # 1.5
    nib_hi = torch.tensor(12, dtype=torch.uint8)  # -2.0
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

    # Check MXFP8 E8M0 scale decode (128 -> 2^1 = 2.0)
    w_fp8 = torch.full((n_out, k_in), 1.5, dtype=torch.float8_e4m3fn)
    ue8m0 = torch.full((n_out, k_in // 32), 128, dtype=torch.uint8)
    out_mx = dequant_mxfp8_reference(w_fp8, ue8m0)
    assert torch.allclose(out_mx, torch.full((n_out, k_in), 3.0))

    # Check interleaved w13 -> [gate; up]
    w13 = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    deint = deinterleave_w13(w13, dim=0)
    assert torch.equal(deint[:3], w13[0::2])
    assert torch.equal(deint[3:], w13[1::2])


def test_ops_math_and_prefix_tree_sconv_isolation() -> None:
    torch.manual_seed(0)
    # SiTU uncapped gate in sigmoid(g)
    g = torch.tensor([[8.0, -3.0]])
    u = torch.tensor([[10.0, 2.0]])
    actual = situ_and_mul(torch.cat((g, u), dim=-1), 4.0, 25.0)
    expected = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (
        25.0 * torch.tanh(u / 25.0)
    )
    assert torch.allclose(actual, expected, atol=1e-6)

    # L2 clip
    v = torch.tensor([[30.0, 40.0]])  # norm=50
    clipped = l2_clip(v, 10.0)
    assert torch.allclose(clipped, torch.tensor([[6.0, 8.0]]), atol=1e-5)

    # AttnRes mix
    sources = [torch.randn(2, 1, 8), torch.randn(2, 1, 8)]
    queries = torch.randn(2, 8)
    mixed = attn_res_mix(sources, queries, normalize_values=True)
    assert mixed.shape == (2, 2, 1, 8)
    assert mixed.dtype == torch.float32

    # Message gate
    h = torch.randn(3, 1, 8, dtype=torch.bfloat16)
    m = torch.randn(3, 1, 8, dtype=torch.bfloat16)
    blended = message_gate(
        h,
        m,
        torch.randn(4, 16, dtype=torch.bfloat16),
        torch.randn(8, 4, dtype=torch.bfloat16),
        torch.randn(8, 4, dtype=torch.bfloat16),
    )
    assert blended.shape == h.shape

    # Prefix-tree sconv: root [0..3], branch A [4..6] parent=0, branch B [7..9] parent=0.
    # Branch B must NOT see branch A, and its first token MUST see root's tail!
    group_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2]], dtype=torch.int64)
    parent_ids = torch.tensor([[-1, -1, -1, -1, 0, 0, 0, 0, 0, 0]], dtype=torch.int64)
    parent_tok, depths, _ = compute_prefix_tree_ancestors_and_depths(
        group_ids[0], parent_ids[0]
    )
    assert depths == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6]
    assert parent_tok[7] == 3

    plan, positions = build_prefix_tree_sconv_plan(
        group_ids=group_ids,
        parent_ids=parent_ids,
        width=4,
        device=torch.device("cpu"),
    )
    x = torch.randn(10, 1, 8)
    w = torch.randn(8, 4)
    out_tree = static_short_conv(x, w, positions, halo=plan)

    # Reference standalone sequence for branch B = root + branch B
    x_b = torch.cat((x[:4], x[7:10]), dim=0)
    pos_b = torch.arange(7, dtype=torch.int64).unsqueeze(1)
    out_b_ref = static_short_conv(x_b, w, pos_b)
    assert torch.allclose(out_tree[7:10], out_b_ref[4:7], atol=1e-6)

    # Same isolation check for dynamic_short_conv
    dyn_w = torch.randn(10, 1, 2, 4)
    dyn_b_w = torch.cat((dyn_w[:4], dyn_w[7:10]), dim=0)
    stat_w = torch.randn(4, 8)
    out_dyn_tree = dynamic_short_conv(x, stat_w, dyn_w, positions, halo=plan)
    out_dyn_ref = dynamic_short_conv(x_b, stat_w, dyn_b_w, pos_b)
    assert torch.allclose(out_dyn_tree[7:10], out_dyn_ref[4:7], atol=1e-6)


def test_lora_vllm_roundtrip_preserves_independent_w1_w3_and_unembed() -> None:
    rank, hidden, inter, num_experts, vocab = 8, 16, 12, 4, 32
    prefix = "base_model.model.model.llm.layers.0"

    w1_a = torch.randn(1, rank, hidden)
    w3_a = torch.randn(1, rank, hidden) + 5.0  # strictly distinct from w1_a
    w1_b = torch.randn(num_experts, inter, rank)
    w3_b = torch.randn(num_experts, inter, rank)
    w2_a = torch.randn(num_experts, rank, inter)
    w2_b = torch.randn(1, hidden, rank)
    lm_a = torch.randn(rank, hidden)
    lm_b = torch.randn(vocab, rank)
    attn_a = torch.randn(rank, hidden)
    attn_b = torch.randn(hidden, rank)

    # Packed 2D format emitted by lora_publish.py (expert_rows + rank_major_expert_cols)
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

    exported, _ = _inkling2_to_vllm_lora_tensors(packed_tensors, adapter_config=cfg)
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

    restored = _inkling2_from_vllm_lora_tensors(exported, adapter_config=cfg)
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

    reexported, _ = _inkling2_to_vllm_lora_tensors(restored, adapter_config=cfg)
    for k, v in exported.items():
        assert torch.allclose(reexported[k], v)

    # Check model.llm.unembed alias normalization
    unembed_alias = {
        "base_model.model.model.llm.unembed.lora_A.weight": lm_a,
        "base_model.model.model.llm.unembed.lora_B.weight": lm_b,
    }
    imported_unembed = _inkling2_from_vllm_lora_tensors(
        unembed_alias, adapter_config=cfg
    )
    assert torch.equal(imported_unembed["base_model.model.lm_head.lora_A.weight"], lm_a)
    assert torch.equal(imported_unembed["base_model.model.lm_head.lora_B.weight"], lm_b)

    for seg in (
        "model.layers.0.wq_du_lora.A_T",
        "model.layers.0.wr_du_lora.A_T",
        "model.layers.0.gate_attn_lora.A_T",
        "model.layers.0.wk_dv_lora.A_T",
        "model.layers.0.wv_dv_lora.A_T",
        "model.layers.0.wo_ud_lora.A_T",
    ):
        assert is_art_adapter_param_name(seg)


def test_per_visit_r3_validation_and_context_replay() -> None:
    # 24 physical routers -> 48 logical visits (Mini schedule)
    routers = []
    for phys in range(24):
        if phys < 6:
            visits = (phys,)
        elif phys < 18:
            visits = (phys, phys + 12, phys + 24)
        else:
            visits = (phys + 24,)
        r = SimpleNamespace(
            topk=8,
            config=SimpleNamespace(num_moe_experts=128),
            _art_route_visit_indices=visits,
        )
        routers.append((r, phys))

    routes = torch.arange(8, dtype=torch.uint8).view(1, 1, 8).expand(4, 48, 8).clone()
    validated = validate_routes(routes, 4, 48, routers)
    assert validated.shape == (4, 48, 8)
    assert validated.dtype == torch.uint8

    with pytest.raises(IndexError):
        validate_routes(routes[:, :24], 4, 24, routers)

    # Test use_route_visit + capture_routes under reverse-order recompute simulation
    router_obj = routers[6][0]
    visit_map = {
        id(router_obj): {
            6: {"attention": torch.full((4, 8), 11, dtype=torch.int64)},
            18: {"attention": torch.full((4, 8), 22, dtype=torch.int64)},
            30: {"attention": torch.full((4, 8), 33, dtype=torch.int64)},
        }
    }
    ctx = RoutingContext(
        targets={id(router_obj): visit_map[id(router_obj)][6]},
        visit_targets=visit_map,
    )
    closures = []
    with use_routes(ctx):
        for v in (6, 18, 30):
            with use_route_visit(v):

                @capture_routes
                def _step(target_router=router_obj):
                    from art.megatron.routed_experts import CURRENT_ROUTES

                    cur = CURRENT_ROUTES.get()
                    assert (
                        cur is not None
                        and cur.visit_targets is not None
                        and cur.visit_index is not None
                    )
                    return cur.visit_targets[id(target_router)][int(cur.visit_index)][
                        cur.layout
                    ]

                closures.append(_step)

    # Simulate reverse-order backward recompute
    assert int(closures[2]()[0, 0]) == 33
    assert int(closures[1]()[0, 0]) == 22
    assert int(closures[0]()[0, 0]) == 11


def test_vision_alpha_preservation_and_checkpoint_key_remap() -> None:
    from PIL import Image

    img = Image.new("RGBA", (40, 40), (10, 20, 30, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    decoded = _decode_preserving_alpha_image(buf.getvalue())
    assert decoded.mode == "RGBA"

    raw = {
        "backbone.embeddings.class_embedding": torch.zeros(1),
        "backbone.embeddings.cls_position_embedding": torch.zeros(1),
        "backbone.embeddings.patch_embedding.weight": torch.zeros(1),
        "backbone.embeddings.position_embedding": torch.zeros(1),
        "backbone.ln_pre.weight": torch.zeros(1),
        "backbone.layers.0.ln_1.weight": torch.zeros(1),
        "backbone.layers.0.ln_2.weight": torch.zeros(1),
        "backbone.layers.0.ls_1.gamma": torch.zeros(1),
        "backbone.layers.0.ls_2.gamma": torch.zeros(1),
        "backbone.layers.0.mlp.c_fc.weight": torch.zeros(1),
        "backbone.layers.0.mlp.c_proj.weight": torch.zeros(1),
        "backbone.layers.0.self_attn.q_proj.weight": torch.zeros(1),
        "proj_in.weight": torch.zeros(1),
        "proj_out.weight": torch.zeros(1),
    }
    remapped = _remap_inkling2_visual_state_dict(raw)
    assert set(remapped) == {
        "embeddings.class_embedding",
        "embeddings.cls_position_embedding",
        "embeddings.patch_embedding.weight",
        "embeddings.position_embedding.weight",
        "pre_layernorm.weight",
        "layers.0.layernorm_before.weight",
        "layers.0.layernorm_after.weight",
        "layers.0.lambda_1",
        "layers.0.lambda_2",
        "layers.0.mlp.fc1.weight",
        "layers.0.mlp.fc2.weight",
        "layers.0.self_attn.q_proj.weight",
        "merger.linear_1.weight",
        "merger.linear_2.weight",
    }


def _ensure_stub_megatron(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide minimal `megatron.core` stubs on CPU hosts without Megatron installed."""
    import importlib.util
    import sys
    from types import ModuleType

    if importlib.util.find_spec("megatron") is not None:
        return

    class _StubMegatronModule(torch.nn.Module):
        def __init__(self, config=None, *args, **kwargs):
            super().__init__()
            self.config = config

    class _StubTransformerLayer(_StubMegatronModule):
        pass

    class _StubTENorm(torch.nn.Module):
        def __new__(cls, *args, **kwargs):
            # Mimics Megatron-Core's TENorm.__new__ factory returning an unrelated module.
            return torch.nn.Identity()

    def _stub_mark_keep_in_fp32(param: torch.nn.Parameter) -> torch.nn.Parameter:
        setattr(param, "_keep_in_fp32", True)
        return param

    pkgs = [
        "megatron",
        "megatron.core",
        "megatron.core.extensions",
        "megatron.core.extensions.transformer_engine",
        "megatron.core.process_groups_config",
        "megatron.core.tensor_parallel",
        "megatron.core.tensor_parallel.layers",
        "megatron.core.tensor_parallel.mappings",
        "megatron.core.transformer",
        "megatron.core.transformer.module",
        "megatron.core.transformer.transformer_layer",
    ]
    for name in pkgs:
        mod = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)

    te_mod = sys.modules["megatron.core.extensions.transformer_engine"]
    setattr(te_mod, "TEColumnParallelLinear", torch.nn.Linear)
    setattr(te_mod, "TERowParallelLinear", torch.nn.Linear)
    setattr(te_mod, "TENorm", _StubTENorm)

    pg_mod = sys.modules["megatron.core.process_groups_config"]
    setattr(pg_mod, "ProcessGroupCollection", object)

    tp_layers = sys.modules["megatron.core.tensor_parallel.layers"]
    setattr(tp_layers, "set_tensor_model_parallel_attributes", lambda *a, **kw: None)

    tp_map = sys.modules["megatron.core.tensor_parallel.mappings"]
    setattr(tp_map, "copy_to_tensor_model_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "gather_from_sequence_parallel_region", lambda x, *a, **kw: x)
    setattr(tp_map, "scatter_to_sequence_parallel_region", lambda x, *a, **kw: x)

    t_mod = sys.modules["megatron.core.transformer.module"]
    setattr(t_mod, "MegatronModule", _StubMegatronModule)
    setattr(t_mod, "mark_keep_in_fp32", _stub_mark_keep_in_fp32)

    t_layer = sys.modules["megatron.core.transformer.transformer_layer"]
    setattr(t_layer, "TransformerLayer", _StubTransformerLayer)


def test_prefix_tree_self_parent_multi_root_and_attention_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canonical self-parented roots (`parent_id == group_id`) must never spin or leak."""
    _ensure_stub_megatron(monkeypatch)
    from art.megatron.inkling2.attention import (
        _eager_relative_sink_attention,
        build_inkling2_prefix_tree_state,
    )

    # Doc A root (0) -> branches (1, 2); Doc B independent self-parented root (3)
    group_ids = torch.tensor(
        [[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3]], dtype=torch.int64
    )
    parent_tok, depths, roots = compute_prefix_tree_ancestors_and_depths(
        group_ids[0], parent_ids[0]
    )
    assert depths == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 0, 1, 2, 3]
    assert parent_tok[0] == -1 and parent_tok[10] == -1
    assert parent_tok[4] == 3 and parent_tok[7] == 3
    assert set(roots) == {0, 3}

    state = build_inkling2_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
    )
    anc = state.is_ancestor[0]
    # Root 0 is ancestor of 0, 1, 2 but NOT 3; 1 and 2 are mutually disjoint; 3 sees only 3
    assert bool(anc[1, 0]) and bool(anc[2, 0])
    assert not bool(anc[1, 2]) and not bool(anc[2, 1])
    assert not bool(anc[3, 0]) and not bool(anc[0, 3]) and bool(anc[3, 3])

    torch.manual_seed(42)
    s_len, b_sz, hq, hkv, d_head, ext = 14, 1, 4, 2, 8, 16
    q = torch.randn(s_len, b_sz, hq, d_head)
    k = torch.randn(s_len, b_sz, hkv, d_head)
    v = torch.randn(s_len, b_sz, hkv, d_head)
    rel = torch.randn(b_sz, hq, s_len, ext)
    sink = torch.randn(b_sz, hq, s_len)

    out_base = _eager_relative_sink_attention(
        q,
        k,
        v,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    # Perturb branch 2 and doc B (seg 3); branch 1 outputs (tokens 4..6) must be bit-identical
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[7:] += 10.0
    v_mut[7:] -= 10.0
    out_mut = _eager_relative_sink_attention(
        q,
        k_mut,
        v_mut,
        rel,
        sink,
        q_depths=state.q_depths,
        kv_depths=state.kv_depths,
        q_seg_ids=state.q_seg_ids,
        kv_seg_ids=state.kv_seg_ids,
        is_ancestor=state.is_ancestor,
        window=None,
        out_dtype=torch.float32,
    )
    assert torch.equal(out_base[4:7], out_mut[4:7])


def test_uneven_cp_state_sizing_and_full_kv_all_to_all_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP > 1 must size per-rank buffers to local_padded and all-to-all uneven valid_counts."""
    _ensure_stub_megatron(monkeypatch)
    from art.megatron.inkling2.attention import build_inkling2_context_parallel_state

    # Packed S=2560 split unevenly across CP=2: rank 0 owns 1072, rank 1 owns 1488
    group_ids = torch.tensor(
        [[0] * 640 + [1] * 432 + [2] * 760 + [3] * 728], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0] * 640 + [0] * 432 + [0] * 760 + [3] * 728], dtype=torch.int64
    )
    layout_index = SimpleNamespace(
        token_counts_by_rank=(1072, 1488),
        ownership_ranges_by_rank=(
            ((0, 640, 0), (640, 1072, 640)),
            ((1072, 1832, 0), (1832, 2560, 760)),
        ),
    )

    for rank, valid_len, padded_len in ((0, 1072, 1152), (1, 1488, 1536)):
        cp_state = SimpleNamespace(
            cp_group=object(),
            rank_plan=SimpleNamespace(rank=rank, token_layout_index=layout_index),
        )
        state = build_inkling2_context_parallel_state(
            group_ids=group_ids,
            parent_ids=parent_ids,
            context_parallel_state=cp_state,
            device=torch.device("cpu"),
            input_pos=torch.zeros((1, padded_len), dtype=torch.int64),
        )
        assert state.q_depths.shape == (1, padded_len)
        assert state.q_seg_ids.shape == (1, padded_len)
        assert state.positions.shape == (padded_len, 1)
        assert (state.q_seg_ids[0, valid_len:] == -1).all()
        assert state.full_kv_plan is not None
        assert state.full_kv_plan.mode == "all_gather"
        assert state.full_kv_plan.send_splits == (valid_len, valid_len)
        assert state.full_kv_plan.recv_splits == (1072, 1488)
        assert state.full_kv_plan.gather_order is not None
        assert state.full_kv_plan.gather_order.shape == (2560,)
        assert torch.equal(
            state.full_kv_plan.gather_order, torch.arange(2560, dtype=torch.int64)
        )


def test_sparse_block_mask_matches_dense_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse BlockMask.from_kv_blocks must match dense mask_mod across windows & Q!=KV."""
    _ensure_stub_megatron(monkeypatch)
    from art.megatron.inkling2.attention import (
        _build_segment_ancestor_tables,
        _get_or_create_block_mask,
    )

    # Multi-root prefix tree with Q_LEN=384 != KV_LEN=640 (tests uneven block counts)
    kv_len, q_len = 640, 384
    group_ids = torch.tensor(
        [[0] * 160 + [1] * 160 + [2] * 160 + [3] * 160], dtype=torch.int64
    )
    parent_ids = torch.tensor(
        [[0] * 160 + [0] * 160 + [0] * 160 + [3] * 160], dtype=torch.int64
    )
    depths, seg_ids, is_ancestor, sig = _build_segment_ancestor_tables(
        group_ids, parent_ids
    )
    q_slice = torch.cat((torch.arange(64, 256), torch.arange(384, 576)))
    assert int(q_slice.numel()) == q_len
    q_depths = depths[:, q_slice]
    q_seg_ids = seg_ids[:, q_slice]

    block = 128
    qb_cnt, kb_cnt = q_len // block, kv_len // block
    for window in (None, 128, 256):
        mask = _get_or_create_block_mask(
            q_depths=q_depths,
            kv_depths=depths,
            q_seg_ids=q_seg_ids,
            kv_seg_ids=seg_ids,
            is_ancestor=is_ancestor,
            window=window,
            cache={},
            cache_key=(sig, window, q_len, kv_len),
        )
        # Reconstruct dense block visibility oracle
        dist = q_depths[0, :, None] - depths[0, None, :]
        anc = is_ancestor[0, q_seg_ids[0, :, None], seg_ids[0, None, :]]
        vis = anc & (dist >= 0)
        if window is not None:
            vis = vis & (dist < window)
        vis_blocks = vis.view(qb_cnt, block, kb_cnt, block)
        oracle_any = vis_blocks.any(dim=(1, 3))
        oracle_full = vis_blocks.all(dim=(1, 3))
        oracle_partial = oracle_any & ~oracle_full

        got_partial = torch.zeros((qb_cnt, kb_cnt), dtype=torch.bool)
        got_full = torch.zeros((qb_cnt, kb_cnt), dtype=torch.bool)
        for qb in range(qb_cnt):
            n_p = int(mask.kv_num_blocks[0, 0, qb].item())
            for k in mask.kv_indices[0, 0, qb, :n_p].tolist():
                got_partial[qb, int(k)] = True
            assert mask.full_kv_num_blocks is not None
            assert mask.full_kv_indices is not None
            n_f = int(mask.full_kv_num_blocks[0, 0, qb].item())
            for k in mask.full_kv_indices[0, 0, qb, :n_f].tolist():
                got_full[qb, int(k)] = True

        # FlexAttention soundness invariants:
        # 1. Disjoint partial/full block sets
        assert not bool((got_partial & got_full).any())
        # 2. No false negatives: every block with any visible pair is visited
        assert bool((~oracle_any | got_partial | got_full).all()), (
            f"missed block w={window}"
        )
        # 3. No false full blocks: full blocks are strictly a subset of all-visible blocks
        assert bool((~got_full | oracle_full).all()), f"unsafe full block w={window}"
        # 4. Reconstructed [Q_LEN, KV_LEN] mask from BlockMask + mask_mod is bit-identical to oracle
        recon = torch.zeros((q_len, kv_len), dtype=torch.bool)
        q_idx_all = torch.arange(q_len)
        k_idx_all = torch.arange(kv_len)
        for qb in range(qb_cnt):
            qs_sl = slice(qb * block, (qb + 1) * block)
            for kb in range(kb_cnt):
                ks_sl = slice(kb * block, (kb + 1) * block)
                if got_full[qb, kb]:
                    recon[qs_sl, ks_sl] = True
                elif got_partial[qb, kb]:
                    recon[qs_sl, ks_sl] = mask.mask_mod(
                        0, 0, q_idx_all[qs_sl, None], k_idx_all[None, ks_sl]
                    )
        assert torch.equal(recon, vis), f"reconstructed mask mismatch w={window}"


def test_final_norm_is_megatron_module_and_applies_attn_res_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inkling2FinalNorm must NOT inherit TENorm.__new__ factory and must run attn_res_mix."""
    _ensure_stub_megatron(monkeypatch)
    from art.megatron.inkling2.layer import Inkling2FinalNorm

    cfg = SimpleNamespace(
        inkling2_attn_res_normalize_values=True,
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        sequence_parallel=False,
    )
    fnorm = Inkling2FinalNorm(cfg, hidden_size=16, eps=1e-6)
    assert isinstance(fnorm, Inkling2FinalNorm)
    assert fnorm.output_res_query.dtype == torch.float32
    assert getattr(fnorm.output_res_query, "_keep_in_fp32", False) is True

    torch.manual_seed(7)
    with torch.no_grad():
        fnorm.weight.copy_(torch.randn(16, dtype=torch.bfloat16))
        fnorm.output_res_query.copy_(torch.randn(16, dtype=torch.float32))
    bank = [
        torch.randn(5, 1, 16, dtype=torch.bfloat16),
        torch.randn(5, 1, 16, dtype=torch.bfloat16),
    ]
    h = torch.randn(5, 1, 16, dtype=torch.bfloat16)
    actual = fnorm(h, bank=bank)
    mixed = attn_res_mix(
        [*bank, h], fnorm.output_res_query, normalize_values=True, eps=1e-6
    )[0]
    expected = (
        mixed
        * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + 1e-6)
        * fnorm.weight.float()
    ).to(torch.bfloat16)
    assert torch.equal(actual, expected)


def test_fast_weight_loader_expert_sliced_companion_prefetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expert-sliced companions (`_scale`, `_amax`) & scalar `_outer_scale_denominator`
    must be prefetched in shard waves with zero fallback disk reads and immediate eviction.
    """
    import sys
    from types import ModuleType

    from safetensors.torch import save_file

    from art.megatron.runtime._fast_weight_loader import (
        fast_load_prepared_weights_hf_to_megatron,
    )

    num_experts = 8
    ep_start, ep_stop = 4, 8  # EP=2 rank 1 owns experts [4, 8)
    w_key = "model.llm.layers.0.mlp.experts.w13_weight"
    s_key = f"{w_key}_scale"
    a_key = f"{w_key}_amax"
    d_key = f"{w_key}_outer_scale_denominator"

    w_full = torch.arange(num_experts * 4 * 8, dtype=torch.uint8).reshape(
        num_experts, 4, 8
    )
    s_full = torch.full((num_experts, 4, 1), 1.5, dtype=torch.float8_e4m3fn)
    a_full = torch.arange(1, num_experts + 1, dtype=torch.float32)
    d_full = torch.tensor(6.0, dtype=torch.float32)

    # Deliberately place weight in shard 0 and ALL companions in shard 1 (wave_size=1)
    save_file({w_key: w_full}, str(tmp_path / "shard-0.safetensors"))
    save_file(
        {s_key: s_full, a_key: a_full, d_key: d_full},
        str(tmp_path / "shard-1.safetensors"),
    )
    key_to_filename = {
        w_key: "shard-0.safetensors",
        s_key: "shard-1.safetensors",
        a_key: "shard-1.safetensors",
        d_key: "shard-1.safetensors",
    }

    class _NoFallbackStateDict(dict):
        def __getitem__(self, key: str):
            raise AssertionError(f"Unexpected fallback disk read for {key!r}")

    state = _NoFallbackStateDict({k: None for k in key_to_filename})

    class _FakeExpertSlice:
        def __init__(self, tensor, *, global_start, global_stop, physical_to_logical):
            self.tensor = tensor
            self.global_start = global_start
            self.global_stop = global_stop

        def __getitem__(self, idx: int):
            assert self.global_start <= idx < self.global_stop
            return self.tensor[idx - self.global_start]

    class _FakeCachedLookup:
        def __init__(self, *, cache, source, device=None):
            self._cache = cache
            self._source = source

        def keys(self):
            return self._source.keys()

        def __contains__(self, key: object) -> bool:
            return key in self._cache or key in self._source

        def __getitem__(self, key: str):
            if key in self._cache:
                return self._cache[key]
            return self._source[key]

    fake_br = ModuleType("art.megatron.runtime.bridge_runtime")
    setattr(fake_br, "ExpertTensorSlice", _FakeExpertSlice)
    setattr(fake_br, "_CachedStateLookup", _FakeCachedLookup)
    setattr(
        fake_br,
        "_iter_hf_param_names",
        lambda p: (p,) if isinstance(p, str) else tuple(p.values()),
    )
    setattr(
        fake_br,
        "_planned_hf_weight_source",
        lambda bridge, key, task=None: SimpleNamespace(kind="direct", logical_key=key),
    )
    setattr(
        fake_br,
        "_select_physical_key_option",
        lambda src, st: (src.logical_key,),
    )
    setattr(fake_br, "_needs_local_hf_prefetch", lambda task: False)
    setattr(fake_br, "_needs_expert_slice_prefetch", lambda task: True)
    setattr(fake_br, "_expert_slice_range", lambda task: (ep_start, ep_stop))
    setattr(fake_br, "get_expert_parallel_layout", lambda cfg: None)
    setattr(fake_br, "_shared_embedding_broadcast_model", lambda m: m)

    fake_ps = ModuleType("megatron.core.parallel_state")
    setattr(fake_ps, "get_data_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_expert_data_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_tensor_model_parallel_group", lambda **kw: None)
    setattr(fake_ps, "get_expert_tensor_parallel_group", lambda **kw: None)

    observed_cache: list[dict] = []
    loaded_scales: dict[int, torch.Tensor] = {}
    loaded_amaxes: dict[int, float] = {}
    loaded_denoms: list[float] = []

    class _FakeMapping:
        is_expert = True
        tp_size = 1
        tp_rank = 0

        def __init__(self, expert_idx: int) -> None:
            self.hf_param = w_key
            self.megatron_param = (
                f"decoder.layers.0.mlp.experts.linear_fc1.weight{expert_idx - ep_start}"
            )
            self.expert_idx = expert_idx

        def hf_to_megatron(self, hf_weights, megatron_module):
            w_slice, s_slice, a_slice, d_ten = hf_weights
            assert isinstance(w_slice, _FakeExpertSlice)
            assert isinstance(s_slice, _FakeExpertSlice)
            assert isinstance(a_slice, _FakeExpertSlice)
            assert isinstance(d_ten, torch.Tensor) and d_ten.ndim == 0
            loaded_scales[self.expert_idx] = s_slice[self.expert_idx].clone()
            loaded_amaxes[self.expert_idx] = float(a_slice[self.expert_idx].item())
            loaded_denoms.append(float(d_ten.item()))
            return w_slice[self.expert_idx].clone()

    class _FakeBridge:
        def art_hf_companion_keys(self, keys, hf_state_dict):
            return {
                k: ((f"{k}_scale", f"{k}_amax"), (f"{k}_outer_scale_denominator",))
                for k in keys
                if k == w_key
            }

        def maybe_modify_loaded_hf_weight(self, hf_param, cached_state):
            observed_cache.append(cached_state._cache)
            return (
                cached_state[hf_param],
                cached_state[f"{hf_param}_scale"],
                cached_state[f"{hf_param}_amax"],
                cached_state[f"{hf_param}_outer_scale_denominator"],
            )

        def _broadcast_shared_embeddings(self, m):
            return None

    targets = [
        torch.nn.Parameter(torch.empty((4, 8), dtype=torch.uint8), requires_grad=False)
        for _ in range(ep_start, ep_stop)
    ]
    tasks = [
        SimpleNamespace(
            mapping=_FakeMapping(e),
            megatron_module=SimpleNamespace(config=None),
            param_weight=targets[e - ep_start],
            param_name=f"weight{e - ep_start}",
        )
        for e in range(ep_start, ep_stop)
    ]

    with monkeypatch.context() as mp:
        mp.setenv("ART_MEGATRON_FAST_WEIGHT_LOAD_WAVE_SIZE", "1")
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setitem(sys.modules, "art.megatron.runtime.bridge_runtime", fake_br)
        mp.setitem(sys.modules, "megatron", ModuleType("megatron"))
        mp.setitem(sys.modules, "megatron.core", ModuleType("megatron.core"))
        mp.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)

        fast_load_prepared_weights_hf_to_megatron(
            _FakeBridge(),
            SimpleNamespace(model_name_or_path=str(tmp_path), state=state),
            [object()],
            tasks,
            key_to_filename=key_to_filename,
            source_path=tmp_path,
        )

    for idx, e in enumerate(range(ep_start, ep_stop)):
        assert torch.equal(targets[idx].data, w_full[e])
        assert torch.equal(loaded_scales[e].float(), s_full[e].float())
        assert loaded_amaxes[e] == float(a_full[e].item())
    assert loaded_denoms == [6.0] * (ep_stop - ep_start)
    # Every companion key must be evicted once all tasks finish
    assert observed_cache and observed_cache[-1] == {}


def test_plan_flex_head_chunks_prevents_int32_stride_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Head chunking keeps every chunk uniform in shape and strictly < 2^30 elements."""
    _ensure_stub_megatron(monkeypatch)
    from art.megatron.inkling2.attention import _plan_flex_head_chunks

    for n_q, n_kv in ((24, 8), (48, 8)):
        for pad_q_len in (2560, 65536, 131072, 262144):
            chunks = _plan_flex_head_chunks(
                batch=1,
                n_q=n_q,
                n_kv=n_kv,
                pad_q_len=pad_q_len,
                extent=1024,
            )
            # Full exact coverage of all Q heads with zero gaps/overlaps
            covered_q = [h for q0, q1, _, _ in chunks for h in range(q0, q1)]
            assert covered_q == list(range(n_q))
            # Every chunk has identical (q_len, kv_len) for single-kernel torch.compile
            shapes = {(q1 - q0, kv1 - kv0) for q0, q1, kv0, kv1 in chunks}
            assert len(shapes) == 1
            for q0, q1, kv0, kv1 in chunks:
                assert (q1 - q0) % (kv1 - kv0) == 0
                assert (q1 - q0) * pad_q_len * 1024 <= (1 << 30)
