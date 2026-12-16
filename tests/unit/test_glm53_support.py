"""Unit tests for GLM-5.3-Flash (`glm5_next`) handler, PEFT codec, kpool planner, and FP8 experts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from art.megatron.glm53.fp8_experts import quant_block128_fp8  # noqa: E402
from art.megatron.model_support import (  # noqa: E402
    GLM53_SPEC,
    default_target_modules_for_model,
    get_model_support_handler,
    get_model_support_spec,
    is_model_support_registered,
    model_supports_context_parallel,
    model_uses_expert_parallel,
)
from art.megatron.model_support.handlers.glm53 import GLM53_HANDLER  # noqa: E402


def test_glm53_registry_and_handler_contract() -> None:
    model_id = "zai-org/GLM-5.3-Flash"
    assert is_model_support_registered(model_id)
    spec = get_model_support_spec(model_id)
    assert spec is GLM53_SPEC
    assert spec.key == "glm53"
    assert spec.handler_key == "glm53"
    assert spec.is_moe is True
    assert model_uses_expert_parallel(model_id) is True
    assert model_supports_context_parallel(model_id) is True

    handler = get_model_support_handler(model_id)
    assert handler is GLM53_HANDLER
    assert handler.key == "glm53"
    assert handler.is_moe is True
    assert handler.has_recurrent_layers is True
    assert handler.build_gdn_execution_spec is True
    assert handler.cp_supported is True

    targets = set(default_target_modules_for_model(model_id))
    expected_16 = {
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_a_proj",
        "f_b_proj",
        "g_a_proj",
        "g_b_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "experts",
    }
    assert targets == expected_16
    assert "kv_b_proj" not in targets
    assert all("indexer" not in t for t in targets)


def test_glm53_configure_tokenizer_sets_mapping_attr() -> None:
    from art.utils.chat_template import TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR

    tok = SimpleNamespace()
    out = GLM53_HANDLER.configure_tokenizer(tok, internal_config={})
    assert out is tok
    assert getattr(tok, TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR) is True

    tok2 = SimpleNamespace()
    GLM53_HANDLER.configure_tokenizer(tok2, internal_config={"chat_template": "custom"})
    assert not hasattr(tok2, TOOL_CALL_ARGUMENTS_AS_MAPPING_ATTR)


def test_glm53_peft_codec_prefix_no_q_permute_and_shared_experts_plural() -> None:
    torch.manual_seed(0)
    r = 4
    q_b = torch.randn(32, r)
    shared_gate_a = torch.randn(r, 16)
    shared_gate_b = torch.randn(16, r)
    lm_a = torch.randn(r, 16)
    lm_b = torch.randn(64, r)

    art_tensors: dict[str, torch.Tensor] = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            r, 16
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b.clone(),
        "base_model.model.model.layers.3.mlp.shared_experts.gate_proj.lora_A.weight": shared_gate_a,
        "base_model.model.model.layers.3.mlp.shared_experts.gate_proj.lora_B.weight": shared_gate_b,
        "base_model.model.lm_head.lora_A.weight": lm_a,
        "base_model.model.lm_head.lora_B.weight": lm_b,
    }
    for e in range(2):
        art_tensors[
            f"base_model.model.model.layers.3.mlp.experts.{e}.gate_up_proj.lora_A.weight"
        ] = torch.randn(r, 16)
        art_tensors[
            f"base_model.model.model.layers.3.mlp.experts.{e}.gate_up_proj.lora_B.weight"
        ] = torch.randn(32, r)
        art_tensors[
            f"base_model.model.model.layers.3.mlp.experts.{e}.down_proj.lora_A.weight"
        ] = torch.randn(r, 16)
        art_tensors[
            f"base_model.model.model.layers.3.mlp.experts.{e}.down_proj.lora_B.weight"
        ] = torch.randn(16, r)

    cfg = {
        "r": r,
        "lora_alpha": 32,
        "target_modules": list(GLM53_SPEC.default_target_modules),
    }
    vllm_tensors, _ = GLM53_HANDLER.to_vllm_lora_tensors(
        art_tensors, adapter_config=cfg
    )

    # Canonical vLLM prefix + lm_head preserved + plural shared_experts + NO q_proj permutation
    assert (
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
        in vllm_tensors
    )
    assert torch.equal(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
        ],
        q_b,
    )
    assert (
        "base_model.model.model.language_model.layers.3.mlp.shared_experts.gate_proj.lora_A.weight"
        in vllm_tensors
    )
    assert "base_model.model.lm_head.lora_A.weight" in vllm_tensors
    assert "base_model.model.lm_head.lora_B.weight" in vllm_tensors
    assert (
        "base_model.model.model.language_model.layers.3.mlp.experts.base_layer.lora_A.weight"
        in vllm_tensors
    )

    restored = GLM53_HANDLER.from_vllm_lora_tensors(vllm_tensors, adapter_config=cfg)
    assert set(restored) == set(art_tensors)
    for k, expected in art_tensors.items():
        assert torch.equal(restored[k], expected), f"Mismatch on roundtrip key {k}"

    sparse = {
        k.replace(".experts.1.", ".experts.2."): v for k, v in art_tensors.items()
    }
    with pytest.raises(ValueError, match="consecutive expert IDs"):
        GLM53_HANDLER.to_vllm_lora_tensors(sparse, adapter_config=cfg)

    # Also verify 3D PEFT shared_outer import (w1/w2/w3 with singleton outer dims)
    w1_a = torch.randn(1, r, 16)
    w1_b = torch.randn(2, 16, r)
    w3_b = torch.randn(2, 16, r)
    w2_a = torch.randn(2, r, 16)
    w2_b = torch.randn(1, 16, r)
    peft_3d = {
        "base_model.model.model.language_model.layers.3.mlp.experts.w1.lora_A.weight": w1_a,
        "base_model.model.model.language_model.layers.3.mlp.experts.w1.lora_B.weight": w1_b,
        "base_model.model.model.language_model.layers.3.mlp.experts.w3.lora_A.weight": w1_a.clone(),
        "base_model.model.model.language_model.layers.3.mlp.experts.w3.lora_B.weight": w3_b,
        "base_model.model.model.language_model.layers.3.mlp.experts.w2.lora_A.weight": w2_a,
        "base_model.model.model.language_model.layers.3.mlp.experts.w2.lora_B.weight": w2_b,
    }
    w3_key = (
        "base_model.model.model.language_model.layers.3.mlp.experts.w3.lora_A.weight"
    )
    tied = peft_3d.pop(w3_key)
    implicit = GLM53_HANDLER.from_vllm_lora_tensors(peft_3d, adapter_config=cfg)
    peft_3d[w3_key] = tied.expand(2, -1, -1).clone()
    expanded = GLM53_HANDLER.from_vllm_lora_tensors(peft_3d, adapter_config=cfg)
    torch.testing.assert_close(implicit, expanded)
    peft_3d[w3_key][1, 0, 0] += 1
    with pytest.raises(ValueError, match="matching w1 and w3"):
        GLM53_HANDLER.from_vllm_lora_tensors(peft_3d, adapter_config=cfg)
    w1_key = (
        "base_model.model.model.language_model.layers.3.mlp.experts.w1.lora_A.weight"
    )
    bad_2d = dict(peft_3d)
    bad_2d[w1_key] = w1_a[0]
    bad_2d[w3_key] = w1_a[0].clone()
    with pytest.raises(ValueError, match="matching w1 and w3"):
        GLM53_HANDLER.from_vllm_lora_tensors(bad_2d, adapter_config=cfg)
    peft_3d[w3_key] = tied
    # The fused width is still 32, but a midpoint split would move one up row
    # into the gate projection.
    uneven = dict(peft_3d)
    uneven[w1_key.replace("lora_A", "lora_B")] = torch.randn(2, 15, r)
    uneven[w3_key.replace("lora_A", "lora_B")] = torch.randn(2, 17, r)
    with pytest.raises(ValueError, match="equal widths"):
        GLM53_HANDLER.from_vllm_lora_tensors(uneven, adapter_config=cfg)
    unpacked = GLM53_HANDLER.from_vllm_lora_tensors(peft_3d, adapter_config=cfg)
    for e in range(2):
        assert torch.equal(
            unpacked[
                f"base_model.model.model.layers.3.mlp.experts.{e}.gate_up_proj.lora_A.weight"
            ],
            w1_a[0],
        )
        assert torch.equal(
            unpacked[
                f"base_model.model.model.layers.3.mlp.experts.{e}.gate_up_proj.lora_B.weight"
            ],
            torch.cat((w1_b[e], w3_b[e]), dim=0),
        )
        assert torch.equal(
            unpacked[
                f"base_model.model.model.layers.3.mlp.experts.{e}.down_proj.lora_A.weight"
            ],
            w2_a[e],
        )
        assert torch.equal(
            unpacked[
                f"base_model.model.model.layers.3.mlp.experts.{e}.down_proj.lora_B.weight"
            ],
            w2_b[0],
        )


def test_glm53_prefix_tree_kpool_straddling_pools_and_tails() -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.glm53.mla_attention import build_glm53_prefix_tree_state

    # Shared prefix length 6 (pos 0..5), branching into:
    #   branch A: tokens 6..10 (pos 6..10, len 5)
    #   branch B: tokens 11..13 (pos 6..8, len 3)
    # Packed layout: [0..5 (g=0, p=-1), 6..10 (g=1, p=0), 11..13 (g=2, p=0)]
    group_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]])
    parent_ids = torch.tensor([[-1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]])
    state = build_glm53_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
        index_kpool=4,
        always_select_tail=True,
    )
    row = state.rows[0]
    # Pools expected:
    #   seg 0: [0, 1, 2, 3]
    #   seg 1: straddling [4, 5, 6, 7]
    #   seg 2: straddling [4, 5, 11, 12]
    assert row.pool_token_routes.tolist() == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [4, 5, 11, 12],
    ]
    # Token 6 (pos 6): tail should be [4, 5, 6]
    assert row.tail_token_routes[6].tolist() == [4, 5, 6]
    # Token 7 (pos 7): complete pool end -> empty tail [-1, -1, -1]
    assert row.tail_token_routes[7].tolist() == [-1, -1, -1]
    # Token 10 (pos 10): tail should be [8, 9, 10]
    assert row.tail_token_routes[10].tolist() == [8, 9, 10]
    # Token 11 (pos 6 on branch B): tail should be [4, 5, 11]
    assert row.tail_token_routes[11].tolist() == [4, 5, 11]
    # Token 13 (pos 8 on branch B): tail should be [13, -1, -1]
    assert row.tail_token_routes[13].tolist() == [13, -1, -1]


def test_frozen_fp8_grouped_linear_cpu_roundtrip_and_apply_invariants() -> None:
    pytest.importorskip("megatron.core")
    from megatron.core.transformer.transformer_config import TransformerConfig

    from art.megatron.glm53.layer import FrozenFp8GroupedLinear

    cfg = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=2)
    with torch.device("meta"):
        lin = FrozenFp8GroupedLinear(
            num_gemms=2, in_features=128, out_features=256, config=cfg
        )
    assert lin._weight_fp8.is_meta
    # Materialize from meta -> cpu via to_empty (mirrors bridge_runtime.py)
    lin.to_empty(device=torch.device("cpu"))
    assert not lin._weight_fp8.is_meta
    assert lin._weight_fp8.dtype is torch.float8_e4m3fn
    assert lin._scale_inv.dtype is torch.float32
    assert lin._buffers["weight0"].data_ptr() == lin._weight_fp8[0].data_ptr()
    assert lin._buffers["scale_inv1"].data_ptr() == lin._scale_inv[1].data_ptr()

    # Load quantized weights into per-expert buffers and verify .bfloat16() preserves FP8!
    torch.manual_seed(42)
    w = torch.randn(2, 256, 128, dtype=torch.bfloat16)
    w_fp8, s_inv = quant_block128_fp8(w)
    for e in range(2):
        lin._buffers[f"weight{e}"].copy_(w_fp8[e])
        lin._buffers[f"scale_inv{e}"].copy_(s_inv[e])

    ptr_before = lin._weight_fp8.data_ptr()
    lin.bfloat16()
    assert lin._weight_fp8.dtype is torch.float8_e4m3fn
    assert lin._scale_inv.dtype is torch.float32
    assert lin._weight_fp8.data_ptr() == ptr_before

    x = torch.randn(6, 128, dtype=torch.bfloat16, requires_grad=True)
    y, bias = lin(x, [2, 4])
    assert bias is None
    assert y.shape == (6, 256)
    assert y.dtype is torch.bfloat16
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (6, 128)


def test_frozen_fp8_te_grouped_mlp_accepts_megatron_core_0_20_1_builder_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mcore 0.20.1 MoELayer builds experts as `experts(n, config, pg_collection=...,
    name=...)`, and TEGroupedMLP shards fc1/fc2 via `pg_collection.expt_tp`."""
    pytest.importorskip("megatron.core")
    from functools import partial

    from megatron.core.transformer.moe.experts import GroupedMLPSubmodules
    from megatron.core.transformer.transformer_config import TransformerConfig

    from art.megatron.glm53 import layer as glm_layer

    names: list[str | None] = []

    class _RecordingFc1(glm_layer.FrozenFp8ColumnParallelGroupedLinear):
        def __init__(self, *args: Any, name: str | None = None, **kwargs: Any) -> None:
            names.append(name)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        glm_layer, "FrozenFp8ColumnParallelGroupedLinear", _RecordingFc1
    )
    expt_tp = object()
    real_get_pg_size = glm_layer.get_pg_size
    monkeypatch.setattr(
        glm_layer,
        "get_pg_size",
        lambda group: 2 if group is expt_tp else real_get_pg_size(group),
    )
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=2,
        num_moe_experts=2,
        moe_ffn_hidden_size=256,
        gated_linear_unit=True,
        add_bias_linear=False,
    )
    pg_collection = SimpleNamespace(ep=object(), expt_tp=expt_tp)
    experts_builder = partial(
        glm_layer.FrozenFp8TEGroupedMLP,
        submodules=GroupedMLPSubmodules(linear_fc1=None, linear_fc2=None),
    )
    with torch.device("meta"):
        experts = experts_builder(
            2, cfg, pg_collection=pg_collection, name="decoder.layers.3.mlp.experts"
        )

    assert names == ["decoder.layers.3.mlp.experts.linear_fc1"]
    assert isinstance(
        experts.linear_fc1, glm_layer.FrozenFp8ColumnParallelGroupedLinear
    )
    assert isinstance(experts.linear_fc2, glm_layer.FrozenFp8RowParallelGroupedLinear)
    # Expert-TP from pg_collection: GLU fc1 (2 * 256) and fc2 input (256) split by 2.
    assert experts.linear_fc1.tp_group is expt_tp
    assert experts.linear_fc2.tp_group is expt_tp
    assert experts.linear_fc1.out_features == 256
    assert experts.linear_fc2.in_features == 128


def _glm53_spec_module() -> Any:
    pytest.importorskip("megatron.core")
    return pytest.importorskip("art.megatron.glm53.spec")


def test_glm53_spec_rewrites_megatron_core_0_20_1_partial_mlp_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    glm_spec = _glm53_spec_module()
    from functools import partial

    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine_spec_provider import (
        TESpecProvider,
    )
    from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec_for_backend
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import (
        TransformerLayer,
        TransformerLayerSubmodules,
    )

    from art.megatron.glm53.layer import FrozenFp8TEGroupedMLP

    backend = TESpecProvider()
    dense = get_mlp_module_spec_for_backend(backend)
    moe = get_mlp_module_spec_for_backend(backend, num_experts=4, moe_grouped_gemm=True)
    # The mcore 0.20.1 builder shapes: partials, not ModuleSpecs.
    assert isinstance(dense, partial) and glm_spec._builds_subclass_of(dense, MLP)
    assert isinstance(moe, partial) and moe.func is MoELayer
    upstream_fc1 = dense.keywords["submodules"].linear_fc1
    upstream_experts = moe.keywords["submodules"].experts
    assert isinstance(upstream_experts, partial)
    assert upstream_experts.func is TEGroupedMLP

    def upstream_block_spec(config: Any, **_: Any) -> Any:
        return TransformerBlockSubmodules(
            layer_specs=[
                ModuleSpec(
                    module=TransformerLayer,
                    submodules=TransformerLayerSubmodules(mlp=builder),
                )
                for builder in (dense, dense, moe, moe)
            ],
            layer_norm=None,
        )

    monkeypatch.setattr(glm_spec, "get_gpt_decoder_block_spec", upstream_block_spec)
    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_rank", lambda *a, **k: 0
    )
    config: Any = TransformerConfig(num_layers=4, hidden_size=16, num_attention_heads=1)
    config.glm53_fp8_experts = True
    block_spec = glm_spec.get_glm53_decoder_block_spec(config)

    dense_fc1 = backend.column_parallel_linear()
    assert dense_fc1 is not upstream_fc1
    for layer_spec in block_spec.layer_specs[:2]:
        mlp = layer_spec.submodules.mlp
        assert isinstance(mlp, partial) and mlp.func == dense.func
        # Unfused fc1 so mHC runs before pre_mlp_layernorm; fc2 untouched.
        assert mlp.keywords["submodules"].linear_fc1 is dense_fc1
        assert (
            mlp.keywords["submodules"].linear_fc2
            is dense.keywords["submodules"].linear_fc2
        )
    for layer_spec in block_spec.layer_specs[2:]:
        mlp = layer_spec.submodules.mlp
        assert isinstance(mlp, partial) and mlp.func is MoELayer
        experts = mlp.keywords["submodules"].experts
        assert isinstance(experts, partial) and experts.func is FrozenFp8TEGroupedMLP
        assert experts.keywords == upstream_experts.keywords
        shared = mlp.keywords["submodules"].shared_experts
        upstream_shared = moe.keywords["submodules"].shared_experts
        assert shared.func is upstream_shared.func
        assert shared.keywords == upstream_shared.keywords
    # The upstream builders shared across layers are never edited in place.
    assert dense.keywords["submodules"].linear_fc1 is upstream_fc1
    assert moe.keywords["submodules"].experts is upstream_experts

    # Legacy ModuleSpec builders are still rewritten.
    legacy = glm_spec._replace_builder_submodules(
        ModuleSpec(module=MLP, submodules=dense.keywords["submodules"]),
        linear_fc1=dense_fc1,
    )
    assert legacy.module is MLP and legacy.submodules.linear_fc1 is dense_fc1


def test_glm53_spec_raises_on_unrecognized_mlp_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    glm_spec = _glm53_spec_module()
    from functools import partial

    from megatron.core import parallel_state
    from megatron.core.transformer.mlp import MLPSubmodules
    from megatron.core.transformer.moe.experts import SequentialMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.transformer_layer import (
        TransformerLayer,
        TransformerLayerSubmodules,
    )

    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_rank", lambda *a, **k: 0
    )

    def build(mlp: Any, *, fp8_experts: bool) -> Any:
        monkeypatch.setattr(
            glm_spec,
            "get_gpt_decoder_block_spec",
            lambda config, **_: TransformerBlockSubmodules(
                layer_specs=[
                    ModuleSpec(
                        module=TransformerLayer,
                        submodules=TransformerLayerSubmodules(mlp=mlp),
                    )
                ],
                layer_norm=None,
            ),
        )
        config: Any = TransformerConfig(
            num_layers=1, hidden_size=16, num_attention_heads=1
        )
        config.glm53_fp8_experts = fp8_experts
        return glm_spec.get_glm53_decoder_block_spec(config)

    # No silent skip: an MLP builder that is neither dense nor MoE raises.
    with pytest.raises(ValueError, match="Unrecognized GLM-5.3 MLP builder at layer 0"):
        build(partial(torch.nn.Identity), fp8_experts=False)
    with pytest.raises(ValueError, match="Unrecognized GLM-5.3 MLP builder"):
        build(ModuleSpec(module=torch.nn.Identity), fp8_experts=False)
    # FP8 frozen experts need TEGroupedMLP experts.
    sequential_moe = partial(
        MoELayer,
        submodules=MoESubmodules(
            experts=partial(
                SequentialMLP,
                submodules=MLPSubmodules(linear_fc1=None, linear_fc2=None),
            )
        ),
    )
    with pytest.raises(ValueError, match="require TEGroupedMLP experts at layer 0"):
        build(sequential_moe, fp8_experts=True)
    # Without FP8 experts, the stock MoE builder is kept as-is.
    (layer_spec,) = build(sequential_moe, fp8_experts=False).layer_specs
    assert layer_spec.submodules.mlp.func is MoELayer


def test_glm53_spec_accepts_real_megatron_core_decoder_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end on the real `get_gpt_decoder_block_spec`: dense layers 0..1, MoE 2..3."""
    glm_spec = _glm53_spec_module()
    from functools import partial

    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine_spec_provider import (
        TESpecProvider,
    )
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.transformer_config import TransformerConfig

    from art.megatron.glm53.layer import FrozenFp8TEGroupedMLP, Glm53TransformerLayer

    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_rank", lambda *a, **k: 0
    )
    config: Any = TransformerConfig(
        num_layers=4,
        hidden_size=16,
        num_attention_heads=1,
        ffn_hidden_size=32,
        num_moe_experts=4,
        moe_ffn_hidden_size=8,
        moe_layer_freq=[0, 0, 1, 1],
        moe_grouped_gemm=True,
        add_bias_linear=False,
    )
    config.glm53_fp8_experts = True
    block_spec = glm_spec.get_glm53_decoder_block_spec(config)

    dense_fc1 = TESpecProvider().column_parallel_linear()
    assert [spec.module for spec in block_spec.layer_specs] == [
        Glm53TransformerLayer
    ] * 4
    for layer_spec in block_spec.layer_specs[:2]:
        mlp = layer_spec.submodules.mlp
        assert isinstance(mlp, partial)
        assert mlp.keywords["submodules"].linear_fc1 is dense_fc1
    for layer_spec in block_spec.layer_specs[2:]:
        mlp = layer_spec.submodules.mlp
        assert isinstance(mlp, partial) and mlp.func is MoELayer
        assert mlp.keywords["submodules"].experts.func is FrozenFp8TEGroupedMLP


def test_release_transient_moe_dispatcher_state() -> None:
    pytest.importorskip("megatron.core")
    from types import SimpleNamespace

    from art.megatron.glm53.layer import _release_transient_moe_dispatcher_state

    comm = SimpleNamespace(
        token_probs=torch.ones(4),
        dispatched_probs=torch.ones(4),
        routing_map=torch.ones(4, dtype=torch.bool),
        tokens_per_expert=torch.ones(2, dtype=torch.int64),
        untouched="keep",
    )
    mlp = SimpleNamespace(token_dispatcher=SimpleNamespace(_comm_manager=comm))
    _release_transient_moe_dispatcher_state(mlp)
    assert comm.token_probs is None
    assert comm.dispatched_probs is None
    assert comm.routing_map is None
    assert comm.tokens_per_expert is None
    assert comm.untouched == "keep"
    # No-op on dense MLPs without token_dispatcher
    _release_transient_moe_dispatcher_state(SimpleNamespace())


def test_tilelang_nope_mla_empty_cp_shard_short_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty query shards (`q.shape[1] == 0` under CP or `q.shape[0] == 0`) must return
    empty output/LSE and zero grads without launching a zero-grid TileLang CUDA kernel."""
    import importlib
    import sys
    from types import ModuleType

    # Stub tilelang so this regression runs unconditionally on CPU CI without CUDA/TileLang.
    fake_tl = ModuleType("tilelang")
    fake_tl_lang = ModuleType("tilelang.language")
    fake_tl_contrib = ModuleType("tilelang.contrib")
    fake_tl_nvcc = ModuleType("tilelang.contrib.nvcc")
    fake_tl_nvcc.compile_cuda = lambda *a, **kw: None  # type: ignore[attr-defined]
    for name, mod in (
        ("tilelang", fake_tl),
        ("tilelang.language", fake_tl_lang),
        ("tilelang.contrib", fake_tl_contrib),
        ("tilelang.contrib.nvcc", fake_tl_nvcc),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(
        sys.modules, "art.megatron.glm53.tilelang_nope_mla", raising=False
    )

    tl_mla = importlib.import_module("art.megatron.glm53.tilelang_nope_mla")
    monkeypatch.setattr(
        tl_mla,
        "_get_kernels",
        lambda _dev: (_ for _ in ()).throw(
            AssertionError("must not invoke TileLang kernel on empty query shard")
        ),
    )

    for b, sq in ((1, 0), (0, 4)):
        q = torch.empty((b, sq, 64, 512), dtype=torch.bfloat16, requires_grad=True)
        kv = torch.randn((b, 64, 512), dtype=torch.bfloat16, requires_grad=True)
        indices = torch.zeros((b, sq, 64), dtype=torch.int32)

        out, lse = tl_mla.forward(q, kv, indices, scale=1.0)
        assert out.shape == (b, sq, 64, 512) and out.dtype is torch.bfloat16
        assert lse.shape == (b, sq, 64) and lse.dtype is torch.float32

        out_ag = tl_mla.nope_sparse_mla(q, kv, indices, scale=1.0)
        assert out_ag.shape == (b, sq, 64, 512)
        out_ag.sum().backward()
        assert q.grad is not None and q.grad.shape == q.shape
        assert kv.grad is not None and kv.grad.shape == kv.shape
        assert torch.count_nonzero(kv.grad) == 0


def test_glm53_mhc_offload_layer_selection_and_env_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from art.megatron.glm53.offload import (
        DEFAULT_GLM53_MHC_OFFLOAD_LAYERS,
        DEFAULT_GLM53_MHC_OFFLOAD_LAYERS_COMPACT_HBM,
        GLM53_MHC_OFFLOAD_LAYERS_ENV,
        parse_glm53_mhc_offload_layers,
        select_mhc_offload_layer_indices,
    )

    monkeypatch.delenv(GLM53_MHC_OFFLOAD_LAYERS_ENV, raising=False)
    assert (
        parse_glm53_mhc_offload_layers(
            45, is_cuda=True, gpu_total_bytes=288 * (1024**3)
        )
        == DEFAULT_GLM53_MHC_OFFLOAD_LAYERS
    )
    assert (
        parse_glm53_mhc_offload_layers(
            45, is_cuda=True, gpu_total_bytes=141 * (1024**3)
        )
        == DEFAULT_GLM53_MHC_OFFLOAD_LAYERS_COMPACT_HBM
    )
    assert parse_glm53_mhc_offload_layers(45, is_cuda=False) == 0
    assert parse_glm53_mhc_offload_layers(4, is_cuda=True) == 0
    assert parse_glm53_mhc_offload_layers(1, is_cuda=True) == 0

    for off_val in ("0", "false", "no", "off", "none"):
        assert parse_glm53_mhc_offload_layers(45, raw=off_val, is_cuda=True) == 0

    assert parse_glm53_mhc_offload_layers(45, raw="16", is_cuda=False) == 16
    assert parse_glm53_mhc_offload_layers(45, raw="22", is_cuda=True) == 22
    assert parse_glm53_mhc_offload_layers(45, raw="999", is_cuda=True) == 44

    with pytest.raises(ValueError, match=GLM53_MHC_OFFLOAD_LAYERS_ENV):
        parse_glm53_mhc_offload_layers(45, raw="-1", is_cuda=True)
    with pytest.raises(ValueError, match=GLM53_MHC_OFFLOAD_LAYERS_ENV):
        parse_glm53_mhc_offload_layers(45, raw="bogus", is_cuda=True)

    # Prefix-optimal (1..K): layer 0 is never selected; final layer stays GPU-resident when K < N-1.
    assert select_mhc_offload_layer_indices(45, 0) == frozenset()
    sel16 = select_mhc_offload_layer_indices(45, 16)
    assert sel16 == frozenset(range(1, 17))
    assert 0 not in sel16 and 44 not in sel16

    sel22 = select_mhc_offload_layer_indices(45, 22)
    assert sel22 == frozenset(range(1, 23))
    assert 0 not in sel22 and 44 not in sel22

    sel_all = select_mhc_offload_layer_indices(45, 44)
    assert sel_all == frozenset(range(1, 45))


def _fake_upstream_checkpointed_forward(
    block: torch.nn.Module, *, hidden_states: torch.Tensor, **_: object
) -> torch.Tensor:
    """Per-layer full recompute, standing in for mcore 0.20.1 `checkpointed_forward`."""
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    for layer in block.layers:
        hidden_states = torch_checkpoint(layer, hidden_states, use_reentrant=True)
    return hidden_states


def test_glm53_mhc_offload_checkpoint_bitwise_exact_and_prefetch_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    pytest.importorskip("megatron.core")
    from megatron.core.transformer import transformer_block

    from art.megatron.glm53.mhc import Glm5NextFinalNorm, Glm5NextHyperConnection
    from art.megatron.glm53.offload import (
        GLM53_MHC_OFFLOAD_LAYERS_ENV,
        install_glm53_mhc_offload,
    )

    class _FakeGlm53Layer(torch.nn.Module):
        def __init__(self, hidden: int, hc_mult: int, layer_number: int) -> None:
            super().__init__()
            self.hc_mult = hc_mult
            self.layer_number = layer_number
            self.hc = Glm5NextHyperConnection(
                hidden_size=hidden, hc_mult=hc_mult, hc_sinkhorn_iters=4
            )
            self.proj = torch.nn.Linear(hidden, hidden, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            controller = getattr(self, "_mhc_offload_controller", None)
            if controller is not None and hidden_states.ndim == 4:
                local_idx = getattr(
                    self, "_mhc_offload_local_idx", self.layer_number - 1
                )
                controller.on_layer_enter(int(local_idx), hidden_states)
            if hidden_states.ndim == 3:
                hidden_states = Glm5NextHyperConnection.expand(
                    hidden_states, self.hc_mult
                )
            post, comb, layer_in = self.hc.pre(hidden_states)
            sub_out = self.proj(layer_in)
            return Glm5NextHyperConnection.post(sub_out, hidden_states, post, comb)

    class _FakeDecoder(torch.nn.Module):
        def __init__(self, num_layers: int, hidden: int, hc_mult: int) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [_FakeGlm53Layer(hidden, hc_mult, i + 1) for i in range(num_layers)]
            )
            self.final_norm = Glm5NextFinalNorm(hidden)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled():
                # mcore 0.20.1 TransformerBlock.forward resolves the module global at
                # call time: `checkpointed_forward(self, hidden_states=..., ...)`.
                hidden_states = transformer_block.checkpointed_forward(
                    self, hidden_states=hidden_states
                )
            else:
                for layer in self.layers:
                    hidden_states = layer(hidden_states)
            return self.final_norm(hidden_states)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = _FakeDecoder(num_layers=6, hidden=32, hc_mult=4)

    torch.manual_seed(1234)
    model_ref = _FakeModel().to(torch.bfloat16)
    for mod in model_ref.modules():
        if isinstance(mod, Glm5NextHyperConnection):
            mod.fn.data = mod.fn.data.float()
            mod.base.data = mod.base.data.float()
            mod.scale.data = mod.scale.data.float()

    model_off = _FakeModel().to(torch.bfloat16)
    for mod in model_off.modules():
        if isinstance(mod, Glm5NextHyperConnection):
            mod.fn.data = mod.fn.data.float()
            mod.base.data = mod.base.data.float()
            mod.scale.data = mod.scale.data.float()
    model_off.load_state_dict(model_ref.state_dict())

    monkeypatch.setattr(
        transformer_block,
        "checkpointed_forward",
        _fake_upstream_checkpointed_forward,
    )
    controllers = install_glm53_mhc_offload([model_off])
    assert len(controllers) == 1
    ctrl = controllers[0]
    # Idempotent install returns the same controller.
    assert install_glm53_mhc_offload([model_off]) == [ctrl]

    x_base = torch.randn(12, 1, 32, dtype=torch.bfloat16)
    target_w = torch.randn(12, 1, 32, dtype=torch.bfloat16)

    # 1. Reference (offload disabled)
    monkeypatch.setenv(GLM53_MHC_OFFLOAD_LAYERS_ENV, "0")
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = model_ref.decoder(x_ref)
    loss_ref = (y_ref * target_w).sum()
    loss_ref.backward()

    # 2. Offloaded (3 of 5 four-stream layers offloaded -> layers {1, 2, 3} or {1, 2, 4})
    monkeypatch.setenv(GLM53_MHC_OFFLOAD_LAYERS_ENV, "3")
    x_off = x_base.clone().requires_grad_(True)
    y_off = model_off.decoder(x_off)
    loss_off = (y_off * target_w).sum()
    loss_off.backward()

    # Bitwise-exact forward & backward match (0.000000 diff)!
    assert torch.equal(y_off, y_ref)
    assert torch.equal(loss_off, loss_ref)
    assert x_off.grad is not None and x_ref.grad is not None
    assert torch.equal(x_off.grad, x_ref.grad)
    for (name, p_ref), (_, p_off) in zip(
        model_ref.named_parameters(), model_off.named_parameters(), strict=True
    ):
        assert p_off.grad is not None and p_ref.grad is not None
        assert torch.equal(p_off.grad, p_ref.grad), f"Grad mismatch on {name}"

    assert ctrl.stats.last_offloaded_layers == 3
    assert ctrl.stats.total_packs == 3
    assert ctrl.stats.total_unpacks == 3
    assert ctrl.stats.prefetch_hits == 3
    assert ctrl.stats.prefetch_misses == 0
    assert ctrl.pool.free_count == 3

    # 3. Second step reuses the exact same 3 pool slots with zero growth.
    model_off.zero_grad()
    x_off2 = x_base.clone().requires_grad_(True)
    y_off2 = model_off.decoder(x_off2)
    (y_off2 * target_w).sum().backward()
    assert torch.equal(y_off2, y_ref)
    assert ctrl.stats.total_packs == 6
    assert ctrl.stats.total_unpacks == 6
    assert ctrl.stats.prefetch_hits == 6
    assert ctrl.pool.free_count == 3

    # 4. Forward-only (no_grad) performs zero packs.
    with torch.no_grad():
        y_ng = model_off.decoder(x_base.clone())
    assert torch.equal(y_ng, y_ref.detach())
    assert ctrl.stats.total_packs == 6

    # 5. Aborted forward (output dropped without backward) releases slots cleanly on GC.
    x_abort = x_base.clone().requires_grad_(True)
    y_abort = model_off.decoder(x_abort)
    assert ctrl.pool.free_count == 0
    del y_abort, x_abort
    gc.collect()
    assert ctrl.pool.free_count == 3


def test_glm53_mhc_offload_wraps_module_level_checkpointed_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """megatron-core 0.20.1 removed `TransformerBlock._checkpointed_forward`; the offload
    must hook `transformer_block.checkpointed_forward` and fail loudly, never silently."""
    pytest.importorskip("megatron.core")
    from megatron.core.transformer import transformer_block

    from art.megatron.glm53 import offload

    assert not hasattr(transformer_block.TransformerBlock, "_checkpointed_forward")
    sessions: list[Any] = []

    def upstream(block: Any, *, hidden_states: torch.Tensor, **_: Any) -> torch.Tensor:
        sessions.append(offload._ACTIVE_FORWARD_SESSION.get())
        return hidden_states

    monkeypatch.setattr(transformer_block, "checkpointed_forward", upstream)
    monkeypatch.setenv(offload.GLM53_MHC_OFFLOAD_LAYERS_ENV, "1")

    def real_decoder(num_layers: int) -> Any:
        # A real TransformerBlock instance, without building TE layers.
        block = transformer_block.TransformerBlock.__new__(
            transformer_block.TransformerBlock
        )
        torch.nn.Module.__init__(block)
        block.layers = torch.nn.ModuleList(
            torch.nn.Identity() for _ in range(num_layers)
        )
        return block

    decoder = real_decoder(3)
    chunk = SimpleNamespace(module=SimpleNamespace(decoder=decoder))
    (controller,) = offload.install_glm53_mhc_offload([chunk])
    dispatch = transformer_block.checkpointed_forward
    assert getattr(dispatch, "__wrapped__", None) is upstream
    assert "_checkpointed_forward" not in vars(decoder)
    assert [layer._mhc_offload_local_idx for layer in decoder.layers] == [0, 1, 2]
    # Idempotent: same controller, no second wrapper.
    assert offload.install_glm53_mhc_offload([chunk]) == [controller]
    assert transformer_block.checkpointed_forward is dispatch

    x = torch.zeros(2, 1, 4, requires_grad=True)
    other = real_decoder(2)  # e.g. a non-GLM decoder: untouched by the dispatch
    transformer_block.checkpointed_forward(other, hidden_states=x)
    transformer_block.checkpointed_forward(decoder, hidden_states=x)
    assert sessions[0] is None
    assert sessions[1] is not None and sessions[1].controller is controller
    assert controller.stats.steps == 1

    # Another patch layered on top makes a re-install wrap again; the re-entrancy
    # guard keeps exactly one offload scope per checkpointed forward.
    transformer_block.checkpointed_forward = lambda block, *a, **k: dispatch(
        block, *a, **k
    )
    assert offload.install_glm53_mhc_offload([chunk]) == [controller]
    assert transformer_block.checkpointed_forward is not dispatch
    sessions.clear()
    transformer_block.checkpointed_forward(decoder, hidden_states=x)
    assert len(sessions) == 1 and sessions[0].controller is controller
    assert controller.stats.steps == 2

    with pytest.raises(RuntimeError, match="no decoder"):
        offload.install_glm53_mhc_offload([SimpleNamespace(module=SimpleNamespace())])
    monkeypatch.delattr(transformer_block, "checkpointed_forward")
    with pytest.raises(RuntimeError, match="checkpointed_forward"):
        offload.install_glm53_mhc_offload([SimpleNamespace(decoder=real_decoder(2))])


def test_glm53_chunked_mhc_pre_and_kda_rms_norm_gated_parity() -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.glm53.kda_cp import (
        _kda_rms_norm_gated_eager,
        _KdaRmsNormGatedChunked,
    )
    from art.megatron.glm53.layer import _mhc_pre_eager, _MhcPreChunked

    torch.manual_seed(7)
    # 1. Chunked _mhc_pre vs eager (non-multiple token count 45, chunk 16, both frozen & trainable params)
    hs = torch.randn(45, 1, 4, 64, dtype=torch.bfloat16)
    fn = torch.randn(24, 256, dtype=torch.float32) * 0.02
    base = torch.randn(24, dtype=torch.float32) * 0.1
    scale = torch.ones(3, dtype=torch.float32)
    g_post = torch.randn(45, 1, 4, dtype=torch.float32)
    g_comb = torch.randn(45, 1, 4, 4, dtype=torch.float32)
    g_lin = torch.randn(45, 1, 64, dtype=torch.bfloat16)

    for train_params in (False, True):
        hs_e = hs.clone().requires_grad_(True)
        fn_e = fn.clone().requires_grad_(train_params)
        base_e = base.clone().requires_grad_(train_params)
        scale_e = scale.clone().requires_grad_(train_params)
        p_e, c_e, l_e = _mhc_pre_eager(
            hs_e,
            fn_e,
            base_e,
            scale_e,
            hc_mult=4,
            hidden_size=64,
            hc_rms_norm_eps=1e-5,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        )
        ((p_e * g_post).sum() + (c_e * g_comb).sum() + (l_e * g_lin).sum()).backward()

        hs_c = hs.clone().requires_grad_(True)
        fn_c = fn.clone().requires_grad_(train_params)
        base_c = base.clone().requires_grad_(train_params)
        scale_c = scale.clone().requires_grad_(train_params)
        p_c, c_c, l_c = _MhcPreChunked.apply(
            hs_c, fn_c, base_c, scale_c, 4, 64, 1e-5, 1e-6, 20, 16
        )
        ((p_c * g_post).sum() + (c_c * g_comb).sum() + (l_c * g_lin).sum()).backward()

        assert torch.allclose(p_c, p_e, atol=1e-6, rtol=1e-5)
        assert torch.allclose(c_c, c_e, atol=1e-6, rtol=1e-5)
        assert torch.equal(l_c, l_e)
        assert hs_c.grad is not None and hs_e.grad is not None
        assert torch.allclose(
            hs_c.grad.float(), hs_e.grad.float(), atol=1e-5, rtol=1e-4
        )
        if train_params:
            assert fn_c.grad is not None and fn_e.grad is not None
            assert base_c.grad is not None and base_e.grad is not None
            assert scale_c.grad is not None and scale_e.grad is not None
            assert torch.allclose(fn_c.grad, fn_e.grad, atol=1e-5, rtol=1e-4)
            assert torch.allclose(base_c.grad, base_e.grad, atol=1e-5, rtol=1e-4)
            assert torch.allclose(scale_c.grad, scale_e.grad, atol=1e-5, rtol=1e-4)

    # Empty shard (N=0) safety
    hs_0 = torch.empty(0, 1, 4, 64, dtype=torch.bfloat16, requires_grad=True)
    p_0, c_0, l_0 = _MhcPreChunked.apply(
        hs_0, fn, base, scale, 4, 64, 1e-5, 1e-6, 20, 16
    )
    assert (
        p_0.shape == (0, 1, 4) and c_0.shape == (0, 1, 4, 4) and l_0.shape == (0, 1, 64)
    )
    (l_0.sum() + p_0.sum() + c_0.sum()).backward()
    assert hs_0.grad is not None and hs_0.grad.shape == (0, 1, 4, 64)

    # 2. Chunked Glm53KdaRmsNormGated vs eager
    x = torch.randn(1, 45, 8, 32, dtype=torch.bfloat16)
    gate = torch.randn(1, 45, 8, 32, dtype=torch.bfloat16)
    w = torch.randn(32, dtype=torch.bfloat16)
    go = torch.randn(1, 45, 8, 32, dtype=torch.bfloat16)

    x_e, g_e, w_e = (
        x.clone().requires_grad_(True),
        gate.clone().requires_grad_(True),
        w.clone().requires_grad_(True),
    )
    out_e = _kda_rms_norm_gated_eager(x_e, g_e, w_e, 1e-5)
    (out_e * go).sum().backward()

    x_c, g_c, w_c = (
        x.clone().requires_grad_(True),
        gate.clone().requires_grad_(True),
        w.clone().requires_grad_(True),
    )
    out_c = _KdaRmsNormGatedChunked.apply(x_c, g_c, w_c, 1e-5, 16)
    (out_c * go).sum().backward()

    assert torch.equal(out_c, out_e)
    assert x_c.grad is not None and x_e.grad is not None
    assert g_c.grad is not None and g_e.grad is not None
    assert w_c.grad is not None and w_e.grad is not None
    assert torch.equal(x_c.grad, x_e.grad)
    assert torch.equal(g_c.grad, g_e.grad)
    assert torch.allclose(w_c.grad.float(), w_e.grad.float(), atol=1e-2, rtol=1e-2)


def _glm53_comb_groups_and_parents(
    depth: int,
    root_len: int,
    step_len: int,
    leaf_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    root_gid = next_gid
    next_gid += 1
    groups.extend([root_gid] * root_len)
    parents.extend([root_gid] * root_len)
    spine_gid = root_gid
    for _ in range(1, depth - 1):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * leaf_len)
        parents.extend([spine_gid] * leaf_len)
        next_spine = next_gid
        next_gid += 1
        groups.extend([next_spine] * step_len)
        parents.extend([spine_gid] * step_len)
        spine_gid = next_spine
    for extra in (0, 17):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * (leaf_len + extra))
        parents.extend([spine_gid] * (leaf_len + extra))
    return (
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def test_glm53_mla_prefix_tree_state_deep_comb_exact_offsets_and_linear_time() -> None:
    """Deep D=128 comb MLA kpool planning runs in O(S) and matches exact logical offsets."""
    import time

    pytest.importorskip("megatron.core")
    from art.megatron.glm53.mla_attention import build_glm53_prefix_tree_state

    group_ids, parent_ids = _glm53_comb_groups_and_parents(
        depth=128, root_len=16, step_len=16, leaf_len=12
    )
    t0 = time.perf_counter()
    state = build_glm53_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
        index_kpool=4,
        always_select_tail=True,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0, f"Deep comb MLA planning took {elapsed_s:.3f}s"

    row = state.rows[0]
    assert row.valid_tokens == int(group_ids.shape[1])
    # First turn root has logical positions 0..15; last spine node ends at 16 * 127 - 1 = 2031;
    # terminal leaves start at logical offset 16 * 127 = 2032.
    assert row.query_groups[0].q_end_ids[0].item() == 0
    assert row.query_groups[0].q_end_ids[-1].item() == 15
    last_group = row.query_groups[-1]
    assert last_group.q_end_ids[0].item() == 16 * 127
    assert last_group.q_end_ids[-1].item() == 16 * 127 + (12 + 17) - 1


@pytest.mark.parametrize(
    ("root_len", "step_len", "leaf_len"),
    [(64, 64, 32), (19, 19, 23)],
)
def test_glm53_kda_hld_depth_buckets_dispatch_snapshots_and_resolve_parents(
    monkeypatch: pytest.MonkeyPatch,
    root_len: int,
    step_len: int,
    leaf_len: int,
) -> None:
    """Glm53KdaSelfAttention._run_depth_buckets handles HLD snapshot buckets on CP=1."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("triton")
    from art.megatron.gdn.gdn_prefix_tree import (
        build_gdn_global_execution_decision,
        materialize_gdn_rank_execution_plan,
        parse_gdn_prefix_tree_segments,
    )
    from art.megatron.glm53 import kda_cp

    group_ids, parent_ids = _glm53_comb_groups_and_parents(
        depth=12, root_len=root_len, step_len=step_len, leaf_len=leaf_len
    )
    spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
    dec = build_gdn_global_execution_decision(spec, cp_size=1)
    assert dec.hld_plan is not None
    assert dec.depth_count == 2
    plan = materialize_gdn_rank_execution_plan(spec, dec, device="cpu", cp_rank=0)

    heads, dim, conv_k = 2, 4, 4
    qkv_dim = heads * dim
    seq_len = int(group_ids.shape[1])

    class _StubKda:
        local_num_heads = heads
        head_dim = dim
        local_qkv_dim = qkv_dim
        conv_kernel_size = conv_k
        gate_lower_bound = -5.0
        A_log = torch.zeros(heads)
        dt_bias = torch.zeros(heads)

        def __init__(self) -> None:
            self.snapshot_calls: list[tuple[int, bool]] = []
            self.plain_calls: list[bool] = []
            self.seen_parent_ids: list[tuple[int, ...]] = []

        def _zero_conv_state(
            self, ref: torch.Tensor, *, batch_size: int
        ) -> torch.Tensor:
            return ref.new_zeros((batch_size, 3 * qkv_dim, conv_k - 1))

        def _zero_recurrent_state(
            self, ref: torch.Tensor, *, batch_size: int
        ) -> torch.Tensor:
            return ref.new_zeros((batch_size, heads, dim, dim), dtype=torch.float32)

        def _run_kda_bucket_with_snapshots(
            self,
            bucket: Any,
            qkv_flat: torch.Tensor,
            g_raw_flat: torch.Tensor,
            beta_flat: torch.Tensor,
            parent_states: tuple[torch.Tensor, torch.Tensor],
            *,
            group: Any | None,
            recurrent_cp: bool,
            output_final_state: bool,
            recompute_local_initial_cache: Any = None,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
        ]:
            del (
                g_raw_flat,
                beta_flat,
                group,
                recurrent_cp,
                recompute_local_initial_cache,
            )
            snap = bucket.snapshot_plan
            assert snap is not None
            self.snapshot_calls.append((snap.snapshot_count, output_final_state))
            conv_init, rec_init = parent_states
            conv_snaps = kda_cp._extract_conv_snapshots(
                qkv_flat,
                snap.conv_snapshot_token_ends,
                tail_width=int(conv_init.shape[-1]),
            )
            rec_snaps = rec_init.new_ones(
                (snap.snapshot_count, heads, dim, dim), dtype=torch.float32
            )
            out = qkv_flat[:, :qkv_dim].reshape(-1, heads, dim) + 1.0
            conv_final = conv_init if output_final_state else None
            rec_final = rec_init if output_final_state else None
            return out, conv_final, rec_final, conv_snaps, rec_snaps

        def _run_kda_bucket(
            self,
            bucket: Any,
            qkv_flat: torch.Tensor,
            g_raw_flat: torch.Tensor,
            beta_flat: torch.Tensor,
            parent_states: tuple[torch.Tensor, torch.Tensor],
            *,
            group: Any | None,
            recurrent_cp: bool,
            output_final_state: bool,
            recompute_local_initial_cache: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            del (
                g_raw_flat,
                beta_flat,
                group,
                recurrent_cp,
                recompute_local_initial_cache,
            )
            self.plain_calls.append(output_final_state)
            if bucket.parent_indices_cpu is not None:
                self.seen_parent_ids.append(
                    tuple(int(x) for x in bucket.parent_indices_cpu.tolist())
                )
            conv_init, rec_init = parent_states
            # Verify every non-root child received non-zero snapshot recurrent state
            assert float(rec_init.abs().sum().item()) > 0.0
            out = qkv_flat[:, :qkv_dim].reshape(-1, heads, dim) + 2.0
            conv_final = conv_init if output_final_state else None
            rec_final = rec_init if output_final_state else None
            return out, conv_final, rec_final

    def _cpu_scatter(
        output: torch.Tensor,
        bucket_output: torch.Tensor,
        row_indices: torch.Tensor,
        position_indices: torch.Tensor,
        output_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = output.clone()
        src = bucket_output.squeeze(0)
        for i in range(int(row_indices.numel())):
            if bool(output_mask[i].item()):
                out[int(row_indices[i].item()), int(position_indices[i].item())] = src[
                    i
                ]
        return out

    monkeypatch.setattr(kda_cp, "scatter_bucket_output_compact", _cpu_scatter)

    stub = _StubKda()
    qkv = torch.zeros(1, seq_len, 3 * qkv_dim, requires_grad=True)
    g_raw = torch.zeros(1, seq_len, heads, dim, requires_grad=True)
    beta = torch.zeros(1, seq_len, heads, requires_grad=True)
    rec_out, dep = kda_cp.Glm53KdaSelfAttention._run_depth_buckets(
        cast(Any, stub),
        qkv,
        g_raw,
        beta,
        plan,
        group=None,
        cp_dependency=None,
    )
    assert dep is not None
    assert len(stub.snapshot_calls) == 1
    assert stub.snapshot_calls[0][0] > 0
    assert stub.snapshot_calls[0][1] is False
    assert len(stub.plain_calls) == 1
    assert stub.plain_calls[0] is False
    assert rec_out.shape == (1, seq_len, heads, dim)
    # Every real token was written by either Epoch 0 (+1) or Epoch 1 (+2)
    assert bool((rec_out.abs() > 0.5).all().item())
    rec_out.sum().backward()
    assert qkv.grad is not None


def test_fla_hld_kernels_reject_both_g_and_gk() -> None:
    pytest.importorskip("triton")
    from art.megatron.gdn.fla_hld_kernels import (
        chunk_gated_delta_rule_bwd_dhu_with_snapshots,
        chunk_gated_delta_rule_fwd_h_with_snapshots,
        pre_process_bwd_summary_with_snapshots,
    )

    q = torch.zeros(1, 64, 2, 64)
    g = torch.zeros(1, 64, 2)
    gk = torch.zeros(1, 64, 2, 64)
    snaps = torch.zeros(1, 2, 64, 64)

    with pytest.raises(ValueError, match="not both"):
        chunk_gated_delta_rule_fwd_h_with_snapshots(k=q, w=q, u=q, g=g, gk=gk)
    with pytest.raises(ValueError, match="not both"):
        chunk_gated_delta_rule_bwd_dhu_with_snapshots(
            q=q, k=q, w=q, do=q, dv=q, g=g, gk=gk, scale=0.125
        )
    with pytest.raises(ValueError, match="not both"):
        pre_process_bwd_summary_with_snapshots(
            q=q,
            k=q,
            w=q,
            g=g,
            gk=gk,
            do=q,
            dv=q,
            d_snapshots=snaps,
            snapshot_slot_by_chunk=None,
            final_snapshot_slot_by_seq=None,
            cu_seqlens=None,
            scale=0.125,
        )


def test_glm53_kda_recompute_local_initial_cache_capture_and_pop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP KDA buckets capture `local_initial` under no_grad and pop it on recompute."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("triton")
    from types import SimpleNamespace

    from art.megatron.glm53 import kda_cp

    heads, dim = 2, 4
    qkv_dim = heads * dim
    seq_len = 8

    bucket = SimpleNamespace(
        segment_count=1,
        length=seq_len,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
        cu_seqlens_cpu=torch.tensor([0, seq_len], dtype=torch.int32),
        lengths_by_rank_cpu=torch.tensor([[seq_len], [seq_len]], dtype=torch.int32),
        snapshot_plan=SimpleNamespace(
            conv_snapshot_token_ends=torch.tensor([3], dtype=torch.int64),
            snapshot_slot_by_chunk=torch.tensor([0], dtype=torch.int32),
            final_snapshot_slot_by_seq=None,
            snapshot_count=1,
        ),
    )

    class _StubKda:
        local_qkv_dim = qkv_dim
        local_num_heads = heads
        head_dim = dim
        gate_lower_bound = -5.0
        A_log = torch.zeros(heads)
        dt_bias = torch.zeros(heads)

        def _conv_weight_flat(self, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(3 * qkv_dim, 4, dtype=dtype)

    monkeypatch.setattr(
        kda_cp,
        "_chain_conv_initial_and_final",
        lambda qkv, cu, lbr, conv_init, group, output_final_state: (
            conv_init,
            conv_init if output_final_state else None,
            None,
        ),
    )
    monkeypatch.setattr(
        kda_cp,
        "packed_varlen_causal_conv",
        lambda qkv, cu, conv_init, w, bias, activation, output_final_state: (
            qkv,
            conv_init if output_final_state else None,
        ),
    )

    recorded: list[tuple[str, torch.Tensor | None, bool]] = []
    cached_value = torch.full((1, heads, dim, dim), 7.5, dtype=torch.float32)

    def _fake_cp(
        q: torch.Tensor,
        *args: Any,
        precomputed_local_initial: torch.Tensor | None = None,
        capture_local_initial: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del args, kwargs
        recorded.append(
            ("plain", precomputed_local_initial, capture_local_initial is not None)
        )
        if capture_local_initial is not None:
            capture_local_initial.append(cached_value.clone())
        return q, None

    def _fake_cp_snaps(
        q: torch.Tensor,
        *args: Any,
        precomputed_local_initial: torch.Tensor | None = None,
        capture_local_initial: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        del args, kwargs
        recorded.append(
            ("snaps", precomputed_local_initial, capture_local_initial is not None)
        )
        if capture_local_initial is not None:
            capture_local_initial.append(cached_value.clone())
        return q, None, torch.zeros((1, heads, dim, dim), dtype=torch.float32)

    monkeypatch.setattr(kda_cp, "chunk_kda_native_cp", _fake_cp)
    monkeypatch.setattr(kda_cp, "chunk_kda_native_cp_with_snapshots", _fake_cp_snaps)

    stub = _StubKda()
    qkv = torch.zeros(seq_len, 3 * qkv_dim)
    g_raw = torch.zeros(seq_len, heads, dim)
    beta = torch.zeros(seq_len, heads)
    parent = (
        torch.zeros(1, 3 * qkv_dim, 3),
        torch.zeros(1, heads, dim, dim),
    )

    # Plain CP bucket: capture during no_grad, pop during enable_grad recompute
    cache: dict[tuple[int, int], torch.Tensor] = {}
    with torch.no_grad():
        kda_cp.Glm53KdaSelfAttention._run_kda_bucket(
            cast(Any, stub),
            cast(Any, bucket),
            qkv,
            g_raw,
            beta,
            parent,
            group=None,
            recurrent_cp=True,
            output_final_state=False,
            recompute_local_initial_cache=cache,
        )
    assert (id(stub), id(bucket)) in cache
    with torch.enable_grad():
        kda_cp.Glm53KdaSelfAttention._run_kda_bucket(
            cast(Any, stub),
            cast(Any, bucket),
            qkv,
            g_raw,
            beta,
            parent,
            group=None,
            recurrent_cp=True,
            output_final_state=False,
            recompute_local_initial_cache=cache,
        )
    assert cache == {}

    # HLD snapshot CP bucket: capture during no_grad, pop during enable_grad recompute
    with torch.no_grad():
        kda_cp.Glm53KdaSelfAttention._run_kda_bucket_with_snapshots(
            cast(Any, stub),
            cast(Any, bucket),
            qkv,
            g_raw,
            beta,
            parent,
            group=None,
            recurrent_cp=True,
            output_final_state=False,
            recompute_local_initial_cache=cache,
        )
    assert (id(stub), id(bucket)) in cache
    with torch.enable_grad():
        kda_cp.Glm53KdaSelfAttention._run_kda_bucket_with_snapshots(
            cast(Any, stub),
            cast(Any, bucket),
            qkv,
            g_raw,
            beta,
            parent,
            group=None,
            recurrent_cp=True,
            output_final_state=False,
            recompute_local_initial_cache=cache,
        )
    assert cache == {}

    assert [tag for tag, _, _ in recorded] == ["plain", "plain", "snaps", "snaps"]
    assert recorded[0][1] is None and recorded[0][2] is True
    assert recorded[1][1] is not None and torch.equal(recorded[1][1], cached_value)
    assert recorded[1][2] is False
    assert recorded[2][1] is None and recorded[2][2] is True
    assert recorded[3][1] is not None and torch.equal(recorded[3][1], cached_value)
    assert recorded[3][2] is False


def test_glm53_kda_and_mla_refuse_missing_attention_bias_under_cp_or_prefix_tree() -> (
    None
):
    """Fail loudly if attention_bias is stripped under CP > 1 or prefix-tree mode."""
    pytest.importorskip("megatron.core")
    from art.megatron.glm53 import kda_cp, mla_attention

    hidden = torch.zeros(4, 1, 8)
    kda_cp2 = SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=2),
        layer_number=1,
    )
    with pytest.raises(RuntimeError, match="gdn_execution_plan"):
        kda_cp.Glm53KdaSelfAttention.forward(
            cast(Any, kda_cp2), hidden, attention_bias=None
        )
    with pytest.raises(RuntimeError, match="CP=1 gdn_execution_plan"):
        kda_cp.Glm53KdaSelfAttention.forward(
            cast(Any, kda_cp2),
            hidden,
            attention_bias=SimpleNamespace(
                gdn_execution_plan=SimpleNamespace(cp_size=1)
            ),
        )

    kda_cp1 = SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=1),
        layer_number=1,
    )
    with pytest.raises(RuntimeError, match="prefix-tree attention_bias"):
        kda_cp.Glm53KdaSelfAttention.forward(
            cast(Any, kda_cp1),
            hidden,
            attention_bias=SimpleNamespace(group_ids=torch.zeros(1, 4)),
        )

    mla_cp2 = SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=2),
        layer_number=4,
    )
    with pytest.raises(RuntimeError, match="Glm53PrefixTreeState"):
        mla_attention.Glm53SelfAttention.forward(
            cast(Any, mla_cp2), hidden, attention_bias=None
        )
    cp1_state = mla_attention.build_glm53_prefix_tree_state(
        group_ids=torch.zeros(1, 4, dtype=torch.int64),
        parent_ids=torch.full((1, 4), -1, dtype=torch.int64),
        device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="CP=1 Glm53PrefixTreeState"):
        mla_attention.Glm53SelfAttention.forward(
            cast(Any, mla_cp2),
            hidden,
            attention_bias=SimpleNamespace(model_state={"glm53": cp1_state}),
        )

    mla_cp1 = SimpleNamespace(
        config=SimpleNamespace(context_parallel_size=1),
        layer_number=4,
    )
    with pytest.raises(RuntimeError, match="prefix-tree attention_bias"):
        mla_attention.Glm53SelfAttention.forward(
            cast(Any, mla_cp1),
            hidden,
            attention_bias=SimpleNamespace(group_ids=torch.zeros(1, 4)),
        )


def test_glm53_kda_beta_stays_fp32_like_vllm_flashkda() -> None:
    """vLLM sigmoids the BF16 beta logits in FP32 and never rounds beta to BF16."""
    pytest.importorskip("megatron.core")
    from art.megatron.glm53 import kda_cp

    heads, head_dim, seq, hidden = 2, 4, 3, 8
    torch.manual_seed(0)
    b_logits = torch.randn(seq, 1, heads).to(torch.bfloat16)

    def proj(width: int) -> Any:
        return lambda x: (
            torch.zeros(x.shape[0], x.shape[1], width, dtype=x.dtype),
            None,
        )

    fake = SimpleNamespace(
        q_proj=proj(heads * head_dim),
        k_proj=proj(heads * head_dim),
        v_proj=proj(heads * head_dim),
        b_proj=lambda x: (b_logits, None),
        f_a_proj=proj(head_dim),
        f_b_proj=proj(heads * head_dim),
        g_a_proj=proj(head_dim),
        g_b_proj=proj(heads * head_dim),
        q_lora=None,
        k_lora=None,
        v_lora=None,
        b_lora=None,
        f_a_lora=None,
        f_b_lora=None,
        g_a_lora=None,
        g_b_lora=None,
        local_num_heads=heads,
        head_dim=head_dim,
    )
    hidden_states = torch.zeros(seq, 1, hidden, dtype=torch.bfloat16)
    qkv, _, beta, _ = kda_cp.Glm53KdaSelfAttention._project_inputs(
        cast(Any, fake), hidden_states
    )
    assert qkv.dtype == torch.bfloat16
    assert beta.dtype == torch.float32
    torch.testing.assert_close(
        beta, torch.sigmoid(b_logits.float()).transpose(0, 1), rtol=0, atol=0
    )


@pytest.mark.parametrize("bound", [-5.01, 0.0, float("nan")])
def test_glm53_kda_rejects_invalid_gate_bounds(bound: float) -> None:
    from art.megatron.glm53.kda import Glm5NextKdaAttention

    with pytest.raises(ValueError, match="gate lower bound"):
        Glm5NextKdaAttention(hidden_size=128, num_heads=2, gate_lower_bound=bound)


def test_glm53_kda_snapshot_wrappers_check_gate_bound() -> None:
    pytest.importorskip("megatron.core")
    pytest.importorskip("fla.ops.kda")
    from art.megatron.glm53.kda_cp import (
        chunk_kda_native_cp_with_snapshots,
        chunk_kda_with_snapshots,
    )

    # Reject invalid configurations before any device or process-group work.
    x = torch.empty(0)
    with pytest.raises(ValueError, match="gate lower bound"):
        chunk_kda_with_snapshots(
            x, x, x, g_raw=x, beta=x, A_log=x, dt_bias=x, lower_bound=0.0
        )
    with pytest.raises(ValueError, match="gate lower bound"):
        chunk_kda_native_cp_with_snapshots(
            x,
            x,
            x,
            g_raw=x,
            beta=x,
            A_log=x,
            dt_bias=x,
            lower_bound=-5.01,
            initial_state=x,
            group=None,
            output_final_state=False,
            snapshot_slot_by_chunk=None,
            final_snapshot_slot_by_seq=None,
            num_snapshots=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_glm53_kda_future_tokens_cannot_change_prefix() -> None:
    """Exercise the full layer at a complete and a truncated FLA tile."""
    pytest.importorskip("fla.ops.kda")
    from art.megatron.glm53.kda import Glm5NextKdaAttention

    torch.manual_seed(1799)
    layer = Glm5NextKdaAttention(hidden_size=256, num_heads=4).to(
        device="cuda", dtype=torch.bfloat16
    )
    layer.A_log = torch.nn.Parameter(layer.A_log.float())
    layer.dt_bias = torch.nn.Parameter(layer.dt_bias.float())
    x = torch.randn(1, 22, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected, _ = layer(x)
        assert torch.isfinite(expected).all()
        for position in (8, 21):
            changed = x.clone()
            changed[:, position].neg_()
            actual, _ = layer(changed)
            assert not torch.equal(actual[:, position], expected[:, position])
            torch.testing.assert_close(
                actual[:, :position], expected[:, :position], rtol=0, atol=0
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_glm53_kda_packed_gate_is_causal() -> None:
    """Only gates later than the scored tokens differ in each packed sequence."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("fla.ops.kda")
    from art.megatron.glm53.kda_cp import chunk_kda_with_snapshots

    torch.manual_seed(1799)
    shape = (1, 100, 4, 128)
    q, k, v, gate = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    )
    beta = torch.rand(shape[:-1], device="cuda")
    a_log = torch.zeros(4, device="cuda")
    dt_bias = torch.full((4 * 128,), -2.0, device="cuda")
    cu = torch.tensor([0, 18, 100], dtype=torch.int32)
    cu_device = cu.cuda()

    def run(g: Any) -> Any:
        return chunk_kda_with_snapshots(
            q,
            k,
            v,
            g_raw=g,
            beta=beta,
            A_log=a_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_device,
            cu_seqlens_cpu=cu,
        )[0]

    before = run(gate)
    # Change each sequence's local midpoint, including a tile after a state update.
    gate[:, [8, 90]] += 3
    after = run(gate)
    for start, changed in ((0, 8), (18, 90)):
        assert not torch.equal(before[:, changed], after[:, changed])
        torch.testing.assert_close(
            before[:, start:changed], after[:, start:changed], rtol=0, atol=0
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("native_cp", [False, True])
def test_glm53_kda_prefix_gradients_are_causal(
    native_cp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise both backwards with a nonzero initial state and a snapshot at 64."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("fla.ops.kda")
    from art.megatron.gdn import fla_cp
    from art.megatron.glm53 import kda_cp

    kwargs: dict[str, Any] = {}
    run = kda_cp.chunk_kda_with_snapshots
    if native_cp:
        # A one-rank scan needs no collectives. Keep torch.distributed untouched.
        group = SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_rank=lambda group: 0,
            get_world_size=lambda group: 1,
        )
        monkeypatch.setattr(fla_cp, "dist", group)
        monkeypatch.setattr(kda_cp, "dist", group)
        kwargs.update(group=object(), lengths_by_rank_cpu=torch.tensor([[80]]))
        run = kda_cp.chunk_kda_native_cp_with_snapshots

    torch.manual_seed(1799)
    shape = (1, 80, 4, 128)
    q, k, v, gate = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    )
    beta = torch.rand(shape[:-1], device="cuda")
    h0 = torch.randn(1, 4, 128, 128, device="cuda") * 0.01

    def gradients(g: Any) -> tuple[Any, ...]:
        inputs = (q, k, v, g, beta, h0)
        for x in inputs:
            x.requires_grad_()
        out, _, snaps = run(
            q,
            k,
            v,
            g_raw=g,
            beta=beta,
            A_log=torch.zeros(4, device="cuda"),
            dt_bias=torch.full((4 * 128,), -2.0, device="cuda"),
            initial_state=h0,
            output_final_state=False,
            snapshot_slot_by_chunk=torch.tensor([-1, 0], device="cuda"),
            final_snapshot_slot_by_seq=None,
            num_snapshots=1,
            **kwargs,
        )
        # The loss uses only the prefix, including the chunk boundary before it ends.
        loss = out[:, :72].float().sum() + snaps.square().sum()
        return torch.autograd.grad(loss, inputs)

    changed = gate.clone()
    changed[:, 72] += 3
    for before, after in zip(gradients(gate), gradients(changed), strict=True):
        assert torch.isfinite(before).all() and before.abs().max() > 0
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("snapshots", [False, True])
def test_glm53_kda_bound_and_gradient(snapshots: bool) -> None:
    """The causal kernel must still compute GLM's bounded sigmoid gate."""
    import math

    if snapshots:
        pytest.importorskip("megatron.core")
    pytest.importorskip("fla.ops.kda")
    from fla.ops.kda import chunk_kda

    from art.megatron.glm53.kda import FLA_SAFE_GATE

    device = "cuda"
    dtype = torch.bfloat16
    # Orthogonal keys make one component of y1 depend only on v0 and gate1.
    # Using nonzero gate logits, bias and log(A) tests every chain-rule factor.
    shape = (1, 2, 4, 128)
    q, k, v, g = (torch.zeros(shape, device=device, dtype=dtype) for _ in range(4))
    q[..., 0] = 1
    k[:, 0, :, 0] = 1
    k[:, 1, :, 1] = 1
    v[:, 0, :, 0] = 1
    g[:, 1, :, 0] = 1.0
    g.requires_grad_()
    beta = torch.full(shape[:-1], 0.5, device=device)
    a = torch.full((4,), math.log(1.5), device=device, requires_grad=True)
    bias = torch.full((4 * 128,), 0.25, device=device, requires_grad=True)
    kwargs: dict[str, Any] = dict(
        beta=beta,
        A_log=a,
        dt_bias=bias,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=False,
        scale=1.0,
    )
    if snapshots:
        from art.megatron.glm53.kda_cp import chunk_kda_with_snapshots

        y = chunk_kda_with_snapshots(q, k, v, g_raw=g, **kwargs)[0]
    else:
        y = chunk_kda(
            q, k, v, g, use_gate_in_kernel=True, safe_gate=FLA_SAFE_GATE, **kwargs
        )[0]
    result = y[0, 1, 0, 0]
    dg, da, dbias = torch.autograd.grad(result, (g, a, bias))
    s = 1 / (1 + math.exp(-1.5 * 1.25))
    expected = 0.5 * math.exp(-5 * s)
    dgate = expected * -5 * s * (1 - s) * 1.5
    # dA_log = dgate * (x + bias), with x + bias = 1.25 here.
    for actual, ref in (
        (result, expected),
        (dg[0, 1, 0, 0], dgate),
        (da[0], dgate * 1.25),
        (dbias[0], dgate),
    ):
        assert math.isclose(float(actual.detach()), ref, rel_tol=0.02)
