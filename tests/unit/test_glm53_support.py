"""Unit tests for GLM-5.3-Flash (`glm5_next`) handler, PEFT codec, kpool planner, and FP8 experts."""

from __future__ import annotations

from types import SimpleNamespace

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
