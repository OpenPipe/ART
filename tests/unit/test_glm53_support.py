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


def test_glm53_mhc_offload_checkpoint_bitwise_exact_and_prefetch_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    from torch.utils.checkpoint import checkpoint as torch_checkpoint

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

        def _checkpointed_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                hidden_states = torch_checkpoint(
                    layer, hidden_states, use_reentrant=True
                )
            return hidden_states

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled():
                hidden_states = self._checkpointed_forward(hidden_states)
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
