"""Unit tests for Qwen4-35B-A3B (`qwen4_moe`) handler, HC-4, PLE, QSA indexer, and PEFT codec."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from art.megatron.model_support import (  # noqa: E402
    QWEN4_MOE_SPEC,
    default_target_modules_for_model,
    get_model_support_handler,
    get_model_support_spec,
    is_model_support_registered,
    model_supports_context_parallel,
    model_uses_expert_parallel,
)
from art.megatron.model_support.handlers.qwen4 import QWEN4_MOE_HANDLER  # noqa: E402
from art.megatron.qwen4.hc import (  # noqa: E402
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    Qwen4RMSNormGatedWeight,
    apply_hc_inject,
)
from art.megatron.qwen4.ple import Qwen4PLELayer  # noqa: E402
from art.megatron.qwen4.qsa_indexer import (  # noqa: E402
    Qwen4QSAIndexer,
    build_qwen4_prefix_tree_state,
)


def test_qwen4_registry_and_handler_contract() -> None:
    model_id = "Qwen/Qwen4-35B-A3B"
    assert is_model_support_registered(model_id)
    spec = get_model_support_spec(model_id)
    assert spec is QWEN4_MOE_SPEC
    assert spec.key == "qwen4_moe"
    assert spec.handler_key == "qwen4_moe"
    assert spec.is_moe is True
    assert model_uses_expert_parallel(model_id) is True
    assert model_supports_context_parallel(model_id) is True

    handler = get_model_support_handler(model_id)
    assert handler is QWEN4_MOE_HANDLER
    assert handler.key == "qwen4_moe"
    assert handler.is_moe is True
    assert handler.has_recurrent_layers is True
    assert handler.build_gdn_execution_spec is True
    assert handler.cp_supported is True
    assert handler.supports_lora_layout is True

    targets = set(default_target_modules_for_model(model_id))
    assert targets == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
        "experts",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert "in_proj_a" not in targets
    assert "in_proj_b" not in targets
    assert all("indexer" not in t for t in targets)
    assert all("ple" not in t for t in targets)


def test_qwen4_peft_codec_shared_outer_roundtrip() -> None:
    torch.manual_seed(0)
    r, h, inter, num_experts = 4, 16, 8, 6

    q_b = torch.randn(32, r)
    shared_a = torch.randn(r, h)
    shared_b_down = torch.randn(h, r)
    lm_a = torch.randn(r, h)
    lm_b = torch.randn(64, r)

    # 1. shared_outer tied_v0 (per-expert identical outer factors -> folded (1, ...) 3D)
    art_shared: dict[str, torch.Tensor] = {
        "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": q_b.clone(),
        "base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight": torch.randn(
            r, h
        ),
        "base_model.model.lm_head.lora_A.weight": lm_a.clone(),
        "base_model.model.lm_head.lora_B.weight": lm_b.clone(),
    }
    for e in range(num_experts):
        art_shared[
            f"base_model.model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_A.weight"
        ] = shared_a.clone()
        art_shared[
            f"base_model.model.model.layers.0.mlp.experts.{e}.gate_up_proj.lora_B.weight"
        ] = torch.randn(2 * inter, r)
        art_shared[
            f"base_model.model.model.layers.0.mlp.experts.{e}.down_proj.lora_A.weight"
        ] = torch.randn(r, inter)
        art_shared[
            f"base_model.model.model.layers.0.mlp.experts.{e}.down_proj.lora_B.weight"
        ] = shared_b_down.clone()

    cfg = {
        "r": r,
        "lora_alpha": r,
        "target_modules": ["q_proj", "gate_proj", "experts", "lm_head"],
        "art_lora_layout": {"expert": "shared_outer"},
    }
    vllm_tensors, vllm_cfg = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(
        art_shared, adapter_config=cfg
    )

    assert "experts" in vllm_cfg["target_modules"]
    # Zero q_proj permutation (exact identity!)
    assert torch.equal(
        vllm_tensors[
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight"
        ],
        q_b,
    )
    # Singular shared_expert preserved under language_model.layers
    assert (
        "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight"
        in vllm_tensors
    )
    # Unembed preserved at base_model.model.lm_head
    assert torch.equal(vllm_tensors["base_model.model.lm_head.lora_A.weight"], lm_a)
    assert torch.equal(vllm_tensors["base_model.model.lm_head.lora_B.weight"], lm_b)
    # Canonical 3D shared_outer w1/w2/w3 shapes
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w1.lora_A.weight"
        ].shape
    ) == (1, r, h)
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w1.lora_B.weight"
        ].shape
    ) == (num_experts, inter, r)
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w3.lora_A.weight"
        ].shape
    ) == (1, r, h)
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w3.lora_B.weight"
        ].shape
    ) == (num_experts, inter, r)
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w2.lora_A.weight"
        ].shape
    ) == (num_experts, r, inter)
    assert tuple(
        vllm_tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w2.lora_B.weight"
        ].shape
    ) == (1, h, r)

    # Lossless round-trip
    rt_art = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        vllm_tensors, adapter_config=vllm_cfg
    )
    assert set(rt_art.keys()) == set(art_shared.keys())
    for k in art_shared:
        assert torch.equal(rt_art[k], art_shared[k]), f"Mismatch on {k}"

    # Legacy untagged stacked adapters still load even though the default
    # per-expert trainer now publishes indexed tensors.
    legacy = {k: v for k, v in vllm_cfg.items() if k != "art_lora_layout"}
    restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        vllm_tensors, adapter_config=legacy
    )
    torch.testing.assert_close(restored, art_shared, rtol=0, atol=0)


def test_qwen4_hc4_and_mixer_shapes_and_grads() -> None:
    torch.manual_seed(0)
    hc = Qwen4GatedResidual(
        hidden_size=32, hc_count=4, hc_lowrank=16, eps=1e-6, use_combine=True
    )
    mixer = Qwen4GatedResidual(
        hidden_size=32, hc_count=4, hc_lowrank=16, eps=1e-6, use_combine=False
    )
    x = torch.randn(7, 2, 4, 32, requires_grad=True)

    mixed_in, inject_w = hc(x)
    assert mixed_in.shape == (7, 2, 32)
    assert inject_w.shape == (7, 2, 4)

    y = x + mixed_in.unsqueeze(-2) * inject_w.unsqueeze(-1)
    assert y.shape == (7, 2, 4, 32)

    final = mixer(y)
    assert final.shape == (7, 2, 32)
    final.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Check Qwen4RMSNorm zero-centered weight behavior (`1 + weight`)
    norm = Qwen4RMSNorm(32, eps=1e-6)
    z = torch.randn(4, 32)
    out = norm(z)
    ref = z * torch.rsqrt(z.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(z.dtype)
    assert torch.allclose(out, ref, atol=1e-5)

    gnorm = Qwen4RMSNormGatedWeight(config=None, hidden_size=32, eps=1e-6)
    gout = gnorm(z)
    assert gout.shape == (4, 32)
    assert torch.allclose(gout, ref, atol=1e-5)

    # 0-token CP padding safety for grouped RMSNorm and explicit HC inject mismatch guard
    grouped_norm = Qwen4RMSNorm(64, eps=1e-6, group_size=16)
    empty_out = grouped_norm(torch.empty((0, 1, 64)))
    assert empty_out.shape == (0, 1, 64)

    with pytest.raises(ValueError, match="HC inject shape mismatch"):
        apply_hc_inject(
            torch.zeros((1, 1, 4, 32)),
            torch.zeros((0, 1, 32)),
            torch.zeros((1, 1, 4)),
        )


def test_qwen4_handler_compile_workaround_config() -> None:
    class _Provider:
        def __init__(self, ep: int, dispatcher: str) -> None:
            self.expert_model_parallel_size = ep
            self.moe_token_dispatcher_type = dispatcher
            self.moe_shared_expert_overlap = False

    ep2_cfg = QWEN4_MOE_HANDLER.compile_workaround_config(_Provider(2, "hybridep"))
    assert "mlp_forward" in ep2_cfg.flags
    assert "moe_forward" in ep2_cfg.flags
    assert "moe_preprocess" not in ep2_cfg.flags

    ep1_cfg = QWEN4_MOE_HANDLER.compile_workaround_config(_Provider(1, "alltoall"))
    assert "mlp_forward" in ep1_cfg.flags
    assert "moe_forward" in ep1_cfg.flags
    assert "moe_preprocess" in ep1_cfg.flags


def test_qwen4_qsa_indexer_branching_prefix_tree_exact() -> None:
    torch.manual_seed(0)
    indexer = Qwen4QSAIndexer(
        hidden_size=32,
        index_n_heads=4,
        index_kv_heads=1,
        index_head_dim=16,
        compress_ratio=4,
        token_budget=16,
    ).eval()

    # Branching prefix tree: shared prefix=15 (non-multiple of 4), branchA=16, branchB=17
    p_len, a_len, b_len = 15, 16, 17
    h_pref = torch.randn(1, p_len, 32)
    h_a = torch.randn(1, a_len, 32)
    h_b = torch.randn(1, b_len, 32)

    seq_a = torch.cat([h_pref, h_a], dim=1)
    seq_b = torch.cat([h_pref, h_b], dim=1)
    packed = torch.cat([h_pref, h_a, h_b], dim=1)

    def _cos_sin(pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2).float() / 16.0))
        f = pos.float().unsqueeze(-1) * inv
        emb = torch.cat([f, f], dim=-1)
        return emb.cos(), emb.sin()

    cos_a, sin_a = _cos_sin(torch.arange(p_len + a_len).unsqueeze(0))
    cos_b, sin_b = _cos_sin(torch.arange(p_len + b_len).unsqueeze(0))
    pos_packed = torch.cat(
        [
            torch.arange(p_len),
            torch.arange(p_len, p_len + a_len),
            torch.arange(p_len, p_len + b_len),
        ]
    ).unsqueeze(0)
    cos_p, sin_p = _cos_sin(pos_packed)

    group_ids = torch.cat(
        [
            torch.zeros(p_len, dtype=torch.int32),
            torch.ones(a_len, dtype=torch.int32),
            torch.full((b_len,), 2, dtype=torch.int32),
        ]
    ).unsqueeze(0)
    parent_ids = torch.cat(
        [
            torch.full((p_len,), -1, dtype=torch.int32),
            torch.zeros(a_len, dtype=torch.int32),
            torch.zeros(b_len, dtype=torch.int32),
        ]
    ).unsqueeze(0)

    state = build_qwen4_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
        compress_ratio=4,
    )

    with torch.no_grad():
        idx_a = indexer.forward_contiguous(seq_a, cos_a, sin_a)
        idx_b = indexer.forward_contiguous(seq_b, cos_b, sin_b)
        q_p, k_p = indexer.project_qk(packed, cos_p, sin_p)
        idx_p = indexer.forward_with_state(
            q_local=q_p,
            k_combined=k_p,
            cos_combined=cos_p,
            sin_combined=sin_p,
            state=state,
        )

    # Every branchA query must select the exact same logical token indices as standalone seq_a
    for q_i in range(p_len + a_len):
        set_a = set(idx_a[0, q_i].tolist()) - {-1}
        set_p = set(idx_p[0, q_i].tolist()) - {-1}
        assert set_a == set_p, f"Branch A mismatch at q={q_i}: {set_a} vs {set_p}"

    # Every branchB query maps logical positions [0..p_len-1] -> [0..p_len-1] and [p_len..p_len+b_len-1] -> [p_len+a_len..]
    for j in range(b_len):
        q_logical = p_len + j
        q_packed = p_len + a_len + j
        expected_packed = {
            (t if t < p_len else t + a_len)
            for t in idx_b[0, q_logical].tolist()
            if t >= 0
        }
        got_packed = {t for t in idx_p[0, q_packed].tolist() if t >= 0}
        assert expected_packed == got_packed, (
            f"Branch B mismatch at j={j}: {expected_packed} vs {got_packed}"
        )


def test_qwen4_ple_prefix_tree_and_eos_boundaries() -> None:
    torch.manual_seed(0)
    ple = Qwen4PLELayer(
        layer_idx=1,
        hidden_size=16,
        hc_count=4,
        ple_embed_dim=16,
        vocab_size=100,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        eos_token_id=99,
    ).eval()
    # Attach tiny CPU mock table directly (no safetensors needed)
    ple._ngram_table_cpu = torch.randn(ple.padded_vocab_size, ple.head_dim_per_ngram)

    p_len, a_len, b_len = 11, 8, 9
    tok_p = torch.randint(1, 50, (1, p_len))
    tok_a = torch.randint(1, 50, (1, a_len))
    tok_b = torch.randint(1, 50, (1, b_len))
    h_p = torch.randn(p_len, 1, 4, 16)
    h_a = torch.randn(a_len, 1, 4, 16)
    h_b = torch.randn(b_len, 1, 4, 16)

    group_ids = torch.cat(
        [
            torch.zeros(p_len, dtype=torch.int32),
            torch.ones(a_len, dtype=torch.int32),
            torch.full((b_len,), 2, dtype=torch.int32),
        ]
    ).unsqueeze(0)
    parent_ids = torch.cat(
        [
            torch.full((p_len,), -1, dtype=torch.int32),
            torch.zeros(a_len, dtype=torch.int32),
            torch.zeros(b_len, dtype=torch.int32),
        ]
    ).unsqueeze(0)
    state = build_qwen4_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
    )

    with torch.no_grad():
        out_a = ple(torch.cat([h_p, h_a], dim=0), torch.cat([tok_p, tok_a], dim=1))
        out_b = ple(torch.cat([h_p, h_b], dim=0), torch.cat([tok_p, tok_b], dim=1))
        out_packed = ple(
            torch.cat([h_p, h_a, h_b], dim=0),
            torch.cat([tok_p, tok_a, tok_b], dim=1),
            qwen4_state=state,
        )

    assert torch.allclose(out_packed[: p_len + a_len], out_a, atol=1e-5)
    assert torch.allclose(out_packed[p_len + a_len :], out_b[p_len:], atol=1e-5)


def test_qwen4_param_name_canonicalization_o_proj_and_adapters() -> None:
    from art.megatron.weights.param_name_canonicalization import (
        canonical_art_param_name,
        is_art_adapter_param_name,
    )

    assert (
        canonical_art_param_name(
            "module.decoder.layers.3.self_attention.o_proj.linear_proj.weight"
        )
        == "decoder.layers.3.self_attention.o_proj.weight"
    )
    assert (
        canonical_art_param_name(
            "module.decoder.layers.0.self_attention.out_proj.linear_proj.weight"
        )
        == "decoder.layers.0.self_attention.out_proj.weight"
    )
    assert (
        canonical_art_param_name(
            "module.decoder.layers.0.self_attention.in_proj.in_proj.weight"
        )
        == "decoder.layers.0.self_attention.in_proj.weight"
    )
    for name in (
        "decoder.layers.3.self_attention.q_lora.A_T",
        "decoder.layers.3.self_attention.k_lora.B_T",
        "decoder.layers.3.self_attention.v_lora.A_T",
        "decoder.layers.3.self_attention.o_proj.lora.A_T",
        "decoder.layers.0.self_attention.in_proj.qkv_lora.A_T",
        "decoder.layers.0.self_attention.in_proj.z_lora.B_T",
        "output_layer.lm_head_lora.A_T",
    ):
        assert is_art_adapter_param_name(name), f"Expected adapter param: {name}"


def test_qwen4_peft_codec_distinct_w1_w3_lora_a_roundtrip() -> None:
    torch.manual_seed(7)
    r, h, inter, num_experts = 4, 16, 8, 5
    vllm_prefix = "base_model.model.model.language_model.layers.0.mlp.experts"
    art_prefix = "base_model.model.model.layers.0.mlp.experts"

    w1_a = torch.randn(num_experts, r, h)
    w3_a = torch.randn(num_experts, r, h)
    w1_b = torch.randn(num_experts, inter, r)
    w3_b = torch.randn(num_experts, inter, r)
    w2_a = torch.randn(num_experts, r, inter)
    w2_b = torch.randn(1, h, r)

    vllm_in = {
        f"{vllm_prefix}.w1.lora_A.weight": w1_a,
        f"{vllm_prefix}.w1.lora_B.weight": w1_b,
        f"{vllm_prefix}.w3.lora_A.weight": w3_a,
        f"{vllm_prefix}.w3.lora_B.weight": w3_b,
        f"{vllm_prefix}.w2.lora_A.weight": w2_a,
        f"{vllm_prefix}.w2.lora_B.weight": w2_b,
    }
    cfg = {"r": r, "lora_alpha": r, "target_modules": ["experts"]}

    art_tensors = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(vllm_in, adapter_config=cfg)
    for e in range(num_experts):
        assert f"{art_prefix}.{e}.gate_up_proj.lora_A.weight" not in art_tensors
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.gate_proj.lora_A.weight"], w1_a[e]
        )
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.gate_proj.lora_B.weight"], w1_b[e]
        )
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.up_proj.lora_A.weight"], w3_a[e]
        )
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.up_proj.lora_B.weight"], w3_b[e]
        )
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.down_proj.lora_A.weight"], w2_a[e]
        )
        assert torch.equal(
            art_tensors[f"{art_prefix}.{e}.down_proj.lora_B.weight"], w2_b[0]
        )

    # The old 3D loader only uses the first outer factor. Republish the
    # untagged adapter in indexed form, preserving each expert's operator.
    vllm_out, published = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(
        art_tensors, adapter_config=cfg
    )
    assert len(vllm_out) == 6 * num_experts
    for proj, expected in (
        ("gate_proj", w1_b @ w1_a),
        ("up_proj", w3_b @ w3_a),
        ("down_proj", w2_b @ w2_a),
    ):
        for e in range(num_experts):
            key = f"{vllm_prefix}.{e}.{proj}"
            a = vllm_out[f"{key}.lora_A.weight"]
            b = vllm_out[f"{key}.lora_B.weight"]
            assert a.ndim == b.ndim == 2
            torch.testing.assert_close(b @ a, expected[e])
    restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        vllm_out, adapter_config=published
    )
    torch.testing.assert_close(restored, art_tensors, rtol=0, atol=0)


def test_qwen4_host_ple_table_shm_and_multirank_pp_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from safetensors import safe_open as real_safe_open
    from safetensors.torch import save_file

    import art.megatron.qwen4.ple as ple_mod
    from art.megatron.qwen4.ple import HostPleTable, load_qwen4_ple_tables_from_hf

    # 1. Direct HostPleTable POSIX SharedMemory lifecycle (BF16 zero-copy + unlink + close)
    leader = HostPleTable.create_shm(12, 8, torch.bfloat16)
    try:
        ref = torch.randn(12, 8, dtype=torch.bfloat16)
        leader.table.copy_(ref)
        assert leader.shm_name is not None
        peer = HostPleTable.attach_shm(leader.shm_name, 12, 8, torch.bfloat16)
        try:
            leader.unlink_shm()
            assert torch.equal(peer.table, ref)
            assert torch.equal(leader.table, ref)
        finally:
            peer.close()
    finally:
        leader.close()

    # 2. Sharded HF safetensors header scan uses slice dtype (no extra get_tensor call)
    def _make_ple() -> Qwen4PLELayer:
        return Qwen4PLELayer(
            layer_idx=1,
            hidden_size=16,
            hc_count=4,
            ple_embed_dim=16,
            vocab_size=100,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=16,
            make_ngram_vocab_size_divisible_by=8,
            eos_token_id=99,
        )

    ple_single = _make_ple()
    rows = ple_single.padded_vocab_size
    dim = ple_single.head_dim_per_ngram
    expected = torch.randn(rows, dim, dtype=torch.bfloat16)
    half = rows // 2
    key_prefix = "model.language_model.layers.1.ple.ple_embedding"
    shard0 = f"{key_prefix}.ngram_embedding.shard_0.weight"
    shard1 = f"{key_prefix}.ngram_embedding.shard_1.weight"
    mult_key = f"{key_prefix}.layer_multipliers"
    custom_mult = torch.tensor([11, 23, 37], dtype=torch.long)

    save_file(
        {shard0: expected[:half], mult_key: custom_mult}, tmp_path / "s0.safetensors"
    )
    save_file({shard1: expected[half:]}, tmp_path / "s1.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    shard0: "s0.safetensors",
                    shard1: "s1.safetensors",
                    mult_key: "s0.safetensors",
                }
            }
        )
    )

    get_tensor_calls: list[str] = []

    class _CountingSafeOpen:
        def __init__(self, path, framework="pt", device="cpu") -> None:
            self._ctx = real_safe_open(path, framework=framework, device=device)
            self._handle: Any = None

        def __enter__(self):
            self._handle = self._ctx.__enter__()
            return self

        def __exit__(self, *args):
            return self._ctx.__exit__(*args)

        def get_slice(self, key: str):
            assert self._handle is not None
            return self._handle.get_slice(key)

        def get_tensor(self, key: str):
            assert self._handle is not None
            get_tensor_calls.append(key)
            return self._handle.get_tensor(key)

        def keys(self):
            assert self._handle is not None
            return self._handle.keys()

    monkeypatch.setattr(ple_mod, "safe_open", _CountingSafeOpen)
    ple_single.load_ngram_table_from_hf(str(tmp_path), use_shm=False)
    assert ple_single._ngram_table_cpu is not None
    assert torch.equal(ple_single._ngram_table_cpu, expected)
    assert torch.equal(ple_single._layer_multipliers_cpu, custom_mult)
    # Exactly ONE get_tensor per shard (not 2: header inspection used sl[:1].dtype!)
    assert get_tensor_calls.count(shard0) == 1
    assert get_tensor_calls.count(shard1) == 1

    # 3. Simulated 3-rank node (ranks 0 & 1 have PLE, rank 2 is PP stage 1 without PLE)
    import threading

    get_tensor_calls.clear()
    ple_r0 = _make_ple()
    ple_r1 = _make_ple()
    empty_r2 = torch.nn.Linear(4, 4)
    ranks_chunks = [[ple_r0], [ple_r1], [empty_r2]]
    world_size = 3
    tls = threading.local()
    barrier_sync = threading.Barrier(world_size)
    gather_lock = threading.Lock()
    gather_slots: list[object] = [None] * world_size
    gather_barrier_a = threading.Barrier(world_size)
    gather_barrier_b = threading.Barrier(world_size)

    class _FakeDist:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def get_world_size(group=None) -> int:
            del group
            return world_size

        @staticmethod
        def get_rank(group=None) -> int:
            del group
            return tls.rank

        @staticmethod
        def all_gather_object(out_list, obj, group=None) -> None:
            del group
            with gather_lock:
                gather_slots[tls.rank] = obj
            gather_barrier_a.wait()
            for i in range(world_size):
                out_list[i] = gather_slots[i]
            gather_barrier_b.wait()

        @staticmethod
        def barrier(group=None) -> None:
            del group
            barrier_sync.wait()

    monkeypatch.setattr(torch, "distributed", _FakeDist)
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        tls.rank = rank
        try:
            load_qwen4_ple_tables_from_hf(
                ranks_chunks[rank], str(tmp_path), use_shm=True
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, f"Worker errors: {errors}"

    try:
        # Only rank 0 read the shards ONCE; rank 1 attached zero-copy; rank 2 skipped cleanly!
        assert get_tensor_calls.count(shard0) == 1
        assert get_tensor_calls.count(shard1) == 1
        assert ple_r0._ngram_table_cpu is not None
        assert ple_r1._ngram_table_cpu is not None
        assert torch.equal(ple_r0._ngram_table_cpu, expected)
        assert torch.equal(ple_r1._ngram_table_cpu, expected)
        assert torch.equal(ple_r1._layer_multipliers_cpu, custom_mult)
        # Leader unlinked the POSIX shm path immediately after barrier
        assert ple_r0._host_table is not None and ple_r0._host_table._unlinked is True
        assert ple_r1._host_table is not None and ple_r1._host_table._owns_shm is False
    finally:
        if ple_r0._host_table is not None:
            ple_r0._host_table.close()
        if ple_r1._host_table is not None:
            ple_r1._host_table.close()


def test_qwen4_ple_cp_is_global_and_activator_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from art.megatron.model_support.handlers.qwen4 import _qwen4_input_activator
    from art.megatron.qwen4.qsa_indexer import (
        Qwen4PrefixTreeState,
        Qwen4QsaRowPlan,
    )

    ple = Qwen4PLELayer(
        layer_idx=1,
        hidden_size=16,
        hc_count=4,
        ple_embed_dim=16,
        vocab_size=100,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        eos_token_id=99,
    ).eval()

    # Global sequence of 4 tokens split across 2 CP ranks, padded so S_local == global_seq_len == 4!
    global_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    rank0_local_padded = torch.tensor(
        [[10, 30, 99, 99]], dtype=torch.long
    )  # length 4 == global!
    rank1_local_padded = torch.tensor([[20, 40, 99, 99]], dtype=torch.long)

    row_plan = Qwen4QsaRowPlan(
        row_index=0,
        valid_tokens=2,
        pool_token_routes=torch.empty((0, 4), dtype=torch.long),
        tail_token_routes=torch.full((2, 3), -1, dtype=torch.int32),
        query_groups=(),
        ple_ngram_ancestors=torch.tensor([[0, -1, -1], [2, 1, 0]], dtype=torch.long),
        ple_conv_ancestors=torch.zeros((2, 4), dtype=torch.long),
        ple_local_to_global=torch.tensor([0, 2], dtype=torch.long),
        ple_global_seq_len=4,
    )
    fake_cp_state = SimpleNamespace(
        cp_group="fake_cp_group",
        rank_plan=SimpleNamespace(
            token_layout_index=SimpleNamespace(token_counts_by_rank=(2, 2))
        ),
    )
    cp_tree_state = Qwen4PrefixTreeState(
        compress_ratio=4,
        rows=(row_plan,),
        combined_k_rows=4,
        context_parallel_state=cast(Any, fake_cp_state),
    )

    gather_calls = 0

    def _fake_all_gather(out_list, tensor, group=None):
        nonlocal gather_calls
        del group
        gather_calls += 1
        if tensor.ndim == 1 and int(tensor.numel()) == 1:
            # valid_n gather
            out_list[0].copy_(tensor)
            out_list[1].fill_(2)
        elif gather_calls == 2:
            # pad_ids gather
            out_list[0].copy_(tensor)
            out_list[1].copy_(rank1_local_padded[0, :2])
        else:
            # pad_g gather
            out_list[0].copy_(tensor)
            out_list[1].copy_(torch.tensor([1, 3], dtype=torch.long))

    monkeypatch.setattr(torch.distributed, "all_gather", _fake_all_gather)

    # 1. Explicit `input_ids_is_global=True`: ZERO collectives!
    ids_from_global = ple._compute_ngram_ids_prefix_tree(
        global_ids,
        cp_tree_state,
        local_seq_len=2,
        device=torch.device("cpu"),
        input_ids_is_global=True,
    )
    assert gather_calls == 0

    # 2. Explicit `input_ids_is_global=False` with padded S_local == global_seq_len:
    #    MUST STILL all_gather and match `ids_from_global` bit-for-bit!
    ids_from_padded_local = ple._compute_ngram_ids_prefix_tree(
        rank0_local_padded,
        cp_tree_state,
        local_seq_len=2,
        device=torch.device("cpu"),
        input_ids_is_global=False,
    )
    assert gather_calls == 3
    assert torch.equal(ids_from_padded_local, ids_from_global)

    # 3. Activator + preprocess_hook preservation & preserve_pipeline_microbatch_activation
    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple = ple
            self._qwen4_input_ids: torch.Tensor | None = None
            self._qwen4_input_ids_is_global: bool = False
            self._qwen4_expected_preprocess_ids: torch.Tensor | None = None

        def set_input_ids(
            self,
            input_ids: torch.Tensor | None,
            *,
            is_global: bool = False,
            expected_preprocess_ids: torch.Tensor | None = None,
        ) -> None:
            self._qwen4_input_ids = input_ids
            self._qwen4_input_ids_is_global = bool(is_global)
            self._qwen4_expected_preprocess_ids = expected_preprocess_ids

    import art.megatron.model_support.handlers.qwen4 as qwen4_handler_mod

    monkeypatch.setattr(
        qwen4_handler_mod,
        "_qwen4_ple_layers",
        lambda root: tuple(
            mod for mod in root.modules() if isinstance(mod, _FakeLayer)
        ),
    )
    fake_chunk = _FakeLayer()
    fake_chunk.config = SimpleNamespace(context_parallel_size=2)

    micro_activator = QWEN4_MOE_HANDLER.build_pipeline_microbatch_activator(
        [fake_chunk]
    )
    preprocess_activate = _qwen4_input_activator(fake_chunk)

    # Dual-field prepared (global input_ids + local model_tokens)
    prepared_dual = SimpleNamespace(
        input_ids=global_ids,
        model_tokens=rank0_local_padded,
        attention_state=SimpleNamespace(model_state={"qwen4": cp_tree_state}),
    )
    micro_activator(prepared_dual, 0)
    assert fake_chunk._qwen4_input_ids is global_ids
    assert fake_chunk._qwen4_input_ids_is_global is True

    # preprocess_hook with the SAME local tensor must NOT clobber global_ids
    preprocess_activate(rank0_local_padded, is_global=False, from_preprocess=True)
    assert fake_chunk._qwen4_input_ids is global_ids
    assert fake_chunk._qwen4_input_ids_is_global is True

    # Direct forward with a DIFFERENT local tensor MUST refresh (no stale state)
    other_local = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    with QWEN4_MOE_HANDLER.preserve_pipeline_microbatch_activation([fake_chunk]):
        preprocess_activate(other_local, is_global=False, from_preprocess=True)
        assert fake_chunk._qwen4_input_ids is other_local
        assert fake_chunk._qwen4_input_ids_is_global is False
    assert fake_chunk._qwen4_input_ids is global_ids
    assert fake_chunk._qwen4_input_ids_is_global is True

    # SFT CP prepared (only local `input_ids`, no `model_tokens`) must set `is_global=False`!
    prepared_sft_cp = SimpleNamespace(
        input_ids=rank0_local_padded,
        attention_state=SimpleNamespace(model_state={"qwen4": cp_tree_state}),
    )
    micro_activator(prepared_sft_cp, 0)
    assert fake_chunk._qwen4_input_ids is rank0_local_padded
    assert fake_chunk._qwen4_input_ids_is_global is False


def test_qwen4_prefix_tree_state_custom_ngram_and_conv_sizes() -> None:
    group_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.int32)
    parent_ids = torch.tensor([[-1, -1, -1, -1, 0, 0, 0]], dtype=torch.int32)
    state = build_qwen4_prefix_tree_state(
        group_ids=group_ids,
        parent_ids=parent_ids,
        device=torch.device("cpu"),
        ngram_size=4,
        conv_kernel_size=5,
        conv_dilation=2,
    )
    row = state.rows[0]
    assert row.ple_ngram_ancestors is not None
    assert tuple(row.ple_ngram_ancestors.shape) == (7, 4)
    assert row.ple_conv_ancestors is not None
    assert tuple(row.ple_conv_ancestors.shape) == (7, 5)
    # Token 6 (branch child of prefix [0..3], logical pos 6):
    # ngram lags 0..3 -> [6, 5, 4, 3]; conv taps (kernel=5, dilation=2) -> [-1, 0, 2, 4, 6]
    assert row.ple_ngram_ancestors[6].tolist() == [6, 5, 4, 3]
    assert row.ple_conv_ancestors[6].tolist() == [-1, 0, 2, 4, 6]


@pytest.mark.parametrize(
    "projections",
    [
        ("gate_proj",),
        ("up_proj",),
        ("down_proj",),
        ("gate_proj", "up_proj"),
        ("gate_proj", "up_proj", "down_proj"),
    ],
)
def test_qwen4_split_expert_roundtrip_preserves_targets_and_equal_factors(projections):
    prefix = "base_model.model.model.layers.1.mlp.experts"
    config = {
        "r": 2,
        "target_modules": list(projections),
        "art_lora_layout": {"qwen_parameterization": "tinker_v1"},
    }
    raw = {}
    for expert in range(3):
        a = torch.randn(2, 7)
        for proj in projections:
            down = proj == "down_proj"
            key = f"{prefix}.{expert}.{proj}"
            raw[f"{key}.lora_A.weight"] = torch.randn(2, 5) if down else a.clone()
            raw[f"{key}.lora_B.weight"] = torch.randn(7 if down else 5, 2)
    if len(projections) != 3:
        with pytest.raises(ValueError, match="requires w1, w2 and w3"):
            QWEN4_MOE_HANDLER.to_vllm_lora_tensors(raw, adapter_config=config)
        return
    published, cfg = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(raw, adapter_config=config)
    assert "experts" in cfg["target_modules"]
    assert "gate_up_proj" not in cfg["target_modules"]
    for proj in projections:
        assert proj in cfg["target_modules"]
        assert (
            published[
                f"base_model.model.model.language_model.layers.1.mlp.experts.2.{proj}.lora_A.weight"
            ].ndim
            == 2
        )
    restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(published, adapter_config=cfg)
    torch.testing.assert_close(restored, raw, rtol=0, atol=0)


def test_qwen4_compact_export_requires_both_projections() -> None:
    prefix = "base_model.model.model.layers.1.mlp.experts"
    gate_up = {
        f"{prefix}.shared.gate_up_proj.lora_A.weight": torch.randn(2, 7),
        f"{prefix}.stacked.gate_up_proj.lora_B.weight": torch.randn(3, 10, 2),
    }
    down = {
        f"{prefix}.stacked.down_proj.lora_A.weight": torch.randn(3, 2, 5),
        f"{prefix}.shared.down_proj.lora_B.weight": torch.randn(7, 2),
    }
    cfg = {
        "r": 2,
        "target_modules": ["gate_up_proj", "down_proj"],
        "art_lora_layout": {
            "expert": "shared_outer",
            "qwen_parameterization": "tied_v0",
        },
    }
    for partial in (gate_up, down):
        with pytest.raises(ValueError, match="requires w1, w2 and w3"):
            QWEN4_MOE_HANDLER.to_vllm_lora_tensors(partial, adapter_config=cfg)

    packed = gate_up | down
    down_key = f"{prefix}.stacked.down_proj.lora_A.weight"
    with pytest.raises(ValueError, match="expert count"):
        QWEN4_MOE_HANDLER.to_vllm_lora_tensors(
            {**packed, down_key: packed[down_key][:1]}, adapter_config=cfg
        )
    published, config = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(
        packed, adapter_config=cfg
    )
    assert config["target_modules"] == ["down_proj", "experts"]
    restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        published, adapter_config=config
    )
    for key, tensor in packed.items():
        for expert in range(3):
            name = key.replace(".shared.", f".{expert}.").replace(
                ".stacked.", f".{expert}."
            )
            assert torch.equal(
                restored[name], tensor if ".shared." in key else tensor[expert]
            )


@pytest.mark.parametrize(
    "targets", [["gate_proj"], ["up_proj"], ["down_proj"], ["gate_proj", "up_proj"]]
)
def test_qwen4_rejects_partial_routed_targets_before_wrapping(targets):
    with pytest.raises(ValueError, match="requires w1, w2 and w3"):
        QWEN4_MOE_HANDLER.apply_lora_adapters(
            [],
            None,
            target_modules=targets,
            rank=2,
            alpha=2,
            lora_layout=cast(Any, SimpleNamespace(qwen_parameterization="tinker_v1")),
        )


@pytest.mark.parametrize(
    "mode,targets",
    [
        ("tied_v0", ["down_proj"]),
        ("tinker_v1", ["experts", "up_proj"]),
        ("tinker_v1", ["gate_proj", "down_proj"]),
        ("tinker_v1", ["q_proj"]),
        ("tinker_v1", []),
    ],
)
def test_qwen4_accepts_complete_or_unselected_routed_targets(
    mode, targets, monkeypatch
):
    import sys
    from unittest.mock import Mock

    apply = Mock()
    monkeypatch.setitem(
        sys.modules,
        "art.megatron.qwen4.lora",
        SimpleNamespace(apply_qwen4_lora_adapters=apply),
    )
    QWEN4_MOE_HANDLER.apply_lora_adapters(
        [],
        None,
        target_modules=targets,
        rank=2,
        alpha=2,
        lora_layout=cast(Any, SimpleNamespace(qwen_parameterization=mode)),
    )
    apply.assert_called_once()


def test_qwen4_tied_v0_rejects_half_blocks_and_handles_null_layout() -> None:
    vllm_prefix = "base_model.model.model.language_model.layers.1.mlp.experts"
    art_prefix = "base_model.model.model.layers.1.mlp.experts"
    tied_cfg = {
        "r": 2,
        "art_lora_layout": {"qwen_parameterization": "tied_v0"},
    }
    w1_only = {
        f"{vllm_prefix}.w1.lora_A.weight": torch.randn(1, 2, 7),
        f"{vllm_prefix}.w1.lora_B.weight": torch.randn(3, 5, 2),
    }
    with pytest.raises(ValueError, match="requires both w1 and w3"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(w1_only, adapter_config=tied_cfg)

    w3_only = {
        f"{vllm_prefix}.w3.lora_A.weight": torch.randn(1, 2, 7),
        f"{vllm_prefix}.w3.lora_B.weight": torch.randn(3, 5, 2),
    }
    with pytest.raises(ValueError, match="requires both w1 and w3"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(w3_only, adapter_config=tied_cfg)

    mismatched_a = {
        **w1_only,
        f"{vllm_prefix}.w3.lora_A.weight": torch.randn(1, 2, 7),
        f"{vllm_prefix}.w3.lora_B.weight": torch.randn(3, 5, 2),
    }
    with pytest.raises(ValueError, match="matching w1 and w3"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(mismatched_a, adapter_config=tied_cfg)

    null_layout_restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        w1_only, adapter_config={"r": 2, "art_lora_layout": None}
    )
    assert f"{art_prefix}.0.gate_proj.lora_A.weight" in null_layout_restored


def _qwen4_expert_block() -> dict[str, torch.Tensor]:
    prefix = "base_model.model.model.language_model.layers.1.mlp.experts"
    gate_a = torch.randn(1, 2, 7)
    return {
        f"{prefix}.w1.lora_A.weight": gate_a,
        f"{prefix}.w1.lora_B.weight": torch.randn(3, 5, 2),
        f"{prefix}.w3.lora_A.weight": gate_a.clone(),
        f"{prefix}.w3.lora_B.weight": torch.randn(3, 5, 2),
        f"{prefix}.w2.lora_A.weight": torch.randn(3, 2, 5),
        f"{prefix}.w2.lora_B.weight": torch.randn(1, 7, 2),
    }


@pytest.mark.parametrize("outer", ["gate_up_proj.lora_A", "down_proj.lora_B"])
def test_qwen4_shared_outer_rejects_divergent_experts(outer):
    cfg = {"art_lora_layout": {"expert": "shared_outer"}}
    raw = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
        _qwen4_expert_block(), adapter_config=cfg
    )
    raw[f"base_model.model.model.layers.1.mlp.experts.1.{outer}.weight"] += 1
    with pytest.raises(ValueError, match="shared_outer"):
        QWEN4_MOE_HANDLER.to_vllm_lora_tensors(raw, adapter_config=cfg)
    indexed, _ = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(raw, adapter_config={})
    with pytest.raises(ValueError, match="shared_outer"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(indexed, adapter_config=cfg)


def test_qwen4_indexed_tied_resume_and_malformed_experts(tmp_path):
    from art.megatron.model_support.lora_disk import (
        load_lora_tensors_for_megatron,
        save_vllm_lora_tensors,
    )

    cfg = {
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "r": 2,
        "target_modules": ["experts"],
    }
    stacked = _qwen4_expert_block()
    raw = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(stacked, adapter_config=cfg)
    indexed, published = QWEN4_MOE_HANDLER.to_vllm_lora_tensors(raw, adapter_config=cfg)
    assert published == cfg and "art_lora_layout" not in cfg
    prefix = "base_model.model.model.language_model.layers.1.mlp.experts"
    for expert in range(3):
        for proj, slot in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
            for side in ("A", "B"):
                value = indexed[f"{prefix}.{expert}.{proj}.lora_{side}.weight"]
                expected = stacked[f"{prefix}.{slot}.lora_{side}.weight"]
                assert torch.equal(value, expected[expert if len(expected) > 1 else 0])
    save_vllm_lora_tensors(tmp_path, indexed, published)
    loaded = load_lora_tensors_for_megatron(tmp_path, provider=SimpleNamespace())
    torch.testing.assert_close(loaded, raw, rtol=0, atol=0)
    with pytest.raises(ValueError, match="mix indexed and stacked"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(indexed | stacked, adapter_config=cfg)
    indexed[f"{prefix}.2.up_proj.lora_A.weight"] += 1
    save_vllm_lora_tensors(tmp_path, indexed, published)
    with pytest.raises(ValueError, match="tied_v0"):
        load_lora_tensors_for_megatron(tmp_path, provider=SimpleNamespace())
    del indexed[f"{prefix}.2.up_proj.lora_B.weight"]
    with pytest.raises(ValueError, match="differ across experts"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(indexed, adapter_config=cfg)


def test_qwen4_runtime_publish_layout_is_stable_after_experts_diverge(monkeypatch):
    pytest.importorskip("megatron.core")
    from art.megatron import lora as lm
    from art.megatron.weights.lora_publish import snapshot_vllm_lora_from_model
    from art.trainer_rank import _lora_export
    from art.utils.safetensors import SafetensorsLayout

    monkeypatch.setattr(lm.ps, "get_expert_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lm.ps, "get_expert_data_parallel_rank", lambda: 0)
    device = torch.device("cpu")
    modules = [
        lm.LoRA(
            f"base_model.model.model.layers.1.mlp.experts.{{expert}}.{site}",
            inputs,
            outputs,
            2,
            4,
            torch.float32,
            device,
            num_local_experts=3,
        )
        for site, inputs, outputs in (("gate_up_proj", 7, 10), ("down_proj", 5, 7))
    ]
    config = {"r": 2, "lora_alpha": 4, "target_modules": ["experts"]}
    options: dict[str, Any] = dict(
        model=modules,
        adapter_dtypes={},
        handler=QWEN4_MOE_HANDLER,
        adapter_config=config,
        rank=0,
        world_size=1,
    )
    with torch.no_grad():
        for module in modules:
            module.A_T.zero_()
            module.B_T.zero_()
        initial = snapshot_vllm_lora_from_model(**options)
        assert initial is not None
        layout = SafetensorsLayout(initial.tensors)
        for module in modules:
            module.A_T.normal_()
            module.B_T.normal_()
        trained = snapshot_vllm_lora_from_model(**options)
    assert trained is not None
    assert trained.adapter_config == initial.adapter_config == config
    assert len(trained.tensors) == 18
    assert all(v.ndim == 2 for v in trained.tensors.values())
    layout.bind(trained.tensors)

    plan = _lora_export._prepare_vllm_lora_publish(**options, runtime=(0, device))
    inputs = _lora_export._exchange_vllm_lora_publish(plan)
    assert inputs is not None
    tensors, cfg = _lora_export._build_vllm_lora_tensors_from_inputs(inputs)
    assert cfg == config
    torch.testing.assert_close(tensors, trained.tensors, rtol=0, atol=0)
    restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(tensors, adapter_config=cfg)
    expected = {
        key: tensor
        for module in modules
        for key, tensor in module.sharded_lora_state_dict().items()
    }
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)


@pytest.mark.parametrize("partial", [False, True])
def test_qwen4_runtime_rejects_unrepresentable_untagged_experts(tmp_path, partial):
    from art.megatron.model_support.lora_disk import (
        load_lora_tensors_for_megatron,
        save_vllm_lora_tensors,
    )

    layer = "base_model.model.model.language_model.layers.1"
    block = _qwen4_expert_block()
    block[f"{layer}.mlp.experts.w3.lora_A.weight"] += 1
    if partial:
        block = {k: v for k, v in block.items() if ".w1." in k}
    # A matching attention site used to make a partially loaded slot look valid.
    block[f"{layer}.self_attn.q_proj.lora_A.weight"] = torch.ones(2, 7)
    block[f"{layer}.self_attn.q_proj.lora_B.weight"] = torch.ones(7, 2)
    config = {
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "r": 2,
        "target_modules": ["q_proj", "w1" if partial else "experts"],
    }
    save_vllm_lora_tensors(tmp_path, block, config)
    inferred = load_lora_tensors_for_megatron(tmp_path)
    assert (
        "base_model.model.model.layers.1.mlp.experts.0.gate_proj.lora_A.weight"
        in inferred
    )
    with pytest.raises(ValueError, match="tied_v0"):
        load_lora_tensors_for_megatron(tmp_path, provider=SimpleNamespace())

    save_vllm_lora_tensors(tmp_path, _qwen4_expert_block(), config)
    loaded = load_lora_tensors_for_megatron(tmp_path, provider=SimpleNamespace())
    assert (
        "base_model.model.model.layers.1.mlp.experts.0.gate_up_proj.lora_A.weight"
        in loaded
    )


@pytest.mark.parametrize(
    "config",
    [
        {"target_modules": ["q_proj", "experts"]},
        {"target_modules": "experts"},
        {"art_lora_layout": {"qwen_parameterization": "tied_v0"}},
        {"art_lora_layout": {"qwen_parameterization": "tinker_v1"}},
    ],
)
@pytest.mark.parametrize("down_only", [False, True])
def test_qwen4_import_requires_complete_declared_experts(config, down_only):
    partial = {
        k: v for k, v in _qwen4_expert_block().items() if (".w2." in k) == down_only
    }
    with pytest.raises(ValueError, match="requires w1, w2 and w3"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(partial, adapter_config=config)


def test_qwen4_import_omitted_up_factor_requires_tied_weights() -> None:
    block = _qwen4_expert_block()
    del block[
        "base_model.model.model.language_model.layers.1.mlp.experts.w3.lora_A.weight"
    ]
    config: dict[str, Any] = {"r": 2, "target_modules": ["experts"]}
    for mode in (None, "tied_v0"):
        if mode:
            config["art_lora_layout"] = {"qwen_parameterization": mode}
        restored = QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
            block, adapter_config=config
        )
        torch.testing.assert_close(
            restored[
                "base_model.model.model.layers.1.mlp.experts.2.gate_up_proj.lora_A.weight"
            ],
            block[
                "base_model.model.model.language_model.layers.1.mlp.experts.w1.lora_A.weight"
            ][0],
        )

    config["art_lora_layout"] = {"qwen_parameterization": "tinker_v1"}
    with pytest.raises(ValueError, match="w3.*expected both LoRA factors"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(block, adapter_config=config)


@pytest.mark.parametrize("factor", ["w1.lora_B", "w2.lora_A", "w3.lora_B"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_qwen4_import_rejects_truncated_expert_axes(factor, count):
    block = _qwen4_expert_block()
    key = f"base_model.model.model.language_model.layers.1.mlp.experts.{factor}.weight"
    block[key] = block[key][:count]
    with pytest.raises(ValueError, match="expert count"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
            block, adapter_config={"r": 2, "target_modules": ["experts"]}
        )


@pytest.mark.parametrize(
    ("shape", "error"), [((2, 7, 2), "outer expert count"), ((7, 2), "3D LoRA")]
)
def test_qwen4_import_checks_shared_factor_shape(shape, error):
    block = _qwen4_expert_block()
    block[
        "base_model.model.model.language_model.layers.1.mlp.experts.w2.lora_B.weight"
    ] = torch.randn(shape)
    with pytest.raises(ValueError, match=error):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(
            block, adapter_config={"r": 2, "target_modules": ["experts"]}
        )


def test_qwen4_import_respects_default_tying_in_recorded_layout() -> None:
    prefix = "base_model.model.model.language_model.layers.1.mlp.experts"
    block = _qwen4_expert_block()
    config = {"art_lora_layout": {"expert": "shared_outer"}}
    block[f"{prefix}.w3.lora_A.weight"] += 1
    with pytest.raises(ValueError, match="matching w1 and w3"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(block, adapter_config=config)


def test_qwen4_import_rejects_uneven_gate_up_split() -> None:
    prefix = "base_model.model.model.language_model.layers.1.mlp.experts"
    block = _qwen4_expert_block()
    block[f"{prefix}.w1.lora_B.weight"] = torch.randn(3, 4, 2)
    block[f"{prefix}.w3.lora_B.weight"] = torch.randn(3, 6, 2)
    with pytest.raises(ValueError, match="equal widths"):
        QWEN4_MOE_HANDLER.from_vllm_lora_tensors(block, adapter_config={})
