"""Unit tests for Qwen4-35B-A3B (`qwen4_moe`) handler, HC-4, PLE, QSA indexer, and PEFT codec."""

from __future__ import annotations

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


def test_qwen4_peft_codec_shared_outer_and_per_expert_roundtrip() -> None:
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
