"""Comprehensive CPU-runnable unit tests for DeepSeek-V4.1-Flash (`dsv41`) support."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from art.megatron.dsv41 import (  # noqa: E402
    DSV41_DEFAULT_TARGET_MODULES,
    DSV41_MODEL_NAMES,
    Dsv41Config,
    Dsv41ContextParallelInfo,
    Dsv41HyperConnection,
    Dsv41MhcOffloadController,
    Dsv41Model,
    EngramLayout,
    FrozenMxfp4GroupedLinear,
    HostEngramTable,
    NgramHashState,
    StaticMxfp4ScratchPool,
    apply_dsv41_model_lora,
    apply_dsv41_rope,
    apply_swiglu_with_limit,
    build_compressed_token_map,
    build_dsv41_context_parallel_profile,
    build_dsv41_prefix_tree_state,
    compute_dsv41_inv_freqs,
    compute_dsv41_rope_cos_sin,
    compute_hash_multipliers,
    dequant_block_fp8,
    dequant_mxfp4_2d,
    dequant_mxfp4_3d,
    dsv41_expected_lora_param_count,
    dsv41_from_vllm_lora_tensors,
    dsv41_to_vllm_lora_tensors,
    ensure_dsv41_bridge_registered,
    ensure_dsv41_hf_config_registered,
    export_dsv41_model_lora_state_dict,
    load_dsv41_checkpoint_into_model,
    parse_dsv41_mhc_offload_layers,
    quant_block_fp8,
    quant_mxfp4,
    select_candidate_blocks,
    should_skip_dsv41_checkpoint_key,
)
from art.megatron.dsv41.indexer import (  # noqa: E402
    ste_fp4_act_quant,
    ste_fp8_ue8m0_act_quant,
)
from art.megatron.dsv41.layer import Dsv41TransformerLayer  # noqa: E402
from art.megatron.model_support import (  # noqa: E402
    DEEPSEEK_V41_MOE_SPEC,
    default_target_modules_for_model,
    get_model_support_handler,
    get_model_support_spec,
    is_model_support_registered,
    model_supports_context_parallel,
    model_uses_expert_parallel,
)
from art.megatron.model_support.handlers.dsv41 import DSV41_HANDLER  # noqa: E402

_REF_DIR = Path(__file__).resolve().parents[2] / "scratch" / "dsv41_ref"


def _mini_dsv41_config(
    *,
    num_layers: int = 8,
    sliding_window: int = 4,
    index_topk: int = 4,
    candidate_topk_blocks: int = 2,
    candidate_block_size: int = 2,
    engram_vocab_size: int = 64,
    engram_head_dim: int = 32,
    n_routed_experts: int = 4,
) -> Dsv41Config:
    """Small deterministic DeepSeek-V4.1 config exercising ALL architectural features."""
    assert num_layers >= 8
    ratios = (0, 0, 2, 2, 1, 1, 1, 1) + (1,) * (num_layers - 8)
    return Dsv41Config(
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=16,
        o_lora_rank=16,
        o_groups=2,
        rms_norm_eps=1e-20,
        swiglu_limit=10.0,
        tie_word_embeddings=False,
        max_position_embeddings=256,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        rope_scaling_factor=4.0,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        rope_original_max_position_embeddings=32,
        n_routed_experts=n_routed_experts,
        n_shared_experts=1,
        num_experts_per_tok=2,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        sliding_window=sliding_window,
        compress_ratios=ratios,
        kv_source_layer_ids=(2, 4),
        index_source_layer_ids=(2, 4, 6),
        index_n_heads=2,
        index_head_dim=32,
        index_topk=index_topk,
        candidate_source_layer_id=4,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_layer_ids=(1, 5),
        engram_num_embeddings=(),
        engram_max_ngram_size=4,
        engram_vocab_size=engram_vocab_size,
        engram_n_heads=2,
        engram_head_dim=engram_head_dim,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=48,
        dense_block_size=32,
    )


def _init_random_dsv41_model(
    cfg: Dsv41Config,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> tuple[Dsv41Model, NgramHashState, dict[int, HostEngramTable]]:
    """Build a randomly initialized `Dsv41Model` with realistic MXFP4 experts & Engram tables."""
    torch.manual_seed(seed)
    model = Dsv41Model(cfg, dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if (
                "norm" in name
                or name.endswith(".scale")
                or name.endswith("weight")
                and param.ndim == 1
            ):
                param.fill_(1.0)
            elif (
                name.endswith(".base") or "attn_sink" in name or name.endswith(".bias")
            ):
                param.normal_(0.0, 0.05)
            else:
                param.normal_(0.0, 0.08)
        # Populate MXFP4 routed experts with non-zero quantized random weights.
        for layer in model.layers:
            dlayer = cast(Dsv41TransformerLayer, layer)
            fc1 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc1)
            fc2 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc2)
            w13 = (
                torch.randn(
                    cfg.n_routed_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size
                )
                * 0.1
            )
            p13, s13 = quant_mxfp4(w13)
            w2 = (
                torch.randn(
                    cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
                )
                * 0.1
            )
            p2, s2 = quant_mxfp4(w2)
            for e in range(cfg.n_routed_experts):
                fc1.load_expert_mxfp4(e, p13[e], s13[e])
                fc2.load_expert_mxfp4(e, p2[e], s2[e])

    token_map = (
        np.arange(cfg.vocab_size, dtype=np.int64) % cfg.engram_compressed_vocab_size
    )
    hash_state = NgramHashState(model.engram_layout, token_map)
    tables: dict[int, HostEngramTable] = {}
    for lid in cfg.engram_layer_ids:
        n_rows = model.engram_layout.num_embeddings_by_layer[lid]
        raw = torch.randn(n_rows, cfg.engram_head_dim) * 0.2
        # Row-wise per-32 FP8 + E8M0 quantization.
        groups = raw.reshape(n_rows, cfg.engram_head_dim // 32, 32)
        amax = groups.abs().amax(dim=-1).clamp_min(1e-6)
        fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
        exp = torch.ceil(torch.log2(amax / fp8_max)).clamp(-127.0, 127.0)
        scale_f32 = torch.exp2(exp)
        scale_u8 = (exp + 127.0).to(torch.uint8)
        scale_e8m0 = (
            scale_u8.view(torch.float8_e8m0fnu)
            if hasattr(torch, "float8_e8m0fnu")
            else scale_u8
        )
        q_fp8 = (
            (groups / scale_f32.unsqueeze(-1))
            .clamp(-fp8_max, fp8_max)
            .reshape(n_rows, cfg.engram_head_dim)
            .to(torch.float8_e4m3fn)
        )
        tables[lid] = HostEngramTable.from_tensors(q_fp8, scale_e8m0)
    model.attach_engram_tables(tables)
    return model, hash_state, tables


# ---------------------------------------------------------------------------
# 1. Registry, Handler, Config Parsing & HF Config Registration
# ---------------------------------------------------------------------------


def test_dsv41_registry_and_handler_contract() -> None:
    expected_model_ids = (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash",
    )
    assert DSV41_MODEL_NAMES == expected_model_ids
    assert DEEPSEEK_V41_MOE_SPEC.model_names == expected_model_ids

    for model_id in expected_model_ids:
        assert is_model_support_registered(model_id)
        spec = get_model_support_spec(model_id)
        assert spec is DEEPSEEK_V41_MOE_SPEC
        assert spec.key == "dsv41"
        assert spec.handler_key == "dsv41"
        assert spec.is_moe is True
        assert model_uses_expert_parallel(model_id) is True
        assert model_supports_context_parallel(model_id) is True

        handler = get_model_support_handler(model_id)
        assert handler is DSV41_HANDLER
        assert handler.key == "dsv41"
        assert handler.cp_supported is True
        assert (
            tuple(default_target_modules_for_model(model_id))
            == DSV41_DEFAULT_TARGET_MODULES
        )


def test_dsv41_config_parsing_and_hf_registration() -> None:
    cfg = Dsv41Config()
    assert cfg.num_hidden_layers == 40
    assert cfg.hidden_size == 5120
    assert cfg.moe_intermediate_size == 2304
    assert cfg.n_routed_experts == 384
    assert cfg.num_experts_per_tok == 6
    assert cfg.rms_norm_eps == 1e-20
    assert cfg.swiglu_limit == 10.0
    assert cfg.total_sparse_topk == 640
    assert cfg.total_sparse_topk % 64 == 0
    assert cfg.kv_source_layer_ids == (2, 8, 14, 20)
    assert cfg.index_source_layer_ids == (2, 8, 14, 20, 24, 28, 32, 36)
    assert cfg.engram_layer_ids == (1, 14)

    cp_profile = build_dsv41_context_parallel_profile(cfg)
    assert cp_profile.swa_halo_tokens == 128
    assert cp_profile.kv_source_gather_layers == (2, 8, 14, 20)
    assert cp_profile.engram_comm_layers == ()
    assert cp_profile.prefix_tree_ratios == (1, 2)

    # Verify real config.json parsing & AutoConfig registration when dsv41_ref is present.
    ensure_dsv41_hf_config_registered()
    ensure_dsv41_bridge_registered()
    if (_REF_DIR / "config.json").exists():
        from transformers import AutoConfig

        ref_cfg = Dsv41Config.from_pretrained_dir(_REF_DIR)
        assert ref_cfg.num_hidden_layers == 40
        assert len(ref_cfg.compress_ratios) == 40
        assert ref_cfg.compress_ratios[:2] == (0, 0)
        assert ref_cfg.compress_ratios[2:20] == (2,) * 18
        assert ref_cfg.compress_ratios[20:40] == (1,) * 20
        assert ref_cfg.engram_num_embeddings == (384006168, 384016682)

        auto_cfg = AutoConfig.from_pretrained(str(_REF_DIR))
        assert auto_cfg.model_type == "deepseek_v41"
        assert auto_cfg.vocab_size == 129280
        assert auto_cfg.hidden_size == 5120
        assert auto_cfg.num_hidden_layers == 40


# ---------------------------------------------------------------------------
# 2. MXFP8 Block-32/128 + 3D MXFP4 Experts + SwiGLU Limit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [32, 128])
def test_mxfp8_block_dequant_roundtrip(block_size: int) -> None:
    torch.manual_seed(0)
    w = torch.randn(96, 160) * 0.5
    q, s = quant_block_fp8(w, block_size=block_size, use_e8m0=True)
    deq = dequant_block_fp8(q, s, block_size=block_size, dtype=torch.float32)
    assert deq.shape == w.shape
    rel_err = (deq - w).abs().mean() / w.abs().mean()
    assert rel_err < 0.08


def test_mxfp4_3d_dequant_and_frozen_grouped_linear_autograd() -> None:
    torch.manual_seed(1)
    E, M, K = 4, 64, 64
    w = torch.randn(E, M, K) * 0.5
    packed, scale = quant_mxfp4(w)
    deq3 = dequant_mxfp4_3d(packed, scale, dtype=torch.float32)
    deq0 = dequant_mxfp4_2d(packed[0], scale[0], dtype=torch.float32)
    assert torch.equal(deq3[0], deq0)
    rel_err = (deq3 - w).abs().mean() / w.abs().mean()
    assert rel_err < 0.15

    # Verify FrozenMxfp4GroupedLinear matches explicit F.linear in both forward and dgrad.
    glin = FrozenMxfp4GroupedLinear(E, K, M)
    for e in range(E):
        glin.load_expert_mxfp4(e, packed[e], scale[e])
    # Calling .bfloat16() must preserve uint8/e8m0 storage!
    glin.bfloat16()
    assert glin._weight_mxfp4.dtype == torch.uint8
    assert len(list(glin.parameters())) == 0

    counts = [3, 0, 5, 2]
    x1 = torch.randn(sum(counts), K, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1, bias = glin(x1, counts)
    assert bias is None

    ref_parts = [
        F.linear(chunk, deq3[e])
        for e, chunk in enumerate(x2.split(counts, dim=0))
        if chunk.shape[0] > 0
    ]
    y2 = torch.cat(ref_parts, dim=0)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(y1)
    y1.backward(grad_out)
    y2.backward(grad_out)
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)

    # Verify StaticMxfp4ScratchPool reuses a single backing buffer across shapes.
    pool = StaticMxfp4ScratchPool()
    b1 = pool.get((4, 64, 64), device=torch.device("cpu"), dtype=torch.bfloat16)
    b2 = pool.get((4, 32, 64), device=torch.device("cpu"), dtype=torch.bfloat16)
    assert b1.data_ptr() == b2.data_ptr()


def test_swiglu_limit_clamping() -> None:
    gate = torch.tensor([[-20.0, 0.5, 25.0]])
    up = torch.tensor([[-20.0, 2.0, 25.0]])
    out = apply_swiglu_with_limit(torch.cat((gate, up), dim=-1), limit=10.0)
    expected = F.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)
    assert torch.allclose(out, expected, atol=1e-6)
    # Specifically verify gate negative values are NOT clamped from below while up IS clamped to [-10, 10].
    assert abs(out[0, 0].item() - (F.silu(torch.tensor(-20.0)) * (-10.0)).item()) < 1e-6
    assert abs(out[0, 2].item() - (F.silu(torch.tensor(10.0)) * 10.0).item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Engram: Compressed Vocab, Exact Prime Layout, POSIX shm, Zero Leakage
# ---------------------------------------------------------------------------


def test_engram_layout_primes_and_real_tokenizer() -> None:
    full_cfg = Dsv41Config()
    layout = EngramLayout.from_config(full_cfg)
    assert layout.n_hash_cols == 24
    # Exact prime bucket sums from config.json!
    assert layout.num_embeddings_by_layer[1] == 384006168
    assert layout.num_embeddings_by_layer[14] == 384016682

    # All 48 primes across both layers must be strictly disjoint.
    all_primes = [
        p
        for lid in (1, 14)
        for ngram_primes in layout.primes_by_layer[lid]
        for p in ngram_primes
    ]
    assert len(all_primes) == 48
    assert len(set(all_primes)) == 48

    # Deterministic multipliers match default_rng(10007 * layer_id).
    mults = compute_hash_multipliers((1, 14), 4, 99092)
    assert set(mults) == {1, 14}
    assert all(int(v) % 2 == 1 for arr in mults.values() for v in arr)

    # Verify real DeepSeek-V4.1 tokenizer compresses to exactly 99092 symbols!
    tok_json = _REF_DIR / "tokenizer.json"
    if tok_json.exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_json))
        token_map, compressed_vocab = build_compressed_token_map(tok)
        assert compressed_vocab == 99092
        assert token_map.shape[0] == tok.get_vocab_size(with_added_tokens=True)


def test_engram_posix_shm_lifecycle_and_zero_gpu_params() -> None:
    cfg = _mini_dsv41_config()
    model, hash_state, _ = _init_random_dsv41_model(cfg, seed=7)

    # Engram tables must NOT appear in model.named_parameters() or named_buffers()!
    param_names = {n for n, _ in model.named_parameters()}
    buf_names = {n for n, _ in model.named_buffers()}
    assert not any("engram.embed" in n for n in param_names | buf_names)

    # Test POSIX SharedMemory create -> attach -> unlink -> read -> close!
    n_rows = 128
    head_dim = 32
    w_src = torch.randn(n_rows, head_dim).to(torch.float8_e4m3fn)
    s_src = torch.full((n_rows, head_dim // 32), 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )
    owner = HostEngramTable.create_shm(n_rows, head_dim)
    try:
        owner.weight_fp8.view(torch.uint8).copy_(w_src.view(torch.uint8))
        owner.scale_e8m0.view(torch.uint8).copy_(s_src.view(torch.uint8))
        w_name, s_name = owner.shm_names
        assert w_name is not None and s_name is not None
        reader = HostEngramTable.attach_shm(w_name, s_name, n_rows, head_dim)
        # Crash-safe unlink while reader is attached.
        owner.unlink_shm()
        try:
            idx = torch.tensor([[0, 5, 17, 127]])
            w_got, s_got = reader.gather_raw(idx)
            assert torch.equal(w_got.view(torch.uint8), w_src[idx].view(torch.uint8))
            assert torch.equal(s_got.view(torch.uint8), s_src[idx].view(torch.uint8))
        finally:
            reader.close()
    finally:
        owner.close()
    del hash_state


def test_engram_packed_zero_cross_sequence_leakage_and_mask() -> None:
    cfg = _mini_dsv41_config()
    layout = EngramLayout.from_config(cfg)
    token_map = (
        np.arange(cfg.vocab_size, dtype=np.int64) % cfg.engram_compressed_vocab_size
    )
    hs = NgramHashState(layout, token_map)

    seq_a = torch.tensor([[5, 9, 12, 15, 20]])
    seq_b = torch.tensor([[7, 11, 14, 19]])
    packed = torch.cat((seq_a, seq_b), dim=1)
    gids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1]])
    pids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1]])

    h_a = hs.hash_batch(seq_a)
    h_b = hs.hash_batch(seq_b)
    h_packed = hs.hash_batch(packed, group_ids=gids, parent_ids=pids)

    for lid in cfg.engram_layer_ids:
        assert torch.equal(h_packed[lid][:, :5], h_a[lid])
        assert torch.equal(h_packed[lid][:, 5:], h_b[lid])

    # Prefix tree: [prefix (g=0, p=0), branchA (g=1, p=0), branchB (g=2, p=0)].
    prefix = torch.tensor([[3, 6, 8]])
    br_a = torch.tensor([[10, 13, 16]])
    br_b = torch.tensor([[21, 22, 23, 24]])
    tree_ids = torch.cat((prefix, br_a, br_b), dim=1)
    tree_g = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]])
    tree_p = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    h_tree = hs.hash_batch(tree_ids, group_ids=tree_g, parent_ids=tree_p)
    h_pb = hs.hash_batch(torch.cat((prefix, br_b), dim=1))
    for lid in cfg.engram_layer_ids:
        assert torch.equal(h_tree[lid][:, 6:], h_pb[lid][:, 3:])

    # Token mask (image token blocking) blocks lookbacks across masked position.
    mask = torch.tensor([[True, True, False, True, True]])
    h_masked = hs.hash_batch(seq_a, token_mask=mask)
    # Position 3 has predecessor at pos 2 masked -> differs from unmasked.
    assert not torch.equal(h_masked[1][:, 3], h_a[1][:, 3])


# ---------------------------------------------------------------------------
# 4. Exact Reference Parity (Single-Pass mHC, Dual RoPE, Candidate Blocks)
# ---------------------------------------------------------------------------


def test_dual_rope_and_inverse_rope_parity_with_complex_ref() -> None:
    inv_plain = compute_dsv41_inv_freqs(
        rope_dim=64,
        base=10000.0,
        max_position_embeddings=1048576,
        original_seq_len=0,
        rope_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        device=torch.device("cpu"),
    )
    inv_yarn = compute_dsv41_inv_freqs(
        rope_dim=64,
        base=160000.0,
        max_position_embeddings=1048576,
        original_seq_len=65536,
        rope_factor=16.0,
        beta_fast=32.0,
        beta_slow=1.0,
        device=torch.device("cpu"),
    )
    assert not torch.allclose(inv_plain, inv_yarn)

    # Compare real cos/sin RoPE against dsv41_ref view_as_complex + inverse roundtrip.
    pos = torch.arange(32).unsqueeze(0)
    cos, sin = compute_dsv41_rope_cos_sin(pos, inv_yarn)
    freqs_cis = torch.polar(torch.ones_like(cos), pos.float().unsqueeze(-1) * inv_yarn)
    x = torch.randn(1, 32, 4, 64)
    y_ours = apply_dsv41_rope(x, cos, sin, inverse=False)
    y_ref = torch.view_as_real(
        torch.view_as_complex(x.view(1, 32, 4, 32, 2)) * freqs_cis.unsqueeze(2)
    ).flatten(-2)
    assert torch.allclose(y_ours, y_ref, atol=1e-5, rtol=1e-5)

    # Inverse RoPE recovers x exactly.
    x_rec = apply_dsv41_rope(y_ours, cos, sin, inverse=True)
    assert torch.allclose(x_rec, x, atol=1e-5, rtol=1e-5)


def test_single_pass_mhc_matches_dsv41_ref_equations() -> None:
    torch.manual_seed(3)
    B, S, hc, D = 2, 5, 4, 16
    hc_mod = Dsv41HyperConnection(
        hidden_size=D, hc_mult=hc, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-20
    )
    with torch.no_grad():
        hc_mod.fn.normal_(0.0, 0.1)
        hc_mod.base.normal_(0.0, 0.1)
        hc_mod.scale.uniform_(0.5, 1.5)

    x = torch.randn(B, S, hc, D)
    sub_out = torch.randn(B, S, D)
    pre, post, comb = hc_mod.mixes(x)

    # Verify Sinkhorn doubly-stochastic rows/cols ~= 1.0.
    assert torch.allclose(comb.sum(dim=-1), torch.ones(B, S, hc), atol=1e-4)
    assert torch.allclose(comb.sum(dim=-2), torch.ones(B, S, hc), atol=1e-4)

    # Verify hc_post matches exact dsv41_ref/inference/model.py:967 formula!
    y_ours = Dsv41HyperConnection.hc_post(sub_out, x, post, comb)
    y_ref = post.unsqueeze(-1) * sub_out.unsqueeze(-2) + torch.sum(
        comb.unsqueeze(-1) * x.unsqueeze(-2), dim=2
    )
    assert torch.allclose(y_ours, y_ref, atol=1e-5, rtol=1e-5)


def test_select_candidate_blocks_pins_newest_and_respects_limit() -> None:
    # 1 query, width=24 (3 blocks of 8), topk_blocks=1 -> newest block (block 2) MUST be selected
    # even when block 0 has higher raw score!
    scores = torch.full((1, 1, 24), -10.0)
    scores[0, 0, 0] = 100.0  # block 0 has highest raw score
    compress_lens = torch.tensor(
        [[20]]
    )  # newest reachable key is 19 -> block 2 (16..23)
    cand = select_candidate_blocks(
        scores, compress_lens, candidate_topk_blocks=1, candidate_block_size=8
    )
    assert cand[0, 0, 16:24].all()
    assert not cand[0, 0, :16].any()

    # With topk_blocks=2, both block 2 (pinned) and block 0 (highest score) are selected.
    cand2 = select_candidate_blocks(
        scores, compress_lens, candidate_topk_blocks=2, candidate_block_size=8
    )
    assert cand2[0, 0, :8].all()
    assert not cand2[0, 0, 8:16].any()
    assert cand2[0, 0, 16:24].all()


# ---------------------------------------------------------------------------
# 5. Gate 2: Full-Recompute CED Autograd Parity (Layers 0..19 Encoder Grads!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offload_layers", [0, 4])
def test_full_recompute_ced_autograd_parity_with_and_without_offload(
    offload_layers: int,
) -> None:
    """Proves exact forward & gradient parity between recompute=False and recompute=True,
    including gradients flowing from Layers 4..7 back through Layer 4's `compress_kv`
    into Layers 0..3 encoder LoRA adapters, both with and without mHC offload!
    """
    cfg = _mini_dsv41_config(num_layers=8)
    model, hash_state, _ = _init_random_dsv41_model(cfg, seed=11, dtype=torch.float32)
    trainable = apply_dsv41_model_lora(model, rank=4, alpha=8.0)
    # Give lora_B non-zero init so EVERY A and B parameter receives non-zero gradient!
    with torch.no_grad():
        for p in trainable:
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    hashes = hash_state.hash_batch(input_ids)
    targets = torch.randint(0, cfg.vocab_size, (2, 16))

    # Reference pass: recompute=False
    model.zero_grad()
    logits_ref = model(input_ids, engram_hashes=hashes, recompute=False)
    loss_ref = F.cross_entropy(
        logits_ref.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    )
    loss_ref.backward()
    grads_ref = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    # Checkpointed pass: recompute=True (+ optional mHC offload)
    model.zero_grad()
    offload_ctrl = (
        Dsv41MhcOffloadController(
            num_layers=cfg.num_hidden_layers,
            offload_layers_override=offload_layers,
            min_offload_bytes=0,
        )
        if offload_layers > 0
        else None
    )
    logits_ckpt = model(
        input_ids,
        engram_hashes=hashes,
        recompute=True,
        offload_controller=offload_ctrl,
    )
    loss_ckpt = F.cross_entropy(
        logits_ckpt.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    )
    loss_ckpt.backward()
    grads_ckpt = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    assert torch.allclose(logits_ckpt, logits_ref, atol=1e-6, rtol=1e-6)
    assert set(grads_ckpt) == set(grads_ref)
    if offload_ctrl is not None:
        assert offload_ctrl.stats.total_packs == offload_layers
        assert offload_ctrl.stats.total_unpacks >= offload_layers

    # Verify EVERY encoder layer (layers 0..3) and decoder layer (4..7) + lm_head matches!
    encoder_grad_count = 0
    for name, g_ref in grads_ref.items():
        g_ck = grads_ckpt[name]
        assert torch.allclose(g_ck, g_ref, atol=1e-5, rtol=1e-5), (
            f"Gradient mismatch on {name}: max diff={(g_ck - g_ref).abs().max().item()}"
        )
        if any(f"layers.{i}." in name for i in range(4)):
            encoder_grad_count += 1
            assert g_ck.abs().max().item() > 0.0, f"Zero encoder grad on {name}"
    assert encoder_grad_count > 0


# ---------------------------------------------------------------------------
# 6. Gate 4: Packed Varlen / Prefix-Tree (1, 2) Zero Cross-Sequence Leakage
# ---------------------------------------------------------------------------


def test_packed_varlen_and_prefix_tree_zero_cross_sequence_leakage() -> None:
    # Part 1: Exact standalone == packed parity across Engram, SWA, ratio-2, ratio-1, and candidate blocks.
    cfg = _mini_dsv41_config(
        num_layers=8,
        sliding_window=4,
        index_topk=16,
        candidate_topk_blocks=8,
        candidate_block_size=2,
    )
    model, hash_state, _ = _init_random_dsv41_model(cfg, seed=19, dtype=torch.float32)
    model.eval()

    # Case A: Two independent packed sequences [seqA (odd len 7), seqB (len 8)].
    seq_a = torch.tensor([[3, 7, 11, 15, 19, 23, 27]])
    seq_b = torch.tensor([[4, 8, 12, 16, 20, 24, 28, 32]])
    packed = torch.cat((seq_a, seq_b), dim=1)
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7]])
    gids = torch.tensor([[0] * 7 + [1] * 8])
    pids = torch.tensor([[0] * 7 + [1] * 8])

    pt_state = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=gids,
        parent_ids=pids,
        sliding_window=cfg.sliding_window,
    )
    with torch.no_grad():
        logits_a = model(seq_a, engram_hashes=hash_state.hash_batch(seq_a))
        logits_b = model(seq_b, engram_hashes=hash_state.hash_batch(seq_b))
        logits_packed = model(
            packed,
            engram_hashes=hash_state.hash_batch(
                packed, group_ids=gids, parent_ids=pids
            ),
            prefix_tree=pt_state,
        )

    assert torch.allclose(logits_packed[:, :7], logits_a, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_packed[:, 7:], logits_b, atol=1e-5, rtol=1e-5)

    # Case B: Branching prefix tree [prefix (odd len 5), branchA (len 4), branchB (len 5)].
    prefix = torch.tensor([[2, 5, 9, 13, 17]])
    br_a = torch.tensor([[21, 25, 29, 33]])
    br_b = torch.tensor([[40, 41, 42, 43, 44]])
    tree_ids = torch.cat((prefix, br_a, br_b), dim=1)
    tree_pos = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 9]])
    tree_g = torch.tensor([[0] * 5 + [1] * 4 + [2] * 5])
    tree_p = torch.tensor([[0] * 5 + [0] * 4 + [0] * 5])
    tree_state = build_dsv41_prefix_tree_state(
        position_ids=tree_pos,
        group_ids=tree_g,
        parent_ids=tree_p,
        sliding_window=cfg.sliding_window,
    )
    standalone_b = torch.cat((prefix, br_b), dim=1)
    with torch.no_grad():
        logits_tree = model(
            tree_ids,
            engram_hashes=hash_state.hash_batch(
                tree_ids, group_ids=tree_g, parent_ids=tree_p
            ),
            prefix_tree=tree_state,
        )
        logits_sb = model(
            standalone_b,
            engram_hashes=hash_state.hash_batch(standalone_b),
        )
    assert torch.allclose(logits_tree[:, :5], logits_sb[:, :5], atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_tree[:, 9:], logits_sb[:, 5:], atol=1e-5, rtol=1e-5)

    # Part 2: Active top-k + candidate block pruning mutation invariance (mutating seqA / branchA
    # MUST produce zero change on seqB / branchB even under aggressive topk=4, cand_blocks=2!).
    cfg_sparse = _mini_dsv41_config(
        num_layers=8,
        sliding_window=4,
        index_topk=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    model_s, hs_s, _ = _init_random_dsv41_model(
        cfg_sparse, seed=29, dtype=torch.float32
    )
    model_s.eval()
    seq_a_alt = torch.tensor([[50, 51, 52, 53, 54, 55, 56]])
    packed_alt = torch.cat((seq_a_alt, seq_b), dim=1)
    with torch.no_grad():
        out_p1 = model_s(
            packed,
            engram_hashes=hs_s.hash_batch(packed, group_ids=gids, parent_ids=pids),
            prefix_tree=pt_state,
        )
        out_p2 = model_s(
            packed_alt,
            engram_hashes=hs_s.hash_batch(packed_alt, group_ids=gids, parent_ids=pids),
            prefix_tree=pt_state,
        )
    assert torch.allclose(out_p1[:, 7:], out_p2[:, 7:], atol=1e-5, rtol=1e-5)

    br_a_alt = torch.tensor([[60, 61, 62, 63]])
    tree_alt = torch.cat((prefix, br_a_alt, br_b), dim=1)
    with torch.no_grad():
        out_t1 = model_s(
            tree_ids,
            engram_hashes=hs_s.hash_batch(
                tree_ids, group_ids=tree_g, parent_ids=tree_p
            ),
            prefix_tree=tree_state,
        )
        out_t2 = model_s(
            tree_alt,
            engram_hashes=hs_s.hash_batch(
                tree_alt, group_ids=tree_g, parent_ids=tree_p
            ),
            prefix_tree=tree_state,
        )
    assert torch.allclose(out_t1[:, :5], out_t2[:, :5], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_t1[:, 9:], out_t2[:, 9:], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 7. Gate 3: Context Parallelism Equivalence (SWA Halo + 4-Layer Compress Gather)
# ---------------------------------------------------------------------------


def test_cp_swa_halo_and_compress_kv_gather_equivalence_cpu(tmp_path: Path) -> None:
    """Verify contiguous CP=2 (SWA left halo + KV-source all-gather + pre-sharded Engram)
    matches CP=1 forward logits and backward gradients exactly via local gloo / simulation.
    """
    cfg = _mini_dsv41_config(num_layers=8, sliding_window=4, index_topk=4)
    model, hash_state, _ = _init_random_dsv41_model(cfg, seed=23, dtype=torch.float32)
    trainable = apply_dsv41_model_lora(model, rank=4, alpha=8.0)
    with torch.no_grad():
        for p in trainable:
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    # Verify CP=1 baseline vs CP=1 with explicit cp_info (cp_size=1) first.
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    hashes = hash_state.hash_batch(input_ids)
    cp1_info = Dsv41ContextParallelInfo(
        cp_rank=0,
        cp_size=1,
        cp_group=None,
        global_seq_len=16,
        local_start=0,
        local_len=16,
    )
    with torch.no_grad():
        logits_base = model(input_ids, engram_hashes=hashes)
        logits_cp1 = model(input_ids, engram_hashes=hashes, cp_info=cp1_info)
    assert torch.allclose(logits_base, logits_cp1, atol=1e-6)

    # Also verify Engram pre-sharding slice invariance for CP=2 (zero comm!).
    for cp_rank in range(2):
        start = cp_rank * 8
        end = start + 8
        for lid in cfg.engram_layer_ids:
            assert hashes[lid][:, start:end].shape == (
                1,
                8,
                model.engram_layout.n_hash_cols,
            )

    # Verify exact 2-rank CP SWA-halo + 4-layer compress_kv gather/reduce-scatter forward & backward via torch.distributed gloo!
    import socket

    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    model.zero_grad()
    logits_ref = model(input_ids, engram_hashes=hashes)
    loss_ref = F.cross_entropy(
        logits_ref.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    )
    loss_ref.backward()
    ref_grads = {
        n: p.grad.detach().clone()
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    # Queue tensor handles can expire when workers exit before the parent
    # reads them. Persist each rank's result until after the join.
    mp.spawn(
        _cp2_gloo_worker,
        args=(2, port, cfg, model.state_dict(), input_ids, targets, hashes, tmp_path),
        nprocs=2,
        join=True,
    )
    results = [
        torch.load(tmp_path / f"{rank}.pt", weights_only=True) for rank in range(2)
    ]
    logits_cp2 = torch.cat([logits for logits, _ in results], dim=1)
    assert torch.allclose(logits_cp2, logits_ref.detach(), atol=1e-4, rtol=1e-4)

    # Sum gradients across CP ranks (average loss was scaled by 1/2 per rank) and compare to CP=1!
    for name, g_ref in ref_grads.items():
        g_cp = results[0][1][name] + results[1][1][name]
        assert torch.allclose(g_cp, g_ref, atol=1e-4, rtol=1e-4), (
            f"CP=2 grad mismatch on {name}: max diff={(g_cp - g_ref).abs().max().item()}"
        )


def _cp2_gloo_worker(
    rank: int,
    world_size: int,
    port: int,
    cfg: Dsv41Config,
    state_dict: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    hashes_global: dict[int, torch.Tensor],
    result_dir: Path,
) -> None:
    import os

    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        model, _, _ = _init_random_dsv41_model(cfg, seed=23, dtype=torch.float32)
        apply_dsv41_model_lora(model, rank=4, alpha=8.0)
        model.load_state_dict(state_dict, strict=True)

        local_len = input_ids.shape[1] // world_size
        local_start = rank * local_len
        ids_local = input_ids[:, local_start : local_start + local_len]
        tgt_local = targets[:, local_start : local_start + local_len]
        hashes_local = {
            lid: h[:, local_start : local_start + local_len]
            for lid, h in hashes_global.items()
        }
        cp_info = Dsv41ContextParallelInfo(
            cp_rank=rank,
            cp_size=world_size,
            cp_group=dist.group.WORLD,
            global_seq_len=input_ids.shape[1],
            local_start=local_start,
            local_len=local_len,
        )
        model.zero_grad()
        logits_local = model(ids_local, engram_hashes=hashes_local, cp_info=cp_info)
        # Scale local CE sum by total global tokens (16) so sum of per-rank losses == global mean CE!
        loss_local = F.cross_entropy(
            logits_local.reshape(-1, cfg.vocab_size),
            tgt_local.reshape(-1),
            reduction="sum",
        ) / float(input_ids.numel())
        loss_local.backward()
        grads = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        torch.save((logits_local.detach(), grads), result_dir / f"{rank}.pt")
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 8. Gate 5: Exact Tinker LoRA Contract (108,821,760/rank) + PEFT Codec + R3 uint16
# ---------------------------------------------------------------------------


def test_exact_tinker_lora_param_count_108821760_per_rank() -> None:
    full_cfg = Dsv41Config()
    b1 = dsv41_expected_lora_param_count(full_cfg, rank=1)
    assert b1["attn"] == 1_013_760
    assert b1["shared_experts"] == 890_880
    assert b1["routed_experts"] == 106_782_720
    assert b1["mlp"] == 107_673_600
    assert b1["unembed"] == 134_400
    assert b1["total"] == 108_821_760

    b32 = dsv41_expected_lora_param_count(full_cfg, rank=32)
    assert b32["total"] == 108_821_760 * 32 == 3_482_296_320

    # Opt-in wq_b and wo_a are OFF by default and strictly increase attn count when enabled.
    b_opt = dsv41_expected_lora_param_count(
        full_cfg,
        rank=1,
        target_modules=(*DSV41_DEFAULT_TARGET_MODULES, "wq_b", "wo_a"),
    )
    assert b_opt["attn"] > b1["attn"]


def test_all_7_lora_module_types_receive_nonzero_grads_and_peft_codec_roundtrip() -> (
    None
):
    cfg = _mini_dsv41_config(num_layers=8)
    model, hash_state, _ = _init_random_dsv41_model(cfg, seed=31, dtype=torch.float32)
    rank = 4
    trainable = apply_dsv41_model_lora(model, rank=rank, alpha=8.0)

    # Exact attached trainable parameter count must match formula!
    actual_params = sum(p.numel() for p in trainable)
    expected_params = dsv41_expected_lora_param_count(cfg, rank=rank)["total"]
    assert actual_params == expected_params

    # Non-zero init on B so both A and B receive non-zero grads on first step.
    with torch.no_grad():
        for p in trainable:
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    hashes = hash_state.hash_batch(input_ids)
    logits = model(input_ids, engram_hashes=hashes)
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    loss.backward()

    # Verify all 7 default target module families got non-zero gradients!
    grad_families = {
        "wq_a": 0,
        "wkv": 0,
        "wo_b": 0,
        "shared_experts": 0,
        "experts.linear_fc1": 0,
        "experts.linear_fc2": 0,
        "lm_head_lora": 0,
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing grad on {name}"
        if p.grad.abs().max().item() > 0:
            for fam in grad_families:
                if fam in name:
                    grad_families[fam] += 1
    for fam, count in grad_families.items():
        assert count > 0, f"No non-zero gradients recorded for module family {fam}"

    # Verify canonical vLLM v0.33.0 (`DeepseekV41LLMForCausalLM`) PEFT keys & roundtrip!
    peft_3d = export_dsv41_model_lora_state_dict(model)
    assert "base_model.model.lm_head.lora_A.weight" in peft_3d
    assert "base_model.model.model.layers.0.attn.wq_a.lora_A.weight" in peft_3d
    assert "base_model.model.model.layers.0.attn.wkv.lora_A.weight" in peft_3d
    assert "base_model.model.model.layers.0.attn.wo_b.lora_A.weight" in peft_3d
    assert (
        "base_model.model.model.layers.0.ffn.shared_experts.w1.lora_A.weight" in peft_3d
    )
    assert (
        "base_model.model.model.layers.0.ffn.shared_experts.w3.lora_A.weight" in peft_3d
    )
    assert (
        "base_model.model.model.layers.0.ffn.shared_experts.down_proj.lora_A.weight"
        in peft_3d
    )
    assert "base_model.model.model.layers.0.ffn.experts.w1.lora_A.weight" in peft_3d
    assert peft_3d[
        "base_model.model.model.layers.0.ffn.experts.w1.lora_A.weight"
    ].shape == (
        1,
        rank,
        cfg.hidden_size,
    )
    assert peft_3d[
        "base_model.model.model.layers.0.ffn.experts.w1.lora_B.weight"
    ].shape == (
        cfg.n_routed_experts,
        cfg.moe_intermediate_size,
        rank,
    )
    assert peft_3d[
        "base_model.model.model.layers.0.ffn.experts.w2.lora_B.weight"
    ].shape == (
        1,
        cfg.hidden_size,
        rank,
    )

    cfg_dict = {
        "r": rank,
        "lora_alpha": 8,
        "target_modules": list(DSV41_DEFAULT_TARGET_MODULES),
    }
    art_split = dsv41_from_vllm_lora_tensors(peft_3d, adapter_config=cfg_dict)
    assert (
        "base_model.model.model.layers.0.ffn.experts.0.gate_proj.lora_A.weight"
        in art_split
    )
    # Default export emits the canonical vllm:v0.33.0 VL wrapper prefix (`language_model.*`),
    # matching Stark's `peft_codec.py`, and round-trips cleanly back through `dsv41_from_vllm_lora_tensors`.
    exported_vl, _ = dsv41_to_vllm_lora_tensors(art_split, adapter_config=cfg_dict)
    assert (
        "base_model.model.language_model.model.layers.0.attn.wq_a.lora_A.weight"
        in exported_vl
    )
    assert "base_model.model.language_model.lm_head.lora_A.weight" in exported_vl
    reimported_from_vl = dsv41_from_vllm_lora_tensors(
        exported_vl, adapter_config=cfg_dict
    )
    assert set(reimported_from_vl) == set(art_split)
    for k, expected in art_split.items():
        assert torch.equal(reimported_from_vl[k], expected), (
            f"VL roundtrip mismatch on {k}"
        )

    restored_3d_text, _ = dsv41_to_vllm_lora_tensors(
        art_split, adapter_config={**cfg_dict, "language_model_only": True}
    )
    assert set(restored_3d_text) == set(peft_3d)
    for k, expected in peft_3d.items():
        assert torch.equal(restored_3d_text[k], expected), (
            f"Text roundtrip mismatch on {k}"
        )

    # Also verify legacy alias normalization (`self_attn`/`mlp`/`w2`/`gate_proj`/`up_proj`)!
    legacy_tensors = {
        "base_model.model.model.layers.0.self_attn.wq_a.lora_A.weight": peft_3d[
            "base_model.model.model.layers.0.attn.wq_a.lora_A.weight"
        ],
        "base_model.model.model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight": peft_3d[
            "base_model.model.model.layers.0.ffn.shared_experts.w1.lora_A.weight"
        ],
        "base_model.model.model.layers.0.mlp.shared_experts.up_proj.lora_A.weight": peft_3d[
            "base_model.model.model.layers.0.ffn.shared_experts.w3.lora_A.weight"
        ],
        "base_model.model.model.layers.0.mlp.shared_experts.w2.lora_A.weight": peft_3d[
            "base_model.model.model.layers.0.ffn.shared_experts.down_proj.lora_A.weight"
        ],
        "base_model.model.model.layers.0.mlp.experts.w1.lora_A.weight": peft_3d[
            "base_model.model.model.layers.0.ffn.experts.w1.lora_A.weight"
        ],
        "base_model.model.lm_head.lora_A.weight": peft_3d[
            "base_model.model.lm_head.lora_A.weight"
        ],
    }
    norm_vl, _ = dsv41_to_vllm_lora_tensors(legacy_tensors, adapter_config=cfg_dict)
    assert (
        "base_model.model.language_model.model.layers.0.attn.wq_a.lora_A.weight"
        in norm_vl
    )
    assert (
        "base_model.model.language_model.model.layers.0.ffn.shared_experts.w1.lora_A.weight"
        in norm_vl
    )
    assert (
        "base_model.model.language_model.model.layers.0.ffn.shared_experts.w3.lora_A.weight"
        in norm_vl
    )
    assert (
        "base_model.model.language_model.model.layers.0.ffn.shared_experts.down_proj.lora_A.weight"
        in norm_vl
    )
    assert (
        "base_model.model.language_model.model.layers.0.ffn.experts.w1.lora_A.weight"
        in norm_vl
    )
    assert "base_model.model.language_model.lm_head.lora_A.weight" in norm_vl

    norm_text, _ = dsv41_to_vllm_lora_tensors(
        legacy_tensors,
        adapter_config={**cfg_dict, "language_model_only": True},
    )
    assert "base_model.model.model.layers.0.attn.wq_a.lora_A.weight" in norm_text
    assert (
        "base_model.model.model.layers.0.ffn.shared_experts.down_proj.lora_A.weight"
        in norm_text
    )
    assert "base_model.model.model.layers.0.ffn.experts.w1.lora_A.weight" in norm_text


def test_uint16_r3_routing_replay_with_384_experts() -> None:
    """Verify uint16 route recording & replay handles 384 experts (> uint8 max 255)."""
    from art.megatron.dsv41.layer import Dsv41Router

    torch.manual_seed(5)
    router = Dsv41Router(
        hidden_size=32,
        num_experts=384,
        topk=6,
        routed_scaling_factor=1.5,
        norm_topk_prob=True,
        rms_norm_eps=1e-20,
        dtype=torch.float32,
    )
    x = torch.randn(16, 32)
    router.enable_route_recording(True)
    w1, idx1 = router(x)
    recorded = router.recorded_routes_uint16
    assert recorded is not None
    assert recorded.dtype == torch.uint16
    assert recorded.shape == (16, 6)
    assert int(recorded.to(torch.int32).max().item()) >= 256  # exercises uint16 > 255!

    # Mutate router bias drastically, then replay recorded uint16 routes -> MUST match idx1 & w1!
    with torch.no_grad():
        router.bias.normal_(0.0, 50.0)
    router.enable_route_recording(False)
    router.set_replay_routes(recorded)
    w2, idx2 = router(x)
    assert torch.equal(idx2, idx1)
    assert torch.allclose(w2, w1, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. Direct Streaming Safetensors Loader (EP=1 & EP=2) + Fake-Quant + Offload Policy
# ---------------------------------------------------------------------------


def test_direct_streaming_safetensors_loader_and_ep_slicing(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    cfg = _mini_dsv41_config(num_layers=8, n_routed_experts=4)
    src_model, hash_state, src_tables = _init_random_dsv41_model(
        cfg, seed=77, dtype=torch.bfloat16
    )

    # Save a synthetic sharded DeepSeek-V4.1 safetensors checkpoint (MXFP8 dense + MXFP4 experts + Engram + skipped vision/mtp keys).
    shard0: dict[str, torch.Tensor] = {
        "embed.weight": src_model.embed.weight.detach().cpu(),
        "norm.weight": src_model.norm.weight.detach().cpu(),
        "head.weight": src_model.output_layer.weight.detach().cpu(),
        # Stage 2 / MTP keys that MUST be skipped in Stage 1!
        "vision.patch_embed.weight": torch.zeros(4, 4),
        "aligner.proj.weight": torch.zeros(4, 4),
        "image_start": torch.zeros(4),
        "mtp.0.weight": torch.zeros(4, 4),
    }
    shard1: dict[str, torch.Tensor] = {}

    for lid, layer in enumerate(src_model.layers):
        dlayer = cast(Dsv41TransformerLayer, layer)
        lp = f"layers.{lid}"
        shard0[f"{lp}.attn_norm.weight"] = dlayer.attn_norm.weight.detach().cpu()
        shard0[f"{lp}.ffn_norm.weight"] = dlayer.ffn_norm.weight.detach().cpu()
        shard0[f"{lp}.hc_attn_fn"] = dlayer.hc_attn.fn.detach().cpu()
        shard0[f"{lp}.hc_attn_base"] = dlayer.hc_attn.base.detach().cpu()
        shard0[f"{lp}.hc_attn_scale"] = dlayer.hc_attn.scale.detach().cpu()
        shard0[f"{lp}.hc_ffn_fn"] = dlayer.hc_ffn.fn.detach().cpu()
        shard0[f"{lp}.hc_ffn_base"] = dlayer.hc_ffn.base.detach().cpu()
        shard0[f"{lp}.hc_ffn_scale"] = dlayer.hc_ffn.scale.detach().cpu()
        shard0[f"{lp}.attn.attn_sink"] = dlayer.self_attention.attn_sink.detach().cpu()
        shard0[f"{lp}.attn.q_norm.weight"] = (
            dlayer.self_attention.q_norm_weight.detach().cpu()
        )
        shard0[f"{lp}.attn.kv_norm.weight"] = (
            dlayer.self_attention.kv_norm_weight.detach().cpu()
        )

        for proj in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            w = getattr(dlayer.self_attention, proj).weight.detach().cpu()
            q, s = quant_block_fp8(w, block_size=32, use_e8m0=True)
            shard0[f"{lp}.attn.{proj}.weight"] = q
            shard0[f"{lp}.attn.{proj}.scale"] = s

        if dlayer.self_attention.compressor is not None:
            comp = dlayer.self_attention.compressor
            shard0[f"{lp}.attn.compressor.wkv.weight"] = comp.wkv.weight.detach().cpu()
            if comp.wgate is not None:
                shard0[f"{lp}.attn.compressor.wgate.weight"] = (
                    comp.wgate.weight.detach().cpu()
                )
            shard0[f"{lp}.attn.compressor.norm.weight"] = (
                comp.norm_weight.detach().cpu()
            )

        if dlayer.self_attention.indexer is not None:
            idxr = dlayer.self_attention.indexer
            q, s = quant_block_fp8(
                idxr.wq_b.weight.detach().cpu(), block_size=32, use_e8m0=True
            )
            shard0[f"{lp}.attn.indexer.wq_b.weight"] = q
            shard0[f"{lp}.attn.indexer.wq_b.scale"] = s
            shard0[f"{lp}.attn.indexer.weights_proj.weight"] = (
                idxr.weights_proj.weight.detach().cpu()
            )
            if idxr.wk is not None and idxr.k_norm_weight is not None:
                shard0[f"{lp}.attn.indexer.wk.weight"] = idxr.wk.weight.detach().cpu()
                shard0[f"{lp}.attn.indexer.k_norm.weight"] = (
                    idxr.k_norm_weight.detach().cpu()
                )

        if dlayer.engram is not None:
            q, s = quant_block_fp8(
                dlayer.engram.wkv.weight.detach().cpu(), block_size=32, use_e8m0=True
            )
            shard0[f"{lp}.engram.wkv.weight"] = q
            shard0[f"{lp}.engram.wkv.scale"] = s
            shard0[f"{lp}.engram.q_weight"] = dlayer.engram.q_weight.detach().cpu()
            shard0[f"{lp}.engram.k_weight"] = dlayer.engram.k_weight.detach().cpu()
            shard1[f"{lp}.engram.embed.weight"] = src_tables[lid].weight_fp8.clone()
            shard1[f"{lp}.engram.embed.scale"] = src_tables[lid].scale_e8m0.clone()

        shard0[f"{lp}.ffn.gate.weight"] = dlayer.mlp.router.weight.detach().cpu()
        shard0[f"{lp}.ffn.gate.bias"] = dlayer.mlp.router.bias.detach().cpu()
        shard0[f"{lp}.ffn.gate.bias_vl"] = torch.zeros(cfg.n_routed_experts)
        for proj in ("w1", "w2", "w3"):
            w = getattr(dlayer.mlp.shared_experts, proj).weight.detach().cpu()
            q, s = quant_block_fp8(w, block_size=32, use_e8m0=True)
            shard0[f"{lp}.ffn.shared_experts.{proj}.weight"] = q
            shard0[f"{lp}.ffn.shared_experts.{proj}.scale"] = s

        fc1 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc1)
        fc2 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc2)
        inter = cfg.moe_intermediate_size
        for e in range(cfg.n_routed_experts):
            shard1[f"{lp}.ffn.experts.{e}.w1.weight"] = (
                fc1._weight_mxfp4[e, :inter].view(torch.int8).clone()
            )
            shard1[f"{lp}.ffn.experts.{e}.w1.scale"] = fc1._scale_e8m0[
                e, :inter
            ].clone()
            shard1[f"{lp}.ffn.experts.{e}.w3.weight"] = (
                fc1._weight_mxfp4[e, inter:].view(torch.int8).clone()
            )
            shard1[f"{lp}.ffn.experts.{e}.w3.scale"] = fc1._scale_e8m0[
                e, inter:
            ].clone()
            shard1[f"{lp}.ffn.experts.{e}.w2.weight"] = (
                fc2._weight_mxfp4[e].view(torch.int8).clone()
            )
            shard1[f"{lp}.ffn.experts.{e}.w2.scale"] = fc2._scale_e8m0[e].clone()

    save_file(shard0, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(tmp_path / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard0}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    assert should_skip_dsv41_checkpoint_key("vision.patch_embed.weight")
    assert should_skip_dsv41_checkpoint_key("aligner.proj.weight")
    assert should_skip_dsv41_checkpoint_key("image_start")
    assert should_skip_dsv41_checkpoint_key("mtp.0.weight")
    assert not should_skip_dsv41_checkpoint_key("layers.0.attn.wq_a.weight")

    # Stream-load EP=2 rank 1 (local experts 2, 3) and verify exact MXFP4 match!
    dst_ep1 = Dsv41Model(
        cfg, num_local_experts=2, expert_offset=2, dtype=torch.bfloat16
    )
    summary, loaded_tables = load_dsv41_checkpoint_into_model(
        dst_ep1, tmp_path, ep_rank=1, ep_size=2, load_engram=True, use_engram_shm=False
    )
    assert summary.skipped_keys == 4
    assert summary.loaded_engram_tables == 2
    assert summary.loaded_mxfp4_expert_tensors == cfg.num_hidden_layers * 2 * 3
    src_fc1 = cast(
        FrozenMxfp4GroupedLinear,
        cast(Dsv41TransformerLayer, src_model.layers[0]).mlp.experts.linear_fc1,
    )
    dst_fc1 = cast(
        FrozenMxfp4GroupedLinear,
        cast(Dsv41TransformerLayer, dst_ep1.layers[0]).mlp.experts.linear_fc1,
    )
    assert torch.equal(dst_fc1._weight_mxfp4[0], src_fc1._weight_mxfp4[2])
    assert torch.equal(dst_fc1._weight_mxfp4[1], src_fc1._weight_mxfp4[3])
    assert len(loaded_tables) == 2
    del hash_state


def test_ste_fake_quant_gradients_and_mhc_offload_policy() -> None:
    x = torch.randn(2, 8, 64, requires_grad=True)
    y1 = ste_fp8_ue8m0_act_quant(x, block_size=32)
    y2 = ste_fp4_act_quant(y1, block_size=16, scale_fmt="e4m3fn")
    y2.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, torch.ones_like(x))

    # Verify default H200 (141 GiB -> K=24) vs B300 (288 GiB -> K=12) + short-microbatch gate.
    assert (
        parse_dsv41_mhc_offload_layers(
            40, raw="auto", is_cuda=True, gpu_total_bytes=141 * 1024**3
        )
        == 24
    )
    assert (
        parse_dsv41_mhc_offload_layers(
            40, raw="auto", is_cuda=True, gpu_total_bytes=288 * 1024**3
        )
        == 12
    )
    assert parse_dsv41_mhc_offload_layers(40, raw="0", is_cuda=True) == 0

    ctrl = Dsv41MhcOffloadController(num_layers=40, min_offload_bytes=64 * 1024**2)
    # Short microbatch (< 64 MiB) dynamically gates to 0!
    assert ctrl.resolve_offload_layers(is_cuda=True, hidden_bytes=1024) == frozenset()
    assert ctrl.stats.short_microbatch_skips == 1
    assert not math.isnan(float(y2.sum().item()))


# ---------------------------------------------------------------------------
# 10. Regression Tests for Live GPU Verification Fixes
# ---------------------------------------------------------------------------


def test_compressor_per_channel_wgate_shape_and_forward() -> None:
    """Real DeepSeek-V4.1-Flash checkpoint stores `compressor.wgate.weight` as `(head_dim, hidden_size)`."""
    from art.megatron.dsv41.attention import Dsv41Compressor

    comp_r2 = Dsv41Compressor(
        hidden_size=64,
        head_dim=32,
        compress_ratio=2,
        rms_norm_eps=1e-20,
        dtype=torch.float32,
    )
    assert comp_r2.wgate is not None
    assert tuple(comp_r2.wgate.weight.shape) == (32, 64)
    x = torch.randn(2, 10, 64, requires_grad=True)
    y = comp_r2(x)
    assert tuple(y.shape) == (2, 5, 32)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    comp_r1 = Dsv41Compressor(
        hidden_size=64,
        head_dim=32,
        compress_ratio=1,
        rms_norm_eps=1e-20,
        dtype=torch.float32,
    )
    assert comp_r1.wgate is None


def test_chunked_sparse_mqa_forward_and_backward_matches_reference() -> None:
    """`_ChunkedSparseMqaFn` (SM120 fallback) must match `_sparse_attn_reference` in fwd & bwd."""
    from art.megatron.dsv41.attention import (
        _ChunkedSparseMqaFn,
        _sparse_attn_reference,
    )

    torch.manual_seed(7)
    q1 = torch.randn(1, 19, 4, 32, requires_grad=True)
    kv1 = torch.randn(1, 24, 32, requires_grad=True)
    sink1 = torch.randn(4, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    kv2 = kv1.detach().clone().requires_grad_(True)
    sink2 = sink1.detach().clone().requires_grad_(True)

    topk = torch.randint(0, 24, (1, 19, 8), dtype=torch.int32)
    topk[:, :3, 4:] = -1  # exercise causal -1 sentinel padding
    sm_scale = 32**-0.5

    out_ref = _sparse_attn_reference(q1, kv1, sink1, topk, sm_scale)
    out_chk = cast(
        torch.Tensor, _ChunkedSparseMqaFn.apply(q2, kv2, sink2, topk, sm_scale, 7)
    )
    assert torch.allclose(out_chk, out_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_chk.backward(g)
    assert q1.grad is not None and q2.grad is not None
    assert kv1.grad is not None and kv2.grad is not None
    assert sink1.grad is not None and sink2.grad is not None
    assert torch.allclose(q2.grad, q1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(kv2.grad, kv1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sink2.grad, sink1.grad, atol=1e-5, rtol=1e-5)


def test_candidate_block_indices_sorted_ascending_matches_dense_mask() -> None:
    """`select_candidate_block_indices` must match `select_candidate_blocks` even under score ties."""
    from art.megatron.dsv41.indexer import (
        Dsv41Indexer,
        select_candidate_block_indices,
        select_candidate_blocks,
    )

    torch.manual_seed(11)
    B, S, W = 1, 20, 64
    block_size = 4
    topk_blocks = 5
    scores = torch.randn(B, S, W)
    # Introduce deliberate exact score ties across distant blocks!
    scores[:, :, 0:4] = 1.5
    scores[:, :, 16:20] = 1.5
    scores[:, :, 32:36] = 1.5
    comp_lens = torch.arange(1, S + 1).unsqueeze(0).clamp(max=W)
    scores = scores.masked_fill(
        torch.arange(W).view(1, 1, W) >= comp_lens.unsqueeze(-1), float("-inf")
    )

    dense_mask = select_candidate_blocks(scores, comp_lens, topk_blocks, block_size)
    cand_idx = select_candidate_block_indices(
        scores, comp_lens, topk_blocks, block_size
    )
    # Verify ascending order on valid block indices.
    valid = cand_idx >= 0
    for s in range(S):
        row = cand_idx[0, s][valid[0, s]].tolist()
        assert row == sorted(row)

    # Verify compact-candidate select_topk matches dense-mask select_topk identically!
    indexer = Dsv41Indexer(
        layer_id=24,
        hidden_size=32,
        q_lora_rank=16,
        head_dim=16,
        n_heads=4,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=8,
        owns_k=False,
        produces_candidates=False,
        uses_candidates=True,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=block_size,
        dtype=torch.float32,
    )
    x = torch.randn(B, S, 32)
    qr = torch.randn(B, S, 16)
    k_all = torch.randn(B, W, 16)
    cos = torch.ones(B, S, 4)
    sin = torch.zeros(B, S, 4)
    idx_dense, _ = indexer.select_topk(
        x=x,
        qr=qr,
        index_k=k_all,
        q_cos=cos,
        q_sin=sin,
        compress_lens=comp_lens,
        visible_mask=None,
        candidates_in=dense_mask,
    )
    idx_compact, _ = indexer.select_topk(
        x=x,
        qr=qr,
        index_k=k_all,
        q_cos=cos,
        q_sin=sin,
        compress_lens=comp_lens,
        visible_mask=None,
        candidates_in=cand_idx,
    )
    assert torch.equal(idx_compact, idx_dense)


def test_chunked_mhc_autograd_matches_eager_fp32() -> None:
    """Chunked `_HcMixProjFn`, `_HcPreFn`, and `_HcPostFn` match eager FP32 fwd & bwd."""
    from art.megatron.dsv41.layer import _HcMixProjFn, _HcPostFn, _HcPreFn

    torch.manual_seed(17)
    x1 = torch.randn(2, 13, 4, 32, requires_grad=True)
    fn1 = torch.randn(24, 128, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    fn2 = fn1.detach().clone().requires_grad_(True)
    y1 = cast(torch.Tensor, _HcMixProjFn.apply(x1, fn1, 1e-20))
    flat = x2.reshape(2, 13, 128)
    y2 = F.linear(flat, fn2) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
    assert x1.grad is not None and x2.grad is not None
    assert fn1.grad is not None and fn2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fn1.grad, fn2.grad, atol=1e-5, rtol=1e-5)

    p1 = torch.randn(2, 13, 4, requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    xa = torch.randn(2, 13, 4, 32, requires_grad=True)
    xb = xa.detach().clone().requires_grad_(True)
    yp1 = cast(torch.Tensor, _HcPreFn.apply(xa, p1))
    yp2 = (p2.unsqueeze(-1) * xb).sum(dim=-2)
    gp = torch.randn_like(yp1)
    yp1.backward(gp)
    yp2.backward(gp)
    assert torch.allclose(yp1, yp2, atol=1e-5, rtol=1e-5)
    assert xa.grad is not None and xb.grad is not None
    assert p1.grad is not None and p2.grad is not None
    assert torch.allclose(xa.grad, xb.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)

    s1 = torch.randn(2, 13, 32, requires_grad=True)
    s2 = s1.detach().clone().requires_grad_(True)
    r1 = torch.randn(2, 13, 4, 32, requires_grad=True)
    r2 = r1.detach().clone().requires_grad_(True)
    po1 = torch.randn(2, 13, 4, requires_grad=True)
    po2 = po1.detach().clone().requires_grad_(True)
    c1 = torch.randn(2, 13, 4, 4, requires_grad=True)
    c2 = c1.detach().clone().requires_grad_(True)
    yo1 = cast(torch.Tensor, _HcPostFn.apply(s1, r1, po1, c1))
    yo2 = po2.unsqueeze(-1) * s2.unsqueeze(-2) + torch.matmul(c2.transpose(-1, -2), r2)
    go = torch.randn_like(yo1)
    yo1.backward(go)
    yo2.backward(go)
    assert torch.allclose(yo1, yo2, atol=1e-5, rtol=1e-5)
    assert s1.grad is not None and s2.grad is not None
    assert r1.grad is not None and r2.grad is not None
    assert po1.grad is not None and po2.grad is not None
    assert c1.grad is not None and c2.grad is not None
    assert torch.allclose(s1.grad, s2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(r1.grad, r2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(po1.grad, po2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c1.grad, c2.grad, atol=1e-5, rtol=1e-5)


def test_mhc_offload_session_no_id_reuse_aliasing() -> None:
    """Offload session matches active boundary by object identity, preventing id() reuse bugs."""
    from art.megatron.dsv41.layer import Dsv41MhcOffloadController, _OffloadHandle

    ctrl = Dsv41MhcOffloadController(num_layers=4, offload_layers_override=3)
    with ctrl.checkpointed_forward_scope(is_cuda=False) as session:
        assert session is not None
        t1 = torch.full((1, 4, 4, 8), 1.0)
        session.register_boundary(1, t1)
        h1 = session.pack_hook(t1)
        assert isinstance(h1, _OffloadHandle)
        # Re-packing the same active boundary returns the same handle without double copy.
        assert session.pack_hook(t1) is h1
        session.clear_boundary()
        # Free t1 and allocate fresh tensors that may reuse its Python id().
        del t1
        for val in (2.0, 3.0, 4.0):
            other = torch.full((1, 4, 4, 8), val)
            packed = session.pack_hook(other)
            assert packed is other
        # Original handle for layer 1 must still unpack exact 1.0 values!
        unpacked = session.unpack_hook(h1)
        assert torch.equal(unpacked, torch.full((1, 4, 4, 8), 1.0))


def test_chunked_swiglu_with_limit_and_probs_matches_eager_fp32() -> None:
    """Chunked `_SwiGLUWithLimitFn` matches eager FP32 fwd & bwd including clamp boundaries."""
    from art.megatron.dsv41.mxfp4_experts import apply_swiglu_with_limit

    torch.manual_seed(41)
    # Include values well above +limit and below -limit to exercise clamp subgradients.
    x1 = (torch.randn(19, 32) * 12.0).requires_grad_(True)
    p1 = torch.rand(19, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    p2 = p1.detach().clone().requires_grad_(True)

    y1 = apply_swiglu_with_limit(x1, limit=7.0, probs=p1)
    g2, u2 = x2.chunk(2, dim=-1)
    y2 = F.silu(g2.float().clamp(max=7.0)) * u2.float().clamp(-7.0, 7.0)
    y2 = (y2 * p2.float().unsqueeze(-1)).to(x2.dtype)

    grad = torch.randn_like(y1)
    y1.backward(grad)
    y2.backward(grad)
    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
    assert x1.grad is not None and x2.grad is not None
    assert p1.grad is not None and p2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)


def test_grouped_expert_lora_inplace_add_matches_eager_autograd() -> None:
    """Zero-extra-copy FC1/FC2 grouped expert LoRA matches naive eager fwd & bwd."""
    from art.megatron.dsv41.lora import (
        Dsv41SharedOuterExpertFC1LoRA,
        Dsv41SharedOuterExpertFC2LoRA,
    )
    from art.megatron.dsv41.mxfp4_experts import (
        FrozenMxfp4ColumnParallelGroupedLinear,
        FrozenMxfp4RowParallelGroupedLinear,
        quant_mxfp4,
    )

    torch.manual_seed(99)
    E, D, I, r = 4, 64, 32, 4
    counts = [3, 0, 5, 2]
    N = sum(counts)
    fc1_base = FrozenMxfp4ColumnParallelGroupedLinear(
        num_gemms=E, input_size=D, output_size=2 * I
    )
    fc2_base = FrozenMxfp4RowParallelGroupedLinear(
        num_gemms=E, input_size=I, output_size=D
    )
    for e in range(E):
        p1, s1 = quant_mxfp4(torch.randn(2 * I, D))
        fc1_base.load_expert_mxfp4(e, p1, s1)
        p2, s2 = quant_mxfp4(torch.randn(D, I))
        fc2_base.load_expert_mxfp4(e, p2, s2)

    for layout in ("shared_outer", "per_expert"):
        fc1 = Dsv41SharedOuterExpertFC1LoRA(
            adapter_model_prefix="m",
            linear_fc1=fc1_base,
            num_local_experts=E,
            rank=r,
            alpha=8.0,  # non-unit scale = 2.0
            expert_layout=layout,
            dtype=torch.float32,
        )
        fc2 = Dsv41SharedOuterExpertFC2LoRA(
            adapter_model_prefix="m",
            linear_fc2=fc2_base,
            num_local_experts=E,
            rank=r,
            alpha=8.0,
            expert_layout=layout,
            dtype=torch.float32,
        )
        with torch.no_grad():
            fc1.w1_B.normal_(0.0, 0.2)
            fc1.w3_B.normal_(0.0, 0.2)
            fc2.w2_B.normal_(0.0, 0.2)

        x1 = torch.randn(N, D, requires_grad=True)
        out1, _ = fc1(x1, counts)
        out2, _ = fc2(out1[:, :I], counts)
        g_out = torch.randn_like(out2)
        out2.backward(g_out)

        # Compare against explicit naive eager reference.
        x_ref = x1.detach().clone().requires_grad_(True)
        w1_A = fc1.w1_A.detach().clone().requires_grad_(True)
        w3_A = fc1.w3_A.detach().clone().requires_grad_(True)
        w1_B = fc1.w1_B.detach().clone().requires_grad_(True)
        w3_B = fc1.w3_B.detach().clone().requires_grad_(True)
        w2_A = fc2.w2_A.detach().clone().requires_grad_(True)
        w2_B = fc2.w2_B.detach().clone().requires_grad_(True)

        base1, _ = fc1_base(x_ref, counts)
        d1_parts = []
        for e, chunk in enumerate(x_ref.split(counts, dim=0)):
            if chunk.shape[0] == 0:
                continue
            a1 = w1_A[0] if layout == "shared_outer" else w1_A[e]
            a3 = w3_A[0] if layout == "shared_outer" else w3_A[e]
            g = (chunk @ a1.t()) @ w1_B[e].t()
            u = (chunk @ a3.t()) @ w3_B[e].t()
            d1_parts.append(torch.cat((g, u), dim=-1) * 2.0)
        ref_fc1 = base1 + torch.cat(d1_parts, dim=0)

        base2, _ = fc2_base(ref_fc1[:, :I], counts)
        d2_parts = []
        for e, chunk in enumerate(ref_fc1[:, :I].split(counts, dim=0)):
            if chunk.shape[0] == 0:
                continue
            b2 = w2_B[0] if layout == "shared_outer" else w2_B[e]
            d2_parts.append(((chunk @ w2_A[e].t()) @ b2.t()) * 2.0)
        ref_out = base2 + torch.cat(d2_parts, dim=0)
        ref_out.backward(g_out)

        assert torch.allclose(out2, ref_out, atol=1e-4, rtol=1e-4)
        for p_got, p_ref in (
            (x1, x_ref),
            (fc1.w1_A, w1_A),
            (fc1.w3_A, w3_A),
            (fc1.w1_B, w1_B),
            (fc1.w3_B, w3_B),
            (fc2.w2_A, w2_A),
            (fc2.w2_B, w2_B),
        ):
            assert p_got.grad is not None and p_ref.grad is not None
            assert torch.allclose(p_got.grad, p_ref.grad, atol=1e-4, rtol=1e-4)


def test_moe_bounded_expert_chunking_matches_unchunked_autograd() -> None:
    """`_run_experts_bounded` chunked+checkpointed path matches unchunked fwd & bwd."""
    from art.megatron.dsv41.layer import Dsv41Model, Dsv41TransformerLayer
    from art.megatron.dsv41.lora import apply_dsv41_model_lora

    torch.manual_seed(123)
    cfg = Dsv41Config(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=16,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=6,
        n_shared_experts=1,
        num_experts_per_tok=2,
        sliding_window=8,
        compress_ratios=(0, 0),
        kv_source_layer_ids=(),
        index_source_layer_ids=(),
        engram_layer_ids=(),
        engram_num_embeddings=(),
    )
    model = Dsv41Model(cfg, dtype=torch.float32)
    apply_dsv41_model_lora(model, rank=4, alpha=4.0)
    moe = cast(Dsv41TransformerLayer, model.layers[0]).mlp
    with torch.no_grad():
        for p in moe.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.1)

    counts = [3, 4, 0, 5, 2, 3]
    N = sum(counts)
    x1 = torch.randn(N, 64, requires_grad=True)
    p1 = torch.rand(N, requires_grad=True)
    out_full = moe._run_experts_bounded(x1, counts, p1, max_chunk_tokens=1000)
    g = torch.randn_like(out_full)
    out_full.backward(g)
    grads_full = {
        n: p.grad.detach().clone()
        for n, p in moe.experts.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    x1_grad = x1.grad.detach().clone() if x1.grad is not None else None
    p1_grad = p1.grad.detach().clone() if p1.grad is not None else None

    moe.zero_grad(set_to_none=True)
    x2 = x1.detach().clone().requires_grad_(True)
    p2 = p1.detach().clone().requires_grad_(True)
    out_chunked = moe._run_experts_bounded(x2, counts, p2, max_chunk_tokens=3)
    out_chunked.backward(g)

    assert torch.allclose(out_chunked, out_full, atol=1e-5, rtol=1e-5)
    assert x1_grad is not None and x2.grad is not None
    assert p1_grad is not None and p2.grad is not None
    assert torch.allclose(x2.grad, x1_grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p2.grad, p1_grad, atol=1e-5, rtol=1e-5)
    for n, p in moe.experts.named_parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.allclose(p.grad, grads_full[n], atol=1e-5, rtol=1e-5)


def test_dsv41_megatron_decoder_runtime_hook_and_handler_production_seams() -> None:
    """Exercise `install_dsv41_decoder_runtime`, mixed-precision guards, CP profile, and packed groups."""
    from types import SimpleNamespace

    from art.megatron.dsv41.megatron_integration import (
        attach_engram_tables_to_decoder,
        install_dsv41_decoder_runtime,
    )
    from art.megatron.model_support.handlers.dsv41 import DSV41_HANDLER

    cfg = Dsv41Config(
        vocab_size=64,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        sliding_window=8,
        compress_ratios=(0, 2, 1, 1),
        kv_source_layer_ids=(1, 2),
        index_source_layer_ids=(1, 2),
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        candidate_source_layer_id=2,
        candidate_topk_blocks=4,
        candidate_block_size=2,
        engram_layer_ids=(),
        engram_num_embeddings=(),
    )

    # Build a mock GPTModel-shaped container wrapping real Dsv41TransformerLayers
    # so `install_dsv41_decoder_runtime` runs through `_preprocess` -> `decoder.forward` -> `output_layer`.
    base_model = Dsv41Model(cfg, dtype=torch.float32)
    apply_dsv41_model_lora(base_model, rank=2, alpha=2.0)

    class _MockDecoder(torch.nn.Module):
        def __init__(self, layers: torch.nn.ModuleList, final_norm: torch.nn.Module):
            super().__init__()
            self.layers = layers
            self.final_layernorm = final_norm
            self.config = SimpleNamespace(recompute_granularity="full")

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            raise AssertionError(
                "install_dsv41_decoder_runtime should override decoder.forward"
            )

    class _MockGPTModel(torch.nn.Module):
        def __init__(self, inner: Dsv41Model):
            super().__init__()
            self.dsv41_config = inner.dsv41_config
            self.embedding = SimpleNamespace(word_embeddings=inner.embed)
            self.embed = inner.embed
            self.decoder = _MockDecoder(inner.layers, inner.norm)
            self.output_layer = inner.output_layer

        def _preprocess(
            self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, None, None, None, None]:
            del position_ids
            # Megatron layout [S, B, D]
            return (
                self.embed(input_ids).transpose(0, 1).contiguous(),
                None,
                None,
                None,
                None,
            )

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            dec_in, *_ = self._preprocess(input_ids, None)
            hidden = self.decoder(dec_in)
            return self.output_layer(hidden)

    gpt = _MockGPTModel(base_model)
    # 1. Mixed precision prepare + validate (must pass, and fail loudly if FP32 or uint8 is corrupted)
    DSV41_HANDLER.prepare_model_for_mixed_precision([gpt])
    DSV41_HANDLER.validate_model_mixed_precision([gpt])
    # Corrupting an mHC parameter to BF16 must fail validate_model_mixed_precision loudly.
    layer0_dsv = cast(Dsv41TransformerLayer, base_model.layers[0])
    orig_fn = layer0_dsv.hc_attn.fn.data
    layer0_dsv.hc_attn.fn.data = orig_fn.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="FP32"):
        DSV41_HANDLER.validate_model_mixed_precision([gpt])
    layer0_dsv.hc_attn.fn.data = orig_fn

    # 2. Install decoder runtime hook (preprocess + checkpointed CED decoder.forward + offload controller)
    controllers = install_dsv41_decoder_runtime([gpt])
    assert len(controllers) == 1
    assert hasattr(gpt.decoder, "_art_dsv41_mhc_offload_controller")
    # Attach empty engram table dict cleanly without error.
    attach_engram_tables_to_decoder(gpt, {})

    # 3. Verify forward + full-recompute CED backward flows gradients back into Layer 0..1 encoder LoRA!
    with torch.no_grad():
        for p in gpt.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.05)
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    logits_sbd = gpt(tokens)
    assert logits_sbd.shape == (16, 1, cfg.vocab_size)
    logits_sbd.float().square().mean().backward()
    wq_a_lora = cast(Any, layer0_dsv.self_attention.wq_a_lora)
    l0_grad = cast(torch.Tensor | None, wq_a_lora.lora_A.grad)
    assert l0_grad is not None and float(l0_grad.abs().max()) > 0.0

    # 4. Verify handler metadata methods (CP workload profile, packed expert groups, layer families)
    import importlib.util

    fake_provider = SimpleNamespace(
        dsv41_config=cfg,
        num_layers=cfg.num_hidden_layers,
        hidden_size=cfg.hidden_size,
        recompute_granularity="full",
        pipeline_model_parallel_size=1,
    )
    if importlib.util.find_spec("megatron") is not None:
        cp_profile = DSV41_HANDLER.context_parallel_workload_profile(fake_provider)
        assert len(cp_profile.stages) == 1
        assert cp_profile.stages[0].query_flops_per_token > 0

    groups = DSV41_HANDLER.expert_packed_lora_groups()
    assert len(groups) == 1
    assert groups[0].art_group_suffix == ".ffn.experts"
    assert len(groups[0].slots) == 6
    assert len(DSV41_HANDLER.collect_layer_families(fake_provider)) == 5


def test_dsv41_bridge_loads_megatron_gpt_layout_and_shared_expert_fc1_fc2(
    tmp_path: Path,
) -> None:
    """`load_dsv41_checkpoint_into_model` streams safetensors into Megatron GPTModel-shaped layers."""
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from art.megatron.dsv41.attention import Dsv41Attention
    from art.megatron.dsv41.layer import Dsv41RMSNorm
    from art.megatron.dsv41.mxfp4_experts import FrozenMxfp4TEGroupedMLP

    cfg = Dsv41Config(
        vocab_size=32,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=2,
        n_shared_experts=1,
        num_experts_per_tok=1,
        sliding_window=8,
        compress_ratios=(0,),
        kv_source_layer_ids=(),
        index_source_layer_ids=(),
        engram_layer_ids=(),
        engram_num_embeddings=(),
    )
    # Build a synthetic checkpoint with BF16 embed/head/norm + FP8 dense + MXFP4 routed experts.
    w1_sh = torch.randn(32, 64, dtype=torch.bfloat16)
    w3_sh = torch.randn(32, 64, dtype=torch.bfloat16)
    w2_sh = torch.randn(64, 32, dtype=torch.bfloat16)
    gate_bias = torch.randn(2, dtype=torch.float32)
    w1_e0_p, w1_e0_s = quant_mxfp4(torch.randn(32, 64, dtype=torch.bfloat16))
    w3_e0_p, w3_e0_s = quant_mxfp4(torch.randn(32, 64, dtype=torch.bfloat16))
    w2_e0_p, w2_e0_s = quant_mxfp4(torch.randn(64, 32, dtype=torch.bfloat16))
    w1_e1_p, w1_e1_s = quant_mxfp4(torch.randn(32, 64, dtype=torch.bfloat16))
    w3_e1_p, w3_e1_s = quant_mxfp4(torch.randn(32, 64, dtype=torch.bfloat16))
    w2_e1_p, w2_e1_s = quant_mxfp4(torch.randn(64, 32, dtype=torch.bfloat16))

    ckpt_tensors = {
        "embed.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "norm.weight": torch.ones(64, dtype=torch.bfloat16) * 1.25,
        "head.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "layers.0.attn_norm.weight": torch.ones(64, dtype=torch.bfloat16) * 0.75,
        "layers.0.ffn_norm.weight": torch.ones(64, dtype=torch.bfloat16) * 1.5,
        "layers.0.ffn.gate.weight": torch.randn(2, 64, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias": gate_bias,
        "layers.0.ffn.shared_experts.w1.weight": w1_sh,
        "layers.0.ffn.shared_experts.w3.weight": w3_sh,
        "layers.0.ffn.shared_experts.w2.weight": w2_sh,
        "layers.0.ffn.experts.0.w1.weight": w1_e0_p.view(torch.int8),
        "layers.0.ffn.experts.0.w1.scale": w1_e0_s,
        "layers.0.ffn.experts.0.w3.weight": w3_e0_p.view(torch.int8),
        "layers.0.ffn.experts.0.w3.scale": w3_e0_s,
        "layers.0.ffn.experts.0.w2.weight": w2_e0_p.view(torch.int8),
        "layers.0.ffn.experts.0.w2.scale": w2_e0_s,
        "layers.0.ffn.experts.1.w1.weight": w1_e1_p.view(torch.int8),
        "layers.0.ffn.experts.1.w1.scale": w1_e1_s,
        "layers.0.ffn.experts.1.w3.weight": w3_e1_p.view(torch.int8),
        "layers.0.ffn.experts.1.w3.scale": w3_e1_s,
        "layers.0.ffn.experts.1.w2.weight": w2_e1_p.view(torch.int8),
        "layers.0.ffn.experts.1.w2.scale": w2_e1_s,
    }
    save_file(ckpt_tensors, str(tmp_path / "model.safetensors"))

    # Construct a Megatron-structured model (`embedding.word_embeddings`, `input_layernorm`,
    # `pre_mlp_layernorm`, `SharedExpertMLP(linear_fc1, linear_fc2)`, `e_score_correction_bias`).
    class _MegatronRouterStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, 64, dtype=torch.bfloat16))
            self.register_buffer(
                "e_score_correction_bias", torch.zeros(2, dtype=torch.float32)
            )
            self.register_buffer("expert_bias", torch.zeros(2, dtype=torch.float32))

    class _MegatronSharedStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_fc1 = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.linear_fc2 = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)

    class _MegatronLayerStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dsv41_config = cfg
            self.layer_id = 0
            self.layer_number = 1
            self.input_layernorm = Dsv41RMSNorm(64, dtype=torch.bfloat16)
            self.pre_mlp_layernorm = Dsv41RMSNorm(64, dtype=torch.bfloat16)
            self.hc_attn = Dsv41HyperConnection(hidden_size=64)
            self.hc_ffn = Dsv41HyperConnection(hidden_size=64)
            self.self_attention = Dsv41Attention(cfg, layer_id=0, dtype=torch.bfloat16)
            self.engram = None
            self.mlp = SimpleNamespace(
                router=_MegatronRouterStub(),
                shared_experts=_MegatronSharedStub(),
                experts=FrozenMxfp4TEGroupedMLP(
                    num_local_experts=1, hidden_size=64, moe_intermediate_size=32
                ),
            )

    class _MegatronGptStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(dsv41_config=cfg)
            self.embedding = SimpleNamespace(
                word_embeddings=torch.nn.Embedding(32, 64, dtype=torch.bfloat16)
            )
            self.decoder = SimpleNamespace(
                layers=torch.nn.ModuleList([_MegatronLayerStub()]),
                final_layernorm=Dsv41RMSNorm(64, dtype=torch.bfloat16),
            )
            self.output_layer = torch.nn.Linear(
                64, 32, bias=False, dtype=torch.bfloat16
            )

    gpt = _MegatronGptStub()
    # Load EP rank 1 of 2 (should load expert 1 only, plus fused shared_experts [w1; w3] and router bias).
    summary, _ = load_dsv41_checkpoint_into_model(
        gpt, tmp_path, ep_rank=1, ep_size=2, load_engram=False
    )
    assert summary.loaded_mxfp4_expert_tensors == 3
    layer0 = gpt.decoder.layers[0]
    assert torch.equal(
        layer0.input_layernorm.weight, ckpt_tensors["layers.0.attn_norm.weight"]
    )
    assert torch.equal(
        layer0.pre_mlp_layernorm.weight, ckpt_tensors["layers.0.ffn_norm.weight"]
    )
    assert torch.equal(layer0.mlp.router.e_score_correction_bias, gate_bias)
    assert torch.equal(layer0.mlp.router.expert_bias, gate_bias)
    assert torch.equal(layer0.mlp.shared_experts.linear_fc1.weight[:32], w1_sh)
    assert torch.equal(layer0.mlp.shared_experts.linear_fc1.weight[32:], w3_sh)
    assert torch.equal(layer0.mlp.shared_experts.linear_fc2.weight, w2_sh)
    assert torch.equal(layer0.mlp.experts.linear_fc1._weight_mxfp4[0, :32], w1_e1_p)
    assert torch.equal(layer0.mlp.experts.linear_fc1._weight_mxfp4[0, 32:], w3_e1_p)
    assert torch.equal(layer0.mlp.experts.linear_fc2._weight_mxfp4[0], w2_e1_p)


def test_grouped_gemm_forward_zero_tokens_and_cpu_parity() -> None:
    """Verify `_grouped_gemm_forward` handles zero-token batches and matches matmul on CPU."""
    from art.megatron.dsv41.mxfp4_experts import _grouped_gemm_forward

    w = torch.randn(3, 16, 8, dtype=torch.bfloat16)
    x_empty = torch.empty(0, 8, dtype=torch.bfloat16)
    out_empty = _grouped_gemm_forward(x_empty, w, [0, 0, 0], trans_b=True)
    assert out_empty.shape == (0, 16)

    x = torch.randn(5, 8, dtype=torch.bfloat16)
    out = _grouped_gemm_forward(x, w, [2, 0, 3], trans_b=True)
    expected = torch.cat([x[:2] @ w[0].t(), x[2:] @ w[2].t()], dim=0)
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn(5, 16, dtype=torch.bfloat16)
    dx = _grouped_gemm_forward(grad_out, w, [2, 0, 3], trans_b=False, grad=True)
    expected_dx = torch.cat([grad_out[:2] @ w[0], grad_out[2:] @ w[2]], dim=0)
    assert torch.allclose(dx, expected_dx, atol=1e-4, rtol=1e-4)


def test_megatron_attention_wrapper_setattr_delegates_lora_without_shadowing() -> None:
    """Verify `nn.Module.__setattr__` cannot shadow attention LoRA slots on wrappers."""
    import torch.nn as nn

    from art.megatron.dsv41.attention import Dsv41Attention
    from art.megatron.dsv41.lora import Dsv41LinearLoRA

    cfg = _mini_dsv41_config(num_layers=8, n_routed_experts=2)

    class _AttentionWrapper(nn.Module):
        _ATTN_LORA_ATTRS = frozenset(
            {"wq_a_lora", "wq_b_lora", "wkv_lora", "wo_a_lora", "wo_b_lora"}
        )

        def __init__(self) -> None:
            super().__init__()
            self.inner = Dsv41Attention(cfg, layer_id=0, dtype=torch.float32)

        def __setattr__(self, name: str, value: Any) -> None:
            if name in self._ATTN_LORA_ATTRS and "inner" in self._modules:
                setattr(self._modules["inner"], name, value)
                return
            super().__setattr__(name, value)

        @property
        def wq_a_lora(self) -> nn.Module | None:
            return self.inner.wq_a_lora

        @wq_a_lora.setter
        def wq_a_lora(self, mod: nn.Module | None) -> None:
            self.inner.wq_a_lora = mod

    wrap = _AttentionWrapper()
    lora = Dsv41LinearLoRA(
        adapter_model_prefix="base_model.model.model.layers.0.attn.wq_a",
        in_features=cfg.hidden_size,
        out_features=cfg.q_lora_rank,
        rank=4,
        alpha=4,
        dtype=torch.float32,
    )
    wrap.wq_a_lora = lora
    assert "wq_a_lora" not in wrap._modules
    assert wrap.inner.wq_a_lora is lora
    assert wrap.wq_a_lora is lora


def test_build_dsv41_cp_info_from_layout_index_zigzag_and_padding() -> None:
    """Verify exact bijection between local zigzag+padded rows and global order."""
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41.attention import build_dsv41_cp_info_from_layout_index

    # 2-slab zigzag across 4 ranks for S_global=18, padded to S_local=6 per rank.
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 3, 0), (15, 18, 3)),  # rank 0: 6 tokens (no pad)
            ((3, 5, 0), (13, 15, 2)),  # rank 1: 4 tokens + 2 pad
            ((5, 7, 0), (11, 13, 2)),  # rank 2: 4 tokens + 2 pad
            ((7, 11, 0),),  # rank 3: 4 tokens + 2 pad
        ),
        token_counts_by_rank=(6, 4, 4, 4),
    )
    gathered_chunks = []
    for r in range(4):
        info = build_dsv41_cp_info_from_layout_index(
            token_layout_index=layout,
            cp_rank=r,
            cp_size=4,
            cp_group=None,
            global_seq_len=18,
            local_seq_len=6,
        )
        assert info.local_to_global is not None
        assert info.local_valid_mask is not None
        assert int(info.local_valid_mask.sum().item()) == layout.token_counts_by_rank[r]
        gathered_chunks.append(info.local_to_global)
    cat = torch.cat(gathered_chunks, dim=0)
    reordered = cat.index_select(0, info.global_to_gathered)
    assert torch.equal(reordered, torch.arange(18, dtype=torch.long))


def test_compact_visibility_matches_dense_visible_mask_on_prefix_tree() -> None:
    """Verify O(S) Dsv41CompactVisibility matches dense visible_mask bit-for-bit."""
    from art.megatron.dsv41.attention import build_dsv41_prefix_tree_state

    # Root prefix (group 0, len 5) -> child A (group 1, len 4) & child B (group 2, len 3)
    # + independent seq (group 3, len 4).
    pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 0, 1, 2, 3]], dtype=torch.long
    )
    grp = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]], dtype=torch.long
    )
    par = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3]], dtype=torch.long
    )
    state = build_dsv41_prefix_tree_state(
        position_ids=pos, group_ids=grp, parent_ids=par, sliding_window=128
    )
    assert not state.is_single_causal_chain
    for r in (1, 2):
        layout = state.ratio_layouts[r]
        assert layout.visible_mask is not None
        assert layout.compact_visibility is not None
        reconstructed = layout.compact_visibility.slice_mask(
            0, int(pos.shape[1]), torch.device("cpu")
        )
        assert torch.equal(reconstructed, layout.visible_mask)


def test_single_causal_chain_262k_fast_path_is_o_s() -> None:
    """Verify 262,144-token single causal chain avoids O(S^2) mask allocation."""
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41.attention import (
        build_dsv41_cp_info_from_layout_index,
        build_dsv41_prefix_tree_state,
    )

    S = 262_144
    half = S // 8
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(
            ((r * half, (r + 1) * half, 0), (S - (r + 1) * half, S - r * half, half))
            for r in range(4)
        ),
        token_counts_by_rank=(S // 4,) * 4,
    )
    cp_info = build_dsv41_cp_info_from_layout_index(
        token_layout_index=layout,
        cp_rank=1,
        cp_size=4,
        cp_group=None,
        global_seq_len=S,
        local_seq_len=S // 4,
    )
    state = build_dsv41_prefix_tree_state(
        position_ids=torch.arange(S, dtype=torch.long),
        group_ids=torch.zeros(S, dtype=torch.long),
        parent_ids=torch.full((S,), -1, dtype=torch.long),
        sliding_window=128,
        cp_info=cp_info,
    )
    assert state.is_single_causal_chain is True
    assert state.ratio_layouts == {}
    assert state.position_ids.shape == (1, S // 4)
    assert state.swa_indices.shape == (1, S // 4, 128)
    # First row of rank 1 owns global token `half`; its rightmost SWA key is `half`.
    assert int(state.swa_indices[0, 0, -1].item()) == half
    # First row of slab 2 owns global token `S - 2 * half`.
    assert int(state.swa_indices[0, half, -1].item()) == S - 2 * half


def test_build_dsv41_cp_info_uneven_rank_lengths() -> None:
    """Verify uneven per-rank local_seq_len (causal ramp) pads cleanly to gather_seq_len."""
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41.attention import build_dsv41_cp_info_from_layout_index

    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 5, 0), (15, 18, 5)),  # rank 0: 8 tokens
            ((5, 10, 0),),  # rank 1: 5 tokens (< max_rank_end=8!)
            ((10, 15, 0),),  # rank 2: 5 tokens
        ),
        token_counts_by_rank=(8, 5, 5),
    )
    chunks = []
    for r, local_len in enumerate((8, 5, 5)):
        info = build_dsv41_cp_info_from_layout_index(
            token_layout_index=layout,
            cp_rank=r,
            cp_size=3,
            cp_group=None,
            global_seq_len=18,
            local_seq_len=local_len,
        )
        assert info.gather_seq_len == 8
        assert info.local_to_global is not None
        assert info.local_to_global.shape == (local_len,)
        padded = torch.full((info.gather_seq_len,), -1, dtype=torch.long)
        padded[:local_len] = info.local_to_global
        chunks.append(padded)
    cat = torch.cat(chunks, dim=0)
    reordered = cat.index_select(0, info.global_to_gathered)
    assert torch.equal(reordered, torch.arange(18, dtype=torch.long))


def test_self_parent_root_segments_causality_swa_and_engram() -> None:
    """Regression test: ART marks root segments with `parent_id == group_id` (self-parent).

    Previously both `build_dsv41_prefix_tree_state` and `_build_prefix_tree_prev_indices`
    only treated `parent_id < 0` as root, causing `step1[0] = seg_end[0] = S - 1`
    (circular wraparound leaking future tail tokens into pos 0..127 and Engram n-grams!).
    """
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41.attention import (
        build_dsv41_cp_info_from_layout_index,
        build_dsv41_prefix_tree_state,
    )
    from art.megatron.dsv41.engram import _build_prefix_tree_prev_indices

    # 1. Single sequence with canonical ART self-parent root (`group_ids=0, parent_ids=0`).
    S = 26
    pos = torch.arange(S, dtype=torch.long).unsqueeze(0)
    grp = torch.zeros(1, S, dtype=torch.long)
    par = torch.zeros(1, S, dtype=torch.long)
    st_cp1 = build_dsv41_prefix_tree_state(
        position_ids=pos, group_ids=grp, parent_ids=par, sliding_window=128
    )
    assert st_cp1.swa_indices[0, 0, -6:].tolist() == [-1, -1, -1, -1, -1, 0]
    assert st_cp1.swa_indices[0, 3, -6:].tolist() == [-1, -1, 0, 1, 2, 3]
    for r in (1, 2):
        vis = st_cp1.ratio_layouts[r].visible_mask
        assert vis is not None
        # pos 0 cannot see any future compressed keys.
        if r == 2:
            assert not bool(vis[0, 0].any().item())
        else:
            assert vis[0, 0, 0].item() is True
            assert not bool(vis[0, 0, 1:].any().item())

    # Under CP > 1, self-parent single sequence hits the O(S) fast path cleanly.
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 7, 0),),
            ((7, 14, 0),),
            ((14, 20, 0),),
            ((20, 26, 0),),
        ),
        token_counts_by_rank=(7, 7, 6, 6),
    )
    cp_info = build_dsv41_cp_info_from_layout_index(
        token_layout_index=layout,
        cp_rank=0,
        cp_size=4,
        cp_group=None,
        global_seq_len=S,
        local_seq_len=7,
    )
    st_cp4 = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=grp,
        parent_ids=par,
        sliding_window=128,
        cp_info=cp_info,
    )
    assert st_cp4.is_single_causal_chain is True
    assert st_cp4.swa_indices[0, 0, -4:].tolist() == [-1, -1, -1, 0]

    # Engram prev indices must NOT wrap pos 0..2 back to S-1..S-3.
    prev = _build_prefix_tree_prev_indices(
        S, 4, np.zeros(S, dtype=np.int64), np.zeros(S, dtype=np.int64)
    )
    assert prev[0].tolist() == [0, -1, -1, -1]
    assert prev[1].tolist() == [1, 0, -1, -1]
    assert prev[2].tolist() == [2, 1, 0, -1]
    assert prev[3].tolist() == [3, 2, 1, 0]

    # 2. Packed multi-segment prefix tree with self-parent roots AND `-1` padding tail:
    #    seg 0 (root: p=0): phys 0..3 (pos 0..3)
    #    seg 1 (child of 0): phys 4..6 (pos 4..6)
    #    seg 2 (child of 0): phys 7..9 (pos 4..6)
    #    seg 3 (independent root: p=3): phys 10..12 (pos 0..2)
    #    padding (g=-1, p=-1): phys 13..14
    pos_p = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 0, 1, 2, 0, 0]], dtype=torch.long
    )
    grp_p = torch.tensor(
        [[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, -1, -1]], dtype=torch.long
    )
    par_p = torch.tensor(
        [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, -1, -1]], dtype=torch.long
    )
    st_p = build_dsv41_prefix_tree_state(
        position_ids=pos_p, group_ids=grp_p, parent_ids=par_p, sliding_window=8
    )
    assert not st_p.is_single_causal_chain
    # Root seg 0 pos 0 sees ONLY [0]; child seg 2 start (phys 7) sees [0,1,2,3,7].
    assert st_p.swa_indices[0, 0].tolist() == [-1, -1, -1, -1, -1, -1, -1, 0]
    assert st_p.swa_indices[0, 7].tolist() == [-1, -1, -1, 0, 1, 2, 3, 7]
    # Independent root seg 3 start (phys 10) sees ONLY [10], NOT 12 and NOT seg 0..2!
    assert st_p.swa_indices[0, 10].tolist() == [-1, -1, -1, -1, -1, -1, -1, 10]
    assert st_p.swa_indices[0, 12].tolist() == [-1, -1, -1, -1, -1, 10, 11, 12]
    # Padding rows have all -1 SWA indices and are excluded from ratio layouts.
    assert st_p.swa_indices[0, 13].tolist() == [-1] * 8
    assert st_p.ratio_layouts[1].pair_indices.shape[1] == 13

    prev_p = _build_prefix_tree_prev_indices(15, 4, grp_p[0].numpy(), par_p[0].numpy())
    assert prev_p[0].tolist() == [0, -1, -1, -1]
    assert prev_p[7].tolist() == [7, 3, 2, 1]
    assert prev_p[10].tolist() == [10, -1, -1, -1]
    assert prev_p[12].tolist() == [12, 11, 10, -1]
    assert prev_p[13].tolist() == [-1, -1, -1, -1]


def test_dsv41_preprocess_temporarily_clears_rotary_cp_group() -> None:
    """Verify `_dsv41_preprocess` clears & restores `rotary_pos_emb.cp_group` even on error."""
    import types

    from art.megatron.dsv41.megatron_integration import install_dsv41_decoder_runtime

    seen_cp_groups: list[Any] = []
    rotary = types.SimpleNamespace(cp_group="fake_cp_group")
    decoder = types.SimpleNamespace(layers=[types.SimpleNamespace()], config=None)
    decoder.forward = lambda *a, **kw: None

    def orig_preprocess(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        seen_cp_groups.append(rotary.cp_group)
        if kwargs.get("raise_err"):
            raise ValueError("boom")
        return (torch.zeros(3, 1, 4),)

    gpt = types.SimpleNamespace(
        decoder=decoder,
        rotary_pos_emb=rotary,
        _preprocess=orig_preprocess,
    )
    install_dsv41_decoder_runtime([gpt])

    out = gpt._preprocess(torch.tensor([[1, 2, 3]]), torch.tensor([[0, 1, 2]]))
    assert seen_cp_groups == [None]
    assert rotary.cp_group == "fake_cp_group"
    assert out[0].requires_grad is True

    with pytest.raises(ValueError, match="boom"):
        gpt._preprocess(torch.tensor([[1, 2, 3]]), raise_err=True)
    assert seen_cp_groups == [None, None]
    assert rotary.cp_group == "fake_cp_group"


def test_compact_candidate_indices_match_dense_on_packed_prefix_tree() -> None:
    """Compact int32 candidates match dense bool candidates bit-for-bit on packed prefix trees."""
    from art.megatron.dsv41.attention import build_dsv41_prefix_tree_state
    from art.megatron.dsv41.indexer import (
        Dsv41Indexer,
        select_candidate_block_indices,
        select_candidate_blocks,
    )

    torch.manual_seed(17)
    # Multi-segment packed prefix tree with trailing -1 padding (S=24, valid=20).
    pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    grp = torch.tensor(
        [[0] * 5 + [1] * 5 + [2] * 4 + [3] * 6 + [-1] * 4], dtype=torch.long
    )
    par = torch.tensor(
        [[0] * 5 + [0] * 5 + [0] * 4 + [3] * 6 + [-1] * 4], dtype=torch.long
    )
    pt = build_dsv41_prefix_tree_state(
        position_ids=pos, group_ids=grp, parent_ids=par, sliding_window=8
    )
    r1 = pt.ratio_layouts[1]
    assert r1.visible_mask is not None and r1.compact_visibility is not None
    S_c = int(r1.pair_indices.shape[1])
    assert S_c == 20

    # Include deliberate ties in scores to verify identical tie-breaking.
    scores = torch.randint(0, 4, (1, 24, S_c), dtype=torch.int32).float()
    scores = scores.masked_fill(~r1.visible_mask, float("-inf"))
    logical_pos = r1.comp_start_pos

    dense_cand = select_candidate_blocks(
        scores,
        None,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        visible_mask=r1.visible_mask,
        logical_comp_pos=logical_pos,
    )
    compact_cand = select_candidate_block_indices(
        scores,
        None,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        visible_mask=r1.visible_mask,
        logical_comp_pos=logical_pos,
    )
    assert compact_cand.dtype == torch.int32
    logical_block_ref = logical_pos // 2
    num_blocks_ref = int(logical_block_ref.max().item()) + 1
    sel_ref = torch.zeros((1, 24, num_blocks_ref + 1), dtype=torch.bool)
    safe_ref = torch.where(
        compact_cand >= 0,
        compact_cand.to(torch.long),
        torch.full_like(compact_cand, num_blocks_ref, dtype=torch.long),
    )
    sel_ref.scatter_(-1, safe_ref, True)
    expanded_compact = (
        sel_ref[..., :num_blocks_ref].gather(
            -1, logical_block_ref.unsqueeze(1).expand(1, 24, S_c)
        )
        & r1.visible_mask
    )
    assert torch.equal(expanded_compact, dense_cand)

    # Downstream indexer with compact int32 candidates MUST match dense bool candidates identically!
    idx_prod = Dsv41Indexer(
        layer_id=20,
        hidden_size=32,
        q_lora_rank=16,
        head_dim=32,
        n_heads=2,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=4,
        owns_k=True,
        produces_candidates=True,
        uses_candidates=False,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        dtype=torch.float32,
    )
    idx_cons = Dsv41Indexer(
        layer_id=24,
        hidden_size=32,
        q_lora_rank=16,
        head_dim=32,
        n_heads=2,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=4,
        owns_k=False,
        produces_candidates=False,
        uses_candidates=True,
        candidate_topk_blocks=2,
        candidate_block_size=2,
        dtype=torch.float32,
    )
    x = torch.randn(1, 24, 32)
    qr = torch.randn(1, 24, 16)
    k = torch.randn(1, S_c, 16)
    cos = torch.ones(1, 24, 4)
    sin = torch.zeros(1, 24, 4)

    _, cand_int32 = idx_prod.select_topk(
        x,
        qr,
        k,
        cos,
        sin,
        compress_lens=None,
        visible_mask=None,
        compact_visibility=r1.compact_visibility,
        logical_comp_pos=logical_pos,
    )
    assert cand_int32 is not None and cand_int32.dtype == torch.int32

    # Reconstruct dense boolean mask from `cand_int32` and verify downstream select_topk parity.
    logical_block = logical_pos // 2
    num_blocks = int(logical_block.max().item()) + 1
    sel_blk = torch.zeros((1, 24, num_blocks + 1), dtype=torch.bool)
    safe_blk = torch.where(
        cand_int32 >= 0,
        cand_int32.to(torch.long),
        torch.full_like(cand_int32, num_blocks, dtype=torch.long),
    )
    sel_blk.scatter_(-1, safe_blk, True)
    sel_blk = sel_blk[..., :num_blocks]
    cand_bool = (
        sel_blk.gather(-1, logical_block.unsqueeze(1).expand(1, 24, S_c))
        & r1.visible_mask
    )

    out_compact, _ = idx_cons.select_topk(
        x,
        qr,
        k,
        cos,
        sin,
        compress_lens=None,
        visible_mask=None,
        compact_visibility=r1.compact_visibility,
        logical_comp_pos=logical_pos,
        candidates_in=cand_int32,
    )
    out_dense, _ = idx_cons.select_topk(
        x,
        qr,
        k,
        cos,
        sin,
        compress_lens=None,
        visible_mask=r1.visible_mask,
        logical_comp_pos=logical_pos,
        candidates_in=cand_bool,
    )
    assert torch.equal(out_compact, out_dense)
    assert dense_cand.shape == (1, 24, S_c)


def test_general_cp_ratio1_packed_with_padding_tail_matches_cp1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ratio-1 KV-source layer under general CP must slice/gather `pair_indices` on padded packed batches."""
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41 import attention as dsv41_attn
    from art.megatron.dsv41.attention import (
        Dsv41Attention,
        Dsv41SharedContext,
        build_dsv41_cp_info_from_layout_index,
        build_dsv41_prefix_tree_state,
    )

    torch.manual_seed(23)
    cfg = _mini_dsv41_config(num_layers=8, n_routed_experts=2)
    # Layer 4 in 8-layer mini config is the ratio-1 KV-source layer (`owns_kv=True, owns_index=True, produces_candidates=True`).
    ratio1_lid = cfg.kv_source_layer_ids[-1]
    attn = Dsv41Attention(cfg, layer_id=ratio1_lid, dtype=torch.float32)
    assert attn.compress_ratio == 1

    # S_global = 24 with 18 valid packed prefix-tree tokens + 6 trailing -1 padding tokens.
    S_global = 24
    pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    grp = torch.tensor([[0] * 5 + [1] * 4 + [2] * 3 + [3] * 6 + [-1] * 6])
    par = torch.tensor([[0] * 5 + [0] * 4 + [0] * 3 + [3] * 6 + [-1] * 6])
    x_global = torch.randn(1, S_global, cfg.hidden_size)
    ckv_in = torch.empty(1, 0, cfg.head_dim)

    # Reference CP=1 output.
    pt_cp1 = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=grp,
        parent_ids=par,
        sliding_window=cfg.sliding_window,
    )
    ctx_cp1 = Dsv41SharedContext(prefix_tree=pt_cp1)
    out_cp1, ckv_cp1 = attn.forward_bsh(x_global, ckv_in, ctx_cp1)
    assert ckv_cp1.shape == (1, 18, cfg.head_dim)

    # Simulated CP=2 general TokenLayoutIndex (2-slab zigzag: rank 0 owns [0..6) & [18..24), rank 1 owns [6..18)).
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 6, 0), (18, 24, 6)),
            ((6, 18, 0),),
        ),
        token_counts_by_rank=(12, 12),
    )
    cp_infos = [
        build_dsv41_cp_info_from_layout_index(
            token_layout_index=layout,
            cp_rank=r,
            cp_size=2,
            cp_group="fake_group",
            global_seq_len=S_global,
            local_seq_len=12,
        )
        for r in range(2)
    ]
    x_locals = [x_global.index_select(1, cp_infos[r].local_to_global) for r in range(2)]

    def _run_two_ranks() -> tuple[torch.Tensor, torch.Tensor]:
        # Capture per-rank local_kv_win, local_compress_kv, local_index_k by calling
        # with synchronized two-phase mock (simulating dist.all_gather across ranks).
        pt_ranks = [
            build_dsv41_prefix_tree_state(
                position_ids=pos,
                group_ids=grp,
                parent_ids=par,
                sliding_window=cfg.sliding_window,
                cp_info=cp_infos[r],
            )
            for r in range(2)
        ]
        # Compute exact local projections on each rank, stitch into global tensors,
        # then feed the stitched global tensors back via monkeypatched all_gather_to_global*.
        from art.megatron.dsv41.attention import (
            _rms_norm_fp32,
            apply_dsv41_rope,
            compute_dsv41_rope_cos_sin,
        )

        inv_freqs = attn._get_inv_freqs(x_global.device, ctx_cp1)
        kv_win_chunks, ckv_chunks, idxk_chunks = [], [], []
        for r in range(2):
            xr = x_locals[r]
            q_pos_r = pt_ranks[r].position_ids
            q_cos_r, q_sin_r = compute_dsv41_rope_cos_sin(q_pos_r, inv_freqs)
            kvw = _rms_norm_fp32(attn.wkv(xr), attn.kv_norm_weight, attn.rms_norm_eps)
            kvw = torch.cat(
                (
                    kvw[..., : -attn.rope_dim],
                    apply_dsv41_rope(kvw[..., -attn.rope_dim :], q_cos_r, q_sin_r),
                ),
                dim=-1,
            )
            kv_win_chunks.append(kvw)
            assert attn.compressor is not None and attn.indexer is not None
            lat = attn.compressor(xr, ratio_layout=None)
            idxk_chunks.append(
                attn.indexer.compute_index_k(lat, q_cos_r, q_sin_r, fake_quant=False)
            )
            ckv_chunks.append(
                torch.cat(
                    (
                        lat[..., : -attn.rope_dim],
                        apply_dsv41_rope(lat[..., -attn.rope_dim :], q_cos_r, q_sin_r),
                    ),
                    dim=-1,
                )
            )

        g2g = cp_infos[0].global_to_gathered
        assert g2g is not None
        g_kvw = torch.cat(kv_win_chunks, dim=1).index_select(1, g2g)
        g_ckv = torch.cat(ckv_chunks, dim=1).index_select(1, g2g)
        g_idxk = torch.cat(idxk_chunks, dim=1).index_select(1, g2g)

        outs = []
        ckv_out = None
        for r in range(2):
            call_count = {"grad": 0}

            def _mock_ag(t: torch.Tensor, *, cp_info: Any) -> torch.Tensor:
                del t, cp_info
                call_count["grad"] += 1
                return g_kvw if call_count["grad"] == 1 else g_ckv

            def _mock_ag_ng(t: torch.Tensor, *, cp_info: Any) -> torch.Tensor:
                del t, cp_info
                return g_idxk

            monkeypatch.setattr(dsv41_attn, "all_gather_to_global", _mock_ag)
            monkeypatch.setattr(dsv41_attn, "all_gather_to_global_nograd", _mock_ag_ng)
            ctx_r = Dsv41SharedContext(prefix_tree=pt_ranks[r], cp_info=cp_infos[r])
            out_r, ckv_r = attn.forward_bsh(x_locals[r], ckv_in, ctx_r)
            outs.append(out_r)
            ckv_out = ckv_r
            assert (
                ctx_r.candidates is not None and ctx_r.candidates.dtype == torch.int32
            )
        assert ckv_out is not None
        return torch.cat(outs, dim=1).index_select(1, g2g), ckv_out

    out_cp2, ckv_cp2 = _run_two_ranks()
    assert ckv_cp2.shape == (1, 18, cfg.head_dim)
    assert torch.allclose(ckv_cp2, ckv_cp1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_cp2[:, :18], out_cp1[:, :18], atol=1e-5, rtol=1e-5)


def test_packed_262k_prefix_tree_state_is_vectorized_and_o_s() -> None:
    """262K packed multi-rollout prefix tree with padding stays O(S) with compact visibility."""
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.dsv41.attention import (
        build_dsv41_cp_info_from_layout_index,
        build_dsv41_prefix_tree_state,
    )

    S = 262_144
    n_rollouts = 8
    rollout_len = 32_700  # 8 * 32,700 = 261,600 valid + 544 padding tokens
    pos = torch.zeros(1, S, dtype=torch.long)
    grp = torch.full((1, S), -1, dtype=torch.long)
    par = torch.full((1, S), -1, dtype=torch.long)
    for idx in range(n_rollouts):
        s0 = idx * rollout_len
        s1 = s0 + rollout_len
        pos[0, s0:s1] = torch.arange(rollout_len, dtype=torch.long)
        grp[0, s0:s1] = idx
        par[0, s0:s1] = idx

    half = S // 8
    layout = TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(
            ((r * half, (r + 1) * half, 0), (S - (r + 1) * half, S - r * half, half))
            for r in range(4)
        ),
        token_counts_by_rank=(S // 4,) * 4,
    )
    cp_info = build_dsv41_cp_info_from_layout_index(
        token_layout_index=layout,
        cp_rank=0,
        cp_size=4,
        cp_group=None,
        global_seq_len=S,
        local_seq_len=S // 4,
    )
    st = build_dsv41_prefix_tree_state(
        position_ids=pos,
        group_ids=grp,
        parent_ids=par,
        sliding_window=128,
        cp_info=cp_info,
    )
    assert st.is_single_causal_chain is False
    assert st.swa_indices.shape == (1, S // 4, 128)
    assert st.ratio_layouts[1].visible_mask is None
    assert st.ratio_layouts[1].compact_visibility is not None
    assert st.ratio_layouts[1].pair_indices.shape == (1, n_rollouts * rollout_len, 1)
    assert st.ratio_layouts[2].pair_indices.shape == (
        1,
        n_rollouts * (rollout_len // 2),
        2,
    )
    # Trailing padding tokens on rank 0's second slab must have all -1 SWA indices.
    assert int(st.swa_indices[0, -1, -1].item()) == -1


def test_dsv41_bridge_provider_disables_megatron_dropout_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ArtDeepSeekV41Bridge.provider_bridge` explicitly disables GPTModelProvider's 0.1 dropout defaults."""
    import sys
    import types

    from art.megatron.dsv41 import bridge as dsv41_bridge

    captured: dict[str, Any] = {}
    registered_cls: list[type] = []

    class _FakeProvider:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    class _FakeModelBridge:
        @classmethod
        def register_bridge(cls, **_kwargs: Any) -> Any:
            def _dec(sub: type) -> type:
                registered_cls.append(sub)
                return sub

            return _dec

    fake_modules = {
        "megatron": types.ModuleType("megatron"),
        "megatron.bridge": types.ModuleType("megatron.bridge"),
        "megatron.bridge.models": types.ModuleType("megatron.bridge.models"),
        "megatron.bridge.models.conversion": types.ModuleType(
            "megatron.bridge.models.conversion"
        ),
        "megatron.bridge.models.conversion.mapping_registry": types.ModuleType(
            "megatron.bridge.models.conversion.mapping_registry"
        ),
        "megatron.bridge.models.conversion.model_bridge": types.ModuleType(
            "megatron.bridge.models.conversion.model_bridge"
        ),
        "megatron.bridge.models.gpt_provider": types.ModuleType(
            "megatron.bridge.models.gpt_provider"
        ),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.models": types.ModuleType("megatron.core.models"),
        "megatron.core.models.gpt": types.ModuleType("megatron.core.models.gpt"),
        "megatron.core.models.gpt.gpt_model": types.ModuleType(
            "megatron.core.models.gpt.gpt_model"
        ),
    }
    setattr(
        fake_modules["megatron.bridge.models.conversion.mapping_registry"],
        "MegatronMappingRegistry",
        object,
    )
    setattr(
        fake_modules["megatron.bridge.models.conversion.model_bridge"],
        "MegatronModelBridge",
        _FakeModelBridge,
    )
    setattr(
        fake_modules["megatron.bridge.models.gpt_provider"],
        "GPTModelProvider",
        _FakeProvider,
    )
    setattr(
        fake_modules["megatron.core.models.gpt.gpt_model"],
        "GPTModel",
        object,
    )
    for mod_name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(dsv41_bridge, "_BRIDGE_REGISTERED", False)

    dsv41_bridge.ensure_dsv41_bridge_registered()
    assert len(registered_cls) == 1
    cfg = _mini_dsv41_config(num_layers=8, n_routed_experts=2)
    hf_pre = types.SimpleNamespace(config=types.SimpleNamespace(dsv41_config=cfg))
    registered_cls[0]().provider_bridge(hf_pre)

    assert captured["hidden_dropout"] == 0.0
    assert captured["attention_dropout"] == 0.0
    assert captured["moe_router_load_balancing_type"] == "none"


def test_resolve_dsv41_tokenizer_source_downloads_when_missing_and_fails_loud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Engram tokenizer resolution downloads tokenizer.json if omitted from snapshot, and fails loud if unavailable."""
    import sys
    import types

    from art.megatron.dsv41.bridge import _resolve_dsv41_tokenizer_source

    # 1. Local tokenizer.json present -> returned immediately with no network call.
    local_tok = tmp_path / "tokenizer.json"
    local_tok.write_text("{}")
    assert (
        _resolve_dsv41_tokenizer_source(types.SimpleNamespace(), tmp_path) == local_tok
    )
    local_tok.unlink()

    # 2. Missing from weight-only snapshot -> downloads via hf_hub_download using model_name_or_path.
    downloaded_path = tmp_path / "downloaded_tokenizer.json"
    downloaded_path.write_text("{}")
    calls: list[tuple[str, str]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def _fake_download(repo_id: str, *, filename: str, **_kw: Any) -> str:
        calls.append((repo_id, filename))
        return str(downloaded_path)

    setattr(fake_hf, "hf_hub_download", _fake_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    hf_pre = types.SimpleNamespace(
        model_name_or_path="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        tokenizer=None,
    )
    resolved = _resolve_dsv41_tokenizer_source(hf_pre, tmp_path)
    assert resolved == downloaded_path
    assert calls == [("deepseek-ai/DeepSeek-V4.1-Flash-1017", "tokenizer.json")]

    # 3. Missing from local-only directory with no repo_id or loaded tokenizer -> raises loudly!
    with pytest.raises(FileNotFoundError, match="refusing to silently disable Engram"):
        _resolve_dsv41_tokenizer_source(
            types.SimpleNamespace(model_name_or_path=str(tmp_path), tokenizer=None),
            tmp_path,
        )


@pytest.mark.parametrize("layout", [None, "per_expert", "shared_outer"])
def test_dsv41_packed_expert_codec(layout: str | None, tmp_path: Path) -> None:
    from art.megatron.model_support.lora_disk import (
        load_lora_tensors_for_megatron,
        save_vllm_lora_tensors,
    )

    (group,) = DSV41_HANDLER.expert_packed_lora_groups()
    prefix = "base_model.model.model.layers.1.ffn.experts"
    packed = {}
    expected = {}
    for slot in group.slots:
        assert slot.pack_layout == "compact_expert_3d"
        down = slot.source_projection == "down_proj"
        is_a = slot.source_lora == "lora_A"
        shared = layout == "shared_outer" and (is_a != down)
        count = 1 if shared else 3
        shape = (2, 5 if down else 7) if is_a else (7 if down else 5, 2)
        block = torch.randn(count, *shape)
        packed[f"{prefix}.{slot.output_suffix}"] = block
        for e in range(3):
            expected[
                f"{prefix}.{e}.{slot.source_projection}.{slot.source_lora}.weight"
            ] = block[0 if shared else e]
    config: dict[str, Any] = {
        "base_model_name_or_path": "deepseek-ai/DeepSeek-V4.1-Flash",
        "r": 2,
    }
    if layout is not None:
        config["art_lora_layout"] = {"expert": layout}
    published, config = DSV41_HANDLER.to_vllm_lora_tensors(
        packed, adapter_config=config
    )
    # vLLM's shared mapping keeps only the first outer factor. Its ordinary
    # mapping needs indexed 2D tensors, even if ART could reload either format.
    dest = "base_model.model.language_model.model.layers.1.ffn.experts"
    if layout == "shared_outer":
        serving = {k.replace(prefix, dest): t for k, t in packed.items()}
    else:
        serving = {
            f"{dest}.{e}.{slot.output_suffix}": packed[
                f"{prefix}.{slot.output_suffix}"
            ][e]
            for slot in group.slots
            for e in range(3)
        }
    torch.testing.assert_close(published, serving, rtol=0, atol=0)
    save_vllm_lora_tensors(tmp_path, published, config)
    restored = load_lora_tensors_for_megatron(tmp_path)
    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
    # Split and packed publication must select the same serving format.
    split, _ = DSV41_HANDLER.to_vllm_lora_tensors(expected, adapter_config=config)
    torch.testing.assert_close(split, serving, rtol=0, atol=0)
    sparse = {k: v for k, v in expected.items() if ".experts.1." not in k}
    with pytest.raises(ValueError, match="consecutive expert IDs"):
        DSV41_HANDLER.to_vllm_lora_tensors(sparse, adapter_config=config)
    inner = f"{prefix}.w3.lora_B.weight"
    packed[inner] = packed[inner][:1]
    with pytest.raises(ValueError, match="expert count"):
        DSV41_HANDLER.to_vllm_lora_tensors(packed, adapter_config=config)


@pytest.mark.parametrize("proj", ["w1", "w2", "w3"])
@pytest.mark.parametrize("damage", ["missing_A", "missing_B", "truncated_inner"])
def test_dsv41_rejects_damaged_stacked_experts(proj: str, damage: str) -> None:
    prefix = "base_model.model.language_model.model.layers.1.ffn.experts"
    stacked = {}
    for name in ("w1", "w2", "w3"):
        down = name == "w2"
        stacked[f"{prefix}.{name}.lora_A.weight"] = torch.randn(
            3 if down else 1, 2, 5 if down else 7
        )
        stacked[f"{prefix}.{name}.lora_B.weight"] = torch.randn(
            1 if down else 3, 7 if down else 5, 2
        )
    if damage == "truncated_inner":
        inner = "A" if proj == "w2" else "B"
        key = f"{prefix}.{proj}.lora_{inner}.weight"
        stacked[key] = stacked[key][:1]
        error = "expert count"
    else:
        del stacked[f"{prefix}.{proj}.lora_{damage[-1]}.weight"]
        error = "incomplete LoRA pair"
    with pytest.raises(ValueError, match=error):
        DSV41_HANDLER.from_vllm_lora_tensors(stacked, adapter_config={"r": 2})


def test_dsv41_default_lora_layout_is_shared_outer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    if importlib.util.find_spec("megatron") is not None:
        from art.megatron.lora import LoraLayout

        assert DSV41_HANDLER.default_lora_layout() == LoraLayout(expert="shared_outer")
        return

    import sys
    import types

    recorded: list[dict[str, Any]] = []

    def _fake_lora_layout(**kwargs: Any) -> dict[str, Any]:
        recorded.append(kwargs)
        return kwargs

    monkeypatch.setitem(
        sys.modules,
        "art.megatron.lora",
        types.SimpleNamespace(LoraLayout=_fake_lora_layout),
    )
    assert DSV41_HANDLER.default_lora_layout() == {"expert": "shared_outer"}
    assert recorded == [{"expert": "shared_outer"}]
