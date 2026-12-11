"""Unit and numerical parity tests for DeepSeek-V4.1-Flash Perf A1 kernels and levers."""

from __future__ import annotations

import atexit
import copy
import gc
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from art.megatron.dsv41 import (  # noqa: E402
    Dsv41Config,
    Dsv41HyperConnection,
    Dsv41Model,
    FrozenMxfp4GroupedLinear,
    HostEngramTable,
    NgramHashState,
    apply_dsv41_model_lora,
    apply_swiglu_with_limit,
    build_dsv41_prefix_tree_state,
    dequant_mxfp4_3d,
    quant_mxfp4,
)
from art.megatron.dsv41.attention import Dsv41ContextParallelInfo  # noqa: E402
from art.megatron.dsv41.engram import (  # noqa: E402
    DSV41_ASYNC_ENGRAM_ENV,
    Dsv41Engram,
    EngramPrefetchManager,
    EngramRecomputeCache,
    dequant_engram_rows,
    dsv41_async_engram_enabled,
)
from art.megatron.dsv41.layer import (  # noqa: E402
    DSV41_AC_MODE_ENV,
    DSV41_FUSED_MHC_ENV,
    Dsv41AcPlan,
    Dsv41MhcOffloadController,
    Dsv41MoELayer,
    Dsv41RMSNorm,
    Dsv41SharedExpertMLP,
    Dsv41TransformerLayer,
    build_dsv41_ac_plan,
    dsv41_ac_calibration_scope,
    dsv41_fused_mhc_enabled,
    parse_dsv41_ac_mode,
    resolve_collective_ac_inputs,
)
from art.megatron.dsv41.megatron_integration import (  # noqa: E402
    attach_engram_tables_to_decoder,
    install_dsv41_decoder_runtime,
)
from art.megatron.dsv41.mxfp4_experts import (  # noqa: E402
    DSV41_COALESCED_MXFP4_ENV,
    DSV41_FUSED_SWIGLU_ENV,
    DSV41_MOE_TAIL_CACHE_ENV,
    Dsv41MoeTailCache,
    Dsv41MoeTailCacheStats,
    dsv41_coalesced_mxfp4_enabled,
    dsv41_fused_swiglu_enabled,
    dsv41_moe_tail_cache_enabled,
    is_moe_tail_combine_skip_active,
    mark_moe_tail_fc2_skipped,
    moe_tail_recompute_skip_scope,
    replace_forward_value,
)

_GIB = 1024**3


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
    """Small deterministic DeepSeek-V4.1 config exercising all architectural features."""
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


def _init_dsv41_model_with_lora(
    cfg: Dsv41Config,
    *,
    seed: int = 123,
    dtype: torch.dtype = torch.float32,
    train_router: bool = True,
) -> tuple[Dsv41Model, NgramHashState, dict[int, HostEngramTable]]:
    """Build a deterministic `Dsv41Model` with MXFP4 experts, Engram tables, and non-zero LoRA."""
    torch.manual_seed(seed)
    model = Dsv41Model(cfg, dtype=dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if (
                "norm" in name
                or name.endswith(".scale")
                or (name.endswith("weight") and param.ndim == 1)
            ):
                param.fill_(1.0)
            elif (
                name.endswith(".base") or "attn_sink" in name or name.endswith(".bias")
            ):
                param.normal_(0.0, 0.05)
            else:
                param.normal_(0.0, 0.08)
        for layer in model.layers:
            dlayer = cast(Dsv41TransformerLayer, layer)
            fc1 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc1)
            fc2 = cast(FrozenMxfp4GroupedLinear, dlayer.mlp.experts.linear_fc2)
            w13 = (
                torch.randn(
                    cfg.n_routed_experts,
                    2 * cfg.moe_intermediate_size,
                    cfg.hidden_size,
                )
                * 0.1
            )
            p13, s13 = quant_mxfp4(w13)
            w2 = (
                torch.randn(
                    cfg.n_routed_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                )
                * 0.1
            )
            p2, s2 = quant_mxfp4(w2)
            for e in range(cfg.n_routed_experts):
                fc1.load_expert_mxfp4(e, p13[e], s13[e])
                fc2.load_expert_mxfp4(e, p2[e], s2[e])

    apply_dsv41_model_lora(model, rank=2, alpha=4.0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Non-zero lora_B ensures fc2/fc1/attn LoRA paths contribute to forward & dgrad!
                param.normal_(0.0, 0.05)
            if train_router and ".router.weight" in name:
                param.requires_grad_(True)

    token_map = (
        np.arange(cfg.vocab_size, dtype=np.int64) % cfg.engram_compressed_vocab_size
    )
    hash_state = NgramHashState(model.engram_layout, token_map)
    tables: dict[int, HostEngramTable] = {}
    for lid in cfg.engram_layer_ids:
        n_rows = model.engram_layout.num_embeddings_by_layer[lid]
        raw = torch.randn(n_rows, cfg.engram_head_dim) * 0.2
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


def _assert_tensor_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    mean_tol: float = 1e-3,
    max_tol: float = 1e-2,
    rel_tol: float | None = None,
) -> None:
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in actual"
    assert torch.isfinite(expected).all(), f"{label}: non-finite values in expected"
    diff = (actual.float() - expected.float()).abs()
    mean_diff = float(diff.mean().item())
    max_diff = float(diff.max().item())
    assert mean_diff < mean_tol, f"{label}: mean|d|={mean_diff:.3e} >= {mean_tol:.3e}"
    assert max_diff < max_tol, f"{label}: max|d|={max_diff:.3e} >= {max_tol:.3e}"
    if rel_tol is not None:
        denom = float(expected.float().norm().item())
        if denom > 1e-6:
            rel_diff = float(diff.norm().item()) / denom
            assert rel_diff < rel_tol, (
                f"{label}: rel_diff={rel_diff:.3e} >= {rel_tol:.3e}"
            )


def _assert_bf16_ulp_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    max_ulps: float = 2.0,
    rel_tol: float = 1e-2,
    atol: float = 1e-3,
) -> None:
    """Compare BF16 tensors using relative + BF16-ULP bounds (scale-invariant across CPU/GPU)."""
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in actual"
    assert torch.isfinite(expected).all(), f"{label}: non-finite values in expected"
    a = actual.float()
    e = expected.float()
    diff = (a - e).abs()
    bf16_eps = float(torch.finfo(torch.bfloat16).eps)
    ulp_bound = torch.maximum(
        torch.full_like(e, atol),
        torch.maximum(a.abs(), e.abs()) * (max_ulps * bf16_eps),
    )
    worst = float((diff - ulp_bound).max().item())
    assert worst <= 0.0, (
        f"{label}: elementwise diff exceeded {max_ulps} BF16 ULPs "
        f"(max|d|={float(diff.max().item()):.3e}, max_excess={worst:.3e})"
    )
    denom = float(e.norm().item())
    if denom > 1e-6:
        rel_diff = float(diff.norm().item()) / denom
        assert rel_diff < rel_tol, f"{label}: rel_diff={rel_diff:.3e} >= {rel_tol:.3e}"


def _assert_grad_parity(
    grads_a: dict[str, torch.Tensor],
    grads_b: dict[str, torch.Tensor],
    *,
    prefix: str,
    mean_tol: float = 1e-3,
    max_tol: float = 1e-2,
    rel_tol: float = 1e-3,
) -> None:
    assert set(grads_a.keys()) == set(grads_b.keys()), (
        f"{prefix}: grad key mismatch {set(grads_a) ^ set(grads_b)}"
    )
    assert len(grads_a) > 0, f"{prefix}: expected non-empty trainable gradients"
    for name in sorted(grads_a):
        _assert_tensor_parity(
            grads_a[name],
            grads_b[name],
            label=f"{prefix}.{name}",
            mean_tol=mean_tol,
            max_tol=max_tol,
            rel_tol=rel_tol,
        )


def _collect_trainable_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for trainable param {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            grads[name] = param.grad.detach().float().clone()
    return grads


def _set_all_perf_toggles(
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool,
    ac_mode: str = "auto",
) -> None:
    val = "1" if enabled else "0"
    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, val)
    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, val)
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, val)
    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, val)
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, val)
    monkeypatch.setenv(DSV41_AC_MODE_ENV, ac_mode)


# ---------------------------------------------------------------------------
# 1. Env-var escape hatches
# ---------------------------------------------------------------------------


def test_perf_env_var_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        DSV41_FUSED_MHC_ENV,
        DSV41_COALESCED_MXFP4_ENV,
        DSV41_MOE_TAIL_CACHE_ENV,
        DSV41_FUSED_SWIGLU_ENV,
        DSV41_ASYNC_ENGRAM_ENV,
        DSV41_AC_MODE_ENV,
    ):
        monkeypatch.delenv(var, raising=False)

    assert dsv41_fused_mhc_enabled() is True
    assert dsv41_coalesced_mxfp4_enabled() is True
    assert dsv41_moe_tail_cache_enabled() is False
    assert dsv41_fused_swiglu_enabled() is True
    assert dsv41_async_engram_enabled() is True
    assert parse_dsv41_ac_mode() == "full"

    for var, fn in (
        (DSV41_FUSED_MHC_ENV, dsv41_fused_mhc_enabled),
        (DSV41_COALESCED_MXFP4_ENV, dsv41_coalesced_mxfp4_enabled),
        (DSV41_MOE_TAIL_CACHE_ENV, dsv41_moe_tail_cache_enabled),
        (DSV41_FUSED_SWIGLU_ENV, dsv41_fused_swiglu_enabled),
        (DSV41_ASYNC_ENGRAM_ENV, dsv41_async_engram_enabled),
    ):
        monkeypatch.setenv(var, "0")
        assert fn() is False
        monkeypatch.setenv(var, "false")
        assert fn() is False
        monkeypatch.setenv(var, "1")
        assert fn() is True

    for mode in ("auto", "full", "selective"):
        monkeypatch.setenv(DSV41_AC_MODE_ENV, mode.upper())
        assert parse_dsv41_ac_mode() == mode

    monkeypatch.setenv(DSV41_AC_MODE_ENV, "bogus")
    with pytest.raises(ValueError, match="ART_DSV41_AC_MODE"):
        parse_dsv41_ac_mode()


# ---------------------------------------------------------------------------
# 2. Lever 1: mHC + 20-iter Sinkhorn + FP32 RMSNorm parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mhc_sinkhorn_and_rmsnorm_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    torch.manual_seed(7)
    b, s, d, hc = 2, 19, 64, 4

    # 2A. Dsv41RMSNorm parity (eps=1e-20, FP32 accumulation + weight mul)
    norm = Dsv41RMSNorm(d, eps=1e-20, dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(d, dtype=dtype) * 0.5 + 1.0)
    x_base = torch.randn(b, s, d, dtype=dtype) * 2.0
    grad_out = torch.randn(b, s, d, dtype=dtype)

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "1")
    x1 = x_base.clone().requires_grad_(True)
    y1 = norm(x1)
    y1.backward(grad_out)
    gx1 = x1.grad.detach().clone()
    gw1 = cast(torch.Tensor, norm.weight.grad).detach().clone()
    norm.zero_grad()

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "0")
    x0 = x_base.clone().requires_grad_(True)
    y0 = norm(x0)
    y0.backward(grad_out)
    gx0 = x0.grad.detach().clone()
    gw0 = cast(torch.Tensor, norm.weight.grad).detach().clone()
    norm.zero_grad()

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = norm.weight.detach().clone().requires_grad_(True)
    xf = x_ref.float()
    y_ref = (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-20) * w_ref.float()
    ).to(dtype)
    y_ref.backward(grad_out)

    _assert_tensor_parity(y1, y0, label=f"rmsnorm.y[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(y1, y_ref, label=f"rmsnorm.y_ref[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(gx1, gx0, label=f"rmsnorm.gx[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(gw1, gw0, label=f"rmsnorm.gw[{dtype}]", rel_tol=1e-3)

    # 2B. Dsv41HyperConnection (mixes + hc_pre + hc_post) ON vs OFF
    hc_mod_on = Dsv41HyperConnection(
        hidden_size=d, hc_mult=hc, hc_sinkhorn_iters=20, hc_eps=1e-6
    )
    with torch.no_grad():
        hc_mod_on.fn.normal_(0.0, 0.1)
        hc_mod_on.base.normal_(0.0, 0.2)
        hc_mod_on.scale.copy_(torch.tensor([0.3, 0.25, 0.4], dtype=torch.float32))
    hc_mod_off = copy.deepcopy(hc_mod_on)

    h_base = torch.randn(b, s, hc, d, dtype=dtype) * 0.8
    sub_base = torch.randn(b, s, d, dtype=dtype) * 0.5
    g_h = torch.randn(b, s, hc, d, dtype=dtype)

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "1")
    h1 = h_base.clone().requires_grad_(True)
    s1 = sub_base.clone().requires_grad_(True)
    pre1, post1, comb1 = hc_mod_on.mixes(h1)
    inp1 = Dsv41HyperConnection.hc_pre(h1, pre1)
    out1 = Dsv41HyperConnection.hc_post(s1 + inp1 * 0.25, h1, post1, comb1)
    out1.backward(g_h)

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "0")
    h0 = h_base.clone().requires_grad_(True)
    s0 = sub_base.clone().requires_grad_(True)
    pre0, post0, comb0 = hc_mod_off.mixes(h0)
    inp0 = Dsv41HyperConnection.hc_pre(h0, pre0)
    out0 = Dsv41HyperConnection.hc_post(s0 + inp0 * 0.25, h0, post0, comb0)
    out0.backward(g_h)

    _assert_tensor_parity(pre1, pre0, label=f"mhc.pre[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(post1, post0, label=f"mhc.post[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(comb1, comb0, label=f"mhc.comb[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(inp1, inp0, label=f"mhc.inp[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(out1, out0, label=f"mhc.out[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(h1.grad, h0.grad, label=f"mhc.gh[{dtype}]", rel_tol=1e-3)
    _assert_tensor_parity(s1.grad, s0.grad, label=f"mhc.gs[{dtype}]", rel_tol=1e-3)
    for pname in ("fn", "base", "scale"):
        _assert_tensor_parity(
            getattr(hc_mod_on, pname).grad,
            getattr(hc_mod_off, pname).grad,
            label=f"mhc.param.{pname}[{dtype}]",
            rel_tol=1e-3,
        )

    # Verify doubly-stochastic Sinkhorn property (row & col sums ~ 1.0)
    row_sums = comb1.float().sum(dim=-1)
    col_sums = comb1.float().sum(dim=-2)
    assert (row_sums - 1.0).abs().max().item() < 1e-4
    assert (col_sums - 1.0).abs().max().item() < 1e-4


# ---------------------------------------------------------------------------
# 3. Lever 2A: Coalesced + active-only MXFP4 expert dequant
# ---------------------------------------------------------------------------


def test_active_only_mxfp4_dequant_skips_empty_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    e_total, m, k = 8, 16, 64
    w = torch.randn(e_total, m, k, dtype=torch.float32) * 0.3
    packed, scales = quant_mxfp4(w)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "0")
    full_ref = dequant_mxfp4_3d(packed, scales, dtype=torch.bfloat16)

    # Active experts: {1, 3, 6}; empty experts: {0, 2, 4, 5, 7}.
    tokens_per_expert = torch.tensor([0, 5, 0, 3, 0, 0, 2, 0], dtype=torch.int64)
    sentinel = -999.0
    out_active = torch.full((e_total, m, k), sentinel, dtype=torch.bfloat16)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "1")
    res = dequant_mxfp4_3d(
        packed,
        scales,
        dtype=torch.bfloat16,
        out=out_active,
        tokens_per_expert=tokens_per_expert,
    )
    assert res is out_active
    for e in range(e_total):
        if int(tokens_per_expert[e].item()) > 0:
            assert torch.equal(res[e], full_ref[e]), f"Active expert {e} mismatch"
        else:
            assert (res[e] == sentinel).all(), (
                f"Empty expert {e} should not have been touched!"
            )

    # All-empty batch: zero experts should be touched.
    zero_counts = torch.zeros(e_total, dtype=torch.int64)
    out_empty = torch.full((e_total, m, k), sentinel, dtype=torch.bfloat16)
    res_empty = dequant_mxfp4_3d(
        packed,
        scales,
        dtype=torch.bfloat16,
        out=out_empty,
        tokens_per_expert=zero_counts,
    )
    assert (res_empty == sentinel).all()

    # Legacy OFF path ignores tokens_per_expert and dequants all experts.
    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "0")
    out_legacy = torch.full((e_total, m, k), sentinel, dtype=torch.bfloat16)
    res_legacy = dequant_mxfp4_3d(
        packed,
        scales,
        dtype=torch.bfloat16,
        out=out_legacy,
        tokens_per_expert=tokens_per_expert,
    )
    assert torch.equal(res_legacy, full_ref)

    # Verify FrozenMxfp4GroupedLinear fwd + bwd parity on sparse tokens_per_expert.
    lin = FrozenMxfp4GroupedLinear(e_total, k, m)
    for e in range(e_total):
        lin.load_expert_mxfp4(e, packed[e], scales[e])
    x_base = torch.randn(10, k, dtype=torch.bfloat16)
    g_out = torch.randn(10, m, dtype=torch.bfloat16)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "1")
    x1 = x_base.clone().requires_grad_(True)
    y1, _ = lin(x1, tokens_per_expert)
    y1.backward(g_out)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "0")
    x0 = x_base.clone().requires_grad_(True)
    y0, _ = lin(x0, tokens_per_expert)
    y0.backward(g_out)

    _assert_tensor_parity(y1, y0, label="mxfp4_grouped.y", rel_tol=1e-3)
    _assert_tensor_parity(x1.grad, x0.grad, label="mxfp4_grouped.gx", rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 4. Lever 3: Fused clamped-SwiGLU (concat + split + probs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_probs", [False, True])
def test_clamped_swiglu_fwd_bwd_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    with_probs: bool,
) -> None:
    torch.manual_seed(19)
    n, h = 37, 96
    # Span well beyond [-10, 10] to exercise both upper/lower clamps!
    gate_base = torch.randn(n, h, dtype=dtype) * 6.0
    up_base = torch.randn(n, h, dtype=dtype) * 8.0
    cat_base = torch.cat([gate_base, up_base], dim=-1)
    probs_base = torch.rand(n, 1, dtype=dtype) + 0.1 if with_probs else None
    g_out = torch.randn(n, h, dtype=dtype)

    # Exact FP32 reference
    cat_ref = cat_base.clone().requires_grad_(True)
    probs_ref = (
        probs_base.clone().requires_grad_(True) if probs_base is not None else None
    )
    g_r, u_r = cat_ref.chunk(2, dim=-1)
    y_ref_f32 = F.silu(g_r.float().clamp(max=10.0)) * u_r.float().clamp(-10.0, 10.0)
    if probs_ref is not None:
        y_ref_f32 = y_ref_f32 * probs_ref.float()
    y_ref = y_ref_f32.to(dtype)
    y_ref.backward(g_out)

    def _check(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
        if dtype == torch.bfloat16:
            _assert_bf16_ulp_parity(actual, expected, label=label)
        else:
            _assert_tensor_parity(actual, expected, label=label, rel_tol=1e-3)

    # Concat ON vs OFF
    for enabled, tag in ((True, "on"), (False, "off")):
        monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "1" if enabled else "0")
        c = cat_base.clone().requires_grad_(True)
        p = probs_base.clone().requires_grad_(True) if probs_base is not None else None
        y = apply_swiglu_with_limit(c, limit=10.0, probs=p)
        y.backward(g_out)
        _check(y, y_ref, f"swiglu_cat_{tag}.y")
        _check(c.grad, cat_ref.grad, f"swiglu_cat_{tag}.gc")
        if p is not None and probs_ref is not None:
            _check(p.grad, probs_ref.grad, f"swiglu_cat_{tag}.gp")

    # Split (gate, up) ON vs reference
    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "1")
    g = gate_base.clone().requires_grad_(True)
    u = up_base.clone().requires_grad_(True)
    p = probs_base.clone().requires_grad_(True) if probs_base is not None else None
    y_split = apply_swiglu_with_limit(g, up=u, limit=10.0, probs=p)
    y_split.backward(g_out)
    _check(y_split, y_ref, "swiglu_split.y")
    ref_cat_grad = cat_ref.grad
    _check(g.grad, ref_cat_grad[..., :h], "swiglu_split.gg")
    _check(u.grad, ref_cat_grad[..., h:], "swiglu_split.gu")

    # Dsv41SharedExpertMLP ON vs OFF parity
    mlp_on = Dsv41SharedExpertMLP(
        hidden_size=32, intermediate_size=48, swiglu_limit=10.0, dtype=dtype
    )
    mlp_off = copy.deepcopy(mlp_on)
    x_s = torch.randn(2, 11, 32, dtype=dtype) * 3.0
    g_s = torch.randn(2, 11, 32, dtype=dtype)

    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "1")
    x1 = x_s.clone().requires_grad_(True)
    o1 = mlp_on(x1)
    o1.backward(g_s)

    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "0")
    x0 = x_s.clone().requires_grad_(True)
    o0 = mlp_off(x0)
    o0.backward(g_s)

    _check(o1, o0, f"shared_mlp.y[{dtype}]")
    _check(x1.grad, x0.grad, f"shared_mlp.gx[{dtype}]")


# ---------------------------------------------------------------------------
# 5. Lever 2B: moe_tail AC recompute cache + HybridEP combine-skip scope
# ---------------------------------------------------------------------------


def test_moe_tail_cache_skips_fc2_and_preserves_exact_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _mini_dsv41_config(num_layers=8)
    model_base, hash_state, _ = _init_dsv41_model_with_lora(
        cfg, seed=31, dtype=torch.float32, train_router=True
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    engram_hashes = hash_state.hash_batch(tokens)

    # Baseline: recompute=False, all optimizations OFF
    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_norec = copy.deepcopy(model_base)
    logits_norec = m_norec(tokens, engram_hashes=engram_hashes, recompute=False)
    F.cross_entropy(
        logits_norec.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()
    grads_norec = _collect_trainable_grads(m_norec)

    # Full AC with moe_tail cache OFF
    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_off = copy.deepcopy(model_base)
    logits_off = m_off(tokens, engram_hashes=engram_hashes, recompute=True)
    F.cross_entropy(
        logits_off.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()
    grads_off = _collect_trainable_grads(m_off)

    # Full AC with moe_tail cache ON (explicit cache object to inspect stats!)
    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "1")
    cache = Dsv41MoeTailCache()
    m_on = copy.deepcopy(model_base)
    logits_on = m_on(
        tokens,
        engram_hashes=engram_hashes,
        recompute=True,
        moe_tail_cache=cache,
    )
    F.cross_entropy(
        logits_on.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()
    grads_on = _collect_trainable_grads(m_on)

    assert cache.stats.stores == cfg.num_hidden_layers
    assert cache.stats.hits == cfg.num_hidden_layers
    assert cache.stats.skipped_fc2_calls == cfg.num_hidden_layers
    assert cache.stats.misses == 0
    assert len(cache._entries) == 0, (
        "moe_tail cache must release all saved tensors after backward"
    )

    # Verify exact parity on logits AND every LoRA + router gradient (including fc2 LoRA & Layer 0!)
    _assert_tensor_parity(
        logits_on, logits_norec, label="moe_tail.logits_vs_norec", rel_tol=1e-3
    )
    _assert_tensor_parity(
        logits_on, logits_off, label="moe_tail.logits_vs_off", rel_tol=1e-3
    )
    _assert_grad_parity(grads_on, grads_norec, prefix="moe_tail_vs_norec")
    _assert_grad_parity(grads_on, grads_off, prefix="moe_tail_vs_off")

    # Verify fc2 LoRA & router grads are genuinely non-zero (not vacuous zeros!)
    fc2_lora_grads = [v for k, v in grads_on.items() if "linear_fc2" in k]
    router_grads = [v for k, v in grads_on.items() if ".router.weight" in k]
    l0_grads = [v for k, v in grads_on.items() if k.startswith("layers.0.")]
    assert len(fc2_lora_grads) > 0 and any(
        g.abs().max().item() > 1e-6 for g in fc2_lora_grads
    )
    assert len(router_grads) > 0 and any(
        g.abs().max().item() > 1e-6 for g in router_grads
    )
    assert len(l0_grads) > 0 and any(g.abs().max().item() > 1e-6 for g in l0_grads)


def test_moe_tail_combine_skip_scope_semantics() -> None:
    """Verify combine-skip only triggers after fc2 base forward was skipped in the same scope."""
    assert is_moe_tail_combine_skip_active() is False

    with moe_tail_recompute_skip_scope():
        assert is_moe_tail_combine_skip_active() is False
        mark_moe_tail_fc2_skipped()
        assert is_moe_tail_combine_skip_active() is True

    assert is_moe_tail_combine_skip_active() is False


# ---------------------------------------------------------------------------
# 6. Lever 4: Async pre-pinned Engram + staging reuse + recompute cache + shm
# ---------------------------------------------------------------------------


def test_async_engram_staging_reuse_recompute_cache_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _mini_dsv41_config(num_layers=8)
    model_base, hash_state, tables = _init_dsv41_model_with_lora(
        cfg, seed=53, dtype=torch.float32, train_router=True
    )

    # 6A. Verify EngramPrefetchManager reuses staging slots across steps
    # and serves AC recompute from cache without re-gathering!
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    pm = EngramPrefetchManager()
    dev = torch.device("cpu")
    try:
        for step in range(3):
            tokens = torch.randint(0, cfg.vocab_size, (1, 14))
            ids_by_layer = hash_state.hash_batch(tokens)
            pm.begin_step(cache_recompute_layers=set(cfg.engram_layer_ids))
            for lid in cfg.engram_layer_ids:
                pm.prefetch(lid, tables[lid], ids_by_layer[lid], dev)
            fwd_rows = {
                lid: pm.consume(lid, tables[lid], ids_by_layer[lid], dev)
                for lid in cfg.engram_layer_ids
            }
            # Simulate AC recompute consuming each cached layer a second time!
            for lid in cfg.engram_layer_ids:
                pm.prefetch(lid, tables[lid], ids_by_layer[lid], dev)
                recomp = pm.consume(lid, tables[lid], ids_by_layer[lid], dev)
                assert torch.equal(
                    recomp[0].view(torch.uint8), fwd_rows[lid][0].view(torch.uint8)
                )
                assert torch.equal(
                    recomp[1].view(torch.uint8), fwd_rows[lid][1].view(torch.uint8)
                )
            pm.clear_recompute_cache()
            # Staging buffers allocated ONLY on step 0 (once per Engram layer)!
            assert pm.stats.staging_allocs == len(cfg.engram_layer_ids), (
                f"Step {step}: expected constant staging_allocs={len(cfg.engram_layer_ids)}, "
                f"got {pm.stats.staging_allocs}"
            )
        assert pm.stats.async_prefetches == 3 * len(cfg.engram_layer_ids)
        assert pm.stats.recompute_cache_stores == 3 * len(cfg.engram_layer_ids)
        assert pm.stats.recompute_cache_hits == 3 * len(cfg.engram_layer_ids)
        assert pm.stats.sync_fallbacks == 0
    finally:
        pm.close()

    # 6B. Verify POSIX shared-memory table works with gather_raw_into + async prefetch + cleanup!
    lid0 = cfg.engram_layer_ids[0]
    src_table = tables[lid0]
    tag = f"art_dsv41_a1_{lid0}_{int(np.random.default_rng(7).integers(1, 1_000_000))}"
    shm_owner = HostEngramTable.create_shm(
        src_table.num_embeddings, src_table.head_dim, name_prefix=tag
    )
    shm_reader = HostEngramTable.attach_shm(
        f"{tag}_w", f"{tag}_s", src_table.num_embeddings, src_table.head_dim
    )
    try:
        shm_owner.weight_fp8.view(torch.uint8).copy_(
            src_table.weight_fp8.view(torch.uint8)
        )
        shm_owner.scale_e8m0.view(torch.uint8).copy_(
            src_table.scale_e8m0.view(torch.uint8)
        )
        # Unlink immediately after attach (POSIX keeps existing mappings valid!).
        shm_owner.unlink_shm()

        sample_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64)
        w_ref, s_ref = src_table.gather_raw(sample_ids)
        w_buf = torch.empty(sample_ids.numel(), src_table.head_dim, dtype=torch.uint8)
        s_buf = torch.empty(
            sample_ids.numel(), src_table.head_dim // 32, dtype=torch.uint8
        )
        shm_reader.gather_raw_into(sample_ids, w_buf, s_buf)
        assert torch.equal(
            w_buf, w_ref.view(torch.uint8).reshape(-1, src_table.head_dim)
        )
        assert torch.equal(
            s_buf, s_ref.view(torch.uint8).reshape(-1, src_table.head_dim // 32)
        )

        pm_shm = EngramPrefetchManager()
        try:
            pm_shm.begin_step()
            pm_shm.prefetch(lid0, shm_reader, sample_ids, dev)
            w_t, s_t = pm_shm.consume(lid0, shm_reader, sample_ids, dev)
            assert torch.equal(w_t.view(torch.uint8), w_ref.view(torch.uint8))
            assert torch.equal(s_t.view(torch.uint8), s_ref.view(torch.uint8))
        finally:
            pm_shm.close()
    finally:
        shm_reader.close()
        shm_owner.close()

    # 6C. Verify Dsv41Engram forward + backward parity (fused ON vs OFF + engram_mask)
    e_ids = hash_state.hash_batch(torch.randint(0, cfg.vocab_size, (1, 10)))[lid0]
    engram_mod = Dsv41Engram(
        layer_id=lid0,
        hidden_size=cfg.hidden_size,
        hc_mult=cfg.hc_mult,
        n_hash_cols=int(e_ids.shape[-1]),
        head_dim=cfg.engram_head_dim,
        eps=cfg.rms_norm_eps,
        dtype=torch.float32,
    )
    with torch.no_grad():
        for p in engram_mod.parameters():
            p.normal_(0.0, 0.2)
            p.requires_grad_(False)
    engram_mod.set_host_table(tables[lid0])
    h_in = torch.randn(1, 10, cfg.hc_mult, cfg.hidden_size, dtype=torch.float32)
    w_t, s_t = tables[lid0].gather_raw(e_ids)
    g_h = torch.randn_like(h_in)

    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    m_e1 = copy.deepcopy(engram_mod)
    m_e1.set_host_table(tables[lid0])
    h1 = h_in.clone().requires_grad_(True)
    y1 = m_e1(h1, e_ids)
    y1.backward(g_h)

    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "0")
    m_e0 = copy.deepcopy(engram_mod)
    m_e0.set_host_table(tables[lid0])
    h0 = h_in.clone().requires_grad_(True)
    y0 = m_e0(h0, e_ids)
    y0.backward(g_h)

    _assert_tensor_parity(y1, y0, label="engram.y", rel_tol=1e-3)
    _assert_tensor_parity(h1.grad, h0.grad, label="engram.gh", rel_tol=1e-3)
    assert h1.grad.abs().max().item() > 1e-5

    dq_rows = dequant_engram_rows(w_t, s_t, dtype=torch.bfloat16)
    assert dq_rows.shape == w_t.shape and dq_rows.dtype == torch.bfloat16
    assert torch.isfinite(dq_rows).all()

    mask = torch.tensor([[1, 0, 1, 1, 0, 1, 1, 1, 0, 1]], dtype=torch.bool)
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    m_mk1 = copy.deepcopy(engram_mod)
    m_mk1.set_host_table(tables[lid0])
    y_masked_on = m_mk1(h_in, e_ids, token_mask=mask)
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "0")
    m_mk0 = copy.deepcopy(engram_mod)
    m_mk0.set_host_table(tables[lid0])
    y_masked_off = m_mk0(h_in, e_ids, token_mask=mask)
    _assert_tensor_parity(
        y_masked_on, y_masked_off, label="engram.masked_y", rel_tol=1e-3
    )
    assert torch.equal(y_masked_on[~mask], h_in[~mask])

    # 6D. Full model recompute=True parity with ART_DSV41_ASYNC_ENGRAM=1 vs 0
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    engram_hashes = hash_state.hash_batch(tokens)

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    m1 = copy.deepcopy(model_base)
    pm1 = EngramPrefetchManager()
    try:
        l1 = m1(
            tokens, engram_hashes=engram_hashes, recompute=True, prefetch_manager=pm1
        )
        F.cross_entropy(l1.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
        assert pm1.stats.recompute_cache_hits == len(cfg.engram_layer_ids)
    finally:
        pm1.close()

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "0")
    m0 = copy.deepcopy(model_base)
    pm0 = EngramPrefetchManager()
    try:
        l0 = m0(
            tokens, engram_hashes=engram_hashes, recompute=True, prefetch_manager=pm0
        )
        F.cross_entropy(l0.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    finally:
        pm0.close()

    _assert_tensor_parity(l1, l0, label="model_async_engram.logits", rel_tol=1e-3)
    _assert_grad_parity(
        _collect_trainable_grads(m1),
        _collect_trainable_grads(m0),
        prefix="model_async_engram.grads",
    )


# ---------------------------------------------------------------------------
# 7. Lever 5: Dynamic selective AC memory-gating & 262K fallback
# ---------------------------------------------------------------------------


def test_ac_plan_memory_gating_h200_b300_and_262k_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prod_cfg = Dsv41Config()  # Full 40-layer DeepSeek-V4.1-Flash dims!
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")

    common_kw: dict[str, Any] = {
        "num_layers": prod_cfg.num_hidden_layers,
        "hidden_size": prod_cfg.hidden_size,
        "moe_intermediate_size": prod_cfg.moe_intermediate_size,
        "topk": prod_cfg.num_experts_per_tok,
        "num_heads": prod_cfg.num_attention_heads,
        "head_dim": prod_cfg.head_dim,
        "qk_rope_head_dim": prod_cfg.qk_rope_head_dim,
        "q_lora_rank": prod_cfg.q_lora_rank,
        "o_lora_rank": prod_cfg.o_lora_rank,
        "hc_mult": prod_cfg.hc_mult,
        "engram_layer_ids": prod_cfg.engram_layer_ids,
        "engram_head_dim": prod_cfg.engram_head_dim,
    }

    # 7A. 8x H200 @ 35K (CP=8 => s_local=4375, live free HBM ~ 59 GiB)
    plan_h200_35k = build_dsv41_ac_plan(
        **common_kw, s_local=4375, s_global=35_000, free_bytes=59 * _GIB
    )
    assert plan_h200_35k.effective_mode == "selective"
    assert plan_h200_35k.num_full_checkpointed < prod_cfg.num_hidden_layers
    assert (
        plan_h200_35k.num_attn_only_checkpointed + plan_h200_35k.num_uncheckpointed
        >= 25
    )
    assert plan_h200_35k.estimated_saved_bytes <= (59 - 15) * _GIB
    assert plan_h200_35k.safety_margin_bytes == 15 * _GIB

    # 7B. 8x H200 @ 73K (CP=8 => s_local=9125, live free HBM ~ 59 GiB)
    plan_h200_73k = build_dsv41_ac_plan(
        **common_kw, s_local=9125, s_global=73_000, free_bytes=59 * _GIB
    )
    assert plan_h200_73k.effective_mode == "selective"
    assert (
        plan_h200_73k.num_attn_only_checkpointed + plan_h200_73k.num_uncheckpointed
        >= 10
    )
    assert plan_h200_73k.use_moe_tail_cache is True
    assert plan_h200_73k.estimated_saved_bytes <= (59 - 15) * _GIB

    # 7C. 8x H200 @ 262K (CP=8 => s_local=32768, s_global=262144): MUST fall back to full + mHC offload!
    plan_h200_262k = build_dsv41_ac_plan(
        **common_kw, s_local=32_768, s_global=262_144, free_bytes=59 * _GIB
    )
    assert plan_h200_262k.effective_mode == "full"
    assert plan_h200_262k.num_full_checkpointed == prod_cfg.num_hidden_layers
    assert plan_h200_262k.use_moe_tail_cache is False
    assert plan_h200_262k.use_engram_recompute_cache is False
    assert plan_h200_262k.allow_mhc_offload is True

    # 7D. 4x B300 @ 15K (CP=4 => s_local=3750, live free HBM ~ 146 GiB): ALL 40 layers "none"!
    plan_b300_15k = build_dsv41_ac_plan(
        **common_kw, s_local=3750, s_global=15_000, free_bytes=146 * _GIB
    )
    assert plan_b300_15k.effective_mode == "selective"
    assert plan_b300_15k.num_uncheckpointed == prod_cfg.num_hidden_layers
    assert plan_b300_15k.num_full_checkpointed == 0
    assert plan_b300_15k.allow_mhc_offload is False
    assert plan_b300_15k.estimated_saved_bytes <= (146 - 15) * _GIB

    # 7E. 4x B300 @ 262K (CP=4 => s_local=65536, s_global=262144): MUST fall back to full + mHC offload!
    plan_b300_262k = build_dsv41_ac_plan(
        **common_kw, s_local=65_536, s_global=262_144, free_bytes=146 * _GIB
    )
    assert plan_b300_262k.effective_mode == "full"
    assert plan_b300_262k.num_full_checkpointed == prod_cfg.num_hidden_layers
    assert plan_b300_262k.use_moe_tail_cache is False
    assert plan_b300_262k.allow_mhc_offload is True

    # 7F. Tight HBM (< 15 GiB safety margin) even at short context falls back cleanly to full!
    plan_tight = build_dsv41_ac_plan(
        **common_kw, s_local=2048, s_global=16_384, free_bytes=12 * _GIB
    )
    assert plan_tight.effective_mode == "full"
    assert plan_tight.num_full_checkpointed == prod_cfg.num_hidden_layers
    assert plan_tight.use_moe_tail_cache is False
    assert plan_tight.use_engram_recompute_cache is False

    # 7G. Explicit ART_DSV41_AC_MODE=full forces full AC while permitting moe_tail cache when budget allows.
    monkeypatch.setenv(DSV41_AC_MODE_ENV, "full")
    plan_forced_full = build_dsv41_ac_plan(
        **common_kw, s_local=4375, s_global=35_000, free_bytes=59 * _GIB
    )
    assert plan_forced_full.effective_mode == "full"
    assert plan_forced_full.num_full_checkpointed == prod_cfg.num_hidden_layers
    assert plan_forced_full.use_moe_tail_cache is True

    # 7H. Explicit ART_DSV41_AC_MODE=selective forces selective when budget allows (respecting 15 GiB margin!).
    monkeypatch.setenv(DSV41_AC_MODE_ENV, "selective")
    plan_forced_sel = build_dsv41_ac_plan(
        **common_kw, s_local=4375, s_global=35_000, free_bytes=59 * _GIB
    )
    assert plan_forced_sel.effective_mode == "selective"
    assert plan_forced_sel.num_full_checkpointed < prod_cfg.num_hidden_layers


# ---------------------------------------------------------------------------
# 8. End-to-end Stacked Parity: Standalone, Prefix-Tree (ratio=1,2), R3, Megatron
# ---------------------------------------------------------------------------


def test_stacked_all_levers_parity_standalone_prefix_tree_r3_and_megatron_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _mini_dsv41_config(num_layers=8)
    model_base, hash_state, tables = _init_dsv41_model_with_lora(
        cfg, seed=97, dtype=torch.float32, train_router=True
    )

    # --- Case A: Standalone sequence, all 5 levers ON vs OFF ---
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    engram_hashes = hash_state.hash_batch(tokens)

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_off = copy.deepcopy(model_base)
    l_off = m_off(tokens, engram_hashes=engram_hashes, recompute=True)
    F.cross_entropy(l_off.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    g_off = _collect_trainable_grads(m_off)

    # Exercise selective plan ("none"/"attn_only") via free_bytes_override=20 GiB!
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")
    plans_out: list[Dsv41AcPlan] = []
    m_on = copy.deepcopy(model_base)
    l_on = m_on(
        tokens,
        engram_hashes=engram_hashes,
        recompute=True,
        free_bytes_override=20 * _GIB,
        ac_plan_out=plans_out,
    )
    F.cross_entropy(l_on.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    g_on = _collect_trainable_grads(m_on)

    assert len(plans_out) == 1 and plans_out[0].effective_mode == "selective"
    _assert_tensor_parity(l_on, l_off, label="standalone.logits", rel_tol=1e-3)
    _assert_grad_parity(g_on, g_off, prefix="standalone.grads")

    # --- Case B: Prefix-tree packed varlen batch (ratios=(1, 2) + branching + independent seq) ---
    # Tree layout (16 tokens total):
    #   seg 0: shared root [0..3] (parent 0)
    #   seg 1: branch A [4..7] (parent 0)
    #   seg 2: branch B [8..11] (parent 0)
    #   seg 3: independent sequence [12..15] (parent 3)
    group_ids = torch.tensor([[0] * 4 + [1] * 4 + [2] * 4 + [3] * 4], dtype=torch.long)
    parent_ids = torch.tensor([[0] * 4 + [0] * 4 + [0] * 4 + [3] * 4], dtype=torch.long)
    pos_ids = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 0, 1, 2, 3]], dtype=torch.long
    )
    pt_state = build_dsv41_prefix_tree_state(
        position_ids=pos_ids,
        group_ids=group_ids,
        parent_ids=parent_ids,
        sliding_window=cfg.sliding_window,
    )
    pt_tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    pt_targets = torch.randint(0, cfg.vocab_size, (1, 16))
    pt_hashes = hash_state.hash_batch(
        pt_tokens, group_ids=group_ids, parent_ids=parent_ids
    )

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_pt_off = copy.deepcopy(model_base)
    l_pt_off = m_pt_off(
        pt_tokens,
        engram_hashes=pt_hashes,
        prefix_tree=pt_state,
        recompute=True,
    )
    F.cross_entropy(
        l_pt_off.reshape(-1, cfg.vocab_size), pt_targets.reshape(-1)
    ).backward()
    g_pt_off = _collect_trainable_grads(m_pt_off)

    # Test BOTH full + moe_tail_cache AND selective AC on prefix-tree packed inputs!
    for ac_mode in ("full", "selective"):
        _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode=ac_mode)
        m_pt_on = copy.deepcopy(model_base)
        l_pt_on = m_pt_on(
            pt_tokens,
            engram_hashes=pt_hashes,
            prefix_tree=pt_state,
            recompute=True,
            free_bytes_override=20 * _GIB,
        )
        F.cross_entropy(
            l_pt_on.reshape(-1, cfg.vocab_size), pt_targets.reshape(-1)
        ).backward()
        g_pt_on = _collect_trainable_grads(m_pt_on)
        _assert_tensor_parity(
            l_pt_on, l_pt_off, label=f"prefix_tree_{ac_mode}.logits", rel_tol=1e-3
        )
        _assert_grad_parity(g_pt_on, g_pt_off, prefix=f"prefix_tree_{ac_mode}.grads")

    # --- Case C: R3 uint16 routing replay parity ---
    recorded_routes: list[torch.Tensor] = []
    for _ in range(cfg.num_hidden_layers):
        routes = torch.randint(
            0,
            cfg.n_routed_experts,
            (16, cfg.num_experts_per_tok),
            dtype=torch.int64,
        )
        routes[:, 1] = (routes[:, 0] + 1) % cfg.n_routed_experts
        recorded_routes.append(routes.to(torch.uint16))

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_r3_off = copy.deepcopy(model_base)
    for layer, r in zip(m_r3_off.layers, recorded_routes, strict=True):
        cast(Dsv41TransformerLayer, layer).mlp.router.set_replay_routes(r)
    l_r3_off = m_r3_off(tokens, engram_hashes=engram_hashes, recompute=True)
    F.cross_entropy(
        l_r3_off.reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()
    g_r3_off = _collect_trainable_grads(m_r3_off)

    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="full")
    m_r3_on = copy.deepcopy(model_base)
    for layer, r in zip(m_r3_on.layers, recorded_routes, strict=True):
        cast(Dsv41TransformerLayer, layer).mlp.router.set_replay_routes(r)
    l_r3_on = m_r3_on(tokens, engram_hashes=engram_hashes, recompute=True)
    F.cross_entropy(l_r3_on.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    g_r3_on = _collect_trainable_grads(m_r3_on)

    _assert_tensor_parity(l_r3_on, l_r3_off, label="r3.logits", rel_tol=1e-3)
    _assert_grad_parity(g_r3_on, g_r3_off, prefix="r3.grads")

    # --- Case D: Megatron decoder integration hook (full + moe_tail_cache + selective AC) ---
    class _MockDecoder(torch.nn.Module):
        def __init__(self, layers: torch.nn.ModuleList, final_norm: torch.nn.Module):
            super().__init__()
            self.layers = layers
            self.final_layernorm = final_norm
            self.config = SimpleNamespace(recompute_granularity="full")

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            raise AssertionError("Expected install_dsv41_decoder_runtime override")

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

    # Megatron hook OFF vs ON (full + moe_tail cache, and selective AC)
    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    gpt_off = _MockGPTModel(copy.deepcopy(model_base))
    install_dsv41_decoder_runtime([gpt_off])
    attach_engram_tables_to_decoder(gpt_off, tables, hasher=hash_state)
    out_meg_off = gpt_off(tokens)
    F.cross_entropy(
        out_meg_off.transpose(0, 1).reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()
    g_meg_off = _collect_trainable_grads(gpt_off)

    monkeypatch.setattr(
        "art.megatron.dsv41.megatron_integration.query_live_free_hbm_bytes",
        lambda _dev: 20 * _GIB,
    )
    for ac_mode in ("full", "selective"):
        _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode=ac_mode)
        gpt_on = _MockGPTModel(copy.deepcopy(model_base))
        install_dsv41_decoder_runtime([gpt_on])
        attach_engram_tables_to_decoder(gpt_on, tables, hasher=hash_state)
        out_meg_on = gpt_on(tokens)
        F.cross_entropy(
            out_meg_on.transpose(0, 1).reshape(-1, cfg.vocab_size), targets.reshape(-1)
        ).backward()
        g_meg_on = _collect_trainable_grads(gpt_on)

        last_plan = getattr(gpt_on.decoder, "_art_dsv41_last_ac_plan", None)
        assert last_plan is not None
        assert last_plan.effective_mode == ac_mode
        assert not hasattr(gpt_on.decoder, "_art_dsv41_last_moe_tail_cache")
        if ac_mode == "full":
            mstats = getattr(
                gpt_on.decoder, "_art_dsv41_last_moe_tail_cache_stats", None
            )
            assert (
                isinstance(mstats, Dsv41MoeTailCacheStats)
                and mstats.hits == cfg.num_hidden_layers
            )
            assert mstats.skipped_fc2_calls == cfg.num_hidden_layers

        _assert_tensor_parity(
            out_meg_on, out_meg_off, label=f"megatron_{ac_mode}.logits", rel_tol=1e-3
        )
        _assert_grad_parity(g_meg_on, g_meg_off, prefix=f"megatron_{ac_mode}.grads")


def test_mixed_3tier_selective_ac_and_moe_tail_cache_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise simultaneous full + attn_only + none layers with moe_tail_cache on full layers."""
    cfg = _mini_dsv41_config(num_layers=8)
    model_base, hash_state, _ = _init_dsv41_model_with_lora(
        cfg, seed=131, dtype=torch.float32, train_router=True
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    engram_hashes = hash_state.hash_batch(tokens)

    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    m_ref = copy.deepcopy(model_base)
    l_ref = m_ref(tokens, engram_hashes=engram_hashes, recompute=False)
    F.cross_entropy(l_ref.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    g_ref = _collect_trainable_grads(m_ref)

    mixed_plan = Dsv41AcPlan(
        requested_mode="auto",
        effective_mode="selective",
        layer_modes=(
            "full",
            "full",
            "full",
            "attn_only",
            "attn_only",
            "attn_only",
            "none",
            "none",
        ),
        use_moe_tail_cache=True,
        use_engram_recompute_cache=True,
        allow_mhc_offload=True,
        free_bytes=40 * _GIB,
        safety_margin_bytes=15 * _GIB,
        estimated_saved_bytes=1 * _GIB,
        s_local=16,
        s_global=16,
    )
    monkeypatch.setattr(
        "art.megatron.dsv41.layer.build_dsv41_ac_plan",
        lambda **_kw: mixed_plan,
    )
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")
    cache = Dsv41MoeTailCache()
    m_mix = copy.deepcopy(model_base)
    l_mix = m_mix(
        tokens,
        engram_hashes=engram_hashes,
        recompute=True,
        moe_tail_cache=cache,
    )
    F.cross_entropy(l_mix.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    g_mix = _collect_trainable_grads(m_mix)

    # Exactly the 3 "full" layers use moe_tail_cache; "attn_only" and "none" layers do not recompute MoE!
    assert cache.stats.stores == 3
    assert cache.stats.hits == 3
    assert cache.stats.skipped_fc2_calls == 3
    assert cache.stats.misses == 0
    _assert_tensor_parity(l_mix, l_ref, label="mixed_3tier.logits", rel_tol=1e-3)
    _assert_grad_parity(g_mix, g_ref, prefix="mixed_3tier.grads")


def test_hybrid_ep_combine_skip_hook_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HybridEPBuffer combine skip hook only skips inside active scope when probs is None."""
    import sys
    import types

    from art.megatron.dsv41.mxfp4_experts import install_hybrid_ep_combine_skip_hook

    calls: list[str] = []

    class _FakeHybridEPBuffer:
        def combine(
            self,
            hidden: torch.Tensor,
            probs: torch.Tensor | None = None,
            handle: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            del handle
            calls.append("combine")
            return hidden + 1.0, probs

        def combine_with_unpermute(
            self,
            *,
            hidden: torch.Tensor,
            probs: torch.Tensor | None = None,
            handle: Any = None,
            pad_multiple: int | None = None,
            fuse_unpermute_combine: bool = False,
            num_dispatched_tokens: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            del handle, pad_multiple, fuse_unpermute_combine, num_dispatched_tokens
            calls.append("combine_with_unpermute")
            return hidden + 2.0, probs

    fake_pkg = types.ModuleType("deep_ep")
    fake_mod = types.ModuleType("deep_ep.hybrid_ep_buffer")
    setattr(fake_mod, "HybridEPBuffer", _FakeHybridEPBuffer)
    monkeypatch.setitem(sys.modules, "deep_ep", fake_pkg)
    monkeypatch.setitem(sys.modules, "deep_ep.hybrid_ep_buffer", fake_mod)

    assert install_hybrid_ep_combine_skip_hook() is True
    # Idempotent second install returns True without double-wrapping.
    assert install_hybrid_ep_combine_skip_hook() is True

    buf = _FakeHybridEPBuffer()
    handle = SimpleNamespace(logical_num_tokens=5)
    h = torch.ones(8, 16)
    p = torch.ones(8)
    cache = Dsv41MoeTailCache()

    # Outside skip scope -> calls original methods.
    out, _ = buf.combine(h, probs=None, handle=handle)
    assert out.shape == (8, 16) and calls == ["combine"]

    # Inside skip scope with fc2 marked skipped & probs=None -> skips both combine variants!
    with cache.layer_scope(0), moe_tail_recompute_skip_scope():
        mark_moe_tail_fc2_skipped()
        s1, sp1 = buf.combine(h, probs=None, handle=handle)
        assert s1.shape == (5, 16) and sp1 is None and (s1 == 0).all()
        s2, sp2 = buf.combine_with_unpermute(hidden=h, probs=None, handle=handle)
        assert s2.shape == (5, 16) and sp2 is None and (s2 == 0).all()
        assert cache.stats.skipped_combine_calls == 2
        # When probs is not None -> MUST NOT skip (original method runs)!
        ns, nsp = buf.combine(h, probs=p, handle=handle)
        assert ns.shape == (8, 16) and nsp is p
        assert calls == ["combine", "combine"]


# ---------------------------------------------------------------------------
# 9. Review Regressions: Collective AC, 1F1B Isolation, R3/Calibration/Offload,
#    EP Empty-Token Combine Skip, Viewless Autograd, & CUDA Kernel Parity
# ---------------------------------------------------------------------------


def _make_mock_megatron_gpt(inner: Dsv41Model) -> torch.nn.Module:
    class _MockDecoder(torch.nn.Module):
        def __init__(self, layers: torch.nn.ModuleList, final_norm: torch.nn.Module):
            super().__init__()
            self.layers = layers
            self.final_layernorm = final_norm
            self.config = SimpleNamespace(recompute_granularity="full")

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            raise AssertionError("Expected install_dsv41_decoder_runtime override")

    class _MockGPTModel(torch.nn.Module):
        def __init__(self, model: Dsv41Model):
            super().__init__()
            self.dsv41_config = model.dsv41_config
            self.embedding = SimpleNamespace(word_embeddings=model.embed)
            self.embed = model.embed
            self.decoder = _MockDecoder(model.layers, model.norm)
            self.output_layer = model.output_layer

        def _preprocess(
            self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, None, None, None, None]:
            del position_ids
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

    return _MockGPTModel(inner)


def test_default_flags_skip_collective_ac_and_mem_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default flags (AC_MODE=full, MOE_TAIL_CACHE=0) must do 0 mem_get_info and 0 all_reduce."""
    import torch.distributed as dist

    monkeypatch.delenv(DSV41_AC_MODE_ENV, raising=False)
    monkeypatch.delenv(DSV41_MOE_TAIL_CACHE_ENV, raising=False)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Must not query HBM or run dist.all_reduce under defaults")

    monkeypatch.setattr("art.megatron.dsv41.layer.query_live_free_hbm_bytes", _boom)
    monkeypatch.setattr(
        "art.megatron.dsv41.megatron_integration.query_live_free_hbm_bytes", _boom
    )
    monkeypatch.setattr("art.megatron.dsv41.layer.resolve_collective_ac_inputs", _boom)
    monkeypatch.setattr(
        "art.megatron.dsv41.megatron_integration.resolve_collective_ac_inputs", _boom
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", _boom)

    cfg = _mini_dsv41_config(num_layers=8)
    model, hash_state, tables = _init_dsv41_model_with_lora(
        cfg, seed=201, dtype=torch.float32
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))
    targets = torch.randint(0, cfg.vocab_size, (1, 12))
    hashes = hash_state.hash_batch(tokens)

    # Standalone Dsv41Model
    out = model(tokens, engram_hashes=hashes, recompute=True)
    F.cross_entropy(out.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()

    # Megatron decoder hook
    gpt = _make_mock_megatron_gpt(copy.deepcopy(model))
    install_dsv41_decoder_runtime([gpt])
    attach_engram_tables_to_decoder(gpt, tables, hasher=hash_state)
    out_meg = gpt(tokens)
    F.cross_entropy(
        out_meg.transpose(0, 1).reshape(-1, cfg.vocab_size), targets.reshape(-1)
    ).backward()


def test_collective_ac_uses_non_world_group_and_propagates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When collective AC sync is enabled, use in-stage group (never WORLD) & propagate errors."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    fake_world = object()
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=fake_world))

    # 1. Passing WORLD explicitly must raise ValueError.
    with pytest.raises(ValueError, match="WORLD"):
        resolve_collective_ac_inputs(
            device=torch.device("cpu"),
            s_local=16,
            free_bytes=40 * _GIB,
            sync_group=fake_world,
        )

    # 2. With sync_group=None and no Megatron group, must NOT fall back to WORLD all_reduce.
    calls: list[Any] = []

    def _recording_all_reduce(
        tensor: torch.Tensor,
        op: Any = None,
        group: Any = None,
        **_kw: Any,
    ) -> None:
        del op
        calls.append(group)
        # Simulate peer with smaller free_bytes and larger s_local.
        tensor[0] = max(tensor[0].item(), -(30 * _GIB))
        tensor[1] = max(tensor[1].item(), 24)

    monkeypatch.setattr(dist, "all_reduce", _recording_all_reduce)
    fb, sl = resolve_collective_ac_inputs(
        device=torch.device("cpu"),
        s_local=16,
        free_bytes=40 * _GIB,
        sync_group=None,
    )
    assert calls == [] and fb == 40 * _GIB and sl == 16

    # 3. With explicit in-stage CP group in Dsv41Model + AC_MODE=auto, uses non-WORLD group!
    in_stage_cp = SimpleNamespace(name="in_stage_cp", size=lambda: 4)
    fb2, sl2 = resolve_collective_ac_inputs(
        device=torch.device("cpu"),
        s_local=16,
        free_bytes=40 * _GIB,
        sync_group=in_stage_cp,
    )
    assert calls == [in_stage_cp]
    assert fb2 == 30 * _GIB and sl2 == 24

    # 4. Collective error MUST propagate instead of silently diverging!
    def _failing_all_reduce(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("synthetic NCCL collective failure")

    monkeypatch.setattr(dist, "all_reduce", _failing_all_reduce)
    with pytest.raises(RuntimeError, match="synthetic NCCL collective failure"):
        resolve_collective_ac_inputs(
            device=torch.device("cpu"),
            s_local=16,
            free_bytes=40 * _GIB,
            sync_group=in_stage_cp,
        )

    # 5. End-to-end decoder forward with AC_MODE=auto passes cp_group (never WORLD) and propagates!
    monkeypatch.setenv(DSV41_AC_MODE_ENV, "auto")
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "0")
    cfg = _mini_dsv41_config(num_layers=8)
    model, hash_state, _ = _init_dsv41_model_with_lora(
        cfg, seed=203, dtype=torch.float32
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))
    hashes = hash_state.hash_batch(tokens)
    cp_info = Dsv41ContextParallelInfo(
        cp_rank=0,
        cp_size=4,
        cp_group=in_stage_cp,
        local_start=0,
        global_seq_len=48,
    )
    with pytest.raises(RuntimeError, match="synthetic NCCL collective failure"):
        model(
            tokens,
            engram_hashes=hashes,
            cp_info=cp_info,
            recompute=True,
            free_bytes_override=40 * _GIB,
        )


def test_engram_recompute_cache_1f1b_interleaved_microbatches_and_oom_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PP>1 1F1B interleaved fwd(mb0)->fwd(mb1)->bwd(mb0)->bwd(mb1) and OOM cleanup."""
    _set_all_perf_toggles(monkeypatch, enabled=False, ac_mode="full")
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "1")

    cfg = _mini_dsv41_config(num_layers=8)
    model_base, hash_state, tables = _init_dsv41_model_with_lora(
        cfg, seed=211, dtype=torch.float32, train_router=True
    )

    # Two distinct microbatches with DIFFERENT sequence lengths and tokens!
    tok0 = torch.randint(0, cfg.vocab_size, (1, 16))
    tgt0 = torch.randint(0, cfg.vocab_size, (1, 16))
    h0 = hash_state.hash_batch(tok0)

    tok1 = torch.randint(0, cfg.vocab_size, (1, 12))
    tgt1 = torch.randint(0, cfg.vocab_size, (1, 12))
    h1 = hash_state.hash_batch(tok1)

    # Reference: sequential non-interleaved mb0 then mb1 with async engram OFF.
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "0")
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "0")
    m_ref = copy.deepcopy(model_base)
    l0_ref = m_ref(tok0, engram_hashes=h0, recompute=True)
    F.cross_entropy(l0_ref.reshape(-1, cfg.vocab_size), tgt0.reshape(-1)).backward()
    g0_ref = _collect_trainable_grads(m_ref)
    m_ref.zero_grad()
    l1_ref = m_ref(tok1, engram_hashes=h1, recompute=True)
    F.cross_entropy(l1_ref.reshape(-1, cfg.vocab_size), tgt1.reshape(-1)).backward()
    g1_ref = _collect_trainable_grads(m_ref)

    # 1F1B interleaved on shared EngramPrefetchManager: fwd(mb0) -> fwd(mb1) -> bwd(mb0) -> bwd(mb1)!
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "1")
    m_1f1b = copy.deepcopy(model_base)
    pm = EngramPrefetchManager()
    cache0 = Dsv41MoeTailCache()
    cache1 = Dsv41MoeTailCache()
    try:
        l0 = m_1f1b(
            tok0,
            engram_hashes=h0,
            recompute=True,
            prefetch_manager=pm,
            moe_tail_cache=cache0,
        )
        l1 = m_1f1b(
            tok1,
            engram_hashes=h1,
            recompute=True,
            prefetch_manager=pm,
            moe_tail_cache=cache1,
        )
        # Shared manager's internal fallback cache must stay empty (per-microbatch caches used).
        assert len(pm._recompute_cache) == 0

        F.cross_entropy(l0.reshape(-1, cfg.vocab_size), tgt0.reshape(-1)).backward()
        g0 = _collect_trainable_grads(m_1f1b)
        m_1f1b.zero_grad()

        F.cross_entropy(l1.reshape(-1, cfg.vocab_size), tgt1.reshape(-1)).backward()
        g1 = _collect_trainable_grads(m_1f1b)

        assert pm.stats.recompute_cache_hits == 2 * len(cfg.engram_layer_ids)
        assert len(cache0._entries) == 0 and len(cache1._entries) == 0
    finally:
        pm.close()

    _assert_tensor_parity(l0, l0_ref, label="1f1b.mb0.logits", rel_tol=1e-3)
    _assert_tensor_parity(l1, l1_ref, label="1f1b.mb1.logits", rel_tol=1e-3)
    _assert_grad_parity(g0, g0_ref, prefix="1f1b.mb0.grads")
    _assert_grad_parity(g1, g1_ref, prefix="1f1b.mb1.grads")

    # 1F1B interleaved + OOM/aborted backward cleanup on Megatron decoder hook!
    gpt = _make_mock_megatron_gpt(copy.deepcopy(model_base))
    install_dsv41_decoder_runtime([gpt])
    attach_engram_tables_to_decoder(gpt, tables, hasher=hash_state)
    dec = gpt.decoder
    dec_pm = getattr(dec, "_art_dsv41_prefetch_manager")
    try:
        out0 = gpt(tok0)
        out1 = gpt(tok1)
        # Decoder must NEVER hold strong cache objects with tensors; only lightweight stats!
        assert not hasattr(dec, "_art_dsv41_last_moe_tail_cache")
        assert isinstance(
            getattr(dec, "_art_dsv41_last_moe_tail_cache_stats"),
            Dsv41MoeTailCacheStats,
        )
        assert len(dec_pm._recompute_cache) == 0

        # Simulate OOM / aborted backward: drop out0 without calling backward(),
        # then run backward on out1!
        del out0
        gc.collect()
        F.cross_entropy(
            out1.transpose(0, 1).reshape(-1, cfg.vocab_size), tgt1.reshape(-1)
        ).backward()
        assert dec_pm.stats.recompute_cache_hits == len(cfg.engram_layer_ids)
    finally:
        dec_pm.close()

    # Verify explicit cache cleanup when output graph is dropped (aborted backward) AND on forward OOM!
    oom_tail_cache = Dsv41MoeTailCache()
    m_abort = copy.deepcopy(model_base)
    out_abort = m_abort(
        tok0, engram_hashes=h0, recompute=True, moe_tail_cache=oom_tail_cache
    )
    assert len(oom_tail_cache._entries) == cfg.num_hidden_layers
    del out_abort
    gc.collect()
    assert len(oom_tail_cache._entries) == 0, (
        "Aborted backward / dropped graph must clear moe_tail_cache tensors"
    )

    # Verify forward exception partway through clears caches immediately!
    fwd_oom_cache = Dsv41MoeTailCache()
    m_fwd_oom = copy.deepcopy(model_base)
    orig_layer4_fwd = m_fwd_oom.layers[4].forward_bsh

    def _boom_layer4(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated forward OOM at layer 4")

    monkeypatch.setattr(m_fwd_oom.layers[4], "forward_bsh", _boom_layer4)
    with pytest.raises(RuntimeError, match="simulated forward OOM at layer 4"):
        m_fwd_oom(tok0, engram_hashes=h0, recompute=True, moe_tail_cache=fwd_oom_cache)
    monkeypatch.setattr(m_fwd_oom.layers[4], "forward_bsh", orig_layer4_fwd)
    assert len(fwd_oom_cache._entries) == 0


def test_ac_plan_r3_disables_selective_ac(monkeypatch: pytest.MonkeyPatch) -> None:
    """Active R3 routing replay expecting full recompute must disable attn_only/none."""
    import art.megatron.routing_replay as rr

    prod_cfg = Dsv41Config()
    common_kw: dict[str, Any] = {
        "num_layers": prod_cfg.num_hidden_layers,
        "hidden_size": prod_cfg.hidden_size,
        "moe_intermediate_size": prod_cfg.moe_intermediate_size,
        "topk": prod_cfg.num_experts_per_tok,
        "num_heads": prod_cfg.num_attention_heads,
        "head_dim": prod_cfg.head_dim,
        "qk_rope_head_dim": prod_cfg.qk_rope_head_dim,
        "q_lora_rank": prod_cfg.q_lora_rank,
        "o_lora_rank": prod_cfg.o_lora_rank,
        "hc_mult": prod_cfg.hc_mult,
        "engram_layer_ids": prod_cfg.engram_layer_ids,
        "engram_head_dim": prod_cfg.engram_head_dim,
    }
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")

    fake_r3_full = SimpleNamespace(_expect_recompute_reuse=True)
    monkeypatch.setattr(rr, "_ACTIVE_ROUTING_REPLAY_CONTROLLER", fake_r3_full)
    for mode in ("auto", "selective"):
        plan = build_dsv41_ac_plan(
            **common_kw, s_local=4375, s_global=35_000, free_bytes=59 * _GIB, mode=mode
        )
        assert plan.effective_mode == "full"
        assert plan.num_full_checkpointed == prod_cfg.num_hidden_layers
        assert plan.num_attn_only_checkpointed == 0
        assert plan.num_uncheckpointed == 0
        assert plan.allow_mhc_offload is True

    # When controller does NOT expect full recompute reuse, selective AC stays available.
    fake_r3_no_full = SimpleNamespace(_expect_recompute_reuse=False)
    monkeypatch.setattr(rr, "_ACTIVE_ROUTING_REPLAY_CONTROLLER", fake_r3_no_full)
    plan_ok = build_dsv41_ac_plan(
        **common_kw, s_local=4375, s_global=35_000, free_bytes=59 * _GIB, mode="auto"
    )
    assert plan_ok.effective_mode == "selective"
    assert plan_ok.num_full_checkpointed < prod_cfg.num_hidden_layers


def test_ac_plan_preserves_mhc_offload_on_full_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial full prefix + attn_only tail must keep allow_mhc_offload active on the full prefix."""
    prod_cfg = Dsv41Config()
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")
    plan_73k = build_dsv41_ac_plan(
        num_layers=prod_cfg.num_hidden_layers,
        s_local=9125,
        s_global=73_000,
        hidden_size=prod_cfg.hidden_size,
        moe_intermediate_size=prod_cfg.moe_intermediate_size,
        topk=prod_cfg.num_experts_per_tok,
        num_heads=prod_cfg.num_attention_heads,
        head_dim=prod_cfg.head_dim,
        qk_rope_head_dim=prod_cfg.qk_rope_head_dim,
        q_lora_rank=prod_cfg.q_lora_rank,
        o_lora_rank=prod_cfg.o_lora_rank,
        hc_mult=prod_cfg.hc_mult,
        engram_layer_ids=prod_cfg.engram_layer_ids,
        engram_head_dim=prod_cfg.engram_head_dim,
        free_bytes=59 * _GIB,
    )
    assert plan_73k.effective_mode == "selective"
    assert 1 < plan_73k.num_full_checkpointed < prod_cfg.num_hidden_layers
    assert plan_73k.allow_mhc_offload is True

    # Even with just 1 tail layer converted to attn_only (39 full), offload stays ON!
    plan_one_tail = build_dsv41_ac_plan(
        num_layers=prod_cfg.num_hidden_layers,
        s_local=9125,
        s_global=73_000,
        hidden_size=prod_cfg.hidden_size,
        moe_intermediate_size=prod_cfg.moe_intermediate_size,
        topk=prod_cfg.num_experts_per_tok,
        num_heads=prod_cfg.num_attention_heads,
        head_dim=prod_cfg.head_dim,
        qk_rope_head_dim=prod_cfg.qk_rope_head_dim,
        q_lora_rank=prod_cfg.q_lora_rank,
        o_lora_rank=prod_cfg.o_lora_rank,
        hc_mult=prod_cfg.hc_mult,
        engram_layer_ids=prod_cfg.engram_layer_ids,
        engram_head_dim=prod_cfg.engram_head_dim,
        free_bytes=19 * _GIB,
    )
    assert plan_one_tail.num_full_checkpointed > 1
    assert plan_one_tail.allow_mhc_offload is True

    # Verify Dsv41MhcOffloadController actually offloads the full prefix in mixed full/attn_only!
    cfg = _mini_dsv41_config(num_layers=8)
    model, hash_state, _ = _init_dsv41_model_with_lora(
        cfg, seed=221, dtype=torch.float32
    )
    tokens = torch.randint(0, cfg.vocab_size, (1, 16))
    targets = torch.randint(0, cfg.vocab_size, (1, 16))
    hashes = hash_state.hash_batch(tokens)
    mixed_plan = Dsv41AcPlan(
        requested_mode="auto",
        effective_mode="selective",
        layer_modes=(
            "full",
            "full",
            "full",
            "full",
            "attn_only",
            "attn_only",
            "none",
            "none",
        ),
        use_moe_tail_cache=False,
        use_engram_recompute_cache=False,
        allow_mhc_offload=True,
        free_bytes=40 * _GIB,
        safety_margin_bytes=15 * _GIB,
        estimated_saved_bytes=1 * _GIB,
        s_local=16,
        s_global=16,
    )
    monkeypatch.setattr(
        "art.megatron.dsv41.layer.build_dsv41_ac_plan", lambda **_kw: mixed_plan
    )
    offload_ctrl = Dsv41MhcOffloadController(
        num_layers=cfg.num_hidden_layers,
        offload_layers_override=5,
        min_offload_bytes=0,
    )
    logits = model(
        tokens,
        engram_hashes=hashes,
        recompute=True,
        offload_controller=offload_ctrl,
    )
    F.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1)).backward()
    # Layers 1, 2, 3 are in both offload_layers={1..5} and the full prefix {0..3}.
    assert offload_ctrl.stats.last_offloaded_layers == 3
    assert offload_ctrl.stats.total_unpacks == 3


def test_ac_plan_fixed_slope_calibration_no_step_discontinuity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixed-slope / peak calibration scopes must disable selective AC at every seq len."""
    from art.trainer_rank import _memory as tr_memory

    prod_cfg = Dsv41Config()
    _set_all_perf_toggles(monkeypatch, enabled=True, ac_mode="auto")
    common_kw: dict[str, Any] = {
        "num_layers": prod_cfg.num_hidden_layers,
        "hidden_size": prod_cfg.hidden_size,
        "moe_intermediate_size": prod_cfg.moe_intermediate_size,
        "topk": prod_cfg.num_experts_per_tok,
        "num_heads": prod_cfg.num_attention_heads,
        "head_dim": prod_cfg.head_dim,
        "qk_rope_head_dim": prod_cfg.qk_rope_head_dim,
        "q_lora_rank": prod_cfg.q_lora_rank,
        "o_lora_rank": prod_cfg.o_lora_rank,
        "hc_mult": prod_cfg.hc_mult,
        "engram_layer_ids": prod_cfg.engram_layer_ids,
        "engram_head_dim": prod_cfg.engram_head_dim,
    }
    rungs = (
        (512, 4096),
        (1024, 8192),
        (2048, 16_384),
        (4375, 35_000),
        (9125, 73_000),
        (32_768, 262_144),
    )

    for scope_factory in (
        lambda: tr_memory.fixed_slope_memory_profiles(True),
        lambda: tr_memory.bounded_forward_peaks(),
        lambda: tr_memory.direct_forward_profile(),
        lambda: dsv41_ac_calibration_scope(True),
    ):
        with scope_factory():
            for mode in ("auto", "selective"):
                for s_local, s_global in rungs:
                    plan = build_dsv41_ac_plan(
                        **common_kw,
                        s_local=s_local,
                        s_global=s_global,
                        free_bytes=120 * _GIB,
                        mode=mode,
                    )
                    assert plan.effective_mode == "full"
                    assert plan.num_full_checkpointed == prod_cfg.num_hidden_layers
                    assert plan.use_moe_tail_cache is False
                    assert plan.use_engram_recompute_cache is False
                    assert plan.allow_mhc_offload is True
                    assert plan.estimated_saved_bytes == 0


def test_moe_tail_empty_token_ep_rank_marks_combine_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EP>1 rank receiving total_recv==0 must still mark combine-skip to prevent NCCL deadlock."""
    import torch.distributed as dist

    cfg = _mini_dsv41_config(num_layers=8, n_routed_experts=4)
    fake_ep_group = SimpleNamespace(name="fake_ep")
    moe = Dsv41MoELayer(
        cfg,
        num_local_experts=2,
        expert_offset=0,
        ep_group=fake_ep_group,
        dtype=torch.float32,
    )

    monkeypatch.setattr(dist, "get_world_size", lambda _g=None: 2)
    a2a_calls: list[tuple[list[int] | None, list[int] | None]] = []

    def _fake_all_to_all_single(
        output: torch.Tensor,
        input_t: torch.Tensor,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
        group: Any = None,
    ) -> None:
        assert group is fake_ep_group
        a2a_calls.append((output_split_sizes, input_split_sizes))
        if output_split_sizes is None and input_split_sizes is None:
            # Count exchange: local rank receives 0 tokens from both EP ranks!
            output.zero_()
        else:
            output.zero_()

    monkeypatch.setattr(dist, "all_to_all_single", _fake_all_to_all_single)

    x = torch.randn(1, 6, cfg.hidden_size, dtype=torch.float32, requires_grad=True)
    cache = Dsv41MoeTailCache()
    with cache.layer_scope(0), moe_tail_recompute_skip_scope():
        assert is_moe_tail_combine_skip_active() is False
        out = moe(x, ep_tokens_sharded=True)
        assert out.shape == x.shape
        assert is_moe_tail_combine_skip_active() is True
        assert cache.stats.skipped_combine_calls == 1
        # Only dispatch all_to_all_single calls ran (counts, local_e, probs, hidden);
        # the 5th combine all_to_all_single was skipped!
        assert len(a2a_calls) == 4


def test_install_dsv41_decoder_runtime_hybrid_ep_hook_is_opt_in_and_forwards_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HybridEPBuffer must NOT be patched under default MOE_TAIL_CACHE=0 and must forward kwargs."""
    import sys
    import types

    received: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _FreshHybridEPBuffer:
        def combine(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, None]:
            received.append(("combine", args, kwargs))
            hidden = args[0] if args else kwargs["hidden"]
            return hidden + 1.0, None

        def combine_with_unpermute(
            self, *args: Any, **kwargs: Any
        ) -> tuple[torch.Tensor, None]:
            received.append(("combine_with_unpermute", args, kwargs))
            hidden = args[0] if args else kwargs["hidden"]
            return hidden + 2.0, None

    fake_pkg = types.ModuleType("deep_ep")
    fake_mod = types.ModuleType("deep_ep.hybrid_ep_buffer")
    setattr(fake_mod, "HybridEPBuffer", _FreshHybridEPBuffer)
    monkeypatch.setitem(sys.modules, "deep_ep", fake_pkg)
    monkeypatch.setitem(sys.modules, "deep_ep.hybrid_ep_buffer", fake_mod)

    cfg = _mini_dsv41_config(num_layers=8)
    model, _, _ = _init_dsv41_model_with_lora(cfg, seed=233, dtype=torch.float32)

    # 1. Default MOE_TAIL_CACHE=0 -> MUST NOT monkey-patch HybridEPBuffer!
    monkeypatch.delenv(DSV41_MOE_TAIL_CACHE_ENV, raising=False)
    gpt_default = _make_mock_megatron_gpt(copy.deepcopy(model))
    install_dsv41_decoder_runtime([gpt_default])
    assert not getattr(_FreshHybridEPBuffer, "_art_dsv41_moe_tail_hooked", False)

    # 2. Explicit MOE_TAIL_CACHE=1 -> installs hook and forwards arbitrary *args, **kwargs!
    monkeypatch.setenv(DSV41_MOE_TAIL_CACHE_ENV, "1")
    gpt_enabled = _make_mock_megatron_gpt(copy.deepcopy(model))
    install_dsv41_decoder_runtime([gpt_enabled])
    assert getattr(_FreshHybridEPBuffer, "_art_dsv41_moe_tail_hooked", False) is True

    buf = _FreshHybridEPBuffer()
    h = torch.ones(4, 8)
    handle = SimpleNamespace(logical_num_tokens=3)
    out1, _ = buf.combine(h, None, handle, extra_kwarg="forwarded_a")
    out2, _ = buf.combine_with_unpermute(
        hidden=h, probs=None, handle=handle, future_flag=True
    )
    assert out1.shape == (4, 8) and out2.shape == (4, 8)
    assert received[0][2]["extra_kwarg"] == "forwarded_a"
    assert received[1][2]["future_flag"] is True


def test_autograd_viewless_returns_and_minor_cleanups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify viewless (_base is None) autograd returns, float32 scale guard, and atexit unregister."""
    # 1. Viewless returns on _HcMixProjFn, _HcPreFn, _SwiGLUWithLimitFn, _SplitSwiGLUWithLimitFn,
    #    and _ReplaceForwardValueFn (both forward outputs and backward gradients).
    hc_mod = Dsv41HyperConnection(hidden_size=32, hc_mult=4, hc_sinkhorn_iters=20)
    h = torch.randn(2, 5, 4, 32, dtype=torch.float32, requires_grad=True)
    pre, post, comb = hc_mod.mixes(h)
    inp = Dsv41HyperConnection.hc_pre(h, pre)
    assert inp._base is None
    (inp.sum() + post.sum() + comb.sum()).backward()
    assert h.grad is not None and h.grad._base is None

    # SwiGLU concat + split with 3D leading shape
    for enabled in ("0", "1"):
        monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, enabled)
        c = torch.randn(2, 5, 64, dtype=torch.float32, requires_grad=True)
        p = (torch.rand(2, 5, 1, dtype=torch.float32) + 0.1).requires_grad_(True)
        y = apply_swiglu_with_limit(c, limit=10.0, probs=p)
        assert y._base is None
        y.sum().backward()
        assert c.grad is not None and c.grad._base is None
        assert p.grad is not None and p.grad._base is None

        g = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
        u = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
        p2 = (torch.rand(2, 5, 1, dtype=torch.float32) + 0.1).requires_grad_(True)
        y2 = apply_swiglu_with_limit(g, up=u, limit=10.0, probs=p2)
        assert y2._base is None
        y2.sum().backward()
        assert g.grad is not None and g.grad._base is None
        assert u.grad is not None and u.grad._base is None
        assert p2.grad is not None and p2.grad._base is None

    # _ReplaceForwardValueFn with a view tensor as `cached`
    base_buf = torch.randn(4, 16)
    cached_view = base_buf[1:3]
    assert cached_view._base is not None
    recomp = torch.randn(2, 16, requires_grad=True)
    replaced = replace_forward_value(recomp, cached_view)
    assert replaced._base is None

    # 2. dequant_engram_rows accepts float32 scales without raising TypeError.
    w_fp8 = torch.randn(2, 4, 64).clamp(-1.0, 1.0).to(torch.float8_e4m3fn)
    s_f32 = torch.ones(2, 4, 2, dtype=torch.float32) * 0.5
    dq = dequant_engram_rows(w_fp8, s_f32, dtype=torch.bfloat16)
    assert dq.shape == w_fp8.shape and dq.dtype == torch.bfloat16
    assert torch.isfinite(dq).all()

    # 3. EngramPrefetchManager.close() unregisters its atexit callback.
    unregistered: list[Any] = []
    orig_unregister = atexit.unregister

    def _spy_unregister(fn: Any) -> None:
        unregistered.append(fn)
        orig_unregister(fn)

    monkeypatch.setattr(atexit, "unregister", _spy_unregister)
    pm = EngramPrefetchManager()
    pm.close()
    assert pm.close in unregistered


# ---------------------------------------------------------------------------
# 10. CUDA Triton Kernel Parity & Stream Isolation Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_mhc_sinkhorn_and_rmsnorm_multi_tile_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Exercise CUDA Triton mHC/Sinkhorn/RMSNorm kernels including multi-tile D=5120."""
    device = torch.device("cuda")
    torch.manual_seed(301)
    b, s, d, hc = 2, 17, 5120, 4

    norm = Dsv41RMSNorm(d, eps=1e-20, dtype=dtype).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(d, dtype=dtype, device=device) * 0.25 + 1.0)
    x_base = torch.randn(b, s, d, dtype=dtype, device=device) * 1.5
    g_out = torch.randn(b, s, d, dtype=dtype, device=device)

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "1")
    x1 = x_base.clone().requires_grad_(True)
    y1 = norm(x1)
    assert y1._base is None
    y1.backward(g_out)
    assert x1.grad is not None and x1.grad._base is None
    gx1 = x1.grad.detach().clone()
    gw1 = cast(torch.Tensor, norm.weight.grad).detach().clone()
    norm.zero_grad()

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "0")
    x0 = x_base.clone().requires_grad_(True)
    y0 = norm(x0)
    y0.backward(g_out)
    gx0 = x0.grad.detach().clone()
    gw0 = cast(torch.Tensor, norm.weight.grad).detach().clone()
    norm.zero_grad()

    check_fn = (
        _assert_bf16_ulp_parity if dtype == torch.bfloat16 else _assert_tensor_parity
    )
    check_fn(y1, y0, label=f"cuda.rmsnorm.y[{dtype}]")
    check_fn(gx1, gx0, label=f"cuda.rmsnorm.gx[{dtype}]")
    check_fn(gw1, gw0, label=f"cuda.rmsnorm.gw[{dtype}]")

    hc_on = Dsv41HyperConnection(
        hidden_size=256, hc_mult=hc, hc_sinkhorn_iters=20, hc_eps=1e-6
    ).to(device)
    with torch.no_grad():
        hc_on.fn.normal_(0.0, 0.1)
        hc_on.base.normal_(0.0, 0.2)
        hc_on.scale.copy_(torch.tensor([0.3, 0.25, 0.4], device=device))
    hc_off = copy.deepcopy(hc_on)

    h_base = torch.randn(b, s, hc, 256, dtype=dtype, device=device) * 0.8
    sub_base = torch.randn(b, s, 256, dtype=dtype, device=device) * 0.5
    g_h = torch.randn(b, s, hc, 256, dtype=dtype, device=device)

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "1")
    h1 = h_base.clone().requires_grad_(True)
    s1 = sub_base.clone().requires_grad_(True)
    pre1, post1, comb1 = hc_on.mixes(h1)
    assert pre1._base is None and post1._base is None and comb1._base is None
    inp1 = Dsv41HyperConnection.hc_pre(h1, pre1)
    assert inp1._base is None
    out1 = Dsv41HyperConnection.hc_post(s1 + inp1 * 0.25, h1, post1, comb1)
    assert out1._base is None
    out1.backward(g_h)
    assert h1.grad is not None and h1.grad._base is None
    assert s1.grad is not None and s1.grad._base is None

    monkeypatch.setenv(DSV41_FUSED_MHC_ENV, "0")
    h0 = h_base.clone().requires_grad_(True)
    s0 = sub_base.clone().requires_grad_(True)
    pre0, post0, comb0 = hc_off.mixes(h0)
    inp0 = Dsv41HyperConnection.hc_pre(h0, pre0)
    out0 = Dsv41HyperConnection.hc_post(s0 + inp0 * 0.25, h0, post0, comb0)
    out0.backward(g_h)

    check_fn(pre1, pre0, label=f"cuda.mhc.pre[{dtype}]")
    check_fn(post1, post0, label=f"cuda.mhc.post[{dtype}]")
    check_fn(comb1, comb0, label=f"cuda.mhc.comb[{dtype}]")
    check_fn(out1, out0, label=f"cuda.mhc.out[{dtype}]")
    check_fn(h1.grad, h0.grad, label=f"cuda.mhc.gh[{dtype}]")
    check_fn(s1.grad, s0.grad, label=f"cuda.mhc.gs[{dtype}]")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_coalesced_mxfp4_dequant_multi_tile_and_empty_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise CUDA coalesced MXFP4 dequant with D=5120, active masking, and N=0 tokens."""
    device = torch.device("cuda")
    torch.manual_seed(307)
    e_total, m, k = 8, 64, 5120
    w_cpu = torch.randn(e_total, m, k, dtype=torch.float32) * 0.25
    packed_cpu, scales_cpu = quant_mxfp4(w_cpu)
    packed = packed_cpu.to(device)
    scales = scales_cpu.to(device)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "0")
    ref = dequant_mxfp4_3d(packed, scales, dtype=torch.bfloat16)

    monkeypatch.setenv(DSV41_COALESCED_MXFP4_ENV, "1")
    full_coalesced = dequant_mxfp4_3d(packed, scales, dtype=torch.bfloat16)
    assert torch.equal(full_coalesced, ref)

    # Sparse active experts: untouched empty experts must retain sentinel.
    counts = torch.tensor([0, 7, 0, 4, 0, 0, 3, 0], dtype=torch.int64, device=device)
    sentinel = -999.0
    out_sparse = torch.full(
        (e_total, m, k), sentinel, dtype=torch.bfloat16, device=device
    )
    dequant_mxfp4_3d(
        packed, scales, dtype=torch.bfloat16, out=out_sparse, tokens_per_expert=counts
    )
    for e in range(e_total):
        if int(counts[e].item()) > 0:
            assert torch.equal(out_sparse[e], ref[e])
        else:
            assert bool((out_sparse[e] == sentinel).all().item())

    # N=0 empty routed tokens
    zero_counts = torch.zeros(e_total, dtype=torch.int64, device=device)
    out_empty = torch.full(
        (e_total, m, k), sentinel, dtype=torch.bfloat16, device=device
    )
    dequant_mxfp4_3d(
        packed,
        scales,
        dtype=torch.bfloat16,
        out=out_empty,
        tokens_per_expert=zero_counts,
    )
    assert bool((out_empty == sentinel).all().item())

    lin = FrozenMxfp4GroupedLinear(e_total, k, m, device=device)
    for e in range(e_total):
        lin.load_expert_mxfp4(e, packed[e], scales[e])
    x_zero = torch.empty(
        (0, k), dtype=torch.bfloat16, device=device, requires_grad=True
    )
    y_zero, _ = lin(x_zero, zero_counts)
    assert y_zero.shape == (0, m)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("probs_dtype", [None, torch.float32, torch.bfloat16])
def test_cuda_clamped_swiglu_bf16_fp32_probs_and_empty_tokens(
    monkeypatch: pytest.MonkeyPatch, probs_dtype: torch.dtype | None
) -> None:
    """Exercise CUDA fused clamped SwiGLU (H=2304 multi-tile, bf16+fp32 probs, N=0)."""
    device = torch.device("cuda")
    torch.manual_seed(311)
    n, h = 43, 2304
    g_base = torch.randn(n, h, dtype=torch.bfloat16, device=device) * 6.0
    u_base = torch.randn(n, h, dtype=torch.bfloat16, device=device) * 8.0
    cat_base = torch.cat([g_base, u_base], dim=-1)
    p_base = (
        torch.rand(n, 1, dtype=probs_dtype, device=device) + 0.1
        if probs_dtype is not None
        else None
    )
    dy = torch.randn(n, h, dtype=torch.bfloat16, device=device)

    # Concat ON vs OFF
    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "1")
    c1 = cat_base.clone().requires_grad_(True)
    p1 = p_base.clone().requires_grad_(True) if p_base is not None else None
    y1 = apply_swiglu_with_limit(c1, limit=10.0, probs=p1)
    assert y1._base is None
    y1.backward(dy)
    assert c1.grad is not None and c1.grad._base is None
    if p1 is not None:
        assert p1.grad is not None and p1.grad._base is None

    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "0")
    c0 = cat_base.clone().requires_grad_(True)
    p0 = p_base.clone().requires_grad_(True) if p_base is not None else None
    y0 = apply_swiglu_with_limit(c0, limit=10.0, probs=p0)
    y0.backward(dy)

    _assert_bf16_ulp_parity(y1, y0, label=f"cuda.swiglu_cat.y[{probs_dtype}]")
    _assert_bf16_ulp_parity(
        c1.grad, c0.grad, label=f"cuda.swiglu_cat.gc[{probs_dtype}]"
    )
    if p1 is not None and p0 is not None:
        if probs_dtype == torch.float32:
            _assert_tensor_parity(
                p1.grad, p0.grad, label="cuda.swiglu_cat.gp[fp32]", rel_tol=1e-2
            )
        else:
            _assert_bf16_ulp_parity(
                p1.grad, p0.grad, label=f"cuda.swiglu_cat.gp[{probs_dtype}]"
            )

    # Split ON + N=0 empty batch
    monkeypatch.setenv(DSV41_FUSED_SWIGLU_ENV, "1")
    g_s = g_base.clone().requires_grad_(True)
    u_s = u_base.clone().requires_grad_(True)
    p_s = p_base.clone().requires_grad_(True) if p_base is not None else None
    y_s = apply_swiglu_with_limit(g_s, up=u_s, limit=10.0, probs=p_s)
    assert y_s._base is None
    y_s.backward(dy)
    assert g_s.grad is not None and g_s.grad._base is None
    assert u_s.grad is not None and u_s.grad._base is None
    _assert_bf16_ulp_parity(y_s, y0, label=f"cuda.swiglu_split.y[{probs_dtype}]")

    empty_c = torch.empty(
        (0, 2 * h), dtype=torch.bfloat16, device=device, requires_grad=True
    )
    empty_p = (
        torch.empty((0, 1), dtype=probs_dtype, device=device, requires_grad=True)
        if probs_dtype is not None
        else None
    )
    empty_y = apply_swiglu_with_limit(empty_c, limit=10.0, probs=empty_p)
    assert empty_y.shape == (0, h) and empty_y._base is None
    empty_y.sum().backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_engram_prefetch_streams_inject_and_float32_scale_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise CUDA EngramPrefetchManager stream pool, _FusedEngramInjectFn, & float32 scale guard."""
    device = torch.device("cuda")
    torch.manual_seed(317)
    n_rows, head_dim = 64, 256
    raw = torch.randn(n_rows, head_dim) * 0.2
    groups = raw.reshape(n_rows, head_dim // 32, 32)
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
        .reshape(n_rows, head_dim)
        .to(torch.float8_e4m3fn)
    )
    table = HostEngramTable.from_tensors(q_fp8, scale_e8m0)
    hash_ids = torch.randint(0, n_rows, (1, 16, 4), dtype=torch.int64)

    # 1. Stream-isolated prefetch -> consume -> per-microbatch recompute cache -> aborted clear
    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    pm = EngramPrefetchManager()
    rcache = EngramRecomputeCache(layers={1})
    try:
        pm.prefetch(1, table, hash_ids, device, recompute_cache=rcache)
        w1, s1 = pm.consume(1, table, hash_ids, device, recompute_cache=rcache)
        assert w1.is_cuda and s1.is_cuda
        assert rcache.has_match(1, hash_ids)
        w2, s2 = pm.consume(1, table, hash_ids, device, recompute_cache=rcache)
        assert torch.equal(w1.view(torch.uint8), w2.view(torch.uint8))
        assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
        # Aborted forward: prefetch followed immediately by clear() without consume()!
        pm.prefetch(1, table, hash_ids, device)
        pm.clear()
        torch.cuda.synchronize(device)
    finally:
        pm.close()

    # 2. CUDA float32 scale guard in dequant_engram_rows (must not raise TypeError)
    dq_f32 = dequant_engram_rows(
        w1,
        torch.ones_like(s1.view(torch.uint8), dtype=torch.float32),
        dtype=torch.bfloat16,
    )
    assert dq_f32.is_cuda and dq_f32.shape == w1.shape and torch.isfinite(dq_f32).all()

    # 3. CUDA _FusedEngramInjectFn parity at production D=5120 (masked & unmasked) + viewless check
    eng = Dsv41Engram(
        layer_id=1,
        hidden_size=5120,
        hc_mult=4,
        n_hash_cols=4,
        head_dim=head_dim,
        eps=1e-20,
        dtype=torch.bfloat16,
    ).to(device)
    eng.set_host_table(table)
    h_in = torch.randn(1, 16, 4, 5120, dtype=torch.bfloat16, device=device)
    g_h = torch.randn_like(h_in)
    mask = torch.ones((1, 16), dtype=torch.bool, device=device)
    mask[0, 3] = False

    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "1")
    h1 = h_in.clone().requires_grad_(True)
    y1 = eng(h1, hash_ids, token_mask=mask)
    assert y1._base is None
    y1.backward(g_h)
    assert h1.grad is not None and h1.grad._base is None

    monkeypatch.setenv(DSV41_ASYNC_ENGRAM_ENV, "0")
    h0 = h_in.clone().requires_grad_(True)
    y0 = eng(h0, hash_ids, token_mask=mask)
    y0.backward(g_h)

    _assert_bf16_ulp_parity(y1, y0, label="cuda.engram_inject.y")
    _assert_bf16_ulp_parity(h1.grad, h0.grad, label="cuda.engram_inject.gh")
