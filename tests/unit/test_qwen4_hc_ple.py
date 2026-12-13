"""Unit and GPU numerical-parity tests for Qwen4 HC-4 Triton kernels, lean PLE halo/cache,
and dynamic selective activation checkpointing."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import gc
import os
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from torch import Tensor, nn  # noqa: E402
import torch.utils.checkpoint as torch_ckpt  # noqa: E402

from art.megatron.context_parallel.layout_index import TokenLayoutIndex  # noqa: E402
from art.megatron.qwen4.hc import (  # noqa: E402
    QWEN4_FUSED_HC_ENV,
    Qwen4FinalMixer,
    Qwen4GatedResidual,
    Qwen4RMSNorm,
    Qwen4RMSNormGatedWeight,
    apply_hc_inject,
    fused_rmsnorm_sigmoid_gate,
    qwen4_fused_hc_enabled,
)
from art.megatron.qwen4.ple import (  # noqa: E402
    QWEN4_PLE_OPT_ENV,
    Qwen4PLELayer,
    _PleCpHaloExchangeFn,
    fused_ple_gate,
    qwen4_ple_opt_enabled,
)
from art.megatron.qwen4.qsa_indexer import (  # noqa: E402
    Qwen4PrefixTreeState,
    Qwen4QsaRowPlan,
)


def _rel_l2(a: Tensor, b: Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    denom = float(bf.norm().item())
    if denom == 0.0:
        return float((af - bf).norm().item())
    return float((af - bf).norm().item()) / denom


def _cuda_required() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton kernel tests")


# ---------------------------------------------------------------------------
# 1. Env escape hatches & policy parsers (CPU + GPU)
# ---------------------------------------------------------------------------


def test_env_escape_hatches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(QWEN4_FUSED_HC_ENV, raising=False)
    monkeypatch.delenv(QWEN4_PLE_OPT_ENV, raising=False)
    assert qwen4_fused_hc_enabled() is True
    assert qwen4_ple_opt_enabled() is True
    for raw in ("0", "false", "no", "off", "OFF"):
        assert qwen4_fused_hc_enabled(raw) is False
        assert qwen4_ple_opt_enabled(raw) is False
    for raw in ("1", "true", "yes", "on", ""):
        assert qwen4_fused_hc_enabled(raw) is True
        assert qwen4_ple_opt_enabled(raw) is True
    with pytest.raises(ValueError):
        qwen4_fused_hc_enabled("maybe")
    with pytest.raises(ValueError):
        qwen4_ple_opt_enabled("maybe")


def test_selective_ac_env(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.qwen4.layer import (
        QWEN4_SELECTIVE_AC_ENV,
        Qwen4SelectiveAcPolicy,
        parse_qwen4_selective_ac_policy,
    )

    monkeypatch.delenv(QWEN4_SELECTIVE_AC_ENV, raising=False)
    assert parse_qwen4_selective_ac_policy() == Qwen4SelectiveAcPolicy(mode="auto")

    for raw in ("0", "false", "no", "off", "OFF"):
        assert parse_qwen4_selective_ac_policy(raw) == Qwen4SelectiveAcPolicy(
            mode="full"
        )

    for raw in ("1", "true", "yes", "on", ""):
        assert parse_qwen4_selective_ac_policy(raw) == Qwen4SelectiveAcPolicy(
            mode="auto"
        )

    assert parse_qwen4_selective_ac_policy("full") == Qwen4SelectiveAcPolicy(
        mode="full"
    )
    assert parse_qwen4_selective_ac_policy("none") == Qwen4SelectiveAcPolicy(
        mode="none"
    )
    assert parse_qwen4_selective_ac_policy("qsa") == Qwen4SelectiveAcPolicy(mode="qsa")
    assert parse_qwen4_selective_ac_policy("mlp_only") == Qwen4SelectiveAcPolicy(
        mode="mlp_only"
    )
    assert parse_qwen4_selective_ac_policy("last:12") == Qwen4SelectiveAcPolicy(
        mode="last", keep_last=12
    )

    with pytest.raises(ValueError):
        parse_qwen4_selective_ac_policy("last:-1")
    with pytest.raises(ValueError):
        parse_qwen4_selective_ac_policy("bogus")


# ---------------------------------------------------------------------------
# 2. Fused Triton HC-4 & GDN Kernels (CUDA parity + viewless + compile)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [None, 2048])
@pytest.mark.parametrize("hidden_size", [256, 2048, 4096, 8192])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_grad", [True, False])
def test_fused_qwen4_rmsnorm_parity(
    monkeypatch: pytest.MonkeyPatch,
    group_size: int | None,
    hidden_size: int,
    dtype: torch.dtype,
    weight_grad: bool,
) -> None:
    _cuda_required()
    if group_size is not None and hidden_size % group_size != 0:
        pytest.skip("hidden_size must be divisible by group_size")

    torch.manual_seed(17)
    mod_ref = Qwen4RMSNorm(hidden_size, group_size=group_size, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        mod_ref.weight.normal_(0.0, 0.2)
    mod_fused = Qwen4RMSNorm(hidden_size, group_size=group_size, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    mod_fused.load_state_dict(mod_ref.state_dict())
    mod_ref.weight.requires_grad_(weight_grad)
    mod_fused.weight.requires_grad_(weight_grad)

    x_base = torch.randn((37, 2, hidden_size), device="cuda", dtype=dtype)
    grad_out = torch.randn_like(x_base)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "0")
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = mod_ref(x_ref)
    y_ref.backward(grad_out)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    x_fused = x_base.clone().requires_grad_(True)
    y_fused = mod_fused(x_fused)
    assert y_fused._base is None
    y_fused.backward(grad_out)

    assert _rel_l2(y_fused, y_ref) < 1e-3
    assert x_fused.grad is not None and x_ref.grad is not None
    assert x_fused.grad._base is None
    assert _rel_l2(x_fused.grad, x_ref.grad) < 1e-3
    if weight_grad:
        assert mod_fused.weight.grad is not None and mod_ref.weight.grad is not None
        assert _rel_l2(mod_fused.weight.grad, mod_ref.weight.grad) < 1e-3


@pytest.mark.parametrize("head_dim", [128, 256, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_rmsnorm_sigmoid_gate_parity(
    monkeypatch: pytest.MonkeyPatch,
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    _cuda_required()
    torch.manual_seed(23)
    norm_ref = Qwen4RMSNormGatedWeight(hidden_size=head_dim, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        norm_ref.weight.uniform_(0.5, 1.5)
    norm_fused = Qwen4RMSNormGatedWeight(hidden_size=head_dim, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    norm_fused.load_state_dict(norm_ref.state_dict())

    x_base = torch.randn((2, 65, 32, head_dim), device="cuda", dtype=dtype)
    g_base = torch.randn_like(x_base)
    dy = torch.randn_like(x_base)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "0")
    x_ref = x_base.clone().requires_grad_(True)
    g_ref = g_base.clone().requires_grad_(True)
    y_ref = norm_ref(x_ref) * torch.sigmoid(g_ref.float()).to(dtype)
    y_ref.backward(dy)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    x_f = x_base.clone().requires_grad_(True)
    g_f = g_base.clone().requires_grad_(True)
    y_f = fused_rmsnorm_sigmoid_gate(x_f, g_f, norm_fused.weight, eps=norm_fused.eps)
    assert y_f._base is None
    y_f.backward(dy)

    assert _rel_l2(y_f, y_ref) < 1e-3
    assert x_f.grad is not None and x_ref.grad is not None
    assert g_f.grad is not None and g_ref.grad is not None
    assert norm_fused.weight.grad is not None and norm_ref.weight.grad is not None
    assert x_f.grad._base is None and g_f.grad._base is None
    assert _rel_l2(x_f.grad, x_ref.grad) < 1e-3
    assert _rel_l2(g_f.grad, g_ref.grad) < 1e-3
    # Fused Triton accumulates dw in FP32 while eager BF16 reduces in BF16 (~1 ULP).
    dw_tol = 1e-4 if dtype == torch.float32 else 3e-3
    assert _rel_l2(norm_fused.weight.grad, norm_ref.weight.grad) < dw_tol


@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_qwen4_gated_residual_and_inject_parity(
    monkeypatch: pytest.MonkeyPatch,
    use_combine: bool,
    dtype: torch.dtype,
) -> None:
    _cuda_required()
    torch.manual_seed(31)
    hidden_size, hc_count, hc_lowrank = 2048, 4, 256

    hc_ref = Qwen4GatedResidual(
        hidden_size=hidden_size,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        eps=1e-6,
        use_combine=use_combine,
    ).to(device="cuda", dtype=dtype)
    hc_fused = Qwen4GatedResidual(
        hidden_size=hidden_size,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        eps=1e-6,
        use_combine=use_combine,
    ).to(device="cuda", dtype=dtype)
    hc_fused.load_state_dict(hc_ref.state_dict())

    h_base = torch.randn((128, 2, hc_count, hidden_size), device="cuda", dtype=dtype)
    sub_base = torch.randn((128, 2, hidden_size), device="cuda", dtype=dtype)
    dy = torch.randn_like(h_base)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "0")
    h_ref = h_base.clone().requires_grad_(True)
    sub_ref = sub_base.clone().requires_grad_(True)
    if use_combine:
        out_in_ref, inj_ref = hc_ref(h_ref)
        out_ref = apply_hc_inject(h_ref, sub_ref + 0.1 * out_in_ref, inj_ref)
    else:
        out_ref = hc_ref(h_ref)
    out_ref.backward(dy if use_combine else dy[:, :, 0, :])

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    h_f = h_base.clone().requires_grad_(True)
    sub_f = sub_base.clone().requires_grad_(True)
    if use_combine:
        out_in_f, inj_f = hc_fused(h_f)
        assert out_in_f._base is None and inj_f._base is None
        assert _rel_l2(out_in_f, out_in_ref) < 1e-3
        assert _rel_l2(inj_f, inj_ref) < 1e-3
        out_f = apply_hc_inject(h_f, sub_f + 0.1 * out_in_f, inj_f)
    else:
        out_f = hc_fused(h_f)
    assert out_f._base is None
    out_f.backward(dy if use_combine else dy[:, :, 0, :])

    # Fused FMA in `apply_hc_inject` avoids intermediate BF16 mul truncation,
    # `dsub = sum_c(dy_c * inj_c)` accumulates in FP32 vs eager BF16 (~1 ULP),
    # and downstream BF16 GEMM weight grads reflect ~1 ULP Tensor Core rounding.
    out_tol = 1e-4 if dtype == torch.float32 else (3e-3 if use_combine else 1e-3)
    grad_tol = 1e-4 if dtype == torch.float32 else 1e-3
    sub_grad_tol = 1e-4 if dtype == torch.float32 else 3e-3
    param_tol = 1e-4 if dtype == torch.float32 else 6e-3
    assert _rel_l2(out_f, out_ref) < out_tol
    assert h_f.grad is not None and h_ref.grad is not None
    assert _rel_l2(h_f.grad, h_ref.grad) < grad_tol
    if use_combine:
        assert sub_f.grad is not None and sub_ref.grad is not None
        assert _rel_l2(sub_f.grad, sub_ref.grad) < sub_grad_tol
    for (name, p_f), (_, p_r) in zip(
        hc_fused.named_parameters(), hc_ref.named_parameters(), strict=True
    ):
        assert p_f.grad is not None and p_r.grad is not None, name
        assert _rel_l2(p_f.grad, p_r.grad) < param_tol, name


def test_fused_qwen4_final_mixer_and_empty_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cuda_required()
    torch.manual_seed(41)
    dtype = torch.bfloat16
    mix_cfg = cast(Any, SimpleNamespace(qwen4_hc_count=4, qwen4_hc_lowrank=256))
    mix_ref = Qwen4FinalMixer(config=mix_cfg, hidden_size=2048, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    mix_f = Qwen4FinalMixer(config=mix_cfg, hidden_size=2048, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    mix_f.load_state_dict(mix_ref.state_dict())

    h_base = torch.randn((64, 2, 4, 2048), device="cuda", dtype=dtype)
    dy = torch.randn((64, 2, 2048), device="cuda", dtype=dtype)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "0")
    h_r = h_base.clone().requires_grad_(True)
    y_r = mix_ref(h_r)
    y_r.backward(dy)

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    h_f = h_base.clone().requires_grad_(True)
    y_f = mix_f(h_f)
    assert y_f._base is None
    y_f.backward(dy)

    assert _rel_l2(y_f, y_r) < 1e-3
    assert h_f.grad is not None and h_r.grad is not None
    assert _rel_l2(h_f.grad, h_r.grad) < 1e-3

    # Empty-tensor safety (0 tokens)
    empty_h = torch.empty(
        (0, 1, 4, 2048), device="cuda", dtype=dtype, requires_grad=True
    )
    empty_out = mix_f(empty_h)
    assert tuple(empty_out.shape) == (0, 1, 2048)
    empty_out.sum().backward()
    assert empty_h.grad is not None and tuple(empty_h.grad.shape) == (0, 1, 4, 2048)


def test_fused_hc_torch_compile_dynamic(monkeypatch: pytest.MonkeyPatch) -> None:
    _cuda_required()
    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    dtype = torch.bfloat16
    hc = Qwen4GatedResidual(
        hidden_size=256, hc_count=4, hc_lowrank=64, use_combine=True
    ).to(device="cuda", dtype=dtype)

    def _fn(h: Tensor, sub: Tensor) -> Tensor:
        x_in, inj = hc(h)
        return apply_hc_inject(h, sub + x_in, inj)

    compiled = torch.compile(_fn, dynamic=True)
    for seq_len in (16, 29):
        h = torch.randn(
            (seq_len, 1, 4, 256), device="cuda", dtype=dtype, requires_grad=True
        )
        sub = torch.randn(
            (seq_len, 1, 256), device="cuda", dtype=dtype, requires_grad=True
        )
        out = compiled(h, sub)
        out.sum().backward()
        assert h.grad is not None and sub.grad is not None


# ---------------------------------------------------------------------------
# 3. Fused Triton PLE Gate, Short-Conv & End-to-End Qwen4PLELayer Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_ple_gate_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    _cuda_required()
    torch.manual_seed(53)
    k_base = torch.randn((2, 97, 4, 2048), device="cuda", dtype=dtype)
    q_base = torch.randn((2, 97, 4, 2048), device="cuda", dtype=dtype)
    v_base = torch.randn((2, 97, 2048), device="cuda", dtype=dtype)
    # Include exact-zero dot rows to test clamp_min(1e-6) branch!
    k_base[0, 0] = 0.0
    dy = torch.randn((2, 97, 8192), device="cuda", dtype=dtype)

    # FP32 ground truth (eager BF16 `(k*q).sum` can quantize near-zero dots into
    # the 1e-6 sqrt singularity, whereas fused Triton keeps dot+sqrt in FP32).
    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "0")
    k_r = k_base.float().clone().requires_grad_(True)
    q_r = q_base.float().clone().requires_grad_(True)
    v_r = v_base.float().clone().requires_grad_(True)
    y_r = fused_ple_gate(k_r, q_r, v_r)
    y_r.backward(dy.float())

    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "1")
    k_f = k_base.clone().requires_grad_(True)
    q_f = q_base.clone().requires_grad_(True)
    v_f = v_base.clone().requires_grad_(True)
    y_f = fused_ple_gate(k_f, q_f, v_f)
    assert y_f._base is None
    y_f.backward(dy)

    tol = 1e-4 if dtype == torch.float32 else 3e-3
    assert _rel_l2(y_f, y_r) < tol
    for gf, gr in ((k_f.grad, k_r.grad), (q_f.grad, q_r.grad), (v_f.grad, v_r.grad)):
        assert gf is not None and gr is not None
        assert gf._base is None
        assert _rel_l2(gf, gr) < tol


def _make_small_ple(device: str, dtype: torch.dtype) -> Qwen4PLELayer:
    ple = Qwen4PLELayer(
        layer_idx=1,
        hidden_size=256,
        hc_count=4,
        ple_embed_dim=256,
        vocab_size=1024,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=999,
        ple_conv_kernel_size=4,
    ).to(device=device, dtype=dtype)
    table = torch.randn(
        (ple.padded_vocab_size, ple.head_dim_per_ngram), dtype=dtype, device="cpu"
    )
    ple.set_ngram_table_cpu(table, source="unit_test")
    return ple


def _make_branching_prefix_tree_state(
    seq_len: int,
    *,
    device: torch.device,
) -> Qwen4PrefixTreeState:
    """Build a packed prefix-tree state with doc boundaries and shared parent branches."""
    # Doc 0: tokens 0..19 (chain 0->1->...->19)
    # Branch A: tokens 20..34 rooted at parent 5 (shared prompt!)
    # Branch B: tokens 35..49 rooted at parent 5 (shared prompt!)
    # Doc 1: tokens 50..seq_len-1 (new doc root at 50!)
    parent = [-1] * seq_len
    for t in range(1, min(20, seq_len)):
        parent[t] = t - 1
    if seq_len > 20:
        parent[20] = 5
        for t in range(21, min(35, seq_len)):
            parent[t] = t - 1
    if seq_len > 35:
        parent[35] = 5
        for t in range(36, min(50, seq_len)):
            parent[t] = t - 1
    if seq_len > 50:
        parent[50] = -1
        for t in range(51, seq_len):
            parent[t] = t - 1

    def _walk(t: int, steps: int) -> int:
        cur = t
        for _ in range(steps):
            if cur < 0:
                return -1
            cur = parent[cur]
        return cur

    ngram_anc = torch.tensor(
        [[t, _walk(t, 1), _walk(t, 2)] for t in range(seq_len)],
        dtype=torch.long,
        device="cpu",
    )
    conv_anc = torch.tensor(
        [[_walk(t, 9), _walk(t, 6), _walk(t, 3), t] for t in range(seq_len)],
        dtype=torch.long,
        device=device,
    )
    row_plan = Qwen4QsaRowPlan(
        row_index=0,
        valid_tokens=seq_len,
        pool_token_routes=torch.empty((0, 4), dtype=torch.long),
        tail_token_routes=torch.full((seq_len, 3), -1, dtype=torch.int32),
        query_groups=(),
        ple_ngram_ancestors=ngram_anc,
        ple_conv_ancestors=conv_anc,
        ple_local_to_global=torch.arange(seq_len, dtype=torch.long, device=device),
        ple_global_seq_len=seq_len,
    )
    return Qwen4PrefixTreeState(
        compress_ratio=4,
        rows=(row_plan,),
        combined_k_rows=seq_len,
        context_parallel_state=None,
    )


@pytest.mark.parametrize("use_prefix_tree", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ple_layer_fused_vs_eager_parity(
    monkeypatch: pytest.MonkeyPatch,
    use_prefix_tree: bool,
    dtype: torch.dtype,
) -> None:
    _cuda_required()
    torch.manual_seed(61)
    seq_len = 80
    ple_opt = _make_small_ple("cuda", dtype)
    ple_ref = _make_small_ple("cuda", torch.float32)
    ple_ref.load_state_dict({k: v.float() for k, v in ple_opt.state_dict().items()})
    assert ple_opt._ngram_table_cpu is not None
    ple_ref.set_ngram_table_cpu(
        ple_opt._ngram_table_cpu.float().clone(), source="unit_test"
    )

    hs_base = torch.randn((seq_len, 1, 4, 256), device="cuda", dtype=dtype)
    input_ids = torch.randint(0, 1024, (1, seq_len), device="cuda", dtype=torch.long)
    input_ids[0, 11] = 999  # EOS reset inside sequence
    dy = torch.randn_like(hs_base)
    state = (
        _make_branching_prefix_tree_state(seq_len, device=torch.device("cuda"))
        if use_prefix_tree
        else None
    )

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "0")
    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "0")
    hs_r = hs_base.float().clone().requires_grad_(True)
    y_r = ple_ref(hs_r, input_ids, qwen4_state=state)
    y_r.backward(dy.float())

    monkeypatch.setenv(QWEN4_FUSED_HC_ENV, "1")
    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "1")
    hs_o = hs_base.clone().requires_grad_(True)
    y_o = ple_opt(hs_o, input_ids, qwen4_state=state)
    y_o.backward(dy)

    y_tol = 1e-4 if dtype == torch.float32 else 6e-3
    assert _rel_l2(y_o, y_r) < y_tol
    assert hs_o.grad is not None and hs_r.grad is not None
    if dtype == torch.float32:
        # Exact FP32 forward + backward parity across all kernels & parameters.
        assert _rel_l2(hs_o.grad, hs_r.grad) < 1e-4
        for (name, p_o), (_, p_r) in zip(
            ple_opt.named_parameters(), ple_ref.named_parameters(), strict=True
        ):
            assert p_o.grad is not None and p_r.grad is not None, name
            assert _rel_l2(p_o.grad, p_r.grad) < 1e-4, name
    else:
        # In BF16, `d(sign(x)*sqrt(|x|))/dx = 0.5/sqrt(|x|)` amplifies 1-ULP
        # input quantization near `dot ~= 0` for BOTH eager and fused BF16.
        # Verify fused BF16 matches FP32 truth tightly on non-singular paths
        # (value_proj, conv1d, norm_conv) and stays bounded on the gate path.
        assert _rel_l2(hs_o.grad, hs_r.grad) < 0.08
        for (name, p_o), (_, p_r) in zip(
            ple_opt.named_parameters(), ple_ref.named_parameters(), strict=True
        ):
            assert p_o.grad is not None and p_r.grad is not None, name
            tol = (
                8e-3
                if name in ("value_proj.weight", "conv1d.weight", "norm_conv.weight")
                else 0.08
            )
            assert _rel_l2(p_o.grad, p_r.grad) < tol, name


# ---------------------------------------------------------------------------
# 4. PLE Recompute Cache & Pinned Staging Buffer Correctness
# ---------------------------------------------------------------------------


def test_ple_inference_ids_bypass_recompute_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ple = _make_small_ple("cpu", torch.float32).eval()
    hs = torch.randn(32, 1, 4, 256)
    with torch.inference_mode():
        ids = torch.randint(0, 1024, (1, 32))
        monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "0")
        expected = ple(hs, ids)
        monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "1")
        torch.testing.assert_close(ple(hs, ids), expected)

    # Inference tensors still lack a version counter after leaving the context.
    with torch.no_grad():
        torch.testing.assert_close(ple(hs, ids), expected)
    assert ple.recompute_cache_stats.stores == 0


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_ple_recompute_cache_hit_pop_and_no_leak(
    monkeypatch: pytest.MonkeyPatch,
    use_reentrant: bool,
) -> None:
    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ple = _make_small_ple(device, dtype)
    ple.train()

    hs = torch.randn((32, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    input_ids = torch.randint(0, 1024, (1, 32), device=device, dtype=torch.long)

    # Checkpointed forward + backward MUST store once and hit+pop once on recompute!
    def _ckpt_fn(x: Tensor) -> Tensor:
        return x + ple(x, input_ids)

    out = torch_ckpt.checkpoint(_ckpt_fn, hs, use_reentrant=use_reentrant)
    assert ple.recompute_cache_stats.stores == 1
    assert ple.recompute_cache_stats.hits == 0
    assert len(ple._recompute_cache) == 1

    out.sum().backward()
    assert ple.recompute_cache_stats.hits == 1
    assert len(ple._recompute_cache) == 0

    # Uncheckpointed forward MUST NOT store anything in cache!
    hs2 = torch.randn((32, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    out2 = ple(hs2, input_ids)
    assert ple.recompute_cache_stats.stores == 1
    assert len(ple._recompute_cache) == 0
    out2.sum().backward()


def test_ple_recompute_cache_1f1b_version_and_weakref_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(QWEN4_PLE_OPT_ENV, "1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ple = _make_small_ple(device, dtype)
    ple.train()

    # PP 1F1B: 2 microbatches forward before backward -> both cached and hit cleanly!
    hs_a = torch.randn((24, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    ids_a = torch.randint(0, 1024, (1, 24), device=device, dtype=torch.long)
    hs_b = torch.randn((24, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    ids_b = torch.randint(0, 1024, (1, 24), device=device, dtype=torch.long)

    out_a = torch_ckpt.checkpoint(lambda x: x + ple(x, ids_a), hs_a, use_reentrant=True)
    out_b = torch_ckpt.checkpoint(lambda x: x + ple(x, ids_b), hs_b, use_reentrant=True)
    assert len(ple._recompute_cache) == 2
    assert ple.recompute_cache_stats.pinned_staging_allocs == 1  # staging reused!

    out_a.sum().backward()
    assert len(ple._recompute_cache) == 1
    assert ple.recompute_cache_stats.hits == 1
    out_b.sum().backward()
    assert len(ple._recompute_cache) == 0
    assert ple.recompute_cache_stats.hits == 2

    # In-place mutation increments `_version` -> cache miss (no stale embeddings!)
    hs_c = torch.randn((24, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    ids_c = torch.randint(0, 1024, (1, 24), device=device, dtype=torch.long)
    _ = torch_ckpt.checkpoint(lambda x: x + ple(x, ids_c), hs_c, use_reentrant=True)
    assert len(ple._recompute_cache) == 1
    ids_c[0, 0] = (ids_c[0, 0] + 1) % 1024  # mutates `_version`!
    prev_hits = ple.recompute_cache_stats.hits
    _ = ple(hs_c.detach().requires_grad_(True), ids_c)
    assert ple.recompute_cache_stats.hits == prev_hits

    # Weakref auto-eviction when `input_ids` is garbage-collected without backward!
    ple.clear_recompute_cache()
    hs_d = torch.randn((16, 1, 4, 256), device=device, dtype=dtype, requires_grad=True)
    ids_d = torch.randint(0, 1024, (1, 16), device=device, dtype=torch.long)
    _ = torch_ckpt.checkpoint(lambda x: x + ple(x, ids_d), hs_d, use_reentrant=True)
    assert len(ple._recompute_cache) == 1
    del ids_d
    gc.collect()
    assert len(ple._recompute_cache) == 0

    # Stale finalizer token on a recycled key MUST NOT evict a newer live entry.
    live_ids = torch.randint(0, 1024, (1, 16), device=device, dtype=torch.long)
    live_emb = torch.zeros((16, 1, 256), device=device, dtype=dtype)
    recycled_key = ("recycled", 1)
    ple._recompute_cache.store(recycled_key, live_ids, None, live_emb)
    ple._recompute_cache._evict_key(recycled_key, object())
    assert len(ple._recompute_cache) == 1
    assert ple._recompute_cache.pop_match(recycled_key, live_ids, None) is not None


def test_ple_cp_halo_cache_unbounded_and_recycled_id_safe() -> None:
    """CP halo plan cache never LRU-evicts live row_plans and ignores stale id() finalizers."""
    from art.megatron.qwen4.ple import _PleCpHaloPlan

    ple = _make_small_ple("cpu", torch.float32)
    dummy_plan = _PleCpHaloPlan(
        valid_n=4,
        total_send=0,
        total_recv=0,
        send_splits=(0,),
        recv_splits=(0,),
        send_local_rows=torch.empty((0,), dtype=torch.int64),
        local_anc_idx=torch.zeros((4, 4), dtype=torch.int64),
        has_any_exchange=False,
    )
    build_calls = 0

    def _fake_build(row_plan: Any, cp_state: Any, device: torch.device) -> Any:
        nonlocal build_calls
        build_calls += 1
        return dummy_plan

    dev = torch.device("cpu")
    live_plans = [
        _make_branching_prefix_tree_state(80, device=dev).rows[0] for _ in range(24)
    ]
    cp_state = SimpleNamespace(cp_group=None)
    with (
        patch(
            "art.megatron.qwen4.ple._build_ple_cp_halo_plan", side_effect=_fake_build
        ),
        patch("torch.distributed.all_reduce"),
    ):
        for rp in live_plans:
            assert ple._get_or_build_cp_halo_plan(rp, cp_state, dev) is dummy_plan
        assert build_calls == 24
        assert len(ple._cp_halo_plan_cache) == 24

        # All 24 live entries (> old 16-entry LRU cap) must still hit without rebuilding!
        for rp in live_plans:
            assert ple._get_or_build_cp_halo_plan(rp, cp_state, dev) is dummy_plan
        assert build_calls == 24

        # Delayed finalizer with stale token for recycled id(row_plan) MUST NOT evict live entry.
        ple._evict_cp_halo_plan(id(live_plans[0]), object())
        assert id(live_plans[0]) in ple._cp_halo_plan_cache
        assert (
            ple._get_or_build_cp_halo_plan(live_plans[0], cp_state, dev) is dummy_plan
        )
        assert build_calls == 24

    # Dropping strong refs reclaims every entry cleanly via weakref.finalize.
    del live_plans, rp
    gc.collect()
    assert len(ple._cp_halo_plan_cache) == 0


def test_hc_inject_broadcast_and_ple_cpu_anc_guards() -> None:
    """Broadcast injection_weights and CPU ancestor indices stay safe without OOB Triton calls."""
    from art.megatron.qwen4.ple import _ple_short_conv_with_ancestors

    hs = torch.randn((4, 2, 4, 32), dtype=torch.float32)
    sub = torch.randn((4, 2, 32), dtype=torch.float32)
    # Broadcast injection_weights (1, 2, 4) != hs.shape[:-1] (4, 2, 4) must work cleanly.
    w_bcast = torch.randn((1, 2, 4), dtype=torch.float32)
    expected = hs + sub.unsqueeze(-2) * w_bcast.unsqueeze(-1)
    torch.testing.assert_close(apply_hc_inject(hs, sub, w_bcast), expected)

    # _ple_short_conv_with_ancestors handles CPU tensors cleanly.
    src_x = torch.randn((8, 16), dtype=torch.float32)
    anc_idx = torch.tensor([[0, -1, -1, -1], [1, 0, -1, -1]], dtype=torch.int64)
    conv_w = torch.randn((16, 4), dtype=torch.float32)
    out = _ple_short_conv_with_ancestors(src_x, anc_idx, conv_w)
    assert out.shape == (2, 16)


# ---------------------------------------------------------------------------
# 5. Lean 9-Token CP Halo Exchange Equivalence (CP=1 vs CP=4, fwd + bwd)
# ---------------------------------------------------------------------------


def _cp4_halo_worker(
    rank: int,
    world_size: int,
    init_file: str,
    use_empty_last_rank: bool,
    result_queue: Any,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    torch.distributed.init_process_group(
        backend="gloo",
        timeout=timedelta(seconds=45),
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        seq_len = 80
        channels = 64
        dtype = torch.float32
        state_full = _make_branching_prefix_tree_state(
            seq_len, device=torch.device("cpu")
        )
        full_row = state_full.rows[0]
        assert full_row.ple_conv_ancestors is not None
        assert full_row.ple_ngram_ancestors is not None

        # Partition global tokens across 4 CP ranks (with zigzag/non-contiguous ranges
        # AND optional completely empty last rank to verify zero-deadlock!).
        if use_empty_last_rank:
            ranges_by_rank: tuple[tuple[tuple[int, int, int], ...], ...] = (
                ((0, 18, 0), (50, 60, 18)),  # 28 tokens
                ((18, 36, 0), (60, 70, 18)),  # 28 tokens
                ((36, 50, 0), (70, 80, 14)),  # 24 tokens
                (),  # 0 tokens!
            )
        else:
            ranges_by_rank = (
                ((0, 14, 0), (66, 80, 14)),  # 28 tokens (zigzag)
                ((14, 28, 0), (52, 66, 14)),  # 28 tokens
                ((28, 40, 0),),  # 12 tokens
                ((40, 52, 0),),  # 12 tokens
            )

        counts = tuple(sum(e - s for s, e, _ in rs) for rs in ranges_by_rank)
        my_ranges = ranges_by_rank[rank]
        local_to_global_list = [g for s, e, _ in my_ranges for g in range(s, e)]
        valid_n = len(local_to_global_list)
        local_seq_len = max(counts)  # include trailing padding on shorter ranks!
        l2g = torch.tensor(local_to_global_list, dtype=torch.long)
        local_conv_anc = (
            full_row.ple_conv_ancestors[l2g]
            if valid_n > 0
            else torch.empty((0, 4), dtype=torch.long)
        )
        local_ngram_anc = (
            full_row.ple_ngram_ancestors[l2g]
            if valid_n > 0
            else torch.empty((0, 3), dtype=torch.long)
        )

        cp_group = torch.distributed.group.WORLD
        layout_index = TokenLayoutIndex(
            ownership_ranges_by_rank=ranges_by_rank,
            token_counts_by_rank=counts,
        )
        cp_state = SimpleNamespace(
            cp_group=cp_group,
            rank_plan=SimpleNamespace(
                token_layout_index=layout_index,
                cp_rank=rank,
            ),
        )
        local_row = Qwen4QsaRowPlan(
            row_index=0,
            valid_tokens=valid_n,
            pool_token_routes=torch.empty((0, 4), dtype=torch.long),
            tail_token_routes=torch.full((local_seq_len, 3), -1, dtype=torch.int32),
            query_groups=(),
            ple_ngram_ancestors=local_ngram_anc,
            ple_conv_ancestors=local_conv_anc,
            ple_local_to_global=l2g,
            ple_global_seq_len=seq_len,
        )
        state_cp = Qwen4PrefixTreeState(
            compress_ratio=4,
            rows=(local_row,),
            combined_k_rows=seq_len,
            context_parallel_state=cast(Any, cp_state),
        )

        # Identical global inputs & weights across all ranks
        ple = Qwen4PLELayer(
            layer_idx=1,
            hidden_size=channels // 4,
            hc_count=4,
            ple_embed_dim=64,
            vocab_size=256,
            ngram_size=3,
            heads_per_ngram=4,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=16,
            eos_token_id=250,
            ple_conv_kernel_size=4,
        ).to(dtype=dtype)
        x_global = torch.randn((1, seq_len, channels), dtype=dtype)
        dy_global = torch.randn((1, seq_len, channels), dtype=dtype)

        # 1. Exact CP=1 reference
        x_ref = x_global.clone().requires_grad_(True)
        ple.zero_grad()
        y_ref = ple._short_conv_prefix_tree(x_ref, state_full)
        y_ref.backward(dy_global)
        assert x_ref.grad is not None and ple.conv1d.weight.grad is not None
        dx_ref = x_ref.grad.detach().clone()
        dw_ref = ple.conv1d.weight.grad.detach().clone()

        # 2. Lean CP=4 halo path (`ART_QWEN4_PLE_OPT=1`)
        os.environ[QWEN4_PLE_OPT_ENV] = "1"
        device = torch.device("cpu")
        plan = ple._get_or_build_cp_halo_plan(local_row, cp_state, device)
        assert ple._get_or_build_cp_halo_plan(local_row, cp_state, device) is plan
        # Recreate the same layout on only one rank. The other ranks must
        # join plan construction even though their local cache entries survive.
        if rank == 0:
            state_cp = replace(state_cp, rows=(replace(local_row),))
        x_local = torch.zeros((1, local_seq_len, channels), dtype=dtype)
        dy_local = torch.zeros((1, local_seq_len, channels), dtype=dtype)
        if valid_n > 0:
            x_local[0, :valid_n].copy_(x_global[0, l2g])
            dy_local[0, :valid_n].copy_(dy_global[0, l2g])
        x_local.requires_grad_(True)
        ple.zero_grad()
        y_local = ple._short_conv_prefix_tree(x_local, state_cp)
        y_local.backward(dy_local)

        assert x_local.grad is not None and ple.conv1d.weight.grad is not None
        # Sum dw across CP ranks (in Megatron, DP/CP all-reduces weight grads)
        dw_cp = ple.conv1d.weight.grad.detach().clone()
        torch.distributed.all_reduce(dw_cp, op=torch.distributed.ReduceOp.SUM)

        y_err = _rel_l2(y_local[0, :valid_n], y_ref[0, l2g]) if valid_n > 0 else 0.0
        dx_err = (
            _rel_l2(x_local.grad[0, :valid_n], dx_ref[0, l2g]) if valid_n > 0 else 0.0
        )
        dw_err = _rel_l2(dw_cp, dw_ref)
        result_queue.put(
            (rank, y_err, dx_err, dw_err, plan.total_send, plan.total_recv)
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("use_empty_last_rank", [False, True])
def test_ple_cp4_halo_exact_equivalence(
    tmp_path: Any,
    use_empty_last_rank: bool,
) -> None:
    import torch.multiprocessing as mp

    init_file = str(tmp_path / f"cp4_init_{int(use_empty_last_rank)}")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _cp4_halo_worker,
        args=(4, init_file, use_empty_last_rank, q),
        nprocs=4,
        join=True,
    )
    results = sorted([q.get() for _ in range(4)], key=lambda item: item[0])
    total_halo_rows = 0
    for rank, y_err, dx_err, dw_err, total_send, total_recv in results:
        assert y_err < 1e-5, f"rank {rank} fwd err={y_err}"
        assert dx_err < 1e-5, f"rank {rank} dx err={dx_err}"
        assert dw_err < 1e-5, f"rank {rank} dw err={dw_err}"
        total_halo_rows += total_recv
    # Halo exchanges ONLY cross-rank boundary ancestors — far smaller than 4 * 80 = 320!
    assert 0 < total_halo_rows < 60


# ---------------------------------------------------------------------------
# 6. Dynamic Selective AC Planner, MP Sync & R3 Compatibility
# ---------------------------------------------------------------------------


def _fake_pg(ranks: tuple[int, ...]) -> Any:
    return SimpleNamespace(ranks=ranks, size=lambda: len(ranks))


def test_qwen4_mp_sync_groups_schedule() -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.qwen4.layer import _collect_qwen4_mp_sync_groups

    # Singleton / DP-only -> empty (never touches unrelated DP replicas!)
    dec_dp_only = SimpleNamespace(
        layers=[
            SimpleNamespace(
                pg_collection=SimpleNamespace(
                    tp=_fake_pg((0,)), cp=_fake_pg((0,)), ep=_fake_pg((0,))
                )
            )
        ]
    )
    assert _collect_qwen4_mp_sync_groups(dec_dp_only) == ()

    # Aligned CP=EP=4 with distinct ProcessGroup handles -> collapses to 1 pass!
    cp_pg = _fake_pg((0, 1, 2, 3))
    ep_pg = _fake_pg((0, 1, 2, 3))
    dec_aligned = SimpleNamespace(
        layers=[SimpleNamespace(pg_collection=SimpleNamespace(tp_cp=cp_pg, ep=ep_pg))]
    )
    assert _collect_qwen4_mp_sync_groups(dec_aligned) == (cp_pg,)

    # Non-aligned tp_cp=4, ep=6 -> min(4, 6) // gcd(4, 6) = 2 alternating rounds!
    tp_cp_pg = _fake_pg((0, 1, 2, 3))
    ep6_pg = _fake_pg((0, 1, 2, 3, 4, 5))
    dec_nonaligned = SimpleNamespace(
        layers=[
            SimpleNamespace(pg_collection=SimpleNamespace(tp_cp=tp_cp_pg, ep=ep6_pg))
        ]
    )
    assert _collect_qwen4_mp_sync_groups(dec_nonaligned) == (
        tp_cp_pg,
        ep6_pg,
        tp_cp_pg,
        ep6_pg,
    )


def test_qwen4_dynamic_selective_ac_hbm_budget_and_r3() -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.qwen4.layer import (
        Qwen4DynamicAcController,
        Qwen4SelectiveAcPolicy,
        _estimate_qwen4_layer_activation_bytes_per_cp_tok,
        resolve_qwen4_selective_ac_plan,
    )

    cfg = SimpleNamespace(
        recompute_granularity="full",
        hidden_size=2048,
        qwen4_hc_count=4,
        num_attention_heads=16,
        num_query_groups=2,
        kv_channels=256,
        qwen4_indexer_budget=2048,
        qwen4_indexer_n_heads=4,
        qwen4_indexer_head_dim=128,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        moe_router_topk=8,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        qwen4_vocab_size=248320,
        context_parallel_size=4,
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        sequence_parallel=False,
    )
    decoder = SimpleNamespace(config=cfg, layers=[])
    layer_is_qsa = tuple((i % 4) == 3 for i in range(40))
    layer_has_ple = tuple(i == 1 for i in range(40))
    ctrl = Qwen4DynamicAcController(
        layer_is_qsa=layer_is_qsa,
        layer_has_ple=layer_has_ple,
        policy=Qwen4SelectiveAcPolicy(mode="auto"),
    )

    total_h200 = 141 * (1024**3)
    hbm_115g = (115 * (1024**3), total_h200)
    hbm_64g = (64 * (1024**3), total_h200)
    total_b300 = 275 * (1024**3)
    hbm_b300_245g = (245 * (1024**3), total_b300)

    def _fake_cuda_hidden(cp_tokens: int) -> Any:
        return SimpleNamespace(
            is_cuda=True,
            shape=(cp_tokens, 1, 2048),
            device=torch.device("cpu"),
        )

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "art.megatron.qwen4.layer._r3_expects_recompute_reuse", return_value=False
        ),
    ):
        # Tiny shape (< 512 cp_tokens) -> full recompute
        with patch(
            "art.megatron.qwen4.layer._available_cuda_hbm", return_value=hbm_115g
        ):
            modes_tiny, mlp_only = ctrl.resolve_modes(decoder, _fake_cuda_hidden(128))
        assert all(m == "full" for m in modes_tiny)
        assert mlp_only is False

        # Horizon slope ceiling (131K @ CP=4 -> 32,768 cp_tokens):
        # 8K, 35K, 65K, and 131K MUST select the identical monotone layer plan on 4xH200
        # so TrainerRank's linear memory planner never learns an inflated slope at 8K/35K.
        with patch(
            "art.megatron.qwen4.layer._available_cuda_hbm", return_value=hbm_115g
        ):
            modes_8k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(2048))
            modes_35k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(8960))
            modes_65k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(16384))
            modes_131k, any_mlp_131k = ctrl.resolve_modes(
                decoder, _fake_cuda_hidden(32768)
            )
        assert modes_8k == modes_35k == modes_65k == modes_131k
        upgraded_h200 = sum(m != "full" for m in modes_131k)
        assert 4 <= upgraded_h200 <= 12
        assert any_mlp_131k is True
        # Upgraded layers strictly prioritize QSA full-attention layers first.
        upgraded_indices = [i for i, m in enumerate(modes_131k) if m != "full"]
        assert all(layer_is_qsa[i] for i in upgraded_indices[: min(10, upgraded_h200)])

        # Verify TrainerRank's exact linear memory model (`fit_points` / `predict`)
        # never poisons 65K/131K admission regardless of observation order.
        from art.trainer_rank._memory_model import fit_points, merge_points, predict

        static_bytes = 21 * (1024**3)
        full_ac_slope_per_global_tok = 37 * (1024**3) / 131072
        extra_per_global_tok = (
            sum(
                _estimate_qwen4_layer_activation_bytes_per_cp_tok(
                    cfg=cfg,
                    is_qsa=layer_is_qsa[i],
                    has_ple=layer_has_ple[i],
                    tp_size=1,
                    etp_size=1,
                    sequence_parallel=False,
                    fused_hc=True,
                    mlp_checkpointed=(modes_131k[i] == "qwen4_mlp_only"),
                )
                for i in upgraded_indices
            )
            / 4.0
        )

        def _sim_delta(global_tokens: int) -> int:
            return int(
                global_tokens * (full_ac_slope_per_global_tok + extra_per_global_tok)
            )

        pts = {t: (t, _sim_delta(t)) for t in (8192, 35840, 65536, 131072)}
        for seq_order in (
            [pts[8192]],
            [pts[35840]],
            [pts[131072], pts[35840]],
            [pts[8192], pts[35840], pts[65536], pts[131072]],
        ):
            fixed, slope = fit_points(merge_points(seq_order))
            pred_131k_total = static_bytes + predict(fixed, slope, 131072)
            assert pred_131k_total <= total_h200 - 18 * (1024**3)

        # Tighter HBM (64 GiB free on H200) stays conservative at full AC.
        with patch(
            "art.megatron.qwen4.layer._available_cuda_hbm", return_value=hbm_64g
        ):
            modes_tight, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(32768))
        assert sum(m != "full" for m in modes_tight) == 0

        # Higher HBM (4xB300, 245 GiB free) upgrades significantly more layers monotonically,
        # and scales down cleanly when cp_tokens > horizon_cp_tokens (e.g. 262K @ CP=4).
        with patch(
            "art.megatron.qwen4.layer._available_cuda_hbm", return_value=hbm_b300_245g
        ):
            modes_b300_35k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(8960))
            modes_b300_131k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(32768))
            modes_b300_262k, _ = ctrl.resolve_modes(decoder, _fake_cuda_hidden(65536))
        assert modes_b300_35k == modes_b300_131k
        assert sum(m != "full" for m in modes_b300_131k) > upgraded_h200
        assert sum(m != "full" for m in modes_b300_262k) < sum(
            m != "full" for m in modes_b300_131k
        )

    # R3 active -> upgraded layers stay `qwen4_mlp_only` so routers run twice!
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "art.megatron.qwen4.layer._available_cuda_hbm", return_value=hbm_b300_245g
        ),
        patch(
            "art.megatron.qwen4.layer._r3_expects_recompute_reuse", return_value=True
        ),
    ):
        modes_r3, mlp_only_r3 = ctrl.resolve_modes(decoder, _fake_cuda_hidden(32768))
    assert mlp_only_r3 is True
    assert all(m in ("full", "qwen4_mlp_only") for m in modes_r3)
    assert any(m == "qwen4_mlp_only" for m in modes_r3)

    # Escape hatch `mode="full"` -> all 40 layers full-checkpointed AND installer returns None
    modes_full, _ = resolve_qwen4_selective_ac_plan(
        cfg=cfg,
        decoder=decoder,
        hidden_states=_fake_cuda_hidden(2048),
        layer_is_qsa=layer_is_qsa,
        layer_has_ple=layer_has_ple,
        policy=Qwen4SelectiveAcPolicy(mode="full"),
    )
    assert all(m == "full" for m in modes_full)

    # Sanity check estimator monotonic wrt mlp_checkpointed & fused_hc
    b_fused = _estimate_qwen4_layer_activation_bytes_per_cp_tok(
        cfg=cfg,
        is_qsa=False,
        has_ple=False,
        tp_size=1,
        etp_size=1,
        sequence_parallel=False,
        fused_hc=True,
        mlp_checkpointed=False,
    )
    b_mlp_ckpt = _estimate_qwen4_layer_activation_bytes_per_cp_tok(
        cfg=cfg,
        is_qsa=False,
        has_ple=False,
        tp_size=1,
        etp_size=1,
        sequence_parallel=False,
        fused_hc=True,
        mlp_checkpointed=True,
    )
    b_unfused = _estimate_qwen4_layer_activation_bytes_per_cp_tok(
        cfg=cfg,
        is_qsa=False,
        has_ple=False,
        tp_size=1,
        etp_size=1,
        sequence_parallel=False,
        fused_hc=False,
        mlp_checkpointed=False,
    )
    assert b_mlp_ckpt < b_fused < b_unfused


@pytest.mark.parametrize("policy", ["0", "full"])
def test_full_ac_leaves_decoder_unmodified(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    pytest.importorskip("megatron.core")
    pytest.importorskip("triton")  # QSA imports the Triton range kernels.
    from megatron.core.transformer import transformer_block

    from art.megatron.qwen4.layer import QWEN4_SELECTIVE_AC_ENV, Qwen4TransformerLayer
    from art.megatron.selective_recompute import install_selective_recompute

    decoder = transformer_block.TransformerBlock.__new__(
        transformer_block.TransformerBlock
    )
    nn.Module.__init__(decoder)
    decoder.layers = [Qwen4TransformerLayer.__new__(Qwen4TransformerLayer)]
    decoder.config = SimpleNamespace(recompute_granularity="full")
    monkeypatch.setenv(QWEN4_SELECTIVE_AC_ENV, policy)
    original = transformer_block.checkpointed_forward
    assert (
        install_selective_recompute(
            [SimpleNamespace(decoder=decoder)], SimpleNamespace()
        )
        is None
    )
    assert not hasattr(decoder, "_art_qwen4_dynamic_ac_controller")
    assert transformer_block.checkpointed_forward is original

    # Prove this decoder is eligible and the disabled check isn't vacuous.
    monkeypatch.setenv(QWEN4_SELECTIVE_AC_ENV, "auto")
    with patch(
        "art.megatron.selective_recompute._install_selective_checkpointed_forward_dispatch"
    ):
        plan = install_selective_recompute(
            [SimpleNamespace(decoder=decoder)], SimpleNamespace()
        )
    assert plan is not None and plan.policy == "qwen4_dynamic"


def test_checkpointed_mlp_replays_routes_without_lora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("megatron.core")
    from megatron.core import tensor_parallel

    from art.megatron.qwen4.layer import Qwen4TransformerLayer
    from art.megatron.routed_experts import CURRENT_ROUTES, RoutingContext, use_routes

    routes = RoutingContext(targets={})

    def mlp(x: Tensor, padding_mask: Any) -> Tensor:
        return x * (3 if CURRENT_ROUTES.get() is routes else 1)

    def checkpoint(fn: Any, distribute: bool, *args: Tensor) -> Tensor:
        return torch_ckpt.checkpoint(fn, *args, use_reentrant=True)

    monkeypatch.setattr(tensor_parallel, "checkpoint", checkpoint)
    layer = Qwen4TransformerLayer.__new__(Qwen4TransformerLayer)
    nn.Module.__init__(layer)
    layer.mlp = mlp
    x = torch.ones(2, requires_grad=True)
    with use_routes(routes):
        out = layer._run_checkpointed_mlp(x)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 3))


# Keep `_PleCpHaloExchangeFn` imported cleanly for direct symbol availability check
assert issubclass(_PleCpHaloExchangeFn, torch.autograd.Function)
assert issubclass(Qwen4RMSNorm, nn.Module)
