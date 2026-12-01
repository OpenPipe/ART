import sys
from types import ModuleType
from typing import Any

import pytest
import torch

from art.megatron.runtime import te_cutlass_grouped_gemm as guard

EXPERTS, IN, OUT = 4, 8, 6


@pytest.fixture
def te_gemm(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """A fake TE grouped GEMM that must never see a call without rows."""
    calls: list[dict[str, Any]] = []

    def general_grouped_gemm(A, B, out, quantization_params, out_dtype, **kwargs):
        rows = sum(kwargs["m_splits"])
        assert rows > 0, "an all-empty grouped GEMM reached Transformer Engine"
        calls.append({"layout": kwargs.get("layout", "TN"), "rows": rows})
        return out, [], []

    modules = {
        name: ModuleType(name)
        for name in (
            "transformer_engine",
            "transformer_engine.pytorch",
            "transformer_engine.pytorch.cpp_extensions",
            "transformer_engine.pytorch.cpp_extensions.gemm",
            "transformer_engine.pytorch.module.grouped_linear",
        )
    }
    for name, module in modules.items():
        setattr(module, "general_grouped_gemm", general_grouped_gemm)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent in modules:
            setattr(modules[parent], child, module)
    monkeypatch.setattr(
        guard, "_te_cutlass_grouped_gemm_fallback_reason", lambda **_: None
    )
    # Restore the TE environment the guard forces once the test ends.
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    monkeypatch.setenv("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK", "1")
    guard.install_te_cutlass_grouped_gemm_guard()
    return calls


class _GroupedLinear(torch.autograd.Function):
    """TE GroupedLinear's forward, dgrad and wgrad grouped GEMM calls."""

    @staticmethod
    def forward(ctx, x, weight, main_grad, m_splits, accumulate):
        gemm = sys.modules["transformer_engine.pytorch.module.grouped_linear"]
        weights = list(weight.unbind(0))
        out = torch.empty(sum(m_splits), OUT, dtype=x.dtype)
        gemm.general_grouped_gemm(
            weights,
            list(torch.split(x, m_splits)),
            [out],
            [None],
            x.dtype,
            single_output=True,
            m_splits=m_splits,
        )
        ctx.save_for_backward(x, weight, main_grad)
        ctx.m_splits, ctx.accumulate = m_splits, accumulate
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        gemm = sys.modules["transformer_engine.pytorch.module.grouped_linear"]
        (grad_output,) = grad_outputs
        x, weight, main_grad = ctx.saved_tensors
        m_splits = ctx.m_splits
        dgrad = torch.empty(sum(m_splits), IN, dtype=x.dtype)
        gemm.general_grouped_gemm(
            list(weight.unbind(0)),
            list(torch.split(grad_output, m_splits)),
            [dgrad],
            [None],
            x.dtype,
            single_output=True,
            layout="NN",
            m_splits=m_splits,
            grad=True,
        )
        # Uninitialized wgrad buffers, or main_grad when accumulating into it.
        wgrad = main_grad if ctx.accumulate else torch.full_like(weight, float("nan"))
        gemm.general_grouped_gemm(
            list(torch.split(x, m_splits)),
            list(torch.split(grad_output, m_splits)),
            list(wgrad.unbind(0)),
            [None],
            x.dtype,
            layout="NT",
            m_splits=m_splits,
            grad=True,
            accumulate=ctx.accumulate,
        )
        return dgrad, None if ctx.accumulate else wgrad, None, None, None


def _run(m_splits: list[int], *, accumulate: bool = False):
    x = torch.randn(sum(m_splits), IN, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(EXPERTS, OUT, IN, dtype=torch.bfloat16, requires_grad=True)
    main_grad = torch.ones(EXPERTS, OUT, IN, dtype=torch.bfloat16)
    y = _GroupedLinear.apply(x, weight, main_grad, m_splits, accumulate)
    (y.float().sum() * 2.0).backward()
    return x, weight, main_grad, y


def test_all_empty_groups_skip_te_and_keep_autograd_shapes(te_gemm) -> None:
    x, weight, _main_grad, y = _run([0] * EXPERTS)

    assert te_gemm == []
    assert y.shape == (0, OUT) and y.dtype == torch.bfloat16
    assert x.grad is not None and x.grad.shape == (0, IN)
    assert weight.grad is not None and weight.grad.shape == weight.shape
    assert torch.count_nonzero(weight.grad) == 0


def test_all_empty_groups_leave_accumulated_main_grad_unchanged(te_gemm) -> None:
    _x, weight, main_grad, _y = _run([0] * EXPERTS, accumulate=True)

    assert te_gemm == []
    assert weight.grad is None
    assert torch.equal(main_grad, torch.ones_like(main_grad))


def test_calls_with_rows_reach_te(te_gemm) -> None:
    _run([0, 3, 0, 2])

    assert te_gemm == [
        {"layout": "TN", "rows": 5},
        {"layout": "NN", "rows": 5},
        {"layout": "NT", "rows": 5},
    ]


@pytest.mark.parametrize("m_splits", [[0, 3, 0, 2], [0] * EXPERTS])
def test_fallback_refusal_is_unchanged(te_gemm, monkeypatch, m_splits) -> None:
    monkeypatch.setattr(
        guard, "_te_cutlass_grouped_gemm_fallback_reason", lambda **_: "test reason"
    )

    with pytest.raises(RuntimeError, match="fallback path: test reason"):
        _run(m_splits)
    assert te_gemm == []


def _fake_grouped_mm_cpu(
    x_2d: torch.Tensor, rhs_3d: torch.Tensor, *, offs: torch.Tensor
) -> torch.Tensor:
    """Reference CPU implementation matching `torch._grouped_mm(x, rhs, offs=offs)`."""
    ends = [int(v) for v in offs.tolist()]
    starts = [0, *ends[:-1]]
    parts = []
    for idx, (s, e) in enumerate(zip(starts, ends, strict=True)):
        if e > s:
            parts.append(x_2d[s:e] @ rhs_3d[idx])
    return torch.cat(parts, dim=0)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize("single_output", [True, False])
def test_sm10x_torch_grouped_mm_packs_frozen_params_and_matches_exact_matmul(
    te_gemm,
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    single_output: bool,
) -> None:
    """SM100/SM103 BF16 TN/NN calls coalesce frozen expert Parameters once in-place
    and dispatch through single-launch `torch._grouped_mm`, handling zero-token experts."""
    torch.manual_seed(0)
    experts, k_dim, n_dim = 4, 16, 8
    m_splits = [0, 3, 0, 5]
    total_m = sum(m_splits)

    # Separately allocated frozen nn.Parameters (mirrors te.GroupedLinear in LoRA mode).
    weights = [
        torch.nn.Parameter(
            torch.randn(n_dim, k_dim, dtype=torch.bfloat16) * 0.1, requires_grad=False
        )
        for _ in range(experts)
    ]
    storage_ptrs_before = {w.untyped_storage().data_ptr() for w in weights}
    assert len(storage_ptrs_before) == experts

    x = torch.randn(total_m, k_dim, dtype=torch.bfloat16)
    dy = torch.randn(total_m, n_dim, dtype=torch.bfloat16)
    y_buf = torch.empty(total_m, n_dim, dtype=torch.bfloat16)
    dx_buf = torch.empty(total_m, k_dim, dtype=torch.bfloat16)

    gmm_calls: list[tuple[tuple[int, ...], tuple[int, ...], list[int]]] = []

    def _recording_grouped_mm(
        x_2d: torch.Tensor, rhs_3d: torch.Tensor, *, offs: torch.Tensor
    ) -> torch.Tensor:
        gmm_calls.append((tuple(x_2d.shape), tuple(rhs_3d.shape), offs.tolist()))
        return _fake_grouped_mm_cpu(x_2d, rhs_3d, offs=offs)

    monkeypatch.setattr(torch, "_grouped_mm", _recording_grouped_mm, raising=False)
    monkeypatch.setattr(guard, "_grouped_gemm_device_capability", lambda _t: capability)
    # Bypass CUDA device check so the SM10x dispatch logic is exercised on CPU CI.
    orig_is_cuda = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    try:
        gemm = sys.modules["transformer_engine.pytorch.cpp_extensions.gemm"]
        x_list = list(torch.split(x, m_splits, dim=0))
        y_arg = [y_buf] if single_output else list(torch.split(y_buf, m_splits, dim=0))
        gemm.general_grouped_gemm(
            weights,
            x_list,
            y_arg,
            [None] * experts,
            torch.bfloat16,
            layout="TN",
            m_splits=m_splits,
            single_output=single_output,
        )

        # Frozen expert Parameters were packed in-place into one shared storage.
        storage_ptrs_after = {w.untyped_storage().data_ptr() for w in weights}
        assert len(storage_ptrs_after) == 1

        # Backward dgrad (layout="NN") reuses the exact packed storage with zero copy.
        dy_list = list(torch.split(dy, m_splits, dim=0))
        dx_arg = (
            [dx_buf] if single_output else list(torch.split(dx_buf, m_splits, dim=0))
        )
        gemm.general_grouped_gemm(
            weights,
            dy_list,
            dx_arg,
            [None] * experts,
            torch.bfloat16,
            layout="NN",
            m_splits=m_splits,
            grad=True,
            single_output=single_output,
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda)

    assert te_gemm == []
    assert gmm_calls == [
        ((total_m, k_dim), (experts, k_dim, n_dim), [0, 3, 3, 8]),
        ((total_m, n_dim), (experts, n_dim, k_dim), [0, 3, 3, 8]),
    ]
    ref_y = torch.cat(
        [x_list[i] @ weights[i].T for i in range(experts) if m_splits[i] > 0], dim=0
    )
    ref_dx = torch.cat(
        [dy_list[i] @ weights[i] for i in range(experts) if m_splits[i] > 0], dim=0
    )
    assert torch.equal(y_buf, ref_y)
    assert torch.equal(dx_buf, ref_dx)


def test_sm10x_torch_grouped_mm_skips_non_sm10_and_trainable_fragmented_weights(
    te_gemm,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM90/SM120 and trainable non-contiguous weights must fall through to TE untouched."""
    experts, k_dim, n_dim = 4, 16, 8
    m_splits = [2, 2, 2, 2]
    total_m = sum(m_splits)
    x = torch.randn(total_m, k_dim, dtype=torch.bfloat16)
    out = torch.empty(total_m, n_dim, dtype=torch.bfloat16)

    gmm_called = False

    def _fail_grouped_mm(*_args, **_kwargs):
        nonlocal gmm_called
        gmm_called = True
        raise AssertionError("should not invoke torch._grouped_mm")

    monkeypatch.setattr(torch, "_grouped_mm", _fail_grouped_mm, raising=False)
    orig_is_cuda = torch.Tensor.is_cuda
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    try:
        gemm = sys.modules["transformer_engine.pytorch.cpp_extensions.gemm"]
        # 1. Non-SM10x (Hopper SM90, SM120) stays on TE even with contiguous 3D weights.
        w_contig = torch.randn(experts, n_dim, k_dim, dtype=torch.bfloat16)
        for cap in ((9, 0), (12, 0)):
            monkeypatch.setattr(
                guard, "_grouped_gemm_device_capability", lambda _t, _c=cap: _c
            )
            gemm.general_grouped_gemm(
                list(w_contig.unbind(0)),
                list(torch.split(x, m_splits, dim=0)),
                [out],
                [None] * experts,
                torch.bfloat16,
                layout="TN",
                m_splits=m_splits,
                single_output=True,
            )

        # 2. Trainable separately allocated Parameters on SM103 are NEVER mutated in-place.
        monkeypatch.setattr(
            guard, "_grouped_gemm_device_capability", lambda _t: (10, 3)
        )
        trainable_w = [
            torch.nn.Parameter(
                torch.randn(n_dim, k_dim, dtype=torch.bfloat16), requires_grad=True
            )
            for _ in range(experts)
        ]
        ptrs_before = [w.untyped_storage().data_ptr() for w in trainable_w]
        gemm.general_grouped_gemm(
            trainable_w,
            list(torch.split(x, m_splits, dim=0)),
            [out],
            [None] * experts,
            torch.bfloat16,
            layout="TN",
            m_splits=m_splits,
            single_output=True,
        )
        assert [w.untyped_storage().data_ptr() for w in trainable_w] == ptrs_before
    finally:
        monkeypatch.setattr(torch.Tensor, "is_cuda", orig_is_cuda)

    assert gmm_called is False
    assert len(te_gemm) == 3


def test_as_contiguous_3d_view_rejects_distinct_storages_and_accepts_unbound_3d() -> (
    None
):
    w3d = torch.randn(4, 8, 16, dtype=torch.bfloat16)
    view = guard._as_contiguous_3d_view(list(w3d.unbind(0)))
    assert view is not None
    assert view.shape == (4, 8, 16)
    assert view.data_ptr() == w3d.data_ptr()

    separate = [torch.randn(8, 16, dtype=torch.bfloat16) for _ in range(4)]
    assert guard._as_contiguous_3d_view(separate) is None


def test_cuda13_cublas_pin_meets_te_214_grouped_gemm_requirement() -> None:
    """TE 2.14.1 `nvte_grouped_gemm` requires cuBLAS >= 13.3 (`130300`)."""
    from pathlib import Path
    import re
    import tomllib

    repo_root = Path(__file__).resolve().parents[2]
    for rel in ("pyproject.toml", "megatron_runtime/pyproject.toml"):
        data = tomllib.loads((repo_root / rel).read_text(encoding="utf-8"))
        overrides = data["tool"]["uv"]["override-dependencies"]
        matches = [o for o in overrides if o.startswith("nvidia-cublas==")]
        assert len(matches) == 1, (
            f"{rel}: expected one nvidia-cublas override, got {matches}"
        )
        m = re.match(r"nvidia-cublas==(\d+)\.(\d+)\.", matches[0])
        assert m is not None, matches[0]
        major, minor = int(m.group(1)), int(m.group(2))
        assert (major, minor) >= (13, 3), f"{rel} pins {matches[0]} (< 13.3)"
