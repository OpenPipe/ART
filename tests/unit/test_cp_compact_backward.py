"""Unit tests for compact ArtContextParallelFn direct-backward helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")

from art.megatron.context_parallel import block_mask as cp_block_mask  # noqa: E402
from art.megatron.context_parallel import executor as cp_exec  # noqa: E402
from art.megatron.context_parallel.types import (  # noqa: E402
    AttnMaskKind,
    AttnSlice,
    ExactMaskMetadata,
    FlexMaskSpec,
    TokenRange,
)
from art.megatron.flex_attn import compiled as flex_compiled  # noqa: E402


@pytest.mark.parametrize("sliding_window", [None, 4])
def test_interval_mask_graph_matches_mask_mod_and_attaches_buffers(
    sliding_window: int | None,
) -> None:
    group_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int64)
    parent_ids = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1], dtype=torch.int64)
    input_pos = torch.tensor([0, 1, 2, 3, 4, 3, 4, 5], dtype=torch.int64)
    context = cp_block_mask.prepare_block_mask_context(
        group_ids=group_ids,
        parent_ids=parent_ids,
        input_pos=input_pos,
    )
    q_indices = torch.arange(8, dtype=torch.int64)
    k_indices = torch.arange(8, dtype=torch.int64)
    spec = FlexMaskSpec(
        q_len=8,
        k_len=8,
        block_size=(4, 4),
        slices=(
            AttnSlice(TokenRange(0, 8), TokenRange(0, 8), AttnMaskKind.CAUSAL, 0, 0),
        ),
        exact_mask=ExactMaskMetadata(
            q_token_indices=q_indices,
            k_token_indices=k_indices,
            cache_key=f"unit_{sliding_window}",
        ),
    )
    bm = cp_block_mask.build_block_mask_from_context(
        spec,
        context=context,
        device=torch.device("cpu"),
        sliding_window=sliding_window,
        validate=False,
    )
    assert bm is not None
    buffers = getattr(bm.mask_mod, "_art_interval_mask_buffers", None)
    assert buffers is not None
    assert len(buffers) == (5 if sliding_window is None else 7)
    assert getattr(bm.mask_mod, "_art_sliding_window", "missing") == sliding_window

    submods = flex_compiled._get_interval_mask_backward_submods(sliding_window)
    mask_gm = submods["mask_graph"][0]
    qi = torch.arange(8)[:, None].expand(8, 8)
    ki = torch.arange(8)[None, :].expand(8, 8)
    zero = torch.zeros((), dtype=torch.int64)
    expected = bm.mask_mod(zero, zero, qi, ki)
    actual = mask_gm(zero, zero, qi, ki, *buffers)
    assert torch.equal(actual, expected)


def test_interval_mask_submods_restore_force_dynamic_after_mutation() -> None:
    submods = flex_compiled._get_interval_mask_backward_submods(None)
    for pair in submods.values():
        assert getattr(pair[0], "torchdynamo_force_dynamic", False) is True
        setattr(pair[0], "torchdynamo_force_dynamic", False)

    refetched = flex_compiled._get_interval_mask_backward_submods(None)
    assert refetched is submods
    for pair in refetched.values():
        assert getattr(pair[0], "torchdynamo_force_dynamic", False) is True


def test_pad_and_stage_lse_tensor_helpers() -> None:
    lse = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]])
    padded = cp_exec._pad_stage_lse_tensor(lse, target_len=6, fill_value=0.0)
    assert padded.shape == (2, 6)
    assert torch.equal(padded[:, :4], lse)
    assert torch.equal(padded[:, 4:], torch.zeros(2, 2))
    assert cp_exec._pad_stage_lse_tensor(lse, target_len=4) is lse

    cache = SimpleNamespace(range_indices={})
    state = cast(Any, SimpleNamespace(execution_cache=cache))
    full_plan = cast(
        Any, SimpleNamespace(q_len=4, owner_local_q_ranges=(TokenRange(0, 4),))
    )
    assert (
        cp_exec._stage_lse_tensor(lse_flat=lse, state=state, stage_plan=full_plan)
        is lse
    )

    partial_plan = cast(
        Any,
        SimpleNamespace(
            q_len=2,
            owner_local_q_ranges=(TokenRange(1, 2), TokenRange(3, 4)),
        ),
    )
    gathered = cp_exec._stage_lse_tensor(
        lse_flat=lse, state=state, stage_plan=partial_plan
    )
    assert torch.equal(gathered, lse[:, [1, 3]])

    empty_plan = cast(Any, SimpleNamespace(q_len=0, owner_local_q_ranges=()))
    empty = cp_exec._stage_lse_tensor(lse_flat=lse, state=state, stage_plan=empty_plan)
    assert empty.shape == (2, 0)


def test_softmax_offset_backward_compact_bf16_matches_fp32() -> None:
    gen = torch.Generator().manual_seed(77)
    grad_out = torch.randn(4, 16, 64, generator=gen, dtype=torch.bfloat16)
    accum_out_fp32 = torch.randn(4, 16, 64, generator=gen, dtype=torch.float32)
    accum_out_bf16 = accum_out_fp32.to(dtype=torch.bfloat16)
    accum_lse = torch.randn(4, 16, generator=gen, dtype=torch.float32)
    sink = torch.linspace(-0.3, 0.4, 4, dtype=torch.float32)

    g_out_32, g_lse_32, g_sink_32 = cp_exec._softmax_offset_backward_values(
        grad_output=grad_out,
        accum_out=accum_out_fp32,
        accum_lse=accum_lse,
        softmax_offset=sink,
    )
    g_out_16, g_lse_16, g_sink_16 = cp_exec._softmax_offset_backward_values(
        grad_output=grad_out,
        accum_out=accum_out_bf16,
        accum_lse=accum_lse,
        softmax_offset=sink,
    )
    assert g_out_16.dtype == torch.float32
    assert g_lse_16 is not None and g_lse_32 is not None
    assert g_sink_16 is not None and g_sink_32 is not None
    torch.testing.assert_close(g_out_16, g_out_32, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_lse_16, g_lse_32, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(g_sink_16, g_sink_32, rtol=2e-2, atol=2e-2)


def test_can_use_compact_direct_backward_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.randn(8, 1, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(8, 1, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(8, 1, 2, 64, dtype=torch.bfloat16)
    state = cast(
        Any,
        SimpleNamespace(
            rank_plan=SimpleNamespace(stage_plans=()),
            execution_cache=SimpleNamespace(block_masks={}),
        ),
    )
    # CPU tensors are always routed to the recorded-tape fallback.
    assert not cp_exec._can_use_compact_direct_backward(
        query=q, key=k, value=v, state=state, compile_enabled=True, sliding_window=None
    )
    # Patched internal hooks disable compact direct backward even on CUDA-like inputs.
    fake_cuda = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(8, 1, 4, 64),
        device=torch.device("cpu"),
    )
    assert cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=True,
        sliding_window=None,
    )
    assert not cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=False,
        sliding_window=None,
    )
    monkeypatch.setattr(
        cp_exec, "_run_context_parallel_forward_recorded", lambda **kw: None
    )
    assert not cp_exec._can_use_compact_direct_backward(
        query=cast(Any, fake_cuda),
        key=cast(Any, fake_cuda),
        value=cast(Any, fake_cuda),
        state=state,
        compile_enabled=True,
        sliding_window=None,
    )


def test_compiled_backward_variants_have_pairwise_distinct_code_objects() -> None:
    """Every compiled flex-attention backward variant must have its own __code__.

    Shared __code__ objects across closures with differing option dicts allow
    TorchDynamo LIFO guard matching to misroute short deterministic Triton
    backward calls onto non-deterministic FA4 FLASH backward once FLASH compiles.
    """
    variants = [
        flex_compiled.sparse_compiled_flex_attention_backward,
        flex_compiled.short_deterministic_flash_sparse_compiled_flex_attention_backward,
        flex_compiled.flash_sparse_compiled_flex_attention_backward,
        flex_compiled.triton_sparse_compiled_flex_attention_backward,
        flex_compiled.triton_num_stages_2_sparse_compiled_flex_attention_backward,
        flex_compiled.blackwell_wide_head_sparse_compiled_flex_attention_backward,
        flex_compiled.sm100_d256_sparse_compiled_flex_attention_backward,
        flex_compiled.sm120_wide_head_sparse_compiled_flex_attention_backward,
    ]
    code_objects = []
    for variant in variants:
        compiled_fn = getattr(variant, "_compiled_backward_fn", None)
        assert compiled_fn is not None
        underlying = getattr(compiled_fn, "__wrapped__", compiled_fn)
        code_objects.append(underlying.__code__)

    assert len({id(code) for code in code_objects}) == len(variants)


def test_sm90_block_sparse_pdl_source_orders_wait_between_q_and_lse() -> None:
    """The SM90 block-sparse producer must execute griddepcontrol_wait before LSE/dPsum."""
    import ast
    from pathlib import Path

    pdl_path = (
        Path(flex_compiled.__file__).resolve().parent / "_sm90_block_sparse_pdl.py"
    )
    source = pdl_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert not has_future_annotations

    fn_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "load_q_do_block_sm90_with_pdl_wait"
    )
    call_lines: dict[str, int] = {}
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            call_lines.setdefault(node.func.id, node.lineno)
        elif isinstance(node.func, ast.Attribute):
            call_lines.setdefault(node.func.attr, node.lineno)

    assert call_lines["load_Q"] < call_lines["griddepcontrol_wait"]
    assert call_lines["griddepcontrol_wait"] < call_lines["load_LSE"]
    assert call_lines["load_LSE"] < call_lines["load_dPsum"]


def test_apply_flash_sm90_block_sparse_pdl_patch_replaces_loader_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from art.megatron.flex_attn import flash_dlse_patch as patch

    def unpatched_loader(m_block, load_Q, load_LSE):
        return (m_block, load_Q, load_LSE)

    def unpatched_producer():
        return unpatched_loader

    sentinel_fixed = object()
    fake_pdl_mod = cast(
        Any, ModuleType("art.megatron.flex_attn._sm90_block_sparse_pdl")
    )
    fake_pdl_mod.load_q_do_block_sm90_with_pdl_wait = sentinel_fixed

    fake_bsu = cast(Any, ModuleType("flash_attn.cute.block_sparse_utils"))
    fake_bsu._load_q_do_block_sm90 = unpatched_loader
    fake_bsu.produce_block_sparse_q_loads_bwd_sm90 = unpatched_producer

    requested_cache_names: list[str] = []
    fresh_cache = {"fresh": True}

    def fake_get_jit_cache(name: str | None = None):
        requested_cache_names.append(str(name))
        return fresh_cache

    fake_cache_utils = cast(Any, ModuleType("flash_attn.cute.cache_utils"))
    fake_cache_utils.get_jit_cache = fake_get_jit_cache

    def fake_bwd(*args, **kwargs):
        del args, kwargs

    cast(Any, fake_bwd).compile_cache = {"stale": True}
    fake_interface = cast(Any, ModuleType("flash_attn.cute.interface"))
    fake_interface._flash_attn_bwd = fake_bwd

    fake_cute = cast(Any, ModuleType("flash_attn.cute"))
    fake_cute.block_sparse_utils = fake_bsu
    fake_cute.cache_utils = fake_cache_utils
    fake_cute.interface = fake_interface
    fake_flash = cast(Any, ModuleType("flash_attn"))
    fake_flash.cute = fake_cute

    monkeypatch.setitem(
        sys.modules, "art.megatron.flex_attn._sm90_block_sparse_pdl", fake_pdl_mod
    )
    monkeypatch.setitem(sys.modules, "flash_attn", fake_flash)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.block_sparse_utils", fake_bsu)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.cache_utils", fake_cache_utils)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", fake_interface)
    monkeypatch.setattr(patch, "_SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED", False)

    patch._apply_flash_sm90_block_sparse_pdl_patch()
    assert fake_bsu._load_q_do_block_sm90 is sentinel_fixed
    assert requested_cache_names == [patch._SM90_BLOCK_SPARSE_PDL_CACHE_NAME]
    assert cast(Any, fake_bwd).compile_cache is fresh_cache

    # Idempotent on repeated calls.
    patch._apply_flash_sm90_block_sparse_pdl_patch()
    assert requested_cache_names == [patch._SM90_BLOCK_SPARSE_PDL_CACHE_NAME]


def test_apply_flash_sm90_block_sparse_pdl_patch_skips_when_upstream_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    from art.megatron.flex_attn import flash_dlse_patch as patch

    def already_fixed_loader():
        # Upstream already contains griddepcontrol_wait
        return "griddepcontrol_wait"

    fake_bsu = cast(Any, ModuleType("flash_attn.cute.block_sparse_utils"))
    fake_bsu._load_q_do_block_sm90 = already_fixed_loader
    fake_bsu.produce_block_sparse_q_loads_bwd_sm90 = lambda: None

    original_cache = {"existing": True}

    def fake_bwd(*args, **kwargs):
        del args, kwargs

    cast(Any, fake_bwd).compile_cache = original_cache
    fake_interface = cast(Any, ModuleType("flash_attn.cute.interface"))
    fake_interface._flash_attn_bwd = fake_bwd
    fake_cute = cast(Any, ModuleType("flash_attn.cute"))
    fake_cute.block_sparse_utils = fake_bsu
    fake_cute.interface = fake_interface
    fake_flash = cast(Any, ModuleType("flash_attn"))
    fake_flash.cute = fake_cute

    monkeypatch.setitem(sys.modules, "flash_attn", fake_flash)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.block_sparse_utils", fake_bsu)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", fake_interface)
    monkeypatch.setattr(patch, "_SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED", False)

    patch._apply_flash_sm90_block_sparse_pdl_patch()
    assert fake_bsu._load_q_do_block_sm90 is already_fixed_loader
    assert cast(Any, fake_bwd).compile_cache is original_cache
