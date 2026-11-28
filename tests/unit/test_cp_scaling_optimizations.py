"""Unit tests for CP/GDN scaling optimizations (SM90 pack_gqa, transition tiling, layout caching)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest


def test_should_disable_sm90_pack_gqa_decision_table() -> None:
    pytest.importorskip("torch")
    from art.megatron.flex_attn.flash_dlse_patch import _should_disable_sm90_pack_gqa

    # Qwen3.8-27B (SM90, head_dim=256, GQA=6, tile_m=128 -> 128 % 6 != 0): disable pack_gqa.
    assert _should_disable_sm90_pack_gqa(
        arch=90, head_dim=256, head_dim_v=256, qhead_per_kvhead=6, tile_m=128
    )
    # Other non-divisible wide-head GQA ratios (3, 5, 12) on SM90 also disable pack_gqa.
    assert _should_disable_sm90_pack_gqa(
        arch=90, head_dim=256, head_dim_v=256, qhead_per_kvhead=3, tile_m=128
    )
    assert _should_disable_sm90_pack_gqa(
        arch=90, head_dim=192, head_dim_v=192, qhead_per_kvhead=5, tile_m=128
    )
    # Qwen3.6-35B-A3B (GQA=8, 128 % 8 == 0) and GQA=4 keep pack_gqa enabled.
    assert not _should_disable_sm90_pack_gqa(
        arch=90, head_dim=256, head_dim_v=256, qhead_per_kvhead=8, tile_m=128
    )
    assert not _should_disable_sm90_pack_gqa(
        arch=90, head_dim=256, head_dim_v=256, qhead_per_kvhead=4, tile_m=128
    )
    # MHA (GQA=1) and standard head_dim<=128 keep default behavior.
    assert not _should_disable_sm90_pack_gqa(
        arch=90, head_dim=256, head_dim_v=256, qhead_per_kvhead=1, tile_m=128
    )
    assert not _should_disable_sm90_pack_gqa(
        arch=90, head_dim=128, head_dim_v=128, qhead_per_kvhead=6, tile_m=128
    )
    # Non-SM90 architectures keep default behavior.
    assert not _should_disable_sm90_pack_gqa(
        arch=100, head_dim=256, head_dim_v=256, qhead_per_kvhead=6, tile_m=128
    )
    assert not _should_disable_sm90_pack_gqa(
        arch=120, head_dim=256, head_dim_v=256, qhead_per_kvhead=6, tile_m=128
    )


def test_apply_flash_sm90_pack_gqa_patch_wraps_cute_interface(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from art.megatron.flex_attn import flash_dlse_patch as patch

    calls: list[dict[str, object]] = []

    def fake_fwd(q, k, v, *args, **kwargs):
        del q, k, v, args
        calls.append(dict(kwargs))
        return "ok"

    fake_fwd_any = cast(Any, fake_fwd)
    fake_fwd_any.compile_cache = {"sentinel": 1}
    fake_interface = cast(Any, ModuleType("flash_attn.cute.interface"))
    fake_interface._flash_attn_fwd = fake_fwd_any
    fake_interface._get_device_arch = lambda: 90
    fake_interface._resolve_causal_local_window = lambda c, wl, wr, mm: (
        c,
        False,
        wl,
        wr,
    )
    fake_interface._tile_size_fwd_sm90 = lambda hd, hdv, c, loc, bs: SimpleNamespace(
        m_block_size=128
    )
    fake_cute = cast(Any, ModuleType("flash_attn.cute"))
    fake_cute.interface = fake_interface
    fake_flash = cast(Any, ModuleType("flash_attn"))
    fake_flash.cute = fake_cute

    monkeypatch.setitem(sys.modules, "flash_attn", fake_flash)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", fake_interface)
    monkeypatch.setattr(patch, "_SM90_PACK_GQA_PATCH_APPLIED", False)

    patch._apply_flash_sm90_pack_gqa_patch()
    wrapped = fake_interface._flash_attn_fwd
    assert wrapped.compile_cache == {"sentinel": 1}

    # GQA=6, D=256 -> pack_gqa forced False when unset
    q24 = torch.empty((1, 256, 24, 256))
    k4 = torch.empty((1, 256, 4, 256))
    wrapped(q24, k4, k4, block_sparse_tensors=object())
    assert calls[-1]["pack_gqa"] is False

    # Explicit caller pack_gqa=True is respected
    wrapped(q24, k4, k4, pack_gqa=True, block_sparse_tensors=object())
    assert calls[-1]["pack_gqa"] is True

    # GQA=8, D=256 -> pack_gqa left unset
    q16 = torch.empty((1, 256, 16, 256))
    k2 = torch.empty((1, 256, 2, 256))
    wrapped(q16, k2, k2, block_sparse_tensors=object())
    assert "pack_gqa" not in calls[-1]


def test_transition_tile_stages_and_split_selection() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("fla.ops.utils.op")
    from art.megatron.gdn.fla_cp_kernels import (
        _select_transition_num_splits,
        _select_transition_tile_and_stages,
    )

    # Hopper/Blackwell 232 KiB SMEM gets BT=64, BC=32, num_stages=2 for all widths.
    for bk in (16, 64, 128, 256):
        assert _select_transition_tile_and_stages(
            key_block=bk, major=9, shared_limit=232_448
        ) == (64, 32, 2)
    # SM120 101 KiB SMEM uses num_stages=2 up to BK=64, falls back cleanly at BK=128/256.
    assert _select_transition_tile_and_stages(
        key_block=64, major=12, shared_limit=101_376
    ) == (64, 32, 2)
    assert _select_transition_tile_and_stages(
        key_block=128, major=12, shared_limit=101_376
    ) == (64, 32, 1)
    assert _select_transition_tile_and_stages(
        key_block=256, major=12, shared_limit=101_376
    ) == (16, 16, 1)

    # Split selection stays 1 on short shards and uses 8 on 32K/65K CP shards.
    assert (
        _select_transition_num_splits(tokens=64, heads=48, key_dim=128, sequences=1)
        == 1
    )
    assert (
        _select_transition_num_splits(tokens=4096, heads=48, key_dim=128, sequences=1)
        == 1
    )
    assert (
        _select_transition_num_splits(tokens=32768, heads=48, key_dim=128, sequences=1)
        == 8
    )
    assert (
        _select_transition_num_splits(tokens=65536, heads=24, key_dim=128, sequences=1)
        == 8
    )
    # Respects 64 MiB temporary buffer cap on large multi-sequence batches.
    assert (
        _select_transition_num_splits(tokens=65536, heads=48, key_dim=128, sequences=8)
        == 1
    )


def test_gdn_layout_contiguous_slices_and_exec_plan_cache() -> None:
    torch = pytest.importorskip("torch")
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.gdn.layout import (
        _contiguous_positions_slice,
        _get_rank_exchange_exec_plan,
        _pack_rank_cross_send_tensor,
        _reverse_exchange_plan,
        _unpack_rank_cross_recv_tensor_into,
        build_local_rank_cp_exchange_plan_from_dest_ranges,
        move_cp_exchange_plan_to_device,
    )

    assert _contiguous_positions_slice(()) == (0, 0)
    assert _contiguous_positions_slice((5,)) == (5, 6)
    assert _contiguous_positions_slice((4, 5, 6, 7)) == (4, 8)
    assert _contiguous_positions_slice((4, 5, 7, 8)) is None
    assert _contiguous_positions_slice(None) is None

    # Folded attention -> contiguous GDN on CP=4 produces contiguous peer slices.
    src_layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 16, 0), (112, 128, 16)),
            ((16, 32, 0), (96, 112, 16)),
            ((32, 48, 0), (80, 96, 16)),
            ((48, 80, 0),),
        ),
        token_counts_by_rank=(32, 32, 32, 32),
    )
    dest_ranges = (
        ((0, 32, 0),),
        ((32, 64, 0),),
        ((64, 96, 0),),
        ((96, 128, 0),),
    )
    plan = build_local_rank_cp_exchange_plan_from_dest_ranges(
        source_layout=src_layout,
        dest_ranges_by_rank=dest_ranges,
        device="cpu",
        local_rank=0,
        cross_rank_token_count=96,
    )
    rev = _reverse_exchange_plan(plan)
    assert all(
        t.source_slice is not None and t.dest_slice is not None for t in plan.transfers
    )
    assert all(
        t.source_slice is not None and t.dest_slice is not None for t in rev.transfers
    )

    # Cached exec plan returns exact same object on repeat calls and does not leak across move.
    ep1 = _get_rank_exchange_exec_plan(plan, 0)
    ep2 = _get_rank_exchange_exec_plan(plan, 0)
    assert ep1 is ep2
    assert ep1.accumulate is False
    assert ep1.zero_init is False
    assert ep1.cross_send_splits == (0, 0, 0, 16)
    assert ep1.cross_recv_splits == (0, 16, 0, 0)

    moved = move_cp_exchange_plan_to_device(plan, "cpu")
    assert moved is not None
    assert moved._rank_exec_cache == {}

    # Pack & unpack fast slice paths match expected rows exactly.
    local = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)
    packed = _pack_rank_cross_send_tensor(local, plan, source_rank=0, exec_plan=ep1)
    torch.testing.assert_close(packed, local[16:32])
    out = torch.zeros((32, 4), dtype=torch.float32)
    recv = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4) + 1000.0
    _unpack_rank_cross_recv_tensor_into(
        out, recv, plan, dest_rank=0, accumulate=False, exec_plan=ep1
    )
    torch.testing.assert_close(out[16:32], recv)
    torch.testing.assert_close(out[:16], torch.zeros((16, 4)))


def test_hidden_layout_exchange_context_caches_sp_plans(monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from art.megatron.context_parallel.layout_index import TokenLayoutIndex
    from art.megatron.gdn import layout as gdn_layout
    from art.megatron.gdn import operator as gdn_op
    from art.megatron.gdn.layout import (
        _reverse_exchange_plan,
        build_local_rank_cp_exchange_plan_from_dest_ranges,
    )

    src_layout = TokenLayoutIndex(
        ownership_ranges_by_rank=(
            ((0, 8, 0), (24, 32, 8)),
            ((8, 24, 0),),
        ),
        token_counts_by_rank=(16, 16),
    )
    dest_ranges = (((0, 16, 0),), ((16, 32, 0),))
    a2g = build_local_rank_cp_exchange_plan_from_dest_ranges(
        source_layout=src_layout,
        dest_ranges_by_rank=dest_ranges,
        device="cpu",
        local_rank=0,
        cross_rank_token_count=16,
    )
    g2a = _reverse_exchange_plan(a2g)

    plan = cast(Any, SimpleNamespace(cp_rank=0, cp_size=2))
    fake_proj = SimpleNamespace(sequence_parallel=True, tp_size=2, tp_rank=0)
    fake_gdn = SimpleNamespace(out_proj=fake_proj, in_proj=fake_proj)

    monkeypatch.setattr(gdn_op, "_default_tp_cp_group", lambda cp, tp: "tp_cp_grp")
    monkeypatch.setattr(gdn_op, "_group_rank", lambda grp: 0)
    monkeypatch.setattr(gdn_op, "_tp_world_size", lambda proj: 2)
    monkeypatch.setattr(gdn_op, "_tp_rank", lambda proj: 0)

    orig_shard = gdn_layout.shard_cp_exchange_plan_for_sequence_parallel
    call_count = 0

    def counting_shard(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_shard(*args, **kwargs)

    monkeypatch.setattr(
        gdn_layout, "shard_cp_exchange_plan_for_sequence_parallel", counting_shard
    )

    ctx1 = gdn_op._hidden_layout_exchange_context(
        plan,
        gdn=fake_gdn,
        group="cp_grp",
        forward_plan=a2g,
        backward_plan=g2a,
    )
    ctx2 = gdn_op._hidden_layout_exchange_context(
        plan,
        gdn=fake_gdn,
        group="cp_grp",
        forward_plan=a2g,
        backward_plan=g2a,
    )
    assert call_count == 2
    assert ctx1[0] is ctx2[0]
    assert ctx1[1] is ctx2[1]
    assert ctx1[2] == ctx2[2] == 0
