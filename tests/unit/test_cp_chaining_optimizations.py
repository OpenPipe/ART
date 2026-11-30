"""Unit tests for Wave 5 CP-chaining optimizations (syncs, leaf GDN, all-gather scan, dkv_reduce, BlockMask)."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from art.megatron.context_parallel import (  # noqa: E402
    block_mask as cp_block_mask,
)
from art.megatron.context_parallel import (
    comm as cp_comm,
)
from art.megatron.context_parallel import (
    executor as cp_exec,
)
from art.megatron.context_parallel.types import (  # noqa: E402
    AttnMaskKind,
    AttnSlice,
    DkvReducePlan,
    ExactMaskMetadata,
    FlexMaskSpec,
    TokenRange,
)
from art.megatron.gdn import fla_cp  # noqa: E402
from art.megatron.gdn import operator as gdn_op


def test_sanitize_nested_stage_input_grad_clones_without_host_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync_calls: list[int] = []

    class _FakeStream:
        def synchronize(self) -> None:
            sync_calls.append(1)

    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: _FakeStream(),
    )

    base = torch.arange(12, dtype=torch.float32)
    view = base.view(3, 4)
    assert view._base is base

    sanitized = cp_exec._sanitize_nested_stage_input_grad(view)
    assert sanitized is not None
    assert sanitized._base is None
    assert torch.equal(sanitized, view)
    base.zero_()
    assert not torch.equal(sanitized, view)
    assert sync_calls == []
    assert cp_exec._sanitize_nested_stage_input_grad(None) is None


def test_leaf_recurrent_cp_bucket_skips_output_final_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_calls: list[dict[str, Any]] = []

    def _fake_run_gdn_bucket(
        bucket: Any,
        projected_streams: Any,
        parent_states: Any,
        *,
        gdn: Any,
        group: Any = None,
        recurrent_cp: bool = False,
        output_final_state: bool = True,
        recompute_local_initial_cache: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del gdn, group, recompute_local_initial_cache
        captured_calls.append(
            {
                "recurrent_cp": recurrent_cp,
                "output_final_state": output_final_state,
                "parent_conv_req_grad": bool(parent_states[0].requires_grad),
                "parent_rec_req_grad": bool(parent_states[1].requires_grad),
            }
        )
        out = projected_streams[0][:, :4].reshape(1, -1, 2, 2)
        if output_final_state:
            return out, parent_states[0].clone(), parent_states[1].clone()
        return out, None, None

    monkeypatch.setattr(gdn_op, "run_gdn_bucket", _fake_run_gdn_bucket)
    monkeypatch.setattr(
        gdn_op,
        "_gather_bucket_streams",
        lambda qkv, beta, g, bucket: (
            qkv.reshape(-1, qkv.shape[-1]),
            beta.reshape(-1, beta.shape[-1]),
            g.reshape(-1, g.shape[-1]),
        ),
    )
    monkeypatch.setattr(
        gdn_op,
        "_scatter_bucket_recurrent_output",
        lambda output, bucket, seg_out: output,
    )

    gdn = SimpleNamespace(
        conv_dim_local_tp=4,
        conv_kernel_dim=3,
        num_v_heads_local_tp=2,
        key_head_dim=2,
        value_head_dim=2,
    )
    qkv = torch.randn(1, 8, 4, requires_grad=True)
    beta = torch.randn(1, 8, 2, requires_grad=True)
    rec_g = torch.randn(1, 8, 2, requires_grad=True)
    rec_out = torch.zeros(1, 8, 2, 2)
    cp_dep = qkv.sum() * 0.0  # requires_grad=True
    state_cache = gdn_op._TreeStateChunkCache(device=qkv.device)

    leaf_bucket = SimpleNamespace(
        segment_count=1,
        parent_indices=torch.tensor([-1]),
        parent_indices_cpu=torch.tensor([-1]),
        family_indices=torch.tensor([0]),
        family_indices_cpu=torch.tensor([0]),
        needs_final_state=False,
    )
    gdn_op._run_tree_bucket(
        gdn,
        qkv,
        beta,
        rec_g,
        rec_out,
        state_cache,
        cast(Any, leaf_bucket),
        state_reference=qkv,
        group=object(),
        cp_dependency=cp_dep,
        recurrent_cp=True,
    )
    assert captured_calls[-1] == {
        "recurrent_cp": True,
        "output_final_state": False,
        "parent_conv_req_grad": False,
        "parent_rec_req_grad": False,
    }

    internal_bucket = SimpleNamespace(
        segment_count=1,
        parent_indices=torch.tensor([-1]),
        parent_indices_cpu=torch.tensor([-1]),
        family_indices=torch.tensor([1]),
        family_indices_cpu=torch.tensor([1]),
        needs_final_state=True,
    )
    gdn_op._run_tree_bucket(
        gdn,
        qkv,
        beta,
        rec_g,
        rec_out,
        state_cache,
        cast(Any, internal_bucket),
        state_reference=qkv,
        group=object(),
        cp_dependency=cp_dep,
        recurrent_cp=True,
    )
    assert captured_calls[-1]["output_final_state"] is True


def _all_gather_summary_worker(rank: int, world_size: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        gen = torch.Generator().manual_seed(1234)
        all_summaries = [
            torch.randn(2, 4, 8, generator=gen, dtype=torch.float32) * 0.2
            for _ in range(world_size)
        ]
        for s in all_summaries:
            s[..., 4:] += torch.eye(4) * 0.8
        h0 = torch.randn(1, 2, 4, 4, generator=gen, dtype=torch.float32) * 0.3
        dht = torch.randn(1, 2, 4, 4, generator=gen, dtype=torch.float32) * 0.3

        local_summary = all_summaries[rank].clone()

        # Count collective calls during _compute_fwd_local_initial and _compute_bwd_local_dht_and_dh0
        ag_calls = 0
        a2a_calls = 0
        bcast_calls = 0
        orig_ag = dist.all_gather_into_tensor
        orig_a2a = dist.all_to_all_single
        orig_bcast = dist.broadcast

        def _count_ag(*a: Any, **kw: Any) -> Any:
            nonlocal ag_calls
            ag_calls += 1
            return orig_ag(*a, **kw)

        def _count_a2a(*a: Any, **kw: Any) -> Any:
            nonlocal a2a_calls
            a2a_calls += 1
            return orig_a2a(*a, **kw)

        def _count_bcast(*a: Any, **kw: Any) -> Any:
            nonlocal bcast_calls
            bcast_calls += 1
            return orig_bcast(*a, **kw)

        dist.all_gather_into_tensor = _count_ag  # type: ignore[assignment]
        dist.all_to_all_single = _count_a2a  # type: ignore[assignment]
        dist.broadcast = _count_bcast  # type: ignore[assignment]
        try:
            local_init = fla_cp._compute_fwd_local_initial(
                local_summary, h0, dist.group.WORLD
            )
            assert ag_calls == 1 and a2a_calls == 0 and bcast_calls == 0

            local_dht_none, dh0_none = fla_cp._compute_bwd_local_dht_and_dh0(
                local_summary,
                None,
                reference=h0,
                group=dist.group.WORLD,
                need_dh0=False,
            )
            assert ag_calls == 2 and a2a_calls == 0 and bcast_calls == 0
            assert dh0_none is None
            if rank == world_size - 1:
                assert local_dht_none is None
            else:
                assert local_dht_none is not None

            local_dht_full, dh0_full = fla_cp._compute_bwd_local_dht_and_dh0(
                local_summary,
                dht,
                reference=h0,
                group=dist.group.WORLD,
                need_dh0=True,
            )
            assert ag_calls == 3 and a2a_calls == 0 and bcast_calls == 0
            assert local_dht_full is not None and dh0_full is not None
        finally:
            dist.all_gather_into_tensor = orig_ag  # type: ignore[assignment]
            dist.all_to_all_single = orig_a2a  # type: ignore[assignment]
            dist.broadcast = orig_bcast  # type: ignore[assignment]

        # Exact mathematical reference for forward local_initial
        ref_state = h0[0].double()
        for peer in range(rank):
            he = all_summaries[peer][..., :4].double()
            tr = all_summaries[peer][..., 4:].double()
            ref_state = torch.matmul(tr, ref_state) + he
        torch.testing.assert_close(
            local_init[0], ref_state.float(), rtol=1e-5, atol=1e-5
        )

        # Exact mathematical reference for backward local_dht and dh0
        ref_b = dht[0].double()
        for peer in range(world_size - 1, rank, -1):
            he = all_summaries[peer][..., :4].double()
            tr = all_summaries[peer][..., 4:].double()
            ref_b = torch.matmul(tr, ref_b) + he
        torch.testing.assert_close(
            local_dht_full[0], ref_b.float(), rtol=1e-5, atol=1e-5
        )
        for peer in range(rank, -1, -1):
            he = all_summaries[peer][..., :4].double()
            tr = all_summaries[peer][..., 4:].double()
            ref_b = torch.matmul(tr, ref_b) + he
        torch.testing.assert_close(dh0_full[0], ref_b.float(), rtol=1e-5, atol=1e-5)

        # Check all ranks produce bitwise-identical dh0
        gathered_dh0 = [torch.empty_like(dh0_full) for _ in range(world_size)]
        dist.all_gather(gathered_dh0, dh0_full)
        for other in gathered_dh0:
            assert torch.equal(other, dh0_full)
    finally:
        dist.destroy_process_group()


def test_single_all_gather_summary_scan_matches_exact_affine_reference(
    tmp_path,
) -> None:
    mp.spawn(
        _all_gather_summary_worker,
        args=(4, f"file://{tmp_path / 'ag_scan'}"),
        nprocs=4,
        join=True,
    )


def test_dkv_reduce_direct_paths_and_kv_fetch_dedup_cpu() -> None:
    for ranges_by_peer in [
        ((), (TokenRange(0, 64),), (TokenRange(0, 64),), (TokenRange(0, 64),)),
        (
            (),
            (TokenRange(0, 32), TokenRange(64, 96)),
            (TokenRange(16, 48),),
            (TokenRange(32, 64),),
        ),
    ]:
        splits = tuple(sum(r.size() for r in pr) for pr in ranges_by_peer)
        plan = DkvReducePlan(
            send_splits=splits, recv_splits=splits, recv_ranges_by_peer=ranges_by_peer
        )
        packed = torch.randn(sum(splits) * 2, 2, 16, dtype=torch.float32)
        dk_fast = torch.randn(2, 128, 16, dtype=torch.float32)
        dv_fast = torch.randn(2, 128, 16, dtype=torch.float32)
        dk_ref = dk_fast.clone()
        dv_ref = dv_fast.clone()

        work = cp_comm.DkvReduceWork(
            packed_buffer=packed,
            handle=None,
            send_buffer=None,
            stream=None,
            plan=plan,
            dk_local=dk_fast,
            dv_local=dv_fast,
            input_layout="head_major",
        )
        work.wait_post_process()

        dk_r, dv_r = cp_comm._unpack_packed_tensor_per_peer(
            packed, splits, output_layout="head_major"
        )
        cur = 0
        for pr in ranges_by_peer:
            for r in pr:
                sz = r.size()
                dk_ref[:, r.start : r.end].add_(dk_r[:, cur : cur + sz])
                dv_ref[:, r.start : r.end].add_(dv_r[:, cur : cur + sz])
                cur += sz
        torch.testing.assert_close(dk_fast, dk_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dv_fast, dv_ref, rtol=1e-5, atol=1e-5)

    k = torch.randn(2, 128, 16, dtype=torch.float32)
    v = torch.randn(2, 128, 16, dtype=torch.float32)
    rbp = ((), (TokenRange(0, 64),), (TokenRange(0, 64),), (TokenRange(32, 96),))
    packed = cp_comm._pack_gathered_tensors_per_peer(
        left_tensor=k, right_tensor=v, ranges_by_peer=rbp, input_layout="head_major"
    )
    assert torch.equal(packed[0:64], k[:, 0:64].movedim(1, 0))
    assert torch.equal(packed[64:128], v[:, 0:64].movedim(1, 0))
    assert torch.equal(packed[128:192], k[:, 0:64].movedim(1, 0))
    assert torch.equal(packed[192:256], v[:, 0:64].movedim(1, 0))
    assert torch.equal(packed[256:320], k[:, 32:96].movedim(1, 0))
    assert torch.equal(packed[320:384], v[:, 32:96].movedim(1, 0))


def test_vectorized_group_aligned_k_map_matches_naive() -> None:
    def _naive(
        k_idx: list[int], g_ids: list[int], kb: int
    ) -> tuple[tuple[int, ...], int] | None:
        if kb <= 1 or len(k_idx) <= 1:
            return None
        dst_list: list[int] = []
        dst = 0
        prev: int | None = None
        for idx in k_idx:
            if idx < 0 or idx >= len(g_ids):
                return None
            g = g_ids[idx]
            if prev is not None and g != prev and (dst % kb) != 0:
                dst = ((dst + kb - 1) // kb) * kb
            dst_list.append(dst)
            dst += 1
            prev = g
        return None if dst == len(k_idx) else (tuple(dst_list), dst)

    cases = [
        ([0, 1, 2, 3, 4, 5], [0, 0, 1, 1, 1, 2], 4),
        ([0, 1, 2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 1, 1, 1, 1], 4),
        ([0, 1, 2, 3], [5, 5, 5, 5], 64),
        ([3, 2, 1, 0], [0, 0, 1, 1], 4),
        ([0, 1, -1, 2], [0, 0, 1, 1], 4),
        ([0, 1, 10], [0, 0, 1], 4),
    ]
    for k_idx, g_ids, kb in cases:
        assert cp_exec._compute_group_aligned_k_map(k_idx, g_ids, k_block=kb) == _naive(
            k_idx, g_ids, kb
        )


def test_block_mask_aligned_full_slice_fast_path_matches_general() -> None:
    group_ids = torch.ones(512, dtype=torch.int64)
    parent_ids = torch.ones(512, dtype=torch.int64)
    ctx = cp_block_mask.prepare_block_mask_context(
        group_ids=group_ids, parent_ids=parent_ids
    )
    q_idx = torch.arange(256, 512, dtype=torch.int64)
    k_idx = torch.arange(0, 256, dtype=torch.int64)
    spec = FlexMaskSpec(
        q_len=256,
        k_len=256,
        block_size=(128, 64),
        slices=(
            AttnSlice(
                q_range=TokenRange(0, 128),
                k_range=TokenRange(0, 128),
                mask_kind=AttnMaskKind.FULL,
                row_index=0,
                family_index=0,
            ),
            AttnSlice(
                q_range=TokenRange(128, 256),
                k_range=TokenRange(0, 256),
                mask_kind=AttnMaskKind.FULL,
                row_index=0,
                family_index=0,
            ),
        ),
        exact_mask=ExactMaskMetadata(
            q_token_indices=q_idx, k_token_indices=k_idx, cache_key="test-aligned"
        ),
    )
    mask = cp_block_mask.build_block_mask_from_context(
        spec, context=ctx, device=torch.device("cpu"), sliding_window=None
    )
    assert mask is not None
    # Row 0 (q 0..128): k blocks 0, 1 full (2 full blocks); Row 1 (q 128..256): k blocks 0..3 full (4 full blocks)
    assert mask.full_kv_num_blocks is not None
    assert mask.full_kv_num_blocks.view(-1).tolist() == [2, 4]
    assert mask.kv_num_blocks.view(-1).tolist() == [0, 0]
    assert np.all(mask.full_kv_indices.view(2, 4).numpy()[0, :2] == [0, 1])
    assert np.all(mask.full_kv_indices.view(2, 4).numpy()[1, :4] == [0, 1, 2, 3])
