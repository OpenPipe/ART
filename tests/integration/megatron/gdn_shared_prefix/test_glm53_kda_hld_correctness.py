"""Real CUDA / multi-GPU correctness and speedup tests for GLM-5.3 KDA HLD."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")
pytest.importorskip("fla")

from megatron.core import parallel_state as ps  # noqa: E402
from megatron.core.extensions.transformer_engine_spec_provider import (  # noqa: E402
    TESpecProvider,
)
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from torch.distributed import destroy_process_group, init_process_group  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from art.megatron.context_parallel.layout_index import TokenLayoutIndex  # noqa: E402
from art.megatron.gdn.gdn_prefix_tree import (  # noqa: E402
    GdnPlannerConfig,
    build_gdn_global_execution_decision,
    materialize_gdn_rank_execution_plan,
    parse_gdn_prefix_tree_segments,
)
from art.megatron.glm53.kda_cp import (  # noqa: E402
    Glm53KdaSelfAttention,
    chunk_kda_native_cp_with_snapshots,
    glm53_kda_submodules,
)
from art.megatron.prefix_tree import parse_prefix_tree  # noqa: E402

from .distributed_grad import all_reduce_parameter_grads_coalesced  # noqa: E402
from .distributed_init import file_init_method  # noqa: E402
from .metrics import (  # noqa: E402
    REAL_GDN_GRAD_MEAN_ABS_PCT_THRESHOLD,
    REAL_GDN_OUTPUT_MEAN_ABS_PCT_THRESHOLD,
    mean_abs_pct,
)


def _skip_without_gpus(required: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < required:
        pytest.skip(f"Requires >= {required} CUDA GPUs")


def _comb_groups_and_parents(
    depth: int,
    root_len: int,
    step_len: int,
    leaf_len: int,
    *,
    terminal_extras: tuple[int, int] = (0, 17),
) -> tuple[torch.Tensor, torch.Tensor]:
    groups: list[int] = []
    parents: list[int] = []
    next_gid = 1
    root_gid = next_gid
    next_gid += 1
    groups.extend([root_gid] * root_len)
    parents.extend([root_gid] * root_len)
    spine_gid = root_gid
    for _ in range(1, depth - 1):
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * leaf_len)
        parents.extend([spine_gid] * leaf_len)
        next_spine = next_gid
        next_gid += 1
        groups.extend([next_spine] * step_len)
        parents.extend([spine_gid] * step_len)
        spine_gid = next_spine
    for extra in terminal_extras:
        leaf_gid = next_gid
        next_gid += 1
        groups.extend([leaf_gid] * (leaf_len + extra))
        parents.extend([spine_gid] * (leaf_len + extra))
    return (
        torch.tensor([groups], dtype=torch.long),
        torch.tensor([parents], dtype=torch.long),
    )


def _uniform_attention_layout(total_tokens: int, cp_size: int) -> TokenLayoutIndex:
    ranges = []
    for rank in range(cp_size):
        start = (total_tokens * rank) // cp_size
        end = (total_tokens * (rank + 1)) // cp_size
        ranges.append(((start, end, 0),) if end > start else ())
    return TokenLayoutIndex(
        ownership_ranges_by_rank=tuple(ranges),
        token_counts_by_rank=tuple(
            sum(end - start for start, end, _ in rank_ranges) for rank_ranges in ranges
        ),
    )


def _make_kda_layer(
    *,
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    device: torch.device,
    seed: int = 1234,
) -> Glm53KdaSelfAttention:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = TransformerConfig(
        num_layers=1,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
    )
    setattr(cfg, "glm53_linear_num_heads", num_heads)
    setattr(cfg, "glm53_linear_head_dim", head_dim)
    setattr(cfg, "glm53_linear_conv_kernel_size", 4)
    setattr(cfg, "glm53_linear_gate_lower_bound", -5.0)
    layer = Glm53KdaSelfAttention(
        cfg,
        glm53_kda_submodules(TESpecProvider()),
        layer_number=1,
    )
    # Initialize conv weights and gate params to realistic non-trivial values
    with torch.no_grad():
        for conv in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d):
            conv.weight.normal_(0.0, 0.25)
        layer.A_log.uniform_(-1.5, -0.3)
        layer.dt_bias.uniform_(-0.5, 0.5)
    layer = layer.to(device=device, dtype=torch.bfloat16)
    # Keep A_log and dt_bias in FP32 matching GLM-5.3 mixed precision contract
    with torch.no_grad():
        layer.A_log.data = layer.A_log.data.float()
        layer.dt_bias.data = layer.dt_bias.data.float()
    return layer


def _flattened_kda_reference(
    layer: Glm53KdaSelfAttention,
    hidden_states: torch.Tensor,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    output_grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Run each root-to-leaf path independently through plain causal KDA."""
    parsed = parse_prefix_tree(
        group_ids=group_ids.cpu(),
        parent_ids=parent_ids.cpu(),
    )[0]
    seg_by_gid = {seg.group_id: seg for seg in parsed.segments}
    has_child = {seg.parent_id for seg in parsed.segments if seg.ancestors}
    leaves = [seg for seg in parsed.segments if seg.group_id not in has_child]

    seq_len = int(hidden_states.shape[0])
    ref_out = torch.zeros_like(hidden_states)
    hidden_ref = hidden_states.detach().clone().requires_grad_(True)
    layer.zero_grad(set_to_none=True)

    # Accumulate gradients using only each token's owning segment (each packed
    # token receives its output_grad once, matching packed tree backward).
    written = [False] * seq_len
    total_loss = hidden_ref.new_zeros((), dtype=torch.float32)
    for leaf in leaves:
        chain_gids = (*leaf.ancestors, leaf.group_id)
        positions: list[int] = []
        mask_vals: list[float] = []
        for gid in chain_gids:
            seg = seg_by_gid[gid]
            for pos in range(seg.start, seg.end):
                positions.append(pos)
                if not written[pos]:
                    mask_vals.append(1.0)
                    written[pos] = True
                else:
                    mask_vals.append(0.0)
        pos_t = torch.tensor(positions, dtype=torch.long, device=hidden_ref.device)
        mask_t = torch.tensor(
            mask_vals, dtype=hidden_ref.dtype, device=hidden_ref.device
        ).view(-1, 1, 1)
        path_x = hidden_ref.index_select(0, pos_t)
        path_out, _ = layer(path_x, attention_mask=None, attention_bias=None)
        ref_out[pos_t] = torch.where(mask_t > 0.5, path_out.detach(), ref_out[pos_t])
        path_go = output_grad.index_select(0, pos_t) * mask_t
        total_loss = total_loss + (path_out.float() * path_go.float()).sum()

    assert all(written)
    total_loss.backward()
    assert hidden_ref.grad is not None
    param_grads = {
        name: param.grad.detach().float().clone()
        for name, param in layer.named_parameters()
        if param.grad is not None
    }
    return ref_out.detach(), hidden_ref.grad.detach(), param_grads


def _assert_kda_parity(
    *,
    tag: str,
    actual_out: torch.Tensor,
    ref_out: torch.Tensor,
    actual_x_grad: torch.Tensor,
    ref_x_grad: torch.Tensor,
    actual_param_grads: dict[str, torch.Tensor],
    ref_param_grads: dict[str, torch.Tensor],
    out_tol_pct: float = REAL_GDN_OUTPUT_MEAN_ABS_PCT_THRESHOLD,
    grad_tol_pct: float = REAL_GDN_GRAD_MEAN_ABS_PCT_THRESHOLD,
) -> None:
    out_pct = mean_abs_pct(ref_out.float(), actual_out.float())
    x_grad_pct = mean_abs_pct(ref_x_grad.float(), actual_x_grad.float())
    worst_param = ""
    worst_param_pct = 0.0
    assert set(actual_param_grads.keys()) == set(ref_param_grads.keys())
    for name in sorted(ref_param_grads):
        pct = mean_abs_pct(ref_param_grads[name], actual_param_grads[name])
        if pct > worst_param_pct:
            worst_param = name
            worst_param_pct = pct
    print(
        f"[{tag}] out={out_pct:.4f}% x_grad={x_grad_pct:.4f}% "
        f"worst_param({worst_param})={worst_param_pct:.4f}%",
        flush=True,
    )
    assert out_pct <= out_tol_pct, (
        f"{tag}: output mean_abs_pct={out_pct:.4f}% > {out_tol_pct}%"
    )
    assert x_grad_pct <= grad_tol_pct, (
        f"{tag}: hidden_states.grad mean_abs_pct={x_grad_pct:.4f}% > {grad_tol_pct}%"
    )
    assert worst_param_pct <= grad_tol_pct, (
        f"{tag}: param {worst_param} grad mean_abs_pct={worst_param_pct:.4f}% > {grad_tol_pct}%"
    )


def _single_rank_kda_parity_worker(
    rank: int,
    init_method: str,
    output_dir: str,
) -> None:
    torch.cuda.set_device(rank)
    init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=1,
    )
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
        )
        device = torch.device("cuda", rank)
        cases = (
            ("aligned_d16_k128", 16, 128, 128, 64, 256, 8, 128),
            ("unaligned_d8_k128", 8, 73, 53, 41, 256, 8, 128),
        )
        for idx, (
            name,
            depth,
            root_len,
            step_len,
            leaf_len,
            hidden_size,
            num_heads,
            head_dim,
        ) in enumerate(cases):
            group_ids, parent_ids = _comb_groups_and_parents(
                depth, root_len, step_len, leaf_len
            )
            spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
            dec = build_gdn_global_execution_decision(spec, cp_size=1)
            assert dec.hld_plan is not None, f"{name} must select HLD"
            assert dec.depth_count == 2, f"{name} comb must collapse to 2 epochs"
            plan = materialize_gdn_rank_execution_plan(
                spec, dec, device=device, cp_rank=0
            )
            layer = _make_kda_layer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                head_dim=head_dim,
                device=device,
                seed=7000 + idx,
            )
            seq_len = int(group_ids.shape[1])
            gen = torch.Generator(device=device).manual_seed(8000 + idx)
            hidden_base = (
                torch.randn(
                    seq_len,
                    1,
                    hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 0.5
            )
            output_grad = torch.randn(
                seq_len,
                1,
                hidden_size,
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
            )

            ref_out, ref_x_grad, ref_p_grads = _flattened_kda_reference(
                layer, hidden_base, group_ids, parent_ids, output_grad
            )

            layer.zero_grad(set_to_none=True)
            x_hld = hidden_base.detach().clone().requires_grad_(True)
            bias = SimpleNamespace(gdn_execution_plan=plan)
            hld_out, _ = layer(x_hld, attention_mask=None, attention_bias=bias)
            (hld_out.float() * output_grad.float()).sum().backward()
            assert x_hld.grad is not None
            hld_p_grads = {
                pname: param.grad.detach().float().clone()
                for pname, param in layer.named_parameters()
                if param.grad is not None
            }
            _assert_kda_parity(
                tag=f"cp1_{name}",
                actual_out=hld_out.detach(),
                ref_out=ref_out,
                actual_x_grad=x_hld.grad.detach(),
                ref_x_grad=ref_x_grad,
                actual_param_grads=hld_p_grads,
                ref_param_grads=ref_p_grads,
            )

        Path(output_dir, "cp1_parity.ok").write_text("ok\n")
    finally:
        if getattr(ps, "model_parallel_is_initialized", lambda: False)():
            ps.destroy_model_parallel()
        destroy_process_group()


def test_glm53_kda_hld_cp1_matches_flattened_oracle(tmp_path: Path) -> None:
    _skip_without_gpus(1)
    init_method = file_init_method(tmp_path, "glm53_kda_hld_cp1")
    mp.spawn(
        _single_rank_kda_parity_worker,
        args=(init_method, str(tmp_path)),
        nprocs=1,
        join=True,
    )
    assert (tmp_path / "cp1_parity.ok").read_text() == "ok\n"


def _cp2_kda_causality_worker(rank: int, init_method: str) -> None:
    torch.cuda.set_device(rank)
    init_process_group(backend="nccl", init_method=init_method, rank=rank, world_size=2)
    try:
        device = torch.device("cuda", rank)
        torch.manual_seed(1799)
        h0 = torch.randn(1, 4, 128, 128, device=device) * 0.01
        torch.manual_seed(1800 + rank)
        lengths = (64, 80)
        shape = (1, lengths[rank], 4, 128)
        q, k, v, gate = (
            torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(4)
        )
        beta = torch.rand(shape[:-1], device=device)
        # Capture state at the rank boundary (64) and inside the second shard
        # (128). Change only the midpoint gate at global position 136.
        slots = torch.tensor(
            [-1, 0] if rank else [-1], device=device, dtype=torch.int32
        )
        final = torch.tensor([-1] if rank else [0], device=device, dtype=torch.int32)
        changed = gate.clone()
        if rank == 1:
            changed[:, 72] += 3

        def run(g: Any) -> tuple[Any, Any, tuple[Any, ...]]:
            inputs = (q, k, v, g, beta)
            for x in inputs:
                x.requires_grad_()
            out, _, snapshots = chunk_kda_native_cp_with_snapshots(
                q,
                k,
                v,
                g_raw=g,
                beta=beta,
                A_log=torch.zeros(4, device=device),
                dt_bias=torch.full((4 * 128,), -3.5, device=device),
                initial_state=h0,
                group=torch.distributed.group.WORLD,
                lengths_by_rank_cpu=torch.tensor([[lengths[0]], [lengths[1]]]),
                output_final_state=False,
                snapshot_slot_by_chunk=slots,
                final_snapshot_slot_by_seq=final,
                num_snapshots=1,
            )
            # Rank 0 has no local loss. A nonzero dV there must come through
            # the distributed reverse scan from rank 1's prefix.
            loss = out[:, : 72 if rank else 0].float().sum()
            if rank == 1:
                loss = loss + snapshots.square().sum()
            grads = torch.autograd.grad(loss, inputs)
            return out.detach(), snapshots.detach(), grads

        before, state, grads = run(gate)
        after, new_state, new_grads = run(changed)
        assert torch.isfinite(state).all() and state.abs().max() > 0
        torch.testing.assert_close(state, new_state, rtol=0, atol=0)
        prefix = 72 if rank else lengths[0]
        torch.testing.assert_close(
            before[:, :prefix], after[:, :prefix], rtol=0, atol=0
        )
        assert grads[2].abs().max() > 0
        if rank == 1:
            assert not torch.equal(before[:, 72], after[:, 72])
        for grad, new_grad in zip(grads, new_grads, strict=True):
            assert torch.isfinite(grad).all()
            torch.testing.assert_close(grad, new_grad, rtol=0, atol=0)
            if rank == 1:
                assert torch.count_nonzero(grad[:, prefix:]) == 0
    finally:
        destroy_process_group()


def test_glm53_kda_cp2_future_gate_is_causal(tmp_path: Path) -> None:
    """Check causality independently of a flattened run using the same FLA kernel."""
    _skip_without_gpus(2)
    mp.spawn(
        _cp2_kda_causality_worker,
        args=(file_init_method(tmp_path, "glm53_kda_cp2_causality"),),
        nprocs=2,
        join=True,
    )


def _cp2_kda_hld_worker(
    rank: int,
    cp_size: int,
    init_method: str,
    output_dir: str,
) -> None:
    torch.cuda.set_device(rank)
    init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=cp_size,
    )
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
            expert_model_parallel_size=1,
        )
        device = torch.device("cuda", rank)
        hidden_size, num_heads, head_dim = 256, 8, 128
        # D=16 comb with 64-token aligned 8K spine so CP=2 chains the spine and
        # triggers both interior and exact rank-boundary (`final_snapshot_slot_by_seq`) snapshots.
        group_ids, parent_ids = _comb_groups_and_parents(
            depth=16,
            root_len=512,
            step_len=512,
            leaf_len=512,
            terminal_extras=(0, 0),
        )
        spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
        seq_len = int(group_ids.shape[1])
        layout = _uniform_attention_layout(seq_len, cp_size)
        # Use GLM-5.3's production KDA planner shape so CP=2 chains the spine.
        planner_cfg = GdnPlannerConfig.from_model_shape(
            hidden_size=4096,
            tensor_model_parallel_size=1,
            linear_num_key_heads=64,
            linear_num_value_heads=64,
            linear_key_head_dim=head_dim,
            linear_value_head_dim=head_dim,
        )
        dec = build_gdn_global_execution_decision(
            spec,
            cp_size=cp_size,
            attention_token_layout_index=layout,
            planner_config=planner_cfg,
        )
        assert dec.hld_plan is not None
        assert dec.depth_count == 2
        assert any(dec.chained_nodes), "D=16 comb spine should chain across CP ranks"
        plan = materialize_gdn_rank_execution_plan(
            spec, dec, device=device, cp_rank=rank, planner_config=planner_cfg
        )
        chain_bucket = plan.tree_chain_buckets_by_depth[0][0]
        assert chain_bucket.snapshot_plan is not None
        assert chain_bucket.snapshot_plan.active_on_any_rank
        if rank == 0:
            assert chain_bucket.snapshot_plan.final_snapshot_slot_by_seq is not None, (
                "rank 0 should exercise exact rank-boundary snapshot slot"
            )

        layer = _make_kda_layer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            device=device,
            seed=9100,
        )
        gen = torch.Generator(device="cpu").manual_seed(9200)
        hidden_full = (
            torch.randn(seq_len, 1, hidden_size, dtype=torch.bfloat16, generator=gen)
            * 0.5
        ).to(device)
        output_grad_full = torch.randn(
            seq_len, 1, hidden_size, dtype=torch.bfloat16, generator=gen
        ).to(device)

        # Compute single-rank flattened oracle on rank 0 (same weights & inputs)
        ref_out, ref_x_grad, ref_p_grads = _flattened_kda_reference(
            layer, hidden_full, group_ids, parent_ids, output_grad_full
        )

        # Run CP-sharded HLD pass
        layer.zero_grad(set_to_none=True)
        local_ranges = layout.ownership_ranges_by_rank[rank]
        local_idx = torch.tensor(
            [pos for start, end, _ in local_ranges for pos in range(start, end)],
            dtype=torch.long,
            device=device,
        )
        local_x = (
            hidden_full.index_select(0, local_idx).detach().clone().requires_grad_(True)
        )
        local_go = output_grad_full.index_select(0, local_idx)
        bias = SimpleNamespace(gdn_execution_plan=plan)
        local_out, _ = layer(local_x, attention_mask=None, attention_bias=bias)
        (local_out.float() * local_go.float()).sum().backward()

        assert local_x.grad is not None
        all_reduce_parameter_grads_coalesced(
            layer, group=ps.get_context_parallel_group()
        )
        cp_p_grads = {
            pname: param.grad.detach().float().clone()
            for pname, param in layer.named_parameters()
            if param.grad is not None
        }
        _assert_kda_parity(
            tag=f"cp{cp_size}_rank{rank}",
            actual_out=local_out.detach(),
            ref_out=ref_out.index_select(0, local_idx),
            actual_x_grad=local_x.grad.detach(),
            ref_x_grad=ref_x_grad.index_select(0, local_idx),
            actual_param_grads=cp_p_grads,
            ref_param_grads=ref_p_grads,
        )
        Path(output_dir, f"cp{cp_size}_rank_{rank}.ok").write_text("ok\n")
    finally:
        if getattr(ps, "model_parallel_is_initialized", lambda: False)():
            ps.destroy_model_parallel()
        destroy_process_group()


def test_glm53_kda_hld_cp2_chained_comb_matches_flattened_oracle(
    tmp_path: Path,
) -> None:
    cp_size = 2
    _skip_without_gpus(cp_size)
    init_method = file_init_method(tmp_path, "glm53_kda_hld_cp2")
    mp.spawn(
        _cp2_kda_hld_worker,
        args=(cp_size, init_method, str(tmp_path)),
        nprocs=cp_size,
        join=True,
    )
    for rank in range(cp_size):
        assert (tmp_path / f"cp{cp_size}_rank_{rank}.ok").read_text() == "ok\n"


def _cp2_kda_hld_recompute_worker(
    rank: int,
    cp_size: int,
    init_method: str,
    output_dir: str,
) -> None:
    from megatron.core import tensor_parallel

    from art.megatron.gdn.operator import _gdn_runtime_state
    from art.megatron.glm53 import kda_cp

    torch.cuda.set_device(rank)
    init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=cp_size,
    )
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
            expert_model_parallel_size=1,
        )
        device = torch.device("cuda", rank)
        hidden_size, num_heads, head_dim = 256, 8, 128

        group_ids, parent_ids = _comb_groups_and_parents(
            depth=16,
            root_len=512,
            step_len=512,
            leaf_len=512,
            terminal_extras=(0, 0),
        )
        spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
        seq_len = int(group_ids.shape[1])
        layout = _uniform_attention_layout(seq_len, cp_size)
        planner_cfg = GdnPlannerConfig.from_model_shape(
            hidden_size=4096,
            tensor_model_parallel_size=1,
            linear_num_key_heads=64,
            linear_num_value_heads=64,
            linear_key_head_dim=head_dim,
            linear_value_head_dim=head_dim,
        )
        dec = build_gdn_global_execution_decision(
            spec,
            cp_size=cp_size,
            attention_token_layout_index=layout,
            planner_config=planner_cfg,
        )
        assert dec.hld_plan is not None and any(dec.chained_nodes)
        plan = materialize_gdn_rank_execution_plan(
            spec, dec, device=device, cp_rank=rank, planner_config=planner_cfg
        )

        layer = _make_kda_layer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            device=device,
            seed=9100,
        )
        gen = torch.Generator(device="cpu").manual_seed(9200)
        hidden_full = (
            torch.randn(seq_len, 1, hidden_size, dtype=torch.bfloat16, generator=gen)
            * 0.5
        ).to(device)
        output_grad_full = torch.randn(
            seq_len, 1, hidden_size, dtype=torch.bfloat16, generator=gen
        ).to(device)

        ref_out, ref_x_grad, ref_p_grads = _flattened_kda_reference(
            layer, hidden_full, group_ids, parent_ids, output_grad_full
        )

        layer.zero_grad(set_to_none=True)
        local_ranges = layout.ownership_ranges_by_rank[rank]
        local_idx = torch.tensor(
            [pos for start, end, _ in local_ranges for pos in range(start, end)],
            dtype=torch.long,
            device=device,
        )
        local_x = (
            hidden_full.index_select(0, local_idx).detach().clone().requires_grad_(True)
        )
        local_go = output_grad_full.index_select(0, local_idx)
        bias = SimpleNamespace(gdn_execution_plan=plan)

        summary_calls = 0
        orig_fwd_summary = kda_cp._kda_fwd_summary

        def _counting_fwd_summary(*args: Any, **kwargs: Any) -> Any:
            nonlocal summary_calls
            summary_calls += 1
            return orig_fwd_summary(*args, **kwargs)

        def _ckpt_forward(x_in: torch.Tensor) -> torch.Tensor:
            out, _ = layer(x_in, attention_mask=None, attention_bias=bias)
            return out

        with patch.object(kda_cp, "_kda_fwd_summary", _counting_fwd_summary):
            local_out = tensor_parallel.checkpoint(_ckpt_forward, False, local_x)
            assert summary_calls == 1, (
                f"rank {rank}: expected 1 _kda_fwd_summary call in forward, got {summary_calls}"
            )
            assert len(_gdn_runtime_state(bias).recompute_local_initial) == 1, (
                f"rank {rank}: expected cached local_initial after checkpointed forward"
            )
            (local_out.float() * local_go.float()).sum().backward()
            assert summary_calls == 1, (
                f"rank {rank}: recompute should reuse cached local_initial and skip "
                f"_kda_fwd_summary (got {summary_calls} calls)"
            )
            assert not _gdn_runtime_state(bias).recompute_local_initial, (
                f"rank {rank}: recompute_local_initial cache should be empty after backward"
            )

        assert local_x.grad is not None
        all_reduce_parameter_grads_coalesced(
            layer, group=ps.get_context_parallel_group()
        )
        cp_p_grads = {
            pname: param.grad.detach().float().clone()
            for pname, param in layer.named_parameters()
            if param.grad is not None
        }
        _assert_kda_parity(
            tag=f"cp{cp_size}_recompute_rank{rank}",
            actual_out=local_out.detach(),
            ref_out=ref_out.index_select(0, local_idx),
            actual_x_grad=local_x.grad.detach(),
            ref_x_grad=ref_x_grad.index_select(0, local_idx),
            actual_param_grads=cp_p_grads,
            ref_param_grads=ref_p_grads,
        )
        Path(output_dir, f"cp{cp_size}_recompute_rank_{rank}.ok").write_text("ok\n")
    finally:
        if getattr(ps, "model_parallel_is_initialized", lambda: False)():
            ps.destroy_model_parallel()
        destroy_process_group()


def test_glm53_kda_hld_cp2_recompute_caches_local_initial_and_matches_oracle(
    tmp_path: Path,
) -> None:
    cp_size = 2
    _skip_without_gpus(cp_size)
    init_method = file_init_method(tmp_path, "glm53_kda_hld_cp2_recompute")
    mp.spawn(
        _cp2_kda_hld_recompute_worker,
        args=(cp_size, init_method, str(tmp_path)),
        nprocs=cp_size,
        join=True,
    )
    for rank in range(cp_size):
        assert (
            tmp_path / f"cp{cp_size}_recompute_rank_{rank}.ok"
        ).read_text() == "ok\n"


def _kda_hld_speedup_worker(
    rank: int,
    init_method: str,
    output_dir: str,
) -> None:
    torch.cuda.set_device(rank)
    init_process_group(
        backend="nccl",
        init_method=init_method,
        rank=rank,
        world_size=1,
    )
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
        )
        device = torch.device("cuda", rank)
        hidden_size, num_heads, head_dim = 256, 8, 128
        # D=32 comb (~16K physical tokens): HLD collapses 32 serial epochs -> 2 epochs
        group_ids, parent_ids = _comb_groups_and_parents(
            depth=32, root_len=256, step_len=256, leaf_len=256
        )
        spec = parse_gdn_prefix_tree_segments(group_ids, parent_ids)
        hld_dec = build_gdn_global_execution_decision(spec, cp_size=1)
        assert hld_dec.hld_plan is not None and hld_dec.depth_count == 2
        with patch(
            "art.megatron.gdn.gdn_prefix_tree.build_gdn_hld_global_execution_decision",
            return_value=None,
        ):
            naive_dec = build_gdn_global_execution_decision(spec, cp_size=1)
        assert naive_dec.hld_plan is None and naive_dec.depth_count == 32
        hld_plan = materialize_gdn_rank_execution_plan(
            spec, hld_dec, device=device, cp_rank=0
        )
        naive_plan = materialize_gdn_rank_execution_plan(
            spec, naive_dec, device=device, cp_rank=0
        )

        layer = _make_kda_layer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            device=device,
            seed=9300,
        )
        seq_len = int(group_ids.shape[1])
        x = (
            torch.randn(seq_len, 1, hidden_size, device=device, dtype=torch.bfloat16)
            * 0.5
        )
        go = torch.randn_like(x)

        def _measure_ms(plan: Any, *, warmup: int = 3, iters: int = 8) -> float:
            bias = SimpleNamespace(gdn_execution_plan=plan)
            for _ in range(warmup):
                layer.zero_grad(set_to_none=True)
                x_in = x.detach().clone().requires_grad_(True)
                out, _ = layer(x_in, attention_mask=None, attention_bias=bias)
                (out.float() * go.float()).sum().backward()
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                layer.zero_grad(set_to_none=True)
                x_in = x.detach().clone().requires_grad_(True)
                out, _ = layer(x_in, attention_mask=None, attention_bias=bias)
                (out.float() * go.float()).sum().backward()
            end.record()
            torch.cuda.synchronize(device)
            return float(start.elapsed_time(end)) / iters

        naive_ms = _measure_ms(naive_plan)
        hld_ms = _measure_ms(hld_plan)
        speedup = naive_ms / max(hld_ms, 1e-6)
        msg = (
            f"GLM-5.3 KDA D=32 ({seq_len} phys tok): "
            f"naive(32ep)={naive_ms:.2f}ms hld(2ep)={hld_ms:.2f}ms speedup={speedup:.2f}x\n"
        )
        print(msg, flush=True)
        assert speedup >= 1.5, f"Expected >=1.5x KDA HLD speedup at D=32, got {msg}"
        Path(output_dir, "kda_hld_speedup.txt").write_text(msg)
    finally:
        if getattr(ps, "model_parallel_is_initialized", lambda: False)():
            ps.destroy_model_parallel()
        destroy_process_group()


def test_glm53_kda_hld_depth_scaling_speedup(tmp_path: Path) -> None:
    _skip_without_gpus(1)
    init_method = file_init_method(tmp_path, "glm53_kda_hld_speedup")
    mp.spawn(
        _kda_hld_speedup_worker,
        args=(init_method, str(tmp_path)),
        nprocs=1,
        join=True,
    )
    summary = (tmp_path / "kda_hld_speedup.txt").read_text()
    print(summary, flush=True)
