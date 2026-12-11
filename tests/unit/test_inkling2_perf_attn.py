from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from art.megatron.inkling2 import flex_attention as fa_mod
from art.megatron.inkling2.flex_attention import (
    _BLOCK_MASK_CACHE,
    INKLING2_FLEX_DYNAMIC_ENV,
    flex_padded_length,
    inkling2_flex_dynamic_enabled,
    relative_sink_flex_attention,
)
from art.megatron.inkling2.ops import (
    build_prefix_tree_sconv_plan,
    compute_prefix_tree_ancestors_and_depths,
    dynamic_short_conv,
    l2_clip,
    length_scaling_tau,
    static_short_conv,
    unweighted_rms_norm,
)
from art.megatron.inkling2.prefix_tree import (
    CpKvExchangePlan,
    build_inkling2_context_parallel_state,
    build_inkling2_prefix_tree_state,
)
from art.megatron.inkling2.spec import Inkling2TextSpec


class _StubLinear(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        config: Any = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__()
        dtype = getattr(config, "params_dtype", torch.float32)
        self.weight = torch.nn.Parameter(
            torch.zeros((output_size, input_size), dtype=dtype)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x, self.weight.to(x.dtype)), None


def _make_branching_tree(
    seq_len: int,
    *,
    n_pad: int = 0,
    seed: int = 0,
    num_families: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    valid = seq_len - n_pad
    gids = torch.full((1, seq_len), -1, dtype=torch.int64)
    pids = torch.full((1, seq_len), -1, dtype=torch.int64)
    cursor = 0
    gid = 0
    fam_budget = max(1, valid // max(1, num_families))
    for fam in range(num_families):
        fam_end = (
            valid if fam == num_families - 1 else min(valid, (fam + 1) * fam_budget)
        )
        if cursor >= fam_end:
            break
        root_len = min(fam_end - cursor, int(rng.integers(40, 140)))
        root_gid = gid
        gids[0, cursor : cursor + root_len] = gid
        pids[0, cursor : cursor + root_len] = gid
        cursor += root_len
        gid += 1
        mids: list[int] = []
        for _ in range(2):
            if cursor >= fam_end:
                break
            mlen = min(fam_end - cursor, int(rng.integers(30, 110)))
            gids[0, cursor : cursor + mlen] = gid
            pids[0, cursor : cursor + mlen] = root_gid
            mids.append(gid)
            cursor += mlen
            gid += 1
        idx = 0
        while cursor < fam_end:
            llen = min(fam_end - cursor, int(rng.integers(20, 120)))
            parent = mids[idx % len(mids)] if mids else root_gid
            gids[0, cursor : cursor + llen] = gid
            pids[0, cursor : cursor + llen] = parent
            cursor += llen
            gid += 1
            idx += 1
    return gids, pids


def _make_folded_cp_layout(s_valid: int, cp_size: int) -> SimpleNamespace:
    n_chunks = 2 * cp_size
    bounds = [int(round(i * s_valid / n_chunks)) for i in range(n_chunks + 1)]
    ranges_by_rank: list[tuple[tuple[int, int, int], ...]] = []
    counts_by_rank: list[int] = []
    for r in range(cp_size):
        c0 = (bounds[r], bounds[r + 1])
        c1 = (bounds[n_chunks - 1 - r], bounds[n_chunks - r])
        l0 = c0[1] - c0[0]
        l1 = c1[1] - c1[0]
        ranges_by_rank.append(((c0[0], c0[1], 0), (c1[0], c1[1], l0)))
        counts_by_rank.append(l0 + l1)
    return SimpleNamespace(
        token_counts_by_rank=tuple(counts_by_rank),
        ownership_ranges_by_rank=tuple(ranges_by_rank),
    )


def _brute_force_cp_reference(
    gids_row: torch.Tensor,
    pids_row: torch.Tensor,
    global_seg_ids: list[int],
    layout: SimpleNamespace,
    *,
    my_rank: int,
    local_padded: int,
    max_lag: int,
    sconv_width: int | None = None,
) -> tuple[
    list[int],
    tuple[int, ...],
    tuple[int, ...],
    dict[int, int],
    list[int],
    list[int],
    torch.Tensor | None,
]:
    """Independent token-by-token parent-walk reference for CP halos & sconv lags."""
    parent_tok, global_depths, _ = compute_prefix_tree_ancestors_and_depths(
        gids_row, pids_row
    )
    s_global = int(gids_row.numel())
    cp_size = len(layout.ownership_ranges_by_rank)
    owner_rank = [-1] * s_global
    owner_row = [-1] * s_global
    l2g = [[-1] * int(c) for c in layout.token_counts_by_rank]
    for r, ranges in enumerate(layout.ownership_ranges_by_rank):
        for gs, ge, ls in ranges:
            for off, g in enumerate(range(int(gs), int(ge))):
                if 0 <= g < s_global:
                    owner_rank[g] = r
                    owner_row[g] = int(ls) + off
                    if int(ls) + off < len(l2g[r]):
                        l2g[r][int(ls) + off] = g

    needed: list[list[set[int]]] = [
        [set() for _ in range(cp_size)] for _ in range(cp_size)
    ]
    for dst_r in range(cp_size):
        for g in l2g[dst_r]:
            if g < 0 or global_seg_ids[g] < 0:
                continue
            cur = parent_tok[g]
            for _ in range(max_lag):
                if cur < 0:
                    break
                src_r = owner_rank[cur]
                if src_r >= 0 and src_r != dst_r:
                    needed[dst_r][src_r].add(cur)
                cur = parent_tok[cur]

    send_rows: list[int] = []
    send_splits: list[int] = []
    for dst_r in range(cp_size):
        toks = sorted(needed[dst_r][my_rank])
        send_splits.append(len(toks))
        send_rows.extend(owner_row[g] for g in toks)

    recv_splits: list[int] = []
    recv_offsets: dict[int, int] = {}
    cursor = 0
    for src_r in range(cp_size):
        toks = sorted(needed[my_rank][src_r])
        recv_splits.append(len(toks))
        for g in toks:
            recv_offsets[g] = cursor
            cursor += 1

    local_depths = [0] * local_padded
    local_segs = [-1] * local_padded
    lag_sources = (
        torch.full((sconv_width, local_padded, 1), -1, dtype=torch.int64)
        if sconv_width is not None
        else None
    )
    for l_idx, g in enumerate(l2g[my_rank]):
        if g < 0 or global_seg_ids[g] < 0:
            continue
        local_depths[l_idx] = global_depths[g]
        local_segs[l_idx] = global_seg_ids[g]
        if lag_sources is not None and sconv_width is not None:
            cur = g
            for lag in range(sconv_width):
                if owner_rank[cur] == my_rank:
                    lag_sources[lag, l_idx, 0] = owner_row[cur]
                else:
                    lag_sources[lag, l_idx, 0] = local_padded + recv_offsets[cur]
                cur = parent_tok[cur]
                if cur < 0:
                    break

    return (
        send_rows,
        tuple(send_splits),
        tuple(recv_splits),
        recv_offsets,
        local_depths,
        local_segs,
        lag_sources,
    )


def _install_stub_megatron(monkeypatch: pytest.MonkeyPatch) -> bool:
    if importlib.util.find_spec("megatron") is not None:
        return False

    class _StubMegatronModule(torch.nn.Module):
        def __init__(self, config: Any = None, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            super().__init__()
            self.config = config

    class _StubPGC:
        def __init__(self, tp: Any = None, cp: Any = None) -> None:
            self.tp = tp
            self.cp = cp

    def _register(name: str, attrs: dict[str, Any]) -> None:
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)

    _register("megatron", {})
    _register("megatron.core", {})
    _register("megatron.core.extensions", {})
    _register(
        "megatron.core.extensions.transformer_engine",
        {
            "TEColumnParallelLinear": _StubLinear,
            "TERowParallelLinear": _StubLinear,
        },
    )
    _register(
        "megatron.core.process_groups_config", {"ProcessGroupCollection": _StubPGC}
    )
    _register("megatron.core.tensor_parallel", {})
    _register(
        "megatron.core.tensor_parallel.layers",
        {"set_tensor_model_parallel_attributes": lambda *a, **kw: None},
    )
    _register(
        "megatron.core.tensor_parallel.mappings",
        {
            "copy_to_tensor_model_parallel_region": lambda x, **kw: x,
            "gather_from_sequence_parallel_region": lambda x, **kw: x,
            "scatter_to_sequence_parallel_region": lambda x, **kw: x,
        },
    )
    _register("megatron.core.transformer", {})
    _register(
        "megatron.core.transformer.module", {"MegatronModule": _StubMegatronModule}
    )
    return True


def test_flex_dynamic_flag_and_padded_length(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(INKLING2_FLEX_DYNAMIC_ENV, raising=False)
    assert inkling2_flex_dynamic_enabled() is True
    # Dynamic mode pads to >= 2 blocks (256) so BlockMask block dims are never 1.
    assert flex_padded_length(0) == 256
    assert flex_padded_length(96) == 256
    assert flex_padded_length(128) == 256
    assert flex_padded_length(1025) == 1152
    assert flex_padded_length(2560) == 2560

    monkeypatch.setenv(INKLING2_FLEX_DYNAMIC_ENV, "0")
    assert inkling2_flex_dynamic_enabled() is False
    assert flex_padded_length(96) == 128
    assert flex_padded_length(1025) == 2048
    assert flex_padded_length(2560) == 3072

    with pytest.raises(ValueError, match=INKLING2_FLEX_DYNAMIC_ENV):
        inkling2_flex_dynamic_enabled("maybe")


def test_prefix_tree_state_matches_independent_oracle_cp1_and_cp4() -> None:
    # CP=1 multi-row vs ops.build_prefix_tree_sconv_plan reference
    g1, p1 = _make_branching_tree(640, n_pad=31, seed=11, num_families=3)
    g2, p2 = _make_branching_tree(640, n_pad=0, seed=22, num_families=2)
    gids_b2 = torch.cat((g1, g2), dim=0)
    pids_b2 = torch.cat((p1, p2), dim=0)

    st_cp1 = build_inkling2_prefix_tree_state(
        group_ids=gids_b2, parent_ids=pids_b2, device=torch.device("cpu"), sconv_width=4
    )
    ref_plan, ref_pos = build_prefix_tree_sconv_plan(
        group_ids=gids_b2, parent_ids=pids_b2, width=4, device=torch.device("cpu")
    )
    assert torch.equal(st_cp1.positions, ref_pos)
    assert torch.equal(st_cp1.sconv_plan.lag_sources, ref_plan.lag_sources)

    # CP=4 folded-CP against independent token-by-token parent-walk reference
    for seq_len, n_pad, window, seed in (
        (2048, 53, 1024, 101),
        (2048, 0, 256, 202),
        (1024, 19, 64, 303),
    ):
        gids, pids = _make_branching_tree(
            seq_len, n_pad=n_pad, seed=seed, num_families=4
        )
        s_valid = seq_len - n_pad
        layout = _make_folded_cp_layout(s_valid, cp_size=4)
        _, global_depths, _ = compute_prefix_tree_ancestors_and_depths(gids[0], pids[0])
        cp1_ref = build_inkling2_prefix_tree_state(
            group_ids=gids, parent_ids=pids, device=torch.device("cpu"), sconv_width=4
        )
        global_seg_ids = cp1_ref.kv_seg_ids[0].tolist()

        for rank in range(4):
            pad_len = ((layout.token_counts_by_rank[rank] + 127) // 128) * 128
            cp_state = SimpleNamespace(
                cp_group=object(),
                rank_plan=SimpleNamespace(rank=rank, token_layout_index=layout),
            )
            st = build_inkling2_context_parallel_state(
                group_ids=gids,
                parent_ids=pids,
                context_parallel_state=cp_state,
                device=torch.device("cpu"),
                sconv_width=4,
                sliding_window=window,
                input_pos=torch.zeros((1, pad_len), dtype=torch.int64),
            )

            (
                s_rows,
                s_send,
                s_recv,
                _,
                exp_local_depths,
                exp_local_segs,
                exp_lag_sources,
            ) = _brute_force_cp_reference(
                gids[0],
                pids[0],
                global_seg_ids,
                layout,
                my_rank=rank,
                local_padded=pad_len,
                max_lag=3,
                sconv_width=4,
            )
            assert exp_lag_sources is not None
            assert torch.equal(st.sconv_plan.lag_sources, exp_lag_sources)
            assert st.sconv_plan.send_indices is not None
            assert st.sconv_plan.send_indices.tolist() == s_rows
            assert st.sconv_plan.send_splits == s_send
            assert st.sconv_plan.recv_splits == s_recv
            assert st.q_depths[0].tolist() == exp_local_depths
            assert st.q_seg_ids[0].tolist() == exp_local_segs

            kv_rows, kv_send, kv_recv, kv_offsets, _, _, _ = _brute_force_cp_reference(
                gids[0],
                pids[0],
                global_seg_ids,
                layout,
                my_rank=rank,
                local_padded=pad_len,
                max_lag=window - 1,
            )
            assert st.local_kv_plan is not None
            assert st.local_kv_plan.send_indices.tolist() == kv_rows
            assert st.local_kv_plan.send_splits == kv_send
            assert st.local_kv_plan.recv_splits == kv_recv
            exp_kv_depths = [*exp_local_depths, *([0] * len(kv_offsets))]
            exp_kv_segs = [*exp_local_segs, *([-1] * len(kv_offsets))]
            for g, off in kv_offsets.items():
                exp_kv_depths[pad_len + off] = global_depths[g]
                exp_kv_segs[pad_len + off] = global_seg_ids[g]
            assert st.local_kv_plan.kv_depths[0].tolist() == exp_kv_depths
            assert st.local_kv_plan.kv_seg_ids[0].tolist() == exp_kv_segs


@pytest.mark.parametrize(
    ("send_indices", "send_splits", "recv_splits"),
    [
        ([2, 5, 7, 11, 13], (5, 0), (5, 0)),
        ([], (0, 0), (3, 0)),
    ],
)
def test_exchange_kv_pair_collectives_and_autograd_boundary(
    monkeypatch: pytest.MonkeyPatch,
    send_indices: list[int],
    send_splits: tuple[int, ...],
    recv_splits: tuple[int, ...],
) -> None:
    """Mock only torch.distributed.all_to_all_single; cover nonempty & send-empty halo."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_all_to_all_single(
        output: torch.Tensor,
        input_tensor: torch.Tensor,
        *,
        output_split_sizes: list[int] | tuple[int, ...],
        input_split_sizes: list[int] | tuple[int, ...],
        group: Any = None,
    ) -> None:
        del group
        calls.append((tuple(input_split_sizes), tuple(output_split_sizes)))
        if input_tensor.shape == output.shape:
            output.copy_(input_tensor)
        else:
            output.fill_(1.0)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", fake_all_to_all_single)

    torch.manual_seed(7)
    s_local, b, hkv, d = 16, 1, 4, 8
    total_recv = sum(recv_splits)
    plan = CpKvExchangePlan(
        mode="halo",
        cp_group=object(),
        kv_depths=torch.zeros((1, s_local + total_recv), dtype=torch.int64),
        kv_seg_ids=torch.zeros((1, s_local + total_recv), dtype=torch.int64),
        send_indices=torch.tensor(send_indices, dtype=torch.int64),
        send_splits=send_splits,
        recv_splits=recv_splits,
    )
    k0 = torch.randn(s_local, b, hkv, d)
    v0 = torch.randn(s_local, b, hkv, d)
    gk = torch.randn(s_local + total_recv, b, hkv, d)
    gv = torch.randn(s_local + total_recv, b, hkv, d)

    k_sep = k0.clone().requires_grad_(True)
    v_sep = v0.clone().requires_grad_(True)
    calls.clear()
    ko_sep = plan.exchange_kv(k_sep)
    vo_sep = plan.exchange_kv(v_sep)
    (ko_sep * gk + vo_sep * gv).sum().backward()
    assert len(calls) == 4  # 2 fwd + 2 bwd

    k_pair = k0.clone().requires_grad_(True)
    v_pair = v0.clone().requires_grad_(True)
    calls.clear()
    ko_pair, vo_pair = plan.exchange_kv_pair(k_pair, v_pair)
    assert ko_pair.requires_grad and vo_pair.requires_grad
    (ko_pair * gk + vo_pair * gv).sum().backward()
    # Paired exchange halves collectives (1 fwd + 1 bwd) even when send_indices is empty.
    assert calls == [(send_splits, recv_splits), (recv_splits, send_splits)]
    assert torch.equal(ko_sep, ko_pair)
    assert torch.equal(vo_sep, vo_pair)
    assert k_sep.grad is not None and k_pair.grad is not None
    assert v_sep.grad is not None and v_pair.grad is not None
    assert torch.allclose(k_sep.grad, k_pair.grad, atol=1e-6)
    assert torch.allclose(v_sep.grad, v_pair.grad, atol=1e-6)


def test_inkling2_self_attention_paired_sconv_and_distinct_kv_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Inkling2SelfAttention.forward+backward on local & full layers with distinct K/V sources."""
    stubbed = _install_stub_megatron(monkeypatch)
    had_attn_mod = "art.megatron.inkling2.attention" in sys.modules
    import art.megatron.inkling2 as inkling2_pkg

    had_pkg_attr = hasattr(inkling2_pkg, "attention")
    try:
        from art.megatron.inkling2 import attention as attn_mod

        # Patch TE linear classes in both Megatron-installed and CPU-stubbed environments.
        monkeypatch.setattr(attn_mod, "TEColumnParallelLinear", _StubLinear)
        monkeypatch.setattr(attn_mod, "TERowParallelLinear", _StubLinear)
        Inkling2SelfAttention = attn_mod.Inkling2SelfAttention

        a2a_calls: list[tuple[int, ...]] = []

        def fake_a2a(
            output: torch.Tensor,
            input_tensor: torch.Tensor,
            *,
            output_split_sizes: list[int] | tuple[int, ...],
            input_split_sizes: list[int] | tuple[int, ...],
            group: Any = None,
        ) -> None:
            del output_split_sizes, input_split_sizes, group
            a2a_calls.append(tuple(int(d) for d in input_tensor.shape))
            output.copy_(input_tensor)

        monkeypatch.setattr(torch.distributed, "all_to_all_single", fake_a2a)

        spec = Inkling2TextSpec(
            model_type="inkling2",
            hidden_size=16,
            num_hidden_layers=6,
            vocab_size=64,
            unpadded_vocab_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            d_rel=4,
            rel_extent=16,
            sliding_window_size=16,
            local_layer_ids=(0, 1, 2, 3, 4),
            sconv_kernel_size=4,
            n_layers_per_attn_res_block=6,
            attn_res_normalize_values=True,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=0,
            moe_intermediate_size=16,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            route_scale=1.0,
            use_gate_bias=False,
            qk_l2_clip_threshold=10.0,
            rel_l2_clip_threshold=8.0,
            use_value_norm_no_gamma=True,
            log_scaling_n_floor=4.0,
            log_scaling_alpha=0.1,
            rms_norm_eps=1e-6,
            final_logit_softcapping=30.0,
        )
        cfg = SimpleNamespace(
            hidden_size=16,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=4,
            params_dtype=torch.float32,
            sequence_parallel=False,
            init_method=lambda w: w,
            output_layer_init_method=lambda w: w,
            inkling2_spec=spec,
        )
        pg = SimpleNamespace(tp=None, cp=object())

        gids = torch.tensor([[0] * 6 + [1] * 6], dtype=torch.int64)
        pids = torch.tensor([[0] * 6 + [0] * 6], dtype=torch.int64)
        st = build_inkling2_prefix_tree_state(
            group_ids=gids, parent_ids=pids, device=torch.device("cpu"), sconv_width=4
        )
        cp_sconv = type(st.sconv_plan)(
            lag_sources=st.sconv_plan.lag_sources,
            cp_group=pg.cp,
            send_indices=torch.tensor([0, 1], dtype=torch.int64),
            send_splits=(2,),
            recv_splits=(2,),
        )
        st.sconv_plan = cp_sconv
        bias = SimpleNamespace(model_state={"inkling2": st})

        for layer_num in (1, 6):
            torch.manual_seed(100 + layer_num)
            attn = Inkling2SelfAttention(cfg, layer_number=layer_num, pg_collection=pg)
            with torch.no_grad():
                for p in attn.parameters():
                    p.normal_(0.0, 0.2)

            xq = torch.randn(12, 1, 16, requires_grad=True)
            xk = torch.randn(12, 1, 16, requires_grad=True)
            xv = torch.randn(12, 1, 16, requires_grad=True)
            grad_out = torch.randn(12, 1, 16)

            a2a_calls.clear()
            out = attn(xq, xk, xv, attention_bias=bias)
            (out * grad_out).sum().backward()
            # 1 fwd + 1 bwd for paired K/V sconv + 1 fwd + 1 bwd for attn_sconv_weight = 4 (not 6).
            assert len(a2a_calls) == 4

            # Independent unpaired reference on the exact same weights & distinct xq/xk/xv.
            xq_r = xq.detach().clone().requires_grad_(True)
            xk_r = xk.detach().clone().requires_grad_(True)
            xv_r = xv.detach().clone().requires_grad_(True)
            q_r, _ = attn.wq_du(xq_r)
            k_r, _ = attn.wk_dv(xk_r)
            v_r, _ = attn.wv_dv(xv_r)
            r_r, _ = attn.wr_du(xq_r)
            g_r, _ = attn.gate_attn(xq_r)
            s_r, _ = attn.attn_sink_proj(xq_r)
            if attn.is_local:
                k_r = static_short_conv(
                    k_r, attn.k_sconv_weight.squeeze(1), st.positions, halo=cp_sconv
                )
                v_r = static_short_conv(
                    v_r, attn.v_sconv_weight.squeeze(1), st.positions, halo=cp_sconv
                )
                tau = None
            else:
                kd = F.linear(xk_r, attn.k_sconv_proj).view(12, 1, 2, 4)
                vd = F.linear(xv_r, attn.v_sconv_proj).view(12, 1, 2, 4)
                k_r = dynamic_short_conv(
                    k_r, attn.k_sconv_static, kd, st.positions, halo=cp_sconv
                )
                v_r = dynamic_short_conv(
                    v_r, attn.v_sconv_static, vd, st.positions, halo=cp_sconv
                )
                tau = length_scaling_tau(st.positions, 4.0, 0.1)
            q_r = l2_clip(
                q_r.view(12, 1, 4, 4),
                10.0,
                scale=attn.q_l2_clip_scale,
                output_scale=tau,
            )
            k_r = l2_clip(k_r.view(12, 1, 2, 4), 10.0)
            v_r = unweighted_rms_norm(v_r.view(12, 1, 2, 4), eps=1e-6)
            r_r = l2_clip(
                r_r.view(12, 1, 4, 4),
                8.0,
                scale=attn.rel_l2_clip_scale,
                output_scale=tau,
            )
            s_bhs = s_r.view(12, 1, 4).permute(1, 2, 0).float()
            ao_r = relative_sink_flex_attention(
                q_r,
                k_r,
                v_r,
                None,
                s_bhs,
                rel=r_r,
                rel_logits_proj=attn.rel_logits_proj,
                q_depths=st.q_depths,
                kv_depths=st.kv_depths,
                q_seg_ids=st.q_seg_ids,
                kv_seg_ids=st.kv_seg_ids,
                is_ancestor=st.is_ancestor,
                window=attn.window,
                block_mask_cache={},
                structure_signature=("ref", layer_num),
                out_dtype=torch.float32,
            )
            ao_r = (ao_r * torch.sigmoid(g_r.view(12, 1, 4, 4))).flatten(2)
            out_r, _ = attn.wo_ud(ao_r)
            out_r = static_short_conv(
                out_r, attn.attn_sconv_weight.squeeze(1), st.positions, halo=cp_sconv
            )
            (out_r * grad_out).sum().backward()

            assert torch.allclose(out, out_r, atol=1e-6)
            assert xq.grad is not None and xq_r.grad is not None
            assert xk.grad is not None and xk_r.grad is not None
            assert xv.grad is not None and xv_r.grad is not None
            assert torch.allclose(xq.grad, xq_r.grad, atol=1e-5)
            assert torch.allclose(xk.grad, xk_r.grad, atol=1e-5)
            assert torch.allclose(xv.grad, xv_r.grad, atol=1e-5)
    finally:
        if stubbed and not had_attn_mod:
            sys.modules.pop("art.megatron.inkling2.attention", None)
        if stubbed and not had_pkg_attr and hasattr(inkling2_pkg, "attention"):
            delattr(inkling2_pkg, "attention")


def _eager_fp64_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    rel_proj: torch.Tensor,
    sink: torch.Tensor,
    *,
    q_depths: torch.Tensor,
    kv_depths: torch.Tensor,
    q_seg_ids: torch.Tensor,
    kv_seg_ids: torch.Tensor,
    is_ancestor: torch.Tensor,
    window: int | None,
) -> torch.Tensor:
    q_len, batch, heads, head_dim = q.shape
    kv_len, kv_heads = k.shape[0], k.shape[2]
    repeat = heads // kv_heads
    rel_logits = torch.einsum("sbhd,de->bhse", rel.double(), rel_proj.double())
    extent = rel_logits.shape[-1]
    qd = q.double().permute(1, 2, 0, 3)
    kd = k.double().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)
    vd = v.double().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)
    scores = torch.einsum("bhqd,bhkd->bhqk", qd, kd) * (head_dim**-0.5)
    dist = q_depths[:, :, None] - kv_depths[:, None, :]
    gather_idx = (
        dist.clamp(0, extent - 1).unsqueeze(1).expand(batch, heads, q_len, kv_len)
    )
    bias = torch.gather(rel_logits, 3, gather_idx)
    scores = scores + torch.where(
        ((dist >= 0) & (dist < extent)).unsqueeze(1), bias, torch.zeros_like(bias)
    )
    qs = q_seg_ids[:, :, None]
    ks = kv_seg_ids[:, None, :]
    b_idx = torch.arange(batch, device=q.device)[:, None, None]
    anc = is_ancestor[b_idx, qs.clamp(min=0), ks.clamp(min=0)]
    visible = (qs >= 0) & (ks >= 0) & anc & (dist >= 0)
    if window is not None:
        visible = visible & (dist < window)
    scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))
    combined = torch.cat((scores, sink.double().unsqueeze(-1)), dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :kv_len]
    return torch.einsum("bhqk,bhkd->bhqd", probs, vd).permute(2, 0, 1, 3)


@pytest.mark.gpu
def test_gpu_multitile_parity_and_zero_recompile_dynamic_flex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from torch import _dynamo
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv(INKLING2_FLEX_DYNAMIC_ENV, "1")
    device = torch.device("cuda")

    # 1. Multi-tile forward + backward parity vs FP64 eager reference
    # (exercises both BF16 and FP32 Hopper/Blackwell backward kernel options).
    gids, pids = _make_branching_tree(512, n_pad=37, seed=42, num_families=3)
    state = build_inkling2_prefix_tree_state(
        group_ids=gids, parent_ids=pids, device=device
    )
    valid = state.q_seg_ids[0] >= 0
    hq, hkv, d, d_rel, ext = 24, 8, 128, 16, 1024
    for dtype, rel_tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-3)):
        for win in (1024, None):
            torch.manual_seed(99)
            q0 = torch.randn(512, 1, hq, d, device=device, dtype=dtype) * 0.5
            k0 = torch.randn(512, 1, hkv, d, device=device, dtype=dtype) * 0.5
            v0 = torch.randn(512, 1, hkv, d, device=device, dtype=dtype) * 0.5
            r0 = torch.randn(512, 1, hq, d_rel, device=device, dtype=dtype) * 0.3
            rp0 = torch.randn(d_rel, ext, device=device, dtype=dtype) * 0.2
            s0 = torch.randn(1, hq, 512, device=device, dtype=torch.float32) * 0.5
            grad_out = torch.randn(512, 1, hq, d, device=device, dtype=torch.float32)
            grad_out[~valid] = 0.0

            q_f = q0.detach().clone().requires_grad_(True)
            k_f = k0.detach().clone().requires_grad_(True)
            v_f = v0.detach().clone().requires_grad_(True)
            r_f = r0.detach().clone().requires_grad_(True)
            rp_f = rp0.detach().clone().requires_grad_(True)
            s_f = s0.detach().clone().requires_grad_(True)

            out_f = relative_sink_flex_attention(
                q_f,
                k_f,
                v_f,
                None,
                s_f,
                rel=r_f,
                rel_logits_proj=rp_f,
                q_depths=state.q_depths,
                kv_depths=state.kv_depths,
                q_seg_ids=state.q_seg_ids,
                kv_seg_ids=state.kv_seg_ids,
                is_ancestor=state.is_ancestor,
                window=win,
                block_mask_cache=state.block_mask_cache,
                structure_signature=state.structure_signature,
                out_dtype=torch.float32,
            )
            (out_f * grad_out).sum().backward()

            q_e = q0.detach().clone().requires_grad_(True)
            k_e = k0.detach().clone().requires_grad_(True)
            v_e = v0.detach().clone().requires_grad_(True)
            r_e = r0.detach().clone().requires_grad_(True)
            rp_e = rp0.detach().clone().requires_grad_(True)
            s_e = s0.detach().clone().requires_grad_(True)
            out_e = _eager_fp64_reference(
                q_e,
                k_e,
                v_e,
                r_e,
                rp_e,
                s_e,
                q_depths=state.q_depths,
                kv_depths=state.kv_depths,
                q_seg_ids=state.q_seg_ids,
                kv_seg_ids=state.kv_seg_ids,
                is_ancestor=state.is_ancestor,
                window=win,
            )
            (out_e * grad_out.double()).sum().backward()

            out_diff = (out_f[valid].double() - out_e[valid]).norm()
            assert float((out_diff / out_e[valid].norm()).item()) < rel_tol
            for name, gf, ge in (
                ("dQ", q_f.grad, q_e.grad),
                ("dK", k_f.grad, k_e.grad),
                ("dV", v_f.grad, v_e.grad),
                ("dRel", r_f.grad, r_e.grad),
                ("dSink", s_f.grad, s_e.grad),
            ):
                assert gf is not None and ge is not None
                g_err = float(
                    (
                        (gf.double() - ge.double()).norm()
                        / (ge.double().norm() + 1e-12)
                    ).item()
                )
                assert g_err < rel_tol, f"dtype={dtype} win={win} {name} err={g_err}"

    # 2. Zero-recompile gate across 20 variable shapes, starting with equal Q/KV
    # warmup (no halo) -> unequal Q/KV (halo), num_groups == kv_blocks -> divergent,
    # pad_q_len == extent (1024), 1-block (<=128 tok), and num_groups == 1.
    _dynamo.reset()
    _dynamo.utils.counters.clear()
    _BLOCK_MASK_CACHE.clear()
    fa_mod._COMPILED_FLEX_CACHE.clear()

    shapes = [
        (384, 384, 3),
        (640, 640, 5),
        (768, 1792, 8),
        (384, 1536, 12),
        (512, 2048, 16),
        (640, 2560, 15),
        (96, 128, 3),
        (1024, 1024, 4),
        (1024, 1536, 15),
        (1152, 2048, 20),
        (1280, 1792, 6),
        (1408, 2560, 25),
        (1536, 3072, 18),
        (1664, 2176, 9),
        (1792, 3584, 30),
        (2048, 4096, 40),
        (2304, 2816, 11),
        (2560, 5120, 1),
        (3072, 4096, 64),
        (3584, 6144, 80),
    ]
    compiles_after_warmup = 0
    for step, (ql, kl, ng) in enumerate(shapes):
        q = torch.randn(
            ql, 1, hq, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            kl, 1, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            kl, 1, hkv, d, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        rel = torch.randn(
            ql, 1, hq, d_rel, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        rp = torch.randn(
            d_rel, ext, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        sink = torch.randn(
            1, hq, ql, device=device, dtype=torch.float32, requires_grad=True
        )
        qd = torch.arange(ql, device=device, dtype=torch.int64).unsqueeze(0)
        kd = torch.arange(kl, device=device, dtype=torch.int64).unsqueeze(0)
        qs = (torch.arange(ql, device=device, dtype=torch.int64) * ng // ql).unsqueeze(
            0
        )
        ks = (torch.arange(kl, device=device, dtype=torch.int64) * ng // kl).unsqueeze(
            0
        )
        anc = torch.tril(torch.ones(1, ng, ng, device=device, dtype=torch.bool))
        bm_cache: dict[tuple[Any, ...], Any] = {}
        for win in (1024, None):

            def _run(q_, k_, v_, rel_, rp_, sink_, w=win):
                return relative_sink_flex_attention(
                    q_,
                    k_,
                    v_,
                    None,
                    sink_,
                    rel=rel_,
                    rel_logits_proj=rp_,
                    q_depths=qd,
                    kv_depths=kd,
                    q_seg_ids=qs,
                    kv_seg_ids=ks,
                    is_ancestor=anc,
                    window=w,
                    block_mask_cache=bm_cache,
                    structure_signature=("dyn_gate", step, ql, kl, ng),
                    out_dtype=torch.float32,
                )

            o1 = checkpoint(_run, q, k, v, rel, rp, sink, use_reentrant=False)
            o2 = checkpoint(_run, q, k, v, rel, rp, sink, use_reentrant=False)
            (o1.sum() + o2.sum()).backward()
            q.grad = k.grad = v.grad = rel.grad = rp.grad = sink.grad = None
        if step == 1:
            compiles_after_warmup = int(_dynamo.utils.counters["frames"]["total"])

    total_compiles = int(_dynamo.utils.counters["frames"]["total"])
    assert compiles_after_warmup >= 2, (
        f"Expected FlexAttention to compile during warmup, got {compiles_after_warmup}"
    )
    assert total_compiles <= 6, f"Expected <= 6 compiles, got {total_compiles}"
    assert total_compiles == compiles_after_warmup, (
        f"Expected 0 recompiles after warmup ({compiles_after_warmup}), got {total_compiles}"
    )
