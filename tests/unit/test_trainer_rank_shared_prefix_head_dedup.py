"""Shared-prefix (packed_row, target_token) head deduplication and fused CP gather."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest
from test_trainer_rank_head_recompute import _Head, _patch_local_head
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from trainer_rank_test_support import (
    AllReduceSum,
    all_reduce_max,
    process_group,
    spawn_and_join,
)

from art.megatron.prefix_tree_packing import prefix_tree_pack
from art.trainer_rank import ForwardInput, TrainerRank, _impl


def _make_shared_prefix_batch(
    *,
    num_items: int = 8,
    prefix_len: int = 24,
    comp_len: int = 6,
    vocab: int = 97,
    cols: int = 1,
    with_masks: bool = True,
    all_ignored_last: bool = False,
    top_k: int | None = None,
    logits: bool = False,
    hidden_states: bool = False,
    seed: int = 17,
):
    """Build shared-prefix requests: 0..P-2 agree, P-1 branches, P..L-1 unique."""
    rng = torch.Generator().manual_seed(seed)
    prefix = torch.randint(5, vocab, (prefix_len,), generator=rng, dtype=torch.long)
    prefix_extra_cols = (
        torch.randint(5, vocab, (prefix_len, cols - 1), generator=rng, dtype=torch.long)
        if cols > 1
        else None
    )
    requests: list[ForwardInput] = []
    tokens_list: list[torch.Tensor] = []
    for index in range(num_items):
        comp = torch.randint(5, vocab, (comp_len + 1,), generator=rng, dtype=torch.long)
        # Force every sequence to disagree at branching token P-1.
        comp[0] = (index * 7 + 3) % vocab
        full = torch.cat((prefix, comp))
        inp = full[:-1]
        tokens_list.append(inp)
        tgt_1d = full[1:].clone()
        if cols == 1:
            tgt = tgt_1d
        else:
            assert prefix_extra_cols is not None
            comp_extra = torch.randint(
                5, vocab, (comp_len, cols - 1), generator=rng, dtype=torch.long
            )
            extra = torch.cat((prefix_extra_cols.clone(), comp_extra), dim=0)
            # Branching position disagrees across extra columns too.
            extra[prefix_len - 1] = (extra[prefix_len - 1] + index) % vocab
            tgt = torch.cat((tgt_1d.unsqueeze(1), extra), dim=1)
        if with_masks:
            tgt[::11] = -100
            if cols > 1:
                tgt[3::9, 1] = -100
        if all_ignored_last and index == num_items - 1:
            tgt.fill_(-100)
        requests.append(
            ForwardInput(
                input_tokens=inp,
                target_tokens=tgt,
                top_k=top_k if index == 0 else None,
                logits=logits if index == 0 else False,
                hidden_states=hidden_states,
            )
        )
    packed = prefix_tree_pack(tokens_list, max_depth=1)
    return requests, packed


def _run_project_head(
    monkeypatch,
    requests: list[ForwardInput],
    packed,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    dedup_enabled: bool,
    grad_enabled: bool = True,
    chunk_tokens: int = 16,
    tp_rank: int | None = None,
):
    _patch_local_head(monkeypatch)
    monkeypatch.setattr(_impl, "_HEAD_CHUNK_TOKENS", chunk_tokens)
    if tp_rank is not None:
        local_vocab = int(weight.shape[0])
        monkeypatch.setattr(
            _impl,
            "_vocab_range",
            lambda value: (tp_rank * local_vocab, (tp_rank + 1) * local_vocab),
        )
        monkeypatch.setattr(_impl, "_all_reduce_tensor_parallel_max", all_reduce_max)
        monkeypatch.setattr(
            _impl, "_all_reduce_tensor_parallel_sum", AllReduceSum.apply
        )
    if not dedup_enabled:
        monkeypatch.setattr(
            _impl, "_has_shared_labelled_positions", lambda *a, **k: False
        )
    head = _Head(weight)
    head.weight.requires_grad_(grad_enabled)
    model = SimpleNamespace(
        output_layer=head,
        vocab_size=int(weight.shape[0]),
        share_embeddings_and_output_weights=False,
        _scale_logits=lambda value: value,
    )
    trainer = object.__new__(TrainerRank)
    trainer.runtime = SimpleNamespace(model=[model])
    x = hidden.clone().requires_grad_(grad_enabled)
    prepared = SimpleNamespace(
        positions_by_item=packed.positions_by_sequence,
        source_positions_by_item=tuple(
            torch.arange(int(p.numel())) for p in packed.positions_by_sequence
        ),
        packed_token_count=int(packed.tokens.shape[1]),
    )
    with torch.set_grad_enabled(grad_enabled):
        outputs = trainer._project_head(
            [trainer._forward_item(r) for r in requests],
            prepared,
            x,
        )
        if grad_enabled:
            w_rng = torch.Generator().manual_seed(999)
            loss = torch.zeros((), dtype=torch.float32, device=x.device)
            for out in outputs:
                assert out.target_logprobs is not None
                weights = torch.randn(out.target_logprobs.shape, generator=w_rng).to(
                    x.device
                )
                loss = loss - (weights * out.target_logprobs).sum()
                if out.top_k is not None:
                    tw = torch.randn(out.top_k.logprobs.shape, generator=w_rng).to(
                        x.device
                    )
                    loss = loss - (tw * out.top_k.logprobs).sum()
                if out.logits is not None:
                    lw = torch.randn(out.logits.shape, generator=w_rng).to(x.device)
                    loss = loss + (lw * out.logits.float()).mean()
                if out.hidden_states is not None:
                    hw = torch.randn(out.hidden_states.shape, generator=w_rng).to(
                        x.device
                    )
                    loss = loss + (hw * out.hidden_states.float()).mean()
            loss.backward()
    return outputs, x.grad, head.weight.grad


@pytest.mark.parametrize("cols", [1, 9])
@pytest.mark.parametrize("top_k", [None, 4, 12])
@pytest.mark.parametrize("logits", [False, True])
@pytest.mark.parametrize("grad_enabled", [True, False])
def test_shared_prefix_dedup_bit_exact_forward_and_exact_backward(
    monkeypatch, cols, top_k, logits, grad_enabled
):
    vocab, hidden_dim = 64, 8
    requests, packed = _make_shared_prefix_batch(
        num_items=6,
        prefix_len=24,
        comp_len=6,
        vocab=vocab,
        cols=cols,
        with_masks=True,
        all_ignored_last=True,
        top_k=top_k,
        logits=logits,
        hidden_states=True,
        seed=31,
    )
    rng = torch.Generator().manual_seed(41)
    hidden = torch.randn(int(packed.tokens.shape[1]), hidden_dim, generator=rng) * 0.5
    weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5

    ref_outs, ref_x_grad, ref_w_grad = _run_project_head(
        monkeypatch,
        requests,
        packed,
        hidden,
        weight,
        dedup_enabled=False,
        grad_enabled=grad_enabled,
    )
    opt_outs, opt_x_grad, opt_w_grad = _run_project_head(
        monkeypatch,
        requests,
        packed,
        hidden,
        weight,
        dedup_enabled=True,
        grad_enabled=grad_enabled,
    )

    for opt, ref in zip(opt_outs, ref_outs, strict=True):
        assert opt.target_logprobs is not None and ref.target_logprobs is not None
        assert torch.equal(opt.target_logprobs, ref.target_logprobs)
        assert opt.target_logprobs.requires_grad == ref.target_logprobs.requires_grad
        if ref.top_k is not None:
            assert opt.top_k is not None
            assert torch.equal(opt.top_k.logprobs, ref.top_k.logprobs)
            assert torch.equal(opt.top_k.tokens, ref.top_k.tokens)
        if ref.logits is not None:
            assert opt.logits is not None
            assert torch.equal(opt.logits, ref.logits)
        if ref.hidden_states is not None:
            assert opt.hidden_states is not None
            assert torch.equal(opt.hidden_states, ref.hidden_states)

    if grad_enabled:
        assert opt_x_grad is not None and ref_x_grad is not None
        assert opt_w_grad is not None and ref_w_grad is not None
        torch.testing.assert_close(opt_x_grad, ref_x_grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(opt_w_grad, ref_w_grad, rtol=1e-5, atol=1e-5)
    else:
        assert opt_x_grad is None and opt_w_grad is None


def test_shared_prefix_dedup_shrinks_targets_and_sets_rows_ascending(monkeypatch):
    """Prefix chunks with 100% agreeing labels drop to 1 target/row (rows_ascending=True),
    while the branching chunk at P-1 keeps distinct branch targets (rows_ascending=False)."""
    vocab, hidden_dim = 80, 6
    requests, packed = _make_shared_prefix_batch(
        num_items=8,
        prefix_len=32,  # 0..15 chunk 0 (all agree), 16..31 chunk 1 (pos 31 branches!)
        comp_len=4,
        vocab=vocab,
        cols=1,
        with_masks=False,
        seed=53,
    )
    rng = torch.Generator().manual_seed(54)
    hidden = torch.randn(int(packed.tokens.shape[1]), hidden_dim, generator=rng) * 0.5
    weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5

    recorded: list[tuple[int, int, bool]] = []
    original = TrainerRank._local_head_stats_parts

    def spy(self, model, h, *, targets=None, rows_ascending=False, **kwargs):
        n_targets = 0 if targets is None else int(targets[0].numel())
        recorded.append((int(h.shape[0]), n_targets, bool(rows_ascending)))
        return original(
            self, model, h, targets=targets, rows_ascending=rows_ascending, **kwargs
        )

    monkeypatch.setattr(TrainerRank, "_local_head_stats_parts", spy)
    _run_project_head(
        monkeypatch,
        requests,
        packed,
        hidden,
        weight,
        dedup_enabled=True,
        grad_enabled=False,
        chunk_tokens=16,
    )
    # Chunk 0: rows 0..15 -> 16 unique targets (NOT 8*16 = 128!), strictly ascending.
    assert recorded[0] == (16, 16, True)
    # Chunk 1: rows 16..31 -> 15 agreeing rows + 8 distinct branch labels on row 31 = 23 targets.
    assert recorded[1] == (16, 23, False)
    # Remaining completion chunks (32 rows = 2 chunks of 16): 16 unique targets each, ascending.
    assert recorded[2:] == [(16, 16, True), (16, 16, True)]


def test_fast_path_skips_dedup_for_single_item_and_disjoint_batch(monkeypatch):
    """R = 1.0x (single item or disjoint items) never invokes _build_deduplicated_targets."""
    vocab, hidden_dim = 40, 6
    rng = torch.Generator().manual_seed(61)
    weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5

    def fail_if_called(*args, **kwargs):
        raise AssertionError("deduplication must be skipped on R=1.0x batches")

    monkeypatch.setattr(_impl, "_build_deduplicated_targets", fail_if_called)

    # 1. Single item
    single_req = [
        ForwardInput(
            input_tokens=torch.arange(1, 17),
            target_tokens=torch.arange(2, 18),
        )
    ]
    single_pack = prefix_tree_pack([single_req[0].input_tokens], max_depth=1)
    hidden = torch.randn(int(single_pack.tokens.shape[1]), hidden_dim, generator=rng)
    outs, _, _ = _run_project_head(
        monkeypatch, single_req, single_pack, hidden, weight, dedup_enabled=True
    )
    assert outs[0].target_logprobs is not None

    # 2. Disjoint multi-item batch (R = 1.0x)
    disjoint_reqs = [
        ForwardInput(
            input_tokens=torch.arange(10 * i, 10 * i + 10),
            target_tokens=torch.arange(10 * i + 1, 10 * i + 11) % vocab,
        )
        for i in range(4)
    ]
    disjoint_pack = prefix_tree_pack(
        [r.input_tokens for r in disjoint_reqs], max_depth=1
    )
    hidden2 = torch.randn(int(disjoint_pack.tokens.shape[1]), hidden_dim, generator=rng)
    outs2, _, _ = _run_project_head(
        monkeypatch, disjoint_reqs, disjoint_pack, hidden2, weight, dedup_enabled=True
    )
    assert len(outs2) == 4 and all(o.target_logprobs is not None for o in outs2)


def test_mixed_single_and_multicolumn_and_out_of_vocab_labels(monkeypatch):
    """Mixed trailing shapes (1D and (T, 4)), disjoint all-(-100) item, and negative != -100 labels."""
    vocab, hidden_dim = 50, 6
    rng = torch.Generator().manual_seed(71)
    prefix = torch.arange(1, 13)
    seq0 = torch.cat((prefix, torch.tensor([20, 21, 22])))
    seq1 = torch.cat((prefix, torch.tensor([23, 24, 25])))
    seq2 = torch.tensor([30, 31, 32, 33])  # disjoint sequence, all -100!
    tgt0 = torch.cat(
        (prefix.roll(-1), torch.tensor([5, -3, -100]))
    )  # -3 is negative != -100
    tgt1 = torch.stack(
        (
            tgt0.clone(),
            (tgt0 + 1).clamp(min=0) % vocab,
            torch.full_like(tgt0, -100),
            tgt0.clone(),
        ),
        dim=1,
    )
    tgt1[11, 0] = 19  # disagree on branching pos 11
    tgt2 = torch.full((4,), -100, dtype=torch.long)
    requests = [
        ForwardInput(input_tokens=seq0, target_tokens=tgt0),
        ForwardInput(input_tokens=seq1, target_tokens=tgt1),
        ForwardInput(input_tokens=seq2, target_tokens=tgt2),
    ]
    packed = prefix_tree_pack([seq0, seq1, seq2], max_depth=1)
    hidden = torch.randn(int(packed.tokens.shape[1]), hidden_dim, generator=rng) * 0.5
    weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5

    ref_outs, ref_x_grad, ref_w_grad = _run_project_head(
        monkeypatch, requests, packed, hidden, weight, dedup_enabled=False
    )
    opt_outs, opt_x_grad, opt_w_grad = _run_project_head(
        monkeypatch, requests, packed, hidden, weight, dedup_enabled=True
    )
    for opt, ref in zip(opt_outs, ref_outs, strict=True):
        assert opt.target_logprobs is not None and ref.target_logprobs is not None
        assert torch.equal(opt.target_logprobs, ref.target_logprobs)
        assert opt.target_logprobs.requires_grad == ref.target_logprobs.requires_grad
    assert opt_x_grad is not None and ref_x_grad is not None
    assert opt_w_grad is not None and ref_w_grad is not None
    torch.testing.assert_close(opt_x_grad, ref_x_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_w_grad, ref_w_grad, rtol=1e-5, atol=1e-5)


def test_tensor_parallel_shared_prefix_dedup_parity(tmp_path):
    spawn_and_join(
        _tp2_dedup_worker,
        (f"file://{tmp_path / 'tp2_dedup'}",),
        timeout=120,
        failure="TP2 shared-prefix dedup workers did not finish",
    )


def _tp2_dedup_worker(rank: int, rendezvous: str):
    with process_group(rank, rendezvous, world_size=2, timeout=90):
        vocab, local_vocab, hidden_dim = 100, 50, 8
        requests, packed = _make_shared_prefix_batch(
            num_items=6,
            prefix_len=24,
            comp_len=6,
            vocab=vocab,
            cols=2,
            with_masks=True,
            seed=81,
        )
        rng = torch.Generator().manual_seed(82)
        hidden = (
            torch.randn(int(packed.tokens.shape[1]), hidden_dim, generator=rng) * 0.5
        )
        full_weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5
        shard_weight = full_weight[rank * local_vocab : (rank + 1) * local_vocab]

        with pytest.MonkeyPatch.context() as mp_ref:
            ref_outs, ref_x_grad, ref_w_grad = _run_project_head(
                mp_ref,
                requests,
                packed,
                hidden,
                shard_weight,
                dedup_enabled=False,
                tp_rank=rank,
            )
        with pytest.MonkeyPatch.context() as mp_opt:
            opt_outs, opt_x_grad, opt_w_grad = _run_project_head(
                mp_opt,
                requests,
                packed,
                hidden,
                shard_weight,
                dedup_enabled=True,
                tp_rank=rank,
            )
        for opt, ref in zip(opt_outs, ref_outs, strict=True):
            assert opt.target_logprobs is not None and ref.target_logprobs is not None
            assert torch.equal(opt.target_logprobs, ref.target_logprobs)
        assert opt_x_grad is not None and ref_x_grad is not None
        assert opt_w_grad is not None and ref_w_grad is not None
        torch.testing.assert_close(opt_x_grad, ref_x_grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(opt_w_grad, ref_w_grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cp_size", (2, 4))
def test_context_parallel_fused_unique_target_gather_parity(cp_size: int, tmp_path):
    """Fused CP gather runs ONE all_reduce over unique (global_pos, label) pairs
    and matches non-CP forward bitwise + exact backward gradients across all modes."""
    mp.spawn(
        _cp_fused_worker,
        args=(cp_size, f"file://{tmp_path / f'cp{cp_size}_fused'}"),
        nprocs=cp_size,
        join=True,
    )


def _cp_fused_worker(cp_rank: int, cp_size: int, init_method: str):
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=cp_rank,
        world_size=cp_size,
        timeout=timedelta(seconds=90),
    )
    try:
        cp_group = dist.new_group(list(range(cp_size)))
        with pytest.MonkeyPatch.context() as monkeypatch:
            _patch_local_head(monkeypatch)
            for mode in ("targets", "all", "head_only", "frozen", "no_grad"):
                _check_cp_fused_case(cp_rank, cp_size, cp_group, mode)
    finally:
        dist.destroy_process_group()


def _check_cp_fused_case(cp_rank: int, cp_size: int, cp_group, mode: str):
    vocab, hidden_dim = 48, 5
    requests, packed = _make_shared_prefix_batch(
        num_items=6,
        prefix_len=16,
        comp_len=4,
        vocab=vocab,
        cols=2 if mode == "all" else 1,
        with_masks=True,
        all_ignored_last=True,
        top_k=3 if mode == "all" else None,
        logits=(mode == "all"),
        hidden_states=(mode == "all"),
        seed=91,
    )
    n_packed = int(packed.tokens.shape[1])
    rng = torch.Generator().manual_seed(92)
    features = torch.randn(n_packed, 3, generator=rng)
    decoder_weight = torch.randn(3, hidden_dim, generator=rng) * 0.5
    head_weight = torch.randn(vocab, hidden_dim, generator=rng) * 0.5

    # Unequal, reversed CP ownership; when cp_size == 4, rank 3 is completely empty!
    active_ranks = min(cp_size, 3)
    owners = torch.arange(n_packed) % active_ranks
    local_rows = torch.nonzero(owners == cp_rank).flatten().flip(0)
    dispatched = torch.cat((local_rows, torch.tensor([-1])))
    pairs = [
        _impl._local_position_pairs(dispatched[None], positions)
        for positions in packed.positions_by_sequence
    ]

    def run(is_cp: bool, *, dedup_enabled: bool = True):
        decoder = torch.nn.Parameter(
            decoder_weight.clone(),
            requires_grad=mode not in ("frozen", "head_only"),
        )
        head = _Head(head_weight)
        head.weight.requires_grad_(mode != "frozen")
        trainer = object.__new__(TrainerRank)
        trainer.runtime = SimpleNamespace(
            model=[
                SimpleNamespace(
                    output_layer=head,
                    vocab_size=vocab,
                    share_embeddings_and_output_weights=False,
                    _scale_logits=lambda value: value,
                )
            ]
        )
        reduce_shapes: list[tuple[int, ...]] = []
        orig_all_reduce = dist.all_reduce

        def spy_reduce(tensor, op=dist.ReduceOp.SUM, group=None, **kwargs):
            if tensor.is_floating_point():
                reduce_shapes.append(tuple(tensor.shape))
            return orig_all_reduce(tensor, op=op, group=group, **kwargs)

        with torch.set_grad_enabled(mode != "no_grad"):
            hidden = features @ decoder
            if is_cp:
                hidden = torch.cat(
                    (hidden[local_rows], hidden.new_zeros((1, hidden_dim)))
                )
            trainer._decoder_hidden = lambda _: hidden
            trainer._gather_sequence_parallel_hidden = lambda value: value
            prepared = SimpleNamespace(
                positions_by_item=(
                    tuple(pair[0] for pair in pairs)
                    if is_cp
                    else packed.positions_by_sequence
                ),
                source_positions_by_item=(
                    tuple(pair[1] for pair in pairs)
                    if is_cp
                    else tuple(
                        torch.arange(int(r.input_tokens.numel())) for r in requests
                    )
                ),
                context_parallel_group=cp_group if is_cp else None,
                token_uids=dispatched[None] if is_cp else None,
                global_positions_by_item=packed.positions_by_sequence,
                packed_token_count=n_packed,
            )
            with pytest.MonkeyPatch.context() as mp_reduce:
                if is_cp:
                    mp_reduce.setattr(dist, "all_reduce", spy_reduce)
                if not dedup_enabled:
                    mp_reduce.setattr(
                        _impl, "_has_shared_labelled_positions", lambda *a, **k: False
                    )
                outputs = trainer._forward_packed(
                    [trainer._forward_item(r) for r in requests],
                    prepared,
                )
            w_rng = torch.Generator().manual_seed(93)
            loss = torch.zeros((), dtype=torch.float32)
            for out in outputs:
                assert out.target_logprobs is not None
                w = torch.randn(out.target_logprobs.shape, generator=w_rng)
                loss = loss - (w * out.target_logprobs).sum()
                if out.top_k is not None:
                    tw = torch.randn(out.top_k.logprobs.shape, generator=w_rng)
                    loss = loss - (tw * out.top_k.logprobs).sum()
                if out.logits is not None:
                    lw = torch.randn(out.logits.shape, generator=w_rng)
                    loss = loss + (lw * out.logits).mean()
                if out.hidden_states is not None:
                    hw = torch.randn(out.hidden_states.shape, generator=w_rng)
                    loss = loss + (hw * out.hidden_states).mean()
            if mode not in ("frozen", "no_grad"):
                loss.backward()
        return outputs, decoder.grad, head.weight.grad, reduce_shapes

    ref_outs, ref_dec_grad, ref_head_grad, _ = run(False)
    cp_base_outs, cp_base_dec_grad, cp_base_head_grad, base_reduce_shapes = run(
        True, dedup_enabled=False
    )
    cp_outs, cp_dec_grad, cp_head_grad, reduce_shapes = run(True, dedup_enabled=True)

    # In target-only modes, ONE single fused all_reduce replaces per-item all_reduces!
    if mode in ("targets", "head_only", "frozen", "no_grad"):
        assert len(base_reduce_shapes) == len(requests)
        assert len(reduce_shapes) == 1
        total_logical = sum(int(r.target_tokens.numel()) for r in requests)
        assert reduce_shapes[0][0] < total_logical

    for cp_out, cp_base, ref_out in zip(cp_outs, cp_base_outs, ref_outs, strict=True):
        assert (
            cp_out.target_logprobs is not None
            and cp_base.target_logprobs is not None
            and ref_out.target_logprobs is not None
        )
        # Bit-exact vs unfused CP (same per-rank matmul chunk shapes).
        assert torch.equal(cp_out.target_logprobs, cp_base.target_logprobs)
        torch.testing.assert_close(
            cp_out.target_logprobs, ref_out.target_logprobs, rtol=1e-6, atol=1e-6
        )
        assert (
            cp_out.target_logprobs.requires_grad
            == cp_base.target_logprobs.requires_grad
            == ref_out.target_logprobs.requires_grad
        )
        if ref_out.top_k is not None:
            assert cp_out.top_k is not None and cp_base.top_k is not None
            assert torch.equal(cp_out.top_k.logprobs, cp_base.top_k.logprobs)
            assert torch.equal(cp_out.top_k.tokens, cp_base.top_k.tokens)
            torch.testing.assert_close(
                cp_out.top_k.logprobs, ref_out.top_k.logprobs, rtol=1e-6, atol=1e-6
            )
            assert torch.equal(cp_out.top_k.tokens, ref_out.top_k.tokens)
        if ref_out.logits is not None:
            assert cp_out.logits is not None and cp_base.logits is not None
            assert torch.equal(cp_out.logits, cp_base.logits)
            torch.testing.assert_close(
                cp_out.logits, ref_out.logits, rtol=1e-6, atol=1e-6
            )
        if ref_out.hidden_states is not None:
            assert (
                cp_out.hidden_states is not None and cp_base.hidden_states is not None
            )
            assert torch.equal(cp_out.hidden_states, cp_base.hidden_states)
            torch.testing.assert_close(
                cp_out.hidden_states, ref_out.hidden_states, rtol=1e-6, atol=1e-6
            )

    if mode in ("frozen", "no_grad"):
        assert cp_dec_grad is None and cp_head_grad is None
        return

    for cp_g, cp_base_g, ref_g in (
        (cp_dec_grad, cp_base_dec_grad, ref_dec_grad),
        (cp_head_grad, cp_base_head_grad, ref_head_grad),
    ):
        if ref_g is None:
            assert cp_g is None and cp_base_g is None
        else:
            if cp_g is not None and cp_base_g is not None:
                torch.testing.assert_close(cp_g, cp_base_g, rtol=1e-5, atol=1e-5)
            summed = torch.zeros_like(ref_g) if cp_g is None else cp_g.clone()
            dist.all_reduce(summed, group=cp_group)
            torch.testing.assert_close(summed, ref_g, rtol=1e-5, atol=1e-5)
