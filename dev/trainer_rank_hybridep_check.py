"""Two-GPU HybridEP parity check. Run from the repo's Megatron environment.

    torchrun --standalone --nproc-per-node=2 dev/trainer_rank_hybridep_check.py reference /tmp/cp-oracle
    torchrun --standalone --nproc-per-node=2 dev/trainer_rank_hybridep_check.py check /tmp/cp-oracle

Both runs have EP=2 and the same local expert owners. The supported CP=2,
DP=1 run sees all requests on both ranks. The CP=1, DP=2 run shards them.
Each loss is a sum, normalized exactly once by the global source-token count.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist
from trainer_rank_support import load_random_checkpoints

from art.trainer_rank import (
    AdamParams,
    ForwardInput,
    TrainerRank,
    TrainerRankSlotStateError,
)


def check_buffer_growth(rank: TrainerRank, checkpoint: str) -> None:
    """Only rank 0 holds a live output. Only rank 1 needs the larger buffer."""
    from megatron.core.transformer.moe import fused_a2a

    def request(n):
        return ForwardInput(
            input_tokens=torch.arange(n) % 4000,
            hidden_states=True,
            checkpoint=checkpoint,
        )

    index = dist.get_rank()
    small = [] if index else [request(89)]
    held = rank.dp_rank_forward(small)
    assert len(held) == len(small)
    buffer = fused_a2a._hybrid_ep_buffer
    capacity = int(buffer.configurer.buffer_config.max_num_of_tokens_per_rank)
    rows = buffer._num_of_tokens_per_rank
    large = [request(capacity + 1)] if index else []
    try:
        rank.dp_rank_forward(large, no_grad=True)
    except TrainerRankSlotStateError as exc:
        assert "live backward graph" in str(exc)
    else:
        raise AssertionError("HybridEP grew a buffer while its graph was live")
    assert fused_a2a._hybrid_ep_buffer is buffer
    del buffer

    original = None
    if held:
        x = held[0].hidden_states
        assert x is not None
        original = x.detach()
        rank.backward(x.float().mean())
        del x
    del held
    rank.dp_reduce(torch.zeros((), device=rank.device))
    # Retry the same request, then return to the original communication
    # extent without replacing the larger allocation.
    outputs = rank.dp_rank_forward(large, no_grad=True)
    assert len(outputs) == len(large)
    grown = fused_a2a._hybrid_ep_buffer
    new_capacity = int(grown.configurer.buffer_config.max_num_of_tokens_per_rank)
    large_rows = grown._num_of_tokens_per_rank
    assert capacity < large_rows <= new_capacity
    repeated = rank.dp_rank_forward(small, no_grad=True)
    assert fused_a2a._hybrid_ep_buffer is grown
    assert grown._num_of_tokens_per_rank == rows
    if original is not None:
        torch.testing.assert_close(
            repeated[0].hidden_states, original, atol=0.05, rtol=0.05
        )
    print(
        f"rank={index} HybridEP capacity={capacity}->{new_capacity} "
        f"rows={rows}->{large_rows}->{rows} live growth rejected, retry and reuse passed",
        flush=True,
    )


def check(rank: TrainerRank, names: tuple[str, ...], *, reference: bool, path: Path):
    index = dist.get_rank()
    heads = {
        name: rank.parameter(
            "projection",
            lambda: torch.linspace(-0.2, 0.2, rank.hidden_size, device=rank.device),
            checkpoint=name,
        )
        for name in names
    }
    lengths = (89, 35, 61, 128, 39)
    total = sum(lengths)
    requests = [
        ForwardInput(
            input_tokens=(torch.arange(n) + i * 271) % 4000,
            hidden_states=True,
            checkpoint=names[i % 2],
        )
        for i, n in enumerate(lengths)
    ]
    results = {}

    def backward(indices, outputs):
        terms = []
        for i, out in zip(indices, outputs, strict=True):
            assert out.checkpoint == requests[i].checkpoint
            x = out.hidden_states.float()
            assert x.shape == (lengths[i], rank.hidden_size)
            results[i] = x.detach().cpu()
            terms.append((x * heads[out.checkpoint]).mean(dim=-1).square().sum())
        if terms:
            rank.backward(torch.stack(terms).sum() / total)

    rank.zero_grad()
    # Different slots and token counts, then no local work at all on rank one.
    for batch in ((0, 1), (2,)):
        ids = batch if reference else batch[index::2]
        inputs = [requests[i] for i in ids]
        frozen = rank.dp_rank_forward(inputs, no_grad=True)
        assert all(not out.hidden_states.requires_grad for out in frozen)
        backward(ids, rank.dp_rank_forward(inputs))
    for mb in rank.forward_micro_batches(requests[3:], yield_empty=True):
        backward([3 + i for i in mb.indices], mb.outputs)

    tokens = torch.tensor(sum(lengths[i] for i in results), device=rank.device)
    rank.dp_reduce(tokens)
    assert tokens.item() == total
    gathered: list[dict[int, torch.Tensor]] = [{}, {}]
    dist.all_gather_object(gathered, results)
    if reference:
        # A dictionary merge would hide a missing or incorrect CP replica.
        full, replica = gathered
        torch.testing.assert_close(full, replica, atol=0.05, rtol=0.05)
    else:
        full = {key: x for part in gathered for key, x in part.items()}
        assert sum(map(len, gathered)) == len(lengths)
    assert sorted(full) == list(range(len(lengths)))

    def snapshot():
        return {
            name: [
                p.detach().float().cpu().clone()
                for p in rank._checkpoint_slots[name].params
            ]
            for name in names
        }

    before = snapshot()
    grads = {}
    for name in names:
        params = rank._checkpoint_slots[name].params
        reduced = rank._reduce_dynamic_grads(params, scale_grads=1.0)
        grads[name] = [g.cpu() for g in reduced]

        def kind(p):
            if getattr(p, "_art_custom_checkpoint_param", False):
                return "head"
            return "dense" if getattr(p, "allreduce", True) else "expert"

        for category in ("expert", "head", "dense"):
            assert any(
                kind(p) == category and g.count_nonzero()
                for p, g in zip(params, reduced, strict=True)
            ), (name, category)
    metrics = rank.optim_step(
        params=AdamParams(learning_rate=0.001, weight_decay=0, grad_clip_norm=0)
    )
    assert metrics["update_successful"]
    after = snapshot()
    updates = {
        name: [p - q for p, q in zip(after[name], before[name], strict=True)]
        for name in names
    }
    record = dict(outputs=full, gradients=grads, updates=updates)
    file = path / f"expert-{index}.pt"
    if reference:
        path.mkdir(exist_ok=True, parents=True)
        torch.save(record, file)
        print(f"rank={index} CP reference saved to {file}", flush=True)
        return
    expected = torch.load(file, map_location="cpu", weights_only=True)
    # A different physical batch changes bf16 GEMM accumulation. Keep the
    # elementwise checks and report peak absolute errors for the run log.
    for key, atol in (("outputs", 0.05), ("gradients", 2e-5), ("updates", 2e-4)):
        actual = record[key]
        target = expected[key]
        torch.testing.assert_close(actual, target, atol=atol, rtol=0.05)
        peak = max(
            (x - y).abs().max().item()
            for name, value in actual.items()
            for x, y in (
                [(value, target[name])]
                if isinstance(value, torch.Tensor)
                else zip(value, target[name], strict=True)
            )
            if x.numel()
        )
        print(
            f"rank={index} {key} max_abs_error={peak:.6g} atol={atol} rtol=0.05",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "check"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    args = parser.parse_args()
    reference = args.mode == "reference"
    for name, value in {
        "EXPERT_MODEL_PARALLEL_SIZE": 2,
        "EXPERT_TENSOR_PARALLEL_SIZE": 1,
        "TENSOR_MODEL_PARALLEL_SIZE": 1,
        "PIPELINE_MODEL_PARALLEL_SIZE": 1,
        "CONTEXT_PARALLEL_SIZE": 2 if reference else 1,
    }.items():
        os.environ["ART_MEGATRON_" + name] = str(value)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        from art.megatron.train import build_training_runtime

        assert dist.get_world_size() == 2
        torch.manual_seed(1234)
        runtime = build_training_runtime(
            model_identifier=args.model,
            provider_configure=lambda p: setattr(p, "num_layers", 2),
        )
        for chunk in runtime.model:
            chunk.eval()
        rank = TrainerRank(runtime)
        shape = rank._parallel_shape
        topology = rank._topology()
        assert (shape.tp, shape.ep, shape.etp, topology.pp) == (1, 2, 1, 1)
        assert (topology.cp, topology.dp) == ((2, 1) if reference else (1, 2))
        assert (rank._expert_schedule is None) == reference
        print(
            f"rank={dist.get_rank()} {torch.cuda.get_device_name()} {shape} DP={topology.dp}",
            flush=True,
        )
        slots = load_random_checkpoints(runtime, rank, 2, base_model=args.model)
        check(rank, slots, reference=reference, path=args.path)
        if not reference:
            check_buffer_growth(rank, slots[0])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
