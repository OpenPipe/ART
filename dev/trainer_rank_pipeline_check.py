"""Native TrainerRank PP parity check. Run both commands in the Megatron env.

    torchrun --standalone --nproc-per-node=1 dev/trainer_rank_pipeline_check.py /tmp/pp-reference
    torchrun --standalone --nproc-per-node=2 dev/trainer_rank_pipeline_check.py /tmp/pp-reference

The single-stage run saves the initial adapters and reference results. Each
pipeline stage checks its own global layer keys and the replicated custom head.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import os
from pathlib import Path

import torch
import torch.distributed as dist
from trainer_rank_support import load_random_checkpoints

from art.trainer_rank import (
    AdamParams,
    ForwardInput,
    MaterializedCheckpoint,
    TrainerRank,
)


def check(rank: TrainerRank, names: tuple[str, ...], path: Path) -> None:
    heads = {
        name: rank.parameter(
            "score",
            lambda: torch.linspace(-0.25, 0.25, rank.hidden_size, device=rank.device),
            checkpoint=name,
        )
        for name in names
    }
    lengths = (101, 37, 63, 57, 9)
    examples = [
        ForwardInput(
            input_tokens=torch.arange(n) + i * 256,
            target_tokens=(torch.arange(n) + i * 256 + 1) % 1024,
            hidden_states=True,
            checkpoint=names[i % 2],
        )
        for i, n in enumerate(lengths)
    ]
    outputs = {}

    def loss(i, output):
        slot = output.checkpoint
        assert slot == examples[i].checkpoint
        x = output.hidden_states.float()
        y = output.target_logprobs.float()
        assert x.shape == (lengths[i], rank.hidden_size) and y.shape == (lengths[i],)
        outputs[i] = (x.detach().cpu(), y.detach().cpu())
        return ((x * heads[slot]).mean(-1).square() - y).sum() / sum(lengths)

    rank.zero_grad()
    first = rank.dp_rank_forward(examples[:1], no_grad=True)[0]
    assert not first.hidden_states.requires_grad
    # Both stages evaluate the caller loss. Combine two outstanding forwards,
    # then accumulate another backward via the microbatch API.
    first_two = rank.dp_rank_forward(examples[:2])
    third = rank.dp_rank_forward(examples[2:3])
    torch.testing.assert_close(
        first.hidden_states, first_two[0].hidden_states, rtol=0.02, atol=0.02
    )
    sum(loss(i, x) for i, x in enumerate([*first_two, *third])).backward()
    for batch in rank.forward_micro_batches(examples[3:]):
        sum(
            loss(i + 3, x) for i, x in zip(batch.indices, batch.outputs, strict=True)
        ).backward()

    tokens = torch.tensor(sum(len(x) for x, _ in outputs.values()), device=rank.device)
    rank.dp_reduce(tokens)
    assert tokens.item() == sum(lengths)
    params = {}
    for name in names:
        keys = [keys[0] for keys in rank._local_parameter_key_groups(name)] + ["score"]
        assert len(keys) == len(set(keys)), f"duplicate parameter in {name}"
        for key, p in zip(keys, rank._checkpoint_slots[name].params, strict=True):
            params[name, key] = p
    before = {k: p.detach().cpu().float().clone() for k, p in params.items()}
    grads = {}
    for key, p in params.items():
        assert p.grad is not None, key
        grads[key] = p.grad.detach().cpu().float().clone()
    for name in names:
        assert grads[name, "score"].count_nonzero()
        assert any(
            g.count_nonzero()
            for (n, key), g in grads.items()
            if n == name and key != "score"
        )
    metrics = rank.optim_step(
        params=AdamParams(learning_rate=0.001, grad_clip_norm=0.1, weight_decay=0)
    )
    assert metrics["update_successful"]
    updates = {k: p.detach().cpu().float() - before[k] for k, p in params.items()}
    norms = {name: metrics[f"grad_norm/{name}"] for name in names}
    ref = path / "reference.pt"
    if dist.get_world_size() == 1:
        torch.save(
            dict(outputs=outputs, grads=grads, updates=updates, norms=norms), ref
        )
        print(f"PP=1 parameters={len(params)} reference={ref}", flush=True)
        return
    expected = torch.load(ref, weights_only=True, map_location="cpu")
    seen: list[list[tuple[str, str]]] = [[] for _ in range(dist.get_world_size())]
    dist.all_gather_object(seen, list(params))
    # A union alone would hide a decoder parameter duplicated across stages.
    owners = Counter(key for stage in seen for key in stage)
    assert owners.keys() == expected["grads"].keys()
    for key, count in owners.items():
        assert count == (len(seen) if key[1] == "score" else 1), (key, count)
    torch.testing.assert_close(outputs, expected["outputs"], rtol=0.02, atol=0.02)
    torch.testing.assert_close(norms, expected["norms"], rtol=0.02, atol=1e-5)
    peaks = {
        "outputs": max(
            (x - y).abs().max().item()
            for i, pair in outputs.items()
            for x, y in zip(pair, expected["outputs"][i], strict=True)
        ),
        "norms": max(abs(norms[n] - expected["norms"][n]) for n in names),
    }
    for field, values, atol in (("grads", grads, 1e-5), ("updates", updates, 1e-4)):
        target = {k: expected[field][k] for k in params}
        torch.testing.assert_close(values, target, rtol=0.02, atol=atol)
        peaks[field] = max(
            (x - target[k]).abs().max().item() for k, x in values.items()
        )
    print(
        f"PP={len(seen)} rank={dist.get_rank()} parameters={len(params)} "
        f"max_abs_error={peaks}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()
    size = int(os.environ["WORLD_SIZE"])
    assert size in (1, 2)
    for k, v in {
        "TENSOR_MODEL": 1,
        "EXPERT_MODEL": 1,
        "EXPERT_TENSOR_MODEL": 1,
        "CONTEXT": 1,
        "PIPELINE_MODEL": size,
    }.items():
        os.environ[f"ART_MEGATRON_{k}_PARALLEL_SIZE"] = str(v)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    try:
        from art.megatron.train import build_training_runtime

        torch.manual_seed(1234)
        runtime = build_training_runtime(
            model_identifier=args.model,
            provider_configure=lambda provider: setattr(provider, "num_layers", 4),
        )
        for chunk in runtime.model:
            chunk.eval()
        rank = TrainerRank(runtime)
        if size == 1:
            args.path.mkdir(parents=True, exist_ok=True)
            names = load_random_checkpoints(runtime, rank, 2, base_model=args.model)
            for name in names:
                rank.save_checkpoint(str(args.path / name), name)
            torch.save(names, args.path / "slots.pt")
        else:
            names = torch.load(args.path / "slots.pt", weights_only=True)
            for name in names:
                rank.load_checkpoint(
                    MaterializedCheckpoint(name, str(args.path / name))
                )
        check(rank, names, args.path)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
