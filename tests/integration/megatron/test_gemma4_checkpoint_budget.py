"""Run via torchrun --standalone --nproc-per-node=4 -m
tests.integration.megatron.test_gemma4_checkpoint_budget E4B /tmp/measure.
Use a fresh process per compile setting (eager first), on the same host.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import pytest
import torch
import torch.distributed as dist

from art.megatron.training.gemma4_checkpoint import (
    Gemma4Budget,
    install_gemma4_checkpoint,
)

# Exercise asymmetric CP stages and both divisible and ragged projection
# widths before measurement. These are disjoint from the Moby sweep.
_WARM = (
    [17217, 21698],
    [3211, 3123, 3759, 2473, 3123, 3621, 2815, 3123],
    [5901, 4293, 4907, 6331, 7177],
    [14021, 16537, 13859, 12731],
)

# Same packed segment vectors as the Moby sweep.
_UNSEEN = (
    [18448, 23532],
    [5330, 5493, 3981, 4915, 5474],
    [9699, 11079, 10341],
    [6557, 6921, 7392, 7039, 6677, 7200],
    [4938, 5208, 4477, 3917],
    [6659, 5917, 6790, 7842, 5898, 8021, 6147],
    [3353, 3070, 3466, 2830, 3116, 2714, 2666, 3515],
    [7572, 6028, 5539],
    [5930, 5728, 7281, 5234, 7432, 5894],
    [8133, 10540, 10653, 11623, 8719],
)


def _inputs(model, bundle, lengths):
    from tests.integration.megatron.test_gemma4_edge_parity import _inputs as packed

    inputs, selection = packed(bundle, lengths, 128)
    if bundle.handler.key == "gemma4_dense":
        bias = inputs.pop("extra_block_kwargs")["attention_bias"]
        if dist.get_world_size() == 1:
            from art.megatron.prefix_tree_state import create_prefix_tree_state

            bias = create_prefix_tree_state(
                bias.group_ids,
                bias.parent_ids,
                input_pos=inputs["position_ids"],
                target_device=inputs["input_ids"].device,
                sliding_windows=(1024,),
                attention_head_dim=256,
            )
        inputs.update(bundle.handler.get_forward_kwargs(model, attention_bias=bias))
    return inputs, selection


def _fill_pool(model, slots: int, hot: int, slot_bytes: int, gradient_bytes: int):
    """Populate r32 slots and hold the remaining trainer budgets through backward."""
    from art.megatron.lora import LoRA, LoRASlotRef

    sites = [m for m in model.modules() if isinstance(m, LoRA)]
    assert 0 < hot <= slots and sites and slot_bytes > 0 and gradient_bytes > 0
    # Original parameters are the active slot.
    for site in sites:
        weights = {
            site._expected_weight_keys("lora_A")[0]: site.A_T.detach().T,
            site._expected_weight_keys("lora_B")[0]: site.B_T.detach().T,
        }
        for i in range(1, slots):
            assert site.load_lora_slot(
                LoRASlotRef("lora", str(i)), weights, alpha=32, requires_grad=False
            )
    numel = sum(m.A_T.numel() + m.B_T.numel() for m in sites)
    shard = (numel + dist.get_world_size() - 1) // dist.get_world_size()
    master_m_v = torch.zeros((hot, 3, shard), device="cuda", dtype=torch.float32)
    # The certified slot budget includes the hot states. Charge headroom in
    # the geometry estimate, e.g. for tied projections, without double counting.
    slack = max(0, slot_bytes - master_m_v.nbytes - slots * numel * 2)
    return (
        master_m_v,
        torch.zeros(slack, device="cuda", dtype=torch.uint8),
        torch.zeros(gradient_bytes, device="cuda", dtype=torch.uint8),
    )


def _image_tail(model, inputs, length, sidecar):
    from art.megatron.context_parallel.core_attention import (
        prepare_vision_sliding_masks,
    )
    from tests.integration.megatron.test_gemma4_vision_parity import _sample

    pos = inputs["position_ids"].flatten()
    device = pos.device
    image, _ = _sample(sidecar.image_processor, 1120, (1024, 1024))
    features = sidecar.encode_images([image], device=device, dtype=torch.float32)[
        image.sha256
    ]
    # Two adjacent images near the end of a single maximum-length segment.
    spans = torch.zeros((1, length), dtype=torch.int32)
    ids = inputs["input_ids"]
    end = length - 256
    for i in (1, 2):
        start = end - image.num_tokens
        spans[0, start:end] = i
        ids[0, (pos >= start) & (pos < end)] = sidecar.image_token_id
        ids[0, pos == start - 1] = sidecar.vision_start_token_id
        ids[0, pos == end] = sidecar.vision_end_token_id
        end = start - 2
    hidden = model.embedding(
        input_ids=ids.masked_fill(ids == sidecar.image_token_id, 0), position_ids=None
    )
    for i in (1, 2):
        rows = torch.where(spans[0, pos.cpu()] == i)[0].to(device)
        offset = torch.where(spans[0] == i)[0][0].item()
        hidden = hidden.index_copy(
            0, rows, features[pos[rows] - offset].to(hidden.dtype)[:, None]
        )
    inputs["decoder_input"] = hidden
    if sidecar.use_vision_bidirectional_sliding_attention:
        prepare_vision_sliding_masks(
            inputs["extra_block_kwargs"]["attention_bias"], spans, pos[None], device
        )


def _measure(model, bundle, lengths, reference, write_reference, sidecar=None):
    import pynvml  # ty: ignore[unresolved-import]  # CUDA runtime only
    from torch._dynamo.callback import callback_handler

    from art.megatron.selective_lm_head import forward_token_logits
    from art.trainer_rank._telemetry import _compile_identity

    device = torch.cuda.current_device()
    handle = pynvml.nvmlDeviceGetHandleByUUID(
        str(torch.cuda.get_device_properties(device).uuid)
    )
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    minimum = info.free
    done = threading.Event()

    def sample():
        nonlocal minimum
        while not done.wait(0.01):
            minimum = min(minimum, pynvml.nvmlDeviceGetMemoryInfo(handle).free)

    events: Counter[str] = Counter()

    def on_compile(event):
        if event.callback_trigger.name == "DYNAMO":
            events[_compile_identity(str(event.compile_id))[2]] += 1

    model.zero_grad(set_to_none=True)
    callback_handler.register_start_callback(on_compile)
    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        inputs, selection = _inputs(model, bundle, lengths)
        if sidecar is not None:
            _image_tail(model, inputs, sum(lengths), sidecar)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        logits = forward_token_logits(model, selection=selection, forward_kwargs=inputs)
        loss = logits[:, ::1024].float().square().mean(dim=-1).sum()
        torch.cuda.synchronize()
        forward = time.perf_counter() - start
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        callback_handler.remove_start_callback(on_compile)
        done.set()
        monitor.join()
    controller = getattr(model.decoder, "_art_gemma4_checkpoint", None)
    assert torch.isfinite(loss)
    record = dict(
        elapsed=elapsed,
        backward=elapsed - forward,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        free=minimum / 2**30,
        reserve=minimum / info.total,
        loss=loss.item(),
        kept=controller.last_retained if controller else 0,
        graphs=events["new_graph"],
        recompiles=events["recompile"],
    )
    if reference is not None:
        gradients = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, name
                gradients[name] = p.grad.detach().cpu()
        if write_reference:
            torch.save((record["loss"], gradients), reference)
        ref_loss, ref = torch.load(reference, weights_only=True, mmap=True)
        assert ref.keys() == gradients.keys()
        record["loss_diff"] = abs(ref_loss - record["loss"])
        record["grad_diff"] = max(
            (ref[k].float() - g.float()).abs().max().item()
            for k, g in gradients.items()
        )
        assert all(torch.isfinite(g).all() for g in gradients.values())
    return record


def _run(
    size: str,
    directory: Path,
    *,
    unseen: bool,
    smoke: bool,
    stress: list[int] | None,
    graphs: bool,
):
    import pynvml  # ty: ignore[unresolved-import]  # CUDA runtime only

    from art.megatron.lora import LoRA
    from art.megatron.provider import get_provider_bundle
    from art.megatron.training.compile import configure_training_compile
    from art.megatron.training.model_chunks import unwrap_language_model
    from tests.integration.megatron.test_gemma4_edge_parity import _perturb

    directory.mkdir(parents=True, exist_ok=True)
    if smoke:
        torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    pynvml.nvmlInit()
    cp, rank = dist.get_world_size(), dist.get_rank()
    os.environ["ART_MEGATRON_CONTEXT_PARALLEL_SIZE"] = str(cp)
    os.environ["ART_GEMMA4_SELECTIVE_AC"] = "1" if stress else "0"
    bundle = get_provider_bundle(f"google/gemma-4-{size}-it")
    provider = bundle.provider
    chunks = provider.provide_distributed_model(
        wrap_with_ddp=False, init_model_with_meta_device=True
    )
    model = unwrap_language_model(chunks[0]).train().requires_grad_(False)
    bundle.handler.apply_lora_adapters(
        chunks,
        provider,
        target_modules=list(bundle.spec.default_target_modules),
        rank=32,
        alpha=32,
    )
    bundle.handler.install_preprocess_patch(chunks)
    _perturb({n: m for n, m in model.named_modules() if isinstance(m, LoRA)})
    compiled = configure_training_compile(
        model=chunks, provider=provider, provider_bundle=bundle
    )
    if graphs or unseen:
        assert compiled, "Graph qualification requires compiled transformer layers"
    if stress:
        from art.megatron.vision import load_vision_sidecar

        length, slots, hot, slot_bytes, gradient_bytes = stress
        assert cp > 1 and length in (131072, 262144)
        sidecar = load_vision_sidecar(
            f"google/gemma-4-{size}-it",
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        assert sidecar is not None
        state = _fill_pool(model, slots, hot, slot_bytes, gradient_bytes)
        result = _measure(model, bundle, [length], None, False, sidecar)
        result.update(
            staged_bytes=state[2].nbytes,
            slot_padding_bytes=state[1].nbytes,
            hot_bytes=state[0].nbytes,
        )
        stress_ranks: list[Any] = [None] * cp
        dist.all_gather_object(stress_ranks, result)
        if rank == 0:
            print("G2 stress", json.dumps(stress_ranks), flush=True)
        # Drop the multi-GiB pool and any checkpoint closures while their
        # process groups are still alive. All measurements above are final.
        del state, sidecar, model, chunks
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier()
        pynvml.nvmlShutdown()
        dist.destroy_process_group()
        assert all(r["reserve"] >= 0.1 for r in stress_ranks)
        return
    repeatability = {"grad_diff": 0.0, "loss_diff": 0.0}
    graph_misses = []
    for selective in (False, True):
        if selective:
            os.environ["ART_GEMMA4_SELECTIVE_AC"] = "1"
            install_gemma4_checkpoint(
                model.decoder, edge=size == "E4B", compile_mlp=compiled
            )
        prefix = f"{size}-{cp}-{int(compiled)}-{int(selective)}"
        fixed = (
            [[2048] * 2]
            if smoke
            else [[8192] * 2, [8192] * 4, [7307, 6251, 8033, 9070, 7702]]
        )
        batches = [("warm", v, 0) for v in fixed]
        if not graphs:
            batches.extend(("fixed", v, i) for v in fixed for i in range(3))
        if smoke and selective:
            batches.append(("fallback", fixed[0], 0))
        if unseen or graphs:
            batches.extend(("warm", v, i) for i, v in enumerate(_WARM))
            batches.extend(("unseen", v, i) for i, v in enumerate(_UNSEEN))
            batches.extend(
                ("extent", v, i)
                for i, v in enumerate(([8177, 8831], [19577, 17813, 20610]))
            )
        for phase, lengths, rep in batches:
            ref = (
                directory / f"{size}-{cp}-{rank}-{sum(lengths)}.pt"
                if phase in {"fixed", "fallback"}
                else None
            )
            if phase == "fallback":
                model.decoder._art_gemma4_checkpoint.budget = Gemma4Budget(
                    1 << 50, 0, 0
                )
            result = _measure(
                model, bundle, lengths, ref, not compiled and not selective and rep == 0
            )
            ranks: list[Any] = [None] * cp
            dist.all_gather_object(ranks, result)
            if phase in {"unseen", "extent"} and any(
                r["graphs"] or r["recompiles"] for r in ranks
            ):
                graph_misses.append((prefix, phase, rep))
            if smoke and phase in {"fixed", "fallback"}:
                for key in repeatability:
                    maximum = max(r[key] for r in ranks)
                    if selective:
                        assert maximum <= repeatability[key], (
                            key,
                            maximum,
                            repeatability,
                        )
                        assert all(
                            (r["kept"] > 0) == (phase == "fixed")
                            and r["reserve"] >= 0.1
                            for r in ranks
                        )
                    else:
                        repeatability[key] = max(maximum, repeatability[key])
            if rank == 0:
                print(
                    "G2",
                    json.dumps(
                        dict(
                            cell=prefix,
                            phase=phase,
                            rep=rep,
                            lengths=lengths,
                            ranks=ranks,
                        )
                    ),
                    flush=True,
                )
    pynvml.nvmlShutdown()
    dist.destroy_process_group()
    if graphs:
        assert not graph_misses, graph_misses


@pytest.mark.gpu
def test_gemma4_checkpoint_budget(tmp_path):
    import subprocess
    import sys

    if not torch.cuda.is_available():
        pytest.skip("requires an H200 and the Gemma 4 E4B checkpoint")
    pytest.importorskip("megatron.bridge")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            "-m",
            "tests.integration.megatron.test_gemma4_checkpoint_budget",
            "E4B",
            str(tmp_path),
            "--smoke",
        ],
        env=dict(
            os.environ,
            ART_DISABLE_MEGATRON_COMPILE="1",
            CUDA_DEVICE_MAX_CONNECTIONS="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        ),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("E4B", "12B"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--unseen", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--stress",
        type=int,
        nargs=5,
        metavar=("CONTEXT", "SLOTS", "HOT", "SLOT_BYTES", "STAGED_GRAD_BYTES"),
    )
    options = parser.parse_args()
    _run(
        options.size,
        options.directory,
        unseen=options.unseen,
        smoke=options.smoke,
        stress=options.stress,
        graphs=options.graphs,
    )
