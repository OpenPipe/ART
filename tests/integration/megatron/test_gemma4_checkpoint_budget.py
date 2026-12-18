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
import torch.nn.functional as F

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


def _inputs(model, bundle, lengths, tokens=None):
    from tests.integration.megatron.test_gemma4_edge_parity import _inputs as packed

    inputs, selection = packed(bundle, lengths, 128, tokens=tokens)
    if bundle.handler.key in {"gemma4_dense", "gemma4_moe"}:
        bias = inputs.pop("extra_block_kwargs")["attention_bias"]
        if bundle.handler.key == "gemma4_moe":
            from art.megatron.train import (
                _ensure_hybridep_capacity,
                _set_hybridep_token_count,
            )

            rows = max(bias.rank_plan.token_layout_index.token_counts_by_rank)
            _ensure_hybridep_capacity(
                bundle,
                packed_sequence_length=sum(lengths),
                context_parallel_size=dist.get_world_size(),
                required_capacity=rows,
            )
            _set_hybridep_token_count(rows)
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


@torch.no_grad()
def _replay_routes(model, bundle, lengths, path, *, record):
    """Record the eager top-k once per rank and vector, outside the timer."""
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    from art.megatron.selective_lm_head import forward_token_logits

    RouterReplay.clear_global_indices()
    if record:
        inputs, selection = _inputs(model, bundle, lengths)
        RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)
        forward_token_logits(model, selection=selection, forward_kwargs=inputs)
        indices = RouterReplay.get_recorded_data()
        assert len(indices) == len(model.decoder.layers)
        torch.save([x.cpu() for x in indices], path)
        RouterReplay.clear_global_indices()
    routes = torch.load(path, weights_only=True, map_location="cuda")
    RouterReplay.set_replay_data(routes)
    RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)


def _absolute_indices(inputs):
    """Map local query rows back to packed positions, including CP padding."""
    ids = inputs["input_ids"]
    absolute = torch.full((ids.numel(),), -1, dtype=torch.long)
    if dist.get_world_size() == 1:
        absolute[:] = torch.arange(ids.numel())
    else:
        plan = inputs["extra_block_kwargs"]["attention_bias"].rank_plan
        for start, end, offset in plan.token_layout_index.ownership_ranges_by_rank[
            plan.rank
        ]:
            absolute[offset : offset + end - start] = torch.arange(start, end)
    return absolute


def _probe_labels(inputs, selection, lengths):
    # Recover the next token even if the successor sits on another CP
    # rank. Mask final tokens at every segment boundary and padding rows.
    ids = inputs["input_ids"].flatten()
    absolute = _absolute_indices(inputs).to(ids.device)
    valid = absolute >= 0
    tokens = ids.new_full((sum(lengths) + 1,), -100)
    tokens[absolute[valid]] = ids[valid]
    dist.all_reduce(tokens, op=dist.ReduceOp.MAX)
    tokens[0] = -100
    tokens[torch.tensor(lengths, device=ids.device).cumsum(0)] = -100
    return tokens[absolute[selection.flat_indices] + 1].long()


def _rollout_inputs(model, bundle, lengths, rollout):
    """Replay an actual CISPO group with shifted targets and masked prompts."""
    from art.loss import AlignedLossInputs
    from art.megatron.selective_lm_head import LmHeadTokenSelection

    if "tokens" in rollout:
        from art.megatron.context_parallel import ParallelTopology
        from art.megatron.training.microbatches import _prepare_rl_cp_micro_full

        batch = _prepare_rl_cp_micro_full(
            rollout,
            device=torch.device("cuda", torch.cuda.current_device()),
            topology=ParallelTopology(cp=dist.get_world_size()),
            provider=bundle.provider,
            model_support_handler=bundle.handler,
            trace_token_uids=False,
            ref_logprobs=None,
        )
        t = batch.tensors
        inputs = dict(
            input_ids=t.tokens,
            position_ids=t.input_pos,
            attention_mask=None,
            extra_block_kwargs={"attention_bias": batch.attention_state},
        )
        if bundle.handler.key == "gemma4_dense":
            inputs.update(
                bundle.handler.get_forward_kwargs(
                    model, attention_bias=batch.attention_state
                )
            )
        selection = t.lm_head_selection
        compact = selection.compact_loss_inputs(t)
        aligned = AlignedLossInputs(
            **{
                name: getattr(compact, name).flatten()
                for name in (
                    "assistant_mask",
                    "old_logprobs",
                    "advantages",
                    "weights",
                    "group_ids",
                )
            }
        )
        return inputs, selection, selection.select(t.labels).flatten(), aligned

    prompt, samples = rollout["prompt"], rollout["samples"][: len(lengths)]
    assert prompt and prompt[0] == 2 and samples
    assert all(len(s["ids"]) == len(s["logp"]) > 0 for s in samples)
    tokens = torch.cat([torch.tensor(prompt + s["ids"][:-1]) for s in samples])[None]
    inputs, _ = _inputs(model, bundle, lengths, tokens=tokens)
    ids = inputs["input_ids"]
    # Map the sparse completion targets to the same CP ownership as the
    # inputs, even for non-monotone chunks or a split inside a completion.
    absolute = _absolute_indices(inputs)
    targets = torch.full((tokens.numel() + 1,), -100, dtype=torch.long)
    old = torch.zeros_like(targets, dtype=torch.float32)
    advantages = torch.zeros_like(old)
    offset = len(prompt) - 1
    for sample, length in zip(samples, lengths, strict=True):
        span = slice(offset, offset + len(sample["ids"]))
        targets[span] = torch.tensor(sample["ids"])
        old[span] = torch.tensor(sample["logp"])
        advantages[span] = sample["adv"]
        offset += length
    rows = torch.where(targets[absolute] != -100)[0]
    # Ranks without targets still participate in all backward collectives.
    if not rows.numel():
        rows = torch.zeros(1, dtype=torch.long)
    indices = absolute[rows]
    labels = targets[indices].to(ids.device)
    aligned = AlignedLossInputs(
        assistant_mask=labels != -100,
        old_logprobs=old[indices].to(ids.device),
        advantages=advantages[indices].to(ids.device),
        weights=torch.ones_like(labels, dtype=torch.float32),
        group_ids=torch.zeros_like(labels),
    )
    selection = LmHeadTokenSelection(
        full_shape=tuple(ids.shape), flat_indices=rows.to(ids.device)
    )
    return inputs, selection, labels, aligned


def _score_metrics(logits, ref, labels, aligned):
    # Do not materialize several full FP64 vocab tensors for thousands of
    # completions on one rank. These comparisons are outside the timed step.
    values = logits.new_zeros(12, dtype=torch.float64)
    largest = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, len(labels), 128):
        chunk = slice(start, start + 128)
        valid = (
            labels[chunk] != -100 if aligned is None else aligned.assistant_mask[chunk]
        )
        scores = logits.detach()[chunk]
        saved = ref[chunk].to(logits.device)
        if scores.numel():
            largest = torch.maximum(
                largest, (scores.float() - saved.float()).abs().max()
            )
        cur = scores[valid].double()
        if not cur.numel():
            continue
        base = saved[valid].double()
        target = labels[chunk][valid]
        ce = F.cross_entropy(cur, target, reduction="none")
        baseline = F.cross_entropy(base, target, reduction="none")
        delta = (
            -ce - aligned.old_logprobs[chunk][valid]
            if aligned is not None
            else torch.zeros_like(ce)
        )
        kl = F.kl_div(
            cur.log_softmax(-1), base.log_softmax(-1), log_target=True, reduction="sum"
        )
        values += torch.stack(
            [
                valid.sum(),
                ce.sum(),
                baseline.sum(),
                kl,
                delta.square().sum() / 2,
                (delta.expm1() - delta).sum(),
                cur.square().sum(),
                base.square().sum(),
                (cur - base).square().sum(),
                (cur * base).sum(),
                delta.sum(),
                delta.abs().sum(),
            ]
        )
    dist.all_reduce(values)
    n, c, b, kl_sum, k2, k3, x, y, diff, dot, signed, absolute = values.tolist()
    metrics = dict(
        ce=c / n,
        ce_diff=abs(c - b) / n,
        kl=kl_sum / n,
        logit_max=largest.item(),
        logit_cos=min(1.0, max(-1.0, dot / (x * y) ** 0.5)),
        logit_rel_l2=(diff / y) ** 0.5,
    )
    if aligned is not None:
        metrics.update(
            completion_tokens=n,
            sampler_k2=k2 / n,
            sampler_k3=k3 / n,
            sampler_signed=signed / n,
            sampler_mae=absolute / n,
        )
    return metrics


def _fill_pool(model, slots: int, hot: int, slot_bytes: int, gradient_bytes: int):
    """Populate r32 slots and hold the remaining trainer budgets through backward."""
    from art.megatron.lora import LoRA, LoRASlotRef, lora_factor_view

    sites = [m for m in model.modules() if isinstance(m, LoRA)]
    assert 0 < hot <= slots and sites and slot_bytes > 0 and gradient_bytes > 0
    # Original parameters are the active slot.
    for site in sites:
        weights = {
            key: lora_factor_view(factor.detach(), i if site.is_expert else None).T
            for suffix, factor in (("lora_A", site.A_T), ("lora_B", site.B_T))
            for i, key in enumerate(site._expected_weight_keys(suffix))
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


def _measure(
    model,
    bundle,
    lengths,
    reference,
    write_reference,
    sidecar=None,
    rollout=None,
    *,
    profile=False,
):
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
        if rollout is None:
            inputs, selection = _inputs(model, bundle, lengths)
        else:
            from art.loss import loss_fn

            inputs, selection, labels, aligned = _rollout_inputs(
                model, bundle, lengths, rollout
            )
        if sidecar is not None:
            _image_tail(model, inputs, sum(lengths), sidecar)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        profiler = (
            torch.profiler.profile() if profile and dist.get_rank() == 0 else None
        )
        if profiler is not None:
            profiler.start()
        start = time.perf_counter()
        logits = forward_token_logits(model, selection=selection, forward_kwargs=inputs)
        if rollout is None:
            loss = logits[:, ::1024].float().square().mean(dim=-1).sum()
        else:
            logp = -F.cross_entropy(logits.float(), labels, reduction="none")
            loss = loss_fn(
                aligned,
                new_logprobs=logp,
                ref_logprobs=None,
                entropies=None,
                experimental_config={},
                reduction="sum",
            ).policy_loss
        torch.cuda.synchronize()
        forward = time.perf_counter() - start
        forward_peak = torch.cuda.max_memory_allocated() / 2**30
        forward_reserved = torch.cuda.max_memory_reserved() / 2**30
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if profiler is not None:
            profiler.stop()
            # One extra synchronized pass, excluded from all timing medians.
            # Preserve device kernel names and ATen operator attribution.
            from torch.autograd import DeviceType

            gpu, cpu = {}, {}
            for event in profiler.events():
                if event.device_type == DeviceType.CUDA:
                    entry = gpu.setdefault(event.name, [0, 0.0])
                    entry[0] += 1
                    entry[1] += event.device_time_total / 1000
                elif event.device_type == DeviceType.CPU:
                    entry = cpu.setdefault(event.name, [0, 0.0, 0.0])
                    entry[0] += 1
                    entry[1] += event.self_cpu_time_total / 1000
                    entry[2] += event.self_device_time_total / 1000
            print("G2PROF", json.dumps(dict(gpu=gpu, cpu=cpu)), flush=True)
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
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        forward_peak=forward_peak,
        forward_reserved=forward_reserved,
        free=minimum / 2**30,
        reserve=minimum / info.total,
        loss=loss.item(),
        kept=controller.last_retained if controller else 0,
        kept_mlp=controller.last_mlp_retained if controller else 0,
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
            scores = logits.detach().cpu()
            torch.save((record["loss"], gradients, scores), reference)
        ref_loss, ref, scores = torch.load(reference, weights_only=True, mmap=True)
        assert ref.keys() == gradients.keys()
        record["loss_diff"] = abs(ref_loss - record["loss"])
        record["grad_diff"] = max(
            (ref[k].float() - g.float()).abs().max().item()
            for k, g in gradients.items()
        )
        assert all(torch.isfinite(g).all() for g in gradients.values())
        if rollout is None:
            labels, aligned = _probe_labels(inputs, selection, lengths), None
        record.update(_score_metrics(logits, scores, labels, aligned))
        a, b = [
            torch.cat([d[k].flatten() for k in ref]).double() for d in (gradients, ref)
        ]
        record["grad_cos"] = F.cosine_similarity(a, b, dim=0).clamp(-1, 1).item()
        record["grad_rel_l2"] = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
        if rollout is not None:
            value = loss.detach().clone()
            dist.all_reduce(value)
            record["policy_loss"] = value.item() / record["completion_tokens"]
    return record


def _run(
    size: str,
    directory: Path,
    *,
    unseen: bool,
    smoke: bool,
    stress: list[int] | None,
    graphs: bool,
    rollout: Path | None,
    rollout_counts: list[int] | None,
    per_expert: bool,
    profile: bool,
):
    from art.megatron.lora import LoRA, LoraLayout
    from art.megatron.provider import finalize_provider_bundle, prepare_provider_bundle
    from art.megatron.training.compile import configure_training_compile
    from art.megatron.training.model_chunks import unwrap_language_model
    from tests.integration.megatron.test_gemma4_edge_parity import _perturb

    directory.mkdir(parents=True, exist_ok=True)
    cp, rank = dist.get_world_size(), dist.get_rank()
    os.environ["ART_MEGATRON_CONTEXT_PARALLEL_SIZE"] = str(cp)
    os.environ["ART_GEMMA4_SELECTIVE_AC"] = "1" if stress else "0"
    moe = size == "26B-A4B"
    if moe:
        assert cp == 4 and not rollout, "Use CP4 and fixed routes for 26B-A4B"
        os.environ["ART_MEGATRON_EXPERT_MODEL_PARALLEL_SIZE"] = str(cp)
    bundle = prepare_provider_bundle(f"google/gemma-4-{size}-it")
    provider = bundle.provider
    layout = None
    if moe and not per_expert:
        layout = LoraLayout(expert="shared_outer")
        provider._art_lora_layout = layout
        provider.moe_router_fusion = False
        provider.moe_enable_routing_replay = not stress
    finalize_provider_bundle(bundle)
    if per_expert:
        provider.moe_router_fusion = False
        provider.moe_enable_routing_replay = True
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
        **({"lora_layout": layout} if layout is not None else {}),
    )
    bundle.handler.install_preprocess_patch(chunks)
    adapters = {n: m for n, m in model.named_modules() if isinstance(m, LoRA)}
    _perturb(adapters)
    if moe:
        bundle.handler.zero_internal_padding_params(chunks)
    sample = None
    if rollout:
        if rollout.suffix == ".pt":
            assert cp > 1 and not rollout_counts
            sample = torch.load(rollout, weights_only=True, map_location="cpu")
            assert sample["tokens"].shape[0] == 1
        else:
            sample = json.loads(rollout.read_text())
        # Step zero of the sampler trace is a fresh, zero-delta adapter.
        with torch.no_grad():
            for site in adapters.values():
                site.B_T.zero_()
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
        assert all(r["reserve"] >= 0.1 for r in stress_ranks)
        return
    repeatability = {"grad_diff": 0.0, "loss_diff": 0.0}
    graph_misses = []
    parity_misses = []
    for selective in (False, True):
        if selective:
            os.environ["ART_GEMMA4_SELECTIVE_AC"] = "1"
            install_gemma4_checkpoint(
                model.decoder,
                edge=bundle.handler.key == "gemma4_edge",
            )
        prefix = f"{size}-{cp}-{int(compiled)}-{int(selective)}"
        fixed = (
            [[2048] * 2]
            if smoke
            else [[8192] * 2, [8192] * 4, [7307, 6251, 8033, 9070, 7702]]
        )
        if per_expert:
            # The separate per-expert control uses a single paired 16K batch.
            fixed = [[8192] * 2]
        if sample is not None and "tokens" in sample:
            fixed = [[sample["tokens"].numel()]]
        elif sample is not None:
            lengths = [
                len(sample["prompt"]) + len(s["ids"]) - 1 for s in sample["samples"]
            ]
            counts = rollout_counts or [len(lengths)]
            assert all(0 < n <= len(lengths) for n in counts)
            fixed = [lengths[:n] for n in counts]
        batches = [("warm", v, 0) for v in fixed]
        if not graphs:
            batches.extend(("fixed", v, i) for v in fixed for i in range(3))
        if smoke:
            # A different length used to switch the CP1 d512 kernel from
            # static to dynamic. Compare the same inputs again after it.
            batches.insert(2, ("warm", [4096] * 2, 0))
        if smoke and selective:
            batches.append(("fallback", fixed[0], 0))
        if unseen or graphs:
            batches.extend(("warm", v, i) for i, v in enumerate(_WARM))
            batches.extend(("unseen", v, i) for i, v in enumerate(_UNSEEN))
            batches.extend(
                ("extent", v, i)
                for i, v in enumerate(([8177, 8831], [19577, 17813, 20610]))
            )
        if profile and selective:
            batches.append(("profile", fixed[0], 0))
        for phase, lengths, rep in batches:
            if (
                moe
                and not graphs
                and phase in {"warm", "fixed", "profile"}
                and lengths in fixed
            ):
                _replay_routes(
                    model,
                    bundle,
                    lengths,
                    directory / f"routes-{rank}-{sum(lengths)}.pt",
                    record=not (compiled or selective) and phase == "warm",
                )
            elif moe:
                from megatron.core.transformer.moe.router_replay import RouterReplay

                RouterReplay.clear_global_indices()
                RouterReplay.clear_global_router_replay_action()
            ref = (
                directory
                / f"{size}-{cp}-{rank}-{sum(lengths)}-{'rl' if rollout else 'probe'}.pt"
                if phase in {"fixed", "fallback"}
                else None
            )
            if phase == "fallback":
                model.decoder._art_gemma4_checkpoint.budget = Gemma4Budget(
                    1 << 50, 0, 0
                )
            result = _measure(
                model,
                bundle,
                lengths,
                ref,
                not compiled and not selective and rep == 0,
                rollout=sample,
                profile=phase == "profile",
            )
            ranks: list[Any] = [None] * cp
            dist.all_gather_object(ranks, result)
            if phase in {"unseen", "extent"} and any(
                r["graphs"] or r["recompiles"] for r in ranks
            ):
                graph_misses.append((prefix, phase, rep))
            if (
                torch.are_deterministic_algorithms_enabled()
                and ref is not None
                and any(
                    r["grad_diff"]
                    or r["loss_diff"]
                    or r["logit_max"]
                    or r["ce_diff"]
                    or r["kl"]
                    for r in ranks
                )
            ):
                parity_misses.append((prefix, phase, sum(lengths), rep))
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
    if graphs or unseen:
        assert not graph_misses, graph_misses
    assert not parity_misses, parity_misses


@pytest.mark.gpu
def test_fused_gemma4_operators_match_eager():
    """Check both casts, the residual branch, and the saved backward state."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.gemma.modeling_gemma4 import _gemma4_rms_norm
    from megatron.core.activations import fast_gelu

    from art.megatron.training.compile import (
        _FrozenGemma4Norm,
        _Gemma4GeGLU,
        _Gemma4ValueNorm,
    )

    generator = torch.Generator(device="cuda").manual_seed(123)

    def random(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, generator=generator, device="cuda")

    def check(eager, candidate, x, *, residual):
        x.requires_grad_()
        # In a transformer layer the norm input already has a residual
        # gradient. Adding both norm terms before that gradient loses bits.
        v = x * 1
        y = eager(v)
        dy = random(*y.shape, dtype=y.dtype)
        dx = random(*x.shape, dtype=x.dtype)

        def grad(output):
            if residual:
                return torch.autograd.grad((output, v), x, (dy, dx), retain_graph=True)
            return torch.autograd.grad(output, x, dy, retain_graph=True)

        z = candidate(v)
        torch.testing.assert_close(z, y, rtol=0, atol=0)
        torch.testing.assert_close(grad(z), grad(y), rtol=0, atol=0)

    # More width/dtype combinations than a single production model uses.
    with torch._dynamo.config.patch(recompile_limit=32):
        for width in (256, 512, 1536, 2560, 2816, 3840):
            weight = random(width)
            for dtype in (torch.bfloat16, torch.float32):
                check(
                    lambda x, w=weight: _gemma4_rms_norm(x, w, 1e-6),
                    lambda x, w=weight: _FrozenGemma4Norm.apply(x, x, w, 1e-6),
                    random(891, width, dtype=dtype),
                    residual=True,
                )

        def value_norm(x):
            v = x.float()
            return (v / (v.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()).to(x.dtype)

        for width in (256, 512):
            for dtype in (torch.bfloat16, torch.float32):
                check(
                    value_norm,
                    lambda x: _Gemma4ValueNorm.apply(x, 1e-6),
                    random(891, width, dtype=dtype),
                    residual=False,
                )

        def geglu(x):
            gate, value = x.chunk(2, dim=-1)
            return fast_gelu(gate) * (value + 0.0)

        for n, width in ((71, 704), (768, 1536), (891, 15360)):
            check(geglu, _Gemma4GeGLU.apply, random(n, width * 2), residual=False)


@pytest.mark.gpu
def test_vision_compact_backward(monkeypatch, request):
    """Compare full and compact CP gathers with an image crossing a rank boundary."""
    from types import SimpleNamespace

    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", 1)) != 4:
        pytest.skip("run under torchrun --nproc-per-node=4")
    from megatron.core.transformer.enums import AttnMaskType
    from torch._dynamo import config as dynamo_config

    from art.megatron.context_parallel import core_attention as core
    from tests.integration.megatron.test_gemma4_vision_parity import _attention_state

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
        request.addfinalizer(dist.destroy_process_group)
    deterministic = torch.are_deterministic_algorithms_enabled()
    request.addfinalizer(lambda: torch.use_deterministic_algorithms(deterministic))
    torch.use_deterministic_algorithms(True)
    # Match the dynamic-shape policy installed by configure_training_compile.
    monkeypatch.setattr(dynamo_config, "assume_static_by_default", False)
    monkeypatch.setattr(dynamo_config, "force_parameter_static_shapes", False)
    config: Any = SimpleNamespace(
        tensor_model_parallel_size=1,
        kv_channels=256,
        num_attention_heads=4,
        num_query_groups=2,
        softmax_type="vanilla",
    )
    attention = core.ArtContextParallelCoreAttention(
        config, 1, AttnMaskType.causal, "self"
    )
    setattr(attention, "art_sliding_window", 1024)
    core.install_gemma4_attention_boundary(attention)
    spans = torch.zeros((1, 32768), dtype=torch.int32)
    spans[0, 3584:4704] = 1
    spans[0, 4704:5824] = 2
    compact, local = _attention_state(spans, 4, device, 256)
    assert ("vision", 1024) in compact.execution_cache.k_align_index_tensors
    monkeypatch.setattr(core, "_vision_key_indices", lambda *args: None)
    full, original = _attention_state(spans, 4, device, 256)
    assert torch.equal(local, original)
    generator = torch.Generator(device=device).manual_seed(123 + dist.get_rank())
    tensors = tuple(
        torch.randn(
            len(local),
            1,
            heads,
            256,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
            requires_grad=True,
        )
        for heads in (4, 2, 2)
    )

    def run(state):
        output = attention(*tensors, attention_mask=None, attention_bias=state)
        return output, *torch.autograd.grad(output.float().square().sum(), tensors)

    reference = run(full)
    actual = run(compact)
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["E2B", "E4B", "12B"])
def test_gemma4_checkpoint_budget(tmp_path, size):
    import subprocess
    import sys

    if not torch.cuda.is_available():
        pytest.skip("requires an H200 and the Gemma 4 checkpoint")
    pytest.importorskip("megatron.bridge")
    for disabled in ("1", "0"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=1",
                "-m",
                "tests.integration.megatron.test_gemma4_checkpoint_budget",
                size,
                str(tmp_path),
                "--smoke",
            ],
            env=dict(
                os.environ,
                ART_DISABLE_MEGATRON_COMPILE=disabled,
                CUDA_DEVICE_MAX_CONNECTIONS="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            ),
            check=True,
        )


if __name__ == "__main__":
    import pynvml  # ty: ignore[unresolved-import]  # CUDA runtime only

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("E2B", "E4B", "12B", "26B-A4B"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--unseen", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--rollout",
        type=Path,
        help="JSON group with prompt, samples (ids/logp/adv) or one packed .pt RL microbatch for CP>1",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile one extra rank-zero pass after timing",
    )
    parser.add_argument(
        "--per-expert",
        action="store_true",
        help="Run the 26B per-expert 16K control in a separate reference directory",
    )
    parser.add_argument(
        "--rollout-counts",
        type=int,
        nargs="+",
        help="Replay prefixes of a sampled group, e.g. 2 4 6 8",
    )
    parser.add_argument(
        "--stress",
        type=int,
        nargs=5,
        metavar=("CONTEXT", "SLOTS", "HOT", "SLOT_BYTES", "STAGED_GRAD_BYTES"),
    )
    options = parser.parse_args()
    deterministic = vars(options).pop("deterministic")
    if options.per_expert and (
        options.size != "26B-A4B" or options.stress or options.smoke or options.rollout
    ):
        parser.error("--per-expert requires 26B-A4B in fixed-vector or graph mode")
    if options.profile and (options.graphs or options.smoke or options.stress):
        parser.error("--profile requires timed vectors")
    if options.rollout_counts and not options.rollout:
        parser.error("--rollout-counts requires --rollout")
    if options.rollout and (
        options.smoke or options.graphs or options.unseen or options.stress
    ):
        parser.error("--rollout requires the fixed-vector mode")
    if options.smoke or deterministic or options.rollout:
        torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    pynvml.nvmlInit()
    try:
        _run(**vars(options))
        if options.size == "26B-A4B":
            from megatron.core.transformer.moe.router_replay import RouterReplay

            RouterReplay.clear_global_indices()
            RouterReplay.clear_global_router_replay_action()
            RouterReplay.clear_global_router_replay_instances()
        # Drop the multi-GiB pool and compiled checkpoint closures while
        # their process groups are still alive, after recording all samples.
        torch.compiler.reset()
        gc.collect()
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        from megatron.core import parallel_state

        pynvml.nvmlShutdown()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
