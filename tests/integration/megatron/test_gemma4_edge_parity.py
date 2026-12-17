"""Live H200 oracle. Run with Megatron's python -m torch.distributed.run
--standalone --nproc-per-node={1,2,4} <this file> E2B|E4B <results-dir>.
Run CP1 first to produce the CP reference. For the FP32 correctness check
set NVIDIA_TF32_OVERRIDE=0 and TRITON_F32_DEFAULT=ieee before launching
torchrun and pass --fp32-cp on all three runs. The default uses BF16, which
can amplify rounding differences in the 4096-token gradient comparison.
Run --memory separately with PYTORCH_ALLOC_CONF=expandable_segments:True
for a 4096-token warmup and a 128K step.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

pytest.importorskip("megatron.bridge")

from art.megatron.context_parallel import ParallelTopology
from art.megatron.lora import LoRA
from art.megatron.prefix_tree_state import create_prefix_tree_state
from art.megatron.provider import get_provider_bundle
from art.megatron.selective_lm_head import LmHeadTokenSelection, forward_token_logits
from art.megatron.training.microbatches import _prepare_rl_cp_micro_full
from art.megatron.training.model_chunks import unwrap_language_model


def _compare(label, actual, expected):
    a, b = actual.detach().double().flatten(), expected.detach().double().flatten()
    cosine = F.cosine_similarity(a, b, dim=0).item()
    relative = ((a - b).norm() / b.norm()).item()
    print(
        f"{label} cos={cosine:.7f} rel_L2={relative:.7f} max_abs={(a - b).abs().max().item():.7g}",
        flush=True,
    )
    return cosine, relative


def _inputs(bundle, lengths, stride, *, tokens=None):
    ids = (
        tokens
        if tokens is not None
        else torch.randint(
            100, 50000, (1, sum(lengths)), generator=torch.Generator().manual_seed(42)
        )
    )
    pos = torch.cat([torch.arange(n) for n in lengths])[None]
    ids[pos == 0] = 2  # Each packed Gemma sequence starts with BOS.
    groups = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])[None]
    device = torch.device("cuda", torch.cuda.current_device())
    cp = dist.get_world_size()
    if cp == 1:
        state = create_prefix_tree_state(
            groups,
            groups,
            input_pos=pos,
            target_device=device,
            sliding_windows=(512,),
            attention_head_dim=256,
        )
        ids, pos = ids.cuda(), pos.cuda()
    else:
        z = torch.zeros_like(ids, dtype=torch.float32)
        batch = _prepare_rl_cp_micro_full(
            dict(
                tokens=ids,
                input_pos=pos,
                group_ids=groups,
                parent_ids=groups,
                assistant_mask=ids.bool(),
                logprobs=z,
                advantages=z,
                weights=z,
                image_grid_thw=[None],
                pixel_values=[None],
                moe_routing_replay=None,
            ),
            device=device,
            topology=ParallelTopology(cp=cp),
            provider=bundle.provider,
            model_support_handler=bundle.handler,
            trace_token_uids=False,
            ref_logprobs=None,
        )
        ids, pos, state = (
            batch.tensors.tokens,
            batch.tensors.input_pos,
            batch.attention_state,
        )
    rows = torch.where((pos.flatten() + 1) % stride == 0)[0]
    selection = LmHeadTokenSelection(full_shape=tuple(ids.shape), flat_indices=rows)
    return dict(
        input_ids=ids,
        position_ids=pos,
        attention_mask=None,
        extra_block_kwargs={"attention_bias": state},
    ), selection


def _objective(logits):
    return logits[:, ::1024].float().square().mean(dim=-1).sum()


def _hf_forward(hf, inputs, lengths):
    return torch.cat(
        [
            hf(input_ids=chunk, use_cache=False).logits[0]
            for chunk in inputs["input_ids"].split(lengths, dim=1)
        ]
    )


def _install_reference(hf, adapters):
    factors = {}
    for name, site in adapters.items():
        module = (
            hf.lm_head
            if name == "lm_head"
            else hf.model.language_model.get_submodule(name)
        )
        a = site.A_T.detach().clone().requires_grad_()
        b = site.B_T.detach().clone().requires_grad_()
        factors[name] = (a, b)

        def add_delta(module, args, result, a=a, b=b):
            return result + (args[0] @ a) @ b

        module.register_forward_hook(add_delta)
    return factors


@torch.no_grad()
def _check_image_ple(model, hf):
    ids = torch.tensor([[2, hf.config.image_token_id, 314]], device="cuda")
    text = hf.model.language_model
    masked = ids.masked_fill(ids == hf.config.image_token_id, text.config.pad_token_id)
    embeds = text.embed_tokens(masked)
    embeds[:, 1].normal_()  # stand in for the vision sidecar's projected features
    expected = text.project_per_layer_inputs(
        embeds, text.get_per_layer_inputs(masked, None)
    )
    positions = torch.arange(3, device="cuda")[None]
    scattered = model.embedding(input_ids=ids, position_ids=None)
    scattered[1] = embeds[:, 1]
    hidden, (_, actual), *_ = model._preprocess(
        input_ids=ids, position_ids=positions, decoder_input=scattered
    )
    torch.testing.assert_close(hidden, embeds.transpose(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)


@torch.no_grad()
def _check_saturation(model, hf):
    from art.megatron.selective_lm_head import _select_output_rows

    weight = model.shared_embedding_or_output_weight()
    x = weight[:1].float()
    x = (x * (120 / x.square().sum())).to(weight.dtype)
    rows = torch.stack((x, x * 0.25, -x * 0.25, -x, x * 0))
    selection = LmHeadTokenSelection.from_labels(
        torch.tensor([[1, 1, 1, 1, -100]], device="cuda")
    )
    head = model.output_layer
    # Exercise the SP gather/disable_grad_reduce path with a size-one group.
    previous = head.sequence_parallel
    head.sequence_parallel = True
    try:
        with _select_output_rows(head, selection):
            logits, _ = head(rows, weight=weight)
            assert head.disable_grad_reduce and not head.sequence_parallel
    finally:
        head.sequence_parallel = previous
    raw = hf.lm_head(rows[:4])
    expected = 30 * torch.tanh(raw / 30)
    assert raw.max() > 100 and raw.min() < -100
    torch.testing.assert_close(logits, expected, atol=0.125, rtol=0.01)


def _hf_parity(model, bundle, model_id, adapters, sources):
    from transformers import Gemma4ForConditionalGeneration

    hf = (
        Gemma4ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    _check_image_ple(model, hf)
    rotary = hf.model.language_model.rotary_emb
    for kind, table in (
        ("sliding", model.rotary_pos_emb.rope_sliding),
        ("full", model.rotary_pos_emb.rope_full),
    ):
        expected_freq = getattr(rotary, f"{kind}_attention_inv_freq")
        torch.testing.assert_close(table.inv_freq, expected_freq, rtol=2e-7, atol=0)

    for lengths in ([128], [640], [96, 544]):
        inputs, selection = _inputs(bundle, lengths, 1)
        with torch.no_grad():
            actual = forward_token_logits(
                model, selection=selection, forward_kwargs=inputs
            )
            expected = _hf_forward(hf, inputs, lengths)
            cosine, relative = _compare(f"base {lengths}", actual, expected)
            assert cosine > 0.995 and relative < 0.1
            del actual, expected
    _perturb(adapters)
    factors = _install_reference(hf, adapters)
    _check_saturation(model, hf)
    inputs, selection = _inputs(bundle, [640], 1)
    actual = forward_token_logits(model, selection=selection, forward_kwargs=inputs)
    expected = _hf_forward(hf, inputs, [640])
    cosine, relative = _compare("LoRA", actual, expected)
    assert cosine > 0.995 and relative < 0.1
    _objective(actual).backward()
    _objective(expected).backward()
    metrics = []
    for i in sources:
        for proj in ("k_proj", "v_proj"):
            name = f"layers.{i}.self_attn.{proj}"
            site = adapters[name]
            for suffix, art, ref in zip(
                ("A", "B"), (site.A_T, site.B_T), factors[name]
            ):
                metrics.append(_compare(f"{name}.lora_{suffix}", art.grad, ref.grad))
    for name, site in adapters.items():
        assert site.A_T.grad is not None and site.B_T.grad is not None, name
    for suffix, art, ref in zip(
        ("A", "B"),
        (adapters["lm_head"].A_T, adapters["lm_head"].B_T),
        factors["lm_head"],
    ):
        metrics.append(_compare(f"lm_head.lora_{suffix}", art.grad, ref.grad))
    assert all(c > 0.995 and r < 0.1 for c, r in metrics)
    return hf, factors


@torch.no_grad()
def _perturb(adapters):
    generator = torch.Generator(device="cuda").manual_seed(123)
    for name in sorted(adapters):
        site = adapters[name]
        site.A_T.normal_(std=0.005, generator=generator)
        site.B_T.normal_(std=0.005, generator=generator)


def _step(model, bundle, adapters, length, reference, model_id, control=None):
    from transformers import AutoTokenizer

    cp = dist.get_world_size()
    model.zero_grad(set_to_none=True)
    # Compare CP with a dense next-token loss over a single document. At
    # native context use the selective head, as in sparse RL training.
    memory = reference is None
    if memory:
        inputs, selection = _inputs(bundle, [length], 128)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        text = "".join(
            f"On day {i}, the library received {i * 7 % 101} new books "
            f"and lent out {i * 13 % 97} books. How many remained?\n"
            for i in range(200)
        )
        tokens = torch.tensor(
            [tokenizer.bos_token_id]
            + tokenizer.encode(text, add_special_tokens=False)[:length]
        )
        assert tokens.size(0) == length + 1 and tokens[0] == 2
        inputs, selection = _inputs(bundle, [length], 1, tokens=tokens[:-1][None])
        positions = inputs["position_ids"].flatten()
        targets = (
            tokens[1:]
            .cuda()[positions]
            .masked_fill(inputs["input_ids"].flatten() == 0, -100)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    logits = forward_token_logits(model, selection=selection, forward_kwargs=inputs)
    if memory:
        _objective(logits).backward()
    else:
        F.cross_entropy(logits.float(), targets, reduction="sum").backward()
    torch.cuda.synchronize()
    stats = torch.tensor(
        [torch.cuda.max_memory_allocated() / 2**30, time.perf_counter() - start],
        device="cuda",
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        print(
            f"CP={cp} length={length} peak_GiB={stats[0]:.3f} seconds={stats[1]:.4f}",
            flush=True,
        )
    if memory:
        assert logits.isfinite().all()
        return
    keep = (positions + 1) % 128 == 0
    rows = positions[keep] // 128
    output = logits.new_zeros(length // 128, logits.size(-1))
    output.index_copy_(0, rows, logits.detach()[keep])
    grads = torch.cat(
        [
            p.grad.flatten().float()
            for name in sorted(adapters)
            for p in (adapters[name].A_T, adapters[name].B_T)
        ]
    )
    dist.all_reduce(output)
    dist.all_reduce(grads)
    if cp == 1:
        if control is not None:
            # Report HF eager drift on the same long document for comparison
            # with CP drift. No HF tensors enter the CP reference.
            hf, factors = control
            for pair in factors.values():
                for factor in pair:
                    factor.grad = None
            prediction = hf(input_ids=inputs["input_ids"], use_cache=False).logits[0]
            F.cross_entropy(prediction.float(), targets, reduction="sum").backward()
            expected = torch.cat(
                [
                    p.grad.flatten().float()
                    for name in sorted(adapters)
                    for p in factors[name]
                ]
            )
            cos, rel = _compare("HF dense logits", output, prediction[keep])
            assert cos > 0.995 and rel < 0.1
            _compare("HF dense grad", expected, grads)
            assert torch.isfinite(expected).all()
        torch.save((output.cpu(), grads.cpu()), reference)
    elif dist.get_rank() == 0:
        ref_output, ref_grads = torch.load(reference, weights_only=True)
        for label, a, b in (("logits", output, ref_output), ("grad", grads, ref_grads)):
            cos, rel = _compare(f"CP={cp} {label}", a.cpu(), b)
            assert cos > 0.995 and rel < 0.1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["E2B", "E4B"])
    parser.add_argument("results", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--memory", action="store_true")
    mode.add_argument("--fp32-cp", action="store_true")
    args = parser.parse_args()
    if args.fp32_cp:
        # Match the repository's FP32 oracle. FlashAttention requires BF16.
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from unittest.mock import patch

        from art.megatron.flex_attn import compiled
        from tests.integration.megatron.model_support.oracle_worker import (
            _apply_requested_flex_backend_patch,
        )

        # The oracle context switches the forward kernels only. CP also
        # selects a separately compiled backward kernel.
        with (
            _apply_requested_flex_backend_patch("TRITON"),
            patch.object(
                compiled,
                "sparse_compiled_flex_attention_backward",
                compiled.triton_sparse_compiled_flex_attention_backward,
            ),
        ):
            _run(args)
    else:
        _run(args)


def _run(args):
    args.results.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    os.environ["ART_MEGATRON_CONTEXT_PARALLEL_SIZE"] = str(dist.get_world_size())
    model_id = f"google/gemma-4-{args.size}-it"
    bundle = get_provider_bundle(model_id)
    provider = bundle.provider
    assert (
        provider.recompute_granularity,
        provider.recompute_method,
        provider.recompute_num_layers,
    ) == ("full", "uniform", 1)
    if args.fp32_cp:
        provider.bf16 = provider.fp16 = False
        provider.params_dtype = provider.pipeline_dtype = torch.float32
        provider.enable_autocast = False
        provider.autocast_dtype = None
        provider.attention_softmax_in_fp32 = True
        provider.fp32_residual_connection = True
        torch.set_float32_matmul_precision("highest")
    chunks = provider.provide_distributed_model(
        wrap_with_ddp=False, init_model_with_meta_device=True
    )
    model = unwrap_language_model(chunks[0]).train().requires_grad_(False)
    targets = list(bundle.spec.default_target_modules)
    for selected in ([t for t in targets if t != "lm_head"], ["lm_head"]):
        bundle.handler.apply_lora_adapters(
            chunks, provider, target_modules=selected, rank=8, alpha=8
        )
        assert hasattr(model.output_layer, "lm_head_lora") == ("lm_head" in selected)
        if "lm_head" not in selected:
            # train_unembed=False leaves the tied projection frozen and unadapted.
            assert not model.shared_embedding_or_output_weight().requires_grad
            assert (
                "output_layer.weight"
                not in bundle.handler.build_adapter_weights_by_base(chunks)
            )
    assert "output_layer.weight" in bundle.handler.build_adapter_weights_by_base(chunks)
    adapters = {
        m.adapter_model_prefix.removeprefix("base_model.model.model.").removeprefix(
            "base_model.model."
        ): m
        for m in model.modules()
        if isinstance(m, LoRA)
    }
    sources = (13, 14) if args.size == "E2B" else (22, 23)
    for i in range(provider.num_layers):
        for proj in ("k_proj", "v_proj"):
            assert (f"layers.{i}.self_attn.{proj}" in adapters) == (i <= sources[-1])
        width = 12288 if args.size == "E2B" and i >= 15 else provider.ffn_hidden_size
        assert adapters[f"layers.{i}.mlp.gate_proj"].B_T.size(1) == width
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 8 * (
        1773568 if args.size == "E2B" else 2444800
    )
    control = None
    if dist.get_world_size() == 1 and not (args.memory or args.fp32_cp):
        control = _hf_parity(model, bundle, model_id, adapters, sources)
        gc.collect()
        torch.cuda.empty_cache()
    _perturb(adapters)
    if args.fp32_cp:
        model.float()
    precision = "fp32" if args.fp32_cp else "bf16"
    reference = None if args.memory else args.results / f"{args.size}-{precision}.pt"
    _step(model, bundle, adapters, 4096, reference, model_id, control)
    if args.memory:
        _step(model, bundle, adapters, 131072, reference, model_id)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.parametrize("size", ["E2B", "E4B"])
def test_edge_hf_parity(size, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU and Megatron runtime")
    # Run each checkpoint in a fresh process to isolate model parallel state.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            __file__,
            size,
            str(tmp_path),
        ],
        env=dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="1"),
        check=True,
    )


if __name__ == "__main__":
    main()
