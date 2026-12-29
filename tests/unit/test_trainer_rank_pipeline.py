"""CPU parity for caller-defined losses over a non-interleaved pipeline."""

from dataclasses import replace
from datetime import timedelta
from itertools import batched
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast

import pytest
from test_trainer_rank_head_recompute import _Head
from test_trainer_rank_validation import _runtime
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from art.trainer_rank import (
    AdamParams,
    ForwardInput,
    MaterializedCheckpoint,
    TrainerRank,
    TrainerRankMemoryError,
    TrainerRankRuntimeSupportError,
    _impl,
    _pipeline,
)


def _embed(ids):
    x = ids.float().reshape(-1, 1, 1) / 16
    return torch.cat([x, x + 0.25], dim=-1)


class _Decoder(torch.nn.Module):
    def __init__(self, stage):
        from art.megatron.lora import LoRA

        super().__init__()
        self.input_tensor = None
        self.site = LoRA(_prefix(stage), 2, 2, 2, 2, torch.float32, torch.device("cpu"))
        self.error: Exception | None = None

    def forward(self, hidden_states, **kwargs):
        if self.error is not None:
            raise self.error
        x = self.input_tensor if hidden_states is None else hidden_states
        return torch.tanh(self.site(x))


class _Chunk(torch.nn.Module):
    share_embeddings_and_output_weights = False

    def __init__(self, stage, size, projection):
        super().__init__()
        self.decoder = _Decoder(stage)
        self.pre_process = stage == 0
        self.post_process = stage == size - 1
        self.config = SimpleNamespace(
            hidden_size=2, num_layers=size, padded_vocab_size=len(projection)
        )
        if self.post_process:
            self.output_layer = _Head(projection).requires_grad_(False)

    def _preprocess(self, input_ids, **kwargs):
        return (
            _embed(input_ids) if self.pre_process else None,
            None,
            None,
            None,
            None,
            None,
        )

    def set_input_tensor(self, value):
        self.decoder.input_tensor = value

    def _scale_logits(self, x):
        return x


def _prefix(stage):
    return f"base_model.model.model.layers.{stage}.self_attn.q_proj"


def _checkpoints(rank, size):
    from art.megatron.model_support.lora_disk import save_vllm_lora_tensors

    config = dict(
        base_model_name_or_path="test", r=2, lora_alpha=2, target_modules=["q_proj"]
    )
    reference = {}
    for i, name in enumerate(("a", "b")):
        state = {}
        weights = []
        for layer in range(size):
            a = torch.tensor([[0.4 + i / 8, -0.1], [0.2, 0.6 - layer / 8]])
            b = torch.tensor([[0.75, 0.25], [0.125, 0.875]])
            state[_prefix(layer) + ".lora_A.weight"] = a.T.contiguous()
            state[_prefix(layer) + ".lora_B.weight"] = b.T.contiguous()
            weights.extend((torch.nn.Parameter(a), torch.nn.Parameter(b)))
        with TemporaryDirectory() as directory:
            save_vllm_lora_tensors(directory, state, config)
            rank.load_checkpoint(MaterializedCheckpoint(name, directory))
        reference[name] = weights + [torch.nn.Parameter(torch.tensor([0.5, -0.25]))]
    return reference


def _exercise(size):
    from megatron.core import parallel_state as ps

    stage = ps.get_pipeline_model_parallel_rank()
    lane = ps.get_data_parallel_rank()
    dp = ps.get_data_parallel_world_size()
    projection = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 12
    chunk = _Chunk(stage, size, projection)
    runtime = cast(Any, _runtime(chunk))
    runtime.rank = dist.get_rank()
    runtime.world_size = dist.get_world_size()
    runtime.provider.pipeline_model_parallel_size = size
    runtime.provider.hidden_size = 2
    runtime.model_support_handler.build_gdn_execution_spec = False
    runtime.model_support_handler.get_forward_kwargs = lambda *a, **kw: {}
    # Only one stage violates ownership. Every member must reject it.
    post = chunk.post_process
    if stage == 0:
        chunk.post_process = True
    with pytest.raises(TrainerRankRuntimeSupportError, match="non-interleaved"):
        TrainerRank(runtime)
    chunk.post_process = post
    # Model-wide scoring flags must agree even when no stage has both
    # kinds of layer. Memory accounting must keep the actual local counts.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_impl, "_moe_layer_count", lambda _: int(stage == size - 1))
        patch.setattr(_impl, "_gdn_layer_count", lambda _: int(stage == 0))
        patch.setattr(chunk.config, "num_moe_experts", 4, raising=False)
        patch.setattr(chunk.config, "moe_aux_loss_coeff", 0.0, raising=False)
        patch.setattr(chunk.config, "linear_num_value_heads", 8, raising=False)
        patch.setattr(runtime.model_support_handler, "build_gdn_execution_spec", True)
        mixed = TrainerRank(runtime)
        assert mixed._geometry.moe_experts == 4
        assert mixed._geometry.gdn_value_heads == 8
        assert mixed._moe_layers == int(stage == size - 1)
        assert mixed._gdn_layers == int(stage == 0)
        assert mixed._planner_topology_facts().gdn_layers == 1
        assert mixed._planner_topology_facts(grad_enabled=False).gdn_layers == 1
        # Genuine differences in model configuration must still be rejected.
        chunk.config.linear_num_value_heads += stage
        with pytest.raises(TrainerRankRuntimeSupportError, match="identical layout"):
            TrainerRank(runtime)

    rank = TrainerRank(runtime)
    with pytest.raises(ValueError, match="PP=1"):
        rank.set_forward_replica_group(ps.get_pipeline_model_parallel_group())

    def prepare(batch):
        return SimpleNamespace(
            tokens=batch.tokens,
            position_ids=batch.position_ids,
            attention_state=None,
            packed_seq_params=None,
            vision_scatter=None,
            positions_by_item=batch.positions_by_sequence,
            source_positions_by_item=tuple(
                torch.arange(p.numel()) for p in batch.positions_by_sequence
            ),
            packed_token_count=batch.tokens.numel(),
        )

    cast(Any, rank)._prepare_packed_forward = prepare
    reference = _checkpoints(rank, size)
    heads = {}
    for name in reference:
        heads[name] = rank.parameter(
            "score", lambda: torch.tensor([0.5, -0.25]), checkpoint=name
        )

    requests = [
        ForwardInput(
            input_tokens=torch.arange(n) + i + 1,
            target_tokens=torch.arange(n) % 8,
            top_k=2,
            logits=True,
            hidden_states=True,
            checkpoint=name,
        )
        for i, (name, n) in enumerate(
            [("a", 5), ("b", 3), ("a", 1), ("a", 7), ("b", 4)]
        )
    ]

    def expected(i):
        req = requests[i]
        x = _embed(req.input_tokens).squeeze(1)
        assert isinstance(req.checkpoint, str)
        for a, b in batched(reference[req.checkpoint][:-1], 2):
            x = torch.tanh((x @ a) @ b)
        logits = x @ projection.T
        lp = logits.log_softmax(-1)
        return x, logits, lp.gather(1, req.target_tokens[:, None]).flatten(), lp.topk(2)

    def loss(x, head, labels, scores):
        return (x @ head).square().sum() - labels.sum() * 0.125 + scores.sum() * 0.25

    def compare(i, out, *, grad):
        x, logits, labels, top = expected(i)
        assert out.checkpoint == requests[i].checkpoint
        assert out.hidden_states.requires_grad == grad
        assert not out.top_k.tokens.requires_grad
        for actual, ref in (
            (out.hidden_states, x),
            (out.logits, logits),
            (out.target_logprobs, labels),
            (out.top_k.tokens, top.indices),
            (out.top_k.logprobs, top.values),
        ):
            torch.testing.assert_close(actual, ref)
        return loss(
            out.hidden_states,
            heads[out.checkpoint],
            out.target_logprobs,
            out.top_k.logprobs,
        )

    with pytest.raises(TrainerRankRuntimeSupportError, match="identical"):
        rank.dp_rank_forward([requests[stage % 2]])
    with pytest.raises(TrainerRankRuntimeSupportError, match="identical"):
        rank.dp_rank_forward(
            [replace(requests[0], target_tokens=torch.arange(5) + stage)]
        )
    if stage == 1:
        chunk.decoder.error = ValueError("injected decoder failure")
    with pytest.raises((RuntimeError, ValueError), match="injected decoder failure"):
        rank.dp_rank_forward([requests[0]])
    chunk.decoder.error = None
    # Every stage must take the same retry path, including the stage that
    # raised. Exercise both a decoder hop and the final output stage.
    for owner in (0, size - 1):
        if stage == owner:
            chunk.decoder.error = torch.cuda.OutOfMemoryError("injected OOM")
        with pytest.raises(TrainerRankMemoryError) as exc:
            rank.dp_rank_forward([requests[0]])
        assert isinstance(exc.value.__cause__, torch.cuda.OutOfMemoryError)
        assert "injected OOM" in str(exc.value.__cause__)
        chunk.decoder.error = None
        assert chunk.decoder.input_tensor is None

    # Stage 1 receives the first activation. Stage 0 only allocates output
    # replicas, so fail its second field after the first one succeeded.
    for receiver, fail_at in ((1, 1), (0, 2)):
        calls = 0
        allocate = _pipeline._Spec.allocate

        def fail_allocation(spec, device):
            nonlocal calls
            calls += 1
            if calls == fail_at:
                raise torch.cuda.OutOfMemoryError("injected transfer OOM")
            return allocate(spec, device)

        with pytest.MonkeyPatch.context() as patch:
            if stage == receiver:
                patch.setattr(_pipeline._Spec, "allocate", fail_allocation)
            with pytest.raises(TrainerRankMemoryError) as exc:
                rank.dp_rank_forward([requests[0]])
        assert isinstance(exc.value.__cause__, torch.cuda.OutOfMemoryError)
        if stage == receiver:
            assert "injected transfer OOM" in str(exc.value.__cause__)
        assert chunk.decoder.input_tensor is None

    assert rank.dp_rank_forward([]) == []
    # A loss need not use every projected field. Retained backwards still
    # traverse each activation link once per caller backward.
    out = rank.dp_rank_forward([requests[0]])[0]
    out.target_logprobs.sum().backward(retain_graph=True)
    out.hidden_states.square().sum().backward()
    for param in rank._checkpoint_slots["a"].params[:-1]:
        assert param.grad is not None and param.grad.count_nonzero()
    rank.zero_grad()
    compare(0, rank.dp_rank_forward([requests[0]], no_grad=True)[0], grad=False)
    assert all(w.grad is None for w in chunk.parameters())
    terms = []
    count = 0
    for indices in ([0, 1], [2]):
        ids = indices[lane::dp]
        outputs = rank.dp_rank_forward([requests[i] for i in ids])
        terms.extend(
            compare(i, o, grad=True) for i, o in zip(ids, outputs, strict=True)
        )
        count += len(ids)
    if terms:
        torch.stack(terms).sum().backward()
    for batch in rank.forward_micro_batches(requests[3:]):
        count += len(batch.indices)
        torch.stack(
            [
                compare(i + 3, o, grad=True)
                for i, o in zip(batch.indices, batch.outputs, strict=True)
            ]
        ).sum().backward()

    assert chunk.decoder.input_tensor is None
    unique = torch.tensor(count)
    rank.dp_reduce(unique)
    assert unique.item() == len(requests)
    for i, req in enumerate(requests):
        x, _, labels, top = expected(i)
        assert isinstance(req.checkpoint, str)
        loss(x, reference[req.checkpoint][-1], labels, top.values).backward()

    def owned(weights):
        return (weights[2 * stage], weights[2 * stage + 1], weights[-1])

    norms = {}
    for name, weights in reference.items():
        local = rank._checkpoint_slots[name].params
        grads = rank._reduce_dynamic_grads(local, scale_grads=1.0)
        torch.testing.assert_close(grads, tuple(w.grad for w in owned(weights)))
        norms[name] = torch.nn.utils.clip_grad_norm_(weights, 0.25)
        torch.optim.AdamW(weights, lr=0.001, betas=(0.9, 0.99), weight_decay=0).step()
    metrics = rank.optim_step(
        params=AdamParams(learning_rate=0.001, grad_clip_norm=0.25, weight_decay=0)
    )
    assert metrics["update_successful"]
    for name, weights in reference.items():
        assert metrics[f"grad_norm/{name}"] == pytest.approx(
            norms[name].item(), abs=1e-5
        )
        torch.testing.assert_close(rank._checkpoint_slots[name].params, owned(weights))


def _worker(index, init_method, size, world):
    from megatron.core import parallel_state as ps

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=index,
        world_size=world,
        init_method=init_method,
        timeout=timedelta(seconds=25),
    )
    try:
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            pipeline_model_parallel_size=size,
            pipeline_model_parallel_comm_backend=None,
        )
        _exercise(size)
    finally:
        ps.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize(("size", "world"), [(2, 2), (2, 4), (3, 3)])
def test_pipeline_api(tmp_path, size, world):
    pytest.importorskip("megatron.core.parallel_state")
    if not dist.is_gloo_available():
        pytest.skip("needs Gloo")
    mp.start_processes(
        _worker,
        args=((tmp_path / "join").as_uri(), size, world),
        nprocs=world,
        start_method="fork" if sys.platform == "linux" else "spawn",
    )
