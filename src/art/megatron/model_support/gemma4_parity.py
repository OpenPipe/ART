"""Eager, opt-in tracing for a single Gemma 4 replay on each worker.

Wrap the forward *including* image encoding in
``with trace.capture(gpt, case): ...``, where gpt is the unwrapped language
model. Reuse the trace across adapter swaps, and use one sink per rank. For
example, pass ``events.append`` and serialize the resulting records as JSONL.
Tracing synchronizes device tensors and repeats the frozen image projection.
It is for isolated diagnostics only. No raw pixels or token IDs are emitted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
import hashlib
from itertools import count
import math
import os
from typing import Any

import torch
from torch import Tensor

_active: ContextVar[Gemma4ParityTrace | None] = ContextVar("gemma4_trace", default=None)
_calls = count()


def active_trace() -> Gemma4ParityTrace | None:
    return _active.get()


def _digest(*tensors: Tensor) -> str:
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(str((tuple(t.shape), t.dtype)).encode())
        digest.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _mask_hashes(bias: Any, window: int | None) -> list[str]:
    """Include both sparse block selection and the captured token predicate."""
    if hasattr(bias, "execution_cache"):
        blocks = bias.execution_cache.block_masks
        if window is not None and ("vision", window) in blocks:
            masks = [blocks["vision", window]]
        else:
            # CP stage keys include stage, q/k lengths, block size, window, device.
            masks = [
                blocks[k]
                for k in sorted(
                    (k for k in blocks if len(k) == 7 and k[4] == window),
                    key=lambda k: k[0],
                )
            ]
    elif hasattr(bias, "block_mask_for_window"):
        masks = [bias.block_mask_for_window(window)]
    else:
        masks = [bias]
    return [
        _digest(
            *(
                t
                for t in (
                    mask.kv_num_blocks,
                    mask.kv_indices,
                    mask.full_kv_num_blocks,
                    mask.full_kv_indices,
                )
                if t is not None
            ),
            *getattr(mask.mask_mod, "_art_interval_mask_buffers", ()),
        )
        for mask in masks
    ]


def _difference(actual: Tensor, reference: Tensor) -> dict[str, Any]:
    delta = (actual.float() - reference.float()).abs().flatten(1).amax(1)
    rows = delta.nonzero().flatten()
    return {
        "first_row": int(rows[0]) if rows.numel() else None,
        "max_abs": float(delta.max()) if delta.numel() else 0.0,
    }


def restore_packed_rows(
    shards: Sequence[tuple[Tensor, Tensor]], *, row_count: int
) -> Tensor:
    """Reassemble one activation from (packed row IDs, local values) pairs.

    The CP planner may assign multiple disjoint ranges to one rank. Rotary
    positions can repeat across branches, so they are not row IDs. Only
    explicit -1 padding is ignored. Reject incomplete or overlapping tapes.
    """
    if not shards or row_count < 0:
        raise ValueError("Expected shards and a nonnegative packed row count")
    for ids, values in shards:
        if ids.dtype != torch.long or ids.ndim != 1 or ids.numel() != len(values):
            raise ValueError("Expected one int64 packed row ID per local row")
    indices = torch.cat([ids for ids, _ in shards])
    valid = indices != -1
    ordered, permutation = indices[valid].sort()
    if not torch.equal(ordered, torch.arange(row_count, device=indices.device)):
        raise ValueError("Shards must cover each packed row exactly once")
    values = torch.cat([part for _, part in shards])
    return values.index_select(
        0, valid.nonzero().flatten()[permutation].to(values.device)
    )


@torch.no_grad()
def expert_combine_reference(
    weighted: Tensor,
    expert_ids: Tensor,
    *,
    experts_per_rank: int,
    round_partials: bool = True,
) -> tuple[Tensor, Tensor]:
    """Compare a flat FP32 sum with a partitioned HybridEP combine.

    Supply the already weighted expert outputs [rows, top_k, hidden] in
    dispatch order with the corresponding global expert IDs [rows, top_k].
    On one node HybridEP unpermutes into a BF16 buffer per expert rank,
    then sums those buffers in FP32. Set round_partials=False to retain
    FP32 through exchange while keeping the same expert partition. The
    second result always includes the final BF16 conversion.
    """
    if weighted.ndim != 3 or weighted.shape[:2] != expert_ids.shape:
        raise ValueError("Each weighted expert output needs one expert ID")
    if experts_per_rank <= 0 or (expert_ids < 0).any():
        raise ValueError("Expected positive rank width and nonnegative expert IDs")
    owners = expert_ids // experts_per_rank
    values = weighted.float()
    reference = values.sum(dim=1)
    combined = torch.zeros_like(reference)
    for owner in owners.unique():
        partial_sum = values.masked_fill((owners != owner).unsqueeze(-1), 0).sum(dim=1)
        combined.add_(partial_sum.bfloat16() if round_partials else partial_sum)
    return reference, combined.bfloat16()


@torch.no_grad()
def sliding_mask_row_ends(block_mask: Any, *, window: int) -> Tensor | None:
    """Check whether a short replay can use one exclusive key end per query.

    The dense CuTe backward probe represents each row i by the interval
    [max(0, i + 1 - window), end[i]). Counting visible keys alone would
    silently expose siblings in a packed tree. Compare the entire reconstructed
    predicate and decline layouts with holes or a different left boundary.
    This diagnostic is quadratic in sequence length and synchronizes CUDA.
    """
    if window <= 0:
        raise ValueError("Expected a positive sliding window")
    batch, heads, n, keys = block_mask.shape
    if batch != 1 or heads != 1 or n != keys:
        return None
    positions = torch.arange(n, device=block_mask.kv_num_blocks.device)
    columns = positions[None, :]
    ends = torch.empty_like(positions, dtype=torch.int32)
    for rows in positions.split(1024):
        valid = block_mask.mask_mod(0, 0, rows[:, None], columns)
        start = (rows + 1 - window).clamp_min(0)
        end = start + valid.sum(dim=1)
        if not torch.equal(
            valid, (start[:, None] <= columns) & (columns < end[:, None])
        ):
            return None
        ends[rows] = end.int()
    return ends


@torch.no_grad()
def vision_attention_reference(
    q: Tensor, k: Tensor, v: Tensor, *, block_mask: Any, scale: float
) -> Tensor:
    """IEEE FP32 oracle for Gemma's dense, gathered sliding vision path.

    Use the token predicate directly, independently of the sparse tables.
    Inputs have shape [batch, heads, sequence, width]. Tile the query rows
    so this can also diagnose an image crossing a CP or window boundary.
    """
    from art.megatron.vision import _ieee_fp32_compute

    groups = q.size(1) // k.size(1)
    with _ieee_fp32_compute(), torch.autocast(device_type=q.device.type, enabled=False):
        keys = k.float().repeat_interleave(groups, dim=1).transpose(-2, -1)
        values = v.float().repeat_interleave(groups, dim=1)
        columns = torch.arange(k.size(2), device=k.device)[None, :]
        parts = []
        for rows in torch.arange(q.size(2), device=q.device).split(128):
            valid = block_mask.mask_mod(0, 0, rows[:, None], columns)
            scores = (q.index_select(2, rows).float() @ keys) * scale
            probs = scores.masked_fill(~valid, -torch.inf).softmax(dim=-1)
            # All-masked padding queries contribute a zero row.
            parts.append(probs.masked_fill(~valid, 0.0) @ values)
        return torch.cat(parts, dim=2)


def rms_norm_probe(
    x: Tensor, weight: Tensor, eps: float, output: Tensor
) -> dict[str, Any]:
    """Compare both possible rounding sites, leaving the actual forward intact."""
    x32 = x.float()
    normalized = x32 * (x32.square().mean(-1, keepdim=True) + eps).pow(-0.5)
    scaled = normalized * weight.float()
    rounded = normalized.to(x.dtype) * weight.to(x.dtype)
    return dict(
        input_sha256=_digest(x),
        pre_scale_norm=float(normalized.norm()),
        post_scale_norm=float(output.float().norm()),
        fp32=_difference(output, scaled.to(output.dtype)),
        round_before_scale=_difference(output, rounded.to(output.dtype)),
    )


def compare_prompt_scores(
    cold: Sequence[float | None],
    warm: Sequence[float | None],
    *,
    image_spans: Sequence[tuple[int, int]],
) -> list[tuple[int, float]]:
    """Check the unshifted sampler mask, then compare only scored prompt rows.

    Spans are half-open intervals of image placeholders. Their stops are
    the EOI tokens suppressed by the 12B generation config.
    """
    ends = set()
    patches = set()
    last = 0
    for start, end in image_spans:
        if not last < start < end < len(cold):
            raise ValueError("Invalid image span")
        ends.add(end)
        patches.update(range(start, end))
        last = end
    gaps = []
    for i, (a, b) in enumerate(zip(cold, warm, strict=True)):
        if i == 0:
            if a is None and b is None:
                continue
        elif i in ends:
            if a == b == -math.inf:
                continue
        elif i in patches:
            if a == b == -9999.0:
                continue
        elif (
            a is not None
            and b is not None
            and -9999.0 not in (a, b)
            and math.isfinite(a)
            and math.isfinite(b)
        ):
            gaps.append((i, a - b))
            continue
        raise ValueError(f"Unexpected prompt score mask at position {i}")
    return gaps


@contextmanager
def sampler_embedding_scale(embedding: Any) -> Iterator[None]:
    """Isolate the fixed sqrt(d) rounding site for a replay on one rank.

    Bridge multiplies by a Python float. The sampler stores this constant in
    model dtype. Matching the input activation can increase end-to-end KL,
    so this experiment is deliberately confined to a context manager.
    """
    from megatron.bridge.models.gemma.gemma3_provider import (
        Gemma3LanguageModelEmbedding,
    )
    from megatron.core.models.common.embeddings.language_model_embedding import (
        LanguageModelEmbedding,
    )

    if not isinstance(embedding, Gemma3LanguageModelEmbedding):
        raise TypeError("Expected Gemma 4 Core token embedding")
    scale = torch.tensor(
        embedding.config.hidden_size**0.5,
        dtype=embedding.word_embeddings.weight.dtype,
        device="cpu",
    ).item()

    def forward(*args: Any, **kwargs: Any) -> Tensor:
        # TrainerRank scatters unscaled vision rows after this forward.
        return LanguageModelEmbedding.forward(embedding, *args, **kwargs) * scale

    with ExitStack() as stack:
        if "forward" in vars(embedding):
            stack.callback(setattr, embedding, "forward", embedding.forward)
        else:
            stack.callback(delattr, embedding, "forward")
        embedding.forward = forward
        yield


class Gemma4ParityTrace:
    def __init__(
        self,
        emit: Callable[[dict[str, Any]], None],
        *,
        image_cache: MutableMapping[tuple[str, str], Tensor] | None = None,
        tensor_sink: Callable[[str, Tensor], None] | None = None,
    ) -> None:
        """Pass a fresh dict to replay the first FP32 projection of each image.

        Cache entries are scoped to one model and input panel. Without a
        cache, capture compares two projections and returns the original.

        For cross-topology replay, tensor_sink receives detached views. Copy
        only the desired activations in the callback. Use "packed_rows" and
        restore_packed_rows to align rank-local dumps with the CP=1 run.
        """
        self.emit = emit
        self._cache = image_cache
        self._tensor_sink = tensor_sink
        self._have_layout = False
        self._previous: dict[tuple[str, str], str] = {}
        self._metadata: dict[str, Any] = {}

    def record(self, op: str, **values: Any) -> None:
        self.emit({**self._metadata, "op": op, **values})

    def tensor(self, name: str, value: Tensor) -> None:
        if self._tensor_sink is not None:
            self._tensor_sink(name, value.detach())

    def decoder(self, position_ids: Tensor, hidden: Tensor) -> None:
        self.tensor("positions", position_ids.flatten())
        self.tensor("decoder_input", hidden)
        self.record(
            "decoder_input", positions=position_ids.tolist(), sha256=_digest(hidden)
        )

    def image(
        self, sha256: str, positions: Tensor, projected: Tensor, recomputed: Tensor
    ) -> Tensor:
        key = sha256, _digest(positions)
        cached = projected
        hit = self._cache is not None and key in self._cache
        if self._cache is not None:
            if not hit:
                self._cache[key] = projected.detach().to(device="cpu", copy=True)
            else:
                cached = self._cache[key].to(projected.device)
        if (
            cached.shape != recomputed.shape
            or cached.shape != projected.shape
            or cached.dtype != torch.float32
            or projected.dtype != torch.float32
            or recomputed.dtype != torch.float32
        ):
            raise ValueError("Trace Gemma 4 embeddings before the decoder cast")
        fingerprint = _digest(cached)
        self.record(
            "project",
            image=sha256,
            pooled_rows=len(cached),
            positions_sha256=key[1],
            cache_hit=hit,
            sha256=fingerprint,
            previous_sha256=self._previous.get(key),
            recomputed_sha256=_digest(recomputed),
            **_difference(cached, recomputed),
        )
        self._previous[key] = fingerprint
        return cached

    @torch.no_grad()
    def _activation(
        self,
        name: str,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if _active.get() is not self:
            return
        result = output[0] if isinstance(output, tuple) else output
        if isinstance(result, tuple):
            # TE returns ((projection, normalized input), bias) to the LoRA branch.
            result, normalized = result
            self.tensor(name + ".input_norm", normalized)
            self.record(
                name + ".input_norm",
                sha256=_digest(normalized),
                **rms_norm_probe(
                    args[0], module.layer_norm_weight, module.eps, normalized
                ),
            )
        details = {}
        if name.endswith("core_attention"):
            window = getattr(module, "art_sliding_window", None)
            bias = kwargs.get("attention_bias", args[5] if len(args) > 5 else None)
            if self._tensor_sink is not None and not self._have_layout:
                plan = getattr(bias, "rank_plan", None)
                if plan is None:
                    rows = torch.arange(len(result))
                else:
                    rows = torch.full((len(result),), -1, dtype=torch.long)
                    layout = plan.token_layout_index
                    for start, end, offset in layout.ownership_ranges_by_rank[
                        plan.rank
                    ]:
                        rows[offset : offset + end - start] = torch.arange(start, end)
                self.tensor("packed_rows", rows)
                self._have_layout = True
            for label, t in zip(("q", "k", "v"), args[:3], strict=True):
                self.tensor(f"{name}.{label}", t)
            details.update(
                window=window,
                mask_sha256=_mask_hashes(bias, window),
                qkv_sha256=[_digest(t) for t in args[:3]],
            )
        elif name.endswith("norm"):
            self.tensor(name + ".input", args[0])
            details.update(rms_norm_probe(args[0], module.weight, module.eps, result))
        elif name.endswith((".mlp.linear_fc1", ".mlp.linear_fc2")):
            # The dense 12B CP tail can enter the down projection with an
            # identical activation but select a different BF16 GEMM shape.
            self.tensor(name + ".input", args[0])
            details.update(input_sha256=_digest(args[0]))
        self.tensor(name, result)
        self.record(name, sha256=_digest(result), **details)

    def _watch_router(self, stack: ExitStack, name: str, module: Any) -> None:
        # ART can install a persistent routing replay boundary during the
        # first captured forward. Never replace or restore module.routing.
        original = module.gating
        logits = None

        def gating(*args: Any, **kwargs: Any) -> Tensor:
            nonlocal logits
            result = original(*args, **kwargs)
            if _active.get() is self:
                logits = result.detach()
                if args:
                    self.tensor(name + ".input", args[0])
                self.tensor(name + ".logits", logits)
            return result

        @torch.no_grad()
        def dispatch(module: Any, args: tuple[Any, ...], output: Any) -> None:
            nonlocal logits
            if _active.get() is not self or logits is None:
                return
            scores = logits.flatten(0, -2).float()
            top = scores.topk(9)
            mask = output[1].reshape_as(scores)
            self.tensor(name + ".mask", mask)
            self.tensor(name + ".probs", output[0])
            self.record(
                name,
                logits_sha256=_digest(logits),
                top8=top.indices[:, :8].tolist(),
                margin=(top.values[:, 7] - top.values[:, 8]).tolist(),
                selected=mask.nonzero().tolist(),
                agrees=(
                    mask.gather(1, top.indices[:, :8]).all(1) & (mask.sum(1) == 8)
                ).tolist(),
            )
            logits = None

        if "gating" in vars(module):
            stack.callback(setattr, module, "gating", original)
        else:
            stack.callback(delattr, module, "gating")
        module.gating = gating
        stack.callback(module.register_forward_hook(dispatch).remove)

    def _experts(
        self, name: str, module: Any, args: tuple[Any, ...], output: Any
    ) -> None:
        if _active.get() is not self:
            return
        # These rows are in expert order, not CP ownership order. Keep the
        # dispatch keys to align individual contributions before reducing.
        inputs, counts, probabilities = args[:3]
        self.tensor(name + ".input", inputs)
        self.tensor(name + ".counts", torch.as_tensor(counts))
        self.tensor(name + ".probs", probabilities)
        self.tensor(
            name + ".weighted", output[0] if isinstance(output, tuple) else output
        )

    @contextmanager
    def capture(self, gpt: torch.nn.Module, case: str) -> Iterator[None]:
        """Trace one eager call. Restore even preexisting route replay bindings."""
        if _active.get() is not None:
            raise RuntimeError("Cannot nest Gemma 4 parity captures")
        self._have_layout = False
        self._metadata = dict(
            case=case,
            pid=os.getpid(),
            rank=int(os.getenv("RANK", "0")),
            call=next(_calls),
        )
        with ExitStack() as stack:
            stack.callback(_active.reset, _active.set(self))
            for name, module in gpt.named_modules():
                if name.endswith(".router") and hasattr(module, "gating"):
                    self._watch_router(stack, name, module)
                elif self._tensor_sink is not None and name.endswith(".mlp.experts"):
                    handle = module.register_forward_hook(partial(self._experts, name))
                    stack.callback(handle.remove)
                elif (
                    name.endswith(
                        (
                            ".core_attention",
                            ".linear_qkv",
                            ".linear_proj",
                            ".mlp",
                            ".mlp.linear_fc1",
                            ".mlp.linear_fc2",
                        )
                    )
                    or (
                        name.endswith("norm")
                        and hasattr(module, "weight")
                        and hasattr(module, "eps")
                    )
                    or name.rsplit(".", 1)[-1].isdigit()
                    and ".layers." in name
                ):
                    handle = module.register_forward_hook(
                        partial(self._activation, name), with_kwargs=True
                    )
                    stack.callback(handle.remove)
            yield
