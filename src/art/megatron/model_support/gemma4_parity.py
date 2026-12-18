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
    ) -> None:
        """Pass a fresh dict to replay the first FP32 projection of each image.

        Cache entries are scoped to one model and input panel. Without a
        cache, capture compares two projections and returns the original.
        """
        self.emit = emit
        self._cache = image_cache
        self._previous: dict[tuple[str, str], str] = {}
        self._metadata: dict[str, Any] = {}

    def record(self, op: str, **values: Any) -> None:
        self.emit({**self._metadata, "op": op, **values})

    def decoder(self, position_ids: Tensor, hidden: Tensor) -> None:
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
            details.update(
                window=window,
                mask_sha256=_mask_hashes(bias, window),
                qkv_sha256=[_digest(t) for t in args[:3]],
            )
        elif name.endswith("norm"):
            details.update(rms_norm_probe(args[0], module.weight, module.eps, result))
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
            return result

        @torch.no_grad()
        def dispatch(module: Any, args: tuple[Any, ...], output: Any) -> None:
            nonlocal logits
            if _active.get() is not self or logits is None:
                return
            scores = logits.flatten(0, -2).float()
            top = scores.topk(9)
            mask = output[1].reshape_as(scores)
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

    @contextmanager
    def capture(self, gpt: torch.nn.Module, case: str) -> Iterator[None]:
        """Trace one eager call. Restore even preexisting route replay bindings."""
        if _active.get() is not None:
            raise RuntimeError("Cannot nest Gemma 4 parity captures")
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
                elif (
                    name.endswith(
                        (".core_attention", ".linear_qkv", ".linear_proj", ".mlp")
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
