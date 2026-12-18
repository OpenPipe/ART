"""LM-head LoRA for vocabulary-parallel output layers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from art.megatron.lora import LoraLayout


def apply_lm_head_lora(
    model_chunks: Sequence[Any],
    *,
    rank: int,
    alpha: int,
    lora_layout: LoraLayout | None = None,
    adapter_model_prefix: str = "base_model.model.lm_head",
) -> None:
    """Attach `lm_head` LoRA on `output_layer` with selective_lm_head safety."""
    from megatron.core.tensor_parallel.mappings import (
        copy_to_tensor_model_parallel_region,
        gather_from_sequence_parallel_region,
    )
    from megatron.core.utils import get_pg_size

    from art.megatron.lora import build_lm_head_lora
    from art.megatron.training.model_chunks import unwrap_language_model

    for chunk in model_chunks:
        lang_model = unwrap_language_model(chunk)
        output_layer = getattr(lang_model, "output_layer", None)
        if output_layer is None:
            continue
        if hasattr(output_layer, "_stark_unembed") or hasattr(
            output_layer, "lm_head_lora"
        ):
            continue
        source = output_layer
        if getattr(output_layer, "weight", None) is None and getattr(
            lang_model, "share_embeddings_and_output_weights", False
        ):
            # A tied GPT supplies the vocabulary shard at forward time. Borrow
            # its shape and dtype without registering a second base parameter.
            source = SimpleNamespace(
                weight=lang_model.shared_embedding_or_output_weight(),
                tp_group=getattr(output_layer, "tp_group", None),
            )
        lm_head_lora = build_lm_head_lora(
            source,
            adapter_model_prefix=adapter_model_prefix,
            rank=rank,
            alpha=alpha,
            lora_layout=lora_layout,
        )
        if lm_head_lora is None:
            continue
        tp_group = getattr(output_layer, "tp_group", None)
        tp_size = get_pg_size(tp_group) if tp_group is not None else 1
        output_layer.lm_head_lora = lm_head_lora

        def _hook(
            module: Any,
            args: tuple[Any, ...],
            result: Any,
            _tp_group: Any = tp_group,
            _tp_size: int = tp_size,
        ) -> Any:
            lora_mod = getattr(module, "lm_head_lora", None)
            if lora_mod is None or not args:
                return result
            inp = args[0]
            if _tp_size > 1 and _tp_group is not None:
                if bool(getattr(module, "sequence_parallel", False)):
                    inp = gather_from_sequence_parallel_region(inp, group=_tp_group)
                elif not bool(getattr(module, "disable_grad_reduce", False)):
                    # Selective projection disables this reduction because
                    # its earlier SP gather already reduces in backward.
                    inp = copy_to_tensor_model_parallel_region(inp, group=_tp_group)
            delta = lora_mod(inp)
            if isinstance(result, tuple):
                logits, bias = result
                return logits + delta.to(dtype=logits.dtype), bias
            return result + delta.to(dtype=result.dtype)

        output_layer.register_forward_hook(_hook)
