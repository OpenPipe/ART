"""Graph-owned expert replay for TrainerRank, including activation recompute."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from types import MethodType
from typing import Any

import torch


@dataclass(frozen=True)
class RoutingContext:
    targets: dict[int, dict[str, torch.Tensor]]
    layout: str = "attention"


CURRENT_ROUTES: ContextVar[RoutingContext | None] = ContextVar(
    "art_routed_experts", default=None
)


@contextmanager
def use_routes(context: RoutingContext | None):
    token = CURRENT_ROUTES.set(context)
    try:
        yield
    finally:
        CURRENT_ROUTES.reset(token)


def set_routing_layout(layout: str) -> None:
    if (context := CURRENT_ROUTES.get()) is not None:
        # Checkpoint closures retain this immutable layout snapshot.
        CURRENT_ROUTES.set(replace(context, layout=layout))


def capture_routes(function):
    context = CURRENT_ROUTES.get()

    @wraps(function)
    def wrapped(*args, **kwargs):
        with use_routes(context):
            return function(*args, **kwargs)

    return wrapped


@torch.compiler.disable
def _routing(router: Any, logits: torch.Tensor, *args: Any, **kwargs: Any):
    context = CURRENT_ROUTES.get()
    original = router._art_rank_original_routing
    if context is None:
        return original(logits, *args, **kwargs)
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    indices = context.targets[id(router)][context.layout]
    if indices.shape != (logits.numel() // logits.shape[-1], router.topk):
        raise ValueError("routed_experts do not match local router input rows")
    replay = router.router_replay
    previous = replay.target_topk_idx, replay.router_replay_action
    # Do not append to MCore's global/FIFO backward state. The checkpoint
    # closure selects this graph's exact indices for every recomputation.
    replay.target_topk_idx = indices
    replay.router_replay_action = RouterReplayAction.REPLAY_FORWARD
    try:
        return original(logits, *args, **kwargs)
    finally:
        replay.target_topk_idx, replay.router_replay_action = previous


def router_bindings(model: list[Any]) -> list[tuple[Any, int]]:
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from .routing_replay import _global_layer_prefixes

    bindings = []
    for chunk in model:
        prefixes = _global_layer_prefixes(chunk)
        for name, router in chunk.named_modules():
            if not isinstance(router, TopKRouter):
                continue
            if (
                router.config.moe_router_fusion
                or router.routing_type == "sinkhorn"
                or getattr(router, "_art_routing_replay_target_patched", False)
            ):
                raise ValueError("routed_experts requires unfused top-k routing")
            layer = next(
                (index for prefix, index in prefixes if name.startswith(prefix + ".")),
                None,
            )
            if layer is None:
                raise ValueError(f"Cannot identify routed_experts layer for {name}")
            if not hasattr(router, "_art_rank_original_routing"):
                if router.router_replay is None:
                    router.router_replay = RouterReplay()
                router._art_rank_original_routing = router.routing
                router.routing = MethodType(_routing, router)
            bindings.append((router, layer))
    if not bindings:
        raise ValueError("routed_experts requires a supported MoE model")
    return bindings


_UNSIGNED_INTEGER_DTYPES = frozenset(
    dtype
    for name in ("uint8", "uint16", "uint32", "uint64")
    if (dtype := getattr(torch, name, None)) is not None
)
_NO_CPU_COMPARISON_DTYPES = frozenset(
    dtype
    for name in ("uint16", "uint32", "uint64")
    if (dtype := getattr(torch, name, None)) is not None
)
_COMPACT_PRESERVED_DTYPES = frozenset(
    dtype
    for dtype in (
        torch.uint8,
        getattr(torch, "uint16", None),
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )
    if dtype is not None
)


def _select_layers(
    routes: torch.Tensor, layer_indices: list[int], total_layers: int
) -> torch.Tensor:
    if len(layer_indices) == total_layers:
        return routes
    if len(layer_indices) == 1:
        layer = layer_indices[0]
        return routes[:, layer : layer + 1]
    if layer_indices[-1] - layer_indices[0] + 1 == len(layer_indices):
        return routes[:, layer_indices[0] : layer_indices[-1] + 1]
    return routes.index_select(1, torch.tensor(layer_indices, dtype=torch.long))


def _tensor_max_int(values: torch.Tensor) -> int:
    if values.dtype in _NO_CPU_COMPARISON_DTYPES:
        return int(values.numpy().max())
    return int(values.max().item())


def _has_duplicate_routes(values: torch.Tensor) -> bool:
    topk = values.shape[-1]
    if topk <= 1 or values.numel() == 0:
        return False
    if topk == 2:
        return bool((values[..., 0] == values[..., 1]).any())
    # Pre-sorted routes (e.g. from sorted router outputs or route caches) are
    # strictly increasing when valid. Probe the first row first so unsorted
    # inputs skip the full scan and go straight to vectorized sort.
    if (
        values.dtype not in _NO_CPU_COMPARISON_DTYPES
        and bool((values[:1, :, 1:] > values[:1, :, :-1]).all())
        and bool((values[..., 1:] > values[..., :-1]).all())
    ):
        return False
    ordered = values.sort(dim=-1).values
    return bool((ordered[..., 1:] == ordered[..., :-1]).any())


def validate_routes(
    routes: torch.Tensor, length: int, layers: int, bindings
) -> torch.Tensor:
    if (
        routes.dtype == torch.bool
        or routes.dtype.is_floating_point
        or routes.dtype.is_complex
        or routes.is_quantized
    ):
        raise ValueError("routed_experts must contain integer expert IDs")
    if routes.ndim != 3 or tuple(routes.shape[:2]) != (length, layers):
        raise ValueError(
            "routed_experts must have shape [input_tokens, model_layers, top-k]"
        )
    # Take a single owned contiguous CPU snapshot in the compact input integer
    # dtype instead of widening uint8/uint16 to int64 and cloning a second time.
    owned = routes.detach().to(
        device="cpu",
        dtype=routes.dtype,
        copy=True,
        memory_format=torch.contiguous_format,
    )
    if (
        owned.dtype not in _UNSIGNED_INTEGER_DTYPES
        and owned.numel() > 0
        and int(owned.min().item()) < 0
    ):
        raise ValueError("routed_experts contains missing or negative expert IDs")

    topk = owned.shape[2]
    experts_by_layer: dict[int, int] = {}
    for router, layer in bindings:
        if topk != router.topk:
            raise ValueError("routed_experts does not match model expert count/top-k")
        layer_index = layer if layer >= 0 else layers + layer
        if not 0 <= layer_index < layers:
            raise IndexError(
                f"routed_experts layer index {layer} out of range for {layers} layers"
            )
        num_experts = int(router.config.num_moe_experts)
        previous = experts_by_layer.get(layer_index)
        experts_by_layer[layer_index] = (
            num_experts if previous is None else min(previous, num_experts)
        )

    if experts_by_layer and owned.numel() > 0:
        layers_by_experts: dict[int, list[int]] = {}
        for layer_index, num_experts in experts_by_layer.items():
            layers_by_experts.setdefault(num_experts, []).append(layer_index)

        all_bound_layers = sorted(experts_by_layer)
        bound_values = _select_layers(owned, all_bound_layers, layers)
        dtype_max = torch.iinfo(owned.dtype).max
        if len(layers_by_experts) == 1:
            ((num_experts, _),) = layers_by_experts.items()
            if num_experts <= 0 or (
                num_experts <= dtype_max
                and _tensor_max_int(bound_values) >= num_experts
            ):
                raise ValueError(
                    "routed_experts does not match model expert count/top-k"
                )
        else:
            for num_experts, group_layers in layers_by_experts.items():
                if num_experts <= 0:
                    raise ValueError(
                        "routed_experts does not match model expert count/top-k"
                    )
                if num_experts <= dtype_max:
                    group_values = _select_layers(owned, sorted(group_layers), layers)
                    if _tensor_max_int(group_values) >= num_experts:
                        raise ValueError(
                            "routed_experts does not match model expert count/top-k"
                        )

        if _has_duplicate_routes(bound_values):
            raise ValueError("routed_experts contains duplicate expert IDs")

    if owned.dtype not in _COMPACT_PRESERVED_DTYPES:
        owned = owned.to(dtype=torch.int64)
    return owned


def prepare_routes(items, packed, prepared, bindings, device) -> RoutingContext | None:
    if not items or items[0].routed_experts is None:
        return None
    from .routing_replay import MoeRoutingReplayController
    from .training.trace import _routing_replay_token_uid_sets

    # Shared prefixes deliberately use the first sequence's routes, matching
    # the training packer. Different routes do not split a shared token prefix.
    segments = [
        items[segment.sequence_indices[0]].routed_experts[segment.start : segment.end]
        for segment in packed.segments
    ]
    if len({segment.dtype for segment in segments}) > 1:
        segments = [segment.to(dtype=torch.int64) for segment in segments]
    routes = torch.cat(segments, dim=0)
    uid_sets = _routing_replay_token_uid_sets(
        prepared.token_uids
        if prepared.token_uids is not None
        else torch.arange(packed.tokens.numel()).unsqueeze(0),
        attention_state=prepared.attention_state,
    )
    route_count = len(routes)
    local_indices_cache: dict[
        tuple[bool, str], tuple[torch.Tensor, torch.Tensor | None]
    ] = {}
    placeholder_by_topk: dict[int, torch.Tensor] = {}
    targets = {}
    for router, layer in bindings:
        sp = bool(router.config.sequence_parallel)
        placeholder = placeholder_by_topk.get(router.topk)
        if placeholder is None:
            placeholder = torch.arange(router.topk, dtype=torch.int64)
            placeholder_by_topk[router.topk] = placeholder
        layer_routes = routes[:, layer]
        layouts = {}
        for layout, uids in uid_sets.items():
            assert uids is not None
            cache_key = (sp, layout)
            cached_local = local_indices_cache.get(cache_key)
            if cached_local is None:
                local = MoeRoutingReplayController._token_uids_for_router_binding(
                    uids, sequence_parallel=sp
                )
                valid = (local >= 0) & (local < route_count)
                clamped = local.clamp(0, route_count - 1)
                invalid = None if bool(valid.all()) else ~valid
                cached_local = (clamped, invalid)
                local_indices_cache[cache_key] = cached_local
            clamped, invalid = cached_local
            # Convert only the compact packed/local slice to int64 for
            # Megatron's router replay target_topk_idx.
            indices = layer_routes.index_select(0, clamped).to(dtype=torch.int64)
            # Only physical TP/CP padding may use placeholder routes.
            if invalid is not None:
                indices[invalid] = placeholder
            layouts[layout] = indices.to(device=device)
        targets[id(router)] = layouts
    return RoutingContext(targets)
