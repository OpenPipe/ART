"""Graph-owned expert replay for TrainerRank, including activation recompute."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from types import MethodType
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class RoutingContext:
    targets: dict[int, dict[str, torch.Tensor]]
    layout: str = "attention"
    visit_index: int | None = None
    visit_targets: dict[int, dict[int, dict[str, torch.Tensor]]] | None = None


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


@contextmanager
def use_route_visit(visit_index: int):
    context = CURRENT_ROUTES.get()
    if context is None:
        yield
        return
    token = CURRENT_ROUTES.set(replace(context, visit_index=int(visit_index)))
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

    if context.visit_targets is not None and id(router) in context.visit_targets:
        if context.visit_index is None:
            raise ValueError(
                "routed_experts visit_targets require an active use_route_visit(visit_index)"
            )
        indices = context.visit_targets[id(router)][int(context.visit_index)][
            context.layout
        ]
    else:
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


_SWAR_U64_LO = np.uint64(0x0101010101010101)
_SWAR_U64_HI = np.uint64(0x8080808080808080)
_SWAR_U32_LO = np.uint32(0x01010101)
_SWAR_U32_HI = np.uint32(0x80808080)
_ROUTE_PREFIX_KEY_TOKENS = 64


def _routes_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.numel() == 0:
        return True
    if (
        left.device.type == "cpu"
        and right.device.type == "cpu"
        and left.is_contiguous()
        and right.is_contiguous()
        and left.dtype not in _NO_CPU_COMPARISON_DTYPES
    ):
        left_np = left.numpy()
        right_np = right.numpy()
        if left_np.nbytes % 8 == 0:
            return bool(
                np.array_equal(
                    left_np.reshape(-1).view(np.uint64),
                    right_np.reshape(-1).view(np.uint64),
                )
            )
        return bool(np.array_equal(left_np, right_np))
    return bool(torch.equal(left, right))


def _has_duplicate_routes_swar_u8(values: torch.Tensor) -> bool | None:
    """Exact duplicate check for CPU uint8 routes with topk in {4, 8}.

    Packs each token-layer top-k tuple into a single uint32/uint64 word and
    uses circular byte-shift XOR + Mycroft zero-byte detection to test every
    distinct expert pair without sorting or allocating int64 sort-index buffers.
    Returns ``None`` when the fast path does not apply.
    """
    if values.dtype != torch.uint8 or values.device.type != "cpu":
        return None
    topk = values.shape[-1]
    if topk not in (4, 8):
        return None
    arr = values.numpy()
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    if topk == 8:
        words = arr.reshape(-1, 8).view(np.uint64)[:, 0]
        with np.errstate(over="ignore"):
            for shift in (8, 16, 24, 32):
                s = np.uint64(shift)
                rs = np.uint64(64 - shift)
                diff = words ^ ((words << s) | (words >> rs))
                if bool(np.any((diff - _SWAR_U64_LO) & (~diff) & _SWAR_U64_HI)):
                    return True
        return False
    words = arr.reshape(-1, 4).view(np.uint32)[:, 0]
    with np.errstate(over="ignore"):
        for shift in (8, 16):
            s = np.uint32(shift)
            rs = np.uint32(32 - shift)
            diff = words ^ ((words << s) | (words >> rs))
            if bool(np.any((diff - _SWAR_U32_LO) & (~diff) & _SWAR_U32_HI)):
                return True
    return False


def _has_duplicate_routes(values: torch.Tensor) -> bool:
    topk = values.shape[-1]
    if topk <= 1 or values.numel() == 0:
        return False
    if topk == 2:
        return bool((values[..., 0] == values[..., 1]).any())
    swar_result = _has_duplicate_routes_swar_u8(values)
    if swar_result is not None:
        return swar_result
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


def route_prefix_cache_lookup(
    prefix_cache: dict[
        tuple[bytes, torch.dtype, tuple[int, ...], int], tuple[np.ndarray, torch.Tensor]
    ],
    *,
    input_ids: torch.Tensor,
    routes: torch.Tensor,
    bindings_id: int,
) -> tuple[
    tuple[bytes, torch.dtype, tuple[int, ...], int] | None,
    np.ndarray | None,
    tuple[torch.Tensor, int] | None,
]:
    """Find a previously validated route prefix sharing a token LCP with ``input_ids``."""
    if (
        input_ids.device.type != "cpu"
        or input_ids.numel() == 0
        or routes.ndim != 3
        or routes.dtype not in _COMPACT_PRESERVED_DTYPES
    ):
        return None, None, None
    toks_np = input_ids.detach().numpy()
    key = (
        toks_np[:_ROUTE_PREFIX_KEY_TOKENS].tobytes(),
        routes.dtype,
        tuple(int(d) for d in routes.shape[1:]),
        bindings_id,
    )
    cached = prefix_cache.get(key)
    if cached is None:
        return key, toks_np, None
    ref_toks_np, ref_owned = cached
    n_min = min(len(toks_np), len(ref_toks_np))
    if n_min <= 0:
        return key, toks_np, None
    mismatch = np.nonzero(toks_np[:n_min] != ref_toks_np[:n_min])[0]
    lcp = int(mismatch[0]) if mismatch.size > 0 else n_min
    if lcp <= 0:
        return key, toks_np, None
    return key, toks_np, (ref_owned, lcp)


def validate_routes(
    routes: torch.Tensor,
    length: int,
    layers: int,
    bindings,
    *,
    reference_prefix: tuple[torch.Tensor, int] | None = None,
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
    topk = owned.shape[2]
    experts_by_layer: dict[int, int] = {}
    for router, layer in bindings:
        if topk != router.topk:
            raise ValueError("routed_experts does not match model expert count/top-k")
        num_experts = int(router.config.num_moe_experts)
        visit_indices = getattr(router, "_art_route_visit_indices", None)
        target_indices = (
            tuple(int(v) for v in visit_indices)
            if visit_indices is not None
            else (layer,)
        )
        for target_layer in target_indices:
            layer_index = target_layer if target_layer >= 0 else layers + target_layer
            if not 0 <= layer_index < layers:
                raise IndexError(
                    f"routed_experts layer index {target_layer} out of range for {layers} layers"
                )
            previous = experts_by_layer.get(layer_index)
            experts_by_layer[layer_index] = (
                num_experts if previous is None else min(previous, num_experts)
            )

    # Check whether the leading prefix of our owned snapshot is byte-identical
    # to an already-validated snapshot from the same batch (e.g. shared GRPO
    # prompt routes). Comparison runs on `owned` after copying so concurrent
    # caller mutation cannot race validation.
    validated_prefix = 0
    if reference_prefix is not None:
        ref_owned, candidate_rows = reference_prefix
        if (
            0 < candidate_rows <= length
            and candidate_rows <= ref_owned.shape[0]
            and ref_owned.dtype == owned.dtype
            and ref_owned.shape[1:] == owned.shape[1:]
            and _routes_equal(owned[:candidate_rows], ref_owned[:candidate_rows])
        ):
            validated_prefix = candidate_rows

    unvalidated = owned[validated_prefix:] if validated_prefix > 0 else owned
    if (
        unvalidated.dtype not in _UNSIGNED_INTEGER_DTYPES
        and unvalidated.numel() > 0
        and int(unvalidated.min().item()) < 0
    ):
        raise ValueError("routed_experts contains missing or negative expert IDs")

    if experts_by_layer and owned.numel() > 0:
        layers_by_experts: dict[int, list[int]] = {}
        for layer_index, num_experts in experts_by_layer.items():
            layers_by_experts.setdefault(num_experts, []).append(layer_index)

        dtype_max = torch.iinfo(owned.dtype).max
        if len(layers_by_experts) == 1:
            ((num_experts, _),) = layers_by_experts.items()
            if num_experts <= 0:
                raise ValueError(
                    "routed_experts does not match model expert count/top-k"
                )
        else:
            for num_experts in layers_by_experts:
                if num_experts <= 0:
                    raise ValueError(
                        "routed_experts does not match model expert count/top-k"
                    )

        if unvalidated.numel() > 0:
            all_bound_layers = sorted(experts_by_layer)
            bound_values = _select_layers(unvalidated, all_bound_layers, layers)
            if len(layers_by_experts) == 1:
                ((num_experts, _),) = layers_by_experts.items()
                if (
                    num_experts <= dtype_max
                    and _tensor_max_int(bound_values) >= num_experts
                ):
                    raise ValueError(
                        "routed_experts does not match model expert count/top-k"
                    )
            else:
                for num_experts, group_layers in layers_by_experts.items():
                    if num_experts <= dtype_max:
                        group_values = _select_layers(
                            unvalidated, sorted(group_layers), layers
                        )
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
    visit_targets: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    for router, layer in bindings:
        sp = bool(router.config.sequence_parallel)
        placeholder = placeholder_by_topk.get(router.topk)
        if placeholder is None:
            placeholder = torch.arange(router.topk, dtype=torch.int64)
            placeholder_by_topk[router.topk] = placeholder
        visit_indices = getattr(router, "_art_route_visit_indices", None)
        target_indices = (
            tuple(int(v) for v in visit_indices)
            if visit_indices is not None
            else (int(layer),)
        )
        for target_idx in target_indices:
            layer_routes = routes[:, target_idx]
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
            if visit_indices is not None:
                visit_targets.setdefault(id(router), {})[target_idx] = layouts
            targets.setdefault(id(router), layouts)
    return RoutingContext(
        targets,
        visit_targets=visit_targets or None,
    )
