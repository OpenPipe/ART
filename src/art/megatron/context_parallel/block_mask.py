from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask

from art.megatron.flex_attn.compiled import normalize_sparse_block_size
from art.megatron.prefix_tree import parse_prefix_tree_row

from .types import AttnMaskKind, FlexMaskSpec, LazyAttnSlices

_INVALID_ABS = -(1 << 63)
_INVALID_ENTER = -1
_INVALID_EXIT = -1
_INVALID_POS = -(1 << 63)


@dataclass(frozen=True, slots=True)
class PreparedBlockMaskContext:
    source_len: int
    group_enter_np: np.ndarray
    group_exit_np: np.ndarray
    input_pos_np: np.ndarray | None = None
    group_parent_enter_np: np.ndarray | None = None
    image_span_id_np: np.ndarray | None = None


def _build_interval_mask_mod(
    *,
    q_abs: np.ndarray,
    k_abs: np.ndarray,
    q_enter: np.ndarray,
    k_enter: np.ndarray,
    k_exit: np.ndarray,
    q_pos: np.ndarray | None,
    k_pos: np.ndarray | None,
    sliding_window: int | None,
    device: torch.device,
    q_image: np.ndarray | None = None,
    k_image: np.ndarray | None = None,
):
    metadata_dtype = _smallest_mask_metadata_dtype(
        q_abs,
        k_abs,
        q_enter,
        k_enter,
        k_exit,
        *((q_pos, k_pos) if sliding_window is not None else ()),
    )
    q_abs_tensor = torch.as_tensor(q_abs, device=device, dtype=metadata_dtype)
    k_abs_tensor = torch.as_tensor(k_abs, device=device, dtype=metadata_dtype)
    q_enter_tensor = torch.as_tensor(q_enter, device=device, dtype=metadata_dtype)
    k_enter_tensor = torch.as_tensor(k_enter, device=device, dtype=metadata_dtype)
    k_exit_tensor = torch.as_tensor(k_exit, device=device, dtype=metadata_dtype)
    q_pos_tensor_or_none = (
        None
        if q_pos is None
        else torch.as_tensor(q_pos, device=device, dtype=metadata_dtype)
    )
    k_pos_tensor_or_none = (
        None
        if k_pos is None
        else torch.as_tensor(k_pos, device=device, dtype=metadata_dtype)
    )
    if sliding_window is not None and (
        q_pos_tensor_or_none is None or k_pos_tensor_or_none is None
    ):
        raise RuntimeError("Sliding-window prefix-tree masks require input_pos.")
    q_pos_tensor = q_pos_tensor_or_none
    k_pos_tensor = k_pos_tensor_or_none

    # Dynamo can generalize a captured Python int to a SymInt after a
    # window/length change. CuTe FLASH only accepts tensor captures here.
    # Indexing a vector also works under Flex's nested vmaps. Keep the
    # seven-buffer CP backward ABI below: its FX graph bakes in the window.
    window = (
        torch.full_like(q_abs_tensor, sliding_window)
        if sliding_window is not None
        else None
    )

    def mask_mod(
        batch_idx: torch.Tensor,
        head_idx: torch.Tensor,
        query_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        del batch_idx, head_idx
        q_abs_local = q_abs_tensor[query_idx]
        k_abs_local = k_abs_tensor[kv_idx]
        q_enter_local = q_enter_tensor[query_idx]
        k_enter_local = k_enter_tensor[kv_idx]
        k_exit_local = k_exit_tensor[kv_idx]
        in_key_subtree = (k_enter_local <= q_enter_local) & (
            q_enter_local < k_exit_local
        )
        allowed = (q_abs_local >= k_abs_local) & in_key_subtree
        if window is None:
            return allowed
        assert q_pos_tensor is not None and k_pos_tensor is not None
        delta = q_pos_tensor[query_idx] - k_pos_tensor[kv_idx]
        return allowed & (delta >= 0) & (delta < window[query_idx])

    if q_image is not None and k_image is not None and sliding_window is not None:
        q_span = torch.as_tensor(q_image, dtype=torch.int32, device=device)
        k_span = torch.as_tensor(k_image, dtype=torch.int32, device=device)
        assert q_pos_tensor is not None and k_pos_tensor is not None
        assert window is not None

        def vision_mask_mod(b, h, q, k):
            del b, h
            delta = q_pos_tensor[q] - k_pos_tensor[k]
            in_subtree = (k_enter_tensor[k] <= q_enter_tensor[q]) & (
                q_enter_tensor[q] < k_exit_tensor[k]
            )
            causal = in_subtree & (q_abs_tensor[q] >= k_abs_tensor[k]) & (delta >= 0)
            same_image = (q_span[q] > 0) & (q_span[q] == k_span[k])
            return (causal | same_image) & (delta.abs() < window[q])

        setattr(
            vision_mask_mod,
            "_art_interval_mask_buffers",
            (
                q_abs_tensor,
                k_abs_tensor,
                q_enter_tensor,
                k_enter_tensor,
                k_exit_tensor,
                q_pos_tensor,
                k_pos_tensor,
                q_span,
                k_span,
                window,
            ),
        )
        setattr(vision_mask_mod, "_art_sliding_window", int(sliding_window))
        return vision_mask_mod

    if sliding_window is None:
        setattr(
            mask_mod,
            "_art_interval_mask_buffers",
            (
                q_abs_tensor,
                k_abs_tensor,
                q_enter_tensor,
                k_enter_tensor,
                k_exit_tensor,
            ),
        )
        setattr(mask_mod, "_art_sliding_window", None)
    else:
        assert q_pos_tensor is not None and k_pos_tensor is not None
        setattr(
            mask_mod,
            "_art_interval_mask_buffers",
            (
                q_abs_tensor,
                k_abs_tensor,
                q_enter_tensor,
                k_enter_tensor,
                k_exit_tensor,
                q_pos_tensor,
                k_pos_tensor,
            ),
        )
        setattr(mask_mod, "_art_sliding_window", int(sliding_window))

    return mask_mod


def _smallest_mask_metadata_dtype(*arrays: np.ndarray | None) -> torch.dtype:
    int32 = np.iinfo(np.int32)
    for array in arrays:
        if array is None or int(array.size) == 0:
            continue
        if int(array.min()) < int32.min or int(array.max()) > int32.max:
            return torch.int64
    return torch.int32


def _dense_blocks_to_ordered(
    blocks: np.ndarray,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_indices, column_indices = np.nonzero(blocks)
    counts_np = np.bincount(row_indices, minlength=blocks.shape[0]).astype(np.int32)
    indices_np = np.zeros(blocks.shape, dtype=np.int32)
    if int(row_indices.size) > 0:
        starts = np.concatenate(([0], np.cumsum(counts_np[:-1], dtype=np.int64)))
        offsets = np.arange(int(row_indices.size), dtype=np.int64) - starts[row_indices]
        indices_np[row_indices, offsets] = column_indices
    counts = torch.from_numpy(counts_np)
    indices = torch.from_numpy(indices_np)
    return (
        counts.view(1, 1, -1).to(device=device),
        indices.view(1, 1, blocks.shape[0], blocks.shape[1]).to(device=device),
    )


def _select_with_invalid_np(
    values: np.ndarray,
    indices: np.ndarray,
    *,
    invalid_value: int,
) -> np.ndarray:
    selected = np.full(indices.shape, invalid_value, dtype=np.int64)
    valid = indices >= 0
    if bool(valid.any()):
        selected[valid] = values[indices[valid]]
    return selected


def _block_matrix(
    values: np.ndarray,
    *,
    block_size: int,
    block_count: int,
    fill_value: int,
) -> np.ndarray:
    padded = np.full(block_count * block_size, fill_value, dtype=np.int64)
    padded[: int(values.size)] = values
    return padded.reshape(block_count, block_size)


def _build_group_interval_arrays_with_parents(
    *,
    row_tree,
    length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    enter_by_group: dict[int, int] = {}
    exit_by_group: dict[int, int] = {}
    parent_enter_list: list[int] = []
    segment_by_group = {segment.group_id: segment for segment in row_tree.segments}
    children_by_group: dict[int, list[int]] = {}
    roots: list[int] = []
    for segment in row_tree.segments:
        if segment.ancestors:
            children_by_group.setdefault(segment.parent_id, []).append(segment.group_id)
        else:
            roots.append(segment.group_id)

    roots.sort(key=lambda root: segment_by_group[root].start)
    next_enter = 0
    stack: list[tuple[int, int, bool]] = [
        (root_group_id, -1, False) for root_group_id in reversed(roots)
    ]
    while stack:
        group_id, parent_enter, exiting = stack.pop()
        if exiting:
            exit_by_group[group_id] = next_enter
            continue
        enter_id = next_enter
        enter_by_group[group_id] = enter_id
        parent_enter_list.append(parent_enter)
        next_enter += 1
        stack.append((group_id, parent_enter, True))
        children = children_by_group.get(group_id)
        if children:
            children.sort(key=lambda child: segment_by_group[child].start)
            for child_group_id in reversed(children):
                stack.append((child_group_id, enter_id, False))

    enter_by_token = np.full((length,), _INVALID_ENTER, dtype=np.int64)
    exit_by_token = np.full((length,), _INVALID_EXIT, dtype=np.int64)
    for segment in row_tree.segments:
        enter_by_token[segment.start : segment.end] = enter_by_group[segment.group_id]
        exit_by_token[segment.start : segment.end] = exit_by_group[segment.group_id]
    if int(row_tree.valid_tokens) < int(length):
        enter_by_token[int(row_tree.valid_tokens) :] = next_enter
        exit_by_token[int(row_tree.valid_tokens) :] = next_enter + 1
        parent_enter_list.append(-1)
    return (
        enter_by_token,
        exit_by_token,
        np.asarray(parent_enter_list, dtype=np.int64),
    )


def _build_group_interval_arrays(
    *,
    row_tree,
    length: int,
) -> tuple[np.ndarray, np.ndarray]:
    enter_by_token, exit_by_token, _parent_enter = (
        _build_group_interval_arrays_with_parents(
            row_tree=row_tree,
            length=length,
        )
    )
    return enter_by_token, exit_by_token


def _parent_enter_array(context: PreparedBlockMaskContext) -> np.ndarray:
    if context.group_parent_enter_np is not None:
        return context.group_parent_enter_np
    valid = (context.group_enter_np >= 0) & (
        context.group_exit_np > context.group_enter_np
    )
    if not bool(valid.any()):
        return np.empty((0,), dtype=np.int64)
    enters = context.group_enter_np[valid]
    exits = context.group_exit_np[valid]
    num_groups = int(enters.max()) + 1
    exit_by_enter = np.full((num_groups,), -1, dtype=np.int64)
    exit_by_enter[enters] = exits
    parent_enter = np.full((num_groups,), -1, dtype=np.int64)
    anc_stack: list[tuple[int, int]] = []
    for enter_id in range(num_groups):
        exit_id = int(exit_by_enter[enter_id])
        if exit_id <= enter_id:
            continue
        while anc_stack and anc_stack[-1][1] <= enter_id:
            anc_stack.pop()
        if anc_stack:
            parent_enter[enter_id] = anc_stack[-1][0]
        anc_stack.append((enter_id, exit_id))
    return parent_enter


def _reduce_block_group_extrema(
    block_ids: np.ndarray,
    group_ids: np.ndarray,
    abs_values: np.ndarray,
    *,
    num_groups: int,
    take_max: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if int(block_ids.size) <= 1:
        return block_ids, group_ids, abs_values
    keys = block_ids * num_groups + group_ids
    reducer = np.maximum.reduceat if take_max else np.minimum.reduceat
    changes = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    run_starts = np.empty(int(changes.size) + 1, dtype=np.int64)
    run_starts[0] = 0
    run_starts[1:] = changes
    run_keys = keys[run_starts]
    run_extrema = reducer(abs_values, run_starts)
    if int(run_keys.size) <= 1 or bool(np.all(run_keys[1:] > run_keys[:-1])):
        return block_ids[run_starts], group_ids[run_starts], run_extrema
    order = np.argsort(run_keys, kind="mergesort")
    sorted_keys = run_keys[order]
    sorted_extrema = run_extrema[order]
    u_changes = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    u_starts = np.empty(int(u_changes.size) + 1, dtype=np.int64)
    u_starts[0] = 0
    u_starts[1:] = u_changes
    u_keys = sorted_keys[u_starts]
    u_extrema = reducer(sorted_extrema, u_starts)
    return u_keys // num_groups, u_keys % num_groups, u_extrema


def _compute_tree_has_any_blocks(
    *,
    q_abs: np.ndarray,
    k_abs: np.ndarray,
    q_enter: np.ndarray,
    k_enter: np.ndarray,
    k_exit: np.ndarray,
    parent_enter: np.ndarray,
    q_block: int,
    k_block: int,
    q_blocks: int,
    k_blocks: int,
) -> np.ndarray:
    num_groups = int(parent_enter.size)
    if num_groups == 0 or q_blocks == 0 or k_blocks == 0:
        return np.zeros((q_blocks, k_blocks), dtype=bool)
    valid_q_pos = np.flatnonzero((q_abs >= 0) & (q_enter >= 0))
    valid_k_pos = np.flatnonzero((k_abs >= 0) & (k_enter >= 0) & (k_exit > k_enter))
    if int(valid_q_pos.size) == 0 or int(valid_k_pos.size) == 0:
        return np.zeros((q_blocks, k_blocks), dtype=bool)

    u_qb, u_qg, u_q_max = _reduce_block_group_extrema(
        valid_q_pos // q_block,
        q_enter[valid_q_pos],
        q_abs[valid_q_pos],
        num_groups=num_groups,
        take_max=True,
    )
    u_kb, u_kg, u_k_min = _reduce_block_group_extrema(
        valid_k_pos // k_block,
        k_enter[valid_k_pos],
        k_abs[valid_k_pos],
        num_groups=num_groups,
        take_max=False,
    )

    q_own_bits = [0] * num_groups
    u_qb_list = u_qb.tolist()
    u_qg_list = u_qg.tolist()
    u_q_max_list = u_q_max.tolist()
    for qb_val, g_val in zip(u_qb_list, u_qg_list, strict=True):
        q_own_bits[g_val] |= 1 << qb_val

    q_strict_bits = [0] * num_groups
    parent_list = parent_enter.tolist()
    for g_val in range(num_groups - 1, -1, -1):
        sub = q_own_bits[g_val] | q_strict_bits[g_val]
        if sub:
            p_val = parent_list[g_val]
            if p_val >= 0:
                q_strict_bits[p_val] |= sub

    has_any_bits = [0] * k_blocks
    u_kb_list = u_kb.tolist()
    u_kg_list = u_kg.tolist()
    u_k_min_list = u_k_min.tolist()
    for kb_val, g_val in zip(u_kb_list, u_kg_list, strict=True):
        bits = q_strict_bits[g_val]
        if bits:
            has_any_bits[kb_val] |= bits

    n_bytes = (q_blocks + 7) // 8
    raw = b"".join(bits.to_bytes(n_bytes, "little") for bits in has_any_bits)
    unpacked = np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8).reshape(k_blocks, n_bytes),
        axis=1,
        bitorder="little",
    )[:, :q_blocks]
    tree_has_any = np.array(unpacked.T, dtype=bool, copy=True)

    q_by_g: dict[int, list[tuple[int, int]]] = {}
    for qb_val, g_val, qmax_val in zip(u_qb_list, u_qg_list, u_q_max_list, strict=True):
        q_by_g.setdefault(g_val, []).append((qb_val, qmax_val))
    k_by_g: dict[int, list[tuple[int, int]]] = {}
    for kb_val, g_val, kmin_val in zip(u_kb_list, u_kg_list, u_k_min_list, strict=True):
        if g_val in q_by_g:
            k_by_g.setdefault(g_val, []).append((kb_val, kmin_val))
    for g_val, k_entries in k_by_g.items():
        q_entries = q_by_g[g_val]
        if len(q_entries) == 1 and len(k_entries) == 1:
            qb_val, qmax_val = q_entries[0]
            kb_val, kmin_val = k_entries[0]
            if qmax_val >= kmin_val:
                tree_has_any[qb_val, kb_val] = True
        else:
            qbs = np.fromiter(
                (entry[0] for entry in q_entries),
                dtype=np.int64,
                count=len(q_entries),
            )
            qmaxs = np.fromiter(
                (entry[1] for entry in q_entries),
                dtype=np.int64,
                count=len(q_entries),
            )
            kbs = np.fromiter(
                (entry[0] for entry in k_entries),
                dtype=np.int64,
                count=len(k_entries),
            )
            kmins = np.fromiter(
                (entry[1] for entry in k_entries),
                dtype=np.int64,
                count=len(k_entries),
            )
            tree_has_any[np.ix_(qbs, kbs)] |= qmaxs[:, None] >= kmins[None, :]
    return tree_has_any


def _build_sparse_block_mask(
    spec: FlexMaskSpec,
    *,
    device: torch.device,
    context: PreparedBlockMaskContext,
    sliding_window: int | None,
    block_size: tuple[int, int],
) -> BlockMask:
    q_block, k_block = block_size
    q_blocks = (int(spec.q_len) + q_block - 1) // q_block
    k_blocks = (int(spec.k_len) + k_block - 1) // k_block
    q_abs_tensor = spec.exact_mask.q_token_indices.detach().to(
        device="cpu",
        dtype=torch.int64,
    )
    k_abs_tensor = spec.exact_mask.k_token_indices.detach().to(
        device="cpu",
        dtype=torch.int64,
    )
    q_abs = q_abs_tensor.numpy()
    k_abs = k_abs_tensor.numpy()
    q_enter = _select_with_invalid_np(
        context.group_enter_np,
        q_abs,
        invalid_value=_INVALID_ENTER,
    )
    k_enter = _select_with_invalid_np(
        context.group_enter_np,
        k_abs,
        invalid_value=_INVALID_ENTER,
    )
    k_exit = _select_with_invalid_np(
        context.group_exit_np,
        k_abs,
        invalid_value=_INVALID_EXIT,
    )
    q_pos = (
        _select_with_invalid_np(
            _require_input_pos(context),
            q_abs,
            invalid_value=_INVALID_POS,
        )
        if sliding_window is not None
        else None
    )
    k_pos = (
        _select_with_invalid_np(
            _require_input_pos(context),
            k_abs,
            invalid_value=_INVALID_POS,
        )
        if sliding_window is not None
        else None
    )
    q_image = k_image = None
    if sliding_window is not None and context.image_span_id_np is not None:
        q_image = _select_with_invalid_np(
            context.image_span_id_np, q_abs, invalid_value=0
        )
        k_image = _select_with_invalid_np(
            context.image_span_id_np, k_abs, invalid_value=0
        )
    mask_mod = _build_interval_mask_mod(
        q_image=q_image,
        k_image=k_image,
        q_abs=q_abs,
        k_abs=k_abs,
        q_enter=q_enter,
        k_enter=k_enter,
        k_exit=k_exit,
        q_pos=q_pos,
        k_pos=k_pos,
        sliding_window=sliding_window,
        device=device,
    )
    if not spec.slices:
        raise RuntimeError(
            "Cannot build a CP attention block mask without stage slices"
        )

    i64_max = np.iinfo(np.int64).max
    i64_min = np.iinfo(np.int64).min
    q_abs_blocks = _block_matrix(
        q_abs, block_size=q_block, block_count=q_blocks, fill_value=_INVALID_ABS
    )
    q_enter_blocks = _block_matrix(
        q_enter, block_size=q_block, block_count=q_blocks, fill_value=_INVALID_ENTER
    )
    k_abs_blocks = _block_matrix(
        k_abs, block_size=k_block, block_count=k_blocks, fill_value=_INVALID_ABS
    )
    k_enter_blocks = _block_matrix(
        k_enter, block_size=k_block, block_count=k_blocks, fill_value=_INVALID_ENTER
    )
    k_exit_blocks = _block_matrix(
        k_exit, block_size=k_block, block_count=k_blocks, fill_value=_INVALID_EXIT
    )
    q_valid = (q_abs_blocks >= 0) & (q_enter_blocks >= 0)
    k_valid = (
        (k_abs_blocks >= 0) & (k_enter_blocks >= 0) & (k_exit_blocks > k_enter_blocks)
    )
    q_all_valid = q_valid.all(axis=1)
    k_all_valid = k_valid.all(axis=1)
    q_min_abs = np.where(q_valid, q_abs_blocks, i64_max).min(axis=1)
    q_min_enter = np.where(q_valid, q_enter_blocks, i64_max).min(axis=1)
    q_max_enter = np.where(q_valid, q_enter_blocks, _INVALID_ENTER).max(axis=1)
    k_max_abs = np.where(k_valid, k_abs_blocks, _INVALID_ABS).max(axis=1)
    k_max_enter = np.where(k_valid, k_enter_blocks, _INVALID_ENTER).max(axis=1)
    k_min_exit = np.where(k_valid, k_exit_blocks, i64_max).min(axis=1)

    full_blocks = (
        q_all_valid[:, None]
        & k_all_valid[None, :]
        & (q_min_abs[:, None] >= k_max_abs[None, :])
        & (k_max_enter[None, :] <= q_min_enter[:, None])
        & (q_max_enter[:, None] < k_min_exit[None, :])
    )

    q_pos_blocks: np.ndarray | None = None
    k_pos_blocks: np.ndarray | None = None
    q_min_pos: np.ndarray | None = None
    q_max_pos: np.ndarray | None = None
    k_min_pos: np.ndarray | None = None
    k_max_pos: np.ndarray | None = None
    if sliding_window is not None:
        assert q_pos is not None and k_pos is not None
        q_any_valid = q_valid.any(axis=1)
        k_any_valid = k_valid.any(axis=1)
        q_pos_blocks = _block_matrix(
            q_pos, block_size=q_block, block_count=q_blocks, fill_value=0
        )
        k_pos_blocks = _block_matrix(
            k_pos, block_size=k_block, block_count=k_blocks, fill_value=0
        )
        q_min_pos = np.where(
            q_any_valid, np.where(q_valid, q_pos_blocks, i64_max).min(axis=1), 0
        )
        q_max_pos = np.where(
            q_any_valid, np.where(q_valid, q_pos_blocks, i64_min).max(axis=1), 0
        )
        k_min_pos = np.where(
            k_any_valid, np.where(k_valid, k_pos_blocks, i64_max).min(axis=1), 0
        )
        k_max_pos = np.where(
            k_any_valid, np.where(k_valid, k_pos_blocks, i64_min).max(axis=1), 0
        )
        window = int(sliding_window)
        full_blocks &= (q_min_pos[:, None] >= k_max_pos[None, :]) & (
            q_max_pos[:, None] - k_min_pos[None, :] < window
        )

    tree_has_any = _compute_tree_has_any_blocks(
        q_abs=q_abs,
        k_abs=k_abs,
        q_enter=q_enter,
        k_enter=k_enter,
        k_exit=k_exit,
        parent_enter=_parent_enter_array(context),
        q_block=q_block,
        k_block=k_block,
        q_blocks=q_blocks,
        k_blocks=k_blocks,
    )

    if sliding_window is None:
        partial_blocks = tree_has_any & ~full_blocks
    else:
        assert (
            q_pos_blocks is not None
            and k_pos_blocks is not None
            and q_min_pos is not None
            and q_max_pos is not None
            and k_min_pos is not None
            and k_max_pos is not None
        )
        window = int(sliding_window)
        window_possible = (q_max_pos[:, None] >= k_min_pos[None, :]) & (
            q_min_pos[:, None] - k_max_pos[None, :] < window
        )
        window_full = (q_min_pos[:, None] >= k_max_pos[None, :]) & (
            q_max_pos[:, None] - k_min_pos[None, :] < window
        )
        candidates = tree_has_any & ~full_blocks & window_possible
        partial_blocks = candidates & window_full
        boundary = candidates & ~window_full
        if bool(boundary.any()):
            b_q, b_k = np.nonzero(boundary)
            for batch_start in range(0, int(b_q.size), 128):
                bq = b_q[batch_start : batch_start + 128]
                bk = b_k[batch_start : batch_start + 128]
                qa = q_abs_blocks[bq][:, :, None]
                ka = k_abs_blocks[bk][:, None, :]
                qe = q_enter_blocks[bq][:, :, None]
                ke = k_enter_blocks[bk][:, None, :]
                kx = k_exit_blocks[bk][:, None, :]
                qp = q_pos_blocks[bq][:, :, None]
                kp = k_pos_blocks[bk][:, None, :]
                qv = q_valid[bq][:, :, None]
                kv = k_valid[bk][:, None, :]
                delta = qp - kp
                ok = (
                    qv
                    & kv
                    & (qa >= ka)
                    & (ke <= qe)
                    & (qe < kx)
                    & (delta >= 0)
                    & (delta < window)
                )
                hits = ok.any(axis=(1, 2))
                if bool(hits.any()):
                    partial_blocks[bq[hits], bk[hits]] = True

        if q_image is not None and k_image is not None:
            # The causal tree table omits entirely future key blocks. Add
            # intersecting image blocks as partial so the exact predicate
            # still guards endpoints, adjacent images and the window edge.
            def image_blocks(spans: np.ndarray, size: int) -> dict[int, set[int]]:
                blocks: dict[int, set[int]] = {}
                for idx in np.flatnonzero(spans > 0):
                    blocks.setdefault(int(spans[idx]), set()).add(int(idx) // size)
                return blocks

            keys_by_span = image_blocks(k_image, k_block)
            for span, queries in image_blocks(q_image, q_block).items():
                for qb, kb in product(queries, keys_by_span.get(span, ())):
                    if (
                        not full_blocks[qb, kb]
                        and k_min_pos[kb] - q_max_pos[qb] < window
                        and q_min_pos[qb] - k_max_pos[kb] < window
                    ):
                        partial_blocks[qb, kb] = True

    kv_num_blocks, kv_indices = _dense_blocks_to_ordered(
        partial_blocks,
        device=device,
    )
    full_kv_num_blocks, full_kv_indices = _dense_blocks_to_ordered(
        full_blocks,
        device=device,
    )
    q_num_blocks, q_indices = _dense_blocks_to_ordered(
        partial_blocks.T,
        device=device,
    )
    full_q_num_blocks, full_q_indices = _dense_blocks_to_ordered(
        full_blocks.T,
        device=device,
    )
    return BlockMask(
        seq_lengths=(int(spec.q_len), int(spec.k_len)),
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        q_num_blocks=q_num_blocks,
        q_indices=q_indices,
        full_q_num_blocks=full_q_num_blocks,
        full_q_indices=full_q_indices,
        BLOCK_SIZE=block_size,
        mask_mod=mask_mod,
    )


def prepare_block_mask_context(
    *,
    group_ids: torch.Tensor,
    parent_ids: torch.Tensor,
    input_pos: torch.Tensor | None = None,
    image_span_id: torch.Tensor | None = None,
) -> PreparedBlockMaskContext:
    if group_ids.ndim != 1 or parent_ids.ndim != 1:
        raise RuntimeError(
            "Shared-prefix sparse block masks require rank-1 group_ids and parent_ids."
        )
    if int(group_ids.numel()) != int(parent_ids.numel()):
        raise RuntimeError(
            "Shared-prefix sparse block masks require equal group_ids and parent_ids lengths."
        )
    if input_pos is not None and int(input_pos.numel()) != int(group_ids.numel()):
        raise RuntimeError(
            "Shared-prefix sparse block masks require input_pos to match group_ids length."
        )
    if image_span_id is not None and image_span_id.shape != group_ids.shape:
        raise ValueError("image_span_id must match the packed group_ids shape")
    flat_group_ids = group_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    flat_parent_ids = (
        parent_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    )
    flat_input_pos = (
        None
        if input_pos is None
        else input_pos.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    )
    row_tree = parse_prefix_tree_row(
        group_ids=flat_group_ids,
        parent_ids=flat_parent_ids,
    )
    group_enter_np, group_exit_np, group_parent_enter_np = (
        _build_group_interval_arrays_with_parents(
            row_tree=row_tree,
            length=int(flat_group_ids.numel()),
        )
    )
    return PreparedBlockMaskContext(
        source_len=int(flat_group_ids.numel()),
        image_span_id_np=None
        if image_span_id is None
        else image_span_id.detach().to(device="cpu", dtype=torch.int32).numpy(),
        group_enter_np=group_enter_np,
        group_exit_np=group_exit_np,
        input_pos_np=None if flat_input_pos is None else flat_input_pos.numpy(),
        group_parent_enter_np=group_parent_enter_np,
    )


def _require_input_pos(context: PreparedBlockMaskContext) -> np.ndarray:
    if context.input_pos_np is None:
        raise RuntimeError("Sliding-window prefix-tree block masks require input_pos.")
    return context.input_pos_np


def _validate_exact_indices(
    indices: torch.Tensor,
    *,
    name: str,
    source_len: int,
) -> int:
    if indices.ndim != 1:
        raise RuntimeError(f"{name} exact token indices must be rank 1.")
    if indices.dtype != torch.int64:
        raise RuntimeError(f"{name} exact token indices must be int64.")
    indices_cpu = indices.detach().to(device="cpu", dtype=torch.int64).contiguous()
    invalid = indices_cpu < 0
    if bool(invalid.any().item()):
        first_invalid = int(torch.nonzero(invalid, as_tuple=False)[0].item())
        if bool((indices_cpu[first_invalid:] >= 0).any().item()):
            raise RuntimeError(
                f"{name} exact token indices must use only contiguous tail padding."
            )
        indices_cpu = indices_cpu[:first_invalid]
    if int(indices_cpu.numel()) == 0:
        return 0
    if int(indices_cpu.unique().numel()) != int(indices_cpu.numel()):
        raise RuntimeError(f"{name} exact token indices must not contain duplicates.")
    max_index = int(indices_cpu.max().item())
    if max_index >= int(source_len):
        raise RuntimeError(
            f"{name} exact token index {max_index} exceeds source metadata length {int(source_len)}."
        )
    return int(indices_cpu.numel())


def _validate_supported_mask_spec(
    spec: FlexMaskSpec,
    *,
    source_len: int,
) -> None:
    q_valid_len = _validate_exact_indices(
        spec.exact_mask.q_token_indices,
        name="q",
        source_len=source_len,
    )
    k_valid_len = _validate_exact_indices(
        spec.exact_mask.k_token_indices,
        name="k",
        source_len=source_len,
    )
    if isinstance(spec.slices, LazyAttnSlices):
        if not spec.slices:
            return
        row_index, min_q_start, max_q_end, min_k_start, max_k_end = (
            spec.slices.bounds_metadata
        )
        if row_index != 0:
            raise RuntimeError(
                "Shared-prefix sparse block masks support exactly one packed row."
            )
        valid_kinds = {AttnMaskKind.FULL.value, AttnMaskKind.CAUSAL.value}
        for kind in spec.slices.mask_kinds:
            if kind not in valid_kinds:
                raise RuntimeError(f"Unsupported attention mask kind: {kind}")
        if (
            min_q_start < 0
            or max_q_end > int(spec.q_len)
            or min_k_start < 0
            or max_k_end > int(spec.k_len)
        ):
            raise RuntimeError(
                f"Attention slice is outside mask bounds: "
                f"q=[{min_q_start}, {max_q_end}), k=[{min_k_start}, {max_k_end})"
            )
        if max_q_end > q_valid_len or max_k_end > k_valid_len:
            raise RuntimeError(
                "Attention slices may not cover exact-index tail padding: "
                f"max_q_end={max_q_end}, max_k_end={max_k_end}, "
                f"q_valid_len={q_valid_len}, k_valid_len={k_valid_len}"
            )
        return
    for slice_ in spec.slices:
        if int(slice_.row_index) != 0:
            raise RuntimeError(
                "Shared-prefix sparse block masks support exactly one packed row."
            )
        if slice_.mask_kind not in {AttnMaskKind.FULL, AttnMaskKind.CAUSAL}:
            raise RuntimeError(f"Unsupported attention mask kind: {slice_.mask_kind}")
        if (
            slice_.q_range.start < 0
            or slice_.q_range.end > int(spec.q_len)
            or slice_.k_range.start < 0
            or slice_.k_range.end > int(spec.k_len)
            or slice_.q_range.end < slice_.q_range.start
            or slice_.k_range.end < slice_.k_range.start
        ):
            raise RuntimeError(f"Attention slice is outside mask bounds: {slice_}")
        if slice_.q_range.end > q_valid_len or slice_.k_range.end > k_valid_len:
            raise RuntimeError(
                "Attention slices may not cover exact-index tail padding: "
                f"slice={slice_}, q_valid_len={q_valid_len}, k_valid_len={k_valid_len}"
            )


def build_block_mask_from_context(
    spec: FlexMaskSpec,
    *,
    context: PreparedBlockMaskContext,
    device: torch.device,
    sliding_window: int | None = None,
    validate: bool = True,
) -> BlockMask | None:
    if spec.q_len <= 0 or spec.k_len <= 0:
        return None
    if int(spec.exact_mask.q_token_indices.numel()) != int(spec.q_len):
        raise RuntimeError(
            "Exact stage q-token metadata length mismatch: "
            f"{int(spec.exact_mask.q_token_indices.numel())} != {int(spec.q_len)}"
        )
    if int(spec.exact_mask.k_token_indices.numel()) != int(spec.k_len):
        raise RuntimeError(
            "Exact stage k-token metadata length mismatch: "
            f"{int(spec.exact_mask.k_token_indices.numel())} != {int(spec.k_len)}"
        )
    if validate:
        _validate_supported_mask_spec(
            spec,
            source_len=context.source_len,
        )
    block_size = normalize_sparse_block_size(spec.block_size)
    return _build_sparse_block_mask(
        spec,
        device=device,
        context=context,
        sliding_window=sliding_window,
        block_size=block_size,
    )
