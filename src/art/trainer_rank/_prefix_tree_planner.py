"""Deterministic, shape-only building blocks for TrainerRank planning.

This module deliberately contains no Megatron, CUDA, distributed, or model
dependencies.  It describes prefix trees and local subforward plans using
immutable integer-valued records so every participating rank can independently
arrive at the same fingerprints and ordering.

The policy that predicts execution time lives above these primitives.  In
particular, :func:`prefix_tree_layout_candidates` constructs the mandatory
unbounded candidate family, and :func:`select_prefix_tree_layout`
composes the candidate family, the calibrated production score, and the
bounded nonuniform refinement search into the one production selection entry
point.

Provenance: adopted from the holistic-planner research implementation frozen
2026-08-31, whose behavior was sealed by the final acceptance campaign
(oracle-exact bounded search on synthetic corpora; GPU win/tie cells).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import heapq
from itertools import combinations
import json
import struct
from typing import TYPE_CHECKING, Literal, TypeAlias, overload

import torch

if TYPE_CHECKING:
    from art.megatron.vision import ImageInput

    from ._planner_cost import ReRanker

Fingerprint: TypeAlias = str
DecisionSet: TypeAlias = frozenset[int]
FixedPointScore: TypeAlias = int | tuple[int, ...]

_TREE_SCHEMA_VERSION = 2
_LAYOUT_SCHEMA_VERSION = 2
_PARTITION_SCHEMA_VERSION = 1
GDN_CP_PREFIX_TREE_CHUNK_SIZE = 64


_U64 = struct.Struct("<Q")
_I64 = struct.Struct("<q")
_TOKEN_ROW_FINGERPRINT_DOMAIN = b"art.trainer_rank.canonical_token_row.v2\0"
_MULTIMODAL_ROW_FINGERPRINT_DOMAIN = b"art.trainer_rank.canonical_multimodal_row.v1\0"
_TOKEN_ROWS_FINGERPRINT_DOMAIN = b"art.trainer_rank.canonical_token_rows.v2\0"


def _fingerprint(payload: object) -> Fingerprint:
    """Hash a JSON-compatible canonical payload."""

    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def canonical_token_row_fingerprint(
    tokens: Iterable[int],
    *,
    images: Sequence[ImageInput] = (),
) -> Fingerprint:
    """Hash one token row with an explicit, cross-process int64 encoding.

    Tensor rows take a vectorized path that produces byte-identical digests:
    little-endian int64 element bytes followed by the element count.
    When ``images`` is non-empty, folds each image span's
    ``(offset, num_tokens, grid_thw, sha256)`` into a domain-separated digest.
    """

    digest = hashlib.sha256()
    digest.update(
        _MULTIMODAL_ROW_FINGERPRINT_DOMAIN if images else _TOKEN_ROW_FINGERPRINT_DOMAIN
    )
    if isinstance(tokens, torch.Tensor):
        row = tokens.detach().reshape(-1).cpu().to(dtype=torch.long).contiguous()
        digest.update(row.numpy().astype("<i8", copy=False).tobytes())
        digest.update(_U64.pack(int(row.numel())))
    else:
        count = 0
        for token in tokens:
            value = int(token)
            if value < -(1 << 63) or value >= 1 << 63:
                raise ValueError(f"token ID is outside signed int64: {value}")
            digest.update(_I64.pack(value))
            count += 1
        # Length suffixing distinguishes the domain even if the encoding changes
        # to a variable-width representation in a future schema.
        digest.update(_U64.pack(count))
    if images:
        ordered = sorted(images, key=lambda img: (img.offset, img.num_tokens))
        digest.update(_U64.pack(len(ordered)))
        for img in ordered:
            digest.update(_U64.pack(img.offset))
            digest.update(_U64.pack(img.num_tokens))
            digest.update(_U64.pack(img.grid_thw[0]))
            digest.update(_U64.pack(img.grid_thw[1]))
            digest.update(_U64.pack(img.grid_thw[2]))
            sha_bytes = img.sha256.encode("utf-8")
            digest.update(_U64.pack(len(sha_bytes)))
            digest.update(sha_bytes)
    return digest.hexdigest()


def canonical_token_rows_fingerprint(
    rows: Sequence[tuple[int, str]],
) -> Fingerprint:
    """Compose ordered row digests without reading their tokens again."""

    digest = hashlib.sha256()
    digest.update(_TOKEN_ROWS_FINGERPRINT_DOMAIN)
    digest.update(_U64.pack(len(rows)))
    for length, fingerprint in rows:
        digest.update(_U64.pack(length))
        try:
            encoded = bytes.fromhex(fingerprint)
        except ValueError as exc:
            raise ValueError("canonical row fingerprint must be hexadecimal") from exc
        if len(encoded) != hashlib.sha256().digest_size:
            raise ValueError("canonical row fingerprint must be SHA-256")
        digest.update(encoded)
    return digest.hexdigest()


def _token_row(sequence: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Normalize one input row to a contiguous CPU int64 tensor."""

    if isinstance(sequence, torch.Tensor):
        row = sequence.detach().reshape(-1)
        if row.device.type != "cpu":
            row = row.cpu()
        return row.to(dtype=torch.long).contiguous()
    return torch.as_tensor(tuple(int(token) for token in sequence), dtype=torch.long)


@dataclass(frozen=True, slots=True)
class CanonicalSegment:
    """One maximal segment of a full, unbounded radix tree."""

    index: int
    parent_index: int | None
    sequence_indices: tuple[int, ...]
    start: int
    end: int
    depth: int

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def shareable(self) -> bool:
        return len(self.sequence_indices) > 1


@dataclass(frozen=True, slots=True)
class CanonicalPrefixTree:
    """Canonical full radix tree for one checkpoint-equivalent sequence set."""

    sequence_lengths: tuple[int, ...]
    segments: tuple[CanonicalSegment, ...]
    terminal_segment_indices: tuple[int, ...]
    sequence_indices_by_terminal: tuple[tuple[int, ...], ...]
    decision_indices: tuple[int, ...]
    content_fingerprint: Fingerprint
    structure_fingerprint: Fingerprint
    fingerprint: Fingerprint
    # Retain already-computed row commitments for packing-independent telemetry.
    row_fingerprints: tuple[Fingerprint, ...]

    @property
    def maximum_shared_depth(self) -> int:
        return max(
            (self.segments[index].depth for index in self.decision_indices),
            default=0,
        )


@dataclass(frozen=True, slots=True)
class PlannedSegment:
    """One physical segment after applying arbitrary share/replay decisions."""

    sequence_indices: tuple[int, ...]
    start: int
    end: int
    parent_segment_index: int | None
    canonical_segment_index: int | None

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class PrefixTreeLayout:
    """A materialization-independent prefix-sharing layout."""

    tree_fingerprint: Fingerprint
    selected_decisions: DecisionSet
    segments: Sequence[PlannedSegment]
    packed_tokens: int
    maximum_depth: int
    fingerprint: Fingerprint


@dataclass(frozen=True, slots=True)
class _PlannedSegments(Sequence[PlannedSegment]):
    """Lazily expose one layout's segments without retaining every candidate.

    A deep radix tree has linearly many distinct uniform-depth and
    effective-span candidates.  Eagerly storing every candidate's linearly
    sized segment tuple makes the mandatory family quadratic in memory and
    spends most of its time allocating short-lived dataclasses.  The selected
    decision set and canonical tree determine the tuple exactly, so retain that
    compact representation and replay the deterministic parent-order walk only
    for candidates a scorer or materializer actually inspects.
    """

    tree: CanonicalPrefixTree
    selected_decisions: DecisionSet
    segment_count: int

    def __len__(self) -> int:
        return self.segment_count

    def __iter__(self) -> Iterator[PlannedSegment]:
        return _iter_planned_segments(self.tree, self.selected_decisions)

    @overload
    def __getitem__(self, index: int) -> PlannedSegment: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[PlannedSegment]: ...

    def __getitem__(
        self, index: int | slice
    ) -> PlannedSegment | Sequence[PlannedSegment]:
        # Random access is not used by the hot planner path.  Keeping it here
        # makes the object a normal Sequence for diagnostics and tests.
        values = tuple(self)
        return values[index]


@dataclass(frozen=True, slots=True)
class LayoutCandidate:
    """A distinct mandatory layout and all policies that produced it."""

    layout: PrefixTreeLayout
    labels: tuple[str, ...]
    effective_span_thresholds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CanonicalPrefixDFSOrder:
    """Canonical DFS leaf permutation and sharing metadata for one group."""

    order: tuple[int, ...]
    has_shared_prefix: bool
    has_proper_shared_subtree: bool


def _terminal_sequence_indices(
    sequence_count: int,
    segments: Sequence[CanonicalSegment],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    terminal_segment_indices: list[int | None] = [None] * sequence_count
    for segment in segments:
        for sequence_index in segment.sequence_indices:
            terminal_segment_indices[sequence_index] = segment.index
    if any(index is None for index in terminal_segment_indices):
        raise AssertionError("canonical tree does not cover every sequence")
    terminal_values = tuple(
        int(index) for index in terminal_segment_indices if index is not None
    )
    sequences_by_terminal: list[list[int]] = [[] for _ in segments]
    for sequence_index, terminal_index in enumerate(terminal_values):
        sequences_by_terminal[terminal_index].append(sequence_index)
    return terminal_values, tuple(tuple(indices) for indices in sequences_by_terminal)


def _finalize_canonical_prefix_tree(
    *,
    sequence_lengths: tuple[int, ...],
    segments: tuple[CanonicalSegment, ...],
    row_fingerprints: tuple[Fingerprint, ...],
) -> CanonicalPrefixTree:
    """Finalize shared tree identities and terminal metadata exactly once."""

    content_fingerprint = canonical_token_rows_fingerprint(
        tuple(zip(sequence_lengths, row_fingerprints, strict=True))
    )
    structure_payload = {
        "schema": _TREE_SCHEMA_VERSION,
        "sequence_lengths": sequence_lengths,
        "segments": tuple(
            (
                segment.parent_index,
                segment.sequence_indices,
                segment.start,
                segment.end,
            )
            for segment in segments
        ),
    }
    structure_fingerprint = _fingerprint(structure_payload)
    tree_fingerprint = _fingerprint(
        {
            "schema": _TREE_SCHEMA_VERSION,
            "content": content_fingerprint,
            "structure": structure_fingerprint,
        }
    )
    terminal_values, sequences_by_terminal = _terminal_sequence_indices(
        len(sequence_lengths), segments
    )
    return CanonicalPrefixTree(
        sequence_lengths=sequence_lengths,
        segments=segments,
        terminal_segment_indices=terminal_values,
        sequence_indices_by_terminal=sequences_by_terminal,
        decision_indices=tuple(
            segment.index for segment in segments if segment.shareable
        ),
        content_fingerprint=content_fingerprint,
        structure_fingerprint=structure_fingerprint,
        fingerprint=tree_fingerprint,
        row_fingerprints=row_fingerprints,
    )


def canonical_prefix_tree_chunk_size(*, uses_gdn: bool, cp_size: int) -> int:
    """Return shared-prefix alignment granularity for canonical radix trees.

    FLA's gated-delta recurrence uses 64-token WY chunks. On ``CP == 1``,
    ``_build_chunk_aligned_cp1_tree_buckets`` aligns shared prefixes during GDN
    bucket construction; on ``CP > 1`` with GDN, aligning shared prefix splits
    to 64-token boundaries in the canonical radix tree ensures no WY chunk is
    ever split mid-chunk across ranks or tree depth boundaries.
    """

    return GDN_CP_PREFIX_TREE_CHUNK_SIZE if uses_gdn and cp_size > 1 else 1


def _normalize_canonical_prefix_rows(
    sequences: Iterable[Sequence[int] | torch.Tensor],
    *,
    images: Sequence[Sequence[ImageInput]] | None = None,
) -> tuple[
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    tuple[tuple[ImageInput, ...], ...],
]:
    raw_rows = tuple(_token_row(sequence) for sequence in sequences)
    if not raw_rows:
        raise ValueError("a canonical prefix tree requires at least one sequence")
    if any(int(row.numel()) == 0 for row in raw_rows):
        raise ValueError("prefix-tree sequences must not be empty")

    if images is not None and any(images):
        from art.megatron.vision import encode_image_aware_token_rows

        images_by_seq = tuple(tuple(seq_images) for seq_images in images)
        rows = encode_image_aware_token_rows(raw_rows, images_by_seq)
    else:
        images_by_seq = tuple(() for _ in raw_rows)
        rows = raw_rows
    return raw_rows, rows, images_by_seq


def _build_canonical_prefix_segments(
    rows: Sequence[torch.Tensor],
    *,
    chunk_size: int = 1,
) -> tuple[tuple[int, ...], tuple[CanonicalSegment, ...]]:
    lengths = tuple(int(row.numel()) for row in rows)
    row_views = tuple(memoryview(row.numpy()) for row in rows)
    segments: list[CanonicalSegment] = []
    tasks: list[tuple[tuple[int, ...], int, int | None]] = [
        (tuple(range(len(rows))), 0, None)
    ]
    while tasks:
        indices, start, parent_index = tasks.pop()
        active = tuple([index for index in indices if lengths[index] > start])
        if not active:
            continue
        depth = 1 if parent_index is None else segments[parent_index].depth + 1
        if len(active) == 1:
            segment_index = len(segments)
            segments.append(
                CanonicalSegment(
                    index=segment_index,
                    parent_index=parent_index,
                    sequence_indices=active,
                    start=start,
                    end=lengths[active[0]],
                    depth=depth,
                )
            )
            continue

        shared_end = lengths[active[0]]
        for index in active[1:]:
            row_len = lengths[index]
            if row_len < shared_end:
                shared_end = row_len
        cursor = start
        if shared_end > start:
            ref = row_views[active[0]]
            first_token = ref[start]
            all_match_first = True
            for index in active[1:]:
                if row_views[index][start] != first_token:
                    all_match_first = False
                    break
            if all_match_first:
                limit = shared_end
                for index in active[1:]:
                    row_view = row_views[index]
                    if (
                        limit - start <= 256
                        and row_view[start + 1 : limit] == ref[start + 1 : limit]
                    ):
                        continue
                    lo = start + 1
                    hi = limit
                    step = 1
                    while lo < hi:
                        probe = lo + step
                        if probe > hi:
                            probe = hi
                        if row_view[lo:probe] == ref[lo:probe]:
                            lo = probe
                            step <<= 1
                        else:
                            hi = probe
                            break
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if row_view[lo : mid + 1] == ref[lo : mid + 1]:
                            lo = mid + 1
                        else:
                            hi = mid
                    limit = lo
                    if limit == start + 1:
                        break
                cursor = limit
        all_terminate = cursor > start and all(
            lengths[index] == cursor for index in active
        )
        aligned_cursor = (
            cursor
            if all_terminate
            else start + ((cursor - start) // chunk_size) * chunk_size
        )
        if aligned_cursor > start:
            segment_index = len(segments)
            segments.append(
                CanonicalSegment(
                    index=segment_index,
                    parent_index=parent_index,
                    sequence_indices=active,
                    start=start,
                    end=aligned_cursor,
                    depth=depth,
                )
            )
            if not all_terminate:
                tasks.append((active, aligned_cursor, segment_index))
            continue

        # Preserve first-seen sibling order.  Pushing in reverse makes the
        # explicit stack produce the same order as a deterministic DFS.
        # When 0 <= cursor - start < chunk_size, branch at `cursor` so
        # sequences ending at `cursor` peel off together as a deduplicated
        # terminal leaf group (no continuing children, so no chunk split) and
        # continuing sequences group by their diverging token.
        branch_pos = cursor
        groups: dict[int, list[int]] = {}
        leaves: list[int] = []
        sibling_order: list[tuple[str, int]] = []
        for sequence_index in active:
            if lengths[sequence_index] == branch_pos:
                if not leaves:
                    sibling_order.append(("leaves", 0))
                leaves.append(sequence_index)
            else:
                token = int(row_views[sequence_index][branch_pos])
                if token not in groups:
                    groups[token] = []
                    sibling_order.append(("group", token))
                groups[token].append(sequence_index)
        for kind, value in reversed(sibling_order):
            if kind == "leaves":
                tasks.append((tuple(leaves), start, parent_index))
            else:
                tasks.append((tuple(groups[value]), start, parent_index))

    del row_views
    return lengths, tuple(segments)


def canonical_prefix_tree_dfs_order(
    sequences: Iterable[Sequence[int] | torch.Tensor],
    *,
    chunk_size: int = 1,
    images: Sequence[Sequence[ImageInput]] | None = None,
) -> CanonicalPrefixDFSOrder:
    """Compute canonical DFS leaf order without hashing row fingerprints.

    Produces the exact same leaf permutation as iterating
    ``build_canonical_prefix_tree(...).sequence_indices_by_terminal``,
    preserving first-seen sibling order. When no two sequences share a prefix,
    ``order`` is the identity ``(0, 1, ..., N - 1)`` and both sharing flags are
    ``False``.
    """

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    _raw_rows, rows, _images_by_seq = _normalize_canonical_prefix_rows(
        sequences, images=images
    )
    sequence_count = len(rows)
    if sequence_count == 1:
        return CanonicalPrefixDFSOrder(
            order=(0,),
            has_shared_prefix=False,
            has_proper_shared_subtree=False,
        )
    lengths, segments = _build_canonical_prefix_segments(rows, chunk_size=chunk_size)
    _, sequences_by_terminal = _terminal_sequence_indices(len(lengths), segments)
    order = tuple(
        index
        for terminal_indices in sequences_by_terminal
        for index in terminal_indices
    )
    has_shared_prefix = False
    has_proper_shared_subtree = False
    for segment in segments:
        count = len(segment.sequence_indices)
        if count > 1:
            has_shared_prefix = True
            if count < sequence_count:
                has_proper_shared_subtree = True
                break
    return CanonicalPrefixDFSOrder(
        order=order,
        has_shared_prefix=has_shared_prefix,
        has_proper_shared_subtree=has_proper_shared_subtree,
    )


def build_canonical_prefix_tree(
    sequences: Iterable[Sequence[int] | torch.Tensor],
    *,
    chunk_size: int = 1,
    images: Sequence[Sequence[ImageInput]] | None = None,
) -> CanonicalPrefixTree:
    """Build a full radix tree iteratively, with no depth limit.

    The input order is semantic: sequence indices and first-seen sibling order
    are retained.  Parents are always emitted before children, which permits
    all subsequent transforms to remain iterative as well.

    When ``chunk_size > 1``, every multi-sequence internal shared prefix
    segment length is floored to a multiple of ``chunk_size`` so downstream
    chunked kernels (such as FLA's 64-token GDN WY chunks on ``CP > 1``) never
    split a chunk mid-way across a shared-prefix boundary. Exact full-sequence
    duplicate leaves have no continuing child segments and are deduplicated as
    a single terminal shared leaf without splitting any chunk.

    When ``images`` is provided and non-empty, image positions are mapped to
    image-hash-aware virtual keys so distinct images of identical dimensions
    never share prefix-tree nodes.
    """

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    raw_rows, rows, images_by_seq = _normalize_canonical_prefix_rows(
        sequences, images=images
    )
    lengths, segments = _build_canonical_prefix_segments(rows, chunk_size=chunk_size)
    return _finalize_canonical_prefix_tree(
        sequence_lengths=lengths,
        segments=segments,
        row_fingerprints=tuple(
            canonical_token_row_fingerprint(row, images=seq_images)
            for row, seq_images in zip(raw_rows, images_by_seq, strict=True)
        ),
    )


def plan_prefix_tree_layout(
    tree: CanonicalPrefixTree,
    selected_decisions: Iterable[int],
) -> PrefixTreeLayout:
    """Apply an arbitrary set of share/replay decisions to ``tree``."""

    selected = frozenset(int(index) for index in selected_decisions)
    unknown = selected.difference(tree.decision_indices)
    if unknown:
        raise ValueError(f"unknown or unshareable decisions: {sorted(unknown)}")

    packed_tokens, maximum_depth, segment_count = _layout_shape(tree, selected)
    layout_payload = {
        "schema": _LAYOUT_SCHEMA_VERSION,
        "tree": tree.fingerprint,
        # The full canonical tree plus this set uniquely determines segment
        # spans, ordering, and parents.  Hashing the derived segment tuple again
        # made deep candidate generation quadratic without adding identity.
        "selected": tuple(sorted(selected)),
    }
    return PrefixTreeLayout(
        tree_fingerprint=tree.fingerprint,
        selected_decisions=selected,
        segments=_PlannedSegments(tree, selected, segment_count),
        packed_tokens=packed_tokens,
        maximum_depth=maximum_depth,
        fingerprint=_fingerprint(layout_payload),
    )


def _nearest_selected_segments(
    tree: CanonicalPrefixTree,
    selected: DecisionSet,
) -> tuple[list[int | None], list[int | None]]:
    nearest: list[int | None] = [None] * len(tree.segments)
    selected_parents: list[int | None] = [None] * len(tree.segments)
    for canonical in tree.segments:
        parent = (
            None if canonical.parent_index is None else nearest[canonical.parent_index]
        )
        if canonical.index in selected:
            selected_parents[canonical.index] = parent
            nearest[canonical.index] = canonical.index
        else:
            nearest[canonical.index] = parent
    return nearest, selected_parents


def _layout_shape(
    tree: CanonicalPrefixTree,
    selected: DecisionSet,
) -> tuple[int, int, int]:
    """Compute layout metrics without allocating the derived segment tuple."""

    nearest, selected_parents = _nearest_selected_segments(tree, selected)
    selected_depths = [0] * len(tree.segments)
    packed_tokens = 0
    maximum_depth = 0
    segment_count = len(selected)
    for canonical in tree.segments:
        if canonical.index not in selected:
            continue
        parent = selected_parents[canonical.index]
        start = 0 if parent is None else tree.segments[parent].end
        if start >= canonical.end:
            raise ValueError("a selected canonical segment has an empty span")
        depth = 1 if parent is None else selected_depths[parent] + 1
        selected_depths[canonical.index] = depth
        if depth > maximum_depth:
            maximum_depth = depth
        packed_tokens += canonical.end - start

    for terminal, sequence_indices in enumerate(tree.sequence_indices_by_terminal):
        if not sequence_indices:
            continue
        deepest = nearest[terminal]
        start = 0 if deepest is None else tree.segments[deepest].end
        sequence_length = tree.sequence_lengths[sequence_indices[0]]
        if start >= sequence_length:
            continue
        segment_count += len(sequence_indices)
        packed_tokens += (sequence_length - start) * len(sequence_indices)
        depth = 1 if deepest is None else selected_depths[deepest] + 1
        if depth > maximum_depth:
            maximum_depth = depth
    return packed_tokens, maximum_depth, segment_count


def _iter_planned_segments(
    tree: CanonicalPrefixTree,
    selected: DecisionSet,
) -> Iterator[PlannedSegment]:
    """Yield the exact parent-before-child layout in canonical event order."""

    nearest, selected_parents = _nearest_selected_segments(tree, selected)
    planned_by_canonical: list[int | None] = [None] * len(tree.segments)
    planned_index = 0
    for canonical in tree.segments:
        if canonical.index in selected:
            parent_canonical = selected_parents[canonical.index]
            parent_segment = (
                None
                if parent_canonical is None
                else planned_by_canonical[parent_canonical]
            )
            if parent_canonical is not None and parent_segment is None:
                raise AssertionError("selected parent was not emitted before its child")
            start = (
                0 if parent_canonical is None else tree.segments[parent_canonical].end
            )
            yield PlannedSegment(
                sequence_indices=canonical.sequence_indices,
                start=start,
                end=canonical.end,
                parent_segment_index=parent_segment,
                canonical_segment_index=canonical.index,
            )
            planned_by_canonical[canonical.index] = planned_index
            planned_index += 1

        sequence_indices = tree.sequence_indices_by_terminal[canonical.index]
        if not sequence_indices:
            continue
        deepest = nearest[canonical.index]
        start = 0 if deepest is None else tree.segments[deepest].end
        sequence_length = tree.sequence_lengths[sequence_indices[0]]
        if start >= sequence_length:
            continue
        for sequence_index in sequence_indices:
            parent_segment = None if deepest is None else planned_by_canonical[deepest]
            if deepest is not None and parent_segment is None:
                raise AssertionError("selected parent was not emitted before its tail")
            yield PlannedSegment(
                sequence_indices=(sequence_index,),
                start=start,
                end=sequence_length,
                parent_segment_index=parent_segment,
                canonical_segment_index=None,
            )
            planned_index += 1


def effective_span_decisions(
    tree: CanonicalPrefixTree,
    minimum_span: int,
) -> DecisionSet:
    """Select every shared node whose effective span reaches a threshold."""

    if minimum_span < 0:
        raise ValueError("minimum_span must be >= 0")
    decisions = set(tree.decision_indices)
    selected: set[int] = set()
    nearest_selected: list[int | None] = [None] * len(tree.segments)
    for segment in tree.segments:
        selected_parent = (
            None
            if segment.parent_index is None
            else nearest_selected[segment.parent_index]
        )
        start = 0 if selected_parent is None else tree.segments[selected_parent].end
        if segment.index in decisions and segment.end - start >= minimum_span:
            selected.add(segment.index)
            nearest_selected[segment.index] = segment.index
        else:
            nearest_selected[segment.index] = selected_parent
    return frozenset(selected)


def _iter_effective_span_transitions(
    tree: CanonicalPrefixTree,
    *,
    include_decisions: bool = True,
) -> Iterator[tuple[int, DecisionSet | None]]:
    """Yield every exact transition threshold (and optionally decision set).

    For any integer threshold ``t``, ``effective_span_decisions(tree, t)`` is
    constant until ``t`` exceeds the minimum effective span among currently
    selected decision nodes. Advancing ``t`` directly to ``min_span + 1`` and
    incrementally re-evaluating only affected subtrees visits every distinct
    effective-span layout exactly once, avoiding ``O(D^2)`` redundant
    ancestor-pair breakpoints on deep variable-turn trees.
    """

    decisions = tree.decision_indices
    if not decisions:
        yield (1, frozenset() if include_decisions else None)
        return

    d_count = len(decisions)
    pos_by_seg = {seg_idx: pos for pos, seg_idx in enumerate(decisions)}
    nearest_dec = [-1] * len(tree.segments)
    dec_parent = [-1] * d_count
    dec_children: list[list[int]] = [[] for _ in range(d_count)]
    dec_ends = [0] * d_count
    for segment in tree.segments:
        parent_pos = (
            -1 if segment.parent_index is None else nearest_dec[segment.parent_index]
        )
        pos = pos_by_seg.get(segment.index)
        if pos is not None:
            dec_parent[pos] = parent_pos
            if parent_pos >= 0:
                dec_children[parent_pos].append(pos)
            dec_ends[pos] = segment.end
            nearest_dec[segment.index] = pos
        else:
            nearest_dec[segment.index] = parent_pos

    selected = [False] * d_count
    nearest_end = [0] * d_count
    cur_span = [-1] * d_count
    active_set: set[int] = set()
    heap: list[tuple[int, int]] = []

    for i in range(d_count):
        parent_pos = dec_parent[i]
        start = 0 if parent_pos < 0 else nearest_end[parent_pos]
        end = dec_ends[i]
        span = end - start
        if span >= 1:
            selected[i] = True
            nearest_end[i] = end
            cur_span[i] = span
            heapq.heappush(heap, (span, i))
            if include_decisions:
                active_set.add(decisions[i])
        else:
            nearest_end[i] = start

    yield (1, frozenset(active_set) if include_decisions else None)

    while heap:
        while heap and (not selected[heap[0][1]] or cur_span[heap[0][1]] != heap[0][0]):
            heapq.heappop(heap)
        if not heap:
            break
        min_span = heap[0][0]
        threshold = min_span + 1
        dirty: list[int] = []
        in_dirty: set[int] = set()
        while heap and heap[0][0] <= min_span:
            span_val, node = heapq.heappop(heap)
            if selected[node] and cur_span[node] == span_val and node not in in_dirty:
                dirty.append(node)
                in_dirty.add(node)
        heapq.heapify(dirty)
        while dirty:
            node = heapq.heappop(dirty)
            in_dirty.discard(node)
            parent_pos = dec_parent[node]
            start = 0 if parent_pos < 0 else nearest_end[parent_pos]
            end = dec_ends[node]
            span = end - start
            old_sel = selected[node]
            new_sel = span >= threshold
            old_near = nearest_end[node]
            new_near = end if new_sel else start
            selected[node] = new_sel
            nearest_end[node] = new_near
            if new_sel:
                cur_span[node] = span
                heapq.heappush(heap, (span, node))
                if include_decisions and not old_sel:
                    active_set.add(decisions[node])
            else:
                cur_span[node] = -1
                if include_decisions and old_sel:
                    active_set.discard(decisions[node])
            if new_near != old_near:
                for child in dec_children[node]:
                    if child not in in_dirty:
                        in_dirty.add(child)
                        heapq.heappush(dirty, child)
        yield (threshold, frozenset(active_set) if include_decisions else None)


def effective_span_breakpoints(tree: CanonicalPrefixTree) -> tuple[int, ...]:
    """Return every distinct transition threshold for effective-span policy.

    Advances directly across exact effective-span transition thresholds so
    every layout reachable by ``effective_span_decisions(tree, t)`` for any
    nonnegative integer ``t`` is covered without imposing a tree depth bound
    or enumerating redundant ``O(D^2)`` ancestor-pair distances.
    """

    return tuple(
        threshold
        for threshold, _decisions in _iter_effective_span_transitions(
            tree,
            include_decisions=False,
        )
    )


def _uniform_decisions(tree: CanonicalPrefixTree, depth: int) -> DecisionSet:
    return frozenset(
        index for index in tree.decision_indices if tree.segments[index].depth <= depth
    )


def _candidate_tie_key(candidate: LayoutCandidate) -> tuple[object, ...]:
    return (
        len(candidate.layout.selected_decisions),
        candidate.layout.maximum_depth,
        len(candidate.layout.segments),
        candidate.layout.packed_tokens,
        tuple(sorted(candidate.layout.selected_decisions)),
    )


def prefix_tree_layout_candidates(
    tree: CanonicalPrefixTree,
) -> tuple[LayoutCandidate, ...]:
    """Build the complete deterministic mandatory candidate family.

    Equivalent layouts are emitted once, with all originating labels retained.
    The family contains no sharing, depth one, full sharing, every uniform
    depth, every effective-span transition, and the 90/95/99 percent physical
    token-savings plateaus.
    """

    labels: dict[DecisionSet, list[str]] = {}
    thresholds: dict[DecisionSet, list[int]] = {}

    def add(
        decisions: DecisionSet,
        label: str,
        *,
        threshold: int | None = None,
    ) -> None:
        current_labels = labels.setdefault(decisions, [])
        if label not in current_labels:
            current_labels.append(label)
        if threshold is not None:
            current_thresholds = thresholds.setdefault(decisions, [])
            if threshold not in current_thresholds:
                current_thresholds.append(threshold)

    no_sharing = frozenset()
    add(no_sharing, "no_sharing")
    add(no_sharing, "uniform_depth_0")
    maximum_depth = tree.maximum_shared_depth
    depth_one = _uniform_decisions(tree, 1)
    add(depth_one, "depth_one")
    add(depth_one, "uniform_depth_1")
    for depth in range(2, maximum_depth + 1):
        add(_uniform_decisions(tree, depth), f"uniform_depth_{depth}")

    for threshold, decisions in _iter_effective_span_transitions(
        tree,
        include_decisions=True,
    ):
        assert decisions is not None
        add(
            decisions,
            f"minimum_effective_span_{threshold}",
            threshold=threshold,
        )

    full_sharing = frozenset(tree.decision_indices)
    add(full_sharing, "full_sharing")

    layouts = {
        decisions: plan_prefix_tree_layout(tree, decisions) for decisions in labels
    }
    maximum_savings = (
        layouts[no_sharing].packed_tokens - layouts[full_sharing].packed_tokens
    )
    for percentage in (90, 95, 99):
        eligible = []
        for decisions, layout in layouts.items():
            savings = layouts[no_sharing].packed_tokens - layout.packed_tokens
            if maximum_savings > 0 and savings * 100 < maximum_savings * percentage:
                continue
            eligible.append(
                LayoutCandidate(
                    layout=layout,
                    labels=tuple(labels[decisions]),
                    effective_span_thresholds=tuple(thresholds.get(decisions, ())),
                )
            )
        if not eligible:
            raise AssertionError("full sharing must satisfy every savings plateau")
        plateau = min(eligible, key=_candidate_tie_key)
        add(plateau.layout.selected_decisions, f"savings_plateau_{percentage}")

    return tuple(
        LayoutCandidate(
            layout=layouts[decisions],
            labels=tuple(labels[decisions]),
            effective_span_thresholds=tuple(thresholds.get(decisions, ())),
        )
        for decisions in sorted(labels, key=lambda value: tuple(sorted(value)))
    )


def iter_all_prefix_tree_layouts(
    tree: CanonicalPrefixTree,
    *,
    exclude: Iterable[DecisionSet] = (),
) -> Iterator[PrefixTreeLayout]:
    """Yield every legal share/replay layout without a depth or count cutoff.

    This iterator is reserved for memory-feasibility recovery.  Normal
    performance planning uses :func:`prefix_tree_layout_candidates`; if that
    bounded family cannot find a feasible complete call, correctness requires
    considering every independent internal-subtree decision before reporting
    an OOM.  Layouts with more sharing are visited first because they usually
    reduce physical rows, but the ordering is only an optimization: no layout
    is omitted and there is no elapsed-time or candidate-count budget.

    ``exclude`` lets a caller skip layouts already evaluated by the bounded
    family while retaining deterministic exhaustive coverage of the residual
    decision space.
    """

    decisions = tree.decision_indices
    excluded = frozenset(frozenset(value) for value in exclude)
    for selected_count in range(len(decisions), -1, -1):
        for selected_tuple in combinations(decisions, selected_count):
            selected = frozenset(selected_tuple)
            if selected in excluded:
                continue
            yield plan_prefix_tree_layout(tree, selected)


def _normalize_score(score: FixedPointScore) -> tuple[int, ...]:
    values = (
        (score,) if isinstance(score, int) and not isinstance(score, bool) else score
    )
    if not isinstance(values, tuple) or not values:
        raise TypeError("layout scores must be a nonempty int tuple")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise TypeError("layout scores must contain only fixed-point integers")
    return values


def search_prefix_tree_layout(
    tree: CanonicalPrefixTree,
    score: Callable[[PrefixTreeLayout], FixedPointScore],
    *,
    refinement_work_budget: int,
    mandatory_candidates: Sequence[LayoutCandidate] | None = None,
):
    """Run the bounded nonuniform search and return its incumbent.

    The incumbent is provably no worse, under ``score``, than every mandatory
    anchor; with sufficient budget the bounded search recovers exhaustive
    optima on small trees (sealed research gate: oracle-exact on all corpus
    families at budget 2000).
    """

    from ._prefix_tree_performance_search import (
        search_nonuniform_prefix_tree_layouts,
    )

    return search_nonuniform_prefix_tree_layouts(
        tree,
        score,
        refinement_work_budget=refinement_work_budget,
        mandatory_candidates=mandatory_candidates,
    ).incumbent


def select_prefix_tree_layout(
    tree: CanonicalPrefixTree,
    *,
    cp_size: int,
    layers: int,
    uses_gdn: bool,
    refinement_work_budget: int,
    tp_size: int = 1,
    gdn_layers: int | None = None,
    coefficient_version: int | None = None,
    coefficients: Mapping[str, int] | None = None,
    reranker: "ReRanker | None" = None,
    plan_structure: Callable[[PrefixTreeLayout], tuple[int, int]] | None = None,
):
    """Production layout selection for one canonical tree.

    Composes the mandatory candidate family, the production score, and the
    bounded nonuniform refinement search.  Deterministic: identical trees,
    topology facts, and budgets yield identical layouts on every rank.
    ``gdn_layers`` defaults to ``layers`` when the model uses GDN;
    ``coefficients`` is the calibrated table for this runtime's execution
    class (default: the shipped dense table).

    With a ``reranker`` (execution classes whose shape is re-ranked, see
    ``select_scoring``) the cheap score only shortlists: its
    ``shortlist_size`` best layouts plus the ``incumbent`` anchor are priced
    by the context-parallel plan each produces, ``plan_structure(layout)`` =
    (remote wave count, largest per-rank token load), and the lowest
    second-stage score wins; ties keep the cheaper layout.
    """

    from ._planner_cost import COEFFICIENT_VERSION, prefix_tree_layout_score
    from ._prefix_tree_performance_search import (
        _candidate_rank_key,
        search_nonuniform_prefix_tree_layouts,
    )

    version = (
        COEFFICIENT_VERSION if coefficient_version is None else coefficient_version
    )

    def scorer(layout: PrefixTreeLayout) -> tuple[int, ...]:
        return prefix_tree_layout_score(
            layout,
            cp_size=cp_size,
            layers=layers,
            uses_gdn=uses_gdn,
            tp_size=tp_size,
            gdn_layers=gdn_layers,
            coefficient_version=version,
            coefficients=coefficients,
        )

    result = search_nonuniform_prefix_tree_layouts(
        tree,
        scorer,
        refinement_work_budget=refinement_work_budget,
        mandatory_candidates=prefix_tree_layout_candidates(tree),
    )
    if reranker is None:
        return result.incumbent
    if plan_structure is None:
        raise ValueError("re-ranking needs the plan structure of a layout")
    ranked = sorted(result.candidates, key=_candidate_rank_key)
    shortlist = list(ranked[: max(1, reranker.shortlist_size)])
    shortlist += [
        anchor
        for anchor in ranked
        if anchor.mandatory
        and reranker.incumbent in anchor.candidate.labels
        and anchor not in shortlist
    ]
    best: tuple[tuple[int, int], object] | None = None
    for position, candidate in enumerate(shortlist):
        wave_count, max_rank_tokens = plan_structure(candidate.layout)
        key = (
            reranker.score(
                layers=layers, wave_count=wave_count, max_rank_tokens=max_rank_tokens
            ),
            position,
        )
        if best is None or key < best[0]:
            best = (key, candidate)
    assert best is not None
    return best[1]


__all__ = [
    "CanonicalPrefixDFSOrder",
    "CanonicalPrefixTree",
    "CanonicalSegment",
    "DecisionSet",
    "Fingerprint",
    "FixedPointScore",
    "GDN_CP_PREFIX_TREE_CHUNK_SIZE",
    "LayoutCandidate",
    "PlannedSegment",
    "PrefixTreeLayout",
    "build_canonical_prefix_tree",
    "canonical_prefix_tree_chunk_size",
    "canonical_prefix_tree_dfs_order",
    "effective_span_breakpoints",
    "effective_span_decisions",
    "iter_all_prefix_tree_layouts",
    "plan_prefix_tree_layout",
    "prefix_tree_layout_candidates",
    "search_prefix_tree_layout",
    "select_prefix_tree_layout",
]
