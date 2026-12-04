"""Tensor materialization for TrainerRank-owned prefix-tree layouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from art.megatron.prefix_tree_packing import PrefixTreePack, PrefixTreePackSegment

from ._prefix_tree_planner import CanonicalPrefixTree, PrefixTreeLayout

if TYPE_CHECKING:
    from art.megatron.vision import ImageInput


def _segment_image_signature(
    seq_images: Sequence[ImageInput],
    start: int,
    end: int,
) -> tuple[tuple[int, int, str, tuple[int, int, int]], ...]:
    if not seq_images:
        return ()
    spans: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for img in seq_images:
        overlap_start = max(start, img.offset)
        overlap_end = min(end, img.offset + img.num_tokens)
        if overlap_start < overlap_end:
            spans.append(
                (
                    overlap_start - start,
                    overlap_end - start,
                    img.sha256,
                    img.grid_thw,
                )
            )
    return tuple(spans)


def materialize_prefix_tree_layout(
    sequences: Sequence[torch.Tensor],
    tree: CanonicalPrefixTree,
    layout: PrefixTreeLayout,
    *,
    verify_shared_tokens: bool = True,
    images: Sequence[Sequence[ImageInput]] | None = None,
    uses_mrope: bool = False,
    spatial_merge_size: int = 2,
) -> PrefixTreePack:
    """Materialize one already-selected layout without making policy choices.

    ``verify_shared_tokens`` re-checks that planned shared segments contain
    byte-identical tokens (and matching image spans when ``images`` is provided)
    across member rows. Callers that already verified content identity (e.g.
    via a content-hash cache key over these exact tensors) may disable it; on
    CUDA inputs each comparison is a device sync.
    """

    tensors = tuple(
        sequence.detach().reshape(-1).to(dtype=torch.long) for sequence in sequences
    )
    if not tensors:
        raise ValueError("a nonempty layout requires at least one sequence")
    if tuple(int(tensor.numel()) for tensor in tensors) != tree.sequence_lengths:
        raise ValueError("sequence lengths do not match the canonical tree")
    if layout.tree_fingerprint != tree.fingerprint:
        raise ValueError("layout belongs to a different canonical tree")
    devices = {tensor.device for tensor in tensors}
    if len(devices) != 1:
        raise ValueError("all sequences must be on the same device")
    device = tensors[0].device
    if images is not None and len(images) != len(tensors):
        raise ValueError(
            "images must have one entry per sequence, "
            f"got {len(images)} for {len(tensors)} sequences"
        )
    images_by_seq = (
        tuple(tuple(seq_images) for seq_images in images)
        if images is not None
        else tuple(() for _ in tensors)
    )
    has_images = any(images_by_seq)

    token_chunks: list[torch.Tensor] = []
    group_chunks: list[torch.Tensor] = []
    parent_chunks: list[torch.Tensor] = []
    position_chunks: list[torch.Tensor] = []
    positions_by_sequence: list[list[torch.Tensor]] = [[] for _ in tensors]
    packed_segments: list[PrefixTreePackSegment] = []
    cursor = 0
    for segment_index, segment in enumerate(layout.segments):
        rep_index = segment.sequence_indices[0]
        source = tensors[rep_index][segment.start : segment.end]
        if verify_shared_tokens:
            rep_img_sig = (
                _segment_image_signature(
                    images_by_seq[rep_index], segment.start, segment.end
                )
                if has_images
                else ()
            )
            for sequence_index in segment.sequence_indices[1:]:
                candidate = tensors[sequence_index][segment.start : segment.end]
                if not torch.equal(source, candidate):
                    raise ValueError("planned shared segment contains unequal tokens")
                if has_images:
                    cand_img_sig = _segment_image_signature(
                        images_by_seq[sequence_index], segment.start, segment.end
                    )
                    if cand_img_sig != rep_img_sig:
                        raise ValueError(
                            "planned shared segment contains unequal images"
                        )
        group_id = segment_index + 1
        parent_id = (
            group_id
            if segment.parent_segment_index is None
            else segment.parent_segment_index + 1
        )
        packed_positions = torch.arange(
            cursor,
            cursor + segment.length,
            dtype=torch.long,
            device=device,
        )
        token_chunks.append(source)
        group_chunks.append(
            torch.full((segment.length,), group_id, dtype=torch.long, device=device)
        )
        parent_chunks.append(
            torch.full((segment.length,), parent_id, dtype=torch.long, device=device)
        )
        position_chunks.append(
            torch.arange(segment.start, segment.end, dtype=torch.long, device=device)
        )
        for sequence_index in segment.sequence_indices:
            positions_by_sequence[sequence_index].append(packed_positions)
        packed_segments.append(
            PrefixTreePackSegment(
                sequence_indices=segment.sequence_indices,
                start=segment.start,
                end=segment.end,
                packed_start=cursor,
                group_id=group_id,
                parent_id=parent_id,
            )
        )
        cursor += segment.length

    position_ids = torch.cat(position_chunks).unsqueeze(0)
    mrope_position_ids: torch.Tensor | None = None
    if uses_mrope:
        if has_images:
            from art.megatron.vision import pack_mrope_position_ids

            mrope_position_ids = pack_mrope_position_ids(
                tree.sequence_lengths,
                packed_segments,
                images_by_seq,
                spatial_merge_size=spatial_merge_size,
                device=device,
            )
        else:
            mrope_position_ids = position_ids.unsqueeze(0).expand(3, 1, -1).contiguous()

    return PrefixTreePack(
        tokens=torch.cat(token_chunks).unsqueeze(0),
        group_ids=torch.cat(group_chunks).unsqueeze(0),
        parent_ids=torch.cat(parent_chunks).unsqueeze(0),
        position_ids=position_ids,
        positions_by_sequence=tuple(
            torch.cat(chunks) for chunks in positions_by_sequence
        ),
        segments=tuple(packed_segments),
        mrope_position_ids=mrope_position_ids,
    )
