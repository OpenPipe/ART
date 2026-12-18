from __future__ import annotations

import math
from typing import Any, cast

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import divide
import numpy as np
import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask

from art.megatron.flex_attn.attention import (
    FlexAttentionWrapper,
    PrefixTreeAttentionState,
    _configure_softmax_offset,
    _triton_num_stages_2_head_dims,
)
from art.megatron.flex_attn.compiled import prepare_sparse_flex_attention

from .block_mask import build_block_mask_from_context, prepare_block_mask_context
from .executor import run_context_parallel
from .types import (
    ArtContextParallelState,
    AttnMaskKind,
    AttnSlice,
    ExactMaskMetadata,
    FlexMaskSpec,
    TokenRange,
)


def install_gemma4_attention_boundary(core: Any) -> None:
    """Keep CP scheduling, mask selection and the Flex kernel cache out of Dynamo.

    The provider has already bound the window and head geometry to this
    layer. Only the packed sequence and mask tables change between calls.
    CP stages mark their own dynamic axes in the executor. Do the same for
    the dense CP1 and gathered vision paths before entering compiled Flex.
    """
    if getattr(core, "_art_gemma4_eager_boundary", False):
        return
    core.forward = torch.compiler.disable(core.forward)
    dense = getattr(core, "dense_kernel", None)
    if dense is None:
        # CP1 Core normally forces static shapes to protect the old scalar
        # window closure. That specializes the mask length even when Q/K are
        # marked dynamic. Edge's first static d512 Triton reduction also
        # rounds differently from every subsequent dynamic call. Start both
        # eager and compiled trainers with the steady-state Flex kernel.
        dense = core.flex_attention
        dense.forward = torch._dynamo.config.patch(assume_static_by_default=False)(
            dense.forward
        )
    dense.register_forward_pre_hook(_prepare_gemma4_flex, with_kwargs=True)
    core._art_gemma4_eager_boundary = True


def _prepare_gemma4_flex(
    module: Any, args: tuple[Tensor, ...], kwargs: dict[str, Any]
) -> None:
    q, k, v = args
    prepare_sparse_flex_attention(
        q, k, v, block_mask=kwargs["block_mask"], enable_gqa=kwargs["enable_gqa"]
    )


def _vision_key_indices(
    keys: Tensor,
    queries: Tensor,
    positions: np.ndarray,
    window: int,
    block_size: int,
) -> Tensor | None:
    """Drop only whole KV blocks unreachable by *any* local query.

    Both the causal and same-image branches require |q_pos-k_pos| < window.
    Use logical positions, not offsets in the packed row. Repeated positions
    on other branches can only keep extra keys. Preserve rank-major order and
    tile boundaries for the existing Flex reductions and CP reduce-scatter.
    """
    q = queries.detach().cpu().flatten().numpy()
    q_pos = np.sort(positions[q[q >= 0]])
    if not q_pos.size:
        return None
    k = keys.numpy()
    k_pos = positions[k]
    lo = np.searchsorted(q_pos, k_pos - window, side="right")
    hi = np.searchsorted(q_pos, k_pos + window, side="left")
    keep = (k >= 0) & (lo < hi)
    blocks = np.logical_or.reduceat(keep, np.arange(0, k.size, block_size))
    # Avoid an extra copy for short or densely interleaved packs.
    if not blocks.any() or blocks.sum() * block_size * 2 > k.size:
        return None
    return torch.from_numpy(np.flatnonzero(blocks.repeat(block_size)[: k.size]))


def prepare_vision_sliding_masks(
    state: ArtContextParallelState,
    image_span_id: Tensor,
    local_positions: Tensor,
    device: torch.device,
) -> None:
    """Build once per packed row, in the rank-major order of gathered K/V.

    The causal CP schedule omits future peers entirely. Sliding vision layers
    need keys from both directions, including when an image crosses ranks.
    Only these layers gather K/V and use FlexAttention's own autograd mask.
    """
    layout = state.rank_plan.token_layout_index
    width = max(layout.token_counts_by_rank)
    keys = torch.full((len(layout.token_counts_by_rank), width), -1, dtype=torch.long)
    for rank, ranges in enumerate(layout.ownership_ranges_by_rank):
        for start, end, offset in ranges:
            keys[rank, offset : offset + end - start] = torch.arange(start, end)
    context = prepare_block_mask_context(
        group_ids=state.group_ids,
        parent_ids=state.parent_ids,
        input_pos=state.input_pos,
        image_span_id=image_span_id[0],
    )
    q_len = local_positions.numel()
    for variant in state.block_mask_variants:
        window = variant.sliding_window
        if window is None:
            continue
        assert context.input_pos_np is not None
        columns = keys.flatten()
        indices = _vision_key_indices(
            columns,
            local_positions,
            context.input_pos_np,
            window,
            variant.block_size[1],
        )
        cache = state.execution_cache.k_align_index_tensors
        cache.pop(("vision", window), None)
        if indices is not None:
            columns = columns.index_select(0, indices)
            cache["vision", window] = indices.to(device)
        k_len = columns.numel()
        spec = FlexMaskSpec(
            q_len=q_len,
            k_len=k_len,
            block_size=variant.block_size,
            slices=(
                AttnSlice(
                    TokenRange(0, q_len), TokenRange(0, k_len), AttnMaskKind.FULL, 0
                ),
            ),
            exact_mask=ExactMaskMetadata(
                local_positions.flatten(), columns, f"vision:{window}"
            ),
        )
        state.execution_cache.block_masks["vision", window] = (
            build_block_mask_from_context(
                spec,
                context=context,
                device=device,
                sliding_window=window,
                validate=False,
            )
        )


def _gather_vision_kv(
    tensor: Tensor, state: ArtContextParallelState, indices: Tensor | None
) -> Tensor:
    from torch.distributed._functional_collectives import (
        all_gather_tensor_autograd,
        wait_tensor,
    )

    counts = state.rank_plan.token_layout_index.token_counts_by_rank
    valid = counts[state.rank_plan.rank]
    # Strip local TP padding, then pad to a common collective size.
    padded = tensor[:valid]
    if (pad := max(counts) - valid) > 0:
        padded = torch.nn.functional.pad(padded, (0, 0, 0, 0, 0, 0, 0, pad))
    # Resolve the async wrapper before entering the compiled FlexAttention graph.
    gathered = wait_tensor(
        all_gather_tensor_autograd(padded.contiguous(), 0, state.cp_group)
    )
    # index_select saves only indices, so the full gather dies before V is
    # gathered. Its backward restores zero rows before the CP reduce-scatter.
    return gathered if indices is None else gathered.index_select(0, indices)


class ArtContextParallelCoreAttention(torch.nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float | None = None,
        softmax_scale: float | None = None,
        cp_comm_type: str | None = None,
        pg_collection: ProcessGroupCollection | None = None,
    ):
        super().__init__()
        del attn_mask_type, attention_type, attention_dropout, cp_comm_type
        self.layer_number = int(layer_number)
        self.config = config
        self.triton_num_stages_2_head_dims = _triton_num_stages_2_head_dims(config)
        self.dense_kernel = FlexAttentionWrapper(
            triton_num_stages_2_head_dims=self.triton_num_stages_2_head_dims
        )

        if pg_collection is None:
            tp_world_size = self.config.tensor_model_parallel_size
        else:
            tp_world_size = pg_collection.tp.size()

        kv_channels = self.config.kv_channels
        assert kv_channels is not None, "Megatron config must provide kv_channels."
        projection_size = kv_channels * self.config.num_attention_heads
        self.hidden_size_per_partition = divide(projection_size, tp_world_size)
        num_query_groups = (
            self.config.num_query_groups or self.config.num_attention_heads
        )
        self.num_attention_heads_per_partition = divide(
            self.config.num_attention_heads,
            tp_world_size,
        )
        self.num_query_groups_per_partition = divide(num_query_groups, tp_world_size)

        if softmax_scale is None:
            head_dim = divide(projection_size, self.config.num_attention_heads)
            self.softmax_scale = 1.0 / math.sqrt(head_dim)
        else:
            self.softmax_scale = softmax_scale
        _configure_softmax_offset(
            self,
            self.config,
            self.num_attention_heads_per_partition,
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor,
        attn_mask_type: AttnMaskType | None = None,
        attention_bias: Any = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> Tensor:
        del attention_mask, attn_mask_type
        assert packed_seq_params is None, (
            "PackedSeqParams is not used in the ART context parallel attention path."
        )

        window = getattr(self, "art_sliding_window", None)
        if isinstance(attention_bias, ArtContextParallelState) and window is not None:
            vision_mask = attention_bias.execution_cache.block_masks.get(
                ("vision", window)
            )
            if vision_mask is not None:
                indices = attention_bias.execution_cache.k_align_index_tensors.get(
                    ("vision", window)
                )
                key = _gather_vision_kv(key, attention_bias, indices)
                value = _gather_vision_kv(value, attention_bias, indices)
                attention_bias = vision_mask

        if isinstance(attention_bias, ArtContextParallelState):
            assert query.ndim == 4 and key.ndim == 4 and value.ndim == 4, (
                "ART context parallel attention expects [S, B, H, D] inputs."
            )
            assert query.size(1) == 1 and key.size(1) == 1 and value.size(1) == 1, (
                "ART context parallel attention only supports exactly one packed sequence at a time."
            )
            out = run_context_parallel(
                query=query,
                key=key,
                value=value,
                state=attention_bias,
                scale=self.softmax_scale,
                enable_gqa=self.num_attention_heads_per_partition
                != self.num_query_groups_per_partition,
                compile_enabled=True,
                sliding_window=window,
                triton_num_stages_2_head_dims=self.triton_num_stages_2_head_dims,
                softmax_offset=cast(Tensor | None, getattr(self, "softmax_offset")),
            )
        else:
            if isinstance(attention_bias, PrefixTreeAttentionState):
                block_mask = attention_bias.block_mask_for_window(window)
            else:
                assert isinstance(attention_bias, BlockMask), (
                    "Expected ArtContextParallelState, PrefixTreeAttentionState, or BlockMask in attention_bias."
                )
                block_mask = attention_bias
            q = query.permute(1, 2, 0, 3)
            k = key.permute(1, 2, 0, 3)
            v = value.permute(1, 2, 0, 3)
            out_dense = self.dense_kernel(
                q,
                k,
                v,
                block_mask=block_mask,
                scale=self.softmax_scale,
                enable_gqa=self.num_attention_heads_per_partition
                != self.num_query_groups_per_partition,
                softmax_offset=cast(Tensor | None, getattr(self, "softmax_offset")),
            )
            out = out_dense.permute(2, 0, 1, 3).contiguous()

        out = out.reshape(out.size(0), out.size(1), self.hidden_size_per_partition)
        return out
