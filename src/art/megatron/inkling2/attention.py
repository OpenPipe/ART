from __future__ import annotations

import copy
from typing import Any, cast

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.module import MegatronModule
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from art.megatron.inkling2.flex_attention import relative_sink_flex_attention
from art.megatron.inkling2.ops import (
    PrefixTreeSconvPlan,
    dynamic_short_conv,
    l2_clip,
    length_scaling_tau,
    static_short_conv,
    unweighted_rms_norm,
)
from art.megatron.inkling2.prefix_tree import (
    INKLING2_PAIRED_KV_A2A_ENV,
    inkling2_paired_kv_a2a_enabled,
    resolve_inkling2_state,
)
from art.megatron.inkling2.spec import require_inkling2_spec


def _linear(
    module: nn.Module,
    x: Tensor,
    lora: nn.Module | None = None,
    *,
    lora_x: Tensor | None = None,
) -> Tensor:
    out, bias = module(x)
    if bias is not None:
        out = out + bias
    if lora is not None:
        out = out + lora(x if lora_x is None else lora_x)
    return out


def _tp_sharded_param(tensor: Tensor, partition_dim: int) -> nn.Parameter:
    param = nn.Parameter(tensor)
    set_tensor_model_parallel_attributes(param, True, partition_dim, 1)
    return param


class Inkling2SelfAttention(MegatronModule):
    def __init__(
        self,
        config: Any,
        submodules: Any = None,
        layer_number: int = 1,
        attn_mask_type: Any = None,
        cp_comm_type: str | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        **_: Any,
    ) -> None:
        del submodules, attn_mask_type, cp_comm_type
        super().__init__(config=config)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "cp"]
            )
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        self.tp_size = int(self.tp_group.size()) if self.tp_group is not None else 1
        self.cp_group = pg_collection.cp
        self.sequence_parallel = bool(getattr(config, "sequence_parallel", False))

        self.linear_config = copy.copy(config)
        self.linear_config.sequence_parallel = False

        spec = require_inkling2_spec(config)
        self.layer_number = int(layer_number)
        self.layer_idx = self.layer_number - 1
        self.is_local = self.layer_idx in set(spec.local_layer_ids)

        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_query_groups)
        self.head_dim = int(config.kv_channels)
        if self.num_heads % self.tp_size != 0 or self.num_kv_heads % self.tp_size != 0:
            raise ValueError(
                f"TP={self.tp_size} must divide num_heads={self.num_heads} and "
                f"num_kv_heads={self.num_kv_heads}"
            )
        self.local_heads = self.num_heads // self.tp_size
        self.local_kv_heads = self.num_kv_heads // self.tp_size

        self.rel_dim = spec.d_rel
        self.sliding_window = spec.sliding_window_size
        self.window: int | None = self.sliding_window if self.is_local else None
        self.rel_extent = self.sliding_window if self.is_local else spec.rel_extent
        self.conv_width = spec.sconv_kernel_size
        self.qk_clip = spec.qk_l2_clip_threshold
        self.rel_clip = spec.rel_l2_clip_threshold
        self.use_value_norm = spec.use_value_norm_no_gamma
        self.log_scaling_n_floor = spec.log_scaling_n_floor
        self.log_scaling_alpha = spec.log_scaling_alpha
        self.rms_norm_eps = spec.rms_norm_eps

        hidden = int(config.hidden_size)
        self.wq_du = self._column_linear(hidden, self.num_heads * self.head_dim)
        self.wk_dv = self._column_linear(hidden, self.num_kv_heads * self.head_dim)
        self.wv_dv = self._column_linear(hidden, self.num_kv_heads * self.head_dim)
        self.wr_du = self._column_linear(hidden, self.num_heads * self.rel_dim)
        self.gate_attn = self._column_linear(hidden, self.num_heads * self.head_dim)
        self.attn_sink_proj = self._column_linear(hidden, self.num_heads)
        self.wo_ud: nn.Module = TERowParallelLinear(
            self.num_heads * self.head_dim,
            hidden,
            config=self.linear_config,
            init_method=config.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

        self.wq_du_lora: nn.Module | None = None
        self.wr_du_lora: nn.Module | None = None
        self.gate_attn_lora: nn.Module | None = None
        self.wk_dv_lora: nn.Module | None = None
        self.wv_dv_lora: nn.Module | None = None

        device = self.wq_du.weight.device
        dtype = config.params_dtype
        kv_width = self.local_kv_heads * self.head_dim

        self.q_l2_clip_scale = _tp_sharded_param(
            torch.ones(self.local_heads, self.head_dim, device=device, dtype=dtype), 0
        )
        self.rel_l2_clip_scale = _tp_sharded_param(
            torch.ones(self.local_heads, self.rel_dim, device=device, dtype=dtype), 0
        )
        self.rel_logits_proj = nn.Parameter(
            torch.zeros(self.rel_dim, self.rel_extent, device=device, dtype=dtype)
        )
        setattr(self.rel_logits_proj, "sum_gradients_across_tp_domain", True)

        if self.is_local:
            self.k_sconv_weight = _tp_sharded_param(
                torch.zeros(kv_width, 1, self.conv_width, device=device, dtype=dtype), 0
            )
            self.v_sconv_weight = _tp_sharded_param(
                torch.zeros(kv_width, 1, self.conv_width, device=device, dtype=dtype), 0
            )
        else:
            self.k_sconv_static = _tp_sharded_param(
                torch.zeros(self.conv_width, kv_width, device=device, dtype=dtype), 1
            )
            self.k_sconv_proj = _tp_sharded_param(
                torch.zeros(
                    self.local_kv_heads * self.conv_width,
                    hidden,
                    device=device,
                    dtype=dtype,
                ),
                0,
            )
            self.v_sconv_static = _tp_sharded_param(
                torch.zeros(self.conv_width, kv_width, device=device, dtype=dtype), 1
            )
            self.v_sconv_proj = _tp_sharded_param(
                torch.zeros(
                    self.local_kv_heads * self.conv_width,
                    hidden,
                    device=device,
                    dtype=dtype,
                ),
                0,
            )

        self.attn_sconv_weight = nn.Parameter(
            torch.zeros(hidden, 1, self.conv_width, device=device, dtype=dtype)
        )

    def _column_linear(
        self, input_size: int, output_size: int
    ) -> TEColumnParallelLinear:
        return TEColumnParallelLinear(
            input_size,
            output_size,
            config=self.linear_config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=self.tp_group,
        )

    def _gather_sp(self, tensor: Tensor) -> Tensor:
        if not self.sequence_parallel:
            return tensor
        return cast(
            Tensor,
            gather_from_sequence_parallel_region(
                tensor,
                tensor_parallel_output_grad=False,
                group=self.tp_group,
            ),
        )

    def _dynamic_conv_weights(self, source: Tensor, projection: Tensor) -> Tensor:
        if self.tp_size > 1:
            source = copy_to_tensor_model_parallel_region(source, group=self.tp_group)
        dyn = F.linear(source, projection.to(source.dtype))
        return dyn.view(*dyn.shape[:-1], self.local_kv_heads, self.conv_width)

    def _dynamic_conv(
        self,
        inputs: Tensor,
        source: Tensor,
        static_weight: Tensor,
        projection: Tensor,
        positions: Tensor,
        halo: PrefixTreeSconvPlan | None,
    ) -> Tensor:
        dyn = self._dynamic_conv_weights(source, projection)
        return dynamic_short_conv(inputs, static_weight, dyn, positions, halo=halo)

    def _dynamic_conv_pair(
        self,
        key: Tensor,
        value: Tensor,
        k_source: Tensor,
        v_source: Tensor,
        positions: Tensor,
        halo: PrefixTreeSconvPlan | None,
    ) -> tuple[Tensor, Tensor]:
        k_dyn = self._dynamic_conv_weights(k_source, self.k_sconv_proj)
        v_dyn = self._dynamic_conv_weights(v_source, self.v_sconv_proj)
        kv = dynamic_short_conv(
            torch.cat((key, value), dim=-1),
            torch.cat((self.k_sconv_static, self.v_sconv_static), dim=1),
            torch.cat((k_dyn, v_dyn), dim=-2),
            positions,
            halo=halo,
        )
        k_out, v_out = kv.chunk(2, dim=-1)
        return k_out, v_out

    def forward(
        self,
        query_source: Tensor,
        key_source: Tensor | None = None,
        value_source: Tensor | None = None,
        *,
        attention_bias: Any = None,
        packed_seq_params: Any = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        del position_ids
        key_source = query_source if key_source is None else key_source
        value_source = query_source if value_source is None else value_source

        gathered: dict[int, Tensor] = {}
        for src in (query_source, key_source, value_source):
            if id(src) not in gathered:
                gathered[id(src)] = self._gather_sp(src)
        xq = gathered[id(query_source)]
        xk = gathered[id(key_source)]
        xv = gathered[id(value_source)]

        seq_len, batch = int(xq.shape[0]), int(xq.shape[1])
        state = resolve_inkling2_state(
            attention_bias,
            packed_seq_params,
            seq_len=seq_len,
            batch=batch,
            device=xq.device,
            sconv_width=self.conv_width,
        )

        positions = state.positions
        sconv_halo = state.sconv_plan

        tp_lora_inputs: dict[int, Tensor] = {}
        if self.tp_size > 1:
            for src, needed in (
                (
                    xq,
                    self.wq_du_lora is not None
                    or self.wr_du_lora is not None
                    or self.gate_attn_lora is not None,
                ),
                (xk, self.wk_dv_lora is not None),
                (xv, self.wv_dv_lora is not None),
            ):
                if needed and id(src) not in tp_lora_inputs:
                    tp_lora_inputs[id(src)] = cast(
                        Tensor,
                        copy_to_tensor_model_parallel_region(src, group=self.tp_group),
                    )
        xq_lora = tp_lora_inputs.get(id(xq), xq)
        xk_lora = tp_lora_inputs.get(id(xk), xk)
        xv_lora = tp_lora_inputs.get(id(xv), xv)

        query = _linear(self.wq_du, xq, self.wq_du_lora, lora_x=xq_lora)
        key = _linear(self.wk_dv, xk, self.wk_dv_lora, lora_x=xk_lora)
        value = _linear(self.wv_dv, xv, self.wv_dv_lora, lora_x=xv_lora)
        rel = _linear(self.wr_du, xq, self.wr_du_lora, lora_x=xq_lora)
        gate = _linear(self.gate_attn, xq, self.gate_attn_lora, lora_x=xq_lora)
        sink = _linear(self.attn_sink_proj, xq, None)

        paired_a2a = inkling2_paired_kv_a2a_enabled()
        pair_sconv = (
            paired_a2a and sconv_halo is not None and sconv_halo.cp_group is not None
        )
        if self.is_local:
            if pair_sconv:
                kv_conv = static_short_conv(
                    torch.cat((key, value), dim=-1),
                    torch.cat(
                        (
                            self.k_sconv_weight.squeeze(1),
                            self.v_sconv_weight.squeeze(1),
                        ),
                        dim=0,
                    ),
                    positions,
                    halo=sconv_halo,
                )
                key, value = kv_conv.chunk(2, dim=-1)
            else:
                key = static_short_conv(
                    key, self.k_sconv_weight.squeeze(1), positions, halo=sconv_halo
                )
                value = static_short_conv(
                    value, self.v_sconv_weight.squeeze(1), positions, halo=sconv_halo
                )
            tau: Tensor | None = None
        else:
            if pair_sconv:
                key, value = self._dynamic_conv_pair(
                    key, value, xk, xv, positions, sconv_halo
                )
            else:
                key = self._dynamic_conv(
                    key,
                    xk,
                    self.k_sconv_static,
                    self.k_sconv_proj,
                    positions,
                    sconv_halo,
                )
                value = self._dynamic_conv(
                    value,
                    xv,
                    self.v_sconv_static,
                    self.v_sconv_proj,
                    positions,
                    sconv_halo,
                )
            tau = length_scaling_tau(
                positions, self.log_scaling_n_floor, self.log_scaling_alpha
            )

        query = l2_clip(
            query.view(seq_len, batch, self.local_heads, self.head_dim),
            self.qk_clip,
            scale=self.q_l2_clip_scale,
            output_scale=tau,
        )
        key = l2_clip(
            key.view(seq_len, batch, self.local_kv_heads, self.head_dim),
            self.qk_clip,
        )
        value = value.view(seq_len, batch, self.local_kv_heads, self.head_dim)
        if self.use_value_norm:
            value = unweighted_rms_norm(value, eps=self.rms_norm_eps)
        rel = l2_clip(
            rel.view(seq_len, batch, self.local_heads, self.rel_dim),
            self.rel_clip,
            scale=self.rel_l2_clip_scale,
            output_scale=tau,
        )
        sink_bhs = sink.view(seq_len, batch, self.local_heads).permute(1, 2, 0).float()

        kv_depths = state.kv_depths
        kv_seg_ids = state.kv_seg_ids
        sig = state.structure_signature
        if self.is_local and state.local_kv_plan is not None:
            if paired_a2a:
                key_attn, value_attn = state.local_kv_plan.exchange_kv_pair(key, value)
            else:
                key_attn = state.local_kv_plan.exchange_kv(key)
                value_attn = state.local_kv_plan.exchange_kv(value)
            kv_depths = state.local_kv_plan.kv_depths
            kv_seg_ids = state.local_kv_plan.kv_seg_ids
            sig = (*sig, "local_halo")
        elif not self.is_local and state.full_kv_plan is not None:
            if paired_a2a:
                key_attn, value_attn = state.full_kv_plan.exchange_kv_pair(key, value)
            else:
                key_attn = state.full_kv_plan.exchange_kv(key)
                value_attn = state.full_kv_plan.exchange_kv(value)
            kv_depths = state.full_kv_plan.kv_depths
            kv_seg_ids = state.full_kv_plan.kv_seg_ids
            sig = (*sig, "full_gather")
        else:
            key_attn = key
            value_attn = value

        attn_out = relative_sink_flex_attention(
            query,
            key_attn,
            value_attn,
            None,
            sink_bhs,
            rel=rel,
            rel_logits_proj=self.rel_logits_proj.to(rel.dtype),
            q_depths=state.q_depths,
            kv_depths=kv_depths,
            q_seg_ids=state.q_seg_ids,
            kv_seg_ids=kv_seg_ids,
            is_ancestor=state.is_ancestor,
            window=self.window,
            block_mask_cache=state.block_mask_cache,
            structure_signature=sig,
            out_dtype=torch.float32,
        )

        gate_4d = gate.view(seq_len, batch, self.local_heads, self.head_dim)
        attn_out = (
            (attn_out * torch.sigmoid(gate_4d.float())).to(query.dtype).flatten(2)
        )
        out = _linear(self.wo_ud, attn_out, None)
        out = static_short_conv(
            out, self.attn_sconv_weight.squeeze(1), positions, halo=sconv_halo
        )
        if self.sequence_parallel:
            out = cast(
                Tensor,
                scatter_to_sequence_parallel_region(out, group=self.tp_group),
            )
        return out


__all__ = [
    "INKLING2_PAIRED_KV_A2A_ENV",
    "Inkling2SelfAttention",
    "inkling2_paired_kv_a2a_enabled",
]
