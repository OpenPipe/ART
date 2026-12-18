from __future__ import annotations

from collections.abc import Callable
from copy import copy
from functools import lru_cache
import re
from types import MethodType
from typing import TYPE_CHECKING, Any, Sequence, cast

import torch

from art.megatron.model_support.handlers.default_dense import (
    DefaultDenseHandler,
    _compile_workaround_flags_for_provider,
    _require_dense_mlp,
    _require_moe_experts,
)
from art.megatron.model_support.handlers.qwen3_common import (
    _context_parallel_world_size,
)
from art.megatron.model_support.spec import (
    CompileWorkaroundConfig,
    ExpertPackedLoraGroup,
    ExpertPackedLoraSlot,
    LayerFamilyInstance,
)

if TYPE_CHECKING:
    from art.megatron.lora import LoraLayout

_QWEN35_MOE_COMPILE_WORKAROUND_FLAGS = (
    "moe_postprocess",
    "te_triton_permute_with_mask_map",
)
_QWEN35_MOE_UNCONDITIONAL_COMPILE_WORKAROUND_FLAGS: tuple[str, ...] = ()
_ART_LAYER_PREFIX = "base_model.model.model.layers."
_VLLM_LAYER_PREFIX = "base_model.model.model.language_model.layers."
_ART_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_up_proj|gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\."
    r"(?:(?P<base_layer>base_layer)\.)?(?P<lora>lora_[AB])\.weight$"
)
_VLLM_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_ART_MOE_MODULES = ("gate_up_proj", "down_proj")
_VLLM_EXPERT_MODULES = ("gate_proj", "up_proj", "down_proj")
_LORA_NAMES = ("lora_A", "lora_B")


def _apply_interleaved_mrope(
    freqs: torch.Tensor,
    mrope_section: Sequence[int],
) -> torch.Tensor:
    """Apply Qwen3-VL / Qwen3.5 interleaved mRoPE layout ``[T, H, W, T, H, W, ...]``.

    Matches HuggingFace ``Qwen3_5TextRotaryEmbedding.apply_interleaved_mrope`` and
    Megatron-Bridge ``Qwen3VLMultimodalRotaryEmbedding.apply_interleaved_mrope``.
    For text-only inputs (where ``T == H == W``), the output is identical to
    chunked mRoPE; for multimodal 3D coordinates, interleaving is required for
    exact parity with HF and vLLM.
    """
    freqs_t = freqs[0].clone()
    for dim, offset in enumerate((1, 2), start=1):
        length = int(mrope_section[dim]) * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
    return freqs_t


def _ensure_interleaved_mrope_rotary_embedding(gpt_module: Any) -> None:
    """Patch MCore's chunked ``MultimodalRotaryEmbedding`` to Qwen3.5 interleaved mRoPE."""
    if getattr(gpt_module, "position_embedding_type", None) != "mrope":
        return
    rotary_pos_emb = getattr(gpt_module, "rotary_pos_emb", None)
    if (
        rotary_pos_emb is None
        or hasattr(rotary_pos_emb, "apply_interleaved_mrope")
        or getattr(rotary_pos_emb, "_art_interleaved_mrope_patched", False)
    ):
        return
    if bool(getattr(rotary_pos_emb, "rotary_interleaved", False)):
        return

    def _interleaved_mrope_forward(
        self: Any,
        position_ids: torch.Tensor,
        mrope_section: Sequence[int],
        cp_group: Any | None = None,
    ) -> torch.Tensor:
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(
                3, position_ids.shape[0], -1
            )
        seq = position_ids.to(device=self.inv_freq.device, dtype=torch.float32)
        if getattr(self, "seq_len_interpolation_factor", None) is not None:
            seq = seq * (1.0 / float(self.seq_len_interpolation_factor))
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, seq.shape[1], -1, 1)
        )
        seq_expanded = seq[:, :, None, :]
        freqs = (inv_freq_expanded @ seq_expanded).transpose(2, 3)
        freqs = _apply_interleaved_mrope(freqs, mrope_section)
        emb = torch.cat((freqs, freqs), dim=-1)
        emb = emb[..., None, :].transpose(0, 1).contiguous()
        active_cp_group = self.cp_group if cp_group is None else cp_group
        if active_cp_group is not None and active_cp_group.size() > 1:
            from megatron.core.models.common.embeddings.rope_utils import (
                get_pos_emb_on_this_cp_rank,
            )

            emb = get_pos_emb_on_this_cp_rank(emb, 0, active_cp_group)
        return emb

    rotary_pos_emb.apply_interleaved_mrope = staticmethod(_apply_interleaved_mrope)
    rotary_pos_emb.forward = MethodType(_interleaved_mrope_forward, rotary_pos_emb)
    setattr(rotary_pos_emb, "_art_interleaved_mrope_patched", True)


class Qwen35BaseHandler(DefaultDenseHandler):
    key = "qwen3_5_base"
    build_gdn_execution_spec = True
    has_recurrent_layers = True
    native_vllm_lora_status = "validated"
    supports_lora_layout = True

    def vllm_server_args(self) -> dict[str, object]:
        return {"tool_call_parser": "qwen3_xml"}

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return getattr(base_config, "text_config", base_config)

    def _identity_lora_parameter_suffixes(
        self,
        target_modules: list[str],
    ) -> tuple[str, ...]:
        suffixes = list(super()._identity_lora_parameter_suffixes(target_modules))
        target_set = set(target_modules)
        if "in_proj_qkv" in target_set:
            suffixes.append("linear_attn.in_proj_qkv.weight")
        for projection in ("q", "k", "v"):
            if f"in_proj_{projection}" in target_set:
                suffixes.append(f"linear_attn.in_proj_{projection}.weight")
        if "in_proj_z" in target_set:
            suffixes.append("linear_attn.in_proj_z.weight")
        if "out_proj" in target_set:
            suffixes.append("linear_attn.out_proj.weight")
        return tuple(dict.fromkeys(suffixes))

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors, adapter_config = _serving_lora_tensors(tensors, adapter_config)
        if _group_expert_lora_tensors(tensors, _ART_MOE_EXPERT_KEY_RE):
            raise TypeError("Dense Qwen3.5 handler received MoE LoRA tensors")
        transformed: dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            vllm_key, tensor = _to_vllm_lora_tensor(
                key,
                tensor,
                adapter_config=adapter_config,
            )
            transformed[vllm_key] = tensor
        return (
            transformed,
            adapter_config,
        )

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        if any(_VLLM_MOE_KEY_RE.match(key) for key in tensors):
            raise TypeError("Dense Qwen3.5 handler received MoE vLLM LoRA tensors")
        transformed: dict[str, torch.Tensor] = {}
        for key, tensor in tensors.items():
            art_key, tensor = _from_vllm_lora_tensor(
                key,
                tensor,
                adapter_config=adapter_config,
            )
            transformed[art_key] = tensor
        return _training_lora_tensors(transformed, adapter_config)

    def install_preprocess_patch(self, model_chunks: Sequence[Any]) -> None:
        from megatron.core.models.gpt.gpt_model import GPTModel

        from art.megatron.gdn.operator import (
            install_gdn_island_hooks,
            install_prefix_tree_gdn_hooks,
        )

        install_prefix_tree_gdn_hooks(model_chunks)
        install_gdn_island_hooks(model_chunks)
        for chunk in list(model_chunks):
            module: Any = chunk
            while hasattr(module, "module"):
                module = module.module
            gpt_module = (
                module
                if isinstance(module, GPTModel)
                else cast(GPTModel, getattr(module, "language_model"))
            )
            if getattr(gpt_module, "mtp_process", False) or hasattr(gpt_module, "mtp"):
                raise RuntimeError("ART Qwen3.5 Megatron training does not use MTP.")
            _ensure_interleaved_mrope_rotary_embedding(gpt_module)
            preprocess = gpt_module._preprocess

            def preprocess_hook(
                *args, _preprocess=preprocess, _gpt=gpt_module, **kwargs
            ):
                position_ids = kwargs.get("position_ids")
                if isinstance(position_ids, torch.Tensor) and position_ids.ndim == 2:
                    kwargs = dict(kwargs)
                    kwargs["position_ids"] = position_ids.unsqueeze(0).expand(
                        3,
                        position_ids.shape[0],
                        position_ids.shape[1],
                    )
                rotary_pos_emb = getattr(_gpt, "rotary_pos_emb", None)
                rotary_cp_group = getattr(rotary_pos_emb, "cp_group", None)
                dispatched_local_cp_positions = (
                    isinstance(position_ids, torch.Tensor)
                    and position_ids.ndim in (2, 3)
                    and _context_parallel_world_size(getattr(_gpt, "config", None)) > 1
                    and rotary_cp_group is not None
                )
                use_thd_guard = dispatched_local_cp_positions and hasattr(
                    rotary_pos_emb, "is_thd_format"
                )
                prev_is_thd_format = (
                    getattr(rotary_pos_emb, "is_thd_format", False)
                    if use_thd_guard
                    else False
                )
                if dispatched_local_cp_positions:
                    if use_thd_guard:
                        setattr(rotary_pos_emb, "is_thd_format", True)
                    else:
                        setattr(rotary_pos_emb, "cp_group", None)
                try:
                    preproc_output = list(_preprocess(*args, **kwargs))
                finally:
                    if dispatched_local_cp_positions:
                        if use_thd_guard:
                            setattr(rotary_pos_emb, "is_thd_format", prev_is_thd_format)
                        else:
                            setattr(rotary_pos_emb, "cp_group", rotary_cp_group)
                decoder_input = cast(torch.Tensor | None, preproc_output[0])
                if (
                    decoder_input is not None
                    and decoder_input.is_leaf
                    and not decoder_input.requires_grad
                ):
                    decoder_input.requires_grad_(True)
                return tuple(preproc_output)

            gpt_module._preprocess = preprocess_hook  # type: ignore[attr-defined]

    def _attention_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        linear_attention_pattern = _linear_attention_pattern(provider)
        gated_delta_net_layer_index = (
            linear_attention_pattern.index(1) if 1 in linear_attention_pattern else 0
        )
        standard_attention_layer_index = (
            linear_attention_pattern.index(0) if 0 in linear_attention_pattern else 0
        )
        layer_families = [
            LayerFamilyInstance(
                key="standard_attention",
                layer_index=standard_attention_layer_index,
            ),
            LayerFamilyInstance(
                key="gated_delta_net_attention",
                layer_index=gated_delta_net_layer_index,
            ),
        ]
        return layer_families

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        if int(getattr(provider, "num_moe_experts", 0) or 0) > 0:
            raise TypeError("Dense Qwen3.5 handler received a MoE provider")
        return [
            *self._attention_layer_families(provider),
            LayerFamilyInstance(key="dense_mlp", layer_index=0),
        ]

    def patch_bridge(self, bridge: Any) -> None:
        del bridge

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.mtp_num_layers = None
        provider.mtp_loss_scaling_factor = None
        provider.apply_rotary_pos_emb_in_fp32 = True
        provider.fp32_residual_connection = True

    def patch_provider(self, provider: Any, bridge: Any) -> None:
        del bridge
        (
            qwen3_vl_self_attention,
            qwen35_provider_types,
            patch_standard_attention_specs,
            transformer_block_spec_factory,
        ) = _require_qwen35_provider_symbols()
        from art.megatron.provider import patch_art_flex_attention

        matched_provider_type = next(
            provider_type
            for provider_type in qwen35_provider_types
            if isinstance(provider, provider_type)
        )

        def _patch_qwen35_block_spec(block_spec: object, config: Any) -> None:
            patch_standard_attention_specs(block_spec, qwen3_vl_self_attention)
            for layer_spec in getattr(block_spec, "layer_specs", ()):
                patch_art_flex_attention(layer_spec, config)

        def _qwen35_layer_spec(config: Any, vp_stage: int | None = None) -> object:
            block_spec = transformer_block_spec_factory(config, vp_stage=vp_stage)
            _patch_qwen35_block_spec(block_spec, config)
            return block_spec

        def _provide_qwen35_with_flex_attention(
            self: Any,
            pre_process: bool | None = None,
            post_process: bool | None = None,
            vp_stage: int | None = None,
        ) -> Any:
            return matched_provider_type.provide_language_model(
                self,
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=vp_stage,
            )

        provider.scatter_embedding_sequence_parallel = True
        provider.transformer_layer_spec = _qwen35_layer_spec
        provider.provide = MethodType(_provide_qwen35_with_flex_attention, provider)
        setattr(provider, "_art_text_only_language_model", True)

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        from megatron.core.ssm.gated_delta_net import GatedDeltaNet
        from megatron.core.transformer.attention import SelfAttention
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from art.megatron.lora import (
            LoRA,
            LoraLayout,
            _adapter_model_prefix,
            _is_language_transformer_layer_name,
            wrap_gated_delta_net_attention,
            wrap_standard_self_attention,
        )

        target_set = set(target_modules)
        if not self.is_moe and "lm_head" in target_set:
            from art.megatron.lm_head_lora import apply_lm_head_lora

            apply_lm_head_lora(
                model_chunks, rank=rank, alpha=alpha, lora_layout=lora_layout
            )
        for chunk in model_chunks:
            for module_name, module in chunk.named_modules():
                if not isinstance(module, TransformerLayer):
                    continue
                if not _is_language_transformer_layer_name(module_name):
                    continue
                adapter_model_prefix = _adapter_model_prefix(module)
                if isinstance(module.self_attention, SelfAttention):
                    wrap_standard_self_attention(
                        module.self_attention,
                        adapter_model_prefix=adapter_model_prefix,
                        provider=provider,
                        target_modules=target_set,
                        rank=rank,
                        alpha=alpha,
                    )
                elif isinstance(module.self_attention, GatedDeltaNet):
                    wrap_gated_delta_net_attention(
                        module.self_attention,
                        lora_layout=lora_layout,
                        adapter_model_prefix=adapter_model_prefix,
                        provider=provider,
                        target_modules=target_set,
                        rank=rank,
                        alpha=alpha,
                    )
                else:
                    raise TypeError(
                        "Unsupported self_attention module type for Megatron LoRA: "
                        f"{type(module.self_attention)}"
                    )
                self._wrap_mlp_lora(
                    module,
                    lora_layout=lora_layout,
                    adapter_model_prefix=adapter_model_prefix,
                    provider=provider,
                    target_modules=target_set,
                    rank=rank,
                    alpha=alpha,
                )
        for chunk in model_chunks:
            for module in chunk.modules():
                if isinstance(module, LoRA):
                    module.lora_layout = lora_layout or LoraLayout()

    def build_adapter_weights_by_base(
        self,
        model_chunks: Sequence[Any],
    ) -> dict[str, list[Any]]:
        from art.megatron.weights import adapter_export

        _ensure_bridge_qwen35_adapter_name_map()
        weights = adapter_export.build_transformer_layer_adapter_weights(
            model_chunks,
            grouped_moe=self.is_moe,
            language_layers_only=True,
        )
        if not self.is_moe:
            adapter_export.add_lm_head_adapter_weights(
                weights, model_chunks=model_chunks
            )
        return weights

    def _wrap_mlp_lora(
        self,
        module: Any,
        *,
        adapter_model_prefix: str,
        provider: Any,
        target_modules: set[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        from art.megatron.lora import wrap_split_mlp_lora

        _require_dense_mlp(module)
        wrap_split_mlp_lora(
            module.mlp,
            adapter_model_prefix=f"{adapter_model_prefix}.mlp",
            provider=provider,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
        )

    def get_forward_kwargs(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        unwrapped = model
        while hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
        if type(unwrapped).__name__ == "Qwen3VLModel":
            return {"extra_block_kwargs": {"extra_block_kwargs": kwargs}}
        return {"extra_block_kwargs": kwargs}


class Qwen35DenseHandler(Qwen35BaseHandler):
    key = "qwen3_5_dense"

    def identity_lora_target_parameters(
        self, model: Any, *, target_modules: list[str]
    ) -> list[str]:
        targets = super().identity_lora_target_parameters(
            model, target_modules=target_modules
        )
        if "lm_head" in target_modules:
            # named_parameters() deduplicates the tied head under embed_tokens.
            targets.append("lm_head.weight")
        return targets


class Qwen35MoeHandler(Qwen35BaseHandler):
    key = "qwen3_5_moe"
    is_moe = True

    def expert_packed_lora_groups(self) -> tuple[ExpertPackedLoraGroup, ...]:
        return (
            ExpertPackedLoraGroup(
                art_group_suffix=".mlp.experts",
                slots=(
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_A",
                        output_suffix="base_layer.lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="gate_up_proj",
                        source_lora="lora_B",
                        output_suffix="base_layer.lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_A",
                        output_suffix="lora_A.weight",
                        pack_layout="expert_rows",
                    ),
                    ExpertPackedLoraSlot(
                        source_projection="down_proj",
                        source_lora="lora_B",
                        output_suffix="lora_B.weight",
                        pack_layout="rank_major_expert_cols",
                    ),
                ),
            ),
        )

    def to_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return _to_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def from_vllm_lora_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        adapter_config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        return _from_vllm_lora_tensors(tensors, adapter_config=adapter_config)

    def configure_provider_for_runtime(self, provider: Any) -> None:
        super().configure_provider_for_runtime(provider)
        provider.moe_shared_expert_overlap = False

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        if int(getattr(provider, "num_moe_experts", 0) or 0) <= 0:
            raise TypeError("MoE Qwen3.5 handler received a dense provider")
        layer_families = [
            *self._attention_layer_families(provider),
            LayerFamilyInstance(key="grouped_moe_mlp", layer_index=0),
        ]
        if int(getattr(provider, "moe_shared_expert_intermediate_size", 0) or 0) > 0:
            layer_families.append(
                LayerFamilyInstance(key="shared_experts_mlp", layer_index=0)
            )
        return layer_families

    def _wrap_mlp_lora(
        self,
        module: Any,
        *,
        adapter_model_prefix: str,
        provider: Any,
        target_modules: set[str],
        rank: int,
        alpha: int,
        lora_layout: LoraLayout | None = None,
    ) -> None:
        from art.megatron.lora import (
            LoraLayout,
            wrap_grouped_moe_experts,
            wrap_split_mlp_lora,
        )

        wrap_grouped_moe_experts(
            _require_moe_experts(module),
            adapter_model_prefix=adapter_model_prefix,
            target_modules=(target_modules | {"gate_proj", "up_proj", "down_proj"})
            if "experts" in target_modules
            else target_modules,
            rank=rank,
            alpha=alpha,
            fused_gate_up=(lora_layout or LoraLayout()).qwen_parameterization
            == "tied_v0",
            lora_layout=lora_layout,
        )
        shared_experts = getattr(module.mlp, "shared_experts", None)
        if shared_experts is not None:
            wrap_split_mlp_lora(
                shared_experts,
                adapter_model_prefix=f"{adapter_model_prefix}.mlp.shared_expert",
                provider=provider,
                target_modules=target_modules,
                rank=rank,
                alpha=alpha,
            )

    def compile_workaround_config(
        self,
        provider: Any,
    ) -> CompileWorkaroundConfig:
        if bool(getattr(provider, "moe_shared_expert_overlap", False)):
            return CompileWorkaroundConfig(
                flags=("moe_forward",),
                unconditional_flags=_QWEN35_MOE_UNCONDITIONAL_COMPILE_WORKAROUND_FLAGS,
                shared_expert_state="shared_expert_overlap",
                disable_compile=True,
            )
        return CompileWorkaroundConfig(
            flags=_compile_workaround_flags_for_provider(
                provider,
                _QWEN35_MOE_COMPILE_WORKAROUND_FLAGS,
            ),
            unconditional_flags=_QWEN35_MOE_UNCONDITIONAL_COMPILE_WORKAROUND_FLAGS,
            shared_expert_state="shared_experts",
            disable_compile=False,
        )


QWEN3_5_DENSE_HANDLER = Qwen35DenseHandler()
QWEN3_5_MOE_HANDLER = Qwen35MoeHandler()


def _to_vllm_key(key: str) -> str:
    return (
        key.replace(_ART_LAYER_PREFIX, _VLLM_LAYER_PREFIX, 1)
        if key.startswith(_ART_LAYER_PREFIX)
        else key
    )


def _from_vllm_key(key: str) -> str:
    return (
        key.replace(_VLLM_LAYER_PREFIX, _ART_LAYER_PREFIX, 1)
        if key.startswith(_VLLM_LAYER_PREFIX)
        else key
    )


def _is_self_attn_q_proj_lora_b(key: str) -> bool:
    return key.endswith(".self_attn.q_proj.lora_B.weight")


@lru_cache(maxsize=8)
def _qwen35_text_config(base_model_name_or_path: str, revision: str | None) -> Any:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        base_model_name_or_path,
        revision=revision,
        local_files_only=True,
        trust_remote_code=False,
    )
    return getattr(config, "text_config", config)


def _qwen35_attention_dims(adapter_config: dict[str, Any]) -> tuple[int, int, int]:
    dims = {
        key: adapter_config.get(key)
        for key in ("num_attention_heads", "num_key_value_heads", "head_dim")
    }
    hidden_size = adapter_config.get("hidden_size")
    if None in dims.values():
        # Take each missing dimension from the base model's config rather than
        # defaulting it: Qwen3.5 uses grouped queries and a head size that is
        # not hidden_size / heads.
        base_model = adapter_config.get("base_model_name_or_path")
        if not base_model:
            raise RuntimeError("Qwen3.5 LoRA adapter config is missing base model path")
        # Resolve the adapter's pinned snapshot, not whatever the name
        # currently points at (an offline cache may hold only the pin).
        revision = adapter_config.get("revision") or None
        config = _qwen35_text_config(
            str(base_model), None if revision is None else str(revision)
        )
        for key, value in dims.items():
            if value is None:
                dims[key] = getattr(config, key, None)
        if hidden_size is None:
            hidden_size = getattr(config, "hidden_size", None)
    num_heads = dims["num_attention_heads"]
    num_groups = dims["num_key_value_heads"]
    head_dim = dims["head_dim"]
    if num_heads is None:
        raise RuntimeError("Qwen3.5 config is missing num_attention_heads")
    num_heads = int(num_heads)
    num_groups = int(num_groups if num_groups is not None else num_heads)
    if head_dim is None:
        if hidden_size is None:
            raise RuntimeError("Qwen3.5 config is missing head_dim and hidden_size")
        head_dim = int(hidden_size) // num_heads
    head_dim = int(head_dim)
    if num_heads % num_groups != 0:
        raise RuntimeError(
            f"Qwen3.5 attention heads {num_heads} are not divisible by "
            f"query groups {num_groups}"
        )
    return num_heads, num_groups, head_dim


def _qwen35_q_proj_lora_b_to_vllm(
    tensor: torch.Tensor,
    adapter_config: dict[str, Any],
) -> torch.Tensor:
    num_heads, num_groups, head_dim = _qwen35_attention_dims(adapter_config)
    heads_per_group = num_heads // num_groups
    expected_rows = num_groups * 2 * heads_per_group * head_dim
    if tensor.shape[0] != expected_rows:
        raise RuntimeError(
            f"Qwen3.5 q_proj LoRA-B rows {tensor.shape[0]} do not match "
            f"attention output rows {expected_rows}"
        )
    rank = tensor.shape[1]
    grouped = tensor.reshape(num_groups, 2 * heads_per_group, head_dim, rank)
    query = grouped[:, :heads_per_group]
    gate = grouped[:, heads_per_group:]
    return torch.cat((query, gate), dim=2).reshape(tensor.shape).contiguous()


def _qwen35_q_proj_lora_b_from_vllm(
    tensor: torch.Tensor,
    adapter_config: dict[str, Any],
) -> torch.Tensor:
    num_heads, num_groups, head_dim = _qwen35_attention_dims(adapter_config)
    heads_per_group = num_heads // num_groups
    expected_rows = num_groups * heads_per_group * 2 * head_dim
    if tensor.shape[0] != expected_rows:
        raise RuntimeError(
            f"Qwen3.5 q_proj LoRA-B rows {tensor.shape[0]} do not match "
            f"attention output rows {expected_rows}"
        )
    rank = tensor.shape[1]
    per_head = tensor.reshape(num_groups, heads_per_group, 2 * head_dim, rank)
    query, gate = per_head.split(head_dim, dim=2)
    return torch.cat((query, gate), dim=1).reshape(tensor.shape).contiguous()


def _to_vllm_lora_tensor(
    key: str,
    tensor: torch.Tensor,
    *,
    adapter_config: dict[str, Any],
) -> tuple[str, torch.Tensor]:
    vllm_key = _to_vllm_key(key)
    if _is_self_attn_q_proj_lora_b(vllm_key):
        tensor = _qwen35_q_proj_lora_b_to_vllm(tensor, adapter_config)
    return vllm_key, tensor


def _from_vllm_lora_tensor(
    key: str,
    tensor: torch.Tensor,
    *,
    adapter_config: dict[str, Any],
) -> tuple[str, torch.Tensor]:
    art_key = _from_vllm_key(key)
    if _is_self_attn_q_proj_lora_b(art_key):
        tensor = _qwen35_q_proj_lora_b_from_vllm(tensor, adapter_config)
    return art_key, tensor


def _pack_vllm_3d_lora_b(blocks: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(blocks, dim=0)
    return stacked.permute(1, 2, 0).reshape(stacked.shape[1], -1).contiguous()


def _unpack_vllm_3d_lora_b(
    tensor: torch.Tensor,
    *,
    num_experts: int,
    rank: int,
) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], rank, num_experts).permute(2, 0, 1)


def _clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.clone().contiguous()


def _has_shared_expert_lora_tensors(tensors: dict[str, torch.Tensor]) -> bool:
    return any(".mlp.shared_expert." in key for key in tensors)


def _vllm_moe_config(
    adapter_config: dict[str, Any],
    *,
    has_shared_experts: bool = False,
) -> dict[str, Any]:
    config = dict(adapter_config)
    stripped_modules = {"gate_up_proj"}
    if not has_shared_experts:
        stripped_modules.update({"gate_proj", "up_proj", "down_proj"})
    target_modules = [
        module
        for module in list(config.get("target_modules") or [])
        if module not in stripped_modules
    ]
    if "experts" not in target_modules:
        target_modules.append("experts")
    config["target_modules"] = target_modules
    return config


type _ExpertLoraGroups = dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]]


def _group_expert_lora_tensors(
    tensors: dict[str, torch.Tensor],
    pattern: re.Pattern[str],
) -> _ExpertLoraGroups:
    grouped: _ExpertLoraGroups = {}
    for key, tensor in tensors.items():
        match = pattern.match(key)
        if match is None:
            continue
        grouped.setdefault(match.group("prefix"), {}).setdefault(
            int(match.group("expert")),
            {},
        ).setdefault(match.group("module"), {})[match.group("lora")] = tensor
    return grouped


def _expert_lora_key(prefix: str, expert: int, module: str, lora_name: str) -> str:
    return f"{prefix}.{expert}.{module}.{lora_name}.weight"


def _convert_remaining_lora_tensors(
    transformed: dict[str, torch.Tensor],
    tensors: dict[str, torch.Tensor],
    *,
    used_keys: set[str],
    convert: Callable[
        [str, torch.Tensor],
        tuple[str, torch.Tensor],
    ],
    reject_fused_moe: bool = False,
) -> None:
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        if reject_fused_moe and _VLLM_MOE_KEY_RE.match(key) is not None:
            raise RuntimeError(
                "Mixed fused and per-expert Qwen3.5 vLLM MoE LoRA tensors"
            )
        converted_key, converted = convert(key, tensor)
        if converted_key in transformed:
            raise RuntimeError(
                f"Duplicate Qwen3.5 LoRA tensor after conversion: {converted_key}"
            )
        transformed[converted_key] = converted


def _serving_lora_tensors(
    tensors: dict[str, torch.Tensor], config: dict[str, Any]
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if (
        config.get("art_lora_layout", {}).get("qwen_parameterization") != "tinker_v1"
        or "art_lora_native_config" in config
    ):
        return tensors, config
    result = dict(tensors)
    fused: dict[str, list[tuple[str, int]]] = {}
    for key in tuple(tensors):
        if any(
            key.endswith(f".in_proj_{part}.lora_{factor}.weight")
            for part in ("q", "k", "v")
            for factor in ("A", "B")
        ):
            prefix = key.rsplit("in_proj_", 1)[0]
            fused[prefix + "in_proj_qkv"] = [
                (prefix + "in_proj_" + part, 0) for part in ("q", "k", "v")
            ]
        elif _ART_MOE_EXPERT_KEY_RE.match(key) and key.endswith(
            ".gate_proj.lora_A.weight"
        ):
            prefix = key.removesuffix("gate_proj.lora_A.weight")
            fused[prefix + "gate_up_proj"] = [
                (prefix + part + "_proj", 0) for part in ("gate", "up")
            ]
    for prefix, parts in fused.items():
        pairs = [
            (result.pop(part + ".lora_A.weight"), result.pop(part + ".lora_B.weight"))
            for part, _ in parts
        ]
        fused[prefix] = [
            (part, b.shape[0]) for (part, _), (_, b) in zip(parts, pairs, strict=True)
        ]
        result[prefix + ".lora_A.weight"] = torch.cat([a for a, _ in pairs])
        result[prefix + ".lora_B.weight"] = torch.block_diag(*[b for _, b in pairs])
    # vLLM has one serving rank and scale for all projections. Padding to 3r
    # preserves independent Q/K/V (3r), gate/up (2r), and ordinary factors (r).
    rank = 3 * int(config["r"])
    for key, tensor in result.items():
        axis = 0 if key.endswith(".lora_A.weight") else 1
        padding = (
            (0, 0, 0, rank - tensor.shape[0])
            if axis == 0
            else (0, rank - tensor.shape[1])
        )
        result[key] = torch.nn.functional.pad(tensor, padding)
    serving = {
        **config,
        "r": rank,
        "lora_alpha": 3 * config["lora_alpha"],
        "art_lora_native_config": dict(config),
        "art_lora_fused_projections": {
            prefix: parts
            for prefix, parts in fused.items()
            if prefix.endswith(".in_proj_qkv")
        },
    }
    targets = set(config["target_modules"]) - {"in_proj_q", "in_proj_k", "in_proj_v"}
    if any(".in_proj_qkv" in prefix for prefix in fused):
        targets.add("in_proj_qkv")
    serving["target_modules"] = sorted(targets)
    return result, serving


def _training_lora_tensors(
    tensors: dict[str, torch.Tensor], config: dict[str, Any]
) -> dict[str, torch.Tensor]:
    native = config.get("art_lora_native_config")
    if native is None:
        return tensors
    rank = int(native["r"])
    result = dict(tensors)
    fused = dict(config["art_lora_fused_projections"])
    for key, tensor in tensors.items():
        if _ART_MOE_EXPERT_KEY_RE.match(key) and key.endswith(
            ".gate_up_proj.lora_B.weight"
        ):
            prefix = key.removesuffix("gate_up_proj.lora_B.weight")
            fused[prefix + "gate_up_proj"] = [
                (prefix + part + "_proj", tensor.shape[0] // 2)
                for part in ("gate", "up")
            ]
    split_keys: set[str] = set()
    for prefix, parts in fused.items():
        a, b = (result.pop(prefix + f".lora_{factor}.weight") for factor in ("A", "B"))
        row = 0
        pairs = []
        for index, (part, width) in enumerate(parts):
            aa = a[index * rank : (index + 1) * rank]
            bb = b[row : row + width, index * rank : (index + 1) * rank]
            result[part + ".lora_A.weight"], result[part + ".lora_B.weight"] = (
                aa.contiguous(),
                bb.contiguous(),
            )
            split_keys.update(part + f".lora_{factor}.weight" for factor in ("A", "B"))
            pairs.append((aa, bb))
            row += width
        expected_a, expected_b = torch.zeros_like(a), torch.zeros_like(b)
        expected_a[: len(parts) * rank] = torch.cat([aa for aa, _ in pairs])
        expected_b[:, : len(parts) * rank] = torch.block_diag(*[bb for _, bb in pairs])
        if not torch.equal(a, expected_a) or not torch.equal(b, expected_b):
            raise ValueError(
                f"Serving LoRA no longer matches independent training factors: {prefix}"
            )
    for key, tensor in result.items():
        if key in split_keys:
            continue
        axis = 0 if key.endswith(".lora_A.weight") else 1
        if torch.count_nonzero(tensor.narrow(axis, rank, tensor.shape[axis] - rank)):
            raise ValueError(f"Serving LoRA has nonzero rank padding: {key}")
        result[key] = tensor.narrow(axis, 0, rank).contiguous()
    return result


def _to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tensors, adapter_config = _serving_lora_tensors(tensors, adapter_config)
    grouped = _group_expert_lora_tensors(tensors, _ART_MOE_EXPERT_KEY_RE)
    has_shared_experts = _has_shared_expert_lora_tensors(tensors)
    transformed: dict[str, torch.Tensor] = {}
    convert = lambda key, tensor: _to_vllm_lora_tensor(
        key,
        tensor,
        adapter_config=adapter_config,
    )
    if not grouped:
        has_fused_experts = any(_VLLM_MOE_KEY_RE.match(key) for key in tensors)
        _convert_remaining_lora_tensors(
            transformed,
            tensors,
            used_keys=set(),
            convert=convert,
        )
        return transformed, (
            _vllm_moe_config(
                adapter_config,
                has_shared_experts=has_shared_experts,
            )
            if has_fused_experts
            else adapter_config
        )
    used_keys: set[str] = set()
    for prefix, experts in grouped.items():
        vllm_prefix = _to_vllm_key(prefix)
        blocks = {
            ("gate_up_proj", "lora_A"): [],
            ("gate_up_proj", "lora_B"): [],
            ("down_proj", "lora_A"): [],
            ("down_proj", "lora_B"): [],
        }
        for expert in sorted(experts):
            modules = experts[expert]
            try:
                gate_up_b_tensor = modules["gate_up_proj"]["lora_B"]
                expert_tensors = {
                    (module_name, lora_name): modules[module_name][lora_name]
                    for module_name in _ART_MOE_MODULES
                    for lora_name in _LORA_NAMES
                }
            except KeyError as exc:
                raise RuntimeError(
                    f"Incomplete Qwen3.5 MoE LoRA block for {prefix}.{expert}"
                ) from exc
            if gate_up_b_tensor.shape[0] % 2 != 0:
                raise RuntimeError(
                    f"{prefix}.{expert}: gate/up lora_B rows "
                    f"{gate_up_b_tensor.shape[0]} are not even"
                )
            for slot, tensor in expert_tensors.items():
                blocks[slot].append(tensor.contiguous())
                used_keys.add(_expert_lora_key(prefix, expert, *slot))
        transformed[f"{vllm_prefix}.base_layer.lora_A.weight"] = torch.cat(
            blocks[("gate_up_proj", "lora_A")],
            dim=0,
        ).contiguous()
        transformed[f"{vllm_prefix}.base_layer.lora_B.weight"] = _pack_vllm_3d_lora_b(
            blocks[("gate_up_proj", "lora_B")]
        )
        transformed[f"{vllm_prefix}.lora_A.weight"] = torch.cat(
            blocks[("down_proj", "lora_A")],
            dim=0,
        ).contiguous()
        transformed[f"{vllm_prefix}.lora_B.weight"] = _pack_vllm_3d_lora_b(
            blocks[("down_proj", "lora_B")]
        )
    _convert_remaining_lora_tensors(
        transformed,
        tensors,
        used_keys=used_keys,
        convert=convert,
    )
    return transformed, _vllm_moe_config(
        adapter_config,
        has_shared_experts=has_shared_experts,
    )


def _from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor], *, adapter_config: dict[str, Any]
) -> dict[str, torch.Tensor]:
    restored = _from_vllm_tied_lora_tensors(tensors, adapter_config=adapter_config)
    return _training_lora_tensors(restored, adapter_config)


def _from_vllm_tied_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    convert = lambda key, tensor: _from_vllm_lora_tensor(
        key,
        tensor,
        adapter_config=adapter_config,
    )
    expert_grouped = _group_expert_lora_tensors(tensors, _VLLM_MOE_EXPERT_KEY_RE)
    if expert_grouped:
        transformed: dict[str, torch.Tensor] = {}
        used_keys: set[str] = set()
        for prefix, experts in expert_grouped.items():
            art_prefix = _from_vllm_key(prefix)
            for expert, modules in experts.items():
                try:
                    expert_tensors = {
                        (module_name, lora_name): modules[module_name][lora_name]
                        for module_name in _VLLM_EXPERT_MODULES
                        for lora_name in _LORA_NAMES
                    }
                except KeyError as exc:
                    raise RuntimeError(
                        f"Incomplete Qwen3.5 vLLM MoE LoRA block for {prefix}.{expert}"
                    ) from exc
                if (
                    adapter_config.get("art_lora_layout", {}).get(
                        "qwen_parameterization"
                    )
                    == "tinker_v1"
                    and "art_lora_native_config" not in adapter_config
                ):
                    for slot, tensor in expert_tensors.items():
                        transformed[_expert_lora_key(art_prefix, expert, *slot)] = (
                            _clone(tensor)
                        )
                        used_keys.add(_expert_lora_key(prefix, expert, *slot))
                    continue
                gate_a = expert_tensors[("gate_proj", "lora_A")]
                up_a = expert_tensors[("up_proj", "lora_A")]
                if not torch.equal(gate_a, up_a):
                    raise RuntimeError(
                        "Qwen3.5 Megatron gate_up_proj requires gate/up "
                        f"LoRA-A tensors to match for {prefix}.{expert}"
                    )
                transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = (
                    _clone(gate_a)
                )
                transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                    torch.cat(
                        [
                            expert_tensors[("gate_proj", "lora_B")],
                            expert_tensors[("up_proj", "lora_B")],
                        ],
                        dim=0,
                    ).contiguous()
                )
                transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = _clone(
                    expert_tensors[("down_proj", "lora_A")]
                )
                transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = _clone(
                    expert_tensors[("down_proj", "lora_B")]
                )
                for slot in expert_tensors:
                    used_keys.add(_expert_lora_key(prefix, expert, *slot))
        _convert_remaining_lora_tensors(
            transformed,
            tensors,
            used_keys=used_keys,
            convert=convert,
            reject_fused_moe=True,
        )
        return transformed

    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in tensors.items():
        match = _VLLM_MOE_KEY_RE.match(key)
        if match is None:
            continue
        slot = (
            f"{'base_layer.' if match.group('base_layer') else ''}{match.group('lora')}"
        )
        grouped.setdefault(match.group("prefix"), {})[slot] = tensor
    if not grouped:
        transformed: dict[str, torch.Tensor] = {}
        _convert_remaining_lora_tensors(
            transformed,
            tensors,
            used_keys=set(),
            convert=convert,
        )
        return transformed

    rank = int(adapter_config["r"])
    transformed: dict[str, torch.Tensor] = {}
    used_keys: set[str] = set()
    for prefix, slots in grouped.items():
        try:
            gate_up_a = slots["base_layer.lora_A"]
            gate_up_b = slots["base_layer.lora_B"]
            down_a = slots["lora_A"]
            down_b = slots["lora_B"]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete Qwen3.5 vLLM MoE LoRA block for {prefix}"
            ) from exc
        if gate_up_a.shape[0] % rank != 0:
            raise RuntimeError(
                f"{prefix}: gate/up lora_A shape {tuple(gate_up_a.shape)} "
                f"is not divisible by rank {rank}"
            )
        num_experts = gate_up_a.shape[0] // rank
        art_prefix = _from_vllm_key(prefix)
        gate_up_b_by_expert = _unpack_vllm_3d_lora_b(
            gate_up_b,
            num_experts=num_experts,
            rank=rank,
        )
        down_b_by_expert = _unpack_vllm_3d_lora_b(
            down_b,
            num_experts=num_experts,
            rank=rank,
        )
        for expert in range(num_experts):
            row = expert * rank
            gate_up_a_block = gate_up_a[row : row + rank]
            down_a_block = down_a[row : row + rank]
            gate_up_b_block = gate_up_b_by_expert[expert]
            down_b_block = down_b_by_expert[expert]
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_A.weight"] = (
                gate_up_a_block.contiguous()
            )
            transformed[f"{art_prefix}.{expert}.gate_up_proj.lora_B.weight"] = (
                gate_up_b_block.contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_A.weight"] = (
                down_a_block.contiguous()
            )
            transformed[f"{art_prefix}.{expert}.down_proj.lora_B.weight"] = (
                down_b_block.contiguous()
            )
        used_keys.update(
            {
                f"{prefix}.base_layer.lora_A.weight",
                f"{prefix}.base_layer.lora_B.weight",
                f"{prefix}.lora_A.weight",
                f"{prefix}.lora_B.weight",
            }
        )
    _convert_remaining_lora_tensors(
        transformed,
        tensors,
        used_keys=used_keys,
        convert=convert,
    )
    return transformed


def _ensure_bridge_qwen35_adapter_name_map() -> None:
    from megatron.bridge.models.conversion import peft_bridge

    extra_entries = {
        ".in_proj_qkv.weight": "adapter_qkv",
        ".in_proj_z.weight": "adapter_z",
        ".in_proj_b.weight": "adapter_b",
        ".in_proj_a.weight": "adapter_a",
    }
    for suffix, adapter_key in extra_entries.items():
        peft_bridge.ADAPTER_NAME_MAP.setdefault(suffix, adapter_key)
        peft_bridge.ADAPTER_KEY_TO_SUFFIX.setdefault(adapter_key, suffix)


def _qwen35_provider_types() -> tuple[type[Any], ...]:
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import (
        Qwen35VLModelProvider,
        Qwen35VLMoEModelProvider,
    )

    return (Qwen35VLModelProvider, Qwen35VLMoEModelProvider)


def _require_qwen35_provider_symbols() -> tuple[Any, ...]:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import (
        Qwen3VLSelfAttention,
    )
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import (
        Qwen35VLModelProvider,
        Qwen35VLMoEModelProvider,
        _patch_standard_attention_specs,
    )
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_transformer_block_with_experimental_attention_variant_spec,
    )

    return (
        Qwen3VLSelfAttention,
        (Qwen35VLModelProvider, Qwen35VLMoEModelProvider),
        _patch_standard_attention_specs,
        get_transformer_block_with_experimental_attention_variant_spec,
    )


def _register_qwen35_text_only_module_types() -> None:
    from megatron.bridge.models.conversion.param_mapping import AutoMapping

    AutoMapping.register_module_type("SharedExpertMLP", "column")
    AutoMapping.register_module_type("GatedDeltaNet", "column")


def _qwen35_text_only_mapping_registry(upstream_registry: Any) -> Any:
    from megatron.bridge.models.conversion.mapping_registry import (
        MegatronMappingRegistry,
    )

    _register_qwen35_text_only_module_types()
    language_mappings = [
        _text_only_qwen35_mapping(mapping)
        for mapping in upstream_registry.mappings
        if mapping.megatron_param.startswith("language_model.")
        and not mapping.megatron_param.startswith("language_model.mtp.")
    ]
    return MegatronMappingRegistry(*language_mappings)


def _text_only_qwen35_mapping(mapping: Any) -> Any:
    (
        bridge_gate_up_mapping,
        bridge_down_mapping,
        art_gate_up_mapping,
        art_down_mapping,
    ) = _art_qwen35_expert_mapping_types()
    megatron_param = mapping.megatron_param.removeprefix("language_model.")
    for upstream_type, art_type in (
        (bridge_gate_up_mapping, art_gate_up_mapping),
        (bridge_down_mapping, art_down_mapping),
    ):
        if isinstance(mapping, upstream_type):
            return art_type(
                megatron_param,
                mapping.hf_param,
                permute_dims=mapping.permute_dims,
                transpose_on_export=mapping.transpose_on_export,
            )
    cloned = copy(mapping)
    cloned.megatron_param = megatron_param
    return cloned


@lru_cache(maxsize=1)
def _art_qwen35_expert_mapping_types() -> tuple[
    type[Any], type[Any], type[Any], type[Any]
]:
    from megatron.bridge.models.conversion.param_mapping import (
        FusedExpertMapping,
        FusedGatedExpertMapping,
    )

    class _ArtExpertMLPGateUpProjMapping(FusedGatedExpertMapping):
        def hf_to_megatron(
            self,
            hf_weights: Any,
            megatron_module: Any,
        ) -> torch.Tensor:
            from megatron.bridge.models.conversion.param_mapping import (
                _align_expert_weight_to_shape,
            )
            from megatron.bridge.models.conversion.utils import (
                get_module_and_param_from_name,
            )
            from megatron.bridge.utils.common_utils import (
                extract_expert_number_from_param,
            )

            global_expert_number = extract_expert_number_from_param(self.megatron_param)
            expert_weight = _select_qwen35_expert_weight(
                hf_weights,
                global_expert_number=global_expert_number,
                ep_size=int(self.ep_size),
            )
            normalized_param = self._normalize_expert_param_name(self.megatron_param)
            target_param = get_module_and_param_from_name(
                megatron_module, normalized_param
            )[1]
            full_target_shape = (
                target_param.shape[0] * self.tp_size,
                target_param.shape[1],
            )
            gate_target_shape = (
                full_target_shape[0] // 2,
                full_target_shape[1],
            )
            if full_target_shape[0] % 2 != 0:
                raise ValueError(
                    f"Expected even fused dim for {self.megatron_param}, got {full_target_shape}."
                )
            if (
                isinstance(expert_weight, torch.Tensor)
                and expert_weight.ndim == 3
                and expert_weight.shape[0] == 2
            ):
                gate = _align_expert_weight_to_shape(
                    expert_weight[0], torch.Size(gate_target_shape), "gate"
                )
                up = _align_expert_weight_to_shape(
                    expert_weight[1], torch.Size(gate_target_shape), "up"
                )
            else:
                fused = _align_expert_weight_to_shape(
                    cast(torch.Tensor, expert_weight),
                    torch.Size(full_target_shape),
                    "gate_up",
                )
                gate, up = torch.chunk(fused, 2, dim=0)
            return self._gated_mapping.hf_to_megatron(
                {"gate": gate, "up": up},
                megatron_module,
            )

    class _ArtExpertMLPDownProjMapping(FusedExpertMapping):
        def hf_to_megatron(
            self,
            hf_weights: Any,
            megatron_module: Any,
        ) -> torch.Tensor:
            from megatron.bridge.models.conversion.param_mapping import (
                ColumnParallelMapping,
                RowParallelMapping,
                _align_expert_weight_to_shape,
            )
            from megatron.bridge.models.conversion.utils import (
                get_module_and_param_from_name,
            )
            from megatron.bridge.utils.common_utils import (
                extract_expert_number_from_param,
            )

            global_expert_number = extract_expert_number_from_param(self.megatron_param)
            expert_weight = _select_qwen35_expert_weight(
                hf_weights,
                global_expert_number=global_expert_number,
                ep_size=int(self.ep_size),
            )
            normalized_param = self._normalize_expert_param_name(self.megatron_param)
            target_param = get_module_and_param_from_name(
                megatron_module, normalized_param
            )[1]
            if self._mapping is None:
                self._detected_type = self._detect_parallelism_type(megatron_module)
                self._mapping = self._get_or_create_mapping(self._detected_type)
            if isinstance(self._mapping, ColumnParallelMapping):
                full_target_shape = (
                    target_param.shape[0] * self.tp_size,
                    target_param.shape[1],
                )
            elif isinstance(self._mapping, RowParallelMapping):
                full_target_shape = (
                    target_param.shape[0],
                    target_param.shape[1] * self.tp_size,
                )
            else:
                full_target_shape = tuple(target_param.shape)
            aligned = _align_expert_weight_to_shape(
                expert_weight,
                torch.Size(full_target_shape),
                "down_proj",
            )
            return self._mapping.hf_to_megatron(aligned, megatron_module)

    return (
        FusedGatedExpertMapping,
        FusedExpertMapping,
        _ArtExpertMLPGateUpProjMapping,
        _ArtExpertMLPDownProjMapping,
    )


def _select_qwen35_expert_weight(
    hf_weights: Any,
    *,
    global_expert_number: int,
    ep_size: int,
) -> Any:
    from art.megatron.runtime.bridge_runtime import ExpertTensorSlice

    if isinstance(hf_weights, ExpertTensorSlice):
        return hf_weights.get(global_expert_number)
    if isinstance(hf_weights, torch.Tensor) and hf_weights.ndim >= 3:
        if ep_size > 1:
            raise RuntimeError(
                "Qwen3.5 EP expert loading expected a sliced fused-expert "
                "HF tensor, but received the full all-expert tensor for "
                f"global expert {global_expert_number}."
            )
        return hf_weights[global_expert_number]
    return hf_weights


_QWEN35_TEXT_ONLY_BRIDGE_REGISTERED = False


def _propagate_qwen35_text_dtype(hf_pretrained: Any) -> None:
    config = hf_pretrained.config
    config.text_config.dtype = config.dtype


def ensure_qwen35_text_only_bridge_registered() -> None:
    global _QWEN35_TEXT_ONLY_BRIDGE_REGISTERED
    if _QWEN35_TEXT_ONLY_BRIDGE_REGISTERED:
        return

    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import (
        _QWEN3_5_DENSE_HF_CLASS_NAME,
        _QWEN3_5_MOE_HF_CLASS_NAME,
        Qwen35VLBridge,
        Qwen35VLMoEBridge,
    )
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import (
        Qwen35VLModelProvider,
        Qwen35VLMoEModelProvider,
    )
    from megatron.core.models.gpt.gpt_model import GPTModel

    @MegatronModelBridge.register_bridge(  # ty: ignore[invalid-argument-type]
        source=_QWEN3_5_DENSE_HF_CLASS_NAME,
        target=GPTModel,
        provider=Qwen35VLModelProvider,
        model_type="qwen3_5",
    )
    class _ArtQwen35DenseTextOnlyBridge(Qwen35VLBridge):
        def provider_bridge(self, hf_pretrained: Any) -> Any:
            _propagate_qwen35_text_dtype(hf_pretrained)
            return super().provider_bridge(hf_pretrained)

        def mapping_registry(self) -> Any:
            return _qwen35_text_only_mapping_registry(super().mapping_registry())

    @MegatronModelBridge.register_bridge(  # ty: ignore[invalid-argument-type]
        source=_QWEN3_5_MOE_HF_CLASS_NAME,
        target=GPTModel,
        provider=Qwen35VLMoEModelProvider,
        model_type="qwen3_5_moe",
    )
    class _ArtQwen35TextOnlyBridge(Qwen35VLMoEBridge):
        def provider_bridge(self, hf_pretrained: Any) -> Any:
            _propagate_qwen35_text_dtype(hf_pretrained)
            return super().provider_bridge(hf_pretrained)

        def mapping_registry(self) -> Any:
            return _qwen35_text_only_mapping_registry(super().mapping_registry())

    _QWEN35_TEXT_ONLY_BRIDGE_REGISTERED = True


def _linear_attention_pattern(provider: Any) -> list[int]:
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_linear_attention_pattern,
    )

    return list(get_linear_attention_pattern(provider))
