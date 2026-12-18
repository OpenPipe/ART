"""Text-only Gemma 4 E2B/E4B training with per-layer embeddings and shared KV."""

from __future__ import annotations

from functools import partial
from types import MethodType, SimpleNamespace
from typing import Any, Sequence

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.param_mapping import AutoMapping, QKVMapping
from megatron.bridge.models.gemma.gemma4_bridge import Gemma4Bridge
from megatron.bridge.models.gemma.modeling_gemma4 import (
    Gemma4DenseRotaryEmbedding,
    _attach_ple_modules,
    _compute_per_layer_inputs,
    _gemma4_layer_input,
    _logit_softcapping,
    get_gemma4_layer_spec,
    wire_gemma4_kv_sharing,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TELayerNormColumnParallelLinear,
    TERowParallelLinear,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
)
from megatron.core.transformer.identity_op import IdentityOp
import torch
from torch import Tensor
import torch.utils.checkpoint

from art.megatron.model_support.handlers.default_dense import DefaultDenseHandler
from art.megatron.model_support.handlers.gemma4 import _Gemma4TokenizerMixin
from art.megatron.model_support.spec import (
    FlexAttentionCompileCrashConfig,
    LayerFamilyInstance,
)
from art.megatron.training.gemma4_checkpoint import (
    activate_gemma4_plan,
    supports_gemma4_ac,
)
from art.megatron.training.model_chunks import unwrap_language_model


class _EdgeBridge(Gemma4Bridge):
    def _hf_layer_prefix(self) -> str:
        return "model.language_model."

    def _text_config(self) -> Any:
        return self.hf_config.text_config

    def provider_bridge(self, hf_pretrained: Any) -> Any:
        config = hf_pretrained.config
        provider = self._build_dense_provider(config.text_config)
        provider.art_image_token_id = config.image_token_id
        provider.art_pad_token_id = config.text_config.pad_token_id
        return provider

    def mapping_registry(self) -> Any:
        # ART prefetches every named tensor before Bridge can synthesize absent
        # K/V. Advertise only Q on consumers, retaining Bridge's packed layout.
        text = self._text_config()
        first_shared = text.num_hidden_layers - text.num_kv_shared_layers

        class EdgeQKVMapping(QKVMapping):
            def resolve(self, captures: tuple[str, ...]) -> Any:
                mapping = super().resolve(captures)
                if int(captures[0]) >= first_shared:
                    mapping.hf_param = {"q": mapping.hf_param["q"]}
                return mapping

            def hf_to_megatron(self, hf_weights: Any, megatron_module: Any) -> Tensor:
                if hf_weights is not None and "k" not in hf_weights:
                    q = hf_weights["q"]
                    config = megatron_module.config
                    zeros = q.new_zeros(
                        config.kv_channels * config.num_query_groups, q.size(1)
                    )
                    hf_weights = {"q": q, "k": zeros, "v": zeros}
                return super().hf_to_megatron(hf_weights, megatron_module)

        mappings = []
        for mapping in self._dense_mapping_registry().mappings:
            if isinstance(mapping, QKVMapping):
                mapping = EdgeQKVMapping(mapping.megatron_param, **mapping.hf_param)
            elif mapping.megatron_param.endswith(".input_layernorm.weight"):
                mapping = AutoMapping(
                    "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight",
                    mapping.hf_param,
                )
            mappings.append(mapping)
        return MegatronMappingRegistry(*mappings)


class _EdgeAutoBridge(AutoBridge):
    # AutoBridge normally dispatches afresh on every access, including load
    # hooks and adapter export. Keep this choice local to the Edge bundle.
    @property
    def _model_bridge(self) -> Any:
        bridge = _EdgeBridge()
        bridge.hf_config = self._provider_bridge_input.config
        bridge.hf_pretrained = self.hf_pretrained
        bridge.export_weight_dtype = self.export_weight_dtype
        return bridge


def _edge_layer_spec(config: Any) -> Any:
    spec = get_gemma4_layer_spec(config)
    modules = spec.submodules
    modules.input_layernorm = IdentityOp
    attention = modules.self_attention.submodules
    attention.linear_qkv = TELayerNormColumnParallelLinear
    attention.linear_proj = TERowParallelLinear
    modules.mlp.submodules.linear_fc1 = TEColumnParallelLinear
    modules.mlp.submodules.linear_fc2 = TERowParallelLinear
    return spec


def _edge_provide(
    provider: Any,
    pre_process: bool | None = None,
    post_process: bool | None = None,
    vp_stage: int | None = None,
) -> Any:
    if provider.pipeline_model_parallel_size != 1 or vp_stage is not None:
        raise NotImplementedError("Gemma 4 Edge requires PP=1")
    # DenseProvider.build hardcodes local DotProductAttention (CP=1). Use
    # GPTModelProvider to honor ART's patched layer spec and process groups.
    model = GPTModelProvider.provide(provider, pre_process, post_process, vp_stage)
    model.rotary_pos_emb = Gemma4DenseRotaryEmbedding(provider)
    _attach_ple_modules(model, provider, provider)
    wire_gemma4_kv_sharing(model)
    for layer in model.decoder.layers:
        attn = layer.self_attention
        if attn.is_kv_shared_layer:
            attn.k_layernorm = None
        attn.core_attention.art_sliding_window = (
            provider.window_size[0] + 1 if attn.is_gemma4_sliding_layer else None
        )
    model.embedding.register_forward_hook(_scale_embedding)
    model._preprocess = MethodType(_edge_preprocess, model)
    model.decoder.forward = MethodType(_edge_decoder_forward, model.decoder)
    head = model.output_layer
    head._edge_raw_forward = head.forward
    head.forward = MethodType(_edge_output_forward, head)
    return model


def _ple_ids(config: Any, ids: Tensor) -> Tensor:
    # HF Gemma4Model replaces image placeholders even when in vocabulary.
    mask = (ids == config.art_image_token_id) | (
        ids >= config.per_layer_embed_vocab_size
    )
    return ids.masked_fill(mask, config.art_pad_token_id)


def _scale_embedding(module: Any, args: Any, output: Tensor) -> Tensor:
    # TrainerRank may call embedding directly, then scatter vision features.
    return output * output.new_tensor(output.size(-1) ** 0.5)


def _edge_preprocess(
    model: Any, input_ids: Tensor, position_ids: Tensor, *args: Any, **kwargs: Any
) -> tuple[Any, ...]:
    hidden, _, *rest = GPTModel._preprocess(
        model, input_ids, position_ids, *args, **kwargs
    )
    ple = _compute_per_layer_inputs(model, _ple_ids(model.config, input_ids), hidden)
    # ART supplies already-dispatched positions (including packed resets).
    # Evaluate the two frequency tables locally without a second CP split.
    rope = model.rotary_pos_emb
    angles = []
    for table in (rope.rope_sliding, rope.rope_full):
        phase = position_ids.T.float().unsqueeze(-1) * table.inv_freq
        angles.append(torch.cat((phase, phase), dim=-1).unsqueeze(2))
    # GPTModel.forward and TrainerRank._decoder_hidden both pass this slot
    # through unchanged. Keep PLE local to this invocation, including VLM.
    return hidden, (tuple(angles), ple), *rest


def _run_layer(
    hidden: Tensor, ple: Tensor, *kv: Tensor, layer: Any, **kwargs: Any
) -> tuple[Tensor, ...]:
    attn = layer.self_attention
    # Bridge reads/writes _stored_kv during attention. Limit its lifetime to
    # this call, including during replay of an earlier microbatch.
    source = attn._kv_source_ref() if attn.is_kv_shared_layer else attn
    if kv:
        source._stored_kv = kv
    try:
        output, _ = layer(hidden_states=hidden, per_layer_input=ple, **kwargs)
        if attn.store_full_length_kv:
            return output, *attn._stored_kv
        return (output,)
    finally:
        source._stored_kv = None


def _edge_decoder_forward(
    block: Any,
    hidden_states: Tensor,
    rotary_pos_emb: tuple[tuple[Tensor, Tensor], Tensor],
    **kwargs: Any,
) -> Tensor:
    angles, per_layer_inputs = rotary_pos_emb
    recompute = (
        torch.is_grad_enabled()
        and block.training
        and block.config.recompute_granularity == "full"
    )
    # Reentrant replay runs the initial forward under no_grad. In particular,
    # CP attention must not retain its stage records for every decoder layer.
    # The first checkpoint needs a grad input even with a frozen embedding.
    if recompute and not hidden_states.requires_grad:
        hidden_states = hidden_states.detach().requires_grad_()
    controller = getattr(block, "_art_gemma4_checkpoint", None)
    plan = (
        controller.resolve(hidden_states)
        if recompute and controller and supports_gemma4_ac(block)
        else None
    )
    shared: dict[int, tuple[Tensor, ...]] = {}
    for index, layer in enumerate(block.layers):
        attn = layer.self_attention
        kv = shared[attn.kv_shared_layer_index] if attn.is_kv_shared_layer else ()
        args = (hidden_states, _gemma4_layer_input(per_layer_inputs, layer), *kv)
        # Bridge indexes a Python list by layer_number when passed both
        # tables, specializing the graph on every physical layer.
        rotary = (
            angles[0 if attn.is_gemma4_sliding_layer else 1]
            if hasattr(attn, "is_gemma4_sliding_layer")
            else angles
        )
        run = partial(_run_layer, layer=layer, rotary_pos_emb=rotary, **kwargs)
        if plan is not None and plan.layer_specs[index].mode == "attn_keep":
            # Keep the ordinary PLE and owner/consumer edges in autograd.
            # The MLP checkpoint never needs to look up a mutable KV source.
            with activate_gemma4_plan(plan):
                result = run(*args)
        elif recompute:
            result = torch.utils.checkpoint.checkpoint(run, *args, use_reentrant=True)
        else:
            result = run(*args)
        hidden_states = result[0]
        if attn.store_full_length_kv:
            shared[layer.layer_number - 1] = result[1:]
    return block.final_layernorm(hidden_states)


def _edge_output_forward(
    head: Any,
    input_: Tensor,
    weight: Tensor | None = None,
    runtime_gather_output: bool | None = None,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    logits, bias = head._edge_raw_forward(
        input_, weight=weight, runtime_gather_output=runtime_gather_output, **kwargs
    )
    if bias is not None:
        logits = logits + bias
    adapter = getattr(head, "lm_head_lora", None)
    if adapter is not None:
        group = getattr(head, "tp_group", None)
        tp = group is not None and group.size() > 1
        if tp and head.sequence_parallel:
            input_ = gather_from_sequence_parallel_region(input_, group=group)
        elif tp and not getattr(head, "disable_grad_reduce", False):
            input_ = copy_to_tensor_model_parallel_region(input_, group=group)
        delta = adapter(input_)
        gather = (
            head.gather_output
            if runtime_gather_output is None
            else runtime_gather_output
        )
        if tp and gather:
            delta = gather_from_tensor_model_parallel_region(delta, group=group)
        logits = logits + delta.to(logits.dtype)
    return _logit_softcapping(logits, head.config.final_logit_softcapping), None


class Gemma4EdgeHandler(_Gemma4TokenizerMixin, DefaultDenseHandler):
    key = "gemma4_edge"
    native_vllm_lora_status = "wip"

    def build_provider(self, bridge: Any, *, load_weights: bool) -> tuple[Any, Any]:
        edge = _EdgeAutoBridge(bridge.hf_pretrained)
        edge.hf_model_revision = bridge.hf_model_revision
        return edge, edge.to_megatron_provider(load_weights=load_weights)

    def identity_lora_model_config(self, base_config: Any) -> Any:
        return base_config.text_config

    def identity_lora_target_parameters(
        self, model: Any, *, target_modules: list[str]
    ) -> list[str]:
        names = super().identity_lora_target_parameters(
            model, target_modules=target_modules
        )
        # named_parameters() may deduplicate this tied weight with embed_tokens.
        if "lm_head" in target_modules:
            names.append("lm_head.weight")
        return names

    def configure_provider_for_runtime(self, provider: Any) -> None:
        provider.transformer_layer_spec = _edge_layer_spec
        provider.provide = MethodType(_edge_provide, provider)
        provider.position_embedding_type = "none"
        provider.apply_rope_fusion = False
        # HF uses a single tanh GELU kernel. MCore fast_gelu rounds each
        # intermediate in BF16, which compounds over the shared layers.
        provider.activation_func = partial(torch.nn.functional.gelu, approximate="tanh")
        provider.bias_activation_fusion = False
        provider.moe_shared_expert_overlap = False
        window = provider.window_size[0] + 1
        provider.art_flex_sliding_windows = (window,)
        provider.art_flex_head_dims_by_window = {
            None: provider.global_kv_channels,
            window: provider.kv_channels,
        }

    def flex_attention_compile_crash_config(
        self, provider: Any
    ) -> FlexAttentionCompileCrashConfig:
        return FlexAttentionCompileCrashConfig(
            triton_num_stages_2_head_dims=(provider.global_kv_channels,)
        )

    def collect_layer_families(self, provider: Any) -> list[LayerFamilyInstance]:
        return [
            LayerFamilyInstance(key="gemma4_sliding_attention", layer_index=0),
            LayerFamilyInstance(
                key="gemma4_global_attention",
                layer_index=provider.window_attn_skip_freq.index(False),
            ),
            LayerFamilyInstance(key="dense_mlp", layer_index=0),
        ]

    def apply_lora_adapters(
        self,
        model_chunks: Sequence[Any],
        provider: Any,
        *,
        target_modules: list[str],
        rank: int,
        alpha: int,
    ) -> None:
        from art.megatron.lora import (
            _adapter_model_prefix,
            build_lm_head_lora,
            wrap_dense_mlp,
            wrap_standard_self_attention,
        )
        from art.megatron.model_support.registry import GEMMA4_EDGE_SPEC

        targets = set(target_modules or GEMMA4_EDGE_SPEC.default_target_modules)
        for chunk in model_chunks:
            model = unwrap_language_model(chunk)
            for layer in model.decoder.layers:
                prefix = _adapter_model_prefix(layer)
                attn = layer.self_attention
                selected = targets & (
                    {"q_proj", "o_proj"}
                    if attn.is_kv_shared_layer
                    else {"q_proj", "k_proj", "v_proj", "o_proj"}
                )
                if selected:
                    wrap_standard_self_attention(
                        attn,
                        adapter_model_prefix=prefix,
                        provider=attn.config,
                        target_modules=selected,
                        rank=rank,
                        alpha=alpha,
                    )
                wrap_dense_mlp(
                    layer.mlp,
                    adapter_model_prefix=prefix,
                    provider=layer.mlp.config,
                    target_modules=targets,
                    rank=rank,
                    alpha=alpha,
                )
            if "lm_head" in targets:
                head = model.output_layer
                # Tied GPT heads have no weight parameter of their own.
                site = SimpleNamespace(
                    weight=model.shared_embedding_or_output_weight(),
                    tp_group=head.tp_group,
                )
                head.lm_head_lora = build_lm_head_lora(site, rank=rank, alpha=alpha)

    def build_adapter_weights_by_base(
        self, model_chunks: Sequence[Any]
    ) -> dict[str, list[Any]]:
        from art.megatron.weights.adapter_export import add_lm_head_adapter_weights

        result = super().build_adapter_weights_by_base(model_chunks)
        add_lm_head_adapter_weights(result, model_chunks=model_chunks)
        return result


GEMMA4_EDGE_HANDLER = Gemma4EdgeHandler()
