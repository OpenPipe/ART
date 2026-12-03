from __future__ import annotations

import os
from typing import Any

import torch

from art.megatron.model_support.spec import CompileWorkaroundConfig

_INSTALLED_CONFIG: tuple[frozenset[str], str] | None = None
_SELF_ATTN_LINEAR_PROJ_REDUCE_SCATTER_WORKAROUND_FLAG = (
    "disable_compile_self_attn_linear_proj_reduce_scatter"
)


def _isolate_moe_compile_cache(moe_layer: Any) -> None:
    # Megatron's three CUDA-graph decorators share one wrapped_func code object.
    # Their different signatures and grad modes otherwise spend the same Dynamo
    # recompile budget. Keep one cache per method, still shared across layers.
    for name in ("route", "preprocess", "shared_experts_compute"):
        function = getattr(moe_layer, name)
        function = getattr(function, "_torchdynamo_orig_callable", function)
        if not getattr(function, "__art_compile_cache_isolated__", False):
            function.__code__ = function.__code__.replace()
            function.__art_compile_cache_isolated__ = True


def _require_attr(obj: Any, name: str) -> Any:
    value = getattr(obj, name, None)
    if value is None:
        raise RuntimeError(
            f"Required compile workaround target is missing: {obj}.{name}"
        )
    return value


def _disable(fn):
    if getattr(fn, "__art_compile_disabled__", False):
        return fn
    fn = getattr(fn, "_torchdynamo_orig_callable", fn)
    if getattr(fn, "__art_compile_disabled__", False):
        return fn
    wrapped = torch.compiler.disable(fn)
    setattr(wrapped, "__art_compile_disabled__", True)
    return wrapped


def _disable_attr(obj: Any, name: str) -> None:
    setattr(obj, name, _disable(_require_attr(obj, name)))


def _selected_workaround_flags(
    config: CompileWorkaroundConfig | None,
) -> set[str]:
    raw = os.environ.get("ART_MEGATRON_COMPILE_WORKAROUNDS", "").strip()
    if not raw:
        return set(() if config is None else config.flags)
    if raw.lower() in {"none", "off"}:
        return set()
    return {part.strip() for part in raw.split(",") if part.strip()}


def _install_context_parallel_attention_workaround() -> None:
    from art.megatron.context_parallel import core_attention, executor

    # CP attention owns custom comm and side-stream lifetime management. Keep
    # that wrapper eager; the inner flex attention kernels compile separately.
    executor.run_context_parallel = _disable(executor.run_context_parallel)
    core_attention.run_context_parallel = _disable(core_attention.run_context_parallel)
    core_attention.ArtContextParallelCoreAttention.forward = _disable(
        core_attention.ArtContextParallelCoreAttention.forward
    )


def _install_self_attn_linear_proj_reduce_scatter_workaround() -> None:
    from megatron.core.tensor_parallel import mappings

    from art.megatron import lora as art_lora

    # SelfAttentionLinearProjLoRA imports this symbol directly from
    # art.megatron.lora, so rebinding only megatron.core.tensor_parallel.mappings
    # leaves the compiled LoRA path untouched.
    wrapped = _disable(mappings.reduce_scatter_to_sequence_parallel_region)
    mappings.reduce_scatter_to_sequence_parallel_region = wrapped  # type: ignore[assignment]
    art_lora.reduce_scatter_to_sequence_parallel_region = wrapped  # type: ignore[assignment]


def _install_moe_postprocess_workaround(moe_layer: Any) -> None:
    # Routed token counts change across packed RL steps. Megatron's MoE
    # postprocess reshapes through dispatcher-owned shape state, which makes
    # this small boundary recompile repeatedly while the surrounding layer still
    # benefits from compilation.
    moe_layer.MoELayer.postprocess = _disable(moe_layer.MoELayer.postprocess)


def _install_moe_router_routing_workaround() -> None:
    from megatron.core.transformer.moe import router as moe_router

    # Under torch.compile with CP > 1, Inductor compiles TopKRouter.routing's
    # top-k softmax reduction independently per rank using per-rank sequence
    # length size_hints (e.g. XBLOCK=1 vs XBLOCK=32 after empty/1-token shards
    # on non-zero ranks), changing FP32 reduction order by 1-3 ULPs across CP
    # ranks and amplifying into multi-centinat logprob drift between seq_idx=0
    # and seq_idx>=1. TopKRouter.gating already breaks the graph right before
    # routing and MoE token dispatch breaks right after, so keeping routing
    # eager adds no new graph breaks while guaranteeing bit-exact rank-invariant
    # routing probabilities.
    moe_router.TopKRouter.routing = _disable(moe_router.TopKRouter.routing)


def _install_gemma4_moe_router_routing_workaround() -> None:
    # Megatron Bridge 0.7.1 moved Gemma4TopKRouter from gemma4_provider into
    # modeling_gemma4; a missing class must fail loudly, not skip the workaround.
    from megatron.bridge.models.gemma.modeling_gemma4 import Gemma4TopKRouter

    # Gemma4 overrides TopKRouter.routing to normalize selected probabilities
    # and apply per-expert scaling after calling TopKRouter.routing. Keep the
    # override eager for the same cross-rank reduction invariance.
    Gemma4TopKRouter.routing = _disable(Gemma4TopKRouter.routing)


def _install_dsv4_moe_router_routing_workaround() -> None:
    from art.megatron.dsv4 import layer as dsv4_layer

    # Dsv4Router overrides TopKRouter.routing with custom softmax/sigmoid/
    # sqrtsoftplus normalization and top-k selection; keep it eager for
    # cross-rank reduction invariance.
    dsv4_layer.Dsv4Router.routing = _disable(dsv4_layer.Dsv4Router.routing)


def _install_gemma4_moe_postprocess_workaround() -> None:
    from megatron.bridge.models.gemma import modeling_gemma4

    # Gemma4 overrides MoELayer.postprocess to normalize routed and shared
    # expert outputs. That override sees dynamic routed-token counts, so it
    # needs the same small eager boundary as the base MoE postprocess.
    modeling_gemma4.Gemma4MoELayer.postprocess = _disable(
        modeling_gemma4.Gemma4MoELayer.postprocess
    )


def _install_te_triton_mask_map_workaround() -> None:
    from transformer_engine.pytorch.triton import permutation

    # TE's mask-map path launches custom Triton kernels. Keep their thin Python
    # wrappers eager while the surrounding MoE layer and grouped GEMMs compile.
    for name in (
        "make_row_id_map",
        "permute_with_mask_map",
        "unpermute_with_mask_map",
    ):
        _disable_attr(permutation, name)


def _install_shared_expert_handoff_workaround() -> None:
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    # AOT drops standalone CUDA wait_stream graphs. Keep both ownership
    # handoffs eager, but leave shared-expert math compiled on its side stream.
    for name in ("pre_forward_comm", "get_output"):
        _disable_attr(SharedExpertMLP, name)


def install_torch_compile_workarounds(
    config: CompileWorkaroundConfig | None = None,
) -> None:
    global _INSTALLED_CONFIG
    flags = _selected_workaround_flags(config)
    shared_expert_state = "none" if config is None else config.shared_expert_state
    installed_config = (frozenset(flags), shared_expert_state)
    if _INSTALLED_CONFIG is not None:
        if _INSTALLED_CONFIG != installed_config:
            raise RuntimeError(
                "torch.compile workarounds already installed with a different config"
            )
        return
    from megatron.core.extensions import transformer_engine as te_ext
    from megatron.core.transformer.moe import experts as moe_experts
    from megatron.core.transformer.moe import moe_layer, moe_utils, token_dispatcher

    if "fake_sync_dealloc" in flags:
        try:

            @torch.library.register_fake("streams::sync_dealloc")
            def _sync_dealloc_fake(
                wait_event_index: int,
                src_stream_index: int,
                to_dealloc: torch.Tensor,
            ) -> None:
                del wait_event_index, src_stream_index, to_dealloc
                return None
        except RuntimeError as exc:
            if "already has a fake impl registered" not in str(exc):
                raise

    if "context_parallel_attention" in flags:
        _install_context_parallel_attention_workaround()
    if "shared_expert_stream_handoffs" in flags:
        _install_shared_expert_handoff_workaround()
    if _SELF_ATTN_LINEAR_PROJ_REDUCE_SCATTER_WORKAROUND_FLAG in flags:
        _install_self_attn_linear_proj_reduce_scatter_workaround()
    if "moe_postprocess" in flags:
        _install_moe_postprocess_workaround(moe_layer)
    if "moe_router_routing" in flags:
        _install_moe_router_routing_workaround()
    if "gemma4_moe_router_routing" in flags:
        _install_gemma4_moe_router_routing_workaround()
    if "dsv4_moe_router_routing" in flags:
        _install_dsv4_moe_router_routing_workaround()
    if "gemma4_moe_postprocess" in flags:
        _install_gemma4_moe_postprocess_workaround()

    if "te_moe_permute_with_probs" in flags:
        from transformer_engine.pytorch import permutation as te_permutation

        te_permutation.moe_permute_with_probs = _disable(
            te_permutation.moe_permute_with_probs
        )
        if te_ext.fused_permute_with_probs is not None:
            te_ext.fused_permute_with_probs = _disable(te_ext.fused_permute_with_probs)
        if moe_utils.fused_permute_with_probs is not None:
            moe_utils.fused_permute_with_probs = _disable(
                moe_utils.fused_permute_with_probs
            )
    if "te_triton_permute_with_mask_map" in flags:
        _install_te_triton_mask_map_workaround()
    if "te_moe_unpermute" in flags:
        from transformer_engine.pytorch import permutation as te_permutation

        te_permutation.moe_unpermute = _disable(te_permutation.moe_unpermute)
        if te_ext.fused_unpermute is not None:
            te_ext.fused_unpermute = _disable(te_ext.fused_unpermute)
        if moe_utils.fused_unpermute is not None:
            moe_utils.fused_unpermute = _disable(moe_utils.fused_unpermute)
    if "moe_utils_permute" in flags:
        moe_utils.permute = _disable(moe_utils.permute)
    if "moe_utils_unpermute" in flags:
        moe_utils.unpermute = _disable(moe_utils.unpermute)
    if "te_moe_unpermute_backward" in flags:
        from transformer_engine.pytorch import permutation as te_permutation

        setattr(
            te_permutation._moe_unpermute_mask_map,
            "backward",
            staticmethod(_disable(te_permutation._moe_unpermute_mask_map.backward)),
        )
    if "te_triton_unpermute_bwd_with_merging_probs" in flags:
        from transformer_engine.pytorch.triton import (
            permutation as te_triton_permutation,
        )

        te_triton_permutation.unpermute_with_mask_map_bwd_with_merging_probs = _disable(
            te_triton_permutation.unpermute_with_mask_map_bwd_with_merging_probs
        )
    if "alltoall_dispatch_dtoh" in flags:
        token_dispatcher.MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize = (
            _disable(
                token_dispatcher.MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize
            )
        )
    if "flex_token_dispatch_combine" in flags:
        token_dispatcher.MoEFlexTokenDispatcher.token_dispatch = _disable(
            token_dispatcher.MoEFlexTokenDispatcher.token_dispatch
        )
        token_dispatcher.MoEFlexTokenDispatcher.token_combine = _disable(
            token_dispatcher.MoEFlexTokenDispatcher.token_combine
        )
    if "moe_preprocess" in flags:
        moe_layer.MoELayer.preprocess = _disable(moe_layer.MoELayer.preprocess)
    if "moe_forward" in flags:
        moe_layer.MoELayer.forward = _disable(moe_layer.MoELayer.forward)
    if "mlp_forward" in flags:
        from megatron.core.transformer import mlp

        mlp.MLP.forward = _disable(mlp.MLP.forward)
    if "te_grouped_mlp_forward" in flags:
        moe_experts.TEGroupedMLP.forward = _disable(moe_experts.TEGroupedMLP.forward)
    _INSTALLED_CONFIG = installed_config
