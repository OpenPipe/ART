from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from typing import Any, cast

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.spec_utils import ModuleSpec

from art.megatron.dsv4.deepseek_v4 import DeepSeekV4Attention
from art.megatron.dsv4.layer import (
    Dsv4FinalNorm,
    Dsv4MoELayer,
    Dsv4Router,
    Dsv4TransformerLayer,
)

try:
    import transformer_engine  # noqa: F401

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    HAVE_TE = False


def _dsv4_moe_builder(mlp: Any, *, layer: int) -> Any:
    """Retarget an mcore MoE builder at `Dsv4MoELayer` with a `Dsv4Router`.

    megatron-core 0.20.1 returns `partial(MoELayer, submodules=MoESubmodules(...))`;
    legacy `ModuleSpec(module=MoELayer, ...)` builders are still accepted. Anything
    else raises instead of silently keeping the stock router without hash routing.
    """
    if isinstance(mlp, ModuleSpec):
        target, submodules = mlp.module, mlp.submodules
    elif isinstance(mlp, partial) and "submodules" in mlp.keywords:
        target, submodules = mlp.func, mlp.keywords["submodules"]
    else:
        target, submodules = mlp, None
    if not (isinstance(target, type) and issubclass(target, MoELayer)) or (
        submodules is None
    ):
        raise ValueError(
            f"DeepSeek-V4 expects a MoELayer builder at layer {layer}, got {mlp!r}."
        )
    submodules = replace(submodules, router=Dsv4Router)
    if isinstance(mlp, ModuleSpec):
        rebuilt = copy(mlp)
        rebuilt.module = Dsv4MoELayer
        rebuilt.submodules = submodules
        return rebuilt
    return partial(
        Dsv4MoELayer, *mlp.args, **{**mlp.keywords, "submodules": submodules}
    )


def get_dsv4_decoder_block_spec(config: Any, vp_stage: int | None = None) -> Any:
    config.moe_layer_freq = [1] * int(config.num_layers)
    block_spec = deepcopy(
        get_gpt_decoder_block_spec(
            config,
            use_transformer_engine=HAVE_TE,
            normalization="RMSNorm",
            vp_stage=vp_stage,
        )
    )
    block_spec.layer_norm = Dsv4FinalNorm
    for local_idx, layer_spec in enumerate(block_spec.layer_specs or ()):
        layer_spec.module = Dsv4TransformerLayer
        submodules = cast(Any, layer_spec.submodules)
        submodules.input_layernorm = submodules.pre_mlp_layernorm
        submodules.self_attention = ModuleSpec(
            module=DeepSeekV4Attention,
            submodules=None,
            metainfo={"fuse_input_layernorm": False},
        )
        # DSV4 sets moe_layer_freq to all-MoE above, so every layer must be MoE.
        submodules.mlp = _dsv4_moe_builder(submodules.mlp, layer=local_idx)
    return block_spec
