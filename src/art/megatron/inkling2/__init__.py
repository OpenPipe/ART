"""Megatron trainer support for Thinking Machines Lab's Inkling 2 models."""

from __future__ import annotations

from art.megatron.inkling2.spec import (
    INKLING2_ATTENTION_TARGETS,
    INKLING2_DEFAULT_TARGET_MODULES,
    INKLING2_IMAGE_PAD_ID,
    INKLING2_LAYER_PREFIX,
    INKLING2_UNEMBED_KEY_PREFIX,
    INKLING2_VISION_START_TOKEN_ID,
    Inkling2LoopSpec,
    Inkling2QuantFormat,
    Inkling2TextSpec,
    Inkling2VisitStep,
    inkling2_expected_lora_params_per_rank,
    inkling2_quant_experts_enabled,
    inkling2_visit_schedule,
    parse_inkling2_hf_quant_config,
    parse_inkling2_text_spec,
    require_inkling2_spec,
)

__all__ = [
    "INKLING2_ATTENTION_TARGETS",
    "INKLING2_DEFAULT_TARGET_MODULES",
    "INKLING2_IMAGE_PAD_ID",
    "INKLING2_LAYER_PREFIX",
    "INKLING2_UNEMBED_KEY_PREFIX",
    "INKLING2_VISION_START_TOKEN_ID",
    "Inkling2LoopSpec",
    "Inkling2QuantFormat",
    "Inkling2TextSpec",
    "Inkling2VisitStep",
    "inkling2_expected_lora_params_per_rank",
    "inkling2_quant_experts_enabled",
    "inkling2_visit_schedule",
    "parse_inkling2_hf_quant_config",
    "parse_inkling2_text_spec",
    "require_inkling2_spec",
]
