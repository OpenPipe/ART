from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "DEFAULT_DENSE_HANDLER": (
        "art.megatron.model_support.handlers.default_dense",
        "DEFAULT_DENSE_HANDLER",
    ),
    "DefaultDenseHandler": (
        "art.megatron.model_support.handlers.default_dense",
        "DefaultDenseHandler",
    ),
    "DefaultMoeHandler": (
        "art.megatron.model_support.handlers.default_dense",
        "DefaultMoeHandler",
    ),
    "LLAMA3_DENSE_HANDLER": (
        "art.megatron.model_support.handlers.llama3",
        "LLAMA3_DENSE_HANDLER",
    ),
    "Llama3DenseHandler": (
        "art.megatron.model_support.handlers.llama3",
        "Llama3DenseHandler",
    ),
    "QWEN3_DENSE_HANDLER": (
        "art.megatron.model_support.handlers.qwen3_dense",
        "QWEN3_DENSE_HANDLER",
    ),
    "Qwen3DenseHandler": (
        "art.megatron.model_support.handlers.qwen3_dense",
        "Qwen3DenseHandler",
    ),
    "QWEN3_MOE_HANDLER": (
        "art.megatron.model_support.handlers.qwen3_moe",
        "QWEN3_MOE_HANDLER",
    ),
    "Qwen3MoeHandler": (
        "art.megatron.model_support.handlers.qwen3_moe",
        "Qwen3MoeHandler",
    ),
    "QWEN3_5_DENSE_HANDLER": (
        "art.megatron.model_support.handlers.qwen3_5",
        "QWEN3_5_DENSE_HANDLER",
    ),
    "Qwen35DenseHandler": (
        "art.megatron.model_support.handlers.qwen3_5",
        "Qwen35DenseHandler",
    ),
    "QWEN3_5_MOE_HANDLER": (
        "art.megatron.model_support.handlers.qwen3_5",
        "QWEN3_5_MOE_HANDLER",
    ),
    "Qwen35MoeHandler": (
        "art.megatron.model_support.handlers.qwen3_5",
        "Qwen35MoeHandler",
    ),
    "QWEN4_MOE_HANDLER": (
        "art.megatron.model_support.handlers.qwen4",
        "QWEN4_MOE_HANDLER",
    ),
    "Qwen4MoeHandler": (
        "art.megatron.model_support.handlers.qwen4",
        "Qwen4MoeHandler",
    ),
    "DSV4_HANDLER": (
        "art.megatron.model_support.handlers.dsv4",
        "DSV4_HANDLER",
    ),
    "Dsv4Handler": (
        "art.megatron.model_support.handlers.dsv4",
        "Dsv4Handler",
    ),
    "DSV41_HANDLER": (
        "art.megatron.model_support.handlers.dsv41",
        "DSV41_HANDLER",
    ),
    "Dsv41Handler": (
        "art.megatron.model_support.handlers.dsv41",
        "Dsv41Handler",
    ),
    "GLM53_HANDLER": (
        "art.megatron.model_support.handlers.glm53",
        "GLM53_HANDLER",
    ),
    "Glm53Handler": (
        "art.megatron.model_support.handlers.glm53",
        "Glm53Handler",
    ),
    "GPT_OSS_MOE_HANDLER": (
        "art.megatron.model_support.handlers.gpt_oss",
        "GPT_OSS_MOE_HANDLER",
    ),
    "GptOssMoeHandler": (
        "art.megatron.model_support.handlers.gpt_oss",
        "GptOssMoeHandler",
    ),
    "INKLING2_HANDLER": (
        "art.megatron.model_support.handlers.inkling2",
        "INKLING2_HANDLER",
    ),
    "Inkling2Handler": (
        "art.megatron.model_support.handlers.inkling2",
        "Inkling2Handler",
    ),
    "NEMOTRON_H_HANDLER": (
        "art.megatron.model_support.handlers.nemotron_h",
        "NEMOTRON_H_HANDLER",
    ),
    "NemotronHHandler": (
        "art.megatron.model_support.handlers.nemotron_h",
        "NemotronHHandler",
    ),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
