from importlib import import_module

from art.megatron.model_support.spec import (
    DependencyFloor,
    ModelSupportHandler,
    ModelSupportSpec,
    NativeVllmLoraStatus,
)

_DEFAULT_DENSE_HANDLER_KEY = "default_dense"
_LLAMA3_DENSE_HANDLER_KEY = "llama3_dense"
_QWEN3_DENSE_HANDLER_KEY = "qwen3_dense"
_QWEN3_MOE_HANDLER_KEY = "qwen3_moe"
_QWEN3_5_DENSE_HANDLER_KEY = "qwen3_5_dense"
_QWEN3_5_MOE_HANDLER_KEY = "qwen3_5_moe"
_QWEN4_MOE_HANDLER_KEY = "qwen4_moe"
_GEMMA4_DENSE_HANDLER_KEY = "gemma4_dense"
_GEMMA4_EDGE_HANDLER_KEY = "gemma4_edge"
_GEMMA4_MOE_HANDLER_KEY = "gemma4_moe"
_DSV4_HANDLER_KEY = "dsv4"
_DSV41_HANDLER_KEY = "dsv41"
_GLM52_HANDLER_KEY = "glm52"
_GLM53_HANDLER_KEY = "glm53"
_GPT_OSS_MOE_HANDLER_KEY = "gpt_oss_moe"
_INKLING2_HANDLER_KEY = "inkling2"
_NEMOTRON_H_HANDLER_KEY = "nemotron_h_moe"
_VALIDATED_NATIVE_VLLM_LORA_STATUS: NativeVllmLoraStatus = "validated"
_WIP_NATIVE_VLLM_LORA_STATUS: NativeVllmLoraStatus = "wip"
_DISABLED_NATIVE_VLLM_LORA_STATUS: NativeVllmLoraStatus = "disabled"

_DENSE_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_QWEN3_MOE_TARGET_MODULES = (*_DENSE_TARGET_MODULES, "experts")
_GEMMA4_MOE_TARGET_MODULES = (*_DENSE_TARGET_MODULES, "experts")
_GPT_OSS_MOE_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "experts")

_QWEN3_5_DENSE_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_QWEN3_5_MOE_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "experts",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_QWEN4_MOE_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "experts",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_DSV4_TARGET_MODULES = (
    "q_a_proj",
    "q_b_proj",
    "kv_proj",
    "o_a_proj",
    "o_b_proj",
    "compressor.kv_proj",
    "compressor.gate_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "experts",
)
_DSV41_TARGET_MODULES = (
    "wq_a",
    "wkv",
    "wo_b",
    "w1",
    "w3",
    "down_proj",
    "experts",
    "lm_head",
)
_GLM52_TARGET_MODULES = (
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "experts",
)
_GLM53_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "b_proj",
    "f_a_proj",
    "f_b_proj",
    "g_a_proj",
    "g_b_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "experts",
)
from art.megatron.inkling2.spec import INKLING2_DEFAULT_TARGET_MODULES

_NEMOTRON_H_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "up_proj",
    "down_proj",
    "experts",
)
_NEMOTRON_35_SUPER_VL_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "up_proj",
    "down_proj",
    "experts",
    "fc1_latent_proj",
    "fc2_latent_proj",
    "lm_head",
)

DEFAULT_DENSE_SPEC = ModelSupportSpec(
    key="default_dense",
    handler_key=_DEFAULT_DENSE_HANDLER_KEY,
    default_target_modules=_DENSE_TARGET_MODULES,
    native_vllm_lora_status=_DISABLED_NATIVE_VLLM_LORA_STATUS,
)

LLAMA3_DENSE_SPEC = ModelSupportSpec(
    key="llama3_dense",
    handler_key=_LLAMA3_DENSE_HANDLER_KEY,
    model_names=(
        "meta-llama/Meta-Llama-3-8B",
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "meta-llama/Meta-Llama-3-70B",
        "meta-llama/Meta-Llama-3-70B-Instruct",
        "meta-llama/Llama-3.1-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-3.1-70B",
        "meta-llama/Llama-3.1-70B-Instruct",
        "meta-llama/Llama-3.1-405B",
        "meta-llama/Llama-3.1-405B-Instruct",
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B",
        "meta-llama/Llama-3.2-3B-Instruct",
        "meta-llama/Llama-3.3-70B-Instruct",
    ),
    default_target_modules=_DENSE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
)

QWEN3_MOE_SPEC = ModelSupportSpec(
    key="qwen3_moe",
    handler_key=_QWEN3_MOE_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-30B-A3B-Base",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "Qwen/Qwen3-235B-A22B-Instruct-2507",
    ),
    default_target_modules=_QWEN3_MOE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
)

QWEN3_DENSE_SPEC = ModelSupportSpec(
    key="qwen3_dense",
    handler_key=_QWEN3_DENSE_HANDLER_KEY,
    model_names=(
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-0.6B-Base",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-1.7B-Base",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-4B-Base",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-8B-Base",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-14B-Base",
        "OpenPipe/Qwen3-14B-Instruct",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3-32B-Base",
    ),
    default_target_modules=_DENSE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
)

QWEN3_5_DENSE_SPEC = ModelSupportSpec(
    key="qwen3_5_dense",
    handler_key=_QWEN3_5_DENSE_HANDLER_KEY,
    model_names=(
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
        "Qwen/Qwen3.6-27B",
        "Qwen/Qwen3.8-27B",
    ),
    default_target_modules=_QWEN3_5_DENSE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        megatron_bridge="e049cc00c24d03e2ae45d2608c7a44e2d2364e3d",
    ),
)

QWEN3_5_MOE_SPEC = ModelSupportSpec(
    key="qwen3_5_moe",
    handler_key=_QWEN3_5_MOE_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "Qwen/Qwen3.5-35B-A3B",
        "Qwen/Qwen3.5-397B-A17B",
        "Qwen/Qwen3.6-35B-A3B",
    ),
    default_target_modules=_QWEN3_5_MOE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        megatron_bridge="e049cc00c24d03e2ae45d2608c7a44e2d2364e3d",
    ),
)

GEMMA4_MOE_SPEC = ModelSupportSpec(
    key="gemma4_moe",
    handler_key=_GEMMA4_MOE_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "google/gemma-4-26B-A4B",
        "google/gemma-4-26B-A4B-it",
    ),
    default_target_modules=_GEMMA4_MOE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.6.2",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

GEMMA4_DENSE_SPEC = ModelSupportSpec(
    key="gemma4_dense",
    handler_key=_GEMMA4_DENSE_HANDLER_KEY,
    model_names=(
        "google/gemma-4-12B",
        "google/gemma-4-12B-it",
        "google/gemma-4-31B",
        "google/gemma-4-31B-it",
    ),
    default_target_modules=_DENSE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.6.2",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

GEMMA4_EDGE_SPEC = ModelSupportSpec(
    key="gemma4_edge",
    handler_key=_GEMMA4_EDGE_HANDLER_KEY,
    model_names=(
        "google/gemma-4-E4B",
        "google/gemma-4-E4B-it",
        "google/gemma-4-E2B",
        "google/gemma-4-E2B-it",
    ),
    default_target_modules=(*_DENSE_TARGET_MODULES, "lm_head"),
    native_vllm_lora_status=_WIP_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(transformers="5.26.0", megatron_bridge="0.7.1"),
)

DSV4_SPEC = ModelSupportSpec(
    key="dsv4",
    handler_key=_DSV4_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "deepseek-ai/DeepSeek-V4-Flash",
        "deepseek-ai/DeepSeek-V4-Flash-Base",
        "deepseek-ai/DeepSeek-V4-Pro",
        "deepseek-ai/DeepSeek-V4-Pro-Base",
    ),
    default_target_modules=_DSV4_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(transformers="5.12.1"),
)

DEEPSEEK_V41_MOE_SPEC = ModelSupportSpec(
    key="dsv41",
    handler_key=_DSV41_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash",
    ),
    default_target_modules=_DSV41_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(transformers="5.12.1"),
)

GLM52_SPEC = ModelSupportSpec(
    key="glm52",
    handler_key=_GLM52_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "zai-org/GLM-5.2",
        "zai-org/GLM-5.3-BF16",
    ),
    default_target_modules=_GLM52_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.12.1",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

GLM53_SPEC = ModelSupportSpec(
    key="glm53",
    handler_key=_GLM53_HANDLER_KEY,
    is_moe=True,
    model_names=("zai-org/GLM-5.3-Flash",),
    default_target_modules=_GLM53_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.20.2",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

QWEN4_MOE_SPEC = ModelSupportSpec(
    key="qwen4_moe",
    handler_key=_QWEN4_MOE_HANDLER_KEY,
    is_moe=True,
    model_names=("Qwen/Qwen4-35B-A3B",),
    default_target_modules=_QWEN4_MOE_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.26.0",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

GPT_OSS_MOE_SPEC = ModelSupportSpec(
    key="gpt_oss_moe",
    handler_key=_GPT_OSS_MOE_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    ),
    default_target_modules=_GPT_OSS_MOE_TARGET_MODULES,
    native_vllm_lora_status=_WIP_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.6.2",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

NEMOTRON_H_SPEC = ModelSupportSpec(
    key="nemotron_h_moe",
    handler_key=_NEMOTRON_H_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    ),
    default_target_modules=_NEMOTRON_H_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

NEMOTRON_35_SUPER_VL_SPEC = ModelSupportSpec(
    key="nemotron_35_super_vl",
    handler_key=_NEMOTRON_H_HANDLER_KEY,
    is_moe=True,
    model_names=("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",),
    default_target_modules=_NEMOTRON_35_SUPER_VL_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.12.1",
        megatron_bridge="e1a207ac757e5d0ed94d8ffbe1cbd28e81d8c084",
    ),
)

INKLING2_SPEC = ModelSupportSpec(
    key="inkling2",
    handler_key=_INKLING2_HANDLER_KEY,
    is_moe=True,
    model_names=(
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/Inkling-2-Small",
        "thinkingmachines/Inkling-2-Small-MXFP8",
    ),
    default_target_modules=INKLING2_DEFAULT_TARGET_MODULES,
    native_vllm_lora_status=_VALIDATED_NATIVE_VLLM_LORA_STATUS,
    dependency_floor=DependencyFloor(
        transformers="5.24.0",
    ),
)

VALIDATED_MODEL_SUPPORT_SPECS = (
    LLAMA3_DENSE_SPEC,
    QWEN3_MOE_SPEC,
    QWEN3_DENSE_SPEC,
    QWEN3_5_MOE_SPEC,
    QWEN3_5_DENSE_SPEC,
    QWEN4_MOE_SPEC,
    GEMMA4_MOE_SPEC,
    GEMMA4_DENSE_SPEC,
    GEMMA4_EDGE_SPEC,
    DSV4_SPEC,
    DEEPSEEK_V41_MOE_SPEC,
    GLM52_SPEC,
    GLM53_SPEC,
    GPT_OSS_MOE_SPEC,
    INKLING2_SPEC,
    NEMOTRON_H_SPEC,
    NEMOTRON_35_SUPER_VL_SPEC,
)
PROBE_ONLY_MODEL_SUPPORT_SPECS: tuple[ModelSupportSpec, ...] = ()
_ALL_MODEL_SUPPORT_SPECS = (
    DEFAULT_DENSE_SPEC,
    *VALIDATED_MODEL_SUPPORT_SPECS,
    *PROBE_ONLY_MODEL_SUPPORT_SPECS,
)
_SPECS_BY_KEY = {spec.key: spec for spec in _ALL_MODEL_SUPPORT_SPECS}
_SPECS_BY_MODEL = {
    model_name: spec
    for spec in VALIDATED_MODEL_SUPPORT_SPECS
    for model_name in spec.model_names
}
_UNVALIDATED_ARCH_SPECS_BY_MODEL = {
    model_name: spec
    for spec in PROBE_ONLY_MODEL_SUPPORT_SPECS
    for model_name in spec.model_names
}
_HANDLER_IMPORTS: dict[str, tuple[str, str]] = {
    _DEFAULT_DENSE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.default_dense",
        "DEFAULT_DENSE_HANDLER",
    ),
    _LLAMA3_DENSE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.llama3",
        "LLAMA3_DENSE_HANDLER",
    ),
    _QWEN3_DENSE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.qwen3_dense",
        "QWEN3_DENSE_HANDLER",
    ),
    _QWEN3_MOE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.qwen3_moe",
        "QWEN3_MOE_HANDLER",
    ),
    _QWEN3_5_DENSE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.qwen3_5",
        "QWEN3_5_DENSE_HANDLER",
    ),
    _QWEN3_5_MOE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.qwen3_5",
        "QWEN3_5_MOE_HANDLER",
    ),
    _QWEN4_MOE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.qwen4",
        "QWEN4_MOE_HANDLER",
    ),
    _GEMMA4_MOE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.gemma4",
        "GEMMA4_MOE_HANDLER",
    ),
    _GEMMA4_EDGE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.gemma4_edge",
        "GEMMA4_EDGE_HANDLER",
    ),
    _GEMMA4_DENSE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.gemma4",
        "GEMMA4_DENSE_HANDLER",
    ),
    _DSV4_HANDLER_KEY: (
        "art.megatron.model_support.handlers.dsv4",
        "DSV4_HANDLER",
    ),
    _DSV41_HANDLER_KEY: (
        "art.megatron.model_support.handlers.dsv41",
        "DSV41_HANDLER",
    ),
    _GLM52_HANDLER_KEY: (
        "art.megatron.model_support.handlers.glm52",
        "GLM52_HANDLER",
    ),
    _GLM53_HANDLER_KEY: (
        "art.megatron.model_support.handlers.glm53",
        "GLM53_HANDLER",
    ),
    _GPT_OSS_MOE_HANDLER_KEY: (
        "art.megatron.model_support.handlers.gpt_oss",
        "GPT_OSS_MOE_HANDLER",
    ),
    _INKLING2_HANDLER_KEY: (
        "art.megatron.model_support.handlers.inkling2",
        "INKLING2_HANDLER",
    ),
    _NEMOTRON_H_HANDLER_KEY: (
        "art.megatron.model_support.handlers.nemotron_h",
        "NEMOTRON_H_HANDLER",
    ),
}
_BRIDGE_REGISTRATION_IMPORTS: dict[str, tuple[str, str]] = {
    "qwen3_5_dense": (
        "art.megatron.model_support.handlers.qwen3_5",
        "ensure_qwen35_text_only_bridge_registered",
    ),
    "qwen3_5_moe": (
        "art.megatron.model_support.handlers.qwen3_5",
        "ensure_qwen35_text_only_bridge_registered",
    ),
    "qwen4_moe": (
        "art.megatron.model_support.handlers.qwen4",
        "ensure_qwen4_bridge_registered",
    ),
    "gemma4_moe": (
        "art.megatron.model_support.handlers.gemma4",
        "ensure_gemma4_text_only_bridge_registered",
    ),
    "gemma4_dense": (
        "art.megatron.model_support.handlers.gemma4",
        "ensure_gemma4_text_only_bridge_registered",
    ),
    "dsv4": (
        "art.megatron.model_support.handlers.dsv4",
        "ensure_dsv4_bridge_registered",
    ),
    "dsv41": (
        "art.megatron.model_support.handlers.dsv41",
        "ensure_dsv41_bridge_registered",
    ),
    "glm53": (
        "art.megatron.model_support.handlers.glm53",
        "ensure_glm53_bridge_registered",
    ),
    "inkling2": (
        "art.megatron.model_support.handlers.inkling2",
        "ensure_inkling2_bridge_registered",
    ),
    "nemotron_35_super_vl": (
        "art.megatron.model_support.handlers.nemotron_h",
        "ensure_nemotron_super_vl_text_only_bridge_registered",
    ),
}
_HANDLERS_BY_KEY: dict[str, ModelSupportHandler] = {}
_REGISTERED_BRIDGE_KEYS: set[str] = set()

QWEN3_DENSE_MODELS = frozenset(QWEN3_DENSE_SPEC.model_names)
LLAMA3_DENSE_MODELS = frozenset(LLAMA3_DENSE_SPEC.model_names)
QWEN3_MOE_MODELS = frozenset(QWEN3_MOE_SPEC.model_names)
QWEN3_5_DENSE_MODELS = frozenset(QWEN3_5_DENSE_SPEC.model_names)
QWEN3_5_MOE_MODELS = frozenset(QWEN3_5_MOE_SPEC.model_names)
QWEN3_5_MODELS = QWEN3_5_DENSE_MODELS | QWEN3_5_MOE_MODELS
QWEN4_MOE_MODELS = frozenset(QWEN4_MOE_SPEC.model_names)
GEMMA4_MOE_MODELS = frozenset(GEMMA4_MOE_SPEC.model_names)
GEMMA4_DENSE_MODELS = frozenset(GEMMA4_DENSE_SPEC.model_names)
DSV4_MODELS = frozenset(DSV4_SPEC.model_names)
DEEPSEEK_V41_MOE_MODELS = frozenset(DEEPSEEK_V41_MOE_SPEC.model_names)
GLM52_MODELS = frozenset(GLM52_SPEC.model_names)
GLM53_MODELS = frozenset(GLM53_SPEC.model_names)
GPT_OSS_MOE_MODELS = frozenset(GPT_OSS_MOE_SPEC.model_names)
INKLING2_MODELS = frozenset(INKLING2_SPEC.model_names)
NEMOTRON_H_MODELS = frozenset(NEMOTRON_H_SPEC.model_names)
NEMOTRON_35_SUPER_VL_MODELS = frozenset(NEMOTRON_35_SUPER_VL_SPEC.model_names)


class UnsupportedModelArchitectureError(ValueError):
    """Raised when a model has not passed the Megatron support workflow."""


def get_model_support_spec(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> ModelSupportSpec:
    if spec := _SPECS_BY_MODEL.get(base_model):
        return spec
    if allow_unvalidated_arch:
        return _UNVALIDATED_ARCH_SPECS_BY_MODEL.get(base_model, DEFAULT_DENSE_SPEC)
    supported = ", ".join(sorted(_SPECS_BY_MODEL))
    raise UnsupportedModelArchitectureError(
        f"{base_model!r} has not passed the Megatron model-support workflow. "
        "Pass allow_unvalidated_arch=True only for explicit validation/probing. "
        f"Supported models: {supported}."
    )


def get_model_support_spec_by_key(key: str) -> ModelSupportSpec:
    try:
        return _SPECS_BY_KEY[key]
    except KeyError as exc:
        raise KeyError(f"No model support spec registered for {key!r}") from exc


def get_model_support_handler(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> ModelSupportHandler:
    return get_model_support_handler_for_spec(
        get_model_support_spec(
            base_model,
            allow_unvalidated_arch=allow_unvalidated_arch,
        )
    )


def get_model_support_handler_for_spec(
    spec: ModelSupportSpec,
) -> ModelSupportHandler:
    if handler := _HANDLERS_BY_KEY.get(spec.handler_key):
        return handler
    try:
        module_name, attribute_name = _HANDLER_IMPORTS[spec.handler_key]
    except KeyError as exc:
        raise KeyError(
            f"No model support handler registered for {spec.handler_key}"
        ) from exc
    handler = getattr(import_module(module_name), attribute_name)
    if handler.key != spec.handler_key:
        raise RuntimeError(
            f"Model support handler {module_name}.{attribute_name} has key "
            f"{handler.key!r}; expected {spec.handler_key!r}."
        )
    _HANDLERS_BY_KEY[spec.handler_key] = handler
    return handler


def ensure_model_support_bridge_registered_for_spec(
    spec: ModelSupportSpec,
) -> None:
    if spec.key in _REGISTERED_BRIDGE_KEYS:
        return
    bridge_registration = _BRIDGE_REGISTRATION_IMPORTS.get(spec.key)
    if bridge_registration is not None:
        module_name, attribute_name = bridge_registration
        ensure_registered = getattr(import_module(module_name), attribute_name)
        ensure_registered()
    _REGISTERED_BRIDGE_KEYS.add(spec.key)


def default_target_modules_for_model(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> list[str]:
    return list(
        get_model_support_spec(
            base_model,
            allow_unvalidated_arch=allow_unvalidated_arch,
        ).default_target_modules
    )


def vllm_lora_config_for_model(
    base_model: str,
    adapter_config: dict,
    *,
    allow_unvalidated_arch: bool = False,
) -> dict:
    return get_model_support_handler(
        base_model,
        allow_unvalidated_arch=allow_unvalidated_arch,
    ).to_vllm_lora_config(adapter_config)


def native_vllm_lora_status_for_model(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> str:
    return get_model_support_spec(
        base_model,
        allow_unvalidated_arch=allow_unvalidated_arch,
    ).native_vllm_lora_status


def model_uses_expert_parallel(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> bool:
    return get_model_support_spec(
        base_model,
        allow_unvalidated_arch=allow_unvalidated_arch,
    ).is_moe


def model_supports_context_parallel(
    base_model: str,
    *,
    allow_unvalidated_arch: bool = False,
) -> bool:
    spec = get_model_support_spec(
        base_model,
        allow_unvalidated_arch=allow_unvalidated_arch,
    )
    return bool(get_model_support_handler_for_spec(spec).cp_supported)


def is_model_support_registered(base_model: str) -> bool:
    return base_model in _SPECS_BY_MODEL


def list_model_support_specs() -> list[ModelSupportSpec]:
    return list(VALIDATED_MODEL_SUPPORT_SPECS)
