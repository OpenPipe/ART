from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, cast

from PIL import Image
import pytest
from safetensors.torch import save_file
import torch

from art.megatron.model_support import (
    NEMOTRON_35_SUPER_VL_MODELS,
    NEMOTRON_35_SUPER_VL_SPEC,
    NEMOTRON_H_MODELS,
    NEMOTRON_H_SPEC,
    default_target_modules_for_model,
    get_model_support_handler,
    get_model_support_spec,
    model_supports_context_parallel,
    model_uses_expert_parallel,
)
from art.megatron.model_support.handlers.nemotron_h import (
    NEMOTRON_H_HANDLER,
    _adapter_base_metadata,
)
from art.megatron.model_support.registry import _BRIDGE_REGISTRATION_IMPORTS
from art.megatron.nemotron_vision import (
    NEMOTRON_OMNI_IMAGE_TOKEN_ID,
    NemotronOmniImagePreprocessor,
    NemotronOmniVisionSidecar,
    NemotronOmniVisionTower,
)
from art.megatron.routed_experts import (
    _has_duplicate_routes,
    _routes_equal,
    prepare_routes,
    validate_routes,
)
from art.megatron.vision import (
    ImageInput,
    encode_image_aware_token_rows,
    get_vision_sidecar_factory,
    load_vision_sidecar,
    registered_vision_sidecar_model_types,
)
from art.megatron.weights.param_name_canonicalization import canonical_art_param_name

LIGHTNING_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SUPER_VL_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
NANO_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

# Exact half-layer patterns from HF configs:
# Lightning: 52 layers = 23 M + 23 E + 6 *
LIGHTNING_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEME"
# Super-VL: 88 layers = 40 M + 40 E + 8 *
SUPER_VL_PATTERN = "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEMEMEMEME"


@pytest.mark.parametrize(
    ("cp", "ep", "latent_size", "eager"),
    [
        (4, 4, None, True),
        (2, 2, None, True),
        (4, 4, 1024, False),
        (1, 4, None, False),
        (4, 1, None, False),
    ],
)
def test_nemotron_moe_postprocess_compile_boundary(
    cp: int, ep: int, latent_size: int | None, eager: bool
) -> None:
    provider = SimpleNamespace(
        num_moe_experts=128,
        context_parallel_size=cp,
        expert_model_parallel_size=ep,
        moe_latent_size=latent_size,
        moe_shared_expert_overlap=latent_size is None,
    )
    cfg = NEMOTRON_H_HANDLER.compile_workaround_config(provider)
    assert ("moe_postprocess" in cfg.flags) is eager
    assert "te_triton_permute_with_mask_map" in cfg.flags
    assert "flex_token_dispatch_combine" in cfg.flags
    assert not cfg.disable_compile


def _write_config_dir(tmp_path: Path, name: str, payload: dict[str, Any]) -> str:
    model_dir = tmp_path / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    _adapter_base_metadata.cache_clear()
    return str(model_dir)


def _lightning_config_payload() -> dict[str, Any]:
    return {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hidden_size": 2688,
        "vocab_size": 131072,
        "moe_intermediate_size": 1856,
        "moe_shared_expert_intermediate_size": 3712,
        "n_routed_experts": 128,
        "num_experts_per_tok": 6,
    }


def _nano_config_payload() -> dict[str, Any]:
    return {
        **_lightning_config_payload(),
        "auto_map": {
            "AutoConfig": "configuration_nemotron_h.NemotronHConfig",
            "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM",
        },
    }


def _super_vl_config_payload() -> dict[str, Any]:
    return {
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "model_type": "nemotron_h_omni",
        "auto_map": {
            "AutoConfig": "configuration_nemotron_h_omni.NemotronH_Omni_Reasoning_V3_Config",
            "AutoModelForCausalLM": "modeling_nemotron_h_omni.NemotronH_Omni_Reasoning_V3",
        },
        "downsample_ratio": 0.5,
        "ps_version": "v2",
        "img_context_token_id": 18,
        "vit_hidden_size": 1280,
        "projector_hidden_size": 20480,
        "patch_size": 16,
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": 4096,
            "vocab_size": 131072,
            "moe_latent_size": 1024,
            "moe_intermediate_size": 2688,
            "moe_shared_expert_intermediate_size": 5376,
            "n_routed_experts": 512,
            "num_experts_per_tok": 22,
            "num_nextn_predict_layers": 1,
        },
    }


def _make_png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    rng = torch.Generator().manual_seed(seed)
    arr = torch.randint(0, 256, (height, width, 3), generator=rng, dtype=torch.uint8)
    img = Image.fromarray(arr.numpy(), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Registry, specs, target modules, and exact Thinky Tinker param counts
# ---------------------------------------------------------------------------


def test_registry_and_handler_metadata() -> None:
    assert LIGHTNING_MODEL_ID in NEMOTRON_H_MODELS
    assert SUPER_VL_MODEL_ID in NEMOTRON_35_SUPER_VL_MODELS

    lightning_spec = get_model_support_spec(LIGHTNING_MODEL_ID)
    super_spec = get_model_support_spec(SUPER_VL_MODEL_ID)
    assert lightning_spec is NEMOTRON_H_SPEC
    assert super_spec is NEMOTRON_35_SUPER_VL_SPEC
    assert super_spec.key == "nemotron_35_super_vl"
    assert super_spec.is_moe is True
    assert super_spec.native_vllm_lora_status == "validated"
    assert model_uses_expert_parallel(SUPER_VL_MODEL_ID) is True
    assert model_supports_context_parallel(SUPER_VL_MODEL_ID) is True
    assert model_supports_context_parallel(LIGHTNING_MODEL_ID) is True

    handler = get_model_support_handler(SUPER_VL_MODEL_ID)
    assert handler is NEMOTRON_H_HANDLER
    assert handler.cp_supported is True
    assert handler.supports_lora_layout is True

    assert _BRIDGE_REGISTRATION_IMPORTS["nemotron_35_super_vl"] == (
        "art.megatron.model_support.handlers.nemotron_h",
        "ensure_nemotron_super_vl_text_only_bridge_registered",
    )

    lightning_targets = set(default_target_modules_for_model(LIGHTNING_MODEL_ID))
    assert lightning_targets == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj",
        "out_proj",
        "up_proj",
        "down_proj",
        "experts",
    }
    assert "gate_proj" not in lightning_targets
    assert "lm_head" not in lightning_targets

    super_targets = set(default_target_modules_for_model(SUPER_VL_MODEL_ID))
    assert super_targets == lightning_targets | {
        "fc1_latent_proj",
        "fc2_latent_proj",
        "lm_head",
    }
    assert "gate_proj" not in super_targets

    suffixes = set(
        NEMOTRON_H_HANDLER._identity_lora_parameter_suffixes(list(super_targets))
    )
    assert {
        "mixer.in_proj.weight",
        "mixer.out_proj.weight",
        "mixer.fc1_latent_proj.weight",
        "mixer.fc2_latent_proj.weight",
        "lm_head.weight",
    }.issubset(suffixes)

    composite = SimpleNamespace(
        model_type="nemotron_h_omni",
        llm_config=SimpleNamespace(model_type="nemotron_h", hidden_size=4096),
        vision_config=SimpleNamespace(hidden_size=1280),
    )
    unwrapped = NEMOTRON_H_HANDLER.identity_lora_model_config(composite)
    assert unwrapped.model_type == "art_nemotron_h_identity_lora"
    assert unwrapped.hidden_size == 4096
    assert composite.llm_config.model_type == "nemotron_h"
    assert composite.vision_config.hidden_size == 1280


def test_exact_thinky_tinker_shared_outer_params_per_rank() -> None:
    # Lightning-30B-A3B: H=2688, V=131072, 6 attn (32q/2kv, d=128),
    # 23 Mamba (64 heads x 64 dim = 4096, d_state=128, n_groups=8 -> in_proj=10304, out_proj=4096),
    # 23 MoE (128 experts, inter=1856, shared_inter=3712, non-gated shared_outer).
    l_h = 2688
    l_attn = 6 * (
        (l_h + 32 * 128)  # q_proj
        + (l_h + 2 * 128)  # k_proj
        + (l_h + 2 * 128)  # v_proj
        + (32 * 128 + l_h)  # o_proj
    )
    l_mamba_in = 2 * (64 * 64) + 2 * (8 * 128) + 64  # 10304
    l_mamba = 23 * ((l_h + l_mamba_in) + (64 * 64 + l_h))
    l_shared = 23 * ((l_h + 3712) + (3712 + l_h))
    # shared_outer non-gated routed experts: shared up.A (H) + E*up.B (E*I) + E*down.A (E*I) + shared down.B (H)
    l_routed = 23 * (l_h + 128 * 1856 + 128 * 1856 + l_h)
    l_lm_head = l_h + 131072
    assert l_attn + l_mamba + l_shared + l_routed + l_lm_head == 12_051_520

    # Super-VL-120B-A12B: H=4096, V=131072, 8 attn (32q/2kv, d=128),
    # 40 Mamba (128 heads x 64 dim = 8192, d_state=128, n_groups=8 -> in_proj=18560, out_proj=8192),
    # 40 LatentMoE (latent=1024, 512 experts, inter=2688, shared_inter=5376, non-gated shared_outer).
    s_h, s_lat = 4096, 1024
    s_attn = 8 * (
        (s_h + 32 * 128) + (s_h + 2 * 128) + (s_h + 2 * 128) + (32 * 128 + s_h)
    )
    s_mamba_in = 2 * (128 * 64) + 2 * (8 * 128) + 128  # 18560
    s_mamba = 40 * ((s_h + s_mamba_in) + (128 * 64 + s_h))
    s_shared = 40 * ((s_h + 5376) + (5376 + s_h))
    s_latent = 40 * ((s_h + s_lat) + (s_lat + s_h))
    s_routed = 40 * (s_lat + 512 * 2688 + 512 * 2688 + s_lat)
    s_lm_head = s_h + 131072
    assert s_attn + s_mamba + s_shared + s_latent + s_routed + s_lm_head == 113_083_392
    # Also matches Thinky Tinker MLP breakdown: shared + latent + routed = 111,349,760
    assert s_shared + s_latent + s_routed == 111_349_760


# ---------------------------------------------------------------------------
# 2. PEFT / shared_outer / vLLM shared_outer_v1 3D codec (w1 & w2 only, NO w3)
# ---------------------------------------------------------------------------


def test_lightning_shared_outer_vllm_codec_trims_and_repads(tmp_path: Path) -> None:
    model_dir = _write_config_dir(tmp_path, "lightning", _lightning_config_payload())
    r, h, e, logical, internal = 4, 2688, 128, 1856, 1920
    cfg = {
        "base_model_name_or_path": model_dir,
        "r": r,
        "lora_alpha": 8,
        "art_lora_layout": {"expert": "shared_outer"},
        "target_modules": list(NEMOTRON_H_SPEC.default_target_modules),
    }

    up_a = torch.randn(r, h)
    up_b_padded = torch.randn(e, internal, r)
    up_b_padded[:, logical:, :] = 0.0
    down_a_padded = torch.randn(e, r, internal)
    down_a_padded[:, :, logical:] = 0.0
    down_b = torch.randn(h, r)
    q_a = torch.randn(r, h)
    lm_a = torch.randn(r, h)
    lm_b = torch.randn(131072, r)

    art_compact = {
        "base_model.model.backbone.layers.1.mixer.experts.shared.up_proj.lora_A.weight": up_a,
        "base_model.model.backbone.layers.1.mixer.experts.stacked.up_proj.lora_B.weight": up_b_padded,
        "base_model.model.backbone.layers.1.mixer.experts.stacked.down_proj.lora_A.weight": down_a_padded,
        "base_model.model.backbone.layers.1.mixer.experts.shared.down_proj.lora_B.weight": down_b,
        "base_model.model.backbone.layers.5.mixer.q_proj.lora_A.weight": q_a,
        "base_model.model.lm_head.lora_A.weight": lm_a,
        "base_model.model.lm_head.lora_B.weight": lm_b,
    }

    vllm_tensors, vllm_cfg = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        art_compact, adapter_config=cfg
    )
    assert "experts" in vllm_cfg["target_modules"]
    assert not any(".w3." in k for k in vllm_tensors)

    for tensors, missing in ((art_compact, ".up_proj."), (vllm_tensors, ".w2.")):
        partial = {k: v for k, v in tensors.items() if missing not in k}
        with pytest.raises(ValueError, match="requires both up_proj and down_proj"):
            NEMOTRON_H_HANDLER.to_vllm_lora_tensors(partial, adapter_config=cfg)

    for tensors, suffix in (
        (art_compact, "up_proj.lora_B.weight"),
        (vllm_tensors, "w2.lora_A.weight"),
    ):
        key = next(k for k in tensors if k.endswith(suffix))
        with pytest.raises(ValueError, match=f"expected all {e} routed experts"):
            NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
                {**tensors, key: tensors[key][:1]}, adapter_config=cfg
            )

    exp_prefix = "base_model.model.model.layers.1.mixer.experts"
    assert vllm_tensors[f"{exp_prefix}.w1.lora_A.weight"].shape == (1, r, h)
    assert vllm_tensors[f"{exp_prefix}.w1.lora_B.weight"].shape == (e, logical, r)
    assert vllm_tensors[f"{exp_prefix}.w2.lora_A.weight"].shape == (e, r, logical)
    assert vllm_tensors[f"{exp_prefix}.w2.lora_B.weight"].shape == (1, h, r)
    torch.testing.assert_close(vllm_tensors[f"{exp_prefix}.w1.lora_A.weight"][0], up_a)
    torch.testing.assert_close(
        vllm_tensors[f"{exp_prefix}.w1.lora_B.weight"], up_b_padded[:, :logical, :]
    )
    torch.testing.assert_close(
        vllm_tensors[f"{exp_prefix}.w2.lora_A.weight"], down_a_padded[:, :, :logical]
    )
    torch.testing.assert_close(
        vllm_tensors[f"{exp_prefix}.w2.lora_B.weight"][0], down_b
    )
    torch.testing.assert_close(
        vllm_tensors["base_model.model.model.layers.5.mixer.q_proj.lora_A.weight"], q_a
    )
    torch.testing.assert_close(
        vllm_tensors["base_model.model.lm_head.lora_A.weight"], lm_a
    )
    torch.testing.assert_close(
        vllm_tensors["base_model.model.lm_head.lora_B.weight"], lm_b
    )

    # Round-trip back into ART -> re-padded 1856 -> 1920 with zero padding tail
    rt_art = NEMOTRON_H_HANDLER.from_vllm_lora_tensors(vllm_tensors, adapter_config=cfg)
    assert rt_art[
        "base_model.model.backbone.layers.1.mixer.experts.0.up_proj.lora_B.weight"
    ].shape == (internal, r)
    assert torch.all(
        rt_art[
            "base_model.model.backbone.layers.1.mixer.experts.0.up_proj.lora_B.weight"
        ][logical:]
        == 0
    )
    assert rt_art[
        "base_model.model.backbone.layers.1.mixer.experts.0.down_proj.lora_A.weight"
    ].shape == (r, internal)
    assert torch.all(
        rt_art[
            "base_model.model.backbone.layers.1.mixer.experts.0.down_proj.lora_A.weight"
        ][:, logical:]
        == 0
    )

    # Re-exporting per-expert ART tensors yields bit-identical vLLM 3D shared_outer_v1!
    vllm_reexport, _ = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        rt_art, adapter_config=cfg
    )
    assert set(vllm_reexport) == set(vllm_tensors)
    for key in vllm_tensors:
        assert torch.equal(vllm_reexport[key], vllm_tensors[key])


def test_super_vl_shared_outer_vllm_codec_zero_padding_and_prefixes(
    tmp_path: Path,
) -> None:
    model_dir = _write_config_dir(tmp_path, "super_vl", _super_vl_config_payload())
    r, h, lat, e, inter = 2, 32, 16, 4, 2688
    # Override n_routed_experts in a small local config keeping inter=2688 (% 128 == 0)
    payload = _super_vl_config_payload()
    payload["llm_config"]["n_routed_experts"] = e
    model_dir = _write_config_dir(tmp_path, "super_vl_small", payload)
    cfg = {
        "base_model_name_or_path": model_dir,
        "r": r,
        "lora_alpha": 4,
        "art_lora_layout": {"expert": "shared_outer"},
        "target_modules": list(NEMOTRON_35_SUPER_VL_SPEC.default_target_modules),
    }

    up_a = torch.randn(r, lat)
    up_b = torch.randn(e, inter, r)
    down_a = torch.randn(e, r, inter)
    down_b = torch.randn(lat, r)
    fc1_a = torch.randn(r, h)
    fc1_b = torch.randn(lat, r)
    fc2_a = torch.randn(r, lat)
    fc2_b = torch.randn(h, r)
    lm_a = torch.randn(r, h)
    lm_b = torch.randn(64, r)

    art_compact = {
        "base_model.model.backbone.layers.1.mixer.experts.shared.up_proj.lora_A.weight": up_a,
        "base_model.model.backbone.layers.1.mixer.experts.stacked.up_proj.lora_B.weight": up_b,
        "base_model.model.backbone.layers.1.mixer.experts.stacked.down_proj.lora_A.weight": down_a,
        "base_model.model.backbone.layers.1.mixer.experts.shared.down_proj.lora_B.weight": down_b,
        "base_model.model.backbone.layers.1.mixer.fc1_latent_proj.lora_A.weight": fc1_a,
        "base_model.model.backbone.layers.1.mixer.fc1_latent_proj.lora_B.weight": fc1_b,
        "base_model.model.backbone.layers.1.mixer.fc2_latent_proj.lora_A.weight": fc2_a,
        "base_model.model.backbone.layers.1.mixer.fc2_latent_proj.lora_B.weight": fc2_b,
        "base_model.model.lm_head.lora_A.weight": lm_a,
        "base_model.model.lm_head.lora_B.weight": lm_b,
    }

    vllm_tensors, _ = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        art_compact, adapter_config=cfg
    )
    assert not any(".w3." in k for k in vllm_tensors)
    lp = "base_model.model.language_model.model.layers.1.mixer"
    assert vllm_tensors[f"{lp}.experts.w1.lora_A.weight"].shape == (1, r, lat)
    assert vllm_tensors[f"{lp}.experts.w1.lora_B.weight"].shape == (e, inter, r)
    assert vllm_tensors[f"{lp}.experts.w2.lora_A.weight"].shape == (e, r, inter)
    assert vllm_tensors[f"{lp}.experts.w2.lora_B.weight"].shape == (1, lat, r)
    assert torch.equal(vllm_tensors[f"{lp}.fc1_latent_proj.lora_A.weight"], fc1_a)
    assert torch.equal(vllm_tensors[f"{lp}.fc2_latent_proj.lora_B.weight"], fc2_b)
    assert torch.equal(
        vllm_tensors["base_model.model.language_model.lm_head.lora_A.weight"], lm_a
    )
    assert torch.equal(
        vllm_tensors["base_model.model.language_model.lm_head.lora_B.weight"], lm_b
    )

    rt_art = NEMOTRON_H_HANDLER.from_vllm_lora_tensors(vllm_tensors, adapter_config=cfg)
    assert "base_model.model.lm_head.lora_A.weight" in rt_art
    assert (
        "base_model.model.backbone.layers.1.mixer.fc1_latent_proj.lora_A.weight"
        in rt_art
    )
    vllm_reexport, _ = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        rt_art, adapter_config=cfg
    )
    assert set(vllm_reexport) == set(vllm_tensors)
    for key in vllm_tensors:
        assert torch.equal(vllm_reexport[key], vllm_tensors[key])

    # Reject w3 explicitly
    bad = dict(vllm_tensors)
    bad[f"{lp}.experts.w3.lora_A.weight"] = up_a.unsqueeze(0)
    with pytest.raises(ValueError, match="w3"):
        NEMOTRON_H_HANDLER.from_vllm_lora_tensors(bad, adapter_config=cfg)


def test_nano_prefix_preserved(tmp_path: Path) -> None:
    model_dir = _write_config_dir(tmp_path, "nano", _nano_config_payload())
    logical, internal, experts, layer_prefix, lm_head_prefix = _adapter_base_metadata(
        model_dir
    )
    assert (logical, internal, experts) == (1856, 1920, 128)
    assert layer_prefix == "base_model.model.backbone.layers."
    assert lm_head_prefix == "base_model.model.lm_head."


# ---------------------------------------------------------------------------
# 3. Canonicalization & compact_expert_3d zero-duplication packed publish
# ---------------------------------------------------------------------------


def test_canonical_art_param_name_latent_proj() -> None:
    assert (
        canonical_art_param_name(
            "module.decoder.layers.1.mlp.fc1_latent_proj.fc1_latent_proj.weight"
        )
        == "decoder.layers.1.mlp.fc1_latent_proj.weight"
    )
    assert (
        canonical_art_param_name(
            "decoder.layers.1.mlp.fc2_latent_proj.fc2_latent_proj.weight"
        )
        == "decoder.layers.1.mlp.fc2_latent_proj.weight"
    )


def test_compact_expert_3d_publish_zero_duplication_across_ep_ranks(
    tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("megatron.core")
    from art.megatron.weights import lora_publish

    # Lightweight fake LoRA module matching the interface read by lora_publish
    class _FakeExpertLora(torch.nn.Module):
        def __init__(
            self,
            prefix: str,
            a_t: torch.Tensor,
            b_t: torch.Tensor,
            expert_ids: tuple[int, ...],
            shared_factor: str | None,
        ) -> None:
            super().__init__()
            self.adapter_model_prefix = prefix
            self.is_expert = True
            self.expert_ids = expert_ids
            self.num_local_experts = len(expert_ids)
            self.lora_layout = SimpleNamespace(
                expert="shared_outer", qwen_parameterization="tied_v0"
            )
            self.A_T = torch.nn.Parameter(a_t)
            self.B_T = torch.nn.Parameter(b_t)
            for p in (self.A_T, self.B_T):
                setattr(p, "lora_tp_sharded", False)
                setattr(p, "lora_shard_domain", "expert_tp")
                setattr(p, "lora_tp_shard_dim", None)
            if shared_factor == "A":
                setattr(self.A_T, "lora_shared_expert", True)
            elif shared_factor == "B":
                setattr(self.B_T, "lora_shared_expert", True)

        def _lora_params(self, ref=None):
            del ref
            return [("lora_A.weight", self.A_T), ("lora_B.weight", self.B_T)]

        def _should_export_parameter(self, param):
            del param
            return True

        def _manifest_for_param(self, param):
            del param
            return {
                "domain": "expert_tp",
                "sharded": False,
                "shard_dim": None,
                "shard_world_size": 1,
                "shard_rank": 0,
            }

        def _expected_weight_keys(self, suffix):
            return [
                f"{self.adapter_model_prefix.format(expert=e)}.{suffix}.weight"
                for e in self.expert_ids
            ]

    monkeypatch.setattr(
        lora_publish,
        "iter_lora_modules",
        lambda chunks: [
            m for c in chunks for m in c.modules() if isinstance(m, _FakeExpertLora)
        ],
    )
    monkeypatch.setattr(
        lora_publish,
        "lora_factor_view",
        lambda tensor, idx: tensor[0] if tensor.shape[0] == 1 else tensor[idx],
    )

    r, lat, inter = 2, 8, 128
    shared_a = torch.randn(1, lat, r)
    shared_b = torch.randn(1, r, lat)
    up_b_ep0, up_b_ep1 = torch.randn(2, r, inter), torch.randn(2, r, inter)
    down_a_ep0, down_a_ep1 = torch.randn(2, inter, r), torch.randn(2, inter, r)

    prefix = "base_model.model.backbone.layers.1.mixer.experts.{expert}"
    rank0_model = torch.nn.ModuleList(
        [
            _FakeExpertLora(
                f"{prefix}.up_proj", shared_a.clone(), up_b_ep0, (0, 1), "A"
            ),
            _FakeExpertLora(
                f"{prefix}.down_proj", down_a_ep0, shared_b.clone(), (0, 1), "B"
            ),
        ]
    )
    rank1_model = torch.nn.ModuleList(
        [
            _FakeExpertLora(
                f"{prefix}.up_proj", shared_a.clone(), up_b_ep1, (2, 3), "A"
            ),
            _FakeExpertLora(
                f"{prefix}.down_proj", down_a_ep1, shared_b.clone(), (2, 3), "B"
            ),
        ]
    )

    groups = NEMOTRON_H_HANDLER.expert_packed_lora_groups()
    t0, m0 = lora_publish.collect_local_packed_expert_entries(
        cast(Any, [rank0_model]), {}, owner_rank=0, packed_expert_groups=groups
    )
    t1, m1 = lora_publish.collect_local_packed_expert_entries(
        cast(Any, [rank1_model]), {}, owner_rank=1, packed_expert_groups=groups
    )

    # EP rank 0 emits all 4 slots (with shape[0]==1 for shared A & B!);
    # EP rank 1 skips BOTH shared slots (ZERO redundant broadcast of shared outer factors!).
    assert len(t0) == 4
    assert len(t1) == 2
    assert not any(k.endswith("up_proj.lora_A.weight") for k in t1)
    assert not any(k.endswith("down_proj.lora_B.weight") for k in t1)

    all_meta = [*m0, *m1]
    all_tensors = {
        **{(0, k): v for k, v in t0.items()},
        **{(1, k): v for k, v in t1.items()},
    }
    merged = lora_publish.merge_packed_expert_adapter_entries(all_meta, all_tensors)

    base = "base_model.model.backbone.layers.1.mixer.experts"
    assert merged[f"{base}.up_proj.lora_A.weight"].shape == (1, r, lat)
    assert merged[f"{base}.up_proj.lora_B.weight"].shape == (4, inter, r)
    assert merged[f"{base}.down_proj.lora_A.weight"].shape == (4, r, inter)
    assert merged[f"{base}.down_proj.lora_B.weight"].shape == (1, lat, r)

    # Feeds cleanly straight into to_vllm_lora_tensors using a real Super-VL config dir
    payload = _super_vl_config_payload()
    payload["llm_config"]["n_routed_experts"] = 4
    payload["llm_config"]["moe_intermediate_size"] = inter
    model_dir = _write_config_dir(tmp_path, "super_vl_publish", payload)
    vllm_tensors, _ = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        merged,
        adapter_config={
            "base_model_name_or_path": model_dir,
            "r": r,
            "art_lora_layout": {"expert": "shared_outer"},
        },
    )
    vp = "base_model.model.language_model.model.layers.1.mixer.experts"
    torch.testing.assert_close(
        vllm_tensors[f"{vp}.w1.lora_A.weight"], shared_a[0].T.unsqueeze(0)
    )
    torch.testing.assert_close(
        vllm_tensors[f"{vp}.w2.lora_B.weight"], shared_b[0].T.unsqueeze(0)
    )
    torch.testing.assert_close(
        vllm_tensors[f"{vp}.w1.lora_B.weight"],
        torch.cat([up_b_ep0, up_b_ep1], dim=0).transpose(-1, -2),
    )


@pytest.mark.parametrize("projection", ["up_proj", "down_proj"])
@pytest.mark.parametrize("layout", [None, "per_expert", "shared_outer"])
def test_partial_experts_rejected_before_training(
    projection: str, layout: str | None
) -> None:
    with pytest.raises(ValueError, match="requires both up_proj and down_proj"):
        NEMOTRON_H_HANDLER.apply_lora_adapters(
            [],
            None,
            target_modules=[projection],
            rank=4,
            alpha=8,
            lora_layout=cast(Any, SimpleNamespace(expert=layout)) if layout else None,
        )


def test_nemotron_per_expert_2d_export_missing_base_model_and_zero_clone_import(
    tmp_path: Path,
) -> None:
    """Verify per_expert preserves 2D PEFT export, missing base_model fails loudly, and import aliases shared factors."""
    # 1. Missing base_model_name_or_path must fail loudly (no silent prefix/trim skip)
    with pytest.raises(RuntimeError, match="base_model_name_or_path"):
        NEMOTRON_H_HANDLER.to_vllm_lora_tensors({}, adapter_config={"r": 4})
    with pytest.raises(RuntimeError, match="base_model_name_or_path"):
        NEMOTRON_H_HANDLER.from_vllm_lora_tensors({}, adapter_config={"r": 4})

    # 2. per_expert Lightning export (both packed 3D [E, ...] and per-expert 2D) -> 2D PEFT trimmed 1920 -> 1856
    r, hidden, num_experts, logical, internal = 4, 16, 4, 1856, 1920
    payload = _lightning_config_payload()
    payload["n_routed_experts"] = num_experts
    lightning_dir = _write_config_dir(tmp_path, "lightning_per_expert", payload)

    art_prefix = "base_model.model.backbone.layers.1.mixer.experts"
    vllm_prefix = "base_model.model.model.layers.1.mixer.experts"
    up_a_e = torch.randn(num_experts, r, hidden)
    up_b_e = torch.randn(num_experts, internal, r)
    up_b_e[:, logical:, :] = 0.0
    down_a_e = torch.randn(num_experts, r, internal)
    down_a_e[:, :, logical:] = 0.0
    down_b_e = torch.randn(num_experts, hidden, r)

    per_expert_cfg = {
        "base_model_name_or_path": lightning_dir,
        "r": r,
        "target_modules": ["up_proj", "down_proj"],
    }

    # 2a. Packed 3D per_expert input -> 2D per-expert output
    packed_tensors = {
        f"{art_prefix}.up_proj.lora_A.weight": up_a_e,
        f"{art_prefix}.up_proj.lora_B.weight": up_b_e,
        f"{art_prefix}.down_proj.lora_A.weight": down_a_e,
        f"{art_prefix}.down_proj.lora_B.weight": down_b_e,
    }
    exported_packed, cfg_packed = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        packed_tensors, adapter_config=per_expert_cfg
    )
    assert not any(".w1." in k or ".w2." in k for k in exported_packed)
    assert len(exported_packed) == num_experts * 4
    assert cfg_packed["target_modules"] == ["up_proj", "down_proj"]
    for e in range(num_experts):
        assert exported_packed[f"{vllm_prefix}.{e}.up_proj.lora_A.weight"].shape == (
            r,
            hidden,
        )
        assert exported_packed[f"{vllm_prefix}.{e}.up_proj.lora_B.weight"].shape == (
            logical,
            r,
        )
        assert exported_packed[f"{vllm_prefix}.{e}.down_proj.lora_A.weight"].shape == (
            r,
            logical,
        )
        assert exported_packed[f"{vllm_prefix}.{e}.down_proj.lora_B.weight"].shape == (
            hidden,
            r,
        )

    # Complete key sets can still hide incomplete or oversized expert stacks.
    for key, value in packed_tensors.items():
        for malformed in (value[:-1], torch.cat([value, value[:1]])):
            with pytest.raises(ValueError, match="expected all 4 routed experts"):
                NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
                    {**packed_tensors, key: malformed}, adapter_config=per_expert_cfg
                )

    with pytest.raises(ValueError, match="distinct"):
        NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
            {**packed_tensors, f"{art_prefix}.up_proj.lora_A.weight": up_a_e[:1]},
            adapter_config=per_expert_cfg,
        )

    # 2b. Per-expert 2D ART input -> 2D per-expert output, round-tripping losslessly via from_vllm_lora_tensors
    art_2d: dict[str, torch.Tensor] = {}
    for e in range(num_experts):
        art_2d[f"{art_prefix}.{e}.up_proj.lora_A.weight"] = up_a_e[e]
        art_2d[f"{art_prefix}.{e}.up_proj.lora_B.weight"] = up_b_e[e]
        art_2d[f"{art_prefix}.{e}.down_proj.lora_A.weight"] = down_a_e[e]
        art_2d[f"{art_prefix}.{e}.down_proj.lora_B.weight"] = down_b_e[e]
    exported_2d, _ = NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
        art_2d, adapter_config=per_expert_cfg
    )
    for k, v in exported_packed.items():
        torch.testing.assert_close(exported_2d[k], v)

    # Reject either missing projection even if only the last expert is partial.
    for proj in ("up_proj", "down_proj"):
        for tensors, missing in (
            (packed_tensors, f".{proj}."),
            (art_2d, f".{num_experts - 1}.{proj}."),
        ):
            partial = {k: v for k, v in tensors.items() if missing not in k}
            with pytest.raises(ValueError, match="requires both up_proj and down_proj"):
                NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
                    partial, adapter_config=per_expert_cfg
                )

    missing_expert = {k: v for k, v in art_2d.items() if ".experts.3." not in k}
    with pytest.raises(ValueError, match="expected all 4 routed experts"):
        NEMOTRON_H_HANDLER.to_vllm_lora_tensors(
            missing_expert, adapter_config=per_expert_cfg
        )

    reimported_2d = NEMOTRON_H_HANDLER.from_vllm_lora_tensors(
        exported_2d, adapter_config=per_expert_cfg
    )
    for e in range(num_experts):
        torch.testing.assert_close(
            reimported_2d[f"{art_prefix}.{e}.up_proj.lora_B.weight"], up_b_e[e]
        )
        torch.testing.assert_close(
            reimported_2d[f"{art_prefix}.{e}.down_proj.lora_A.weight"], down_a_e[e]
        )

    # 3. shared_outer 3D import aliases shared w1.lora_A / w2.lora_B across experts (zero E-way clone!)
    shared_3d = {
        f"{vllm_prefix}.w1.lora_A.weight": torch.randn(1, r, hidden),
        f"{vllm_prefix}.w1.lora_B.weight": torch.randn(num_experts, logical, r),
        f"{vllm_prefix}.w2.lora_A.weight": torch.randn(num_experts, r, logical),
        f"{vllm_prefix}.w2.lora_B.weight": torch.randn(1, hidden, r),
    }
    shared_cfg = {
        "base_model_name_or_path": lightning_dir,
        "r": r,
        "art_lora_layout": {"expert": "shared_outer"},
    }
    reimported_shared = NEMOTRON_H_HANDLER.from_vllm_lora_tensors(
        shared_3d, adapter_config=shared_cfg
    )
    a_ptrs = {
        reimported_shared[f"{art_prefix}.{e}.up_proj.lora_A.weight"].data_ptr()
        for e in range(num_experts)
    }
    b_ptrs = {
        reimported_shared[f"{art_prefix}.{e}.down_proj.lora_B.weight"].data_ptr()
        for e in range(num_experts)
    }
    assert len(a_ptrs) == 1
    assert len(b_ptrs) == 1


# ---------------------------------------------------------------------------
# 4. R3 Route Replay: dual compacted + full-layer & CPU uint16 safety
# ---------------------------------------------------------------------------


def _fake_router(
    *,
    topk: int,
    num_experts: int,
    pattern: str,
    sequence_parallel: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        topk=topk,
        config=SimpleNamespace(
            num_moe_experts=num_experts,
            hybrid_layer_pattern=pattern,
            num_layers=len(pattern),
            sequence_parallel=sequence_parallel,
        ),
    )


def test_uint16_cpu_route_duplicate_and_equality_checks() -> None:
    # Super-VL shape: [S, 40, 22] uint16 with expert IDs up to 511
    s, moe_layers, topk = 16, 40, 22
    base = (
        torch.arange(topk, dtype=torch.int64)
        .view(1, 1, topk)
        .expand(s, moe_layers, topk)
        .clone()
    )
    # Push expert IDs above uint8 range (256..511)
    base = (base * 23) % 512
    sorted_u16 = base.sort(dim=-1).values.to(dtype=torch.uint16)
    unsorted_u16 = base.flip(-1).to(dtype=torch.uint16)

    assert _has_duplicate_routes(sorted_u16) is False
    assert _has_duplicate_routes(unsorted_u16) is False
    assert _routes_equal(sorted_u16, sorted_u16.clone()) is True
    assert _routes_equal(sorted_u16, unsorted_u16) is False

    # Inject duplicate in last token / last layer
    dup_u16 = unsorted_u16.clone()
    dup_u16[-1, -1, 7] = dup_u16[-1, -1, 3]
    assert _has_duplicate_routes(dup_u16) is True

    # topk == 2 CPU uint16
    pair_ok = torch.tensor([[[300, 450]]], dtype=torch.uint16)
    pair_dup = torch.tensor([[[450, 450]]], dtype=torch.uint16)
    assert _has_duplicate_routes(pair_ok) is False
    assert _has_duplicate_routes(pair_dup) is True


@pytest.mark.parametrize(
    ("pattern", "num_experts", "topk", "dtype"),
    [
        (LIGHTNING_PATTERN, 128, 6, torch.uint8),
        (SUPER_VL_PATTERN, 512, 22, torch.uint16),
    ],
)
def test_validate_and_prepare_routes_both_compacted_and_full_layer(
    pattern: str,
    num_experts: int,
    topk: int,
    dtype: torch.dtype,
    monkeypatch,
) -> None:
    total_layers = len(pattern)
    moe_indices = [i for i, ch in enumerate(pattern) if ch == "E"]
    num_moe = len(moe_indices)
    assert (total_layers, num_moe) in {(52, 23), (88, 40)}

    # Test with PP-like subset (only second half of MoE routers bound on this rank)
    # as well as full router set!
    full_bindings = [
        (_fake_router(topk=topk, num_experts=num_experts, pattern=pattern), layer_idx)
        for layer_idx in moe_indices
    ]
    pp_subset_bindings = full_bindings[num_moe // 2 :]

    seq_len = 8
    # Build distinct valid routes per MoE layer so wrong indexing fails immediately!
    compact_routes = torch.empty((seq_len, num_moe, topk), dtype=dtype)
    for t in range(seq_len):
        for m in range(num_moe):
            ids = [(t * 17 + m * 11 + k * 7) % num_experts for k in range(topk)]
            assert len(set(ids)) == topk
            compact_routes[t, m] = torch.tensor(ids, dtype=dtype)

    full_routes = torch.zeros((seq_len, total_layers, topk), dtype=dtype)
    for compact_idx, global_idx in enumerate(moe_indices):
        full_routes[:, global_idx] = compact_routes[:, compact_idx]

    for bindings in (full_bindings, pp_subset_bindings):
        v_compact = validate_routes(
            compact_routes,
            seq_len,
            total_layers,
            bindings,
            reference_prefix=(compact_routes.clone(), 4),
        )
        v_full = validate_routes(
            full_routes,
            seq_len,
            total_layers,
            bindings,
            reference_prefix=(full_routes.clone(), 4),
        )
        assert v_compact.dtype == dtype
        assert v_full.dtype == dtype
        assert v_compact.shape == (seq_len, num_moe, topk)
        assert v_full.shape == (seq_len, total_layers, topk)

        # Stub out routing_replay + trace helpers to run prepare_routes without megatron installed
        rr_mod = ModuleType("art.megatron.routing_replay")

        class _FakeCtrl:
            @staticmethod
            def _token_uids_for_router_binding(uids, sequence_parallel=False):
                del sequence_parallel
                return uids.reshape(-1)

        setattr(rr_mod, "MoeRoutingReplayController", _FakeCtrl)
        trace_mod = ModuleType("art.megatron.training.trace")
        setattr(
            trace_mod,
            "_routing_replay_token_uid_sets",
            lambda uids, attention_state=None: {"attention": uids},
        )
        monkeypatch.setitem(sys.modules, "art.megatron.routing_replay", rr_mod)
        monkeypatch.setitem(sys.modules, "art.megatron.training.trace", trace_mod)

        packed = SimpleNamespace(
            segments=[SimpleNamespace(sequence_indices=[0], start=0, end=seq_len)],
            tokens=torch.arange(seq_len),
        )
        prepared = SimpleNamespace(
            token_uids=torch.arange(seq_len).unsqueeze(0),
            attention_state=None,
        )
        ctx_compact = prepare_routes(
            [SimpleNamespace(routed_experts=v_compact)],
            packed,
            prepared,
            bindings,
            torch.device("cpu"),
            total_layers=total_layers,
        )
        ctx_full = prepare_routes(
            [SimpleNamespace(routed_experts=v_full)],
            packed,
            prepared,
            bindings,
            torch.device("cpu"),
            total_layers=total_layers,
        )
        assert ctx_compact is not None and ctx_full is not None
        for router, _layer in bindings:
            assert torch.equal(
                ctx_compact.targets[id(router)]["attention"],
                ctx_full.targets[id(router)]["attention"],
            )
            assert ctx_compact.targets[id(router)]["attention"].dtype == torch.int64

    # Invalid layer count rejected
    with pytest.raises(ValueError, match="routed_experts must have shape"):
        validate_routes(
            torch.zeros((seq_len, 17, topk), dtype=dtype),
            seq_len,
            total_layers,
            full_bindings,
        )

    # Out-of-range expert ID rejected
    if num_experts < torch.iinfo(dtype).max:
        oob = compact_routes.clone()
        oob[0, 0, 0] = num_experts
        with pytest.raises(ValueError, match="expert count/top-k"):
            validate_routes(oob, seq_len, total_layers, full_bindings)

    # Duplicate expert ID rejected
    dup = compact_routes.clone()
    dup[0, 0, 1] = dup[0, 0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        validate_routes(dup, seq_len, total_layers, full_bindings)


# ---------------------------------------------------------------------------
# 5. NemotronOmniVisionSidecar: preprocessing, safetensors load, dedup, scatter
# ---------------------------------------------------------------------------


def test_nemotron_omni_vision_sidecar_registered_and_preprocessing() -> None:
    assert "nemotron_h_omni" in registered_vision_sidecar_model_types()
    assert get_vision_sidecar_factory("nemotron_h_omni") is not None
    assert NemotronOmniVisionSidecar.uses_mrope is False
    assert NEMOTRON_OMNI_IMAGE_TOKEN_ID == 18

    proc = NemotronOmniImagePreprocessor()
    # Check small image upscaled to >= 1024 patches, even dims
    wp, hp = proc.compute_target_patches(128, 128)
    assert wp % 2 == 0 and hp % 2 == 0
    assert wp * hp >= 1024
    # Check huge image downscaled to <= 13312 patches, even dims
    wp_big, hp_big = proc.compute_target_patches(4096, 3072)
    assert wp_big % 2 == 0 and hp_big % 2 == 0
    assert 1024 <= wp_big * hp_big <= 13312
    # Check aspect ratio preserved for landscape 1600x800
    wp_land, hp_land = proc.compute_target_patches(1600, 800)
    assert wp_land > hp_land
    assert wp_land % 2 == 0 and hp_land % 2 == 0


def test_nemotron_omni_vision_sidecar_load_encode_and_dedup(tmp_path: Path) -> None:
    # Build a compact synthetic Super-VL safetensors checkpoint (2 RADIO blocks)
    # including extra ignored keys (`video_embedder`, `input_conditioner`,
    # `summary_idxs`, `language_model.*`) to verify selective direct loading!
    vit_h, heads, num_layers = 32, 4, 2
    patch_size = 16
    max_img_size = 128  # 8x8 max CPE grid
    proj_h, llm_h = 64, 48
    tower = NemotronOmniVisionTower(
        patch_size=patch_size,
        vit_hidden_size=vit_h,
        num_hidden_layers=num_layers,
        num_attention_heads=heads,
        mlp_ratio=2.0,
        qkv_bias=True,
        layer_norm_eps=1e-6,
        max_img_size=max_img_size,
        num_cls_tokens=3,
        num_registers=7,
        downsample_ratio=0.5,
        ps_version="v2",
        projector_hidden_size=proj_h,
        llm_hidden_size=llm_h,
        use_vision_final_layernorm=True,
    ).to(dtype=torch.bfloat16)

    # Populate deterministic non-trivial weights
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in tower.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.bfloat16) * 0.05)

    # Serialize in exact HF Super-VL safetensors key layout
    hf_tensors: dict[str, torch.Tensor] = {
        "vision_model.radio_model.model.patch_generator.embedder.weight": tower.patch_embeddings.embedder.weight.clone(),
        "vision_model.radio_model.model.patch_generator.pos_embed": tower.patch_embeddings.pos_embed.clone(),
        "vision_model.radio_model.model.patch_generator.cls_token.token": tower.patch_embeddings.cls_register_token.clone(),
        "vision_model.radio_model.model.patch_generator.video_embedder.weight": torch.zeros(
            vit_h, 2 * 3 * patch_size * patch_size, dtype=torch.bfloat16
        ),
        "vision_model.radio_model.input_conditioner.norm_mean": torch.zeros(3, 1, 1),
        "vision_model.radio_model.summary_idxs": torch.tensor([0, 1], dtype=torch.long),
        "vision_projector.vision_final_layernorm.weight": cast(
            torch.nn.LayerNorm, tower.vision_final_layernorm
        ).weight.clone(),
        "vision_projector.vision_final_layernorm.bias": cast(
            torch.nn.LayerNorm, tower.vision_final_layernorm
        ).bias.clone(),
        "mlp1.0.weight": tower.mlp1.norm.weight.clone(),
        "mlp1.1.weight": tower.mlp1.linear1.weight.clone(),
        "mlp1.3.weight": tower.mlp1.linear2.weight.clone(),
        # Unrelated LLM weight must be ignored
        "language_model.lm_head.weight": torch.zeros(16, llm_h, dtype=torch.bfloat16),
    }
    for i, raw_blk in enumerate(tower.blocks):
        blk: Any = raw_blk
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.norm1.weight"] = (
            blk.norm1.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.norm1.bias"] = (
            blk.norm1.bias.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.attn.qkv.weight"] = (
            blk.qkv.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.attn.qkv.bias"] = (
            blk.qkv.bias.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.attn.proj.weight"] = (
            blk.proj.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.attn.proj.bias"] = (
            blk.proj.bias.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.norm2.weight"] = (
            blk.norm2.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.norm2.bias"] = (
            blk.norm2.bias.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.mlp.fc1.weight"] = (
            blk.fc1.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.mlp.fc1.bias"] = (
            blk.fc1.bias.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.mlp.fc2.weight"] = (
            blk.fc2.weight.clone()
        )
        hf_tensors[f"vision_model.radio_model.model.blocks.{i}.mlp.fc2.bias"] = (
            blk.fc2.bias.clone()
        )

    ckpt_dir = tmp_path / "super_vl_vision"
    ckpt_dir.mkdir()
    save_file(hf_tensors, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": patch_size,
                "downsample_ratio": 0.5,
                "min_num_patches": 16,
                "max_num_patches": 64,
                "max_model_len": 16384,
                "norm_mean": [0.48145466, 0.4578275, 0.40821073],
                "norm_std": [0.26862954, 0.26130258, 0.27577711],
            }
        ),
        encoding="utf-8",
    )

    hf_config = SimpleNamespace(
        model_type="nemotron_h_omni",
        downsample_ratio=0.5,
        ps_version="v2",
        img_context_token_id=18,
        vit_hidden_size=vit_h,
        projector_hidden_size=proj_h,
        patch_size=patch_size,
        llm_config=SimpleNamespace(hidden_size=llm_h, num_nextn_predict_layers=1),
        vision_config=SimpleNamespace(
            hidden_size=vit_h,
            num_hidden_layers=num_layers,
            num_attention_heads=heads,
            mlp_ratio=2.0,
            qkv_bias=True,
            layer_norm_eps=1e-6,
            layerscale_value=1.0,
            num_channels=3,
            max_img_size=max_img_size,
            num_cls_tokens=3,
            num_registers=7,
            patch_size=patch_size,
            min_num_patches=16,
            max_num_patches=64,
        ),
    )

    sidecar = load_vision_sidecar(
        str(ckpt_dir),
        hf_config=hf_config,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert isinstance(sidecar, NemotronOmniVisionSidecar)
    assert sidecar.uses_mrope is False
    assert sidecar.image_token_id == 18
    assert sidecar.spatial_merge_size == 2
    assert not sidecar.vision_model.training
    assert all(not p.requires_grad for p in sidecar.vision_model.parameters())
    assert all(p.dtype == torch.float32 for p in sidecar.vision_model.parameters())

    # Two different resolutions + one duplicate by sha256
    png_a = _make_png_bytes(64, 64, seed=1)
    png_b = _make_png_bytes(96, 64, seed=2)
    sha_a = hashlib.sha256(png_a).hexdigest()
    sha_b = hashlib.sha256(png_b).hexdigest()

    _, thw_a = sidecar.image_processor.preprocess_pil(Image.open(io.BytesIO(png_a)))
    _, thw_b = sidecar.image_processor.preprocess_pil(Image.open(io.BytesIO(png_b)))
    tok_a = (thw_a[1] * thw_a[2]) // 4
    tok_b = (thw_b[1] * thw_b[2]) // 4

    img_a1 = ImageInput(png_a, sha_a, tok_a, offset=2, grid_thw=thw_a)
    img_a2 = ImageInput(png_a, sha_a, tok_a, offset=10, grid_thw=thw_a)
    img_b1 = ImageInput(png_b, sha_b, tok_b, offset=2, grid_thw=thw_b)

    embeds = sidecar.encode_images(
        [img_a1, img_b1, img_a2],
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    assert set(embeds) == {sha_a, sha_b}
    assert embeds[sha_a].shape == (tok_a, llm_h)
    assert embeds[sha_b].shape == (tok_b, llm_h)
    assert embeds[sha_a].dtype == torch.bfloat16
    assert not embeds[sha_a].requires_grad

    # Verify prefix-tree image-aware token encoding with <image>=18
    row_a = torch.tensor([1, 2, *([18] * tok_a), 3], dtype=torch.long)
    row_b = torch.tensor([1, 2, *([18] * tok_a), 3], dtype=torch.long)
    enc_same_1, enc_same_2 = encode_image_aware_token_rows(
        [row_a, row_b], [[img_a1], [img_a1]]
    )
    assert torch.equal(enc_same_1, enc_same_2)
    assert (enc_same_1[2 : 2 + tok_a] < 0).all()

    img_a_other = ImageInput(png_a, "f" * 64, tok_a, offset=2, grid_thw=thw_a)
    enc_diff_1, enc_diff_2 = encode_image_aware_token_rows(
        [row_a, row_b], [[img_a1], [img_a_other]]
    )
    assert not torch.equal(enc_diff_1[2 : 2 + tok_a], enc_diff_2[2 : 2 + tok_a])


# ---------------------------------------------------------------------------
# 6. ReplicatedLinearLoRA (LatentMoE) & lm_head LoRA selective_lm_head guard
# ---------------------------------------------------------------------------


def test_replicated_linear_lora_forward_backward_and_export(monkeypatch) -> None:
    pytest.importorskip("megatron.core")
    from art.megatron import lora as lm
    from art.megatron.weights import adapter_export

    monkeypatch.setattr(lm, "_get_shard_world_size", lambda domain: 2)
    monkeypatch.setattr(lm.LoRA, "_broadcast_if_replicated", lambda self, tensor: None)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lm.ps, "get_data_parallel_rank", lambda **_: 0)

    class _FakeBase(torch.nn.Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(out_f, in_f) * 0.1)
            self.weight.requires_grad_(False)
            self.dw_called = False

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return x @ self.weight.T, None

        def backward_dw(self) -> None:
            self.dw_called = True

    base = _FakeBase(16, 8)
    wrapper = lm.ReplicatedLinearLoRA(
        adapter_model_prefix="base_model.model.backbone.layers.1.mixer.fc1_latent_proj",
        linear=base,
        inner_attr="fc1_latent_proj",
        rank=4,
        alpha=8,
        sequence_parallel=True,
    )
    with torch.no_grad():
        wrapper.lora.B_T.copy_(torch.randn_like(wrapper.lora.B_T) * 0.1)

    assert getattr(wrapper.lora.A_T, "grad_sync_op") == lm.GRAD_SYNC_OP_SUM
    assert getattr(wrapper.lora.B_T, "grad_sync_op") == lm.GRAD_SYNC_OP_SUM

    x = torch.randn(3, 16, requires_grad=True)
    out, bias = wrapper(x)
    assert bias is None
    expected = x @ base.weight.T + (x @ wrapper.lora.A_T) @ wrapper.lora.B_T * 2.0
    torch.testing.assert_close(out, expected)

    out.sum().backward()
    assert (
        wrapper.lora.A_T.grad is not None
        and wrapper.lora.A_T.grad.abs().sum().item() > 0
    )
    assert (
        wrapper.lora.B_T.grad is not None
        and wrapper.lora.B_T.grad.abs().sum().item() > 0
    )
    assert base.weight.grad is None

    wrapper.backward_dw()
    assert base.dw_called is True

    # Export check
    fake_mlp = SimpleNamespace(fc1_latent_proj=wrapper, fc2_latent_proj=None)
    adapter_weights_by_base: dict[str, list[Any]] = {}
    adapter_export.add_latent_moe_adapter_weights(
        adapter_weights_by_base,
        layer_prefix="decoder.layers.1",
        mlp=fake_mlp,
    )
    key = "decoder.layers.1.mlp.fc1_latent_proj.weight"
    assert key in adapter_weights_by_base
    entry = adapter_weights_by_base[key][0]
    assert entry.linear_in_weight.weight.shape == (4, 16)
    assert entry.linear_out_weight.weight.shape == (8, 4)


def test_nemotron_lm_head_lora_selective_lm_head_guard(monkeypatch) -> None:
    pytest.importorskip("megatron.core")
    import megatron.core.tensor_parallel.mappings as tp_mappings
    import megatron.core.utils as mcore_utils

    from art.megatron import lora as lm
    from art.megatron.model_support.handlers.nemotron_h import (
        apply_nemotron_lm_head_lora,
    )

    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lm.ps, "get_data_parallel_rank", lambda **_: 0)
    monkeypatch.setattr(mcore_utils, "get_pg_size", lambda group=None: 2)

    calls: list[str] = []
    monkeypatch.setattr(
        tp_mappings,
        "gather_from_sequence_parallel_region",
        lambda x, group=None: (calls.append("gather_sp"), x)[1],
    )
    monkeypatch.setattr(
        tp_mappings,
        "copy_to_tensor_model_parallel_region",
        lambda x, group=None: (calls.append("copy_tp"), x)[1],
    )

    class _FakeOutputLayer(torch.nn.Module):
        def __init__(self, hidden: int, vocab_shard: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(vocab_shard, hidden) * 0.05)
            self.weight.requires_grad_(False)
            self.sequence_parallel = True
            self.disable_grad_reduce = False
            self.tp_group = object()

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return x @ self.weight.T, None

    model = torch.nn.Module()
    model.output_layer = _FakeOutputLayer(hidden=16, vocab_shard=32)  # type: ignore[assignment]

    apply_nemotron_lm_head_lora([model], rank=4, alpha=8)
    lora: Any = model.output_layer.lm_head_lora
    with torch.no_grad():
        lora.B_T.copy_(torch.randn_like(lora.B_T) * 0.1)

    x = torch.randn(5, 1, 16)
    # 1. Normal SP forward -> gather_sp
    calls.clear()
    out_sp, _ = model.output_layer(x)
    assert calls == ["gather_sp"]
    assert out_sp.shape == (5, 1, 32)

    # 2. selective_lm_head active (sequence_parallel=False, disable_grad_reduce=True) -> NO collective!
    calls.clear()
    model.output_layer.sequence_parallel = False
    model.output_layer.disable_grad_reduce = True
    out_sel, _ = model.output_layer(x)
    assert calls == []
    assert out_sel.shape == (5, 1, 32)

    # 3. Non-SP normal forward (disable_grad_reduce=False) -> copy_tp
    calls.clear()
    model.output_layer.disable_grad_reduce = False
    out_tp, _ = model.output_layer(x)
    assert calls == ["copy_tp"]
    assert out_tp.shape == (5, 1, 32)


def test_nemotron_super_vl_bridge_handles_readonly_mtp_property() -> None:
    """Regression test: transformers>=5.26 makes mtp_hybrid_override_pattern a read-only property."""
    pytest.importorskip("megatron.bridge")
    from art.megatron.model_support.handlers.nemotron_h import (
        ensure_nemotron_super_vl_text_only_bridge_registered,
    )

    bridge_cls = ensure_nemotron_super_vl_text_only_bridge_registered()
    assert bridge_cls is not None
    # Early-return cached path must return the exact same bridge class.
    assert ensure_nemotron_super_vl_text_only_bridge_registered() is bridge_cls
    bridge = bridge_cls()

    class _ReadOnlyMtpConfig:
        def __init__(self) -> None:
            self.num_nextn_predict_layers = 2
            self.mtp_layers_block_type = ["M", "E"]
            self.dtype = "bfloat16"

        @property
        def mtp_hybrid_override_pattern(self) -> str:
            return "".join(self.mtp_layers_block_type)

    hf_cfg = SimpleNamespace(llm_config=_ReadOnlyMtpConfig(), dtype="bfloat16")
    extracted = bridge._llm_config(hf_cfg)
    assert extracted.num_nextn_predict_layers == 0
    assert extracted.mtp_layers_block_type == []
    assert extracted.mtp_hybrid_override_pattern == ""


def test_nemotron_lora_layout_stamped_across_all_lora_modules(monkeypatch) -> None:
    """Regression test: apply_lora_adapters stamps lora_layout on every LoRA module."""
    pytest.importorskip("megatron.bridge")
    from art.megatron import lora as lm
    from art.megatron.lora import LoRA, LoraLayout, ReplicatedLinearLoRA
    from art.megatron.model_support.handlers.nemotron_h import NEMOTRON_H_HANDLER

    monkeypatch.setattr(lm, "_get_shard_world_size", lambda domain: 1)
    monkeypatch.setattr(lm.LoRA, "_broadcast_if_replicated", lambda self, tensor: None)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(lm.ps, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lm.ps, "get_data_parallel_rank", lambda **_: 0)

    class _FakeWrapped(torch.nn.Module):
        def __init__(self, prefix: str) -> None:
            super().__init__()
            self.lora = LoRA(
                adapter_model_prefix=prefix,
                in_features=8,
                out_features=8,
                rank=4,
                alpha=8,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )

    class _FakeBase(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8) * 0.05)
            self.weight.requires_grad_(False)

    fake_model = torch.nn.Module()
    fake_model.in_proj = _FakeWrapped(  # type: ignore[assignment]
        "base_model.model.backbone.layers.0.mixer.in_proj"
    )
    fake_model.fc1_latent_proj = ReplicatedLinearLoRA(  # type: ignore[assignment]
        "base_model.model.backbone.layers.1.mixer.fc1_latent_proj",
        _FakeBase(),
        inner_attr="fc1_latent_proj",
        rank=4,
        alpha=8,
    )

    provider = cast(
        Any,
        SimpleNamespace(
            _art_model_support_handler=NEMOTRON_H_HANDLER,
            _art_model_support_spec=NEMOTRON_35_SUPER_VL_SPEC,
            sequence_parallel=False,
            mamba_num_heads=4,
            mamba_head_dim=8,
            mamba_num_groups=2,
            mamba_state_dim=4,
        ),
    )
    layout = LoraLayout(expert="shared_outer")
    lm.apply_lora_adapters([fake_model], provider, lora_layout=layout)
    lora_modules = [m for m in fake_model.modules() if isinstance(m, LoRA)]
    assert len(lora_modules) == 2
    assert all(m.lora_layout == layout for m in lora_modules)
