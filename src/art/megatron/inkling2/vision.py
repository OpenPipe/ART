"""Frozen BF16 HF ``Inkling2VisionModel`` sidecar with alpha-preserving RGBA preprocessing."""

from __future__ import annotations

import io
from typing import Any

import torch

from art.megatron.inkling2.spec import (
    INKLING2_IMAGE_PAD_ID,
    INKLING2_VISION_START_TOKEN_ID,
)
from art.megatron.vision import (
    _FrozenGridVisionSidecar,
    _load_and_freeze_vision_model,
    _resolve_config_token_id,
)


def _decode_preserving_alpha_image(image_bytes: bytes) -> Any:
    """Decode image bytes to RGB or RGBA so Inkling 2 composites alpha identically to HF/vLLM."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        mode = "RGBA" if getattr(opened, "has_transparency_data", False) else "RGB"
        return opened.convert(mode)


def _remap_inkling2_visual_state_dict(
    raw_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Normalize raw ``model.visual.*`` checkpoint keys to HF ``Inkling2VisionModel`` keys."""
    remapped: dict[str, torch.Tensor] = {}
    for key, tensor in raw_state_dict.items():
        new_key = key
        if new_key == "backbone.embeddings.position_embedding":
            new_key = "embeddings.position_embedding.weight"
        elif new_key.startswith("backbone.embeddings."):
            new_key = "embeddings." + new_key[len("backbone.embeddings.") :]
        elif new_key.startswith("backbone.ln_pre."):
            new_key = "pre_layernorm." + new_key[len("backbone.ln_pre.") :]
        elif new_key.startswith("backbone.layers."):
            new_key = "layers." + new_key[len("backbone.layers.") :]
            new_key = (
                new_key.replace(".ln_1.", ".layernorm_before.")
                .replace(".ln_2.", ".layernorm_after.")
                .replace(".mlp.c_fc.", ".mlp.fc1.")
                .replace(".mlp.c_proj.", ".mlp.fc2.")
            )
            if new_key.endswith(".ls_1.gamma"):
                new_key = new_key[: -len(".ls_1.gamma")] + ".lambda_1"
            elif new_key.endswith(".ls_2.gamma"):
                new_key = new_key[: -len(".ls_2.gamma")] + ".lambda_2"
        elif new_key.startswith("proj_in."):
            new_key = "merger.linear_1." + new_key[len("proj_in.") :]
        elif new_key.startswith("proj_out."):
            new_key = "merger.linear_2." + new_key[len("proj_out.") :]
        remapped[new_key] = tensor
    return remapped


def _load_inkling2_image_processor(model_name_or_path: str) -> Any:
    try:
        from transformers.models.inkling2.image_processing_inkling2 import (
            Inkling2ImageProcessor,
        )
    except ImportError as exc:
        raise NotImplementedError(
            "Inkling2VisionSidecar requires transformers with Inkling2ImageProcessor"
        ) from exc
    try:
        return Inkling2ImageProcessor.from_pretrained(model_name_or_path)
    except (OSError, ValueError):
        return Inkling2ImageProcessor()


def _coerce_inkling2_vision_config(vision_config: Any, vision_cfg_cls: Any) -> Any:
    if vision_cfg_cls is None or isinstance(vision_config, vision_cfg_cls):
        return vision_config
    if isinstance(vision_config, dict):
        return vision_cfg_cls(**vision_config)
    raw_dict = (
        vision_config.to_dict()
        if hasattr(vision_config, "to_dict")
        else vars(vision_config)
    )
    return vision_cfg_cls(
        **{
            k: v
            for k, v in raw_dict.items()
            if not str(k).startswith("_") and k != "transformers_version"
        }
    )


class Inkling2VisionSidecar(_FrozenGridVisionSidecar):
    """Frozen BF16 HF ``Inkling2VisionModel`` sidecar for Inkling 2 (``inkling2`` / ``inkling2_loop``)."""

    uses_mrope = False
    _decode_image = staticmethod(_decode_preserving_alpha_image)
    _grid_thw_kwarg = "image_grid_thw"
    _grid_thw_is_post_merge = True

    def __init__(
        self,
        *,
        model_type: str,
        vision_model: torch.nn.Module,
        image_processor: Any,
        spatial_merge_size: int = 2,
        image_token_id: int | None = INKLING2_IMAGE_PAD_ID,
        vision_start_token_id: int | None = INKLING2_VISION_START_TOKEN_ID,
        vision_end_token_id: int | None = None,
    ) -> None:
        super().__init__(
            model_type=model_type,
            vision_model=vision_model,
            image_processor=image_processor,
            spatial_merge_size=spatial_merge_size,
            image_token_id=image_token_id,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
        )

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Inkling2VisionSidecar:
        import transformers

        vision_cls = getattr(transformers, "Inkling2VisionModel", None)
        vision_cfg_cls = getattr(transformers, "Inkling2VisionConfig", None)
        if vision_cls is None:
            raise NotImplementedError(
                "Inkling2VisionSidecar requires transformers with Inkling2VisionModel."
            )
        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                f"HF config for {model_name_or_path!r} does not define vision_config"
            )
        vision_config = _coerce_inkling2_vision_config(vision_config, vision_cfg_cls)
        vision_model = _load_and_freeze_vision_model(
            vision_cls,
            vision_config,
            model_name_or_path,
            key_prefixes=(
                "model.visual.",
                "model.vision_tower.",
                "vision_tower.",
                "visual.",
            ),
            device=torch.device(device),
            dtype=dtype,
            remap_state_dict=_remap_inkling2_visual_state_dict,
        )
        image_processor = _load_inkling2_image_processor(model_name_or_path)
        return cls(
            model_type=str(getattr(hf_config, "model_type", "inkling2")),
            vision_model=vision_model,
            image_processor=image_processor,
            spatial_merge_size=int(
                getattr(
                    vision_config,
                    "spatial_merge_size",
                    getattr(vision_config, "adapter_merge_size", 2),
                )
            ),
            image_token_id=_resolve_config_token_id(hf_config, "image_token_id")
            or INKLING2_IMAGE_PAD_ID,
            vision_start_token_id=_resolve_config_token_id(
                hf_config, "vision_start_token_id", "image_start_token_id"
            )
            or INKLING2_VISION_START_TOKEN_ID,
            vision_end_token_id=_resolve_config_token_id(
                hf_config, "vision_end_token_id", "image_end_token_id"
            ),
        )


__all__ = [
    "Inkling2VisionSidecar",
    "_decode_preserving_alpha_image",
    "_load_inkling2_image_processor",
    "_remap_inkling2_visual_state_dict",
]
