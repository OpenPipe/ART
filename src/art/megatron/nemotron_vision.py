"""Frozen BF16 C-RADIO vision sidecar for `Nemotron-3.5-Super-VL-120B-A12B`.

Self-contained PyTorch implementation of NVIDIA's C-RADIO ViT-Huge vision tower,
``vision_final_layernorm``, ``pixel_shuffle(0.5, ps_version="v2")``, and ``mlp1``
projector, paired with exact ``NemotronH_Omni_Reasoning_V3ImageProcessor``
dynamic-resolution resizing (antialiased bicubic interpolation + CLIP
normalization).

Loading directly from checkpoint safetensors avoids instantiating the 230 GiB
language model and avoids ``transformers >= 5.18`` remote-code vs native
conversion-mapping collisions.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from art.megatron.vision import (
    _DEFAULT_MAX_CHUNK_IMAGES,
    _DEFAULT_MAX_CHUNK_PATCHES,
    ImageInput,
    VisionSidecar,
    _chunk_unique_images,
    _decode_rgb_image,
    _deduplicate_image_inputs,
    _ieee_fp32_compute,
    _resolve_config_token_id,
    _resolve_hf_file,
)

NEMOTRON_OMNI_IMAGE_TOKEN_ID = 18
_DEFAULT_NORM_MEAN = (0.48145466, 0.4578275, 0.40821073)
_DEFAULT_NORM_STD = (0.26862954, 0.26130258, 0.27577711)

_VISION_SAFETENSORS_PREFIXES = (
    "vision_model.radio_model.model.patch_generator.",
    "vision_model.radio_model.model.blocks.",
    "vision_projector.vision_final_layernorm.",
    "mlp1.",
)
_VISION_IGNORED_SUBSTRINGS = (
    "video_embedder",
    "input_conditioner",
    "summary_idxs",
)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class NemotronOmniImagePreprocessor:
    """Exact ``NemotronH_Omni_Reasoning_V3ImageProcessor`` image path."""

    def __init__(
        self,
        *,
        norm_mean: Sequence[float] = _DEFAULT_NORM_MEAN,
        norm_std: Sequence[float] = _DEFAULT_NORM_STD,
        patch_size: int = 16,
        downsample_ratio: float = 0.5,
        min_num_patches: int = 1024,
        max_num_patches: int = 13312,
        max_model_len: int = 16384,
    ) -> None:
        self.norm_mean = tuple(float(v) for v in norm_mean)
        self.norm_std = tuple(float(v) for v in norm_std)
        self.patch_size = int(patch_size)
        self.downsample_ratio = float(downsample_ratio)
        self.downsample_factor = int(round(1.0 / self.downsample_ratio))
        self.min_num_patches = int(min_num_patches)
        self.max_num_patches = int(max_num_patches)
        self.max_model_len = int(max_model_len)
        self._norm_mean_tensor = torch.tensor(self.norm_mean, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        self._norm_std_tensor = torch.tensor(self.norm_std, dtype=torch.float32).view(
            1, 3, 1, 1
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any | None = None,
    ) -> NemotronOmniImagePreprocessor:
        raw: dict[str, Any] = {}
        preproc_path = _resolve_hf_file(model_name_or_path, "preprocessor_config.json")
        if preproc_path is not None:
            raw = json.loads(preproc_path.read_text(encoding="utf-8"))
        vision_cfg = _cfg_get(hf_config, "vision_config")
        return cls(
            norm_mean=raw.get(
                "norm_mean",
                _cfg_get(
                    hf_config,
                    "norm_mean",
                    _cfg_get(vision_cfg, "norm_mean", _DEFAULT_NORM_MEAN),
                ),
            ),
            norm_std=raw.get(
                "norm_std",
                _cfg_get(
                    hf_config,
                    "norm_std",
                    _cfg_get(vision_cfg, "norm_std", _DEFAULT_NORM_STD),
                ),
            ),
            patch_size=int(
                raw.get(
                    "patch_size",
                    _cfg_get(
                        hf_config,
                        "patch_size",
                        _cfg_get(vision_cfg, "patch_size", 16),
                    ),
                )
            ),
            downsample_ratio=float(
                raw.get(
                    "downsample_ratio",
                    _cfg_get(hf_config, "downsample_ratio", 0.5),
                )
            ),
            min_num_patches=int(
                raw.get(
                    "min_num_patches",
                    _cfg_get(vision_cfg, "min_num_patches", 1024),
                )
            ),
            max_num_patches=int(
                raw.get(
                    "max_num_patches",
                    _cfg_get(vision_cfg, "max_num_patches", 13312),
                )
            ),
            max_model_len=int(raw.get("max_model_len", 16384)),
        )

    def compute_target_patches(
        self,
        orig_w: int,
        orig_h: int,
        *,
        num_images: int = 1,
    ) -> tuple[int, int]:
        """Return ``(w_patches, h_patches)`` matching HF ``_compute_target_patches``."""
        num_tokens_available = self.max_model_len - 4
        budget = num_tokens_available * (self.downsample_factor**2)
        budget = max(budget, self.min_num_patches * max(1, int(num_images)))
        max_budget = (
            self.max_num_patches
            if (self.max_num_patches and self.max_num_patches > 0)
            else float("inf")
        )
        tokens_available = int(max(min(budget, max_budget), self.min_num_patches))

        closest_patch_h = round(orig_h / self.patch_size + 0.5)
        closest_patch_w = round(orig_w / self.patch_size + 0.5)
        patches = closest_patch_h * closest_patch_w

        factor = min(math.sqrt(tokens_available / patches), 1.0)
        target_h = math.floor(factor * closest_patch_h)
        target_w = math.floor(factor * closest_patch_w)

        if (
            tokens_available > self.min_num_patches
            and target_h * target_w < self.min_num_patches
        ):
            up = math.sqrt(self.min_num_patches / (target_h * target_w))
            target_h = math.ceil(up * target_h)
            target_w = math.ceil(up * target_w)

        divisor = self.downsample_factor
        rem_h = target_h % divisor
        if rem_h:
            inc_h = divisor - rem_h
            if (target_h + inc_h) * target_w <= tokens_available:
                target_h += inc_h
            else:
                target_h = max(divisor, target_h - rem_h)
        rem_w = target_w % divisor
        if rem_w:
            inc_w = divisor - rem_w
            if target_h * (target_w + inc_w) <= tokens_available:
                target_w += inc_w
            else:
                target_w = max(divisor, target_w - rem_w)

        return target_w, target_h

    def preprocess_pil(
        self,
        pil_image: Any,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Resize (antialiased bicubic) + CLIP-normalize one RGB PIL image."""
        if getattr(pil_image, "mode", None) != "RGB":
            pil_image = pil_image.convert("RGB")
        wp, hp = self.compute_target_patches(pil_image.width, pil_image.height)
        target_w = wp * self.patch_size
        target_h = hp * self.patch_size
        arr = np.asarray(pil_image, dtype=np.uint8)
        if not arr.flags.writeable:
            arr = arr.copy()
        tensor = (
            torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
        )
        if tensor.shape[-2] != target_h or tensor.shape[-1] != target_w:
            tensor = F.interpolate(
                tensor,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        tensor = (tensor / 255.0 - self._norm_mean_tensor) / self._norm_std_tensor
        return tensor.squeeze(0), (1, hp, wp)


class _RadioPatchEmbeddings(nn.Module):
    """C-RADIO Cropped Position Embedding (CPE) patch generator."""

    def __init__(
        self,
        *,
        patch_size: int,
        hidden_size: int,
        num_channels: int,
        max_img_size: int,
        num_cls_tokens: int,
        num_registers: int,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.hidden_size = int(hidden_size)
        self.max_rows = int(max_img_size) // self.patch_size
        self.max_cols = int(max_img_size) // self.patch_size
        self.num_prefix_tokens = int(num_cls_tokens) + int(num_registers)

        self.embedder = nn.Linear(
            int(num_channels) * self.patch_size * self.patch_size,
            self.hidden_size,
            bias=False,
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.max_rows * self.max_cols, self.hidden_size)
        )
        self.cls_register_token = nn.Parameter(
            torch.zeros(self.num_prefix_tokens, self.hidden_size)
        )

    def _image_to_patches(self, pixel_values: torch.Tensor) -> torch.Tensor:
        ps = self.patch_size
        batch, channels, height, width = pixel_values.shape
        rows, cols = height // ps, width // ps
        patches = pixel_values.reshape(batch, channels, rows, ps, cols, ps)
        return patches.permute(0, 2, 4, 1, 3, 5).reshape(
            batch, rows * cols, channels * ps * ps
        )

    def _interpolate_position_embedding(
        self,
        input_dims: tuple[int, int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pos = self.pos_embed.reshape(1, self.max_rows, self.max_cols, -1).permute(
            0, 3, 1, 2
        )
        max_dim = max(input_dims)
        pos = F.interpolate(
            pos.float(),
            size=(max_dim, max_dim),
            mode="bilinear",
            align_corners=False,
        ).to(dtype)
        if input_dims[0] < pos.shape[-2]:
            pos = pos[..., : input_dims[0], :]
        if input_dims[1] < pos.shape[-1]:
            pos = pos[..., :, : input_dims[1]]
        if pos.shape[-2:] != tuple(input_dims):
            pos = F.interpolate(
                pos.float(),
                size=tuple(input_dims),
                mode="bilinear",
                align_corners=False,
            ).to(dtype)
        return pos.flatten(2).permute(0, 2, 1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = self.embedder(self._image_to_patches(pixel_values))
        input_dims = (
            pixel_values.shape[-2] // self.patch_size,
            pixel_values.shape[-1] // self.patch_size,
        )
        patches = patches + self._interpolate_position_embedding(
            input_dims, patches.dtype
        )
        prefix = self.cls_register_token.unsqueeze(0).expand(patches.shape[0], -1, -1)
        return torch.cat([prefix, patches], dim=1)


class _RadioBlock(nn.Module):
    """Single C-RADIO ViT encoder block with fused QKV and SDPA."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        layer_norm_eps: float,
        layerscale_value: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_attention_heads = int(num_attention_heads)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.layerscale_value = float(layerscale_value)

        self.norm1 = nn.LayerNorm(self.hidden_size, eps=layer_norm_eps)
        self.qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=qkv_bias)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.norm2 = nn.LayerNorm(self.hidden_size, eps=layer_norm_eps)
        mlp_hidden = int(self.hidden_size * mlp_ratio)
        self.fc1 = nn.Linear(self.hidden_size, mlp_hidden, bias=True)
        self.fc2 = nn.Linear(mlp_hidden, self.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        x = self.norm1(hidden_states)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.num_attention_heads, self.head_dim).transpose(
            1, 2
        )
        k = k.view(batch, seq_len, self.num_attention_heads, self.head_dim).transpose(
            1, 2
        )
        v = v.view(batch, seq_len, self.num_attention_heads, self.head_dim).transpose(
            1, 2
        )
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        attn = attn.transpose(1, 2).reshape(batch, seq_len, self.hidden_size)
        attn = self.proj(attn)
        if self.layerscale_value != 1.0:
            attn = attn * self.layerscale_value
        hidden_states = hidden_states + attn

        mlp_out = self.fc2(F.gelu(self.fc1(self.norm2(hidden_states))))
        if self.layerscale_value != 1.0:
            mlp_out = mlp_out * self.layerscale_value
        return hidden_states + mlp_out


class _NemotronOmniRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        x_f32 = x_f32 * torch.rsqrt(variance + self.eps)
        return (self.weight.to(torch.float32) * x_f32).to(input_dtype)


class _NemotronOmniProjectorMLP(nn.Module):
    """Projector ``mlp1``: ``RMSNorm(5120, 1e-5) -> Linear -> ReLU² -> Linear``."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm = _NemotronOmniRMSNorm(in_features, eps=eps)
        self.linear1 = nn.Linear(in_features, hidden_features, bias=False)
        self.linear2 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear1(self.norm(x))
        h = F.relu(h).pow(2)
        return self.linear2(h)


class NemotronOmniVisionTower(nn.Module):
    """Frozen C-RADIO ViT + ``vision_final_layernorm`` + ``pixel_shuffle`` + ``mlp1``."""

    def __init__(
        self,
        *,
        patch_size: int = 16,
        vit_hidden_size: int = 1280,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 16,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-6,
        layerscale_value: float = 1.0,
        num_channels: int = 3,
        max_img_size: int = 2048,
        num_cls_tokens: int = 3,
        num_registers: int = 7,
        downsample_ratio: float = 0.5,
        ps_version: str = "v2",
        projector_hidden_size: int = 20480,
        llm_hidden_size: int = 4096,
        use_vision_final_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.downsample_ratio = float(downsample_ratio)
        self.ps_version = str(ps_version)
        self.num_prefix_tokens = int(num_cls_tokens) + int(num_registers)

        self.patch_embeddings = _RadioPatchEmbeddings(
            patch_size=patch_size,
            hidden_size=vit_hidden_size,
            num_channels=num_channels,
            max_img_size=max_img_size,
            num_cls_tokens=num_cls_tokens,
            num_registers=num_registers,
        )
        self.blocks = nn.ModuleList(
            [
                _RadioBlock(
                    hidden_size=vit_hidden_size,
                    num_attention_heads=num_attention_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    layer_norm_eps=layer_norm_eps,
                    layerscale_value=layerscale_value,
                )
                for _ in range(int(num_hidden_layers))
            ]
        )
        self.vision_final_layernorm = (
            nn.LayerNorm(vit_hidden_size, eps=layer_norm_eps)
            if use_vision_final_layernorm
            else None
        )
        downsample_factor = int(round(1.0 / self.downsample_ratio))
        mlp_in = int(vit_hidden_size) * (downsample_factor**2)
        self.mlp1 = _NemotronOmniProjectorMLP(
            in_features=mlp_in,
            hidden_features=int(projector_hidden_size),
            out_features=int(llm_hidden_size),
            eps=1e-5,
        )

    def _pixel_shuffle(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.downsample_ratio
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale), int(c / scale))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(
            n,
            int(h * scale),
            int(w * scale),
            int(c / (scale * scale)),
        )
        if self.ps_version != "v1":
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` -> ``(B, num_tokens, llm_hidden_size)``."""
        _, _, height, width = pixel_values.shape
        hidden = self.patch_embeddings(pixel_values)
        for block in self.blocks:
            hidden = block(hidden)
        features = hidden[:, self.num_prefix_tokens :]
        if self.vision_final_layernorm is not None:
            features = self.vision_final_layernorm(features)
        h_patches = height // self.patch_size
        w_patches = width // self.patch_size
        features = features.reshape(features.shape[0], h_patches, w_patches, -1)
        features = self._pixel_shuffle(features)
        features = features.reshape(features.shape[0], -1, features.shape[-1])
        return self.mlp1(features)


def _remap_nemotron_vision_key(full_key: str) -> str | None:
    if any(ignored in full_key for ignored in _VISION_IGNORED_SUBSTRINGS):
        return None
    if full_key == "vision_model.radio_model.model.patch_generator.embedder.weight":
        return "patch_embeddings.embedder.weight"
    if full_key == "vision_model.radio_model.model.patch_generator.pos_embed":
        return "patch_embeddings.pos_embed"
    if full_key == "vision_model.radio_model.model.patch_generator.cls_token.token":
        return "patch_embeddings.cls_register_token"
    block_prefix = "vision_model.radio_model.model.blocks."
    if full_key.startswith(block_prefix):
        rest = full_key[len(block_prefix) :]
        rest = (
            rest.replace(".attn.qkv.", ".qkv.")
            .replace(".attn.proj.", ".proj.")
            .replace(".mlp.fc1.", ".fc1.")
            .replace(".mlp.fc2.", ".fc2.")
        )
        return f"blocks.{rest}"
    ln_prefix = "vision_projector.vision_final_layernorm."
    if full_key.startswith(ln_prefix):
        return f"vision_final_layernorm.{full_key[len(ln_prefix) :]}"
    if full_key == "mlp1.0.weight":
        return "mlp1.norm.weight"
    if full_key == "mlp1.1.weight":
        return "mlp1.linear1.weight"
    if full_key == "mlp1.3.weight":
        return "mlp1.linear2.weight"
    return None


def _load_nemotron_vision_state_dict(
    model_name_or_path: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Load only C-RADIO, ``vision_final_layernorm``, and ``mlp1`` weights from safetensors."""
    from safetensors import safe_open

    load_device_str = (
        f"cuda:{device.index}"
        if device.type == "cuda" and device.index is not None
        else device.type
    )

    state_dict: dict[str, torch.Tensor] = {}
    index_path = _resolve_hf_file(model_name_or_path, "model.safetensors.index.json")
    if index_path is not None:
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_payload.get("weight_map", {})
        keys_by_file: dict[str, list[tuple[str, str]]] = {}
        for full_key, shard_name in weight_map.items():
            if not full_key.startswith(_VISION_SAFETENSORS_PREFIXES):
                continue
            remapped = _remap_nemotron_vision_key(full_key)
            if remapped is not None:
                keys_by_file.setdefault(shard_name, []).append((full_key, remapped))
        if not keys_by_file:
            raise RuntimeError(f"No Nemotron Omni vision weights found in {index_path}")
        for shard_name, entries in sorted(keys_by_file.items()):
            shard_path = index_path.parent / shard_name
            if not shard_path.is_file():
                resolved = _resolve_hf_file(model_name_or_path, shard_name)
                if resolved is None:
                    raise FileNotFoundError(
                        f"Missing safetensors shard {shard_name!r} for "
                        f"{model_name_or_path!r}"
                    )
                shard_path = resolved
            with safe_open(
                str(shard_path), framework="pt", device=load_device_str
            ) as fh:
                for full_key, remapped in entries:
                    tensor = fh.get_tensor(full_key)
                    if tensor.is_floating_point() and tensor.dtype != dtype:
                        tensor = tensor.to(dtype=dtype)
                    state_dict[remapped] = tensor
        return state_dict

    single_path = _resolve_hf_file(model_name_or_path, "model.safetensors")
    if single_path is not None:
        with safe_open(str(single_path), framework="pt", device=load_device_str) as fh:
            for full_key in fh.keys():
                if not full_key.startswith(_VISION_SAFETENSORS_PREFIXES):
                    continue
                remapped = _remap_nemotron_vision_key(full_key)
                if remapped is not None:
                    tensor = fh.get_tensor(full_key)
                    if tensor.is_floating_point() and tensor.dtype != dtype:
                        tensor = tensor.to(dtype=dtype)
                    state_dict[remapped] = tensor
        if not state_dict:
            raise RuntimeError(
                f"No Nemotron Omni vision weights found in {single_path}"
            )
        return state_dict

    raise FileNotFoundError(
        f"Could not locate model.safetensors.index.json or model.safetensors "
        f"for {model_name_or_path!r}"
    )


class NemotronOmniVisionSidecar(VisionSidecar):
    """Frozen IEEE-FP32 C-RADIO vision sidecar for Nemotron-3.5-Super-VL (NoPE).

    Runs the frozen C-RADIO tower, ``vision_final_layernorm``, and ``mlp1`` in
    IEEE-754 FP32 (with TF32 disabled, matching ``Glm5NextVisionSidecar`` and
    ``Qwen35VisionSidecar``) and casts only the final projected embeddings back
    to the caller's ``dtype`` (default BF16).
    """

    model_type = "nemotron_h_omni"
    uses_mrope = False

    def __init__(
        self,
        *,
        vision_model: NemotronOmniVisionTower,
        image_processor: NemotronOmniImagePreprocessor,
        spatial_merge_size: int = 2,
        image_token_id: int | None = NEMOTRON_OMNI_IMAGE_TOKEN_ID,
        vision_start_token_id: int | None = None,
        vision_end_token_id: int | None = None,
    ) -> None:
        self.vision_model = vision_model
        self.image_processor = image_processor
        self.spatial_merge_size = int(spatial_merge_size)
        self.image_token_id = (
            int(image_token_id) if image_token_id is not None else None
        )
        self.vision_start_token_id = (
            int(vision_start_token_id) if vision_start_token_id is not None else None
        )
        self.vision_end_token_id = (
            int(vision_end_token_id) if vision_end_token_id is not None else None
        )

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> NemotronOmniVisionSidecar:
        del dtype  # Vision tower runs in IEEE FP32; encode_images casts outputs to caller dtype.
        vision_cfg = _cfg_get(hf_config, "vision_config")
        if vision_cfg is None:
            raise ValueError(
                f"HF config for {model_name_or_path!r} does not define vision_config"
            )
        llm_cfg = _cfg_get(hf_config, "llm_config") or _cfg_get(
            hf_config, "text_config"
        )
        target_device = torch.device(device)
        state_dict = _load_nemotron_vision_state_dict(
            model_name_or_path,
            device=target_device,
            dtype=torch.float32,
        )
        has_final_ln = "vision_final_layernorm.weight" in state_dict
        downsample_ratio = float(_cfg_get(hf_config, "downsample_ratio", 0.5))
        tower = NemotronOmniVisionTower(
            patch_size=int(
                _cfg_get(
                    vision_cfg, "patch_size", _cfg_get(hf_config, "patch_size", 16)
                )
            ),
            vit_hidden_size=int(
                _cfg_get(
                    vision_cfg,
                    "hidden_size",
                    _cfg_get(hf_config, "vit_hidden_size", 1280),
                )
            ),
            num_hidden_layers=int(_cfg_get(vision_cfg, "num_hidden_layers", 32)),
            num_attention_heads=int(_cfg_get(vision_cfg, "num_attention_heads", 16)),
            mlp_ratio=float(_cfg_get(vision_cfg, "mlp_ratio", 4.0)),
            qkv_bias=bool(_cfg_get(vision_cfg, "qkv_bias", True)),
            layer_norm_eps=float(_cfg_get(vision_cfg, "layer_norm_eps", 1e-6)),
            layerscale_value=float(_cfg_get(vision_cfg, "layerscale_value", 1.0)),
            num_channels=int(_cfg_get(vision_cfg, "num_channels", 3)),
            max_img_size=int(_cfg_get(vision_cfg, "max_img_size", 2048)),
            num_cls_tokens=int(_cfg_get(vision_cfg, "num_cls_tokens", 3)),
            num_registers=int(_cfg_get(vision_cfg, "num_registers", 7)),
            downsample_ratio=downsample_ratio,
            ps_version=str(_cfg_get(hf_config, "ps_version", "v2")),
            projector_hidden_size=int(
                _cfg_get(hf_config, "projector_hidden_size", 20480)
            ),
            llm_hidden_size=int(_cfg_get(llm_cfg, "hidden_size", 4096)),
            use_vision_final_layernorm=has_final_ln,
        )
        tower.load_state_dict(state_dict, strict=True, assign=True)
        tower.to(device=target_device)
        tower.eval()
        tower.requires_grad_(False)

        image_processor = NemotronOmniImagePreprocessor.from_pretrained(
            model_name_or_path,
            hf_config=hf_config,
        )
        image_token_id = (
            _resolve_config_token_id(
                hf_config, "img_context_token_id", "image_token_id"
            )
            or NEMOTRON_OMNI_IMAGE_TOKEN_ID
        )
        spatial_merge_size = int(round(1.0 / downsample_ratio))
        return cls(
            vision_model=tower,
            image_processor=image_processor,
            spatial_merge_size=spatial_merge_size,
            image_token_id=image_token_id,
            vision_start_token_id=_resolve_config_token_id(
                hf_config, "vision_start_token_id", "image_start_token_id"
            ),
            vision_end_token_id=_resolve_config_token_id(
                hf_config, "vision_end_token_id", "image_end_token_id"
            ),
        )

    def encode_images(
        self,
        images: Sequence[ImageInput],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_chunk_images: int = _DEFAULT_MAX_CHUNK_IMAGES,
        max_chunk_patches: int = _DEFAULT_MAX_CHUNK_PATCHES,
    ) -> dict[str, torch.Tensor]:
        """Deduplicate by ``sha256`` and encode unique images under ``torch.no_grad()``."""
        if not images:
            return {}

        unique_images = _deduplicate_image_inputs(images)
        target_device = torch.device(device)
        model_param = next(self.vision_model.parameters(), None)
        model_device = model_param.device if model_param is not None else target_device
        model_dtype = model_param.dtype if model_param is not None else dtype

        # Preprocess and validate grid_thw / num_tokens before batching by exact (H, W).
        merge_sq = self.spatial_merge_size * self.spatial_merge_size
        by_shape: dict[tuple[int, int], list[tuple[ImageInput, torch.Tensor]]] = {}
        for img in unique_images:
            pil_img = _decode_rgb_image(img.image_bytes)
            pixel_tensor, actual_thw = self.image_processor.preprocess_pil(pil_img)
            if actual_thw != img.grid_thw:
                raise ValueError(
                    f"Image processor grid_thw {actual_thw} does not match "
                    f"ImageInput.grid_thw {img.grid_thw} for sha256={img.sha256!r}"
                )
            expected_tokens = (
                int(actual_thw[0]) * int(actual_thw[1]) * int(actual_thw[2])
            ) // merge_sq
            if expected_tokens != img.num_tokens:
                raise ValueError(
                    f"Image grid_thw={actual_thw} implies {expected_tokens} tokens, "
                    f"but ImageInput.num_tokens={img.num_tokens} for sha256={img.sha256!r}"
                )
            shape_key = (int(pixel_tensor.shape[-2]), int(pixel_tensor.shape[-1]))
            by_shape.setdefault(shape_key, []).append((img, pixel_tensor))

        embeddings_by_sha: dict[str, torch.Tensor] = {}
        with torch.no_grad(), _ieee_fp32_compute():
            for group_entries in by_shape.values():
                group_imgs = [img for img, _ in group_entries]
                tensor_by_sha = {img.sha256: ten for img, ten in group_entries}
                for chunk in _chunk_unique_images(
                    group_imgs,
                    max_chunk_images=max_chunk_images,
                    max_chunk_patches=max_chunk_patches,
                ):
                    pixel_batch = torch.stack(
                        [tensor_by_sha[img.sha256] for img in chunk], dim=0
                    ).to(
                        device=model_device,
                        dtype=model_dtype,
                        non_blocking=True,
                    )
                    projected = self.vision_model(pixel_batch)
                    for idx, img in enumerate(chunk):
                        embed = projected[idx]
                        if int(embed.shape[0]) != img.num_tokens:
                            raise ValueError(
                                f"Vision encoder produced {int(embed.shape[0])} tokens for "
                                f"sha256={img.sha256!r}, expected {img.num_tokens}"
                            )
                        embeddings_by_sha[img.sha256] = (
                            embed.detach()
                            .to(device=target_device, dtype=dtype, non_blocking=True)
                            .contiguous()
                        )

        return embeddings_by_sha


__all__ = [
    "NEMOTRON_OMNI_IMAGE_TOKEN_ID",
    "NemotronOmniImagePreprocessor",
    "NemotronOmniVisionSidecar",
    "NemotronOmniVisionTower",
]
