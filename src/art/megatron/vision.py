"""Frozen sidecar vision encoders, 3D mRoPE indexing, and multimodal packing helpers.

Phase 1 VLM support keeps Megatron's ``GPTModel`` intact and runs a frozen BF16
sidecar ViT (``requires_grad=False``, ``eval()``) once per unique image ``sha256``
per wave under ``torch.no_grad()``. Language-only LoRA adapters receive gradients
normally through ``decoder_input`` while text-only models incur zero HBM and zero
compute overhead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, cast

import torch

_IMAGE_KEY_TOKEN_BITS = 24
_IMAGE_KEY_OFFSET_BITS = 20
_IMAGE_KEY_ID_BITS = 18
_IMAGE_KEY_MAX_TOKEN_ID = (1 << _IMAGE_KEY_TOKEN_BITS) - 1
_IMAGE_KEY_MAX_OFFSET = (1 << _IMAGE_KEY_OFFSET_BITS) - 1
_IMAGE_KEY_MAX_ID = (1 << _IMAGE_KEY_ID_BITS) - 1

_DEFAULT_MAX_CHUNK_IMAGES = 8
_DEFAULT_MAX_CHUNK_PATCHES = 65_536


@dataclass(frozen=True)
class ImageInput:
    """One image span inside a datum's expanded token sequence."""

    image_bytes: bytes
    sha256: str
    num_tokens: int
    offset: int
    grid_thw: tuple[int, int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.image_bytes, bytes):
            object.__setattr__(self, "image_bytes", bytes(self.image_bytes))
        if not isinstance(self.sha256, str) or not self.sha256:
            raise ValueError("ImageInput.sha256 must be a non-empty string")
        if int(self.num_tokens) <= 0:
            raise ValueError(
                f"ImageInput.num_tokens must be positive, got {self.num_tokens}"
            )
        if int(self.offset) < 0:
            raise ValueError(
                f"ImageInput.offset must be non-negative, got {self.offset}"
            )
        if len(self.grid_thw) != 3 or any(int(dim) <= 0 for dim in self.grid_thw):
            raise ValueError(
                "ImageInput.grid_thw must be a 3-tuple of positive ints, "
                f"got {self.grid_thw!r}"
            )
        object.__setattr__(self, "num_tokens", int(self.num_tokens))
        object.__setattr__(self, "offset", int(self.offset))
        object.__setattr__(
            self,
            "grid_thw",
            (int(self.grid_thw[0]), int(self.grid_thw[1]), int(self.grid_thw[2])),
        )


def validate_sequence_images(
    images: Sequence[ImageInput],
    seq_len: int,
) -> tuple[ImageInput, ...]:
    """Validate and offset-sort image spans for one sequence of length ``seq_len``."""
    if not images:
        return ()
    ordered = tuple(sorted(images, key=lambda img: (img.offset, img.num_tokens)))
    prev_end = 0
    for img in ordered:
        end = img.offset + img.num_tokens
        if end > seq_len:
            raise ValueError(
                f"Image span [{img.offset}, {end}) exceeds sequence length {seq_len}"
            )
        if img.offset < prev_end:
            raise ValueError(
                f"Overlapping image spans: previous ended at {prev_end}, "
                f"next starts at {img.offset}"
            )
        prev_end = end
    return ordered


def encode_image_aware_token_rows(
    rows: Sequence[torch.Tensor],
    images_by_seq: Sequence[Sequence[ImageInput]],
) -> tuple[torch.Tensor, ...]:
    """Encode image spans as negative virtual int64 keys for prefix-tree matching.

    Text positions retain their original non-negative token IDs. Every image
    position is mapped injectively from ``(token_id, sha256, grid_thw,
    local_offset_in_image)`` to a strictly negative ``int64``, ensuring:

    - Distinct images of identical dimensions never merge prefix-tree nodes.
    - Identical images (same ``sha256`` and ``grid_thw``) at the same position
      share prefix-tree nodes.
    - Image tokens never collide with plain text tokens (even if a text token
      shares ``image_token_id``).
    """
    if len(rows) != len(images_by_seq):
        raise ValueError(
            "images_by_seq must have one entry per sequence, "
            f"got {len(images_by_seq)} for {len(rows)} sequences"
        )
    if not any(images_by_seq):
        return tuple(rows)

    # The radix planner orders siblings by these keys, including image tokens.
    image_keys = sorted(
        {(img.sha256, img.grid_thw) for seq in images_by_seq for img in seq}
    )
    if len(image_keys) > _IMAGE_KEY_MAX_ID + 1:
        raise ValueError(
            f"Too many distinct images in one batch ({len(image_keys)} > {_IMAGE_KEY_MAX_ID + 1})"
        )
    image_key_to_id = {key: idx for idx, key in enumerate(image_keys)}
    encoded_rows: list[torch.Tensor] = []

    for row, seq_images in zip(rows, images_by_seq, strict=True):
        validated = validate_sequence_images(seq_images, int(row.numel()))
        if not validated:
            encoded_rows.append(row)
            continue
        key_row = row.to(dtype=torch.int64).clone()
        for img in validated:
            img_id = image_key_to_id[img.sha256, img.grid_thw]
            if img.num_tokens - 1 > _IMAGE_KEY_MAX_OFFSET:
                raise ValueError(
                    f"Image num_tokens={img.num_tokens} exceeds max supported "
                    f"{_IMAGE_KEY_MAX_OFFSET + 1}"
                )
            tok_slice = key_row[img.offset : img.offset + img.num_tokens]
            if int(tok_slice.numel()) > 0:
                min_tok = int(tok_slice.min().item())
                max_tok = int(tok_slice.max().item())
                if min_tok < 0 or max_tok > _IMAGE_KEY_MAX_TOKEN_ID:
                    raise ValueError(
                        "Token IDs inside image spans must be in "
                        f"[0, {_IMAGE_KEY_MAX_TOKEN_ID}], got [{min_tok}, {max_tok}]"
                    )
            local_offsets = torch.arange(
                img.num_tokens,
                dtype=torch.int64,
                device=key_row.device,
            )
            packed = (
                (img_id << (_IMAGE_KEY_OFFSET_BITS + _IMAGE_KEY_TOKEN_BITS))
                | (local_offsets << _IMAGE_KEY_TOKEN_BITS)
                | tok_slice
            )
            key_row[img.offset : img.offset + img.num_tokens] = -(packed + 1)
        encoded_rows.append(key_row)

    return tuple(encoded_rows)


def compute_mrope_position_ids(
    seq_len: int,
    images: Sequence[ImageInput],
    *,
    spatial_merge_size: int = 2,
    temp_merge_size: int = 1,
    time_interval: int = 1,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute exact Qwen3-VL / Qwen3.5 3D mRoPE ``position_ids`` of shape ``(3, seq_len)``.

    Matches HuggingFace ``Qwen3_5Model.get_rope_index`` bit-for-bit across
    text spans, single/multi-image grids, and post-image text offsets
    (advancing ``current_pos`` by ``max(h, w) // spatial_merge_size`` after each
    image).
    """
    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}")
    if spatial_merge_size <= 0:
        raise ValueError(
            f"spatial_merge_size must be positive, got {spatial_merge_size}"
        )
    if temp_merge_size <= 0:
        raise ValueError(f"temp_merge_size must be positive, got {temp_merge_size}")
    if seq_len == 0:
        return torch.empty((3, 0), dtype=torch.long, device=device)

    ordered = validate_sequence_images(images, seq_len)
    if not ordered:
        return (
            torch.arange(seq_len, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(3, -1)
            .contiguous()
        )

    chunks: list[torch.Tensor] = []
    cursor = 0
    current_pos = 0

    for img in ordered:
        if img.offset > cursor:
            text_len = img.offset - cursor
            text_pos = (
                torch.arange(text_len, dtype=torch.long, device=device)
                .view(1, -1)
                .expand(3, -1)
                + current_pos
            )
            chunks.append(text_pos)
            current_pos += text_len

        grid_t, grid_h, grid_w = img.grid_thw
        if (
            grid_t % temp_merge_size != 0
            or grid_h % spatial_merge_size != 0
            or grid_w % spatial_merge_size != 0
        ):
            raise ValueError(
                f"grid_thw={img.grid_thw} is not divisible by "
                f"(temp_merge_size={temp_merge_size}, "
                f"spatial_merge_size={spatial_merge_size})"
            )
        llm_grid_t = grid_t // temp_merge_size
        llm_grid_h = grid_h // spatial_merge_size
        llm_grid_w = grid_w // spatial_merge_size
        expected_tokens = llm_grid_t * llm_grid_h * llm_grid_w
        if expected_tokens != img.num_tokens:
            raise ValueError(
                f"Image grid_thw={img.grid_thw} with spatial_merge_size="
                f"{spatial_merge_size} implies {expected_tokens} vision tokens, "
                f"but ImageInput.num_tokens={img.num_tokens}"
            )

        pos_t = (
            torch.arange(llm_grid_t, dtype=torch.long, device=device) * time_interval
        ).repeat_interleave(llm_grid_h * llm_grid_w) + current_pos
        pos_h = (
            (torch.arange(llm_grid_h, dtype=torch.long, device=device) + current_pos)
            .repeat_interleave(llm_grid_w)
            .repeat(llm_grid_t)
        )
        pos_w = (
            torch.arange(llm_grid_w, dtype=torch.long, device=device) + current_pos
        ).repeat(llm_grid_h * llm_grid_t)
        chunks.append(torch.stack((pos_t, pos_h, pos_w), dim=0))

        current_pos += max(grid_h, grid_w) // spatial_merge_size
        cursor = img.offset + img.num_tokens

    if cursor < seq_len:
        text_len = seq_len - cursor
        text_pos = (
            torch.arange(text_len, dtype=torch.long, device=device)
            .view(1, -1)
            .expand(3, -1)
            + current_pos
        )
        chunks.append(text_pos)

    return torch.cat(chunks, dim=1).contiguous()


def pack_mrope_position_ids(
    seq_lengths: Sequence[int],
    segments: Sequence[Any],
    images_by_seq: Sequence[Sequence[ImageInput]],
    *,
    spatial_merge_size: int = 2,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Gather packed 3D mRoPE ``position_ids`` of shape ``(3, 1, S_packed)``."""
    if not segments:
        return torch.empty((3, 1, 0), dtype=torch.long, device=device)
    if len(seq_lengths) != len(images_by_seq):
        raise ValueError(
            "images_by_seq must have one entry per sequence, "
            f"got {len(images_by_seq)} for {len(seq_lengths)} sequences"
        )

    per_sequence_cache: dict[int, torch.Tensor] = {}
    chunks: list[torch.Tensor] = []
    for seg in segments:
        seq_idx = int(seg.sequence_indices[0])
        seq_pos = per_sequence_cache.get(seq_idx)
        if seq_pos is None:
            seq_pos = compute_mrope_position_ids(
                int(seq_lengths[seq_idx]),
                images_by_seq[seq_idx],
                spatial_merge_size=spatial_merge_size,
                device=device,
            )
            per_sequence_cache[seq_idx] = seq_pos
        chunks.append(seq_pos[:, int(seg.start) : int(seg.end)])

    return torch.cat(chunks, dim=1).unsqueeze(1).contiguous()


class VisionSidecar(ABC):
    """Pluggable frozen vision encoder sidecar for Megatron ``GPTModel`` training."""

    model_type: str
    uses_mrope: bool = False
    spatial_merge_size: int = 2
    image_token_id: int | None = None
    vision_start_token_id: int | None = None
    vision_end_token_id: int | None = None

    @abstractmethod
    def encode_images(
        self,
        images: Sequence[ImageInput],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_chunk_images: int = _DEFAULT_MAX_CHUNK_IMAGES,
        max_chunk_patches: int = _DEFAULT_MAX_CHUNK_PATCHES,
    ) -> dict[str, torch.Tensor]:
        """Deduplicate by ``sha256`` and encode unique images under ``torch.no_grad()``.

        Returns ``{sha256: embeddings}`` where each tensor has shape
        ``(num_tokens, language_hidden_size)`` on ``device`` with ``dtype``.
        """


VisionSidecarFactory = Callable[..., VisionSidecar]
_VISION_SIDECAR_REGISTRY: dict[str, VisionSidecarFactory] = {}


def register_vision_sidecar(
    model_type: str,
    factory: VisionSidecarFactory | None = None,
) -> Any:
    """Register a frozen vision sidecar loader for an HF ``model_type``."""
    key = str(model_type).strip()
    if not key:
        raise ValueError("model_type must be a non-empty string")

    def decorator(target: VisionSidecarFactory) -> VisionSidecarFactory:
        _VISION_SIDECAR_REGISTRY[key] = target
        return target

    if factory is not None:
        return decorator(factory)
    return decorator


def get_vision_sidecar_factory(model_type: str) -> VisionSidecarFactory | None:
    return _VISION_SIDECAR_REGISTRY.get(model_type)


def registered_vision_sidecar_model_types() -> tuple[str, ...]:
    return tuple(sorted(_VISION_SIDECAR_REGISTRY))


def _resolve_hf_file(model_name_or_path: str, filename: str) -> Path | None:
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        candidate = local_dir / filename
        return candidate if candidate.is_file() else None
    from huggingface_hub import hf_hub_download

    for local_files_only in (True, False):
        try:
            resolved = hf_hub_download(
                repo_id=model_name_or_path,
                filename=filename,
                local_files_only=local_files_only,
            )
            return Path(resolved)
        except Exception:
            if not local_files_only:
                return None
    return None


def _load_visual_state_dict(
    model_name_or_path: str,
    *,
    key_prefixes: tuple[str, ...] = ("model.visual.", "visual."),
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Load only vision-tower tensors from an HF safetensors checkpoint."""
    from safetensors import safe_open

    target_device = torch.device(device)
    load_device_str = (
        f"cuda:{target_device.index}"
        if target_device.type == "cuda" and target_device.index is not None
        else target_device.type
    )

    def _strip_prefix(key: str) -> str | None:
        for prefix in key_prefixes:
            if key.startswith(prefix):
                return key[len(prefix) :]
        return None

    state_dict: dict[str, torch.Tensor] = {}
    index_path = _resolve_hf_file(model_name_or_path, "model.safetensors.index.json")
    if index_path is not None:
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_payload.get("weight_map", {})
        keys_by_file: dict[str, list[tuple[str, str]]] = {}
        for full_key, shard_name in weight_map.items():
            stripped = _strip_prefix(full_key)
            if stripped is not None:
                keys_by_file.setdefault(shard_name, []).append((full_key, stripped))
        if not keys_by_file:
            raise RuntimeError(
                f"No vision weights matching prefixes {key_prefixes} found in "
                f"{index_path}"
            )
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
                for full_key, stripped in entries:
                    tensor = fh.get_tensor(full_key)
                    if tensor.is_floating_point() and tensor.dtype != dtype:
                        tensor = tensor.to(dtype=dtype)
                    state_dict[stripped] = tensor
        return state_dict

    single_path = _resolve_hf_file(model_name_or_path, "model.safetensors")
    if single_path is not None:
        with safe_open(str(single_path), framework="pt", device=load_device_str) as fh:
            for full_key in fh.keys():
                stripped = _strip_prefix(full_key)
                if stripped is not None:
                    tensor = fh.get_tensor(full_key)
                    if tensor.is_floating_point() and tensor.dtype != dtype:
                        tensor = tensor.to(dtype=dtype)
                    state_dict[stripped] = tensor
        if not state_dict:
            raise RuntimeError(
                f"No vision weights matching prefixes {key_prefixes} found in "
                f"{single_path}"
            )
        return state_dict

    raise FileNotFoundError(
        f"Could not locate model.safetensors.index.json or model.safetensors "
        f"for {model_name_or_path!r}"
    )


def _chunk_unique_images(
    unique_images: Sequence[ImageInput],
    *,
    max_chunk_images: int,
    max_chunk_patches: int,
) -> list[list[ImageInput]]:
    max_imgs = max(1, int(max_chunk_images))
    max_patches = max(1, int(max_chunk_patches))
    chunks: list[list[ImageInput]] = []
    current: list[ImageInput] = []
    current_patches = 0
    for img in unique_images:
        patches = int(img.grid_thw[0]) * int(img.grid_thw[1]) * int(img.grid_thw[2])
        if current and (
            len(current) >= max_imgs or current_patches + patches > max_patches
        ):
            chunks.append(current)
            current = []
            current_patches = 0
        current.append(img)
        current_patches += patches
    if current:
        chunks.append(current)
    return chunks


def _decode_rgb_image(image_bytes: bytes) -> Any:
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        return opened.convert("RGB")


def _decode_preserving_alpha_image(image_bytes: bytes) -> Any:
    """Decode image bytes to RGB or RGBA so Inkling2 composites alpha identically to HF/vLLM."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as opened:
        mode = "RGBA" if getattr(opened, "has_transparency_data", False) else "RGB"
        return opened.convert(mode)


def _remap_inkling2_visual_state_dict(
    raw_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Normalize raw `model.visual.*` checkpoint keys to HF `Inkling2VisionModel` keys."""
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

        return Inkling2ImageProcessor.from_pretrained(model_name_or_path)
    except (ImportError, OSError, ValueError):
        try:
            from transformers.models.inkling2.image_processing_inkling2 import (
                Inkling2ImageProcessor,
            )

            return Inkling2ImageProcessor()
        except ImportError as exc:
            raise NotImplementedError(
                "Inkling2VisionSidecar requires transformers with Inkling2ImageProcessor"
            ) from exc


def _load_qwen2vl_image_processor(model_name_or_path: str) -> Any:
    """Load fast torchvision ``Qwen2VLImageProcessor`` (matching vLLM), falling back to PIL."""
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        return Qwen2VLImageProcessor.from_pretrained(model_name_or_path)
    except ImportError:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
            Qwen2VLImageProcessorPil,
        )

        return Qwen2VLImageProcessorPil.from_pretrained(model_name_or_path)


def _load_glm5next_image_processor(model_name_or_path: str, **kwargs: Any) -> Any:
    """Load fast torchvision ``Glm5NextImageProcessor`` (matching vLLM), falling back to PIL."""
    try:
        from transformers.models.glm5_next.image_processing_glm5_next import (
            Glm5NextImageProcessor,
        )

        return Glm5NextImageProcessor.from_pretrained(model_name_or_path, **kwargs)
    except ImportError:
        from transformers.models.glm5_next.image_processing_pil_glm5_next import (
            Glm5NextImageProcessorPil,
        )

        return Glm5NextImageProcessorPil.from_pretrained(model_name_or_path, **kwargs)


def _resolve_config_token_id(hf_config: Any, *attr_names: str) -> int | None:
    """Return the first non-``None`` token ID attribute found on ``hf_config``."""
    for attr_name in attr_names:
        value = getattr(hf_config, attr_name, None)
        if value is not None:
            return int(value)
    return None


def _deduplicate_image_inputs(
    images: Sequence[ImageInput],
) -> tuple[ImageInput, ...]:
    """Deduplicate ``ImageInput`` entries by ``sha256``, rejecting metadata conflicts."""
    unique_by_sha: dict[str, ImageInput] = {}
    for img in images:
        existing = unique_by_sha.get(img.sha256)
        if existing is None:
            unique_by_sha[img.sha256] = img
        elif existing.num_tokens != img.num_tokens or existing.grid_thw != img.grid_thw:
            raise ValueError(
                f"Conflicting ImageInput metadata for sha256={img.sha256!r}: "
                f"({existing.num_tokens}, {existing.grid_thw}) vs "
                f"({img.num_tokens}, {img.grid_thw})"
            )
    return tuple(unique_by_sha.values())


def _validate_processor_image_grid_thw(
    chunk: Sequence[ImageInput],
    image_grid_thw: torch.Tensor,
) -> None:
    """Assert that processor ``image_grid_thw`` matches every ``ImageInput.grid_thw``."""
    if image_grid_thw.ndim != 2 or int(image_grid_thw.shape[1]) != 3:
        raise ValueError(
            "Image processor returned invalid image_grid_thw shape "
            f"{tuple(image_grid_thw.shape)}; expected (num_images, 3)"
        )
    if int(image_grid_thw.shape[0]) != len(chunk):
        raise ValueError(
            f"Image processor returned {int(image_grid_thw.shape[0])} grids for "
            f"{len(chunk)} images"
        )
    for idx, img in enumerate(chunk):
        actual_thw = tuple(int(v) for v in image_grid_thw[idx].tolist())
        if actual_thw != img.grid_thw:
            raise ValueError(
                f"Image processor grid_thw {actual_thw} does not match "
                f"ImageInput.grid_thw {img.grid_thw} for sha256={img.sha256!r}"
            )


def _encode_grid_vision_images(
    *,
    vision_model: torch.nn.Module,
    image_processor: Any,
    spatial_merge_size: int,
    images: Sequence[ImageInput],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    max_chunk_images: int = _DEFAULT_MAX_CHUNK_IMAGES,
    max_chunk_patches: int = _DEFAULT_MAX_CHUNK_PATCHES,
) -> dict[str, torch.Tensor]:
    """Deduplicate, validate grids, and encode unique images with a grid-based ViT."""
    if not images:
        return {}

    unique_images = _deduplicate_image_inputs(images)
    target_device = torch.device(device)
    model_param = next(vision_model.parameters(), None)
    model_device = model_param.device if model_param is not None else target_device
    model_dtype = model_param.dtype if model_param is not None else dtype

    embeddings_by_sha: dict[str, torch.Tensor] = {}
    merge_sq = spatial_merge_size * spatial_merge_size

    with torch.no_grad():
        for chunk in _chunk_unique_images(
            unique_images,
            max_chunk_images=max_chunk_images,
            max_chunk_patches=max_chunk_patches,
        ):
            pil_images = [_decode_rgb_image(img.image_bytes) for img in chunk]
            processed = image_processor(
                images=pil_images,
                return_tensors="pt",
            )
            raw_grid_thw = processed["image_grid_thw"]
            _validate_processor_image_grid_thw(chunk, raw_grid_thw)
            pixel_values = processed["pixel_values"].to(
                device=model_device,
                dtype=model_dtype,
                non_blocking=True,
            )
            image_grid_thw = raw_grid_thw.to(
                device=model_device,
                dtype=torch.long,
                non_blocking=True,
            )

            vision_out = vision_model(
                pixel_values,
                grid_thw=image_grid_thw,
                return_dict=True,
            )
            merged = getattr(vision_out, "pooler_output", vision_out)
            split_sizes = [
                int(img.grid_thw[0] * img.grid_thw[1] * img.grid_thw[2]) // merge_sq
                for img in chunk
            ]
            split_embeds = torch.split(merged, split_sizes, dim=0)
            for img, embed in zip(chunk, split_embeds, strict=True):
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


class Qwen35VisionSidecar(VisionSidecar):
    """Frozen BF16 HF ``Qwen3_5VisionModel`` sidecar with ``Qwen2VLImageProcessor``."""

    uses_mrope = True

    def __init__(
        self,
        *,
        model_type: str,
        vision_model: torch.nn.Module,
        image_processor: Any,
        spatial_merge_size: int = 2,
        image_token_id: int | None = None,
        vision_start_token_id: int | None = None,
        vision_end_token_id: int | None = None,
    ) -> None:
        self.model_type = model_type
        self.vision_model = vision_model
        self.image_processor = image_processor
        self.spatial_merge_size = int(spatial_merge_size)
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.vision_model.eval()
        self.vision_model.requires_grad_(False)

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Qwen35VisionSidecar:
        model_type = str(getattr(hf_config, "model_type", "qwen3_5"))
        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                f"HF config for {model_name_or_path!r} does not define vision_config"
            )

        if model_type == "qwen3_5_moe":
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                Qwen3_5MoeVisionModel as vision_cls,
            )
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5VisionModel as vision_cls,
            )

        if getattr(vision_config, "_attn_implementation", None) in (None, ""):
            vision_config._attn_implementation = "sdpa"

        target_device = torch.device(device)
        vision_model = cast(torch.nn.Module, vision_cls(vision_config))
        state_dict = _load_visual_state_dict(
            model_name_or_path,
            key_prefixes=("model.visual.", "visual."),
            device=target_device,
            dtype=dtype,
        )
        vision_model.load_state_dict(state_dict, strict=True, assign=True)
        # Move non-persistent buffers (e.g. float32 rotary_pos_emb.inv_freq) to
        # target_device without downcasting them to bf16.
        vision_model.to(device=target_device)
        vision_model.eval()
        vision_model.requires_grad_(False)

        image_processor = _load_qwen2vl_image_processor(model_name_or_path)
        return cls(
            model_type=model_type,
            vision_model=vision_model,
            image_processor=image_processor,
            spatial_merge_size=int(getattr(vision_config, "spatial_merge_size", 2)),
            image_token_id=getattr(hf_config, "image_token_id", None),
            vision_start_token_id=getattr(hf_config, "vision_start_token_id", None),
            vision_end_token_id=getattr(hf_config, "vision_end_token_id", None),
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
        return _encode_grid_vision_images(
            vision_model=self.vision_model,
            image_processor=self.image_processor,
            spatial_merge_size=self.spatial_merge_size,
            images=images,
            device=device,
            dtype=dtype,
            max_chunk_images=max_chunk_images,
            max_chunk_patches=max_chunk_patches,
        )


class Glm5NextVisionSidecar(VisionSidecar):
    """Frozen BF16 HF ``Glm5NextVisionModel`` sidecar for GLM-5.3-Flash (NoPE).

    GLM-5.3-Flash uses NoPE (2D ``position_ids``, ``uses_mrope = False``) with
    ``Glm5NextImageProcessor`` (falling back to ``Glm5NextImageProcessorPil``
    when ``torchvision`` is unavailable).
    """

    model_type = "glm5_next"
    uses_mrope = False

    def __init__(
        self,
        *,
        vision_model: torch.nn.Module,
        image_processor: Any,
        spatial_merge_size: int = 2,
        image_token_id: int | None = None,
        vision_start_token_id: int | None = None,
        vision_end_token_id: int | None = None,
    ) -> None:
        self.vision_model = vision_model
        self.image_processor = image_processor
        self.spatial_merge_size = int(spatial_merge_size)
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.vision_model.eval()
        self.vision_model.requires_grad_(False)

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Glm5NextVisionSidecar:
        import transformers

        vision_cls = getattr(transformers, "Glm5NextVisionModel", None)
        if vision_cls is None:
            raise NotImplementedError(
                "Glm5NextVisionSidecar hook is registered for model_type='glm5_next', "
                "but the installed transformers version does not provide "
                "Glm5NextVisionModel yet."
            )
        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                f"HF config for {model_name_or_path!r} does not define vision_config"
            )
        if getattr(vision_config, "_attn_implementation", None) in (None, ""):
            vision_config._attn_implementation = "sdpa"

        target_device = torch.device(device)
        vision_model = cast(torch.nn.Module, vision_cls(vision_config))
        state_dict = _load_visual_state_dict(
            model_name_or_path,
            key_prefixes=("model.visual.", "visual."),
            device=target_device,
            dtype=dtype,
        )
        vision_model.load_state_dict(state_dict, strict=True, assign=True)
        # Move non-persistent buffers (e.g. float32 rotary_pos_emb.inv_freq) to
        # target_device without downcasting them to bf16.
        vision_model.to(device=target_device)
        vision_model.eval()
        vision_model.requires_grad_(False)

        image_processor = _load_glm5next_image_processor(model_name_or_path)
        return cls(
            vision_model=vision_model,
            image_processor=image_processor,
            spatial_merge_size=int(getattr(vision_config, "spatial_merge_size", 2)),
            image_token_id=_resolve_config_token_id(hf_config, "image_token_id"),
            vision_start_token_id=_resolve_config_token_id(
                hf_config, "image_start_token_id", "vision_start_token_id"
            ),
            vision_end_token_id=_resolve_config_token_id(
                hf_config, "image_end_token_id", "vision_end_token_id"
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
        return _encode_grid_vision_images(
            vision_model=self.vision_model,
            image_processor=self.image_processor,
            spatial_merge_size=self.spatial_merge_size,
            images=images,
            device=device,
            dtype=dtype,
            max_chunk_images=max_chunk_images,
            max_chunk_patches=max_chunk_patches,
        )


class Inkling2VisionSidecar(VisionSidecar):
    """Frozen BF16 HF ``Inkling2VisionModel`` sidecar for Inkling 2 (``inkling2`` / ``inkling2_loop``)."""

    uses_mrope = False

    def __init__(
        self,
        *,
        model_type: str,
        vision_model: torch.nn.Module,
        image_processor: Any,
        spatial_merge_size: int = 2,
        image_token_id: int | None = 200054,
        vision_start_token_id: int | None = 200005,
        vision_end_token_id: int | None = None,
    ) -> None:
        self.model_type = model_type
        self.vision_model = vision_model
        self.image_processor = image_processor
        self.spatial_merge_size = int(spatial_merge_size)
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.vision_model.eval()
        self.vision_model.requires_grad_(False)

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
        if isinstance(vision_config, dict) and vision_cfg_cls is not None:
            vision_config = vision_cfg_cls(**vision_config)
        elif vision_cfg_cls is not None and not isinstance(
            vision_config, vision_cfg_cls
        ):
            raw_dict = (
                vision_config.to_dict()
                if hasattr(vision_config, "to_dict")
                else vars(vision_config)
            )
            vision_config = vision_cfg_cls(
                **{
                    k: v
                    for k, v in raw_dict.items()
                    if not str(k).startswith("_") and k != "transformers_version"
                }
            )
        if getattr(vision_config, "_attn_implementation", None) in (None, ""):
            vision_config._attn_implementation = "sdpa"

        target_device = torch.device(device)
        vision_model = cast(torch.nn.Module, vision_cls(vision_config))
        raw_state = _load_visual_state_dict(
            model_name_or_path,
            key_prefixes=(
                "model.visual.",
                "model.vision_tower.",
                "vision_tower.",
                "visual.",
            ),
            device=target_device,
            dtype=dtype,
        )
        state_dict = _remap_inkling2_visual_state_dict(raw_state)
        vision_model.load_state_dict(state_dict, strict=True, assign=True)
        vision_model.to(device=target_device)
        vision_model.eval()
        vision_model.requires_grad_(False)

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
            or 200054,
            vision_start_token_id=_resolve_config_token_id(
                hf_config, "vision_start_token_id", "image_start_token_id"
            )
            or 200005,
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
        if not images:
            return {}

        unique_images = _deduplicate_image_inputs(images)
        target_device = torch.device(device)
        model_param = next(self.vision_model.parameters(), None)
        model_device = model_param.device if model_param is not None else target_device
        model_dtype = model_param.dtype if model_param is not None else dtype
        embeddings_by_sha: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for chunk in _chunk_unique_images(
                unique_images,
                max_chunk_images=max_chunk_images,
                max_chunk_patches=max_chunk_patches,
            ):
                pil_images = [
                    _decode_preserving_alpha_image(img.image_bytes) for img in chunk
                ]
                processed = self.image_processor(
                    images=pil_images,
                    return_tensors="pt",
                )
                raw_grid_thw = processed["image_grid_thw"]
                _validate_processor_image_grid_thw(chunk, raw_grid_thw)
                pixel_values = processed["pixel_values"].to(
                    device=model_device,
                    dtype=model_dtype,
                    non_blocking=True,
                )
                image_grid_thw = raw_grid_thw.to(
                    device=model_device,
                    dtype=torch.long,
                    non_blocking=True,
                )
                vision_out = self.vision_model(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    return_dict=True,
                )
                merged = getattr(vision_out, "pooler_output", vision_out)
                # Inkling2 image_grid_thw is already post-merge: (1, rows, cols).
                split_sizes = [
                    int(img.grid_thw[0] * img.grid_thw[1] * img.grid_thw[2])
                    for img in chunk
                ]
                split_embeds = torch.split(merged, split_sizes, dim=0)
                for img, embed in zip(chunk, split_embeds, strict=True):
                    if int(embed.shape[0]) != img.num_tokens:
                        raise ValueError(
                            f"Inkling2 vision encoder produced {int(embed.shape[0])} tokens for "
                            f"sha256={img.sha256!r}, expected {img.num_tokens}"
                        )
                    embeddings_by_sha[img.sha256] = (
                        embed.detach()
                        .to(device=target_device, dtype=dtype, non_blocking=True)
                        .contiguous()
                    )

        return embeddings_by_sha


register_vision_sidecar("qwen3_5", Qwen35VisionSidecar.from_hf_pretrained)
register_vision_sidecar("qwen3_5_moe", Qwen35VisionSidecar.from_hf_pretrained)
register_vision_sidecar("glm5_next", Glm5NextVisionSidecar.from_hf_pretrained)
register_vision_sidecar("inkling2", Inkling2VisionSidecar.from_hf_pretrained)
register_vision_sidecar("inkling2_loop", Inkling2VisionSidecar.from_hf_pretrained)


def load_vision_sidecar(
    model_name_or_path: str,
    *,
    hf_config: Any | None = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> VisionSidecar | None:
    """Load the frozen vision sidecar for an HF checkpoint, or ``None`` if text-only."""
    if hf_config is None:
        from transformers import AutoConfig

        hf_config = AutoConfig.from_pretrained(model_name_or_path)

    if getattr(hf_config, "vision_config", None) is None:
        return None

    model_type = str(getattr(hf_config, "model_type", "") or "")
    factory = get_vision_sidecar_factory(model_type)
    if factory is None:
        raise ValueError(
            f"Model {model_name_or_path!r} (model_type={model_type!r}) defines a "
            "vision_config, but no VisionSidecar is registered for this model_type. "
            f"Registered model types: {registered_vision_sidecar_model_types()}"
        )
    return factory(
        model_name_or_path,
        hf_config=hf_config,
        device=device,
        dtype=dtype,
    )


def load_vision_sidecar_for_runtime(
    runtime: Any,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> VisionSidecar | None:
    """Resolve HF checkpoint metadata from a ``TrainingRuntime`` and load its sidecar.

    Returns ``None`` cleanly with zero HBM allocation for text-only checkpoints
    or runtimes without an HF ``vision_config``.
    """
    bundle = getattr(runtime, "provider_bundle", None)
    bridge = getattr(bundle, "bridge", None)
    hf_pretrained = getattr(bridge, "hf_pretrained", None)
    hf_config = getattr(hf_pretrained, "config", None)
    if hf_config is None or getattr(hf_config, "vision_config", None) is None:
        return None
    model_name_or_path = getattr(hf_pretrained, "model_name_or_path", None) or getattr(
        hf_config, "_name_or_path", None
    )
    if not isinstance(model_name_or_path, str) or not model_name_or_path:
        raise RuntimeError(
            "Cannot load VisionSidecar: TrainingRuntime HF checkpoint has no "
            "model_name_or_path"
        )
    model_chunks = getattr(runtime, "model", None)
    first_param = next(model_chunks[0].parameters(), None) if model_chunks else None
    target_device = (
        device
        if device is not None
        else (first_param.device if first_param is not None else torch.device("cpu"))
    )
    target_dtype = (
        dtype
        if dtype is not None
        else (first_param.dtype if first_param is not None else torch.bfloat16)
    )
    return load_vision_sidecar(
        model_name_or_path,
        hf_config=hf_config,
        device=target_device,
        dtype=target_dtype,
    )


__all__ = [
    "Glm5NextVisionSidecar",
    "ImageInput",
    "Inkling2VisionSidecar",
    "Qwen35VisionSidecar",
    "VisionSidecar",
    "VisionSidecarFactory",
    "compute_mrope_position_ids",
    "encode_image_aware_token_rows",
    "get_vision_sidecar_factory",
    "load_vision_sidecar",
    "load_vision_sidecar_for_runtime",
    "pack_mrope_position_ids",
    "register_vision_sidecar",
    "registered_vision_sidecar_model_types",
    "validate_sequence_images",
]
