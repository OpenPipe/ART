"""Frozen sidecar vision encoders, 3D mRoPE indexing, and multimodal packing helpers.

Phase 1 VLM support keeps Megatron's ``GPTModel`` intact and runs a frozen IEEE-FP32
vision sidecar (``requires_grad=False``, ``eval()``) once per unique image ``sha256``
per wave under ``torch.no_grad()``. Language-only LoRA adapters receive gradients
normally through ``decoder_input`` while text-only models incur zero HBM and zero
compute overhead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import io
import json
from pathlib import Path
from typing import Any, Literal, cast

import torch

_IMAGE_KEY_TOKEN_BITS = 24
_IMAGE_KEY_OFFSET_BITS = 20
_IMAGE_KEY_ID_BITS = 18
_IMAGE_KEY_MAX_TOKEN_ID = (1 << _IMAGE_KEY_TOKEN_BITS) - 1
_IMAGE_KEY_MAX_OFFSET = (1 << _IMAGE_KEY_OFFSET_BITS) - 1
_IMAGE_KEY_MAX_ID = (1 << _IMAGE_KEY_ID_BITS) - 1

_DEFAULT_MAX_CHUNK_IMAGES = 8
_DEFAULT_MAX_CHUNK_PATCHES = 65_536

# GLM-5.3-Flash ships vision_config.rms_norm_eps=1e-5 in config.json, but the
# 24 ViT blocks (norm1/norm2) were trained with 1e-6 while q_norm, k_norm, and
# post_layernorm remain 1e-5 (matching vLLM's `_VISION_RMS_NORM_EPS = 1e-6`).
_GLM5_NEXT_BLOCK_RMS_NORM_EPS = 1e-6


@contextmanager
def _ieee_fp32_compute() -> Iterator[None]:
    """Temporarily disable CUDA matmul and cuDNN TF32 for exact IEEE-754 FP32."""
    matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    cudnn = getattr(torch.backends, "cudnn", None)
    conv = getattr(cudnn, "conv", None)
    # The legacy boolean loses the distinction between inherited and explicit
    # IEEE. Reading cudnn.allow_tf32 can also fail when conv and RNN disagree.
    # Use the same operator-specific settings as the sampler on recent torch.
    with ExitStack() as restore:
        if hasattr(matmul, "fp32_precision") and hasattr(conv, "fp32_precision"):
            for backend in (matmul, conv):
                restore.callback(
                    setattr, backend, "fp32_precision", backend.fp32_precision
                )
                backend.fp32_precision = "ieee"
        else:
            for backend in (matmul, cudnn):
                if backend is not None and hasattr(backend, "allow_tf32"):
                    restore.callback(setattr, backend, "allow_tf32", backend.allow_tf32)
                    backend.allow_tf32 = False
        yield


def _align_glm5next_vision_block_norm_eps(
    vision_model: torch.nn.Module,
    eps: float = _GLM5_NEXT_BLOCK_RMS_NORM_EPS,
) -> int:
    """Align Glm5NextVisionModel block norm1/norm2 eps to 1e-6 (matching vLLM).

    Leaves ``attn.q_norm``, ``attn.k_norm``, and ``post_layernorm`` at their
    configured ``1e-5`` epsilon. Raises ``RuntimeError`` when ``blocks`` is
    present and non-empty yet any block is missing ``norm1``/``norm2``
    ``variance_epsilon`` so upstream ``transformers`` layout drift fails loudly.
    """
    blocks = getattr(vision_model, "blocks", None)
    if blocks is None:
        return 0
    block_list = list(blocks)
    if not block_list:
        return 0
    aligned = 0
    for idx, block in enumerate(block_list):
        for attr in ("norm1", "norm2"):
            norm = getattr(block, attr, None)
            if norm is None or not hasattr(norm, "variance_epsilon"):
                raise RuntimeError(
                    f"Glm5NextVisionModel.blocks[{idx}].{attr} is missing "
                    "variance_epsilon; transformers layout drifted from "
                    "_align_glm5next_vision_block_norm_eps"
                )
            norm.variance_epsilon = eps
            aligned += 1
    return aligned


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


def packed_image_span_ids(
    positions_by_sequence: Sequence[torch.Tensor],
    images_by_sequence: Sequence[Sequence[ImageInput]],
    packed_length: int,
) -> torch.Tensor | None:
    """Number image occurrences by their packed start, independent of content.

    Shared prefixes map to the same packed positions. Even adjacent repetitions
    of the same image have separate starts. BOI and EOI are outside ImageInput.
    """
    if not any(images_by_sequence):
        return None
    spans = torch.zeros(packed_length, dtype=torch.int32)
    next_id = 1
    for positions, images in zip(
        positions_by_sequence, images_by_sequence, strict=True
    ):
        for image in validate_sequence_images(images, positions.numel()):
            indices = positions[image.offset : image.offset + image.num_tokens]
            existing = spans[indices]
            if bool((existing > 0).any()):
                span_id = existing[0]
                if (
                    span_id <= 0
                    or not bool((existing == span_id).all())
                    or int((spans == span_id).sum().item()) != int(indices.numel())
                ):
                    raise ValueError("Prefix packing split a shared image span")
                continue
            spans[indices] = next_id
            next_id += 1
    return spans.unsqueeze(0)


class VisionSidecar(ABC):
    """Pluggable frozen vision encoder sidecar for Megatron ``GPTModel`` training."""

    model_type: str
    use_vision_bidirectional_sliding_attention: bool = False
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


def _load_and_freeze_vision_model(
    vision_cls: Any,
    vision_config: Any,
    model_name_or_path: str,
    *,
    key_prefixes: tuple[str, ...],
    device: torch.device,
    dtype: torch.dtype,
    remap_state_dict: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
    | None = None,
) -> torch.nn.Module:
    """Instantiate, load, move non-persistent buffers, and freeze an HF sidecar ViT."""
    if getattr(vision_config, "_attn_implementation", None) in (None, ""):
        vision_config._attn_implementation = "sdpa"
    vision_model = cast(torch.nn.Module, vision_cls(vision_config))
    state_dict = _load_visual_state_dict(
        model_name_or_path,
        key_prefixes=key_prefixes,
        device=device,
        dtype=dtype,
    )
    if remap_state_dict is not None:
        state_dict = remap_state_dict(state_dict)
    vision_model.load_state_dict(state_dict, strict=True, assign=True)
    # Move non-persistent buffers (e.g. float32 rotary_pos_emb.inv_freq) to
    # target device without downcasting them to bf16.
    vision_model.to(device=device)
    vision_model.eval()
    vision_model.requires_grad_(False)
    return vision_model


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
    decode_image: Callable[[bytes], Any] = _decode_rgb_image,
    grid_thw_kwarg: Literal["grid_thw", "image_grid_thw"] = "grid_thw",
    grid_thw_is_post_merge: bool = False,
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
    merge_sq = 1 if grid_thw_is_post_merge else spatial_merge_size * spatial_merge_size

    with torch.no_grad():
        for chunk in _chunk_unique_images(
            unique_images,
            max_chunk_images=max_chunk_images,
            max_chunk_patches=max_chunk_patches,
        ):
            pil_images = [decode_image(img.image_bytes) for img in chunk]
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

            if grid_thw_kwarg == "image_grid_thw":
                vision_out = vision_model(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    return_dict=True,
                )
            else:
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


class _FrozenGridVisionSidecar(VisionSidecar):
    """Shared base for frozen grid-ViT sidecars."""

    _decode_image: Callable[[bytes], Any] = staticmethod(_decode_rgb_image)
    _grid_thw_kwarg: Literal["grid_thw", "image_grid_thw"] = "grid_thw"
    _grid_thw_is_post_merge: bool = False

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
            decode_image=self._decode_image,
            grid_thw_kwarg=self._grid_thw_kwarg,
            grid_thw_is_post_merge=self._grid_thw_is_post_merge,
        )


class Gemma4VisionSidecar(VisionSidecar):
    """Gemma 4's frozen 27-layer or clipped 16-layer vision encoder."""

    model_type = "gemma4"
    spatial_merge_size = 3

    def __init__(self, config: Any, processor: Any, model: torch.nn.Module) -> None:
        self.image_processor = processor
        self.vision_model = model
        self.image_token_id = config.image_token_id
        self.vision_start_token_id = config.boi_token_id
        self.vision_end_token_id = config.eoi_token_id
        self.use_vision_bidirectional_sliding_attention = (
            getattr(config.text_config, "use_bidirectional_attention", None) == "vision"
        )

    @staticmethod
    def _load_model(path: str, config: Any, device: torch.device) -> torch.nn.Module:
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4MultimodalEmbedder,
            Gemma4VisionModel,
        )

        vision_config = config.vision_config
        if getattr(vision_config, "_attn_implementation", None) in (
            None,
            "",
            "flash_attention_2",
            "flash_attention_3",
        ):
            vision_config._attn_implementation = "sdpa"
        tower = _load_and_freeze_vision_model(
            Gemma4VisionModel,
            vision_config,
            path,
            key_prefixes=("model.vision_tower.",),
            device=device,
            dtype=torch.float32,
        )
        projection = Gemma4MultimodalEmbedder(config.vision_config, config.text_config)
        projection.load_state_dict(
            _load_visual_state_dict(
                path,
                key_prefixes=("model.embed_vision.",),
                device=device,
                dtype=torch.float32,
            ),
            assign=True,
        )
        return torch.nn.ModuleDict({"tower": tower, "projection": projection})

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Gemma4VisionSidecar:
        from transformers import AutoImageProcessor

        del dtype  # Cast only the projected embeddings.
        model = cls._load_model(model_name_or_path, hf_config, torch.device(device))
        model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        return cls(
            hf_config, AutoImageProcessor.from_pretrained(model_name_or_path), model
        )

    def _project(self, pixels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        model = cast(torch.nn.ModuleDict, self.vision_model)
        features = model["tower"](
            pixel_values=pixels, pixel_position_ids=positions
        ).last_hidden_state
        return model["projection"](features)

    @torch.no_grad()
    def encode_images(
        self,
        images: Sequence[ImageInput],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_chunk_images: int = _DEFAULT_MAX_CHUNK_IMAGES,
        max_chunk_patches: int = _DEFAULT_MAX_CHUNK_PATCHES,
    ) -> dict[str, torch.Tensor]:
        from art.megatron.model_support.gemma4_parity import active_trace

        trace = active_trace()
        if trace is not None:
            for index, image in enumerate(images):
                trace.record(
                    "image",
                    index=index,
                    image=image.sha256,
                    offset=image.offset,
                    num_tokens=image.num_tokens,
                    grid=image.grid_thw,
                )

        # Each image can have a different padded patch budget. Process singly
        # to keep the largest (10,080-patch) ViT attention workspace bounded.
        del max_chunk_images, max_chunk_patches
        result = {}
        with (
            _ieee_fp32_compute(),
            torch.autocast(device_type=device.type, enabled=False),
        ):
            for image in _deduplicate_image_inputs(images):
                rgb = _decode_rgb_image(image.image_bytes)
                # Stark supplies the actual, aspect-ratio-dependent span length.
                # Probe the default 280 budget first to avoid extra processor runs.
                for budget in (280, 70, 140, 560, 1120):
                    if budget < image.num_tokens:
                        continue
                    inputs = self.image_processor(
                        images=[rgb], max_soft_tokens=budget, return_tensors="pt"
                    )
                    if int(inputs["num_soft_tokens_per_image"][0]) == image.num_tokens:
                        break
                else:
                    raise ValueError(
                        f"No Gemma 4 image budget matches {image.num_tokens} tokens"
                    )
                pixels = inputs["pixel_values"].to(device=device, dtype=torch.float32)
                positions = inputs["image_position_ids"].to(device=device)
                embeds = self._project(pixels, positions)
                if embeds.shape[0] != image.num_tokens:
                    raise ValueError(
                        f"Expected {image.num_tokens} image tokens, got {embeds.shape[0]}"
                    )
                if trace is not None:
                    embeds = trace.image(
                        image.sha256,
                        positions,
                        embeds,
                        self._project(pixels, positions),
                    )
                result[image.sha256] = embeds.to(dtype=dtype)
        return result


class Gemma4UnifiedVisionSidecar(Gemma4VisionSidecar):
    """Encoder-free Gemma 4, using HF's merged-patch and positional embedder."""

    model_type = "gemma4_unified"

    @staticmethod
    def _load_model(path: str, config: Any, device: torch.device) -> torch.nn.Module:
        from transformers.models.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedVisionEmbedder,
        )

        model = Gemma4UnifiedVisionEmbedder(config.vision_config, config.text_config)
        weights = _load_visual_state_dict(
            path,
            key_prefixes=("model.vision_embedder.", "model.embed_vision."),
            device=device,
            dtype=torch.float32,
        )
        # HF 5.26 nests the original checkpoint's separate projector.
        if "embedding_projection.weight" in weights:
            weights["multimodal_embedder.embedding_projection.weight"] = weights.pop(
                "embedding_projection.weight"
            )
        model.load_state_dict(weights, assign=True)
        return model

    def _project(self, pixels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        outputs = self.vision_model(pixels, positions, return_dict=True)
        return outputs.pooler_output[(positions != -1).all(dim=-1)]


class Qwen35VisionSidecar(_FrozenGridVisionSidecar):
    """Frozen IEEE-FP32 HF ``Qwen3_5VisionModel`` sidecar with ``Qwen2VLImageProcessor``.

    The 27-layer Qwen3.5/3.6/3.8 vision tower accumulates activations up to
    ~4,600 (27B) and ~10,400 (35B) in ``blocks[26]`` before the final merger;
    in BF16 (ULP = 32-64) that produces 8%-37% relative L2 drift across
    kernels and GPU SKUs. Running the vision tower in IEEE-754 FP32 and casting
    only the final ``pooler_output`` back to the LM's ``dtype`` (BF16) closes
    vision drift to <1 BF16 ULP while matching vLLM's FP32 ViT patch.
    """

    uses_mrope = True

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hf_config: Any,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Qwen35VisionSidecar:
        del dtype  # Vision tower runs in IEEE FP32; encode_images casts outputs to caller dtype.

        model_type = str(getattr(hf_config, "model_type", "qwen3_5"))
        vision_config = getattr(hf_config, "vision_config", None)
        if vision_config is None:
            raise ValueError(
                f"HF config for {model_name_or_path!r} does not define vision_config"
            )

        if model_type == "qwen4_moe":
            from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                Qwen4MoeVisionModel as vision_cls,
            )
        elif model_type == "qwen3_5_moe":
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                Qwen3_5MoeVisionModel as vision_cls,
            )
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5VisionModel as vision_cls,
            )

        vision_model = _load_and_freeze_vision_model(
            vision_cls,
            vision_config,
            model_name_or_path,
            key_prefixes=("model.visual.", "visual."),
            device=torch.device(device),
            dtype=torch.float32,
        )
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
        with _ieee_fp32_compute():
            return super().encode_images(
                images,
                device=device,
                dtype=dtype,
                max_chunk_images=max_chunk_images,
                max_chunk_patches=max_chunk_patches,
            )


class Glm5NextVisionSidecar(_FrozenGridVisionSidecar):
    """Frozen IEEE-FP32 HF ``Glm5NextVisionModel`` sidecar for GLM-5.3-Flash (NoPE).

    GLM-5.3-Flash uses NoPE (2D ``position_ids``, ``uses_mrope = False``) with
    ``Glm5NextImageProcessor`` (falling back to ``Glm5NextImageProcessorPil``
    when ``torchvision`` is unavailable).

    The 564M vision tower runs in IEEE-754 FP32 with block ``norm1``/``norm2``
    epsilon aligned to ``1e-6`` (matching vLLM's ``_VISION_RMS_NORM_EPS``) and
    casts only the final ``pooler_output`` back to the LM's ``dtype`` (BF16).
    Running in BF16 amplifies 1-ULP kernel/TP perturbations 30x-100x through
    ``blocks[13..23]`` (where activations reach ~211 before ``post_layernorm``),
    causing 0.03-0.14 embedding drift vs vLLM; IEEE-FP32 eliminates this drift
    across GPU SKUs, batch sizes, and TP configurations (<1 BF16 ULP, cos > 0.99999).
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
        super().__init__(
            model_type=self.model_type,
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
    ) -> Glm5NextVisionSidecar:
        import transformers

        del dtype  # Vision tower runs in IEEE FP32; encode_images casts outputs to caller dtype.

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
        vision_model = _load_and_freeze_vision_model(
            vision_cls,
            vision_config,
            model_name_or_path,
            key_prefixes=("model.visual.", "visual."),
            device=torch.device(device),
            dtype=torch.float32,
        )
        _align_glm5next_vision_block_norm_eps(
            vision_model, _GLM5_NEXT_BLOCK_RMS_NORM_EPS
        )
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
        with _ieee_fp32_compute():
            return super().encode_images(
                images,
                device=device,
                dtype=dtype,
                max_chunk_images=max_chunk_images,
                max_chunk_patches=max_chunk_patches,
            )


def _load_inkling2_vision_sidecar(
    model_name_or_path: str,
    *,
    hf_config: Any,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> VisionSidecar:
    from art.megatron.inkling2.vision import Inkling2VisionSidecar

    return Inkling2VisionSidecar.from_hf_pretrained(
        model_name_or_path,
        hf_config=hf_config,
        device=device,
        dtype=dtype,
    )


def _load_nemotron_omni_vision_sidecar(
    model_name_or_path: str,
    *,
    hf_config: Any,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> VisionSidecar:
    from art.megatron.nemotron_vision import NemotronOmniVisionSidecar

    return NemotronOmniVisionSidecar.from_hf_pretrained(
        model_name_or_path,
        hf_config=hf_config,
        device=device,
        dtype=dtype,
    )


register_vision_sidecar("gemma4", Gemma4VisionSidecar.from_hf_pretrained)
register_vision_sidecar("gemma4_unified", Gemma4UnifiedVisionSidecar.from_hf_pretrained)
register_vision_sidecar("qwen3_5", Qwen35VisionSidecar.from_hf_pretrained)
register_vision_sidecar("qwen3_5_moe", Qwen35VisionSidecar.from_hf_pretrained)
register_vision_sidecar("qwen4_moe", Qwen35VisionSidecar.from_hf_pretrained)
register_vision_sidecar("glm5_next", Glm5NextVisionSidecar.from_hf_pretrained)
register_vision_sidecar("inkling2", _load_inkling2_vision_sidecar)
register_vision_sidecar("inkling2_loop", _load_inkling2_vision_sidecar)
register_vision_sidecar("nemotron_h_omni", _load_nemotron_omni_vision_sidecar)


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


def __getattr__(name: str) -> Any:
    if name == "NemotronOmniVisionSidecar":
        from art.megatron.nemotron_vision import NemotronOmniVisionSidecar

        globals()[name] = NemotronOmniVisionSidecar
        return NemotronOmniVisionSidecar
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Gemma4VisionSidecar",
    "Gemma4UnifiedVisionSidecar",
    "packed_image_span_ids",
    "Glm5NextVisionSidecar",
    "ImageInput",
    "NemotronOmniVisionSidecar",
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
