"""CPU-safe PEFT / vLLM LoRA tensor conversion helpers for Inkling 2."""

from __future__ import annotations

import re
from typing import Any

import torch

from art.megatron.inkling2.spec import INKLING2_UNEMBED_KEY_PREFIX

_ART_MOE_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_PEFT_3D_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)
_COMPACT_INTERNAL_MOE_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts)\.(?P<kind>shared|stacked)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_UNEMBED_KEY_RE = re.compile(
    r"^base_model\.model\.model\.llm\.unembed\.(?P<lora>lora_[AB])\.weight$"
)

# (peft_proj, art_module, shared_outer_slot)
MOE_PROJECTION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("w1", "gate_proj", "lora_A"),
    ("w3", "up_proj", "lora_A"),
    ("w2", "down_proj", "lora_B"),
)
_REQUIRED_PEFT_SLOTS: tuple[tuple[str, str], ...] = tuple(
    (proj, lora) for proj, _, _ in MOE_PROJECTION_SPECS for lora in ("lora_A", "lora_B")
)


def _unpack_rank_major_expert_cols(
    tensor: torch.Tensor, *, num_experts: int, rank: int
) -> torch.Tensor:
    return (
        tensor.reshape(int(tensor.shape[0]), rank, num_experts)
        .permute(2, 0, 1)
        .contiguous()
    )


def _is_shared_outer(adapter_config: dict[str, Any]) -> bool:
    layout = adapter_config.get("art_lora_layout")
    if isinstance(layout, dict):
        return str(layout.get("expert", "shared_outer")) == "shared_outer"
    return True


def _canonicalize_unembed_key(key: str) -> str:
    match = _UNEMBED_KEY_RE.match(key)
    if match is None:
        return key
    return f"{INKLING2_UNEMBED_KEY_PREFIX}.{match.group('lora')}.weight"


def _unpack_peft_3d_moe_slots(
    slots: dict[tuple[str, str], torch.Tensor],
    *,
    prefix: str,
    adapter_config: dict[str, Any],
) -> tuple[dict[tuple[str, str], torch.Tensor], int]:
    """Validate and unpack 2D packed or 3D PEFT MoE LoRA slots into uniform 3D tensors."""
    missing = [s for s in _REQUIRED_PEFT_SLOTS if s not in slots]
    if missing:
        raise RuntimeError(
            f"Incomplete Inkling 2 MoE LoRA block for {prefix}: missing {missing}"
        )

    probe = slots[("w1", "lora_A")]
    if probe.ndim == 2:
        rank = int(adapter_config["r"])
        if rank <= 0:
            raise RuntimeError(f"Inkling 2 LoRA rank must be positive, got {rank}.")
        if int(probe.shape[0]) % rank != 0:
            raise RuntimeError(
                f"{prefix}: w1.lora_A rows {int(probe.shape[0])} not divisible by rank {rank}"
            )
        num_experts = int(probe.shape[0]) // rank
        unpacked: dict[tuple[str, str], torch.Tensor] = {}
        for proj, _, _ in MOE_PROJECTION_SPECS:
            a_ten = slots[(proj, "lora_A")]
            b_ten = slots[(proj, "lora_B")]
            if int(a_ten.shape[0]) != num_experts * rank:
                raise RuntimeError(
                    f"{prefix}: {proj}.lora_A rows {int(a_ten.shape[0])} != {num_experts * rank}"
                )
            unpacked[(proj, "lora_A")] = a_ten.reshape(
                num_experts, rank, int(a_ten.shape[1])
            )
            unpacked[(proj, "lora_B")] = _unpack_rank_major_expert_cols(
                b_ten, num_experts=num_experts, rank=rank
            )
        return unpacked, num_experts

    num_experts = max(int(slots[s].shape[0]) for s in _REQUIRED_PEFT_SLOTS)
    return dict(slots), num_experts


def inkling2_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert Inkling 2 ART internal LoRA tensors to ``shared_outer_v1`` 3D PEFT format."""
    shared_outer = _is_shared_outer(adapter_config)
    packed_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    per_expert_groups: dict[str, dict[int, dict[str, dict[str, torch.Tensor]]]] = {}
    used_keys: set[str] = set()

    for key, tensor in tensors.items():
        if (m_packed := _PEFT_3D_MOE_KEY_RE.match(key)) is not None:
            packed_groups.setdefault(m_packed.group("prefix"), {})[
                (m_packed.group("proj"), m_packed.group("lora"))
            ] = tensor
            used_keys.add(key)
        elif (m_expert := _ART_MOE_EXPERT_KEY_RE.match(key)) is not None:
            per_expert_groups.setdefault(m_expert.group("prefix"), {}).setdefault(
                int(m_expert.group("expert")), {}
            ).setdefault(m_expert.group("module"), {})[m_expert.group("lora")] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}

    for prefix, slots in packed_groups.items():
        unpacked, _ = _unpack_peft_3d_moe_slots(
            slots, prefix=prefix, adapter_config=adapter_config
        )
        for proj, _, shared_slot in MOE_PROJECTION_SPECS:
            for lora in ("lora_A", "lora_B"):
                ten = unpacked[(proj, lora)]
                if shared_outer and lora == shared_slot:
                    ten = ten[:1]
                transformed[f"{prefix}.{proj}.{lora}.weight"] = ten.contiguous()

    for prefix, experts in per_expert_groups.items():
        if prefix in packed_groups:
            raise RuntimeError(
                f"Conflicting packed and per-expert MoE LoRA tensors for {prefix}"
            )
        ordered_experts = sorted(experts)
        for proj, art_mod, shared_slot in MOE_PROJECTION_SPECS:
            for lora in ("lora_A", "lora_B"):
                try:
                    items = [
                        experts[e][art_mod][lora].contiguous() for e in ordered_experts
                    ]
                except KeyError as exc:
                    raise RuntimeError(
                        f"Incomplete Inkling 2 MoE LoRA block for {prefix}"
                    ) from exc
                out = (
                    items[0].unsqueeze(0)
                    if (shared_outer and lora == shared_slot)
                    else torch.stack(items, dim=0)
                )
                transformed[f"{prefix}.{proj}.{lora}.weight"] = out.contiguous()

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        out_key = _canonicalize_unembed_key(key)
        if out_key in transformed:
            raise RuntimeError(
                f"Duplicate Inkling 2 LoRA tensor after vLLM export: {out_key}"
            )
        transformed[out_key] = tensor

    return transformed, dict(adapter_config)


def inkling2_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Restore Inkling 2 PEFT / compact / vLLM LoRA tensors to ART per-expert keys."""
    peft_3d_groups: dict[str, dict[tuple[str, str], torch.Tensor]] = {}
    compact_groups: dict[str, dict[tuple[str, str, str], torch.Tensor]] = {}
    used_keys: set[str] = set()

    for key, tensor in tensors.items():
        if (m_3d := _PEFT_3D_MOE_KEY_RE.match(key)) is not None:
            peft_3d_groups.setdefault(m_3d.group("prefix"), {})[
                (m_3d.group("proj"), m_3d.group("lora"))
            ] = tensor
            used_keys.add(key)
        elif (m_compact := _COMPACT_INTERNAL_MOE_KEY_RE.match(key)) is not None:
            compact_groups.setdefault(m_compact.group("prefix"), {})[
                (
                    m_compact.group("kind"),
                    m_compact.group("module"),
                    m_compact.group("lora"),
                )
            ] = tensor
            used_keys.add(key)

    transformed: dict[str, torch.Tensor] = {}

    for prefix, slots in peft_3d_groups.items():
        unpacked, num_experts = _unpack_peft_3d_moe_slots(
            slots, prefix=prefix, adapter_config=adapter_config
        )
        for proj, art_mod, _ in MOE_PROJECTION_SPECS:
            for lora in ("lora_A", "lora_B"):
                ten = unpacked[(proj, lora)]
                is_broadcast = int(ten.shape[0]) == 1
                for expert in range(num_experts):
                    transformed[f"{prefix}.{expert}.{art_mod}.{lora}.weight"] = ten[
                        0 if is_broadcast else expert
                    ].contiguous()

    for prefix, slots in compact_groups.items():
        if prefix in peft_3d_groups:
            raise RuntimeError(
                f"Conflicting 3D PEFT and compact internal MoE LoRA tensors for {prefix}"
            )
        resolved: dict[tuple[str, str], tuple[torch.Tensor, bool]] = {}
        num_experts = 0
        for _, art_mod, shared_slot in MOE_PROJECTION_SPECS:
            for lora in ("lora_A", "lora_B"):
                is_shared = lora == shared_slot
                kind = "shared" if is_shared else "stacked"
                try:
                    ten = slots[(kind, art_mod, lora)]
                except KeyError as exc:
                    raise RuntimeError(
                        f"Incomplete Inkling 2 compact MoE LoRA block for {prefix}"
                    ) from exc
                if is_shared:
                    ten = (
                        ten.squeeze(0).contiguous()
                        if ten.ndim == 3
                        else ten.contiguous()
                    )
                else:
                    num_experts = max(num_experts, int(ten.shape[0]))
                resolved[(art_mod, lora)] = (ten, is_shared)
        for (art_mod, lora), (ten, is_shared) in resolved.items():
            for expert in range(num_experts):
                transformed[f"{prefix}.{expert}.{art_mod}.{lora}.weight"] = (
                    ten if is_shared else ten[expert].contiguous()
                )

    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        art_key = _canonicalize_unembed_key(key)
        if art_key in transformed:
            raise RuntimeError(
                f"Duplicate Inkling 2 LoRA tensor after vLLM import: {art_key}"
            )
        transformed[art_key] = tensor

    return transformed


__all__ = [
    "MOE_PROJECTION_SPECS",
    "inkling2_from_vllm_lora_tensors",
    "inkling2_to_vllm_lora_tensors",
]
