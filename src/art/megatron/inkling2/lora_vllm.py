from __future__ import annotations

import re
from typing import Any, NamedTuple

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


class MoeProjectionSpec(NamedTuple):
    peft_proj: str
    art_module: str
    shared_outer_slot: str


class _SlotSpec(NamedTuple):
    peft_proj: str
    art_module: str
    lora: str
    is_shared_outer: bool


MOE_PROJECTION_SPECS: tuple[MoeProjectionSpec, ...] = (
    MoeProjectionSpec("w1", "gate_proj", "lora_A"),
    MoeProjectionSpec("w3", "up_proj", "lora_A"),
    MoeProjectionSpec("w2", "down_proj", "lora_B"),
)
_SLOT_SPECS: tuple[_SlotSpec, ...] = tuple(
    _SlotSpec(spec.peft_proj, spec.art_module, lora, lora == spec.shared_outer_slot)
    for spec in MOE_PROJECTION_SPECS
    for lora in ("lora_A", "lora_B")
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
        return str(layout.get("expert", "")) == "shared_outer"
    return False


def _should_collapse_shared_slot(
    ten: torch.Tensor,
    *,
    shared_outer: bool,
    is_shared_slot: bool,
) -> bool:
    if not is_shared_slot or int(ten.shape[0]) <= 1:
        return False
    if shared_outer:
        return True
    return all(torch.equal(ten[0], ten[e]) for e in range(1, int(ten.shape[0])))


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
    required = tuple((proj, lora) for proj, _, lora, _ in _SLOT_SPECS)
    missing = [s for s in required if s not in slots]
    if missing:
        raise RuntimeError(
            f"Incomplete Inkling 2 MoE LoRA block for {prefix}: missing {missing}"
        )

    probe = slots[("w1", "lora_A")]
    if probe.ndim != 2:
        num_experts = max(int(slots[s].shape[0]) for s in required)
        return dict(slots), num_experts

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


def _export_packed_moe_group(
    out: dict[str, torch.Tensor],
    prefix: str,
    slots: dict[tuple[str, str], torch.Tensor],
    *,
    adapter_config: dict[str, Any],
    shared_outer: bool,
) -> None:
    unpacked, _ = _unpack_peft_3d_moe_slots(
        slots, prefix=prefix, adapter_config=adapter_config
    )
    for proj, _, lora, is_shared_slot in _SLOT_SPECS:
        ten = unpacked[(proj, lora)]
        if _should_collapse_shared_slot(
            ten, shared_outer=shared_outer, is_shared_slot=is_shared_slot
        ):
            ten = ten[:1]
        out[f"{prefix}.{proj}.{lora}.weight"] = ten.contiguous()


def _export_per_expert_moe_group(
    out: dict[str, torch.Tensor],
    prefix: str,
    experts: dict[int, dict[str, dict[str, torch.Tensor]]],
    *,
    shared_outer: bool,
) -> None:
    ordered_experts = sorted(experts)
    for proj, art_mod, lora, is_shared_slot in _SLOT_SPECS:
        try:
            items = [experts[e][art_mod][lora].contiguous() for e in ordered_experts]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete Inkling 2 MoE LoRA block for {prefix}"
            ) from exc
        should_collapse = is_shared_slot and (
            shared_outer or all(torch.equal(items[0], item) for item in items[1:])
        )
        merged = items[0].unsqueeze(0) if should_collapse else torch.stack(items, dim=0)
        out[f"{prefix}.{proj}.{lora}.weight"] = merged.contiguous()


def _import_peft_3d_moe_group(
    out: dict[str, torch.Tensor],
    prefix: str,
    slots: dict[tuple[str, str], torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> None:
    unpacked, num_experts = _unpack_peft_3d_moe_slots(
        slots, prefix=prefix, adapter_config=adapter_config
    )
    for proj, art_mod, lora, _ in _SLOT_SPECS:
        ten = unpacked[(proj, lora)]
        is_broadcast = int(ten.shape[0]) == 1
        for expert in range(num_experts):
            out[f"{prefix}.{expert}.{art_mod}.{lora}.weight"] = ten[
                0 if is_broadcast else expert
            ].contiguous()


def _import_compact_moe_group(
    out: dict[str, torch.Tensor],
    prefix: str,
    slots: dict[tuple[str, str, str], torch.Tensor],
) -> None:
    resolved: list[tuple[str, str, torch.Tensor, bool]] = []
    num_experts = 0
    for _, art_mod, lora, is_shared in _SLOT_SPECS:
        kind = "shared" if is_shared else "stacked"
        try:
            ten = slots[(kind, art_mod, lora)]
        except KeyError as exc:
            raise RuntimeError(
                f"Incomplete Inkling 2 compact MoE LoRA block for {prefix}"
            ) from exc
        if is_shared:
            ten = ten.squeeze(0).contiguous() if ten.ndim == 3 else ten.contiguous()
        else:
            num_experts = max(num_experts, int(ten.shape[0]))
        resolved.append((art_mod, lora, ten, is_shared))

    for art_mod, lora, ten, is_shared in resolved:
        for expert in range(num_experts):
            out[f"{prefix}.{expert}.{art_mod}.{lora}.weight"] = (
                ten if is_shared else ten[expert].contiguous()
            )


def _copy_passthrough_tensors(
    out: dict[str, torch.Tensor],
    tensors: dict[str, torch.Tensor],
    used_keys: set[str],
    *,
    direction: str,
) -> None:
    for key, tensor in tensors.items():
        if key in used_keys:
            continue
        out_key = _canonicalize_unembed_key(key)
        if out_key in out:
            raise RuntimeError(
                f"Duplicate Inkling 2 LoRA tensor after vLLM {direction}: {out_key}"
            )
        out[out_key] = tensor


def inkling2_to_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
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
        _export_packed_moe_group(
            transformed,
            prefix,
            slots,
            adapter_config=adapter_config,
            shared_outer=shared_outer,
        )
    for prefix, experts in per_expert_groups.items():
        if prefix in packed_groups:
            raise RuntimeError(
                f"Conflicting packed and per-expert MoE LoRA tensors for {prefix}"
            )
        _export_per_expert_moe_group(
            transformed, prefix, experts, shared_outer=shared_outer
        )
    _copy_passthrough_tensors(transformed, tensors, used_keys, direction="export")
    return transformed, dict(adapter_config)


def inkling2_from_vllm_lora_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    adapter_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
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
        _import_peft_3d_moe_group(
            transformed, prefix, slots, adapter_config=adapter_config
        )
    for prefix, slots in compact_groups.items():
        if prefix in peft_3d_groups:
            raise RuntimeError(
                f"Conflicting 3D PEFT and compact internal MoE LoRA tensors for {prefix}"
            )
        _import_compact_moe_group(transformed, prefix, slots)
    _copy_passthrough_tensors(transformed, tensors, used_keys, direction="import")
    return transformed


__all__ = [
    "MOE_PROJECTION_SPECS",
    "inkling2_from_vllm_lora_tensors",
    "inkling2_to_vllm_lora_tensors",
]
