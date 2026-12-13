"""Tinker LoRA contract, wrappers, and PEFT <-> Megatron codec for DeepSeek-V4.1-Flash.

Exact default Tinker LoRA contract (`108,821,760` trainable params per rank across
40 layers + `lm_head`, i.e., `3,482,296,320` params at `r=32`):
  - Attention (`40` layers, `1,013,760`/rank):
      * `wq_a` (`5120 -> 1280`): `6,400`/layer -> `256,000`/rank
      * `wkv`  (`5120 ->  512`): `5,632`/layer -> `225,280`/rank
      * `wo_b` (`8192 -> 5120`): `13,312`/layer -> `532,480`/rank
      * Opt-in (OFF by default): `wq_b` (`1280 -> 32768`), `wo_a` (`4096 -> 8192`)
  - Shared experts (`40` layers, `890,880`/rank):
      * `shared_experts.w1` (`5120 -> 2304`): `7,424`/layer -> `296,960`/rank
      * `shared_experts.w3` (`5120 -> 2304`): `7,424`/layer -> `296,960`/rank
      * `shared_experts.w2` (`2304 -> 5120`): `7,424`/layer -> `296,960`/rank
  - Routed experts (`40` layers x `384` experts, `shared_outer`, `fused_gate_up=False`,
    `106,782,720`/rank):
      * `experts.w1` (`gate_proj`): shared `A [1, r, 5120]` + `B [384, 2304, r]` -> `889,856`/layer
      * `experts.w3` (`up_proj`):   shared `A [1, r, 5120]` + `B [384, 2304, r]` -> `889,856`/layer
      * `experts.w2` (`down_proj`): `A [384, r, 2304]` + shared `B [1, 5120, r]` -> `889,856`/layer
      * MLP total (`shared + routed`): `107,673,600`/rank
  - Unembed (`134,400`/rank):
      * `lm_head` (`5120 -> 129280`): `134,400`/rank
  - Grand total: `1,013,760 + 107,673,600 + 134,400 = 108,821,760` params/rank!
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Mapping, Sequence, cast

import torch
from torch import Tensor, nn

from art.megatron.dsv41.mxfp4_experts import FrozenMxfp4GroupedLinear
from art.megatron.dsv41.spec import Dsv41Config

DSV41_DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "wq_a",
    "wkv",
    "wo_b",
    "w1",
    "w3",
    "down_proj",
    "experts",
    "lm_head",
)
DSV41_OPT_IN_TARGET_MODULES: tuple[str, ...] = ("wq_b", "wo_a")

# Target name aliases accepted in `target_modules` (e.g., HF-style names).
_TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "wq_a": ("wq_a", "q_a_proj"),
    "wq_b": ("wq_b", "q_b_proj"),
    "wkv": ("wkv", "kv_proj"),
    "wo_a": ("wo_a", "o_a_proj"),
    "wo_b": ("wo_b", "o_b_proj"),
    "w1": ("w1", "gate_proj"),
    "w3": ("w3", "up_proj"),
    "w2": ("w2", "down_proj"),
    "experts": ("experts",),
    "lm_head": ("lm_head", "output_layer"),
}

_ART_LAYER_PREFIX_TEXT = "base_model.model.model.layers."
_ART_LAYER_PREFIX_VL = "base_model.model.language_model.model.layers."
_ART_LM_HEAD_TEXT = "base_model.model.lm_head"
_ART_LM_HEAD_VL = "base_model.model.language_model.lm_head"
_PEFT_3D_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.(?:ffn|mlp)\.experts)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)
_PEFT_INDEXED_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.(?:ffn|mlp)\.experts\.\d+)\.(?P<proj>w1|w2|w3)\.(?P<lora>lora_[AB])\.weight$"
)
_ART_SPLIT_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.(?:ffn|mlp)\.experts)\.(?P<expert>\d+)\."
    r"(?P<module>gate_proj|up_proj|down_proj)\.(?P<lora>lora_[AB])\.weight$"
)
_VLLM_FUSED_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.*\.(?:ffn|mlp)\.experts)\."
    r"(?:(?P<base_layer>base_layer)\.)?(?P<lora>lora_[AB])\.weight$"
)


def _layer_prefix(layer_id: int, *, language_model_only: bool = True) -> str:
    base = _ART_LAYER_PREFIX_TEXT if language_model_only else _ART_LAYER_PREFIX_VL
    return f"{base}{layer_id}"


def _lm_head_prefix(*, language_model_only: bool = True) -> str:
    return _ART_LM_HEAD_TEXT if language_model_only else _ART_LM_HEAD_VL


def _canonicalize_dsv41_peft_key(key: str, *, language_model_only: bool = False) -> str:
    """Normalize internal/legacy module paths to canonical `vllm:v0.33.0` PEFT paths.

    Canonical paths (`DeepseekV41ForCausalLM` VL wrapper, which `vllm:v0.33.0`
    instantiates even under `--language-model-only`):
      - `attn.{wq_a,wkv,wo_b,wq_b,wo_a}` (maps legacy `self_attn.*`)
      - `ffn.shared_experts.{w1,w3,down_proj}` (maps legacy `mlp.shared_experts.*`,
        `gate_proj` -> `w1`, `up_proj` -> `w3`, `w2` -> `down_proj`)
      - `ffn.experts.{w1,w2,w3}` (maps legacy `mlp.experts.*`)
      - `lm_head` (prefixed with `language_model.` when `language_model_only=False`)
    """
    out = key.replace(".self_attn.", ".attn.")
    out = out.replace(".mlp.shared_experts.", ".ffn.shared_experts.")
    out = out.replace(
        ".ffn.shared_experts.gate_proj.lora_", ".ffn.shared_experts.w1.lora_"
    )
    out = out.replace(
        ".ffn.shared_experts.up_proj.lora_", ".ffn.shared_experts.w3.lora_"
    )
    out = out.replace(
        ".ffn.shared_experts.w2.lora_", ".ffn.shared_experts.down_proj.lora_"
    )
    out = out.replace(".mlp.experts.", ".ffn.experts.")
    if not language_model_only:
        if out.startswith(_ART_LAYER_PREFIX_TEXT):
            out = _ART_LAYER_PREFIX_VL + out[len(_ART_LAYER_PREFIX_TEXT) :]
        elif out.startswith(_ART_LM_HEAD_TEXT + "."):
            out = _ART_LM_HEAD_VL + out[len(_ART_LM_HEAD_TEXT) :]
    else:
        if out.startswith(_ART_LAYER_PREFIX_VL):
            out = _ART_LAYER_PREFIX_TEXT + out[len(_ART_LAYER_PREFIX_VL) :]
        elif out.startswith(_ART_LM_HEAD_VL + "."):
            out = _ART_LM_HEAD_TEXT + out[len(_ART_LM_HEAD_VL) :]
    return out


def _target_enabled(target_modules: set[str], canonical: str) -> bool:
    aliases = _TARGET_ALIASES[canonical]
    return any(name in target_modules for name in aliases)


def dsv41_expected_lora_param_count(
    config: Dsv41Config,
    *,
    rank: int = 1,
    target_modules: Sequence[str] = DSV41_DEFAULT_TARGET_MODULES,
    expert_layout: Literal["shared_outer", "per_expert"] = "shared_outer",
) -> dict[str, int]:
    """Compute exact LoRA parameter count breakdown for `Dsv41Config`."""
    targets = set(target_modules)
    L = config.num_hidden_layers
    D = config.hidden_size
    I = config.moe_intermediate_size
    E = config.n_routed_experts
    V = config.vocab_size
    r = int(rank)

    attn_per_layer = 0
    if _target_enabled(targets, "wq_a"):
        attn_per_layer += (D + config.q_lora_rank) * r
    if _target_enabled(targets, "wq_b"):
        attn_per_layer += (
            config.q_lora_rank + config.num_attention_heads * config.head_dim
        ) * r
    if _target_enabled(targets, "wkv"):
        attn_per_layer += (D + config.head_dim) * r
    if _target_enabled(targets, "wo_a"):
        attn_per_layer += (
            config.heads_per_o_group * config.head_dim + config.wo_b_in_features
        ) * r
    if _target_enabled(targets, "wo_b"):
        attn_per_layer += (config.wo_b_in_features + D) * r
    attn_total = L * attn_per_layer

    shared_per_layer = 0
    if _target_enabled(targets, "w1"):
        shared_per_layer += (D + I) * r
    if _target_enabled(targets, "w3"):
        shared_per_layer += (D + I) * r
    if _target_enabled(targets, "w2"):
        shared_per_layer += (I + D) * r
    shared_total = L * shared_per_layer

    routed_per_layer = 0
    if _target_enabled(targets, "experts"):
        if expert_layout == "shared_outer":
            # Separate shared A for w1 and w3 (fused_gate_up=False), shared B for w2.
            routed_w1 = (D + E * I) * r
            routed_w3 = (D + E * I) * r
            routed_w2 = (E * I + D) * r
        else:
            routed_w1 = E * (D + I) * r
            routed_w3 = E * (D + I) * r
            routed_w2 = E * (I + D) * r
        routed_per_layer = routed_w1 + routed_w3 + routed_w2
    routed_total = L * routed_per_layer

    unembed_total = (D + V) * r if _target_enabled(targets, "lm_head") else 0
    mlp_total = shared_total + routed_total
    return {
        "attn": attn_total,
        "shared_experts": shared_total,
        "routed_experts": routed_total,
        "mlp": mlp_total,
        "unembed": unembed_total,
        "total": attn_total + mlp_total + unembed_total,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA Modules (CPU/GPU standalone & parity testing on Dsv41Model)
# ---------------------------------------------------------------------------


class Dsv41LinearLoRA(nn.Module):
    """Standard 2D LoRA adapter (`A: [r, in]`, `B: [out, r]`) matching PEFT conventions."""

    def __init__(
        self,
        *,
        adapter_model_prefix: str,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.adapter_model_prefix = adapter_model_prefix
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), dtype=dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        h = torch.matmul(x, self.lora_A.t())
        out = torch.matmul(h, self.lora_B.t())
        return out if self.scale == 1.0 else out * self.scale


class Dsv41GroupedWoALoRA(nn.Module):
    """Opt-in grouped LoRA adapter for `wo_a` (`[B, S, G, d_in]` -> `[B, S, G, o_rank]`)."""

    def __init__(
        self,
        *,
        adapter_model_prefix: str,
        in_features: int,
        o_groups: int,
        o_lora_rank: int,
        rank: int,
        alpha: float = 32.0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.adapter_model_prefix = adapter_model_prefix
        self.o_groups = int(o_groups)
        self.o_lora_rank = int(o_lora_rank)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, int(in_features)), dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                (self.o_groups * self.o_lora_rank, self.rank),
                dtype=dtype,
                device=device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, S, G, in_features]
        h = torch.matmul(x, self.lora_A.t())  # [B, S, G, r]
        b_view = self.lora_B.view(self.o_groups, self.o_lora_rank, self.rank)
        out = torch.einsum("bsgr,gor->bsgo", h, b_view)
        return out if self.scale == 1.0 else out * self.scale


class _GroupedFC1LoRAAddFn(torch.autograd.Function):
    """In-place low-rank FC1 LoRA addition onto fresh `base_out` (zero `[N, 2H]` copies)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        base_out: Tensor,
        h1_all: Tensor,
        h3_all: Tensor,
        w1_B: Tensor,
        w3_B: Tensor,
        counts: tuple[int, ...],
        scale: float,
    ) -> Tensor:
        ctx.mark_dirty(base_out)
        half = base_out.shape[-1] // 2
        dtype = base_out.dtype
        h1_c = h1_all.to(dtype)
        h3_c = h3_all.to(dtype)
        w1_c = w1_B.to(dtype)
        w3_c = w3_B.to(dtype)
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            base_out[offset:end, :half].addmm_(
                h1_c[offset:end], w1_c[e].t(), alpha=scale
            )
            base_out[offset:end, half:].addmm_(
                h3_c[offset:end], w3_c[e].t(), alpha=scale
            )
            offset = end
        ctx.save_for_backward(h1_all, h3_all, w1_B, w3_B)
        ctx.counts = counts
        ctx.scale = scale
        return base_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out: Tensor = grad_outputs[0]
        h1_all, h3_all, w1_B, w3_B = ctx.saved_tensors
        counts: tuple[int, ...] = ctx.counts
        scale: float = ctx.scale
        half = grad_out.shape[-1] // 2
        g_dtype = grad_out.dtype

        gh1 = torch.empty_like(h1_all) if ctx.needs_input_grad[1] else None
        gh3 = torch.empty_like(h3_all) if ctx.needs_input_grad[2] else None
        gw1_B = torch.zeros_like(w1_B) if ctx.needs_input_grad[3] else None
        gw3_B = torch.zeros_like(w3_B) if ctx.needs_input_grad[4] else None

        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            g_g = grad_out[offset:end, :half]
            g_u = grad_out[offset:end, half:]
            if gh1 is not None:
                v = torch.matmul(g_g, w1_B[e].to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gh1[offset:end] = v.to(gh1.dtype)
            if gh3 is not None:
                v = torch.matmul(g_u, w3_B[e].to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gh3[offset:end] = v.to(gh3.dtype)
            if gw1_B is not None:
                v = torch.matmul(g_g.t(), h1_all[offset:end].to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gw1_B[e] = v.to(gw1_B.dtype)
            if gw3_B is not None:
                v = torch.matmul(g_u.t(), h3_all[offset:end].to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gw3_B[e] = v.to(gw3_B.dtype)
            offset = end
        return grad_out, gh1, gh3, gw1_B, gw3_B, None, None


class _GroupedFC2LoRAAddFn(torch.autograd.Function):
    """In-place low-rank FC2 LoRA addition onto fresh `base_out` (zero `[N, D]` copies)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        base_out: Tensor,
        h2_all: Tensor,
        w2_B: Tensor,
        counts: tuple[int, ...],
        scale: float,
        shared_b: bool,
    ) -> Tensor:
        ctx.mark_dirty(base_out)
        dtype = base_out.dtype
        h2_c = h2_all.to(dtype)
        w2_c = w2_B.to(dtype)
        if shared_b:
            base_out.addmm_(h2_c, w2_c[0].t(), alpha=scale)
        else:
            offset = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = offset + cnt
                base_out[offset:end].addmm_(h2_c[offset:end], w2_c[e].t(), alpha=scale)
                offset = end
        ctx.save_for_backward(h2_all, w2_B)
        ctx.counts = counts
        ctx.scale = scale
        ctx.shared_b = shared_b
        return base_out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
        grad_out: Tensor = grad_outputs[0]
        h2_all, w2_B = ctx.saved_tensors
        counts: tuple[int, ...] = ctx.counts
        scale: float = ctx.scale
        shared_b: bool = ctx.shared_b
        g_dtype = grad_out.dtype

        gh2 = torch.empty_like(h2_all) if ctx.needs_input_grad[1] else None
        gw2_B = torch.zeros_like(w2_B) if ctx.needs_input_grad[2] else None

        if shared_b:
            if gh2 is not None:
                v = torch.matmul(grad_out, w2_B[0].to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gh2.copy_(v.to(gh2.dtype))
            if gw2_B is not None:
                v = torch.matmul(grad_out.t(), h2_all.to(g_dtype))
                if scale != 1.0:
                    v = v * scale
                gw2_B[0].copy_(v.to(gw2_B.dtype))
        else:
            offset = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = offset + cnt
                g_e = grad_out[offset:end]
                if gh2 is not None:
                    v = torch.matmul(g_e, w2_B[e].to(g_dtype))
                    if scale != 1.0:
                        v = v * scale
                    gh2[offset:end] = v.to(gh2.dtype)
                if gw2_B is not None:
                    v = torch.matmul(g_e.t(), h2_all[offset:end].to(g_dtype))
                    if scale != 1.0:
                        v = v * scale
                    gw2_B[e] = v.to(gw2_B.dtype)
                offset = end
        return grad_out, gh2, gw2_B, None, None, None


class Dsv41SharedOuterExpertFC1LoRA(nn.Module):
    """Wraps `FrozenMxfp4ColumnParallelGroupedLinear` with separate `w1` & `w3` shared-A LoRA.

    Matches Megatron's `MLPExpertsLinearFC1LoRA(fused_gate_up=False,
    lora_layout=LoraLayout(expert="shared_outer"))` parameter shapes bit-for-bit:
      - `w1` (`gate_proj`): `w1_A [1, r, D]` (shared), `w1_B [E_local, I, r]`
      - `w3` (`up_proj`):   `w3_A [1, r, D]` (shared), `w3_B [E_local, I, r]`
    """

    def __init__(
        self,
        *,
        adapter_model_prefix: str,
        linear_fc1: FrozenMxfp4GroupedLinear,
        num_local_experts: int,
        rank: int,
        alpha: float = 32.0,
        expert_layout: Literal["shared_outer", "per_expert"] = "shared_outer",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.adapter_model_prefix = adapter_model_prefix
        self.linear_fc1 = linear_fc1
        self.num_local_experts = int(num_local_experts)
        self.in_features = int(linear_fc1.input_size)
        self.half_out = int(linear_fc1.output_size) // 2
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.expert_layout = expert_layout

        a_outer = 1 if expert_layout == "shared_outer" else self.num_local_experts
        self.w1_A = nn.Parameter(
            torch.empty(
                (a_outer, self.rank, self.in_features), dtype=dtype, device=device
            )
        )
        self.w1_B = nn.Parameter(
            torch.zeros(
                (self.num_local_experts, self.half_out, self.rank),
                dtype=dtype,
                device=device,
            )
        )
        self.w3_A = nn.Parameter(
            torch.empty(
                (a_outer, self.rank, self.in_features), dtype=dtype, device=device
            )
        )
        self.w3_B = nn.Parameter(
            torch.zeros(
                (self.num_local_experts, self.half_out, self.rank),
                dtype=dtype,
                device=device,
            )
        )
        nn.init.kaiming_uniform_(self.w1_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w3_A, a=math.sqrt(5))

    def forward(
        self,
        x: Tensor,
        tokens_per_expert: list[int] | Tensor,
    ) -> tuple[Tensor, None]:
        base_out, _ = self.linear_fc1(x, tokens_per_expert)
        if x.shape[0] == 0:
            return base_out, None
        counts = tuple(
            int(v)
            for v in (
                tokens_per_expert.tolist()
                if isinstance(tokens_per_expert, Tensor)
                else tokens_per_expert
            )
        )
        if not any(counts):
            return base_out, None
        if self.expert_layout == "shared_outer":
            h1_all = torch.matmul(x, self.w1_A[0].t())  # [N, r]
            h3_all = torch.matmul(x, self.w3_A[0].t())  # [N, r]
        else:
            x_splits = x.split(counts, dim=0)
            h1_parts: list[Tensor] = []
            h3_parts: list[Tensor] = []
            for e, chunk in enumerate(x_splits):
                if chunk.shape[0] == 0:
                    continue
                h1_parts.append(torch.matmul(chunk, self.w1_A[e].t()))
                h3_parts.append(torch.matmul(chunk, self.w3_A[e].t()))
            h1_all = torch.cat(h1_parts, dim=0)
            h3_all = torch.cat(h3_parts, dim=0)
        out = cast(
            Tensor,
            _GroupedFC1LoRAAddFn.apply(
                base_out,
                h1_all,
                h3_all,
                self.w1_B,
                self.w3_B,
                counts,
                self.scale,
            ),
        )
        return out, None


class Dsv41SharedOuterExpertFC2LoRA(nn.Module):
    """Wraps `FrozenMxfp4RowParallelGroupedLinear` with `w2` shared-B LoRA.

    Matches Megatron's `MLPExpertsLinearFC2LoRA(lora_layout=LoraLayout(expert="shared_outer"))`:
      - `w2` (`down_proj`): `w2_A [E_local, r, I]`, `w2_B [1, D, r]` (shared)
    """

    def __init__(
        self,
        *,
        adapter_model_prefix: str,
        linear_fc2: FrozenMxfp4GroupedLinear,
        num_local_experts: int,
        rank: int,
        alpha: float = 32.0,
        expert_layout: Literal["shared_outer", "per_expert"] = "shared_outer",
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.adapter_model_prefix = adapter_model_prefix
        self.linear_fc2 = linear_fc2
        self.num_local_experts = int(num_local_experts)
        self.in_features = int(linear_fc2.input_size)
        self.out_features = int(linear_fc2.output_size)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.expert_layout = expert_layout

        b_outer = 1 if expert_layout == "shared_outer" else self.num_local_experts
        self.w2_A = nn.Parameter(
            torch.empty(
                (self.num_local_experts, self.rank, self.in_features),
                dtype=dtype,
                device=device,
            )
        )
        self.w2_B = nn.Parameter(
            torch.zeros(
                (b_outer, self.out_features, self.rank), dtype=dtype, device=device
            )
        )
        nn.init.kaiming_uniform_(self.w2_A, a=math.sqrt(5))

    def forward(
        self,
        x: Tensor,
        tokens_per_expert: list[int] | Tensor,
    ) -> tuple[Tensor, None]:
        base_out, _ = self.linear_fc2(x, tokens_per_expert)
        if x.shape[0] == 0:
            return base_out, None
        counts = tuple(
            int(v)
            for v in (
                tokens_per_expert.tolist()
                if isinstance(tokens_per_expert, Tensor)
                else tokens_per_expert
            )
        )
        if not any(counts):
            return base_out, None
        x_splits = x.split(counts, dim=0)
        h_parts: list[Tensor] = []
        for e, chunk in enumerate(x_splits):
            if chunk.shape[0] == 0:
                continue
            h_parts.append(torch.matmul(chunk, self.w2_A[e].t()))
        if not h_parts:
            return base_out, None
        h2_all = torch.cat(h_parts, dim=0)
        out = cast(
            Tensor,
            _GroupedFC2LoRAAddFn.apply(
                base_out,
                h2_all,
                self.w2_B,
                counts,
                self.scale,
                self.expert_layout == "shared_outer",
            ),
        )
        return out, None


def apply_dsv41_model_lora(
    model: Any,
    *,
    rank: int = 32,
    alpha: float = 32.0,
    target_modules: Sequence[str] = DSV41_DEFAULT_TARGET_MODULES,
    expert_layout: Literal["shared_outer", "per_expert"] = "shared_outer",
    freeze_base: bool = True,
    language_model_only: bool = True,
) -> list[nn.Parameter]:
    """Attach DeepSeek-V4.1 Tinker LoRA adapters to a `Dsv41Model` instance.

    Returns the list of newly attached trainable LoRA parameters.
    """
    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    targets = set(target_modules)
    trainable: list[nn.Parameter] = []

    for layer in model.layers:
        layer_id = int(layer.layer_id)
        layer_prefix = _layer_prefix(layer_id, language_model_only=language_model_only)
        attn = layer.self_attention
        dtype = attn.wq_a.weight.dtype
        device = attn.wq_a.weight.device

        # Attention LoRA sites (defaults: wq_a, wkv, wo_b; opt-in: wq_b, wo_a).
        if _target_enabled(targets, "wq_a"):
            mod = Dsv41LinearLoRA(
                adapter_model_prefix=f"{layer_prefix}.attn.wq_a",
                in_features=attn.dim,
                out_features=attn.q_lora_rank,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            attn.wq_a_lora = mod
            trainable.extend(mod.parameters())
        if _target_enabled(targets, "wq_b"):
            mod = Dsv41LinearLoRA(
                adapter_model_prefix=f"{layer_prefix}.attn.wq_b",
                in_features=attn.q_lora_rank,
                out_features=attn.n_heads * attn.head_dim,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            attn.wq_b_lora = mod
            trainable.extend(mod.parameters())
        if _target_enabled(targets, "wkv"):
            mod = Dsv41LinearLoRA(
                adapter_model_prefix=f"{layer_prefix}.attn.wkv",
                in_features=attn.dim,
                out_features=attn.head_dim,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            attn.wkv_lora = mod
            trainable.extend(mod.parameters())
        if _target_enabled(targets, "wo_a"):
            mod_g = Dsv41GroupedWoALoRA(
                adapter_model_prefix=f"{layer_prefix}.attn.wo_a",
                in_features=attn.heads_per_group * attn.head_dim,
                o_groups=attn.o_groups,
                o_lora_rank=attn.o_lora_rank,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            attn.wo_a_lora = mod_g
            trainable.extend(mod_g.parameters())
        if _target_enabled(targets, "wo_b"):
            mod = Dsv41LinearLoRA(
                adapter_model_prefix=f"{layer_prefix}.attn.wo_b",
                in_features=attn.o_groups * attn.o_lora_rank,
                out_features=attn.dim,
                rank=rank,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            attn.wo_b_lora = mod
            trainable.extend(mod.parameters())

        # Shared expert LoRA sites (w1, w3, down_proj; vLLM renames w2 -> down_proj).
        shared = layer.mlp.shared_experts
        for proj_name, peft_name, attr_name in (
            ("w1", "w1", "w1_lora"),
            ("w3", "w3", "w3_lora"),
            ("w2", "down_proj", "w2_lora"),
        ):
            if _target_enabled(targets, proj_name):
                lin = getattr(shared, proj_name)
                mod = Dsv41LinearLoRA(
                    adapter_model_prefix=(
                        f"{layer_prefix}.ffn.shared_experts.{peft_name}"
                    ),
                    in_features=int(lin.weight.shape[1]),
                    out_features=int(lin.weight.shape[0]),
                    rank=rank,
                    alpha=alpha,
                    dtype=lin.weight.dtype,
                    device=lin.weight.device,
                )
                setattr(shared, attr_name, mod)
                trainable.extend(mod.parameters())

        # Routed experts (`shared_outer`, separate `w1` & `w3` shared A + `w2` shared B).
        if _target_enabled(targets, "experts"):
            experts = layer.mlp.experts
            fc1 = cast(FrozenMxfp4GroupedLinear, experts.linear_fc1)
            fc2 = cast(FrozenMxfp4GroupedLinear, experts.linear_fc2)
            fc1_lora = Dsv41SharedOuterExpertFC1LoRA(
                adapter_model_prefix=f"{layer_prefix}.ffn.experts",
                linear_fc1=fc1,
                num_local_experts=experts.num_local_experts,
                rank=rank,
                alpha=alpha,
                expert_layout=expert_layout,
                dtype=dtype,
                device=device,
            )
            fc2_lora = Dsv41SharedOuterExpertFC2LoRA(
                adapter_model_prefix=f"{layer_prefix}.ffn.experts",
                linear_fc2=fc2,
                num_local_experts=experts.num_local_experts,
                rank=rank,
                alpha=alpha,
                expert_layout=expert_layout,
                dtype=dtype,
                device=device,
            )
            experts.linear_fc1 = fc1_lora
            experts.linear_fc2 = fc2_lora
            trainable.extend(fc1_lora.parameters())
            trainable.extend(fc2_lora.parameters())

    # Unembed (`lm_head`).
    if _target_enabled(targets, "lm_head") and hasattr(model, "output_layer"):
        out_lin = model.output_layer
        lm_mod = Dsv41LinearLoRA(
            adapter_model_prefix=_lm_head_prefix(
                language_model_only=language_model_only
            ),
            in_features=int(out_lin.weight.shape[1]),
            out_features=int(out_lin.weight.shape[0]),
            rank=rank,
            alpha=alpha,
            dtype=out_lin.weight.dtype,
            device=out_lin.weight.device,
        )
        model.lm_head_lora = lm_mod
        trainable.extend(lm_mod.parameters())

    return trainable


def export_dsv41_model_lora_state_dict(model: Any) -> dict[str, Tensor]:
    """Export canonical PEFT state dict from a `Dsv41Model` with LoRA attached."""
    tensors: dict[str, Tensor] = {}
    for module in model.modules():
        if isinstance(module, (Dsv41LinearLoRA, Dsv41GroupedWoALoRA)):
            p = module.adapter_model_prefix
            tensors[f"{p}.lora_A.weight"] = module.lora_A.detach().clone()
            tensors[f"{p}.lora_B.weight"] = module.lora_B.detach().clone()
        elif isinstance(module, Dsv41SharedOuterExpertFC1LoRA):
            p = module.adapter_model_prefix
            tensors[f"{p}.w1.lora_A.weight"] = module.w1_A.detach().clone()
            tensors[f"{p}.w1.lora_B.weight"] = module.w1_B.detach().clone()
            tensors[f"{p}.w3.lora_A.weight"] = module.w3_A.detach().clone()
            tensors[f"{p}.w3.lora_B.weight"] = module.w3_B.detach().clone()
        elif isinstance(module, Dsv41SharedOuterExpertFC2LoRA):
            p = module.adapter_model_prefix
            tensors[f"{p}.w2.lora_A.weight"] = module.w2_A.detach().clone()
            tensors[f"{p}.w2.lora_B.weight"] = module.w2_B.detach().clone()
    return _vllm_expert_tensors(tensors)


# ---------------------------------------------------------------------------
# Megatron Model Chunk LoRA Attachment (on GPU pods with `megatron.core`)
# ---------------------------------------------------------------------------


def apply_dsv41_megatron_lora(
    model_chunks: Sequence[Any],
    provider: Any,
    *,
    target_modules: set[str],
    rank: int,
    alpha: int = 32,
    lora_layout: Any = None,
    language_model_only: bool = True,
) -> None:
    """Attach ART Megatron `LoRA` modules across `Dsv41` Megatron model chunks.

    Uses `LoraLayout(expert="shared_outer")` and `MLPExpertsLinearFC1LoRA(
    fused_gate_up=False)` so routed experts have separate `w1`/`w3` shared `A`
    (`[1, 5120, r]`) and `w2` shared `B` (`[1, r, 5120]`), yielding the exact
    `108,821,760` params/rank Tinker contract!

    Internal ART module prefixes default to `base_model.model.model.layers.*` /
    `base_model.model.lm_head` (translated to `language_model.*` on vLLM export
    by `dsv41_to_vllm_lora_tensors` and Stark's `peft_codec.py`).
    """
    from art.megatron.lora import (
        GRAD_SYNC_OP_SUM,
        TP_DEFAULT_GRAD_SYNC_DOMAIN,
        LoRA,
        LoraLayout,
        LoRAParallelSpec,
        MLPExpertsLinearFC1LoRA,
        MLPExpertsLinearFC2LoRA,
        SharedExpertsLinearFC1LoRA,
        SharedExpertsLinearFC2LoRA,
        _bind_expert_lora_layout,
        _unwrap_attr,
    )

    layout = lora_layout or LoraLayout(expert="shared_outer")
    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        lang = getattr(root, "language_model", root)
        decoder = getattr(lang, "decoder", lang)
        layers = getattr(decoder, "layers", ())

        for layer in layers:
            layer_id = int(
                getattr(layer, "layer_id", getattr(layer, "layer_number", 1) - 1)
            )
            layer_prefix = _layer_prefix(
                layer_id, language_model_only=language_model_only
            )
            attn = layer.self_attention
            parallel = LoRAParallelSpec(
                grad_sync_domain=TP_DEFAULT_GRAD_SYNC_DOMAIN,
                grad_sync_op=GRAD_SYNC_OP_SUM,
            )

            def _make_lora(prefix: str, weight: Tensor) -> LoRA:
                return LoRA(
                    adapter_model_prefix=prefix,
                    in_features=int(weight.shape[1]),
                    out_features=int(weight.shape[0]),
                    rank=rank,
                    alpha=alpha,
                    dtype=weight.dtype,
                    device=weight.device,
                    a_parallel_spec=parallel,
                    b_parallel_spec=parallel,
                    allreduce=True,
                    lora_layout=layout,
                )

            if _target_enabled(target_modules, "wq_a"):
                attn.wq_a_lora = _make_lora(
                    f"{layer_prefix}.attn.wq_a", attn.wq_a.weight
                )
            if _target_enabled(target_modules, "wq_b"):
                attn.wq_b_lora = _make_lora(
                    f"{layer_prefix}.attn.wq_b", attn.wq_b.weight
                )
            if _target_enabled(target_modules, "wkv"):
                attn.wkv_lora = _make_lora(f"{layer_prefix}.attn.wkv", attn.wkv.weight)
            if _target_enabled(target_modules, "wo_a"):
                attn.wo_a_lora = Dsv41GroupedWoALoRA(
                    adapter_model_prefix=f"{layer_prefix}.attn.wo_a",
                    in_features=attn.heads_per_group * attn.head_dim,
                    o_groups=attn.o_groups,
                    o_lora_rank=attn.o_lora_rank,
                    rank=rank,
                    alpha=alpha,
                    dtype=attn.wo_a.weight.dtype,
                    device=attn.wo_a.weight.device,
                )
            if _target_enabled(target_modules, "wo_b"):
                attn.wo_b_lora = _make_lora(
                    f"{layer_prefix}.attn.wo_b", attn.wo_b.weight
                )

            # Shared experts: support both Megatron SharedExpertMLP (`linear_fc1`/`linear_fc2`)
            # and standalone `Dsv41SharedExpertMLP` (`w1`/`w3`/`w2`).
            shared = getattr(layer.mlp, "shared_experts", None)
            if shared is not None:
                if hasattr(shared, "linear_fc1") and hasattr(shared, "linear_fc2"):
                    shared_prefix = f"{layer_prefix}.ffn.shared_experts"
                    if _target_enabled(target_modules, "w1") or _target_enabled(
                        target_modules, "w3"
                    ):
                        fc1_base = _unwrap_attr(
                            shared.linear_fc1,
                            "linear_fc1",
                            (nn.Module,),
                        )
                        sh_fc1_lora = SharedExpertsLinearFC1LoRA(
                            adapter_model_prefix=shared_prefix,
                            linear_fc1=fc1_base,
                            rank=rank,
                            alpha=alpha,
                        )
                        sh_fc1_lora.gate_lora.adapter_model_prefix = (
                            f"{shared_prefix}.w1"
                        )
                        sh_fc1_lora.up_lora.adapter_model_prefix = f"{shared_prefix}.w3"
                        shared.linear_fc1 = sh_fc1_lora
                    if _target_enabled(target_modules, "w2"):
                        fc2_base = _unwrap_attr(
                            shared.linear_fc2,
                            "linear_fc2",
                            (nn.Module,),
                        )
                        shared.linear_fc2 = SharedExpertsLinearFC2LoRA(
                            adapter_model_prefix=shared_prefix,
                            linear_fc2=fc2_base,
                            rank=rank,
                            alpha=alpha,
                            provider=provider,
                        )
                else:
                    for proj, peft_name, attr in (
                        ("w1", "w1", "w1_lora"),
                        ("w3", "w3", "w3_lora"),
                        ("w2", "down_proj", "w2_lora"),
                    ):
                        if _target_enabled(target_modules, proj):
                            lin = getattr(shared, proj)
                            setattr(
                                shared,
                                attr,
                                _make_lora(
                                    f"{layer_prefix}.ffn.shared_experts.{peft_name}",
                                    lin.weight,
                                ),
                            )

            if _target_enabled(target_modules, "experts"):
                experts = layer.mlp.experts
                fc1_base = _unwrap_attr(
                    experts.linear_fc1,
                    "linear_fc1",
                    (FrozenMxfp4GroupedLinear, nn.Module),
                )
                fc2_base = _unwrap_attr(
                    experts.linear_fc2,
                    "linear_fc2",
                    (FrozenMxfp4GroupedLinear, nn.Module),
                )
                fc1_lora = MLPExpertsLinearFC1LoRA(
                    adapter_model_prefix=f"{layer_prefix}.ffn.experts",
                    linear_fc1=fc1_base,
                    rank=rank,
                    alpha=alpha,
                    num_local_experts=experts.num_local_experts,
                    fused_gate_up=False,
                    lora_layout=layout,
                )
                fc2_lora = MLPExpertsLinearFC2LoRA(
                    adapter_model_prefix=f"{layer_prefix}.ffn.experts",
                    linear_fc2=fc2_base,
                    rank=rank,
                    alpha=alpha,
                    num_local_experts=experts.num_local_experts,
                    lora_layout=layout,
                )
                experts.linear_fc1 = fc1_lora
                experts.linear_fc2 = fc2_lora
                _bind_expert_lora_layout(
                    experts, fc1_lora.gate_lora, fc1_lora.up_lora, fc2_lora.lora
                )

    if _target_enabled(target_modules, "lm_head"):
        from art.megatron.lm_head_lora import apply_lm_head_lora

        apply_lm_head_lora(
            model_chunks,
            rank=rank,
            alpha=alpha,
            lora_layout=layout,
            adapter_model_prefix=_lm_head_prefix(
                language_model_only=language_model_only
            ),
        )

    for chunk in model_chunks:
        for module in chunk.modules():
            if isinstance(module, LoRA):
                module.lora_layout = layout


def add_dsv41_adapter_weights_by_base(
    model_chunks: Sequence[Any],
) -> dict[str, list[Any]]:
    """Export all 7 DeepSeek-V4.1 LoRA families for ART's `weights/adapter_export.py`."""
    from art.megatron.weights.adapter_export import (
        _simple_adapter_weight,
        add_grouped_moe_adapter_weights,
        add_shared_experts_adapter_weights,
        layer_base_prefix,
    )

    result: dict[str, list[Any]] = {}
    for chunk in model_chunks:
        root = chunk
        while hasattr(root, "module"):
            root = root.module
        lang = getattr(root, "language_model", root)
        decoder = getattr(lang, "decoder", lang)
        layers = getattr(decoder, "layers", ())

        for layer in layers:
            prefix = layer_base_prefix(layer)
            attn = getattr(layer, "self_attention", None)
            if attn is not None:
                attn_prefix = f"{prefix}.self_attention"
                for attr, base_name in (
                    ("wq_a_lora", "wq_a"),
                    ("wq_b_lora", "wq_b"),
                    ("wkv_lora", "wkv"),
                    ("wo_a_lora", "wo_a"),
                    ("wo_b_lora", "wo_b"),
                ):
                    lora = getattr(attn, attr, None)
                    if lora is not None:
                        bp = f"{attn_prefix}.{base_name}"
                        result[f"{bp}.weight"] = [_simple_adapter_weight(bp, lora)]

            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                experts = getattr(mlp, "experts", None)
                if experts is not None:
                    add_grouped_moe_adapter_weights(
                        result, layer_prefix=prefix, experts=experts
                    )
                shared = getattr(mlp, "shared_experts", None)
                if shared is not None:
                    if hasattr(shared, "linear_fc1") or hasattr(shared, "linear_fc2"):
                        add_shared_experts_adapter_weights(
                            result, layer_prefix=prefix, shared_experts=shared
                        )
                    else:
                        sh_prefix = f"{prefix}.mlp.shared_experts"
                        for attr, base_name in (
                            ("w1_lora", "w1"),
                            ("w3_lora", "w3"),
                            ("w2_lora", "w2"),
                        ):
                            lora = getattr(shared, attr, None)
                            if lora is not None:
                                bp = f"{sh_prefix}.{base_name}"
                                result[f"{bp}.weight"] = [
                                    _simple_adapter_weight(bp, lora)
                                ]

        output_layer = getattr(lang, "output_layer", None)
        if output_layer is not None:
            lm_lora = getattr(output_layer, "lm_head_lora", None) or getattr(
                output_layer, "_stark_unembed", None
            )
            if lm_lora is not None:
                result["output_layer.weight"] = [
                    _simple_adapter_weight("output_layer", lm_lora)
                ]
    return result


# ---------------------------------------------------------------------------
# PEFT <-> ART Megatron Codec (stacked or indexed PEFT <-> per-expert ART keys)
# ---------------------------------------------------------------------------


def _vllm_expert_tensors(
    tensors: dict[str, Tensor], *, layout: str | None = None
) -> dict[str, Tensor]:
    # vLLM accepts stacked w1/w2/w3 only in shared mode, where it keeps
    # expert zero's outer factors. Independent experts need indexed keys
    # for the whole adapter, including layers whose factors happen to match.
    slots = {
        key: match
        for key in tensors
        if (match := _PEFT_3D_EXPERT_KEY_RE.match(key)) is not None
    }
    indexed = layout == "per_expert"
    counts: dict[str, int] = {}
    for key, match in slots.items():
        factor = tensors[key]
        if factor.ndim != 3:
            raise ValueError(f"{key}: expected a 3D expert LoRA tensor")
        outer = key.endswith(
            ("w1.lora_A.weight", "w3.lora_A.weight", "w2.lora_B.weight")
        )
        count = factor.shape[0]
        if outer and count == 1:
            continue
        if count < 1 or counts.setdefault(match["prefix"], count) != count:
            raise ValueError(f"{key}: inconsistent expert count")
        if outer:
            if layout == "shared_outer":
                if not torch.equal(factor, factor[:1].expand_as(factor)):
                    raise ValueError(
                        f"{key}: distinct factors in a shared_outer adapter"
                    )
                tensors[key] = factor[:1]
            else:
                indexed = True
    if indexed:
        for key, match in slots.items():
            prefix = match["prefix"]
            factor = tensors.pop(key)
            for expert, value in enumerate(
                factor.expand(counts[prefix], -1, -1).unbind()
            ):
                tensors[f"{prefix}.{expert}.{match['proj']}.{match['lora']}.weight"] = (
                    value
                )
    return tensors


def dsv41_to_vllm_lora_tensors(
    tensors: Mapping[str, Tensor],
    *,
    adapter_config: Mapping[str, Any],
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Convert ART internal LoRA tensors to PEFT tensors for Stark/vLLM.

    Canonical `vllm:v0.33.0` (`DeepseekV41ForCausalLM` VL wrapper, which vLLM
    instantiates even under `--language-model-only`) paths:
      - Attention: `language_model.model.layers.{i}.attn.{wq_a,wkv,wo_b}` (opt-in `wq_b`, `wo_a`)
      - Shared experts: `language_model.model.layers.{i}.ffn.shared_experts.{w1,w3,down_proj}`
      - Routed experts: stacked `ffn.experts.{w1,w2,w3}` for shared outer
        factors, indexed `ffn.experts.{e}.{w1,w2,w3}` for independent experts.
      - Unembed: `language_model.lm_head`
      - Pass `adapter_config={"language_model_only": True}` to omit the `language_model.`
        prefix for text-only standalone consumers.

    Legacy aliases (`self_attn`, `mlp.shared_experts.{gate_proj,up_proj,w2}`, `mlp.experts`)
    are normalized transparently on export.
    """
    language_model_only = bool(adapter_config.get("language_model_only", False))
    grouped: dict[str, dict[int, dict[str, dict[str, Tensor]]]] = {}
    used: set[str] = set()
    for key, tensor in tensors.items():
        m = _ART_SPLIT_EXPERT_KEY_RE.match(key)
        if m is not None:
            norm_prefix = _canonicalize_dsv41_peft_key(
                m.group("prefix") + ".",
                language_model_only=language_model_only,
            ).rstrip(".")
            grouped.setdefault(norm_prefix, {}).setdefault(
                int(m.group("expert")), {}
            ).setdefault(m.group("module"), {})[m.group("lora")] = tensor
            used.add(key)

    out: dict[str, Tensor] = {}
    module_to_proj = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
    for prefix, experts in grouped.items():
        sorted_ids = sorted(experts)
        # Stacking discards the IDs, so gaps would silently relabel experts.
        if sorted_ids != list(range(len(experts))):
            raise ValueError(f"{prefix}: expected consecutive expert IDs from zero")
        for mod_name, proj in module_to_proj.items():
            a_list = [experts[e][mod_name]["lora_A"].contiguous() for e in sorted_ids]
            b_list = [experts[e][mod_name]["lora_B"].contiguous() for e in sorted_ids]
            a_stack = torch.stack(a_list, dim=0)
            b_stack = torch.stack(b_list, dim=0)
            if proj in ("w1", "w3") and all(
                torch.equal(a_list[0], t) for t in a_list[1:]
            ):
                a_stack = a_stack[:1].contiguous()
            if proj == "w2" and all(torch.equal(b_list[0], t) for t in b_list[1:]):
                b_stack = b_stack[:1].contiguous()
            out[f"{prefix}.{proj}.lora_A.weight"] = a_stack
            out[f"{prefix}.{proj}.lora_B.weight"] = b_stack

    for key, tensor in tensors.items():
        if key in used:
            continue
        norm_key = _canonicalize_dsv41_peft_key(
            key, language_model_only=language_model_only
        )
        out[norm_key] = tensor

    layout = (adapter_config.get("art_lora_layout") or {}).get("expert")
    return _vllm_expert_tensors(out, layout=layout), dict(adapter_config)


def dsv41_from_vllm_lora_tensors(
    tensors: Mapping[str, Tensor],
    *,
    adapter_config: Mapping[str, Any],
) -> dict[str, Tensor]:
    """Restore stacked or indexed PEFT tensors into ART per-expert internal keys.

    Accepts both canonical (`attn`, `ffn.shared_experts.{w1,w3,down_proj}`, `ffn.experts`)
    and legacy (`self_attn`, `mlp.shared_experts.w2`, `mlp.experts`) input keys.
    """
    language_model_only = bool(adapter_config.get("language_model_only", True))
    peft_3d: dict[str, dict[tuple[str, str], Tensor]] = {}
    used: set[str] = set()
    out: dict[str, Tensor] = {}
    proj_to_module = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
    for key, tensor in tensors.items():
        indexed = _PEFT_INDEXED_EXPERT_KEY_RE.match(key)
        if indexed is not None:
            prefix = _canonicalize_dsv41_peft_key(
                indexed["prefix"], language_model_only=language_model_only
            )
            module = proj_to_module[indexed["proj"]]
            out[f"{prefix}.{module}.{indexed['lora']}.weight"] = tensor
            used.add(key)
            continue
        m = _PEFT_3D_EXPERT_KEY_RE.match(key)
        if m is not None:
            norm_prefix = _canonicalize_dsv41_peft_key(
                m.group("prefix") + ".",
                language_model_only=language_model_only,
            ).rstrip(".")
            peft_3d.setdefault(norm_prefix, {})[(m.group("proj"), m.group("lora"))] = (
                tensor
            )
            used.add(key)

    for prefix, slots in peft_3d.items():
        num_experts = None
        for proj, mod_name in proj_to_module.items():
            a_t = slots.get((proj, "lora_A"))
            b_t = slots.get((proj, "lora_B"))
            if a_t is None and b_t is None:
                continue
            if a_t is None or b_t is None:
                raise ValueError(f"{prefix}.{proj}: incomplete LoRA pair")
            if a_t.ndim != 3 or b_t.ndim != 3:
                raise ValueError(f"{prefix}.{proj}: expected 3D expert LoRA tensors")
            # Only outer factors may be shared. Broadcasting a truncated inner
            # factor would replace every expert's learned update with expert 0's.
            inner, outer = (a_t, b_t) if proj == "w2" else (b_t, a_t)
            if num_experts is None:
                num_experts = inner.shape[0]
            if (
                num_experts < 1
                or inner.shape[0] != num_experts
                or outer.shape[0] not in (1, num_experts)
            ):
                raise ValueError(f"{prefix}.{proj}: inconsistent expert count")
            for e in range(num_experts):
                a_e = a_t[0] if a_t.shape[0] == 1 else a_t[e]
                b_e = b_t[0] if b_t.shape[0] == 1 else b_t[e]
                out[f"{prefix}.{e}.{mod_name}.lora_A.weight"] = a_e.contiguous()
                out[f"{prefix}.{e}.{mod_name}.lora_B.weight"] = b_e.contiguous()

    for key, tensor in tensors.items():
        if key in used:
            continue
        out[
            _canonicalize_dsv41_peft_key(key, language_model_only=language_model_only)
        ] = tensor

    return out


__all__ = [
    "DSV41_DEFAULT_TARGET_MODULES",
    "DSV41_OPT_IN_TARGET_MODULES",
    "Dsv41GroupedWoALoRA",
    "Dsv41LinearLoRA",
    "Dsv41SharedOuterExpertFC1LoRA",
    "Dsv41SharedOuterExpertFC2LoRA",
    "add_dsv41_adapter_weights_by_base",
    "apply_dsv41_megatron_lora",
    "apply_dsv41_model_lora",
    "dsv41_expected_lora_param_count",
    "dsv41_from_vllm_lora_tensors",
    "dsv41_to_vllm_lora_tensors",
    "export_dsv41_model_lora_state_dict",
]
