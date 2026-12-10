from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor
import torch.nn.functional as F

ATTN_RES_EPS = 1e-6
L2_CLIP_EPS = 1e-6


def unweighted_rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return out.to(dtype)


def attn_res_mix(
    sources: Sequence[Tensor],
    queries: Tensor,
    *,
    normalize_values: bool = True,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    """Mix completed blocks + current partial block with FP32 Block Attention Residuals.

    Args:
        sources: Sequence of ``N`` tensors of identical shape ``[..., H]``.
        queries: ``[H]`` or ``[Q, H]`` FP32 pseudo-queries.
        normalize_values: Multiply values by ``inv_rms`` before weighted sum.

    Returns:
        FP32 tensor of shape ``[Q, ..., H]``.
    """
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    if queries.ndim != 2:
        raise ValueError(
            f"AttnRes queries must be [H] or [Q, H], got {tuple(queries.shape)}"
        )
    values = torch.stack(list(sources), dim=0).float()
    hidden_size = int(values.shape[-1])
    if int(queries.shape[-1]) != hidden_size:
        raise ValueError(
            f"AttnRes query width {queries.shape[-1]} != hidden_size {hidden_size}"
        )
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + eps)
    eff_q = queries.float() * (hidden_size**-0.5)
    logits = torch.einsum("n...d,qd->q...n", values, eff_q) * inv_rms.movedim(
        0, -1
    ).unsqueeze(0)
    probs = torch.softmax(logits, dim=-1)
    if normalize_values:
        values = values * inv_rms.unsqueeze(-1)
    return torch.einsum("q...n,n...d->q...d", probs, values)


def message_gate(
    hidden_states: Tensor,
    message: Tensor,
    down_weight: Tensor,
    forget_weight: Tensor,
    gain_weight: Tensor,
    *,
    eps: float = ATTN_RES_EPS,
) -> Tensor:
    hf = hidden_states.float()
    mf = message.float()
    norm_h = unweighted_rms_norm(hf, eps=eps)
    norm_m = unweighted_rms_norm(mf, eps=eps)
    gate_in = torch.cat((norm_h, norm_m), dim=-1).to(down_weight.dtype)
    g_hidden = F.linear(gate_in, down_weight).float()
    forget_gate = torch.tanh(F.linear(g_hidden, forget_weight.float()))
    gain_gate = torch.tanh(F.linear(g_hidden, gain_weight.float()))
    return (1.0 - forget_gate) * hf + gain_gate * mf


def l2_clip(
    x: Tensor,
    threshold: float,
    *,
    scale: Tensor | None = None,
    output_scale: Tensor | None = None,
) -> Tensor:
    val = x.float()
    if scale is not None:
        val = val * scale.float()
    norm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
    out = (val * (threshold / (norm + L2_CLIP_EPS)).clamp(max=1.0)).to(x.dtype)
    if output_scale is not None:
        out = (out.float() * output_scale.float()[..., None, None]).to(x.dtype)
    return out


def length_scaling_tau(
    positions: Tensor,
    n_floor: float = 8192.0,
    alpha: float = 0.1,
) -> Tensor:
    return 1.0 + alpha * torch.log(
        torch.clamp((positions.float() + 1.0) / float(n_floor), min=1.0)
    )


def situ_and_mul(
    inputs: Tensor,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> Tensor:
    gate, up = torch.chunk(inputs.float(), 2, dim=-1)
    sig = torch.sigmoid(gate)
    if gate_softcap > 0.0:
        gate = gate_softcap * torch.tanh(gate / gate_softcap)
    if up_softcap > 0.0:
        up = up_softcap * torch.tanh(up / up_softcap)
    return (gate * sig * up).to(inputs.dtype)


class ShortConvHalo(Protocol):
    """Supplies remote CP rows needed for tree-aware causal short convolution lags."""

    def extend(self, x: Tensor) -> Tensor:
        """Return ``cat([local_x, received_halo_rows], dim=0)``."""
        ...

    def shift(self, extended: Tensor, x: Tensor, lag: int) -> Tensor:
        """Return ``x`` shifted back by ``lag`` tree steps (zero before doc root)."""
        ...


class _CpRowExchange(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        send_indices: Tensor,
        send_splits: tuple[int, ...],
        recv_splits: tuple[int, ...],
        cp_group: Any,
    ) -> Tensor:
        ctx.send_indices = send_indices
        ctx.send_splits = list(send_splits)
        ctx.recv_splits = list(recv_splits)
        ctx.cp_group = cp_group
        ctx.local_rows = int(x.shape[0])

        trailing = tuple(int(d) for d in x.shape[1:])
        total_recv = sum(ctx.recv_splits)
        send_buf = (
            x.index_select(0, send_indices).contiguous()
            if send_indices.numel() > 0
            else x.new_empty((0, *trailing))
        )
        recv_buf = x.new_empty((total_recv, *trailing))
        torch.distributed.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=ctx.recv_splits,
            input_split_sizes=ctx.send_splits,
            group=cp_group,
        )
        return recv_buf

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad_recv,) = grad_outputs
        trailing = tuple(int(d) for d in grad_recv.shape[1:])
        total_send = sum(ctx.send_splits)
        grad_send = grad_recv.new_empty((total_send, *trailing))
        torch.distributed.all_to_all_single(
            grad_send,
            grad_recv.contiguous(),
            output_split_sizes=ctx.send_splits,
            input_split_sizes=ctx.recv_splits,
            group=ctx.cp_group,
        )
        grad_x = grad_recv.new_zeros((ctx.local_rows, *trailing))
        if ctx.send_indices.numel() > 0:
            grad_x.index_add_(0, ctx.send_indices, grad_send)
        return grad_x, None, None, None, None


def cp_exchange_rows(
    x: Tensor,
    *,
    send_indices: Tensor,
    send_splits: tuple[int, ...],
    recv_splits: tuple[int, ...],
    cp_group: Any,
) -> Tensor:
    return _CpRowExchange.apply(x, send_indices, send_splits, recv_splits, cp_group)


@dataclass(frozen=True)
class PrefixTreeSconvPlan:
    """Precomputed lag-index table for exact prefix-tree (and optional CP) short conv.

    ``lag_sources`` has shape ``[W, S_local, B]`` (int64) where ``lag_sources[lag, t, b]``
    is the row index into ``extended`` (``local`` when ``cp_group is None``, or
    ``cat([local, received_halos], dim=0)`` when ``cp_group is not None``) for the
    ancestor ``lag`` steps back in token ``(t, b)``'s tree chain, or ``-1`` if before
    the document root.
    """

    lag_sources: Tensor
    cp_group: Any | None = None
    send_indices: Tensor | None = None
    send_splits: tuple[int, ...] = ()
    recv_splits: tuple[int, ...] = ()

    def extend(self, x: Tensor) -> Tensor:
        if self.cp_group is None or self.send_indices is None:
            return x
        halos = cp_exchange_rows(
            x,
            send_indices=self.send_indices,
            send_splits=self.send_splits,
            recv_splits=self.recv_splits,
            cp_group=self.cp_group,
        )
        return torch.cat((x, halos), dim=0)

    def shift(self, extended: Tensor, x: Tensor, lag: int) -> Tensor:
        if lag == 0:
            return x
        sources = self.lag_sources[lag]
        seq_len, batch = sources.shape
        if batch == 1:
            row_idx = sources[:, 0]
            shifted = extended.index_select(0, row_idx.clamp(min=0))
            mask = (row_idx >= 0).view(-1, *([1] * (shifted.ndim - 1)))
            return torch.where(mask, shifted, 0.0)
        clamped = sources.clamp(min=0)
        flat_idx = clamped.reshape(-1)
        batch_idx = (
            torch.arange(batch, device=extended.device)
            .unsqueeze(0)
            .expand(seq_len, batch)
            .reshape(-1)
        )
        shifted = extended[flat_idx, batch_idx].reshape(
            seq_len, batch, *extended.shape[2:]
        )
        mask = (sources >= 0).view(seq_len, batch, *([1] * (shifted.ndim - 2)))
        return torch.where(mask, shifted, 0.0)


def compute_prefix_tree_ancestors_and_depths(
    group_ids_row: Tensor,
    parent_ids_row: Tensor,
) -> tuple[list[int], list[int], list[int]]:
    """Compute per-token ``(immediate_parent_token, depth, root_group_id)`` for one packed row.

    Follows ART's canonical prefix-tree packing semantics:
      - Trailing padding tokens receive ``parent_tok = -1, depth = 0, root = -1``.
      - Within each contiguous segment sharing ``group_id == g``, the first token's
        immediate tree parent is the LAST token of its parent segment (if any),
        and subsequent tokens have parent ``t - 1``.
    """
    from art.megatron.prefix_tree import parse_prefix_tree_row

    g_cpu = group_ids_row.detach().to(device="cpu", dtype=torch.int64)
    p_cpu = parent_ids_row.detach().to(device="cpu", dtype=torch.int64)
    seq_len = int(g_cpu.numel())
    try:
        row = parse_prefix_tree_row(group_ids=g_cpu, parent_ids=p_cpu)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    parent_tok = [-1] * seq_len
    depths = [0] * seq_len
    roots = [-1] * seq_len
    last_tok_of_group: dict[int, int] = {}

    for seg in row.segments:
        if seg.ancestors:
            anc = last_tok_of_group[seg.ancestors[-1]]
            base_depth = depths[anc] + 1
            root_id = seg.ancestors[0]
        else:
            anc = -1
            base_depth = 0
            root_id = seg.group_id

        for offset, tok in enumerate(range(seg.start, seg.end)):
            parent_tok[tok] = anc if offset == 0 else tok - 1
            depths[tok] = base_depth + offset
            roots[tok] = root_id
        last_tok_of_group[seg.group_id] = seg.end - 1

    return parent_tok, depths, roots


def build_sconv_plan_from_parents(
    *,
    group_ids: Tensor,
    parent_toks_by_row: Sequence[Sequence[int]],
    width: int,
    device: torch.device,
) -> PrefixTreeSconvPlan:
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    lags = torch.full((width, seq_len, batch), -1, dtype=torch.int64)
    g_rows = group_ids.detach().cpu().tolist()
    for b in range(batch):
        g_row = g_rows[b]
        parent_tok = parent_toks_by_row[b]
        for t in range(seq_len):
            if int(g_row[t]) < 0:
                continue
            cur = t
            for lag in range(width):
                lags[lag, t, b] = cur
                cur = parent_tok[cur] if cur >= 0 else -1
                if cur < 0:
                    break
    return PrefixTreeSconvPlan(lag_sources=lags.to(device=device))


def build_prefix_tree_sconv_plan(
    *,
    group_ids: Tensor,
    parent_ids: Tensor,
    width: int,
    device: torch.device,
) -> tuple[PrefixTreeSconvPlan, Tensor]:
    """Build CP=1 exact prefix-tree lag table ``[W, S, B]`` and logical depth ``[S, B]``."""
    if group_ids.ndim != 2 or parent_ids.shape != group_ids.shape:
        raise ValueError(
            f"group_ids and parent_ids must be matching 2D [B, S], got {tuple(group_ids.shape)}"
        )
    batch, seq_len = int(group_ids.shape[0]), int(group_ids.shape[1])
    depths_out = torch.zeros((seq_len, batch), dtype=torch.int64)
    valid_group_ids = torch.full((batch, seq_len), -1, dtype=torch.int64)
    parent_toks_by_row: list[list[int]] = []
    for b in range(batch):
        parent_tok, depths, roots = compute_prefix_tree_ancestors_and_depths(
            group_ids[b], parent_ids[b]
        )
        parent_toks_by_row.append(parent_tok)
        depths_out[:, b] = torch.tensor(depths, dtype=torch.int64)
        valid_group_ids[b] = torch.tensor(roots, dtype=torch.int64)
    plan = build_sconv_plan_from_parents(
        group_ids=valid_group_ids,
        parent_toks_by_row=parent_toks_by_row,
        width=width,
        device=device,
    )
    return plan, depths_out.to(device=device)


def _lagged_simple(x: Tensor, lag: int, positions: Tensor) -> Tensor:
    if lag == 0:
        return x
    shifted = torch.zeros_like(x)
    shifted[lag:] = x[:-lag]
    mask = (positions >= lag).reshape(
        *positions.shape, *([1] * (x.ndim - positions.ndim))
    )
    return torch.where(mask, shifted, 0.0)


def static_short_conv(
    x: Tensor,
    weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    """Inkling 2 static residual short convolution: ``(x + sum w * x_{t-lag}) / sqrt(W + 1)``.

    Args:
        x: ``[S, B, C]``.
        weight: ``[C, W]`` (checkpoint ``[C, 1, W]`` squeezed along dim 1).
        positions: ``[S, B]`` document offsets (used only when ``halo is None``).
        halo: Optional :class:`PrefixTreeSconvPlan` for prefix trees / CP.
    """
    channels, width = int(weight.shape[0]), int(weight.shape[1])
    if int(x.shape[-1]) != channels:
        raise ValueError(f"Short conv width {channels} != input width {x.shape[-1]}")
    taps = weight.to(x.dtype).float()
    current = x.float()
    extended = None if halo is None else halo.extend(current)
    acc = torch.zeros_like(current)
    for tap in range(width):
        lag = width - 1 - tap
        if extended is not None and halo is not None:
            shifted = halo.shift(extended, current, lag)
        else:
            shifted = _lagged_simple(current, lag, positions)
        acc = acc + shifted * taps[:, tap]
    return ((acc + current) * ((width + 1) ** -0.5)).to(x.dtype)


def dynamic_short_conv(
    x: Tensor,
    static_weight: Tensor,
    dynamic_weight: Tensor,
    positions: Tensor,
    *,
    halo: ShortConvHalo | None = None,
) -> Tensor:
    """Inkling 2 full-layer K/V dynamic short conv: ``(x + sum (s + d) * x_{t-lag}) / sqrt(2W + 1)``.

    Args:
        x: ``[S, B, Hkv * D]``.
        static_weight: ``[W, Hkv * D]``.
        dynamic_weight: ``[S, B, Hkv, W]``.
        positions: ``[S, B]`` document offsets (used only when ``halo is None``).
        halo: Optional :class:`PrefixTreeSconvPlan` for prefix trees / CP.
    """
    width, channels = int(static_weight.shape[0]), int(static_weight.shape[1])
    heads = int(dynamic_weight.shape[-2])
    if (
        int(dynamic_weight.shape[-1]) != width
        or channels % heads != 0
        or int(x.shape[-1]) != channels
    ):
        raise ValueError(
            f"Inconsistent dynamic sconv shapes: x={tuple(x.shape)}, "
            f"static={tuple(static_weight.shape)}, dynamic={tuple(dynamic_weight.shape)}"
        )
    head_dim = channels // heads
    current = x.float()
    extended = None if halo is None else halo.extend(current)
    static = static_weight.float().view(width, heads, head_dim)
    dynamic = dynamic_weight.float()
    acc: Tensor | None = None
    for lag in range(width):
        if extended is not None and halo is not None:
            shifted = halo.shift(extended, current, lag)
        else:
            shifted = _lagged_simple(current, lag, positions)
        val = shifted.unflatten(-1, (heads, head_dim))
        term = val * (static[lag] + dynamic[..., lag : lag + 1])
        acc = term if acc is None else acc + term
    assert acc is not None
    return ((acc.flatten(-2) + current) * ((2 * width + 1) ** -0.5)).to(x.dtype)


__all__ = [
    "ATTN_RES_EPS",
    "L2_CLIP_EPS",
    "PrefixTreeSconvPlan",
    "ShortConvHalo",
    "attn_res_mix",
    "build_prefix_tree_sconv_plan",
    "build_sconv_plan_from_parents",
    "compute_prefix_tree_ancestors_and_depths",
    "cp_exchange_rows",
    "dynamic_short_conv",
    "l2_clip",
    "length_scaling_tau",
    "message_gate",
    "situ_and_mul",
    "static_short_conv",
    "unweighted_rms_norm",
]
