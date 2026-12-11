from __future__ import annotations

from collections import OrderedDict
import os
from typing import Any, cast

import torch
from torch import Tensor
import torch.nn.functional as F

INKLING2_FLEX_DYNAMIC_ENV = "ART_INKLING2_FLEX_DYNAMIC"

_FLEX_BLOCK = 128
_FLEX_BUCKET = 1024
_RECOMPILE_LIMIT = 512
_ACCUMULATED_RECOMPILE_LIMIT = 8192
_BLOCK_MASK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_COMPILED_FLEX_CACHE: dict[tuple[bool, bool], Any] = {}
_AUX_REQUEST_LSE: Any = None
_AUX_REQUEST_INITIALIZED = False

_HOPPER_FP32_KERNEL_OPTIONS: dict[str, Any] = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 128,
    "bwd_BLOCK_M2": 128,
    "bwd_BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}

_HOPPER_BF16_KERNEL_OPTIONS: dict[str, Any] = {
    "BLOCK_M": 64,
    "BLOCK_N": 128,
    "num_warps": 4,
    "num_stages": 2,
    **_HOPPER_FP32_KERNEL_OPTIONS,
}

_BLACKWELL_BACKWARD_KERNEL_OPTIONS: dict[str, Any] = {
    "bwd_BLOCK_M1": 32,
    "bwd_BLOCK_N1": 64,
    "bwd_BLOCK_M2": 64,
    "bwd_BLOCK_N2": 32,
    "bwd_num_warps": 4,
    "bwd_num_stages": 3,
}


def inkling2_flex_dynamic_enabled(raw: str | None = None) -> bool:
    value = (
        (os.environ.get(INKLING2_FLEX_DYNAMIC_ENV, "1") if raw is None else raw)
        .strip()
        .lower()
    )
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"{INKLING2_FLEX_DYNAMIC_ENV} must be a boolean ('1'/'0'), got {value!r}."
    )


def _get_aux_request_lse() -> Any:
    global _AUX_REQUEST_LSE, _AUX_REQUEST_INITIALIZED
    if not _AUX_REQUEST_INITIALIZED:
        try:
            from torch.nn.attention.flex_attention import AuxRequest

            _AUX_REQUEST_LSE = AuxRequest(lse=True)
        except ImportError:
            _AUX_REQUEST_LSE = None
        _AUX_REQUEST_INITIALIZED = True
    return _AUX_REQUEST_LSE


def raise_recompile_limits() -> None:
    """Raise TorchDynamo recompile limits so recompute threads stay compiled."""
    try:
        import torch._dynamo
    except Exception:
        return
    config = torch._dynamo.config
    for name, limit in (
        ("recompile_limit", _RECOMPILE_LIMIT),
        ("accumulated_recompile_limit", _ACCUMULATED_RECOMPILE_LIMIT),
    ):
        entry = getattr(config, "_config", {}).get(name)
        if entry is not None and isinstance(getattr(entry, "default", None), int):
            entry.default = max(entry.default, limit)
        current = getattr(config, name, None)
        if isinstance(current, int):
            setattr(config, name, max(int(current), limit))


def flex_padded_length(seq_len: int) -> int:
    if seq_len <= 0:
        return _FLEX_BLOCK
    if inkling2_flex_dynamic_enabled():
        step = _FLEX_BLOCK
    else:
        step = _FLEX_BLOCK if seq_len <= _FLEX_BUCKET else _FLEX_BUCKET
    return -(-seq_len // step) * step


def _flex_attention_local(*args: Any, **kwargs: Any) -> Any:
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(*args, **kwargs)


def _flex_attention_full(*args: Any, **kwargs: Any) -> Any:
    from torch.nn.attention.flex_attention import flex_attention

    return flex_attention(*args, **kwargs)


def _get_compiled_flex_attention(*, has_window: bool = False) -> Any:
    dynamic = inkling2_flex_dynamic_enabled()
    key = (dynamic, bool(has_window))
    compiled = _COMPILED_FLEX_CACHE.get(key)
    if compiled is None:
        raise_recompile_limits()
        target = _flex_attention_local if has_window else _flex_attention_full
        compiled = torch.compile(target, dynamic=dynamic)
        _COMPILED_FLEX_CACHE[key] = compiled
    return compiled


def _flex_kernel_options(
    device: torch.device, head_dim: int, dtype: torch.dtype | None = None
) -> dict[str, Any] | None:
    if device.type != "cuda":
        return None
    major, _minor = torch.cuda.get_device_capability(device)
    if major == 10 and head_dim <= 128:
        return dict(_BLACKWELL_BACKWARD_KERNEL_OPTIONS)
    if major == 9 and head_dim <= 128:
        if dtype in (torch.bfloat16, torch.float16):
            return dict(_HOPPER_BF16_KERNEL_OPTIONS)
        return dict(_HOPPER_FP32_KERNEL_OPTIONS)
    return None


def _make_mask_mod_full(
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor_i32: Tensor,
) -> Any:
    def mask_mod_full(b, h, q_idx, kv_idx):
        del h
        qs = q_seg_ids[b, q_idx]
        ks = kv_seg_ids[b, kv_idx]
        anc = is_ancestor_i32[b, qs.clamp(min=0), ks.clamp(min=0)] != 0
        dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
        return (qs >= 0) & (ks >= 0) & anc & (dist >= 0)

    setattr(mask_mod_full, "_art_q_depths", q_depths)
    setattr(mask_mod_full, "_art_kv_depths", kv_depths)
    setattr(mask_mod_full, "_art_q_seg_ids", q_seg_ids)
    setattr(mask_mod_full, "_art_kv_seg_ids", kv_seg_ids)
    setattr(mask_mod_full, "_art_is_ancestor_i32", is_ancestor_i32)
    return mask_mod_full


def _make_mask_mod_local(
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor_i32: Tensor,
    window: int,
) -> Any:
    window_int = int(window)

    def mask_mod_local(b, h, q_idx, kv_idx):
        del h
        qs = q_seg_ids[b, q_idx]
        ks = kv_seg_ids[b, kv_idx]
        anc = is_ancestor_i32[b, qs.clamp(min=0), ks.clamp(min=0)] != 0
        dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
        return (qs >= 0) & (ks >= 0) & anc & (dist >= 0) & (dist < window_int)

    setattr(mask_mod_local, "_art_q_depths", q_depths)
    setattr(mask_mod_local, "_art_kv_depths", kv_depths)
    setattr(mask_mod_local, "_art_q_seg_ids", q_seg_ids)
    setattr(mask_mod_local, "_art_kv_seg_ids", kv_seg_ids)
    setattr(mask_mod_local, "_art_is_ancestor_i32", is_ancestor_i32)
    return mask_mod_local


def _mark_dynamic_flex_inputs(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    rl_c: Tensor,
    q_depths: Tensor,
    kv_depths: Tensor,
    block_mask: Any,
) -> None:
    if not inkling2_flex_dynamic_enabled():
        return
    try:
        import torch._dynamo
    except Exception:
        return

    mark = torch._dynamo.mark_dynamic
    mask_mod = getattr(block_mask, "mask_mod", None)
    q_seg_ids = getattr(mask_mod, "_art_q_seg_ids", None)
    kv_seg_ids = getattr(mask_mod, "_art_kv_seg_ids", None)
    is_ancestor_i32 = getattr(mask_mod, "_art_is_ancestor_i32", None)

    for tensor, dim in (
        (q_c, 2),
        (k_c, 2),
        (v_c, 2),
        (rl_c, 2),
        (q_depths, 1),
        (kv_depths, 1),
        (q_seg_ids, 1),
        (kv_seg_ids, 1),
        (is_ancestor_i32, 1),
        (is_ancestor_i32, 2),
    ):
        if isinstance(tensor, Tensor) and tensor.ndim > dim and tensor.shape[dim] >= 2:
            mark(tensor, dim)

    for attr in (
        "kv_num_blocks",
        "full_kv_num_blocks",
        "q_num_blocks",
        "full_q_num_blocks",
    ):
        tensor = getattr(block_mask, attr, None)
        if isinstance(tensor, Tensor) and tensor.ndim > 2 and tensor.shape[2] >= 2:
            mark(tensor, 2)
    for attr in ("kv_indices", "full_kv_indices", "q_indices", "full_q_indices"):
        tensor = getattr(block_mask, attr, None)
        if isinstance(tensor, Tensor) and tensor.ndim > 3:
            if tensor.shape[2] >= 2:
                mark(tensor, 2)
            if tensor.shape[3] >= 2:
                mark(tensor, 3)


def _get_or_create_block_mask(
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    cache: dict[tuple[Any, ...], Any],
    cache_key: tuple[Any, ...],
) -> Any:
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    global_cached = _BLOCK_MASK_CACHE.get(cache_key)
    if global_cached is not None:
        _BLOCK_MASK_CACHE.move_to_end(cache_key)
        cache[cache_key] = global_cached
        return global_cached

    from torch.nn.attention.flex_attention import BlockMask, _dense_to_ordered

    batch = int(q_depths.shape[0])
    q_len = int(q_depths.shape[1])
    kv_len = int(kv_depths.shape[1])
    device = q_depths.device

    # Pass int32 (not bool/int64) into Triton mask_mod & score_mod: avoids
    # multi-tile bool-load codegen defects, halves index bandwidth/registers,
    # and pads single-group tables to >=2 so TorchDynamo never triggers a
    # size-1 specialization on num_groups.
    q_depths_i32 = q_depths.to(dtype=torch.int32).contiguous()
    kv_depths_i32 = kv_depths.to(dtype=torch.int32).contiguous()
    q_seg_ids_i32 = q_seg_ids.to(dtype=torch.int32).contiguous()
    kv_seg_ids_i32 = kv_seg_ids.to(dtype=torch.int32).contiguous()
    is_ancestor_i32 = is_ancestor.to(dtype=torch.int32)
    if int(is_ancestor_i32.shape[1]) < 2:
        is_ancestor_i32 = F.pad(is_ancestor_i32, (0, 1, 0, 1), value=0)
    is_ancestor_i32 = is_ancestor_i32.contiguous()

    if window is None:
        mask_mod = _make_mask_mod_full(
            q_depths_i32, kv_depths_i32, q_seg_ids_i32, kv_seg_ids_i32, is_ancestor_i32
        )
    else:
        mask_mod = _make_mask_mod_local(
            q_depths_i32,
            kv_depths_i32,
            q_seg_ids_i32,
            kv_seg_ids_i32,
            is_ancestor_i32,
            int(window),
        )

    # Build sparse block tables directly at block granularity (128x128) so 262K
    # contexts never materialize a dense [Q_LEN, KV_LEN] boolean matrix (~128 GiB).
    block = _FLEX_BLOCK
    q_blocks = max(1, (q_len + block - 1) // block)
    k_blocks = max(1, (kv_len + block - 1) // block)
    q_pad_len = q_blocks * block - q_len
    k_pad_len = k_blocks * block - kv_len
    qs_pad = F.pad(q_seg_ids, (0, q_pad_len), value=-1) if q_pad_len > 0 else q_seg_ids
    qd_pad = F.pad(q_depths, (0, q_pad_len), value=0) if q_pad_len > 0 else q_depths
    ks_pad = (
        F.pad(kv_seg_ids, (0, k_pad_len), value=-1) if k_pad_len > 0 else kv_seg_ids
    )
    kd_pad = F.pad(kv_depths, (0, k_pad_len), value=0) if k_pad_len > 0 else kv_depths

    qs_b = qs_pad.view(batch, q_blocks, block)
    qd_b = qd_pad.view(batch, q_blocks, block)
    ks_b = ks_pad.view(batch, k_blocks, block)
    kd_b = kd_pad.view(batch, k_blocks, block)

    q_valid = qs_b >= 0
    k_valid = ks_b >= 0
    q_any_valid = q_valid.any(dim=-1)
    k_any_valid = k_valid.any(dim=-1)
    q_all_valid = q_valid.all(dim=-1)
    k_all_valid = k_valid.all(dim=-1)

    num_groups = int(is_ancestor.shape[1])
    q_seg_has = torch.zeros(
        (batch, q_blocks, num_groups), dtype=torch.float32, device=device
    )
    q_seg_has.scatter_add_(2, qs_b.clamp(min=0), q_valid.float())
    k_seg_has = torch.zeros(
        (batch, k_blocks, num_groups), dtype=torch.float32, device=device
    )
    k_seg_has.scatter_add_(2, ks_b.clamp(min=0), k_valid.float())
    any_anc = (
        torch.bmm(
            torch.bmm((q_seg_has > 0).float(), is_ancestor.float()),
            (k_seg_has > 0).float().transpose(1, 2),
        )
        > 0
    )

    q_seg_min = qs_b.amin(dim=-1)
    q_seg_max = qs_b.amax(dim=-1)
    k_seg_min = ks_b.amin(dim=-1)
    k_seg_max = ks_b.amax(dim=-1)
    q_uniform = q_all_valid & (q_seg_min == q_seg_max)
    k_uniform = k_all_valid & (k_seg_min == k_seg_max)
    batch_idx = torch.arange(batch, device=device)[:, None, None]
    all_anc = (
        q_uniform.unsqueeze(2)
        & k_uniform.unsqueeze(1)
        & is_ancestor[
            batch_idx,
            q_seg_min.clamp(min=0).unsqueeze(2),
            k_seg_min.clamp(min=0).unsqueeze(1),
        ]
    )

    big_pos = 1 << 60
    q_dmin = torch.where(q_valid, qd_b, big_pos).amin(dim=-1)
    q_dmax = torch.where(q_valid, qd_b, -big_pos).amax(dim=-1)
    k_dmin = torch.where(k_valid, kd_b, big_pos).amin(dim=-1)
    k_dmax = torch.where(k_valid, kd_b, -big_pos).amax(dim=-1)

    any_dist = (
        q_any_valid.unsqueeze(2)
        & k_any_valid.unsqueeze(1)
        & (q_dmax.unsqueeze(2) >= k_dmin.unsqueeze(1))
    )
    all_dist = (
        q_all_valid.unsqueeze(2)
        & k_all_valid.unsqueeze(1)
        & (q_dmin.unsqueeze(2) >= k_dmax.unsqueeze(1))
    )
    if window is not None:
        win = int(window)
        any_dist = any_dist & (q_dmin.unsqueeze(2) < k_dmax.unsqueeze(1) + win)
        all_dist = all_dist & (q_dmax.unsqueeze(2) < k_dmin.unsqueeze(1) + win)

    any_vis = any_anc & any_dist
    full_vis = all_anc & all_dist
    partial_vis = any_vis & (~full_vis)

    kv_num_blocks, kv_indices = _dense_to_ordered(partial_vis.unsqueeze(1))
    full_kv_num_blocks, full_kv_indices = _dense_to_ordered(full_vis.unsqueeze(1))
    mask = BlockMask.from_kv_blocks(
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        BLOCK_SIZE=(block, block),
        mask_mod=mask_mod,
        seq_lengths=(q_len, kv_len),
    )
    cache[cache_key] = mask
    _BLOCK_MASK_CACHE[cache_key] = mask
    while len(_BLOCK_MASK_CACHE) > 16:
        _BLOCK_MASK_CACHE.popitem(last=False)
    return mask


def _eager_relative_sink_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor,
    sink: Tensor,
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    out_dtype: torch.dtype,
) -> Tensor:
    q_len, batch, heads, head_dim = (int(d) for d in query.shape)
    kv_len = int(key.shape[0])
    kv_heads = int(key.shape[2])
    repeat = heads // kv_heads
    extent = int(rel_logits.shape[-1])

    q = query.float().permute(1, 2, 0, 3)
    k = key.float().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)
    v = value.float().repeat_interleave(repeat, dim=2).permute(1, 2, 0, 3)

    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * (head_dim**-0.5)
    dist = q_depths[:, :, None] - kv_depths[:, None, :]
    gather_idx = (
        dist.clamp(0, extent - 1).unsqueeze(1).expand(batch, heads, q_len, kv_len)
    )
    bias = torch.gather(rel_logits.float(), 3, gather_idx)
    in_range = ((dist >= 0) & (dist < extent)).unsqueeze(1)
    scores = scores + torch.where(in_range, bias, torch.zeros_like(bias))

    qs = q_seg_ids[:, :, None]
    ks = kv_seg_ids[:, None, :]
    b_idx = torch.arange(batch, device=query.device)[:, None, None]
    anc = is_ancestor[b_idx, qs.clamp(min=0), ks.clamp(min=0)]
    visible = (qs >= 0) & (ks >= 0) & anc & (dist >= 0)
    if window is not None:
        visible = visible & (dist < window)
    scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))

    combined = torch.cat((scores, sink.float().unsqueeze(-1)), dim=-1)
    probs = torch.softmax(combined, dim=-1)[..., :kv_len]
    out = torch.einsum("bhqk,bhkd->bhqd", probs, v)
    return out.permute(2, 0, 1, 3).to(out_dtype)


def _largest_divisor_at_most(n: int, limit: int) -> int:
    limit = max(1, min(n, int(limit)))
    for cand in range(limit, 0, -1):
        if n % cand == 0:
            return cand
    return 1


def _plan_flex_head_chunks(
    *,
    batch: int,
    n_q: int,
    n_kv: int,
    pad_q_len: int,
    extent: int,
    max_rel_elems: int = 1 << 30,
) -> list[tuple[int, int, int, int]]:
    """Partition ``(n_q, n_kv)`` into uniform GQA head chunks so ``rel_logits`` stays < 2^30 elems.

    Prevents Triton FlexAttention backward int32 stride overflow (``Scalar >= 2^31``)
    and caps peak ``rel_logits`` HBM to <= 2 GiB at 131K-262K sequence lengths while
    keeping every chunk identical in shape for single-kernel ``torch.compile`` reuse.
    """
    b_factor = 1 if batch == 1 else batch
    elems_per_head = max(1, b_factor * pad_q_len * extent)
    max_q = max(1, int(max_rel_elems) // elems_per_head)
    if n_q <= max_q:
        return [(0, n_q, 0, n_kv)]

    gqa = n_q // n_kv
    if gqa <= max_q:
        kv_step = _largest_divisor_at_most(n_kv, max_q // gqa)
        return [
            (kv0 * gqa, (kv0 + kv_step) * gqa, kv0, kv0 + kv_step)
            for kv0 in range(0, n_kv, kv_step)
        ]

    q_step = _largest_divisor_at_most(gqa, max_q)
    return [
        (kv_i * gqa + off, kv_i * gqa + off + q_step, kv_i, kv_i + 1)
        for kv_i in range(n_kv)
        for off in range(0, gqa, q_step)
    ]


def _make_relative_score_mod(
    q_depths: Tensor,
    kv_depths: Tensor,
    rel_logits: Tensor,
    extent: int,
    *,
    batch: int,
) -> Any:
    if batch == 1:
        rl_3d = rel_logits[0]

        def score_mod_b1(score, b, h, q_idx, kv_idx):
            dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
            bias = rl_3d[h, q_idx, torch.clamp(dist, 0, extent - 1)]
            return score + torch.where(
                (dist >= 0) & (dist < extent), bias.to(score.dtype), 0.0
            )

        return score_mod_b1

    def score_mod_batched(score, b, h, q_idx, kv_idx):
        dist = q_depths[b, q_idx] - kv_depths[b, kv_idx]
        bias = rel_logits[b, h, q_idx, torch.clamp(dist, 0, extent - 1)]
        return score + torch.where(
            (dist >= 0) & (dist < extent), bias.to(score.dtype), 0.0
        )

    return score_mod_batched


def _run_flex_head_chunk(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    rl_c: Tensor,
    sink_c: Tensor,
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    extent: int,
    batch: int,
    head_dim: int,
    block_mask: Any,
    kernel_opts: dict[str, Any] | None,
    flex_fn: Any,
) -> Tensor:
    _mark_dynamic_flex_inputs(q_c, k_c, v_c, rl_c, q_depths, kv_depths, block_mask)
    score_mod = _make_relative_score_mod(q_depths, kv_depths, rl_c, extent, batch=batch)
    aux_req = _get_aux_request_lse()
    if aux_req is not None:
        out_c, aux_c = flex_fn(
            q_c,
            k_c,
            v_c,
            score_mod=score_mod,
            block_mask=block_mask,
            enable_gqa=True,
            scale=head_dim**-0.5,
            return_aux=aux_req,
            kernel_options=kernel_opts,
        )
        lse_c = aux_c.lse
    else:
        out_c, lse_c = flex_fn(
            q_c,
            k_c,
            v_c,
            score_mod=score_mod,
            block_mask=block_mask,
            enable_gqa=True,
            scale=head_dim**-0.5,
            return_lse=True,
            kernel_options=kernel_opts,
        )
    sink_scale = torch.sigmoid(lse_c.float() - sink_c.float()).unsqueeze(-1)
    return out_c.float() * sink_scale


def _run_flex_head_chunk_from_rel(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    rel_c: Tensor,
    proj: Tensor,
    sink_c: Tensor,
    *,
    q_depths: Tensor,
    kv_depths: Tensor,
    extent: int,
    batch: int,
    head_dim: int,
    block_mask: Any,
    kernel_opts: dict[str, Any] | None,
    flex_fn: Any,
) -> Tensor:
    return _run_flex_head_chunk(
        q_c,
        k_c,
        v_c,
        torch.matmul(rel_c, proj),
        sink_c,
        q_depths=q_depths,
        kv_depths=kv_depths,
        extent=extent,
        batch=batch,
        head_dim=head_dim,
        block_mask=block_mask,
        kernel_opts=kernel_opts,
        flex_fn=flex_fn,
    )


def _pad_attention_inputs(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor | None,
    rel: Tensor | None,
    sink: Tensor,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    *,
    q_pad: int,
    kv_pad: int,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
]:
    if q_pad > 0:
        query = F.pad(query, (0, 0, 0, 0, 0, 0, 0, q_pad))
        if rel_logits is not None:
            rel_logits = F.pad(rel_logits, (0, 0, 0, q_pad))
        if rel is not None:
            rel = F.pad(rel, (0, 0, 0, 0, 0, 0, 0, q_pad))
        sink = F.pad(sink, (0, q_pad))
        q_depths = F.pad(q_depths, (0, q_pad), value=0)
        q_seg_ids = F.pad(q_seg_ids, (0, q_pad), value=-1)
    if kv_pad > 0:
        key = F.pad(key, (0, 0, 0, 0, 0, 0, 0, kv_pad))
        value = F.pad(value, (0, 0, 0, 0, 0, 0, 0, kv_pad))
        kv_depths = F.pad(kv_depths, (0, kv_pad), value=0)
        kv_seg_ids = F.pad(kv_seg_ids, (0, kv_pad), value=-1)
    return (
        query,
        key,
        value,
        rel_logits,
        rel,
        sink,
        q_depths,
        kv_depths,
        q_seg_ids,
        kv_seg_ids,
    )


def relative_sink_flex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    rel_logits: Tensor | None,
    sink: Tensor,
    *,
    rel: Tensor | None = None,
    rel_logits_proj: Tensor | None = None,
    q_depths: Tensor,
    kv_depths: Tensor,
    q_seg_ids: Tensor,
    kv_seg_ids: Tensor,
    is_ancestor: Tensor,
    window: int | None,
    block_mask_cache: dict[tuple[Any, ...], Any],
    structure_signature: tuple[Any, ...],
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    if rel_logits is None and (rel is None or rel_logits_proj is None):
        raise ValueError(
            "relative_sink_flex_attention requires either rel_logits or (rel, rel_logits_proj)."
        )

    if not query.is_cuda:
        if rel_logits is None:
            rel_logits = torch.einsum(
                "sbhd,de->bhse", cast(Tensor, rel), cast(Tensor, rel_logits_proj)
            )
        return _eager_relative_sink_attention(
            query,
            key,
            value,
            rel_logits,
            sink,
            q_depths=q_depths,
            kv_depths=kv_depths,
            q_seg_ids=q_seg_ids,
            kv_seg_ids=kv_seg_ids,
            is_ancestor=is_ancestor,
            window=window,
            out_dtype=out_dtype,
        )

    q_len, batch, n_q, head_dim = (int(d) for d in query.shape)
    kv_len, n_kv = int(key.shape[0]), int(key.shape[2])
    extent = (
        int(rel_logits.shape[-1])
        if rel_logits is not None
        else int(cast(Tensor, rel_logits_proj).shape[-1])
    )
    pad_q_len = flex_padded_length(q_len)
    pad_kv_len = flex_padded_length(kv_len)

    (
        query,
        key,
        value,
        rel_logits,
        rel,
        sink,
        q_depths,
        kv_depths,
        q_seg_ids,
        kv_seg_ids,
    ) = _pad_attention_inputs(
        query,
        key,
        value,
        rel_logits,
        rel,
        sink,
        q_depths,
        kv_depths,
        q_seg_ids,
        kv_seg_ids,
        q_pad=pad_q_len - q_len,
        kv_pad=pad_kv_len - kv_len,
    )

    block_mask = _get_or_create_block_mask(
        q_depths=q_depths,
        kv_depths=kv_depths,
        q_seg_ids=q_seg_ids,
        kv_seg_ids=kv_seg_ids,
        is_ancestor=is_ancestor,
        window=window,
        cache=block_mask_cache,
        cache_key=(
            structure_signature,
            window,
            pad_q_len,
            pad_kv_len,
            str(query.device),
        ),
    )

    # Reuse the exact depth tensors closed over by block_mask.mask_mod so
    # TorchDynamo's `score_mod.kv_depths is mask_mod.kv_depths` guard always
    # holds across layers, activation-checkpoint recomputes, and cached steps.
    mask_mod = getattr(block_mask, "mask_mod", None)
    score_q_depths = cast(Tensor, getattr(mask_mod, "_art_q_depths", q_depths))
    score_kv_depths = cast(Tensor, getattr(mask_mod, "_art_kv_depths", kv_depths))

    q_bhqd = query.permute(1, 2, 0, 3).contiguous()
    k_bhkd = key.permute(1, 2, 0, 3).contiguous()
    v_bhkd = value.permute(1, 2, 0, 3).contiguous()
    rel_bhqd = rel.permute(1, 2, 0, 3).contiguous() if rel is not None else None
    chunk_kwargs = {
        "q_depths": score_q_depths,
        "kv_depths": score_kv_depths,
        "extent": extent,
        "batch": batch,
        "head_dim": head_dim,
        "block_mask": block_mask,
        "kernel_opts": _flex_kernel_options(q_bhqd.device, head_dim, q_bhqd.dtype),
        "flex_fn": _get_compiled_flex_attention(has_window=window is not None),
    }

    chunks = _plan_flex_head_chunks(
        batch=batch, n_q=n_q, n_kv=n_kv, pad_q_len=pad_q_len, extent=extent
    )
    if len(chunks) == 1:
        rl = (
            rel_logits
            if rel_logits is not None
            else torch.matmul(cast(Tensor, rel_bhqd), cast(Tensor, rel_logits_proj))
        )
        output = _run_flex_head_chunk(q_bhqd, k_bhkd, v_bhkd, rl, sink, **chunk_kwargs)
        return output.permute(2, 0, 1, 3)[:q_len].to(out_dtype)

    from functools import partial

    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    use_ckpt = torch.is_grad_enabled() and rel_logits is None
    ckpt_fn = partial(_run_flex_head_chunk_from_rel, **chunk_kwargs)
    out_parts: list[Tensor] = []
    for q0, q1, kv0, kv1 in chunks:
        q_c = q_bhqd[:, q0:q1].contiguous()
        k_c = k_bhkd[:, kv0:kv1].contiguous()
        v_c = v_bhkd[:, kv0:kv1].contiguous()
        sink_c = sink[:, q0:q1].contiguous()
        if rel_logits is not None:
            out_c = _run_flex_head_chunk(
                q_c, k_c, v_c, rel_logits[:, q0:q1].contiguous(), sink_c, **chunk_kwargs
            )
        elif use_ckpt:
            out_c = cast(
                Tensor,
                _torch_checkpoint(
                    ckpt_fn,
                    q_c,
                    k_c,
                    v_c,
                    cast(Tensor, rel_bhqd)[:, q0:q1].contiguous(),
                    cast(Tensor, rel_logits_proj),
                    sink_c,
                    use_reentrant=False,
                    preserve_rng_state=False,
                ),
            )
        else:
            out_c = _run_flex_head_chunk_from_rel(
                q_c,
                k_c,
                v_c,
                cast(Tensor, rel_bhqd)[:, q0:q1].contiguous(),
                cast(Tensor, rel_logits_proj),
                sink_c,
                **chunk_kwargs,
            )
        out_parts.append(out_c)

    output = torch.cat(out_parts, dim=1)
    return output.permute(2, 0, 1, 3)[:q_len].to(out_dtype)


__all__ = [
    "INKLING2_FLEX_DYNAMIC_ENV",
    "_BLACKWELL_BACKWARD_KERNEL_OPTIONS",
    "_eager_relative_sink_attention",
    "_get_or_create_block_mask",
    "_plan_flex_head_chunks",
    "flex_padded_length",
    "inkling2_flex_dynamic_enabled",
    "raise_recompile_limits",
    "relative_sink_flex_attention",
]
