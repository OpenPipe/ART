"""Torch flex-flash compatibility patches for ART context parallel.

Remove the dLSE portion once torch upstream threads grad_logsumexp into the
flash flex backward path. Keep the block-sparse tile patch until FA4 exposes a
public autograd-compatible tile override for CUTE flex attention.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import json
import logging
import math
import os
from typing import Any, cast

import torch
from torch._dynamo.utils import counters

_PATCH_APPLIED = False
_TILE_PATCH_APPLIED = False
_DQ_POSTPROCESS_PATCH_APPLIED = False
_SM90_PACK_GQA_PATCH_APPLIED = False
_SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = False
_SM90_BLOCK_SPARSE_PDL_CACHE_NAME = "bwd_art_pdl_v1"
_DETERMINISTIC_BWD_PATCH_APPLIED = False
_FLASH_TRITON_BACKWARD_HEAD_DIMS = frozenset({64})
_FLASH_BACKWARD_COMPATIBILITY_KEY = "bwd_ART_TRITON_BACKWARD_VERSION"
SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY = "bwd_ART_SHORT_TRITON_BWD"
_FLASH_BACKWARD_OVERRIDE_LOGGED: set[int] = set()
_logger = logging.getLogger(__name__)


def _use_triton_flash_backward(head_dim: int, deterministic: bool) -> bool:
    return deterministic or head_dim in _FLASH_TRITON_BACKWARD_HEAD_DIMS


def flash_backward_compatibility_options(
    kernel_options: Mapping[str, Any], head_dim: int
) -> Mapping[str, Any]:
    # A cached Inductor graph skips lowering. Version affected HOP inputs so
    # an older compiled FLASH backward cannot bypass the new routing rule.
    if (
        kernel_options.get("BACKEND") == "FLASH"
        and head_dim in _FLASH_TRITON_BACKWARD_HEAD_DIMS
    ):
        return {**kernel_options, _FLASH_BACKWARD_COMPATIBILITY_KEY: 1}
    return kernel_options


def _record_flash_backward_override(head_dim: int) -> None:
    # Only the explicit affected set may allocate a log key (currently one).
    if head_dim not in _FLASH_TRITON_BACKWARD_HEAD_DIMS:
        return
    counters["art"]["flex_flash_backward_override"] += 1
    if head_dim in _FLASH_BACKWARD_OVERRIDE_LOGGED:
        return
    _FLASH_BACKWARD_OVERRIDE_LOGGED.add(head_dim)
    rank = (
        str(torch.distributed.get_rank())
        if torch.distributed.is_initialized()
        else os.environ.get("RANK", "0")
    )
    _logger.warning(
        "ART_FLEX_ATTENTION_EVENT %s",
        json.dumps(
            {
                "event": "flex_flash_backward_override",
                "rank": rank,
                "head_dim": head_dim,
                "from_backend": "FLASH",
                "to_backend": "TRITON",
                "counter": "flex_flash_backward_override",
                "count": counters["art"]["flex_flash_backward_override"],
            }
        ),
    )


def _sm90_block_sparse_fwd_config(cute_interface: Any, head_dim: int, head_dim_v: int):
    del head_dim_v
    if int(head_dim) <= 128:
        return cute_interface.FwdConfig(128, 128, True, True)
    if int(head_dim) <= 192:
        return cute_interface.FwdConfig(128, 96, True, True)
    return cute_interface.FwdConfig(128, 64, True, True)


def _apply_flash_flex_block_sparse_tile_patch() -> None:
    global _TILE_PATCH_APPLIED
    if _TILE_PATCH_APPLIED:
        return

    try:
        import flash_attn.cute.interface as cute_interface  # ty: ignore[unresolved-import]
    except ModuleNotFoundError:
        _TILE_PATCH_APPLIED = True
        return

    cute_interface_any = cast(Any, cute_interface)
    original_tile_size_fwd_sm90 = cute_interface_any._tile_size_fwd_sm90

    def tile_size_fwd_sm90_art(
        head_dim,
        head_dim_v,
        is_causal,
        is_local,
        sparse_block_size_q=None,
    ):
        if sparse_block_size_q is not None:
            return _sm90_block_sparse_fwd_config(
                cute_interface,
                int(head_dim),
                int(head_dim_v),
            )
        return original_tile_size_fwd_sm90(
            head_dim,
            head_dim_v,
            is_causal,
            is_local,
            sparse_block_size_q=sparse_block_size_q,
        )

    cute_interface_any._tile_size_fwd_sm90 = tile_size_fwd_sm90_art
    _TILE_PATCH_APPLIED = True


def _sm90_block_sparse_dq_postprocess_atom_layout(
    *,
    arch: int,
    hdim: int,
    block_size: int,
    atom_layout: int,
    swap_ab: bool,
) -> int:
    if (
        int(arch) // 10 == 9
        and int(hdim) <= 64
        and int(block_size) == 64
        and int(atom_layout) == 2
        and not bool(swap_ab)
    ):
        return 1
    return int(atom_layout)


def _apply_flash_block_sparse_dq_postprocess_patch() -> None:
    global _DQ_POSTPROCESS_PATCH_APPLIED
    if _DQ_POSTPROCESS_PATCH_APPLIED:
        return

    try:
        import flash_attn.cute.interface as cute_interface  # ty: ignore[unresolved-import]
    except ModuleNotFoundError:
        _DQ_POSTPROCESS_PATCH_APPLIED = True
        return

    cute_interface_any = cast(Any, cute_interface)
    original_bwd_postprocess_convert = cute_interface_any._bwd_postprocess_convert

    def bwd_postprocess_convert_art(
        accum,
        output,
        scale,
        cu_seqlens,
        seqused,
        arch,
        dtype,
        hdim,
        block_size,
        num_threads,
        atom_layout,
        swap_ab,
        use_2cta_instrs=False,
        cluster_size=1,
        cu_total_m_blocks=None,
        sink_tensors=None,
        hdim_multiple_of=32,
        *,
        fake_mode,
    ):
        atom_layout = _sm90_block_sparse_dq_postprocess_atom_layout(
            arch=int(arch),
            hdim=int(hdim),
            block_size=int(block_size),
            atom_layout=int(atom_layout),
            swap_ab=bool(swap_ab),
        )
        return original_bwd_postprocess_convert(
            accum,
            output,
            scale,
            cu_seqlens,
            seqused,
            arch,
            dtype,
            hdim,
            block_size,
            num_threads,
            atom_layout,
            swap_ab,
            use_2cta_instrs=use_2cta_instrs,
            cluster_size=cluster_size,
            cu_total_m_blocks=cu_total_m_blocks,
            sink_tensors=sink_tensors,
            hdim_multiple_of=hdim_multiple_of,
            fake_mode=fake_mode,
        )

    setattr(
        bwd_postprocess_convert_art,
        "compile_cache",
        original_bwd_postprocess_convert.compile_cache,
    )
    cute_interface_any._bwd_postprocess_convert = bwd_postprocess_convert_art
    _DQ_POSTPROCESS_PATCH_APPLIED = True


def _should_disable_sm90_pack_gqa(
    *,
    arch: int,
    head_dim: int,
    head_dim_v: int,
    qhead_per_kvhead: int,
    tile_m: int,
) -> bool:
    """Disable SM90 FA4 `pack_gqa` when `tile_m % qhead_per_kvhead != 0` on wide heads.

    In FA4 CuTe DSL (`flash_fwd_sm90.py`), `pack_gqa=True` with `tile_m % qhead_per_kvhead != 0`
    (e.g. Qwen3.8-27B `head_dim=256`, `GQA=6`, `tile_m=128`) disables TMA Q/O loads and lowers
    MMA warpgroup registers from 240 to 224, triggering inner-loop register spilling and a ~6x
    forward throughput cliff (~113 vs ~685 TFLOP/s). Passing `pack_gqa=False` keeps TMA Q/O and
    240 MMA registers with bit-identical output and LSE.
    """
    return (
        int(arch) // 10 == 9
        and int(qhead_per_kvhead) > 1
        and max(int(head_dim), int(head_dim_v)) > 128
        and int(tile_m) > 0
        and int(tile_m) % int(qhead_per_kvhead) != 0
    )


def _apply_flash_sm90_pack_gqa_patch() -> None:
    global _SM90_PACK_GQA_PATCH_APPLIED
    if _SM90_PACK_GQA_PATCH_APPLIED:
        return

    try:
        import flash_attn.cute.interface as cute_interface  # ty: ignore[unresolved-import]
    except ModuleNotFoundError:
        _SM90_PACK_GQA_PATCH_APPLIED = True
        return

    cute_interface_any = cast(Any, cute_interface)
    original_flash_attn_fwd = cute_interface_any._flash_attn_fwd

    def flash_attn_fwd_art(
        q: Any,
        k: Any,
        v: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        pack_gqa = kwargs.get("pack_gqa")
        if pack_gqa is None and len(args) < 19:
            try:
                _arch = kwargs.get("_arch")
                arch = cute_interface_any._get_device_arch() if _arch is None else _arch
                num_head = int(q.shape[-2])
                num_head_kv = int(k.shape[-2])
                head_dim = int(q.shape[-1])
                head_dim_v = int(v.shape[-1])
                if num_head_kv > 0 and num_head % num_head_kv == 0:
                    qhead_per_kvhead = num_head // num_head_kv
                    tile_mn = kwargs.get("tile_mn")
                    if tile_mn is not None:
                        tile_m = int(tile_mn[0])
                    elif int(arch) // 10 == 9:
                        causal_eff, local_eff, _, _ = (
                            cute_interface_any._resolve_causal_local_window(
                                bool(kwargs.get("causal", False)),
                                kwargs.get("window_size_left"),
                                kwargs.get("window_size_right"),
                                kwargs.get("mask_mod"),
                            )
                        )
                        tile_m = int(
                            cute_interface_any._tile_size_fwd_sm90(
                                head_dim,
                                head_dim_v,
                                causal_eff,
                                local_eff,
                                kwargs.get("block_sparse_tensors") is not None,
                            ).m_block_size
                        )
                    else:
                        tile_m = 0
                    if _should_disable_sm90_pack_gqa(
                        arch=int(arch),
                        head_dim=head_dim,
                        head_dim_v=head_dim_v,
                        qhead_per_kvhead=qhead_per_kvhead,
                        tile_m=tile_m,
                    ):
                        kwargs = {**kwargs, "pack_gqa": False}
            except Exception:
                pass
        return original_flash_attn_fwd(q, k, v, *args, **kwargs)

    if hasattr(original_flash_attn_fwd, "compile_cache"):
        setattr(
            flash_attn_fwd_art,
            "compile_cache",
            original_flash_attn_fwd.compile_cache,
        )
    cute_interface_any._flash_attn_fwd = flash_attn_fwd_art
    _SM90_PACK_GQA_PATCH_APPLIED = True


def _upstream_block_sparse_bwd_has_pdl_wait(block_sparse_utils: Any) -> bool:
    for fn_name in ("_load_q_do_block_sm90", "produce_block_sparse_q_loads_bwd_sm90"):
        fn = getattr(block_sparse_utils, fn_name, None)
        if fn is None:
            continue
        try:
            source = inspect.getsource(fn)
        except (OSError, TypeError):
            continue
        if "griddepcontrol_wait" in source:
            return True
    return False


def _apply_flash_sm90_block_sparse_pdl_patch() -> None:
    """Insert missing SM90 PDL ``griddepcontrol_wait()`` in FA4 block-sparse backward.

    ``FlashAttentionBackwardPreprocess`` enables Hopper Programmatic Dependent
    Launch (PDL) and signals ``griddepcontrol_launch_dependents()`` before
    writing ``LSE_log2``/``dPsum`` and zeroing ``dQaccum``. While dense
    ``FlashAttentionBackwardSm90`` waits via ``griddepcontrol_wait()`` before
    loading ``LSE_log2``/``dPsum``, the block-sparse producer path
    (``_load_q_do_block_sm90``) omitted the wait, causing non-deterministic
    gradient corruption and NaNs on Hopper SM90 block-sparse flex backward.

    Because FA4's ``JITPersistentCache`` hashes only files under
    ``flash_attn/cute/``, we also redirect ``_flash_attn_bwd.compile_cache`` to
    a versioned cache namespace so stale pre-fix ``.o`` objects on disk cannot
    bypass the fix.
    """
    global _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED
    if _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED:
        return

    try:
        import flash_attn.cute.block_sparse_utils as block_sparse_utils  # ty: ignore[unresolved-import]
        import flash_attn.cute.interface as cute_interface  # ty: ignore[unresolved-import]
    except ModuleNotFoundError:
        _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = True
        return

    block_sparse_utils_any = cast(Any, block_sparse_utils)
    cute_interface_any = cast(Any, cute_interface)
    if not hasattr(block_sparse_utils_any, "_load_q_do_block_sm90"):
        _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = True
        return

    if _upstream_block_sparse_bwd_has_pdl_wait(block_sparse_utils_any):
        _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = True
        return

    try:
        from art.megatron.flex_attn._sm90_block_sparse_pdl import (
            load_q_do_block_sm90_with_pdl_wait,
        )
    except ModuleNotFoundError:
        _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = True
        return

    block_sparse_utils_any._load_q_do_block_sm90 = load_q_do_block_sm90_with_pdl_wait

    bwd_fn = getattr(cute_interface_any, "_flash_attn_bwd", None)
    if bwd_fn is not None and hasattr(bwd_fn, "compile_cache"):
        try:
            import flash_attn.cute.cache_utils as cache_utils  # ty: ignore[unresolved-import]

            bwd_fn.compile_cache = cast(Any, cache_utils).get_jit_cache(
                _SM90_BLOCK_SPARSE_PDL_CACHE_NAME
            )
        except ModuleNotFoundError:
            clear_fn = getattr(bwd_fn.compile_cache, "clear", None)
            if callable(clear_fn):
                clear_fn()

    _SM90_BLOCK_SPARSE_PDL_PATCH_APPLIED = True


def _patched_flash_backward_template_source(source: str) -> str:
    patched = source
    kernel_replacements = (
        (
            '{{def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DK", "DV", "Q_NUM_BLKS", "Q_IDX", "FULL_Q_NUM_BLKS", "FULL_Q_IDX")}}',
            '{{def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DLSE", "DK", "DV", "Q_NUM_BLKS", "Q_IDX", "FULL_Q_NUM_BLKS", "FULL_Q_IDX")}}',
        ),
        (
            '{{def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DK", "DV")}}',
            '{{def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DLSE", "DK", "DV")}}',
        ),
        (
            'def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DK", "DV")}}',
            'def_kernel("Q", "K", "V", "OUT", "D_OUT", "LSE", "DLSE", "DK", "DV")}}',
        ),
    )
    for before, after in kernel_replacements:
        if before in patched:
            patched = patched.replace(before, after, 1)
            break
    else:
        raise RuntimeError(
            "Unable to patch flash backward template: missing def_kernel signature"
        )
    lse_line = "        LSE,\n"
    if lse_line not in patched:
        raise RuntimeError(
            f"Unable to patch flash backward template: missing {lse_line!r}"
        )
    patched = patched.replace(
        lse_line,
        "        LSE,\n        dlse=DLSE,\n",
        1,
    )
    return patched


def apply_flash_flex_dlse_patch() -> None:
    global _PATCH_APPLIED
    _apply_flash_flex_block_sparse_tile_patch()
    _apply_flash_block_sparse_dq_postprocess_patch()
    _apply_flash_sm90_pack_gqa_patch()
    _apply_flash_sm90_block_sparse_pdl_patch()
    if _PATCH_APPLIED:
        return

    from torch._inductor.codegen.cutedsl.cutedsl_template import CuteDSLTemplate
    import torch._inductor.kernel.flex.flex_attention as flex_attention_mod
    import torch._inductor.kernel.flex.flex_flash_attention as flex_flash_mod
    from torch._inductor.lowering import lowerings

    flex_attention_any = cast(Any, flex_attention_mod)
    flex_flash_any = cast(Any, flex_flash_mod)

    if (
        "grad_logsumexp"
        in inspect.signature(
            flex_flash_mod.create_flex_flash_attention_backward_kernel
        ).parameters
    ):
        _PATCH_APPLIED = True
        return

    patched_template = CuteDSLTemplate(
        name="flash_attention_backward_cutedsl_dlse",
        source=_patched_flash_backward_template_source(
            flex_flash_mod.flash_attention_backward_cutedsl_template.source
        ),
    )
    original_lowering = flex_attention_mod.flex_attention_backward
    original_flash_builder = flex_flash_any.create_flex_flash_attention_backward_kernel

    def create_flex_flash_attention_backward_kernel_with_dlse(
        query,
        key,
        value,
        out,
        logsumexp,
        grad_out,
        grad_logsumexp,
        scale,
        kernel_options,
        sparse_q_block_size,
        sparse_kv_block_size,
        fw_subgraph_buffer=None,
        joint_subgraph_buffer=None,
        score_mod_other_buffers=None,
        mask_graph_buffer=None,
        q_num_blocks=None,
        q_indices=None,
        full_q_num_blocks=None,
        full_q_indices=None,
    ):
        if grad_logsumexp is None:
            return original_flash_builder(
                query,
                key,
                value,
                out,
                logsumexp,
                grad_out,
                scale,
                kernel_options,
                sparse_q_block_size,
                sparse_kv_block_size,
                fw_subgraph_buffer=fw_subgraph_buffer,
                joint_subgraph_buffer=joint_subgraph_buffer,
                score_mod_other_buffers=score_mod_other_buffers,
                mask_graph_buffer=mask_graph_buffer,
                q_num_blocks=q_num_blocks,
                q_indices=q_indices,
                full_q_num_blocks=full_q_num_blocks,
                full_q_indices=full_q_indices,
            )

        if not flex_flash_mod.ensure_flash_available():
            raise RuntimeError("CUTE flash attention not available")

        batch_size, num_heads, seq_len_q, head_dim = query.get_size()
        _, num_heads_kv, seq_len_kv, v_head_dim = value.get_size()
        device = query.get_device()
        dtype = query.get_dtype()
        assert device is not None

        grad_query_strides = flex_flash_mod.infer_dense_strides(
            [batch_size, num_heads, seq_len_q, head_dim], query.get_stride()
        )
        grad_query = flex_flash_mod.empty_strided(
            size=[batch_size, num_heads, seq_len_q, head_dim],
            stride=grad_query_strides,
            dtype=dtype,
            device=device,
        )
        grad_key_strides = flex_flash_mod.infer_dense_strides(
            [batch_size, num_heads_kv, seq_len_kv, head_dim], key.get_stride()
        )
        grad_key = flex_flash_mod.empty_strided(
            size=[batch_size, num_heads_kv, seq_len_kv, head_dim],
            stride=grad_key_strides,
            dtype=dtype,
            device=device,
        )
        grad_value_strides = flex_flash_mod.infer_dense_strides(
            [batch_size, num_heads_kv, seq_len_kv, v_head_dim], value.get_stride()
        )
        grad_value = flex_flash_mod.empty_strided(
            size=[batch_size, num_heads_kv, seq_len_kv, v_head_dim],
            stride=grad_value_strides,
            dtype=dtype,
            device=device,
        )
        output_layout = flex_flash_mod.FixedLayout(
            device=device,
            dtype=dtype,
            size=[batch_size, num_heads, seq_len_q, head_dim],
            stride=[flex_flash_mod.sympy.sympify(s) for s in grad_query.get_stride()],
        )

        sparse_q_block_size = flex_flash_any.V.graph.sizevars.guard_int(
            sparse_q_block_size
        )
        sparse_kv_block_size = flex_flash_any.V.graph.sizevars.guard_int(
            sparse_kv_block_size
        )

        choices: list[Any] = []
        input_nodes = [
            query,
            key,
            value,
            out,
            grad_out,
            logsumexp,
            grad_logsumexp,
            grad_key,
            grad_value,
        ]

        has_block_mask = mask_graph_buffer is not None
        if has_block_mask:
            assert q_indices is not None
            assert full_q_num_blocks is not None
            assert full_q_indices is not None
            input_nodes.extend(
                [
                    q_num_blocks,
                    q_indices,
                    full_q_num_blocks,
                    full_q_indices,
                ]
            )

        has_score_mod = (
            fw_subgraph_buffer is not None and joint_subgraph_buffer is not None
        )
        subgraphs = []
        if has_score_mod:
            subgraphs.append(fw_subgraph_buffer)
            subgraphs.append(joint_subgraph_buffer)
        if has_block_mask:
            subgraphs.append(mask_graph_buffer)

        with flex_flash_mod.patch_fixed_layout_indexer_for_cutedsl():
            error = patched_template.maybe_append_choice(
                choices,
                input_nodes=input_nodes,
                layout=output_layout,
                mutated_inputs=[grad_key, grad_value],
                subgraphs=subgraphs if subgraphs else None,
                SM_SCALE=scale,
                HAS_SCORE_MOD=has_score_mod,
                HAS_BLOCK_MASK=has_block_mask,
                SPARSE_Q_BLOCK_SIZE=sparse_q_block_size,
                SPARSE_KV_BLOCK_SIZE=sparse_kv_block_size,
            )

        for choice in choices:
            flex_flash_mod.wrap_choice_render_with_cutedsl_indexer(choice)

        if error or not choices:
            raise RuntimeError(f"CuteDSL template failed: {error}")

        template_output = choices[0].output_node()
        return (template_output, grad_key, grad_value, tuple())

    def flex_attention_backward_with_flash_dlse(*args, **kwargs):
        if kwargs:
            return original_lowering(*args, **kwargs)
        grad_logsumexp = args[6]
        if grad_logsumexp is None:
            return original_lowering(*args, **kwargs)

        (
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            fw_graph,
            joint_graph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        ) = args
        (
            _,
            _,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
            sparse_q_block_size,
            sparse_kv_block_size,
            mask_graph,
        ) = block_mask

        kernel_options, backend = (
            flex_attention_mod._sanitize_kernel_options_for_triton(kernel_options)
        )
        if backend != "FLASH":
            return original_lowering(*args, **kwargs)

        (
            query,
            key,
            value,
            logsumexp,
            grad_out,
            grad_logsumexp,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
        ) = flex_attention_mod.maybe_realize(
            [
                query,
                key,
                value,
                logsumexp,
                grad_out,
                flex_attention_mod.ExternKernel.require_contiguous(grad_logsumexp),
                kv_num_blocks,
                kv_indices,
                full_kv_num_blocks,
                full_kv_indices,
                q_num_blocks,
                q_indices,
                full_q_num_blocks,
                full_q_indices,
            ]
        )

        device = query.get_device()
        dtype = query.get_dtype()
        bq, _, seq_len_q, _ = query.get_size()
        bkv, _, seq_len_kv, _ = value.get_size()
        assert flex_attention_mod.V.graph.sizevars.evaluate_expr(
            flex_flash_mod.sympy.Eq(bq, bkv) | flex_flash_mod.sympy.Eq(bkv, 1)
        ), f"Bq and Bkv must broadcastable. Got Bq={bq} and Bkv={bkv}"
        if query.dtype != key.dtype or query.dtype != value.dtype:
            raise ValueError(
                "Backward pass with mixed query, key, and value dtype is not supported, "
                f"got query.dtype={query.dtype}, key.dtype={key.dtype}, and value.dtype={value.dtype}"
            )

        kernel_options = {
            k: flex_attention_mod.V.graph.sizevars.guard_int(v)
            if isinstance(v, flex_flash_mod.sympy.Symbol)
            else v
            for k, v in kernel_options.items()
        }
        kernel_options.setdefault(
            "FLOAT32_PRECISION", flex_attention_mod.get_float32_precision()
        )
        kernel_options.setdefault(
            "IS_DIVISIBLE",
            flex_attention_mod.V.graph.sizevars.statically_known_true(
                seq_len_q % 128 == 0
            )
            and flex_attention_mod.V.graph.sizevars.statically_known_true(
                seq_len_kv % 128 == 0
            ),
        )

        fwd_placeholder_inps = [
            flex_attention_mod.create_placeholder(name, dtype, device)
            for name, dtype in [
                ("score", dtype),
                ("b", torch.int32),
                ("h", torch.int32),
                ("m", torch.int32),
                ("n", torch.int32),
            ]
        ]
        fw_subgraph_buffer = flex_attention_mod.build_subgraph_buffer(
            fwd_placeholder_inps + list(score_mod_other_buffers), fw_graph
        )
        flex_attention_mod.freeze_irnodes(fw_subgraph_buffer)

        joint_placeholder_inps = fwd_placeholder_inps + [
            flex_attention_mod.create_placeholder("grad_score_mod", dtype, device)
        ]
        joint_graph.graph_module.graph.eliminate_dead_code()
        flex_attention_mod.validate_joint_graph(joint_graph.graph_module.graph)
        all_joint_outputs = flex_attention_mod.build_subgraph_buffer(
            joint_placeholder_inps + list(score_mod_other_buffers), joint_graph
        )
        flex_attention_mod.freeze_irnodes(all_joint_outputs)
        joint_outputs = flex_attention_mod.process_joint_outputs(
            all_joint_outputs, len(joint_placeholder_inps)
        )

        mask_graph_placeholder_inps = [
            flex_attention_mod.create_placeholder(name, dtype, device)
            for name, dtype in [
                ("b", torch.int32),
                ("h", torch.int32),
                ("m", torch.int32),
                ("n", torch.int32),
            ]
        ]
        mask_graph_buffer = flex_attention_mod.build_subgraph_buffer(
            mask_graph_placeholder_inps + list(mask_mod_other_buffers), mask_graph
        )
        flex_attention_mod.freeze_irnodes(mask_graph_buffer)

        if not flex_flash_any._use_flex_flash_attention_backward(
            fw_graph,
            mask_graph,
            backend=backend,
            joint_outputs=joint_outputs,
            score_mod_other_buffers=score_mod_other_buffers,
        ):
            return original_lowering(*args, **kwargs)

        needs_block_mask = not flex_flash_mod.is_trivial_mask_graph(
            mask_graph.graph_module
        )
        if (
            torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
            and needs_block_mask
        ):
            raise NotImplementedError(
                "Deterministic backward for flex_attention with block_mask using the FLASH backend "
                "is not yet implemented. The TRITON backend supports deterministic backward."
            )
        if torch.is_deterministic_algorithms_warn_only_enabled() and needs_block_mask:
            flex_attention_any.warnings.warn(
                "Deterministic backward for flex_attention with block_mask using the FLASH backend "
                "is not yet implemented. Running non-deterministic backward.",
            )

        score_is_trivial = flex_flash_mod.is_trivial_score_graph(fw_graph.graph_module)
        return create_flex_flash_attention_backward_kernel_with_dlse(
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            scale,
            kernel_options,
            sparse_q_block_size,
            sparse_kv_block_size,
            fw_subgraph_buffer=None if score_is_trivial else fw_subgraph_buffer,
            joint_subgraph_buffer=None
            if score_is_trivial
            else joint_outputs.grad_input,
            score_mod_other_buffers=list(score_mod_other_buffers),
            mask_graph_buffer=mask_graph_buffer if needs_block_mask else None,
            q_num_blocks=q_num_blocks if needs_block_mask else None,
            q_indices=q_indices if needs_block_mask else None,
            full_q_num_blocks=full_q_num_blocks if needs_block_mask else None,
            full_q_indices=full_q_indices if needs_block_mask else None,
        )

    flex_flash_any.create_flex_flash_attention_backward_kernel_with_dlse = (
        create_flex_flash_attention_backward_kernel_with_dlse
    )
    flex_attention_mod.flex_attention_backward = flex_attention_backward_with_flash_dlse
    lowerings[torch.ops.higher_order.flex_attention_backward] = (
        flex_attention_backward_with_flash_dlse
    )
    _PATCH_APPLIED = True


def apply_deterministic_flash_backward_patch() -> None:
    """Keep FLASH forward; use Triton backward for determinism or affected dims.

    FLASH saves natural-log LSE, whereas Triton consumes log2 LSE. Convert
    both the saved value and its cotangent at the existing lowering boundary.
    Head dimension 64 avoids the incorrect non-deterministic FLASH variant.
    """
    global _DETERMINISTIC_BWD_PATCH_APPLIED
    if _DETERMINISTIC_BWD_PATCH_APPLIED:
        return

    import torch._inductor.kernel.flex.flex_attention as flex_attention_mod
    from torch._inductor.lowering import lowerings

    operation = torch.ops.higher_order.flex_attention_backward
    original = lowerings[operation]

    def backward(
        query,
        key,
        value,
        out,
        logsumexp,
        grad_out,
        grad_logsumexp,
        fw_graph,
        joint_graph,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ):
        if kernel_options.get("BACKEND") == "FLASH":
            # Frontend wrappers mark head dimensions static. Guard the IR
            # value here as well so this choice cannot depend on an unguarded
            # symbolic size. This reads no device tensor data.
            head_dim = flex_attention_mod.V.graph.sizevars.guard_int(
                query.get_size()[-1]
            )
            deterministic = torch.are_deterministic_algorithms_enabled()
            short_triton_bwd = bool(
                kernel_options.get(SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY)
            )
            if short_triton_bwd or _use_triton_flash_backward(head_dim, deterministic):
                if not deterministic and not short_triton_bwd:
                    _record_flash_backward_override(head_dim)
                multiply = lowerings[torch.ops.aten.mul.Tensor]
                logsumexp = multiply(logsumexp, math.log2(math.e))
                if grad_logsumexp is not None:
                    grad_logsumexp = multiply(grad_logsumexp, math.log(2.0))
                kernel_options = {**kernel_options, "BACKEND": "TRITON"}
                # These are graph-cache / routing metadata, not Triton tuning options.
                kernel_options.pop(_FLASH_BACKWARD_COMPATIBILITY_KEY, None)
                kernel_options.pop(SHORT_DETERMINISTIC_BACKWARD_OPTION_KEY, None)
        # Normalize keyword calls too; the underlying lowering unpacks
        # positional HOP arguments. Neither form may bypass the dim guard.
        return original(
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            fw_graph,
            joint_graph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )

    cast(Any, flex_attention_mod).flex_attention_backward = backward
    lowerings[operation] = backward
    _DETERMINISTIC_BWD_PATCH_APPLIED = True
