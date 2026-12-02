"""CuTe DSL SM90 block-sparse backward producer with Hopper PDL synchronization.

Upstream ``flash_attn.cute.flash_bwd_preprocess`` (SM90+) fires
``cute.arch.griddepcontrol_launch_dependents()`` immediately after loading
``O``/``dO``—before computing/writing ``dPsum``, zeroing ``dQaccum``, and
writing ``LSE_log2``—relying on ``FlashAttentionBackwardSm90`` (launched with
``use_pdl=True``) to execute ``cute.arch.griddepcontrol_wait()`` before reading
those outputs.

In ``flash_attn.cute.flash_bwd_sm90``, the dense producer path issues
``cute.arch.griddepcontrol_wait()`` right after ``load_K`` and ``load_Q`` and
before ``load_LSE``/``load_dPsum``. The block-sparse producer path
(``produce_block_sparse_q_loads_bwd_sm90`` -> ``_load_q_do_block_sm90``)
omitted that barrier, allowing ``FlashAttentionBackwardSm90`` to read unwritten
or stale ``LSE_log2``/``dPsum`` and race with ``dQaccum`` zeroing on Hopper.

This module intentionally omits ``from __future__ import annotations`` so
``cutlass.Constexpr`` remains a concrete runtime annotation for CuTe DSL's
AST preprocessor.
"""

import cutlass  # ty: ignore[unresolved-import]
from cutlass import const_expr  # ty: ignore[unresolved-import]
import cutlass.cute as cute  # ty: ignore[unresolved-import]


@cute.jit
def load_q_do_block_sm90_with_pdl_wait(
    m_block,
    producer_state_Q,
    producer_state_dO,
    pipeline_Q,
    pipeline_dO,
    load_K,
    load_V,
    load_Q,
    load_dO,
    load_LSE,
    load_dPsum,
    tma_copy_bytes_K,
    tma_copy_bytes_V,
    Q_stage_eq_dO_stage: cutlass.Constexpr,
    load_kv: bool,
):
    """Load one Q/dO block, syncing SM90 PDL before reading preprocess outputs."""
    if load_kv:
        pipeline_Q.producer_acquire(producer_state_Q, extra_tx_count=tma_copy_bytes_K)
        load_K(tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q))
    else:
        pipeline_Q.producer_acquire(producer_state_Q)
    load_Q(m_block, producer_state=producer_state_Q)
    if load_kv:
        # Wait for bwd preprocess to finish writing LSE_log2, dPsum, and zeroing dQaccum.
        cute.arch.griddepcontrol_wait()
    load_LSE(m_block, producer_state=producer_state_Q)

    producer_state_dO_cur = (
        producer_state_dO if const_expr(not Q_stage_eq_dO_stage) else producer_state_Q
    )
    if load_kv:
        pipeline_dO.producer_acquire(
            producer_state_dO_cur, extra_tx_count=tma_copy_bytes_V
        )
        load_V(tma_bar_ptr=pipeline_dO.producer_get_barrier(producer_state_dO_cur))
    else:
        pipeline_dO.producer_acquire(producer_state_dO_cur)
    load_dO(m_block, producer_state=producer_state_dO_cur)
    load_dPsum(m_block, producer_state=producer_state_dO_cur)

    producer_state_Q.advance()
    producer_state_dO.advance()
    return producer_state_Q, producer_state_dO
