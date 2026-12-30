# Built on nkilib's attention_const_max through its Difflet fork (attention_const_max_kernel.py)
# and on the gather-KV driver (gather_const_max_kernel.py): the query-block loop, the per-segment
# PSUM accumulators summed in SBUF and the normalization are the gather-KV kernel's, without the
# collective. Change: each query block attends to a list of key ranges of one local K/V.

"""Key-list const-max attention: each query block attends to a static list of key ranges.

For query block b (the kernel's own block, ``_max_sq_block_size()`` rows) and its ranges R_b:

    O_i = sum_{r in R_b} sum_{k in r} e^{s q_i.k - M} v_k / sum_{r in R_b} sum_{k in r} e^{s q_i.k - M}

One per-layer shift M for every range, so the ranges' partial sums add exactly (const-max). A key
outside R_b is never loaded. With R_b = [(0, S_k)] for every b this is dense const-max attention.
"""

from typing import Optional, Union

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.common_types import AttentionLayout
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental import neurotile as nt
from nkilib.experimental.attention.attention_const_max import (
    _O_TILE_SIZE,
    _KVBlockStream,
    _extract_dims,
    _has_vector_engine_exp,
    _make_q_loader,
    _prepare_softmax_max,
)
from difflet.backends.neuron.ops_impl.attention_const_max_kernel import (
    _shard_inputs,
    attention_const_max_core,
)
from difflet.backends.neuron.ops_impl.gather_const_max_kernel import (
    _EPS,
    _max_sq_block_size,
    _tile_rows,
)

_SEQ = AttentionLayout.SEQ_MAJOR


@nki.jit
def keylist_attention_const_max(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
    runs=None,
) -> nl.NkiTensor:
    """Const-max attention over a static key list per query block.

    Args:
        q: [N, S_q, d] (N = batch.heads) bf16 @ HBM.
        k, v: [N, S_k, d] bf16 @ HBM.
        softmax_max: the layer's const-max shift, a float or a [128, 1] f32 tensor.
        softmax_scale: defaults to 1/sqrt(d).
        runs: a tuple with one entry per query block (or a single entry, used for every query
            block); each entry is a tuple of key ranges ``(lo, hi)``, 0 <= lo < hi <= S_k, both
            multiples of 128 (hi may be S_k), the same for every head.

    Returns:
        o: [N, S_q, d] bf16.
    """
    N, S_q, d = _extract_dims(q, _SEQ)
    S_k = k.shape[1]
    kernel_assert(tuple(k.shape) == (N, S_k, d) and tuple(v.shape) == (N, S_k, d), "k, v must be [N, S_k, d] like q's N, d")
    kernel_assert(runs != None and len(runs) >= 1, "runs must list the key ranges of the query blocks")
    softmax_scale = d ** (-0.5) if softmax_scale == None else softmax_scale
    shift = _prepare_softmax_max(softmax_max)

    o = nl.ndarray(shape=(N, S_q, d), dtype=q.dtype, buffer=nl.shared_hbm)
    q_local, o_local, k_local, v_local, _ = _shard_inputs(q, k, v, o, q_layout=_SEQ)

    max_sq_block_size = _max_sq_block_size()
    q_scale = softmax_scale if _has_vector_engine_exp() else None
    for head_idx in range(q_local.shape[0]):
        q_loader = _make_q_loader(q_local[head_idx], q_layout=_SEQ, max_sq_block_size=max_sq_block_size,
                                  softmax_scale=q_scale)
        kernel_assert(
            len(runs) == 1 or len(runs) == q_loader.num_blocks,
            f"runs has {len(runs)} entries; the kernel has {q_loader.num_blocks} query blocks of {max_sq_block_size} rows",
        )
        row0 = 0
        for q_block_idx in range(q_loader.num_blocks):
            q_block, sq_block_size = q_loader.load(q_block_idx)
            tiles = _tile_rows(sq_block_size)
            acc = []  # sum over ranges of [P.V | sum P], f32 SBUF per output tile
            for _, rows in tiles:
                a = nl.ndarray(shape=(rows, d + 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=a, value=0.0)
                acc.append(a)
            for lo, hi in runs[q_block_idx % len(runs)]:
                kernel_assert(0 <= lo and lo < hi and hi <= S_k and lo % 128 == 0, f"bad key range ({lo}, {hi})")
                o_aug = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
                attention_const_max_core(
                    k_stream=_KVBlockStream(k_local[head_idx, lo:hi, :], layout=_SEQ),
                    v_stream=_KVBlockStream(v_local[head_idx, lo:hi, :], layout=_SEQ, transpose=False),
                    q_block=q_block,
                    o_aug_psums=o_aug,
                    softmax_max=shift,
                    softmax_scale=softmax_scale,
                )
                for t in range(len(tiles)):
                    nisa.tensor_tensor(dst=acc[t], data1=acc[t], data2=o_aug[t].data, op=nl.add)
            for t, (r0, rows) in enumerate(tiles):  # O = (P.V) / max(sum P, eps), as the gather-KV kernel
                denom = nl.ndarray(shape=(rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=denom, data=acc[t][:, d : d + 1], op0=nl.maximum, operand0=_EPS)
                inv = nl.ndarray(shape=(rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv, data=denom)
                out = nl.ndarray(shape=(rows, d), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=out, data=acc[t][:, :d], op0=nl.multiply, operand0=inv)
                nisa.dma_copy(dst=o_local[head_idx, row0 + r0 : row0 + r0 + rows, :], src=out)
            row0 += sq_block_size

    return o
