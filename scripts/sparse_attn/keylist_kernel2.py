# Built on nkilib's attention_const_max through its Difflet fork (attention_const_max_kernel.py).
# ``_core_over_ranges`` is the fork's ``attention_const_max_core`` with one change: the K/V tiles
# come from a list of key ranges, and the MM1 / exp / MM2 pipeline and the PSUM accumulator run
# across the ranges without a break. The query-block loop, the normalization and the output store
# are the fork's ``_attention_const_max_compute``.

"""Key-list const-max attention, one pipeline per query block.

Same result as keylist_kernel.py: query block b attends to its key ranges R_b with one shift M,

    O_i = sum_{r in R_b} sum_{k in r} e^{s q_i.k - M} v_k / sum_{r in R_b} sum_{k in r} e^{s q_i.k - M}

Change from keylist_kernel.py: there, every range ran its own prologue and epilogue into its own
PSUM accumulator, added in SBUF. Here the ranges of a query block form one tile sequence: one
prologue, one epilogue, one accumulator, so a range costs its K/V loads and nothing else.
"""

from typing import Optional, Union

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.common_types import AttentionLayout
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil
from nkilib.experimental import neurotile as nt
from nkilib.experimental.attention.attention_const_max import (
    _O_TILE_SIZE,
    _P,
    _KVBlockStream,
    _extract_dims,
    _has_vector_engine_exp,
    _make_q_loader,
    _normalize,
    _prepare_softmax_max,
)
from difflet.backends.neuron.ops_impl.attention_const_max_kernel import _shard_inputs
from difflet.backends.neuron.ops_impl.gather_const_max_kernel import _max_sq_block_size

_SEQ = AttentionLayout.SEQ_MAJOR


def _core_over_ranges(
    k_head: nl.NkiTensor,
    v_head: nl.NkiTensor,
    ranges,
    q_block: nl.NkiTensor,
    o_aug_psums: nt.NDSlice,
    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
) -> None:
    """One query block over the K/V tiles of ``ranges`` (key ranges, multiples of 128), in order.

    k_head, v_head: [S_k, d] bf16 @ HBM (one head). q_block: [d, sq_block_size]. o_aug_psums: one
    [sq_tile_size, d + 1] PSUM tile per query slice, written in place. Pipeline as
    attention_const_max_core, over all the ranges' tiles: prologue (v_copy, MM1, exp), steady
    state (plus MM2 of the tile prologue_depth back), epilogue (the last MM2s).
    """
    d = _P
    sq_block_size = q_block.shape[1]
    num_output_tiles = o_aug_psums.shape[0]
    total_tiles = 0
    for lo, hi in ranges:
        total_tiles += (hi - lo) // _P

    scores_dtype = nl.bfloat16 if nisa.get_nc_version() >= nisa.nc_version.gen4 else nl.float32
    copy_engine = nisa.engine.scalar if _has_vector_engine_exp() else nisa.engine.vector

    prologue_depth = min(8, total_tiles)
    num_v_aug_buffers = prologue_depth + 1
    v_aug_all = nl.ndarray(shape=(_P, num_v_aug_buffers, d + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(v_aug_all[:, :, d : d + 1], 1.0)
    num_prob_buffers = prologue_depth + 1
    probs_all = nl.ndarray(shape=(_P, num_prob_buffers, sq_block_size), dtype=nl.bfloat16, buffer=nl.sbuf)

    kv_tile_idx = 0  # flat index across all ranges
    softmax_max_is_scalar = isinstance(softmax_max, (int, float))

    for lo, hi in ranges:
        k_stream = _KVBlockStream(k_head[lo:hi, :], layout=_SEQ)
        v_stream = _KVBlockStream(v_head[lo:hi, :], layout=_SEQ, transpose=False)
        for block_idx in range(k_stream.num_blocks):
            k_block = k_stream.load(block_idx)[0]
            v_block = v_stream.load(block_idx)
            tiles_in_block = k_block.shape[0]

            with nl.no_reorder():
                for local_tile in range(tiles_in_block):
                    v_buf = kv_tile_idx % num_v_aug_buffers
                    prob_buf = kv_tile_idx % num_prob_buffers

                    # v_copy(i): capture the V tile while its block buffer is valid
                    nisa.tensor_copy(
                        dst=v_aug_all[0:_P, v_buf, :d],
                        src=v_block[local_tile, 0].data[0:_P, :],
                        engine=copy_engine,
                    )

                    # MM1(i): K[d, 128]^T @ Q[d, Sq] -> scores[128, Sq]
                    scores = nl.ndarray(shape=(_P, sq_block_size), dtype=scores_dtype, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=scores[0:_P, :],
                        stationary=k_block[local_tile].data[:, 0:_P],
                        moving=q_block,
                    )

                    # exp(i): fused evict + scale + subtract-max + exp
                    if softmax_max_is_scalar:
                        tile_softmax_max = softmax_max
                    else:
                        tile_softmax_max = softmax_max[0:_P, :]
                    if _has_vector_engine_exp():
                        nisa.exponential(
                            dst=probs_all[0:_P, prob_buf, :],
                            src=scores[0:_P, :],
                            max_value=tile_softmax_max,
                        )
                    else:
                        nisa.activation(
                            dst=probs_all[0:_P, prob_buf, :],
                            data=scores[0:_P, :],
                            op=nl.exp,
                            scale=softmax_scale,
                            bias=tile_softmax_max,
                        )

                    # MM2(i - prologue_depth): only after the prologue is filled
                    prologue_filled = kv_tile_idx >= prologue_depth
                    if prologue_filled:
                        consume_idx = kv_tile_idx - prologue_depth
                        consume_v_buf = consume_idx % num_v_aug_buffers
                        consume_prob_buf = consume_idx % num_prob_buffers
                        should_accumulate = consume_idx != 0
                        cur_v_aug = v_aug_all[:, consume_v_buf, :]
                        for ot_idx in range(num_output_tiles):
                            sq_tile_size = o_aug_psums[ot_idx].data.shape[0]
                            nisa.nc_matmul(
                                dst=o_aug_psums[ot_idx].data,
                                stationary=probs_all[
                                    0:_P,
                                    consume_prob_buf,
                                    nl.ds(ot_idx * _O_TILE_SIZE, sq_tile_size),
                                ],
                                moving=cur_v_aug[0:_P, :],
                                accumulate=should_accumulate,
                            )

                    kv_tile_idx += 1

    # Epilogue: the remaining prologue_depth MM2s
    kernel_assert(kv_tile_idx == total_tiles, f"the ranges yielded {kv_tile_idx} K/V tiles, expected {total_tiles}")
    with nl.no_reorder():
        for i in range(prologue_depth):
            drain_idx = total_tiles - prologue_depth + i
            drain_v_buf = drain_idx % num_v_aug_buffers
            drain_prob_buf = drain_idx % num_prob_buffers
            should_accumulate = drain_idx != 0
            drain_v_aug = v_aug_all[:, drain_v_buf, :]
            for ot_idx in range(num_output_tiles):
                sq_tile_size = o_aug_psums[ot_idx].data.shape[0]
                nisa.nc_matmul(
                    dst=o_aug_psums[ot_idx].data,
                    stationary=probs_all[
                        0:_P,
                        drain_prob_buf,
                        nl.ds(ot_idx * _O_TILE_SIZE, sq_tile_size),
                    ],
                    moving=drain_v_aug[0:_P, :],
                    accumulate=should_accumulate,
                )


@nki.jit
def keylist_attention_const_max(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
    runs=None,
) -> nl.NkiTensor:
    """Const-max attention over a static key list per query block (arguments as
    keylist_kernel.py; here every range bound must be a multiple of 128)."""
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
        o_tiles = nt.tiles(o_local[head_idx], tile_size=(_O_TILE_SIZE, d))
        o_block_start = 0
        for q_block_idx in range(q_loader.num_blocks):
            q_block, sq_block_size = q_loader.load(q_block_idx)
            ranges = runs[q_block_idx % len(runs)]
            for lo, hi in ranges:
                kernel_assert(
                    0 <= lo and lo < hi and hi <= S_k and lo % 128 == 0 and hi % 128 == 0,
                    f"bad key range ({lo}, {hi})",
                )
            num_output_tiles = div_ceil(sq_block_size, _O_TILE_SIZE)
            o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
            _core_over_ranges(
                k_head=k_local[head_idx],
                v_head=v_local[head_idx],
                ranges=ranges,
                q_block=q_block,
                o_aug_psums=o_aug_psums,
                softmax_max=shift,
                softmax_scale=softmax_scale,
            )
            for output_tile_idx in range(num_output_tiles):
                o_out = _normalize(o_aug_psums[output_tile_idx].data)
                o_tiles[o_block_start + output_tile_idx, 0].store(o_out)
            o_block_start += num_output_tiles

    return o
