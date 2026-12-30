# Built on nkilib's attention_const_max through its Difflet fork (attention_const_max_kernel.py);
# ``_core_gathered`` is keylist_kernel2's ``_core_over_ranges`` with one change: the K/V tiles of a
# query block are loaded by indirect DMA (a gather over key rows named in an index table read at
# run time), a group of tiles per transfer, as nkilib's attention_tkg gathers its K/V blocks.

"""Key-list const-max attention with the key list read at run time.

Query block b attends to T key tiles (128 keys each) named by an index table, with one shift M:

    O_i = sum_{t < T} sum_{k in tile(b, t)} e^{s q_i.k - M} v_k / sum_{t < T} sum_{k in tile(b, t)} e^{s q_i.k - M}

T is static (the tables' last dimension); which tiles is data. Per group of ``group`` tiles: one
gather-transpose of the K rows into [d, 128 * n] and one gather of the V rows into [128, n * d],
then the MM1 / exp / MM2 pipeline of attention_const_max over the group's tiles. One pipeline and
one PSUM accumulator per query block, as keylist_kernel2.

Index tables (int32 @ HBM, one per query block, the same for every head), for key row r = 128 * tile + p:
  k_idx [num_query_blocks, 128, T]: k_idx[b, p, t] = 128 * tile(b, t) + p
      (dma_transpose gathers ``indices.T.flatten()``: tile t's 128 rows in order).
  v_idx [num_query_blocks, 128, T]: per gather group of n columns starting at c0, the table of
      ``v_gather_table``: dma_copy reads a [128, n] table column-major and fills the destination
      row-major, so the entry read m-th must name row 128 * tile(b, c0 + m % n) + m // n.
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
    _extract_dims,
    _has_vector_engine_exp,
    _make_q_loader,
    _normalize,
    _prepare_softmax_max,
)
from difflet.backends.neuron.ops_impl.attention_const_max_kernel import _shard_inputs
from difflet.backends.neuron.ops_impl.gather_const_max_kernel import _max_sq_block_size

_SEQ = AttentionLayout.SEQ_MAJOR


def _core_gathered(
    k2d: nl.NkiTensor,
    v2d: nl.NkiTensor,
    head_offset: int,
    k_idx_sb: nl.NkiTensor,
    v_idx_sb: nl.NkiTensor,
    num_tiles: int,
    group: int,
    q_block: nl.NkiTensor,
    o_aug_psums: nt.NDSlice,
    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
) -> None:
    """One query block over ``num_tiles`` gathered K/V tiles.

    k2d, v2d: [N * S_k, d] bf16 @ HBM (every head, flattened); head_offset: this head's first
    element in them. k_idx_sb: [128, num_tiles] uint32 @ SBUF; v_idx_sb: [128, num_tiles] int32 @
    SBUF (module docstring). q_block: [d, sq_block_size]. o_aug_psums: written in place.
    """
    d = _P
    sq_block_size = q_block.shape[1]
    num_output_tiles = o_aug_psums.shape[0]
    total_tiles = num_tiles

    scores_dtype = nl.bfloat16 if nisa.get_nc_version() >= nisa.nc_version.gen4 else nl.float32
    copy_engine = nisa.engine.scalar if _has_vector_engine_exp() else nisa.engine.vector

    prologue_depth = min(8, total_tiles)
    num_v_aug_buffers = prologue_depth + 1
    v_aug_all = nl.ndarray(shape=(_P, num_v_aug_buffers, d + 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(v_aug_all[:, :, d : d + 1], 1.0)
    num_prob_buffers = prologue_depth + 1
    probs_all = nl.ndarray(shape=(_P, num_prob_buffers, sq_block_size), dtype=nl.bfloat16, buffer=nl.sbuf)

    kv_tile_idx = 0  # flat index across all groups
    softmax_max_is_scalar = isinstance(softmax_max, (int, float))

    for c0 in range(0, num_tiles, group):
        n = min(group, num_tiles - c0)

        # K: gather the group's 128 * n key rows and transpose, [128 * n, d] -> [d, 128 * n].
        # An indirect dma_transpose takes a 4-d source.
        k_sb = nl.ndarray(shape=(_P, n * _P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_transpose(
            dst=k_sb.reshape_dim(1, (1, n * _P)).expand_dim(1),
            src=k2d.ap(
                pattern=[[d, _P * n], [1, 1], [1, 1], [1, d]],
                offset=head_offset,
                vector_offset=k_idx_sb[:, c0 : c0 + n],
                indirect_dim=0,
            ),
            axes=(3, 1, 2, 0),
            dge_mode=nisa.dge_mode.swdge,
        )
        # V: gather the same rows, partition p receiving key p of each of the n tiles: [128, n * d].
        v_sb = nl.ndarray(shape=(_P, n * d), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=v_sb,
            src=v2d.ap(
                pattern=[[d, _P * n], [1, d]],
                offset=head_offset,
                vector_offset=v_idx_sb[:, c0 : c0 + n],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.swdge,
        )

        with nl.no_reorder():
            for local_tile in range(n):
                v_buf = kv_tile_idx % num_v_aug_buffers
                prob_buf = kv_tile_idx % num_prob_buffers

                # v_copy(i)
                nisa.tensor_copy(
                    dst=v_aug_all[0:_P, v_buf, :d],
                    src=v_sb[0:_P, local_tile * d : (local_tile + 1) * d],
                    engine=copy_engine,
                )

                # MM1(i): K[d, 128]^T @ Q[d, Sq] -> scores[128, Sq]
                scores = nl.ndarray(shape=(_P, sq_block_size), dtype=scores_dtype, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=scores[0:_P, :],
                    stationary=k_sb[:, local_tile * _P : (local_tile + 1) * _P],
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
    kernel_assert(kv_tile_idx == total_tiles, f"the groups yielded {kv_tile_idx} K/V tiles, expected {total_tiles}")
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
    k_idx: nl.NkiTensor,
    v_idx: nl.NkiTensor,
    softmax_scale: Optional[float] = None,
    group: int = 16,
) -> nl.NkiTensor:
    """Const-max attention over the key tiles named by run-time index tables.

    Args:
        q: [N, S_q, d] (N = batch.heads) bf16 @ HBM.
        k, v: [N, S_k, d] bf16 @ HBM.
        softmax_max: the layer's const-max shift, a float or a [128, 1] f32 tensor.
        k_idx, v_idx: [num_query_blocks, 128, T] int32 @ HBM (module docstring), key rows within
            one head, the same for every head; v_idx built for this ``group``.
        softmax_scale: defaults to 1/sqrt(d).
        group: key tiles per gather.

    Returns:
        o: [N, S_q, d] bf16.
    """
    N, S_q, d = _extract_dims(q, _SEQ)
    S_k = k.shape[1]
    kernel_assert(tuple(k.shape) == (N, S_k, d) and tuple(v.shape) == (N, S_k, d), "k, v must be [N, S_k, d] like q's N, d")
    num_tiles = k_idx.shape[2]
    kernel_assert(k_idx.shape[1] == _P and tuple(v_idx.shape) == tuple(k_idx.shape), "k_idx, v_idx must be [query blocks, 128, T]")
    softmax_scale = d ** (-0.5) if softmax_scale == None else softmax_scale
    shift = _prepare_softmax_max(softmax_max)

    o = nl.ndarray(shape=(N, S_q, d), dtype=q.dtype, buffer=nl.shared_hbm)
    q_local, o_local, _, _, _ = _shard_inputs(q, k, v, o, q_layout=_SEQ)
    # The heads of this core, as _shard_inputs splits them: the gathers address K/V by absolute row.
    num_cores = nl.num_programs()
    kernel_assert(N % num_cores == 0, f"heads {N} must divide over {num_cores} cores")
    head_start = nl.program_id(0) * (N // num_cores)
    k2d = k.reshape((N * S_k, d))
    v2d = v.reshape((N * S_k, d))

    max_sq_block_size = _max_sq_block_size()
    q_scale = softmax_scale if _has_vector_engine_exp() else None
    for head_idx in range(q_local.shape[0]):
        q_loader = _make_q_loader(q_local[head_idx], q_layout=_SEQ, max_sq_block_size=max_sq_block_size,
                                  softmax_scale=q_scale)
        kernel_assert(
            k_idx.shape[0] == q_loader.num_blocks,
            f"the index tables have {k_idx.shape[0]} query blocks; the kernel has {q_loader.num_blocks} of {max_sq_block_size} rows",
        )
        head_offset = (head_start + head_idx) * S_k * d
        o_tiles = nt.tiles(o_local[head_idx], tile_size=(_O_TILE_SIZE, d))
        o_block_start = 0
        for q_block_idx in range(q_loader.num_blocks):
            q_block, sq_block_size = q_loader.load(q_block_idx)
            # This query block's tables. The DMA casts int32 -> uint32 for the transposing gather.
            k_idx_sb = nl.ndarray(shape=(_P, num_tiles), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=k_idx_sb, src=k_idx[q_block_idx])
            v_idx_sb = nl.ndarray(shape=(_P, num_tiles), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_idx_sb, src=v_idx[q_block_idx])

            num_output_tiles = div_ceil(sq_block_size, _O_TILE_SIZE)
            o_aug_psums = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
            _core_gathered(
                k2d=k2d,
                v2d=v2d,
                head_offset=head_offset,
                k_idx_sb=k_idx_sb,
                v_idx_sb=v_idx_sb,
                num_tiles=num_tiles,
                group=group,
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
