# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Difflet: built on nkilib's attention_const_max (through its Difflet fork,
# attention_const_max_kernel.py), whose core loop and helpers this driver imports. Changes: a
# context-parallel driver around that core, with an in-kernel all-gather of K and V.

"""Gather-KV context-parallel attention: an in-kernel all-gather of K and V, then const-max attention.

Per rank of a CP group of size c: one coalesced all-gather of the rank's K and V into [c·N, S, d]
buffers, then every query block attends to the c gathered blocks through the const-max core, each
block into its own PSUM accumulator, summed in SBUF (f32). One per-layer shift M for every block
makes the blocks' sums add exactly:

    O_i = Σ_b Σ_{k∈b} e^{s q_i·k − M} v_k / Σ_b Σ_{k∈b} e^{s q_i·k − M}

Against the graph path (all-gather, then the const-max attention op) the collective and the
attention share one kernel.
"""

from typing import Optional, Union

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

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
from nkilib.core.utils.kernel_helpers import div_ceil
from difflet.backends.neuron.ops_impl.attention_const_max_kernel import (
    _key_bound_max,
    _shard_inputs,
    attention_const_max_core,
)

_EPS = 1e-30  # a row whose Σ P underflows divides by this, as attention_const_max clamps
_SEQ = AttentionLayout.SEQ_MAJOR


def _max_sq_block_size() -> int:
    """attention_const_max's query block: as many [128, d + 1] PSUM accumulators as banks allow."""
    mm1_buffer_banks = 2
    max_o_aug_banks = min(nl.tile_size.psum_num_banks - mm1_buffer_banks, 8)
    if nisa.get_nc_version() >= nisa.nc_version.gen4:  # bf16 PSUM
        return max_o_aug_banks * nl.tile_size.gemm_stationary_fmax
    return nl.tile_size.gemm_moving_fmax


def _tile_rows(sq_block_size: int):
    """(first row, rows) of each [128, ·] output tile of a query block."""
    return [(r0, min(_O_TILE_SIZE, sq_block_size - r0)) for r0 in range(0, sq_block_size, _O_TILE_SIZE)]


@nki.jit
def gather_attention_const_max(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    softmax_max: Union[float, nl.NkiTensor],
    softmax_scale: Optional[float] = None,
    replica_groups=None,
    num_workers: int = 1,
    k_txt: Optional[nl.NkiTensor] = None,
    v_txt: Optional[nl.NkiTensor] = None,
    txt_bound: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """Gather-KV CP self-attention: in-kernel all-gather of K and V, then const-max attention.

    Args:
        q: [N, S_q, d] (N = batch·heads) bf16 @ HBM: this rank's queries (with joint attention,
            its image rows and the text rows).
        k, v: [N, S, d] bf16 @ HBM, this rank's sequence block (gathered over the CP group).
        softmax_max: the layer's const-max shift over all keys (c·S, plus S_txt with a text
            segment), a float or a [128, 1] f32 tensor.
        softmax_scale: defaults to 1/sqrt(d).
        replica_groups: the CP groups (global ranks); num_workers: the CP group size c.
        k_txt, v_txt: [N, S_txt, d] bf16 @ HBM, joint attention's text K/V (replicated, local):
            one more segment after the c gathered blocks.
        txt_bound: [N, S_q, 1] int32 @ HBM, the valid text length per head (rows 0..127 read):
            text keys at index >= txt_bound are masked (attention_const_max's key bound).

    Returns:
        o: [N, S_q, d] bf16.
    """
    N, S_q, d = _extract_dims(q, _SEQ)
    S = k.shape[1]
    kernel_assert(tuple(k.shape) == (N, S, d) and tuple(v.shape) == (N, S, d), "k, v must be [N, S, d] like q's N, d")
    has_txt = k_txt != None
    kernel_assert(has_txt or txt_bound == None, "txt_bound needs k_txt / v_txt")
    if has_txt:
        S_txt = k_txt.shape[1]
        kernel_assert(tuple(k_txt.shape) == (N, S_txt, d) and tuple(v_txt.shape) == (N, S_txt, d), "k_txt, v_txt shape")
    if txt_bound != None:
        kernel_assert(tuple(txt_bound.shape) == (N, S_q, 1) and S_q >= 128, "txt_bound must be [N, S_q >= 128, 1]")
    softmax_scale = d ** (-0.5) if softmax_scale == None else softmax_scale
    shift = _prepare_softmax_max(softmax_max)
    if replica_groups is None:
        replica_groups = ()

    o = nl.ndarray(shape=(N, S_q, d), dtype=q.dtype, buffer=nl.shared_hbm)
    k_all = nl.ndarray(shape=(num_workers * N, S, d), dtype=k.dtype, buffer=nl.shared_hbm, name="gkv_k_all")
    v_all = nl.ndarray(shape=(num_workers * N, S, d), dtype=v.dtype, buffer=nl.shared_hbm, name="gkv_v_all")
    ncc.all_gather(srcs=[k, v], dsts=[k_all, v_all], replica_group=ReplicaGroup(replica_groups), collective_dim=0)

    q_local, o_local, _, _, _ = _shard_inputs(q, k, v, o, q_layout=_SEQ)
    blocks = []  # each rank's gathered block, sliced for this core as the queries are
    for j in range(num_workers):
        rows = slice(j * N, (j + 1) * N)
        _, _, k_j, v_j, _ = _shard_inputs(q, k_all[rows], v_all[rows], o, q_layout=_SEQ)
        blocks.append((k_j, v_j, None))
    if has_txt:  # the text segment: local, masked past txt_bound per head when given
        # Streamed from kernel-owned HBM copies, like the gathered blocks: streaming a text input over
        # more than one K/V block (S_txt > 1024) fails in neuronx-cc 2.28 (NCC_IBIR829, TensorCopy).
        k_txt_buf = nl.ndarray(shape=(N, S_txt, d), dtype=k_txt.dtype, buffer=nl.shared_hbm, name="gkv_k_txt")
        v_txt_buf = nl.ndarray(shape=(N, S_txt, d), dtype=v_txt.dtype, buffer=nl.shared_hbm, name="gkv_v_txt")
        nisa.dma_copy(dst=k_txt_buf, src=k_txt)
        nisa.dma_copy(dst=v_txt_buf, src=v_txt)
        _, _, k_t, v_t, bound_t = _shard_inputs(q, k_txt_buf, v_txt_buf, o, q_layout=_SEQ, key_bound=txt_bound)
        blocks.append((k_t, v_t, bound_t))
        if txt_bound != None:
            txt_key_index = nl.ndarray(shape=(128, div_ceil(S_txt, 128)), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(dst=txt_key_index, pattern=[[128, div_ceil(S_txt, 128)]], offset=0, channel_multiplier=1)

    max_sq_block_size = _max_sq_block_size()
    q_scale = softmax_scale if _has_vector_engine_exp() else None
    for head_idx in range(q_local.shape[0]):
        q_loader = _make_q_loader(q_local[head_idx], q_layout=_SEQ, max_sq_block_size=max_sq_block_size,
                                  softmax_scale=q_scale)
        txt_shift = None  # the text segment's per-K-tile shift: M, plus BIG past the bound
        if has_txt and txt_bound != None:
            txt_shift = _key_bound_max(blocks[-1][2][head_idx], txt_key_index, shift)
        row0 = 0
        for q_block_idx in range(q_loader.num_blocks):
            q_block, sq_block_size = q_loader.load(q_block_idx)
            tiles = _tile_rows(sq_block_size)
            acc = []  # Σ over blocks of [P·V | Σ P], f32 SBUF per output tile
            for _, rows in tiles:
                a = nl.ndarray(shape=(rows, d + 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=a, value=0.0)
                acc.append(a)
            for k_j, v_j, bound_j in blocks:
                o_aug = nt.psum_pool(tile_size=(_O_TILE_SIZE, d + 1), element_shape=(sq_block_size, d + 1))
                attention_const_max_core(
                    k_stream=_KVBlockStream(k_j[head_idx], layout=_SEQ),
                    v_stream=_KVBlockStream(v_j[head_idx], layout=_SEQ, transpose=False),
                    q_block=q_block,
                    o_aug_psums=o_aug,
                    softmax_max=shift if bound_j == None else txt_shift,
                    softmax_scale=softmax_scale,
                    per_k_tile_max=bound_j != None,
                )
                for t in range(len(tiles)):
                    nisa.tensor_tensor(dst=acc[t], data1=acc[t], data2=o_aug[t].data, op=nl.add)
            for t, (r0, rows) in enumerate(tiles):  # O = (P·V) · 1 / max(Σ P, eps), as attention_const_max
                denom = nl.ndarray(shape=(rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=denom, data=acc[t][:, d : d + 1], op0=nl.maximum, operand0=_EPS)
                inv = nl.ndarray(shape=(rows, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=inv, data=denom)
                out = nl.ndarray(shape=(rows, d), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=out, data=acc[t][:, :d], op0=nl.multiply, operand0=inv)
                nisa.dma_copy(dst=o_local[head_idx, row0 + r0 : row0 + r0 + rows, :], src=out)
            row0 += sq_block_size

    return o
