"""MAGI-2 routed experts: the expert-FFN stage of the EP-32 MoE block (trn2, LNC2), our own NKI kernel.

The MoE block owns routing, sort, dispatch / combine and the collectives; this stage computes, per dispatched
row-head slot, ``ys[s] = bf16(expert_f32(xg[tidx[s]]))`` with the slot's local expert (unweighted: the combine
weights are applied in the MoE block's combine). Interface (v1.2):

* ``xg [NR + 1, 256]`` bf16 HBM: the rank's dispatched row-heads, row ``NR`` all zeros;
* ``tidx [T_max * 128]`` int32: per slot the row of ``xg`` (slot ``128 t + p`` of tile ``t``); pads -> ``NR``;
* ``texp [T_max]`` int32: tile -> local expert 0..95;
* ``ntile [1, 1]`` int32 HBM: the tile count. Layout: every expert's tiles are contiguous, start at a multiple of
  ``RX_ALIGN`` tiles and number a multiple of ``RX_ALIGN`` (pad slots -> the zero row), with no gaps in
  ``[0, ntile)``. Table entries at or past ``ntile`` are never trusted (reads are clamped, defaults filled here);
* ``ys [>= T_max * 128, 256]`` bf16 HBM (out): slot order, rows ``[0, 128 ntile)`` written (more rows past them may
  be written with zeros / garbage up to ``(ntile + 12 RX_ALIGN) * 128`` on tiny counts; moe never reads them).

Weights per rank (``pack_routed_experts``, this module owns the packing), bf16, tile-major so every weight DMA
moves 10 / 5 KiB contiguous per partition:

* ``rx_wgu [L, 96, 128, 2, 2560]``: ``wgu[l, e, p, k, c] = W_gate[f][128 k + p, c]`` (c < 1280) and
  ``W_up[f][128 k + p, c - 1280]`` (c >= 1280), f = 96 rank + e the flat expert;
* ``rx_wd [L, 96, 128, 10, 256]``: ``wd[l, e, p, j, o] = W_down[f][128 j + p, o]``.

Algorithm. Groups of GT = RX_ALIGN tiles (N = 128 GT rows) of one expert. Per group:

* x: one indirect gather (M = GT) of the group's rows -> ``xr [128, GT, 256]``, partition q holding slots
  ``q GT .. q GT + GT - 1`` (the index tile is tidx tile-major, transposed on the PE from a [tiles, 128] load);
  8 PE transposes -> ``xT [128, 2, N]`` (column ``128 u + q`` = slot ``q GT + u``).
* GEMM1 weights-stationary (stationary ``wgu[:, k, 128-col block]``, moving ``xT[:, k, N]``): gate / up ``[128
  hidden, N]`` in PSUM per hidden block j, SwiGLU7 on the fp32 values at the eviction (ACT gelu_apprx_sigmoid +
  ACT u + 1, DVE clamp + DVE min(., F7) * u) -> ``hT [128, 10, N]`` bf16 (the expert's one rounding of the hidden).
* down activation-stationary (stationary ``hT[:, j, 128 u..]``, moving ``wd[:, j, 256]``): rows ``[128 q, 256]``
  per u in PSUM (fp32 over the 10 hidden blocks) -> bf16 -> ``ys`` rows ``[128 t0, 128 (t0 + GT))``, one contiguous
  2 KiB run per partition.

Pipeline (keep the PE fed: an idle gap > ~100 ns throttles it to 50% for ~18 us): step s of a chunk runs GEMM1 of
group l + 1 interleaved with down of group l (its hidden came from the previous step), the transposes of group
l + 2 and the gather of group l + 3; the weights of group l + 2 are loaded during step l into SBUF slot
``(l + 2) % 2`` only when its expert differs from group l's (runtime DMA count 0/1), so each expert is read at most
twice per program and the matmuls always read static slots. A fori loop over chunks of CG groups; the two LNC2
programs split the groups [0, ng) as [0, nch CG) and [ng - nch CG, ng) with nch = ceil(ceil(ng / 2) / CG), equal
trip counts (overlap computed twice, identical values). Chunk tables (experts, gather indices) are prefetched one
chunk ahead.
"""

from __future__ import annotations

import contextlib

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

from .dense_kernels import F7, P, _imax, _imin

RX_ALIGN = 4  # tiles per expert alignment (the sort pads each expert to a multiple of this)
D, I_EXP, NLOC = 256, 1280, 96
KT, JT = D // P, I_EXP // P
JQ = JT // 2  # GEMM1 / eviction blocks of 2 hidden chunks
PSUM_BANK = 2048  # bytes per partition
ORDER = True  # each step's instructions in program order (the scheduler bunched the down matmuls -> PE waits)


# ------------------------------------------------------------------------------------------------ packing


def pack_routed_layer(w_gate, w_up, w_down):
    """One layer's experts. w_gate / w_up [E, 256, 1280], w_down [E, 1280, 256] (x @ W orientation, bf16) ->
    (wgu [E, 128, 2, 2560], wd [E, 128, 10, 256])."""
    import torch

    E = w_gate.shape[0]

    def kt(w):  # [E, 256, C] -> [E, 128, 2, C]
        return w.reshape(E, KT, P, -1).permute(0, 2, 1, 3)

    wgu = torch.cat([kt(w_gate), kt(w_up)], dim=-1).contiguous()
    wd = w_down.reshape(E, JT, P, D).permute(0, 2, 1, 3).contiguous()
    return wgu, wd


def pack_routed_experts(ck, layers: list[int], rank: int) -> dict:
    """``rank``'s expert tensors (flat experts 96 rank .. 96 rank + 95) stacked over ``layers``: rx_wgu
    [L, 96, 128, 2, 2560], rx_wd [L, 96, 128, 10, 256] bf16. Reads only the rank's rows when ``ck`` has
    ``get_slice`` (safetensors)."""
    import torch

    lo, hi = NLOC * rank, NLOC * (rank + 1)
    wgu, wd = [], []
    for l in layers:
        p = f"block.layers.{l}.mlp.moe_mlp."
        get = (lambda n: ck.get_slice(p + n)[lo:hi]) if hasattr(ck, "get_slice") else \
            (lambda n: ck.get(p + n)[lo:hi].contiguous())
        a, b = pack_routed_layer(*(get(n).to(torch.bfloat16) for n in ("W_gate", "W_up", "W_down")))
        wgu.append(a)
        wd.append(b)
    return {"rx_wgu": torch.stack(wgu), "rx_wd": torch.stack(wd)}


# ------------------------------------------------------------------------------------------------ kernel


def _last_dim(t) -> int:
    return len(t.shape) - 1


def _clamp(v, lo: int, hi: int):
    return _imin(_imax(v, lo), hi)


def _dyn(t, pattern, off, idim: int):
    """HBM view of ``t`` with ``pattern`` at ``off`` units of dim ``idim`` (an int or a runtime scalar)."""
    if isinstance(off, int):
        return t.ap(pattern=pattern, offset=off * int(np.prod(t.shape[idim + 1:])))
    return t.ap(pattern=pattern, offset=0, scalar_offset=off, indirect_dim=idim)


OOB_ROW = 1 << 23  # an index past every table (skipped by the indirect DMAs), exact in fp32


def _layer_col(layer, n_layers: int):
    """[128, 1] fp32: NLOC 128 layer + p on partition p (layer an int, or a runtime int32 scalar < n_layers). The
    runtime case reads row ``layer`` of an iota table through HBM with a dynamic offset (a scalar_store feeding a
    DMA lands the DMA on an engine without HWDGE: neuronx-cc NCC_INLA001)."""
    t = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    if isinstance(layer, int):
        ti = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=ti, pattern=[[0, 1]], offset=layer * NLOC * P, channel_multiplier=1)
        nisa.tensor_copy(dst=t, src=ti, engine=nisa.engine.gpsimd)
        return t
    tab = nl.ndarray((n_layers, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=tab, pattern=[[1, P]], offset=0, channel_multiplier=NLOC * P)
    h = nl.ndarray((n_layers, P), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=h, src=tab)
    ti = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ti, src=h.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=layer, indirect_dim=0))
    nisa.tensor_copy(dst=t, src=ti, engine=nisa.engine.gpsimd)
    return t


def _load_experts(texp, ng, gw, n_e: int, GT: int, te1):
    """te1 [1, n_e] int32 = texp[GT (gw + j)] (0 past ng). Runtime counts in the DMA only, never 0 (a DMA with a
    runtime count of 0 never completes on trn2): a window wholly past the end reads the last valid entry into its
    first column instead (harmless for the groups past the end)."""
    nisa.memset(dst=te1, value=0)
    ce = _clamp(ng - gw, 1, n_e)
    nisa.dma_copy(dst=te1.ap(pattern=[[n_e, 1], [1, ce], [1, 1]], offset=0),
                  src=_dyn(texp, [[1, 1], [GT, ce], [1, 1]], _imin(gw, _imax(ng - 1, 0)) * GT, _last_dim(texp)))


def _bcast_experts(te1, ones, teb, n_e: int):
    """teb [128, n_e] fp32 = te1 [1, n_e] on every partition (a K = 1 matmul with ones; ids < 256 exact in bf16)."""
    tb = nl.ndarray((1, n_e), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tb, src=te1, engine=nisa.engine.gpsimd)
    pt = _psum((P, n_e), nl.float32, 7, 1024)
    nisa.nc_matmul(dst=pt, stationary=ones, moving=tb)
    nisa.tensor_copy(dst=teb, src=pt, engine=nisa.engine.vector)


def _load_tidx(tidx, nt, gi, n_i: int, GT: int, PAD: int, ti):
    """ti [GT n_i, 128] int32 <- tidx rows of tiles GT gi .. GT (gi + n_i) - 1 (PAD past ntile); count never 0."""
    nisa.memset(dst=ti, value=PAD)
    ci = _clamp(nt - gi * GT, 1, n_i * GT)
    nisa.dma_copy(dst=ti.ap(pattern=[[P, ci], [1, P]], offset=0),
                  src=_dyn(tidx, [[P, ci], [1, P]], _imin(gi * GT, _imax(nt - 1, 0)) * P, _last_dim(tidx)))


def _weight_rows(teb, wpo, pmb, widx, n: int, skip: bool):
    """widx [128, n] int32: for column s the flat weight row (wb + e) 128 + p of expert e = teb[:, s + 2]
    (wpo = 128 wb + p per partition). skip: partitions p > 0 get OOB_ROW (pmb = OOB_ROW (p > 0)) when that expert
    equals teb[:, s] (its slot already holds it; partition 0 always reloads identical data, so the DMA is never
    empty). A few tiny DVE ops per chunk (GpSimd tensor_scalar on trn2 has only add / multiply)."""
    g = nisa.engine.vector
    wf = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=wf, data=teb[:, 2:2 + n], op0=nl.multiply, operand0=float(P), op1=nl.add,
                       operand1=wpo[:, 0:1], engine=g)
    if skip:
        eq = nl.ndarray((P, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=eq, data1=teb[:, 2:2 + n], data2=teb[:, 0:n], op=nl.equal, engine=g)
        nisa.tensor_scalar(dst=eq, data=eq, op0=nl.multiply, operand0=pmb[:, 0:1], engine=g)
        nisa.tensor_tensor(dst=wf, data1=wf, data2=eq, op=nl.add, engine=g)
    nisa.tensor_copy(dst=widx, src=wf, engine=g)


def _psum(shape, dtype, bank: int, off: int = 0):
    return nl.ndarray(shape, dtype=dtype, buffer=nl.psum, address=(0, PSUM_BANK * bank + off))


def _psum_tiles(GT: int):
    """Fixed PSUM placement (PSUM cannot be loop-carried; re-created per loop body at the same addresses), so the
    pieces never alias (the allocator otherwise put a gate pair on the banks DVE was still evicting yacc from):
    gate pair banks 0-1, up pair 2-3, yacc 4-5 (GT <= 4), x^T 6; bank 7 for the small index transposes."""
    N = GT * P
    assert GT <= 4
    return (_psum((P, 2, N), nl.float32, 0), _psum((P, 2, N), nl.float32, 2), _psum((P, GT, D), nl.float32, 4),
            _psum((P, KT, N), nl.bfloat16, 6))


def _index_T(ti, idx, n: int):
    """idx [128, n] int32 = ti [n, 128]^T (values < 2^24: exact through fp32 and a PE transpose)."""
    tf = nl.ndarray((n, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tf, src=ti, engine=nisa.engine.gpsimd)
    pt = _psum((P, n), nl.float32, 7)
    nisa.nc_transpose(dst=pt, data=tf)
    nisa.tensor_copy(dst=idx, src=pt, engine=nisa.engine.vector)


def _gather(xg, idx, xr, GT: int):
    """xr [128, GT, 256] <- xg rows idx [128, GT] (column-major order -> xr's linear order: partition q holds the
    group's slots q GT .. q GT + GT - 1 when idx[:, u] is tile u's 128 indices). OOB indices are skipped."""
    nisa.dma_copy(dst=xr, src=xg.ap(pattern=[[D, P * GT], [1, D]], offset=0, vector_offset=idx, indirect_dim=0),
                  oob_mode=nisa.oob_mode.skip)


def _transpose_x(xr, tp, xT, GT: int):
    for u in range(GT):
        for k in range(KT):
            nisa.nc_transpose(dst=tp[:, k, P * u:P * (u + 1)], data=xr[:, u, P * k:P * (k + 1)])
    nisa.tensor_copy(dst=xT, src=tp, engine=nisa.engine.vector)


def _w_load(slot, w, widx):
    """slot [128, F] <- rows widx [128, 1] of w viewed as [L 96 128, F] (w [L, 96, 128, X...]); OOB rows skipped
    (the partition keeps its data)."""
    F = int(np.prod(slot.shape[1:]))
    rows = w.reshape((int(np.prod(w.shape)) // F, F))
    nisa.dma_copy(dst=slot, src=rows.ap(pattern=[[F, P], [1, F]], offset=0, vector_offset=widx, indirect_dim=0),
                  oob_mode=nisa.oob_mode.skip)


def _gemm1_pair(wgu_s, xT, hT, j0: int, N: int, pg, pu):
    """hT[:, j0:j0 + 2, :] = SwiGLU7(gate, up) of hidden chunks j0, j0 + 1: gate / up pairs in adjacent PSUM banks
    (pg, pu [128, 2, N] fp32) so each eviction instruction covers 2 N elements (ACT / DVE have ~165 ns fixed cost
    per instruction)."""
    for jj in range(2):
        j = j0 + jj
        for k in range(KT):
            nisa.nc_matmul(dst=pg[:, jj, :], stationary=wgu_s[:, k, P * j:P * (j + 1)], moving=xT[:, k, :],
                           accumulate=k > 0)
    for jj in range(2):
        j = j0 + jj
        for k in range(KT):
            nisa.nc_matmul(dst=pu[:, jj, :], stationary=wgu_s[:, k, I_EXP + P * j:I_EXP + P * (j + 1)],
                           moving=xT[:, k, :], accumulate=k > 0)
    # SwiGLU7 in fp32: min(gelu_apprx_sigmoid(g), F7) * clamp(u + 1, -6, 8) (swiglu7_evict, round_gu=False)
    fg = nl.ndarray((P, 2, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=fg, op=nl.gelu_apprx_sigmoid, data=pg)
    u1 = nl.ndarray((P, 2, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=u1, data=pu, op0=nl.add, operand0=1.0, engine=nisa.engine.scalar)  # 587 vs 688 ns
    nisa.tensor_scalar(dst=u1, data=u1, op0=nl.maximum, operand0=-6.0, op1=nl.minimum, operand1=8.0,
                       engine=nisa.engine.vector)
    nisa.scalar_tensor_tensor(dst=hT[:, j0:j0 + 2, :], data=fg, op0=nl.minimum, operand0=F7, op1=nl.multiply,
                              operand1=u1)


def _down_j(hT, wd_s, yacc, j: int, GT: int):
    for u in range(GT):
        nisa.nc_matmul(dst=yacc[:, u, :], stationary=hT[:, j, P * u:P * (u + 1)], moving=wd_s[:, j, :],
                       accumulate=j > 0)


def routed_experts(xg, tidx, texp, ntile, layer, wgu, wd, ys, *, GT: int = RX_ALIGN, CG: int = 16, LAG: int = 0):
    """ys[s] = bf16(expert_f32(xg[tidx[s]])) for the slots of tiles [0, ntile) (module docstring). ``layer``: int
    or runtime int32 scalar index into wgu / wd's first dim. GT tiles per group (a divisor of the layout's
    alignment), CG groups per loop iteration (even), LAG: down of a step starts after LAG GEMM1 pair blocks."""
    assert CG % 2 == 0 and CG >= 2 and 0 <= LAG <= JQ, (CG, LAG)
    N = GT * P
    PAD = xg.shape[0]  # pad / missing slots: an OOB row, skipped by the gather (their ys rows are garbage)
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0

    tnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=tnt, src=ntile)
    nt = nisa.scalar_load(tnt[0:1, 0:1])
    ng = nt // GT
    if npg == 1:
        nch = (ng + (CG - 1)) // CG
        start = 0
    else:
        half = (ng + 1) // 2
        nch = (half + (CG - 1)) // CG
        start = 0 if pid == 0 else _imax(ng - nch * CG, 0)

    # per-partition constants: 128 * 96 * layer + p, and OOB_ROW * (p > 0)
    iop = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=iop, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    wpo = _layer_col(layer, wgu.shape[0])
    pmb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pmb, data=iop, op0=nl.minimum, operand0=1.0, op1=nl.multiply, operand1=float(OOB_ROW),
                       engine=nisa.engine.vector)

    # loop-carried state: weight slots, x / xT / hT rings, chunk tables (next and current)
    wgu_s = [nl.ndarray((P, KT, 2 * I_EXP), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    wd_s = [nl.ndarray((P, JT, D), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    xr = [nl.ndarray((P, GT, D), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    xT = [nl.ndarray((P, KT, N), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    hT = [nl.ndarray((P, JT, N), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(2)]
    teb_n = nl.ndarray((P, CG + 2), dtype=nl.float32, buffer=nl.sbuf)
    te1_n = nl.ndarray((1, CG + 2), dtype=nl.int32, buffer=nl.sbuf)
    ones = nl.ndarray((1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ti_n = nl.ndarray((CG * GT, P), dtype=nl.int32, buffer=nl.sbuf)
    idx_n = nl.ndarray((P, CG * GT), dtype=nl.int32, buffer=nl.sbuf)
    idx_c = nl.ndarray((P, CG * GT), dtype=nl.int32, buffer=nl.sbuf)
    widx_n = nl.ndarray((P, CG), dtype=nl.int32, buffer=nl.sbuf)
    widx_c = nl.ndarray((P, CG), dtype=nl.int32, buffer=nl.sbuf)
    pg, pu, yacc, tp = _psum_tiles(GT)

    # prologue: groups start .. start + 2 (weights of 0, 1; x of 0, 1, 2; GEMM1 of 0), tables of chunk 0
    te10 = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
    _load_experts(texp, ng, start, 2, GT, te10)
    teb0 = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
    _bcast_experts(te10, ones, teb0, 2)
    ti0 = nl.ndarray((3 * GT, P), dtype=nl.int32, buffer=nl.sbuf)
    _load_tidx(tidx, nt, start, 3, GT, PAD, ti0)
    idx0 = nl.ndarray((P, 3 * GT), dtype=nl.int32, buffer=nl.sbuf)
    _index_T(ti0, idx0, 3 * GT)
    w0 = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w0, data=teb0, op0=nl.multiply, operand0=float(P), op1=nl.add, operand1=wpo[:, 0:1],
                       engine=nisa.engine.gpsimd)
    widx0 = nl.ndarray((P, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=widx0, src=w0, engine=nisa.engine.gpsimd)
    for b in range(2):
        _w_load(wgu_s[b], wgu, widx0[:, b:b + 1])
        _w_load(wd_s[b], wd, widx0[:, b:b + 1])
    _load_experts(texp, ng, start, CG + 2, GT, te1_n)
    _load_tidx(tidx, nt, start + 3, CG, GT, PAD, ti_n)
    _gather(xg, idx0[:, 0:GT], xr[0], GT)
    _gather(xg, idx0[:, GT:2 * GT], xr[1], GT)
    _transpose_x(xr[0], tp, xT[0], GT)
    _transpose_x(xr[1], tp, xT[1], GT)
    _gather(xg, idx0[:, 2 * GT:3 * GT], xr[0], GT)
    for q in range(JQ):
        _gemm1_pair(wgu_s[0], xT[0], hT[0], 2 * q, N, pg, pu)
    _index_T(ti_n, idx_n, CG * GT)
    _bcast_experts(te1_n, ones, teb_n, CG + 2)
    _weight_rows(teb_n, wpo, pmb, widx_n, CG, skip=True)

    def body(i):
        pg, pu, yacc, tp = _psum_tiles(GT)
        g0 = start + i * CG
        nisa.tensor_copy(dst=idx_c, src=idx_n, engine=nisa.engine.gpsimd)
        nisa.tensor_copy(dst=widx_c, src=widx_n, engine=nisa.engine.gpsimd)
        _load_experts(texp, ng, g0 + CG, CG + 2, GT, te1_n)
        _load_tidx(tidx, nt, g0 + CG + 3, CG, GT, PAD, ti_n)
        for s in range(CG):
            with nl.no_reorder() if ORDER else contextlib.nullcontext():
                sl, so = s % 2, (s + 1) % 2
                _gather(xg, idx_c[:, GT * s:GT * (s + 1)], xr[so], GT)  # x of group l + 3
                _w_load(wgu_s[sl], wgu, widx_c[:, s:s + 1])  # gate / up of group l + 2 (slot freed by GEMM1(l))
                for q in range(JQ + LAG):
                    if q < JQ:
                        _gemm1_pair(wgu_s[so], xT[so], hT[so], 2 * q, N, pg, pu)  # GEMM1 of group l + 1
                    if q == 0:
                        _transpose_x(xr[sl], tp, xT[sl], GT)  # x of group l + 2
                    if q >= LAG:
                        for jj in range(2):
                            _down_j(hT[sl], wd_s[sl], yacc, 2 * (q - LAG) + jj, GT)  # down of group l
                yb = nl.ndarray((P, GT, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                # one instruction over both banks; on ACT (DVE carries the SwiGLU7 clamps / products): -3 ms/step
                nisa.tensor_copy(dst=yb, src=yacc, engine=nisa.engine.scalar)
                t0 = (g0 + s) * GT
                nisa.dma_copy(dst=ys.ap(pattern=[[GT * D, P], [1, GT * D]], offset=0, scalar_offset=t0 * P,
                                        indirect_dim=0), src=yb)
                _w_load(wd_s[sl], wd, widx_c[:, s:s + 1])  # down of group l + 2 (slot freed by down(l))
                if s == CG // 2:
                    _index_T(ti_n, idx_n, CG * GT)
                    _bcast_experts(te1_n, ones, teb_n, CG + 2)
                    _weight_rows(teb_n, wpo, pmb, widx_n, CG, skip=True)

    nl.fori_loop(0, nch, body, unroll=False)


# ------------------------------------------------------------------------------------------------ test entry


@nki.jit
def routed_experts_entry(xg, tidx, texp, ntile, wgu, wd, layer: int = 0, GT: int = RX_ALIGN, CG: int = 16,
                         LAG: int = 0, reps: int = 1):
    """ys [len(tidx), 256] bf16 (rows past 128 ntile unspecified)."""
    ys = nl.ndarray((int(np.prod(tidx.shape)), D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for _ in range(reps):
        routed_experts(xg, tidx, texp, ntile, layer, wgu, wd, ys, GT=GT, CG=CG, LAG=LAG)
    return ys


def routed_experts_ref(xg, tidx, texp, ntile: int, w_gate, w_up, w_down):
    """torch reference: [128 ntile, 256] bf16, ys[s] = bf16(expert_f32(xg[tidx[s]])) (expert_f32's roundings:
    bf16 operands, fp32 GEMMs, SwiGLU7 in fp32, bf16 hidden, fp32 down). w_* [96, ...] the rank's experts."""
    import torch

    from .reference import swiglu7_pair_f32

    xg, tidx, texp = torch.as_tensor(xg), torch.as_tensor(tidx).reshape(-1), torch.as_tensor(texp).reshape(-1)
    ys = torch.zeros(P * ntile, D, dtype=torch.bfloat16)
    te = texp[:ntile].long()
    for e in torch.unique(te).tolist():
        slots = (torch.nonzero(te == e).flatten()[:, None] * P + torch.arange(P)).flatten()
        x = xg[tidx[slots].long()].float()
        h = swiglu7_pair_f32(x @ w_gate[e].float(), x @ w_up[e].float()).to(torch.bfloat16)
        ys[slots] = (h.float() @ w_down[e].float()).to(torch.bfloat16)
    return ys
