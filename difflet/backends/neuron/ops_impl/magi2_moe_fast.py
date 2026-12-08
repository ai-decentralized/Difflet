"""MAGI-2 MoE MLP block (layers 2-37), design Y ("fast"), as an inline NKI sub-kernel of the giga kernel.

Our own code. Pieces: the receiver sort (magi2_moe_y), the routed-expert FFN (routed_experts) and the dense GEMMs
(dense_kernels: split_head_T, shared_msse, merge_out).

y = merge_linear(routed) + shared_expert(xn) + modality_shared_expert(xn) on one rank's S rows; EP over all ranks,
rank r owns the flat experts [L r, L r + L) (L = 96), chip c = r // 4 the 384 experts of its heads hc0, hc0 + 1.

Per layer (both LNC2 programs run every step; "own rows" = the program's quarters of the rows):
  1. shared_msse (io): ws["mlp_ysm"] = shared + modality experts (fp32 rows).
  2. Sender, own rows, blocks inside one quarter jj (Q = S / 4 rows): x^T (load_rows_T); per head xs^T = split
     (split_head_T); routing (fp32-exact logits, sigmoid, top-6 on score + bias, weights L1-normalised x 4.9, bf16;
     pad rows not routed); xs rows by PE transposes. Send chunk d = 4 c + jj gets the rows' 2 heads of chip c and
     the row meta (selection bits of the chip's experts, ids / bf16 weights of both heads), magi2_moe_y layout.
  3. all_to_all over all ranks, all_gather in the chip -> xg (every row of every rank x the chip's 2 heads).
  4. y_sort -> tidx / texp / ntile (expert-contiguous slots), fc / wc (per row-head: its picks' slots / weights).
  5. routed_experts (io) -> ys[slot] = bf16(expert_f32(x)).
  6. Combine-local: per row-head of xg, sum_k w_k ys[fc_k] over the rank's own picks -> bf16 partial (cmb).
     _combine_compact: per out tile of 128 row-heads only its valid picks (~19% of the 768 entries; up to CAP =
     384 = 3 pick tiles, 192 per half of the entries, found by nc_find_index8 on the valid-prefix count), one
     indirect gather, three one-hot-times-weight matmuls into fp32 PSUM. If a half of an out tile has more than
     192 valid picks (not seen on the real routing; CAP 256 did overflow) the exact dense combine (_combine_dense:
     all 6 picks of every row-head, pads skipped) reruns the layer's cmb.
  7. reduce_scatter (add) in the chip, all_to_all back -> back [ranks, Q, 2, DH].
  8. Assembly, own rows: routed[:, head h] = the owning chip's partial (the bf16 sum of both for a shared head).
  9. merge_out (io): yo = bf16(routed merge^T + ysm).

Rounding: ys = bf16(expert); owner partial = bf16(sum_k w_k ys_k in fp32); the chip's reduce_scatter adds the 4
owner partials (bf16 collective); the sender adds the two chips' partials of a shared head (fp32 -> bf16).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import nki.lnc

from . import magi2_moe_y as my
from ..magi2.mlp import dense_kernels as dk
from ..magi2.mlp import routed_experts as rx

P = 128
EPS = 1e-12
WsSpec = my.WsSpec
SORT_TU = 8  # sort tasks per pipeline stage (two stages in flight; 4: +3 ms/step)
# "auto": compact combine + exact dense fallback on overflow; "compact" / "dense": one path (set the module
# attribute in tests / profiling; "compact" alone is exact only while no out tile overflows)
COMBINE = "auto"
FAST_WEIGHTS = ("moe_wsplit", "moe_router", "moe_bias", "rx_wgu", "rx_wd", "moe_wmerge", "moe_sh_w1", "moe_sh_w2",
                "moe_msh_w1", "moe_msh_w2", "moe_rinfo")


@dataclass(frozen=True)
class FCfg:
    """Static shapes of the block. Defaults: MAGI-2 preview, 540p, 32 ranks."""

    S: int = 3712
    H: int = 3072
    heads: int = 12               # MoE heads (d_head 256)
    E: int = 256                  # experts per head
    top_k: int = 6
    ranks: int = 32
    n_moe: int = 36
    ffn_shared: int = 1280
    route_scale: float = 4.9
    m_comb: int = 8               # row-heads per partition in a dense-combine group (fallback)
    comb_tiles: int = 3           # compact combine: pick tiles (128 picks) per out tile of 128 row-heads
    comb_w: int = 128             # compact combine: max out tiles per round (one per partition)
    block: int = 512              # sender row block (<= 512: one PSUM bank of split_head_T)

    @property
    def DH(self) -> int:
        return self.H // self.heads

    @property
    def flat(self) -> int:
        return self.heads * self.E

    @property
    def chips(self) -> int:
        return self.ranks // 4

    @property
    def KT(self) -> int:
        return self.H // P

    @property
    def y(self) -> my.YCfg:
        return my.YCfg(S=self.S, ranks=self.ranks, E=self.E, heads=self.heads, top_k=self.top_k, DH=self.DH,
                       n_moe=self.n_moe)

    def check(self):
        y = self.y
        y.check()
        assert self.DH == rx.D and y.L == rx.NLOC, "io's expert FFN: d_head 256, 96 experts per rank"
        assert self.E % 16 == 0 and self.H % P == 0 and self.top_k <= 8
        for c in range(self.chips):
            assert my.chip_heads(y, c)[0] + 1 < self.heads


def fcfg(cfg) -> FCfg:
    """FCfg from an FCfg or the giga config (S, H, ranks, n_moe)."""
    if isinstance(cfg, FCfg):
        return cfg
    return FCfg(S=cfg.S, H=cfg.H, ranks=cfg.ranks, n_moe=getattr(cfg, "n_moe", 36))


def chip_groups(ranks: int) -> list[list[int]]:
    return [[4 * c + i for i in range(4)] for c in range(ranks // 4)]


def head_owners(fc: FCfg) -> list[list[tuple[int, int]]]:
    """Per head h: the (chip, chip-local head) pairs holding experts of h (1 or 2 chips)."""
    own = [[] for _ in range(fc.heads)]
    for c in range(fc.chips):
        hc0, _ = my.chip_heads(fc.y, c)
        for hl in range(2):
            own[hc0 + hl].append((c, hl))
    return own


# ------------------------------------------------------------------------------------------------ workspace


def fast_workspace(cfg, lnc: int = 2) -> list[WsSpec]:
    """HBM workspace (allocated once by the giga kernel). shared_hbm at LNC2, private_hbm at LNC1 (tests)."""
    fc = fcfg(cfg)
    y = fc.y
    buf = nl.shared_hbm if lnc > 1 else nl.private_hbm
    bf = nl.bfloat16
    return [
        WsSpec("y_send", (fc.ranks * y.CU, y.DH), bf, buf),
        WsSpec("y_recv", (fc.ranks * y.CU, y.DH), bf, buf),
        WsSpec("y_xg", (y.NU, y.DH), bf, buf),
        WsSpec("y_ys", (y.ZY + P, y.DH), bf, buf),
        WsSpec("y_cmb", (y.NRH, y.DH), bf, buf),
        WsSpec("y_rs", (y.NRH // 4, y.DH), bf, buf),
        WsSpec("y_back", (y.NRH // 4, y.DH), bf, buf),
        WsSpec("y_routed", (fc.S, fc.H), bf, buf),
        WsSpec("y_ovf", (1, 2), nl.int32, buf),
    ] + my.sort_workspace(y, lnc) + dk.moe_dense_workspace(fc, lnc)


def workspace_bytes(cfg) -> int:
    tot = 0
    for s in fast_workspace(cfg):
        tot += int(np.prod(s.shape)) * (2 if s.dtype in (nl.bfloat16, nl.uint16) else 4)
    return tot


# ------------------------------------------------------------------------------------------------ packing


def pack_fast_layer(w, fc: FCfg, rank: int) -> dict:
    """One layer's tensors for ``rank`` from a reference.MoEWeights (checkpoint layouts)."""
    import torch

    from ..magi2.mlp.router_kernel import pack_router

    md = dk.moe_dense_dims(fc)
    d = dk.pack_moe_dense_layer(w.split, w.merge, w.shared_fc1, w.shared_fc2, w.msse_fc1, w.msse_fc2, fc.heads,
                                md.CW)
    d["moe_router"] = pack_router(w.gate, fc.heads)
    d["moe_bias"] = w.bias.float()
    L = fc.y.L
    lo = L * rank
    wgu, wd = rx.pack_routed_layer(*(t[lo:lo + L].to(torch.bfloat16) for t in (w.w_gate, w.w_up, w.w_down)))
    d["rx_wgu"], d["rx_wd"] = wgu, wd
    return d


def pack_fast(fc: FCfg, layers: list, rank: int) -> dict:
    """FAST_WEIGHTS of ``rank``, stacked over the MoE layers (reference.MoEWeights list, kernel MoE order)."""
    import torch

    per = [pack_fast_layer(w, fc, rank) for w in layers]
    out = {n: torch.stack([d[n] for d in per]) for n in per[0]}
    out["moe_rinfo"] = torch.from_numpy(my.rank_info(fc.y, rank))
    return out


def pack_fast_shared_ck(cfg, ck, layers: list[int]) -> dict:
    """giga packer: the rank-independent tensors (moe_wsplit, moe_wmerge, moe_sh_w1/w2, moe_msh_w1/w2 (io's
    tile-major packing), moe_router, moe_bias), stacked over the MoE ``layers`` (checkpoint ids, kernel MoE order)."""
    import torch

    from ..magi2.mlp.router_kernel import pack_router

    fc = fcfg(cfg)
    out = dk.pack_moe_dense(fc, ck, layers)
    rt, bs = [], []
    for l in layers:
        p = f"block.layers.{l}.mlp.moe_mlp."
        rt.append(pack_router(ck.get(p + "gate").float(), fc.heads))
        bs.append(ck.get(p + "router.expert_bias_ema").float())
    out["moe_router"], out["moe_bias"] = torch.stack(rt), torch.stack(bs)
    return out


def pack_fast_experts_ck(cfg, ck, layers: list[int], rank: int) -> dict:
    """giga packer: ``rank``'s experts (rx_wgu, rx_wd; io's packing, ~6.8 GB) and its moe_rinfo."""
    import torch

    fc = fcfg(cfg)
    out = rx.pack_routed_experts(ck, layers, rank)
    out["moe_rinfo"] = torch.from_numpy(my.rank_info(fc.y, rank))
    return out


# ------------------------------------------------------------------------------------------------ helpers


def _sb(shape, dtype):
    return nl.ndarray(tuple(shape), dtype=dtype, buffer=nl.sbuf)


def _tile(n, rest, dtype, buffer=nl.sbuf):
    """[n, *rest] carved from a full [128, *rest] buffer (a tail tile starts at partition 0)."""
    t = nl.ndarray((P,) + tuple(rest), dtype=dtype, buffer=buffer)
    return t if n == P else t[0:n]


def _dyn(t, idx, pattern, offset=0):
    """HBM view of ``t`` at ``idx`` (int or runtime scalar) units of dim 0, plus a static ``offset``."""
    unit = int(np.prod(t.shape[1:]))
    if isinstance(idx, int):
        return t.ap(pattern=pattern, offset=offset + idx * unit)
    return t.ap(pattern=pattern, offset=offset, scalar_offset=idx, indirect_dim=0)


def _bar(t, npg):
    if npg > 1:
        nki.lnc.core_barrier(t, (0, 1))


def program_blocks(fc: FCfg, p: int, npg: int) -> list[tuple[int, int, int]]:
    """(jj, r0, n) row blocks of program p: its quarters jj, each in balanced blocks of <= fc.block rows."""
    Q = fc.S // 4
    out = []
    for jj in range(p * 4 // npg, (p + 1) * 4 // npg):
        for r0, n in dk.program_blocks(Q, 1, 0, fc.block, balanced=True):
            out.append((jj, jj * Q + r0, n))
    return out


# ------------------------------------------------------------------------------------------------ sender


def _route(fc: FCfg, xsT, t0: int, nt: int, g, bias, valid, pw2, bits, ids, wts):
    """Route rows [t0, t0 + nt) of one head. xsT [128, 2, B] bf16 (x^T of the head), g [128, 2, 3E] bf16 (packed
    router), bias [128, E] fp32, valid [nt, 1] fp32, pw2 [128, E] fp32 = 2^(e % 16). Outputs: bits [nt, E / 16]
    fp32 (selection words: sums of distinct powers of 2), ids [nt, K] uint16, wts [nt, K] bf16."""
    E, K = fc.E, fc.top_k
    ps = _tile(nt, (E,), nl.float32, nl.psum)
    i = 0
    for kk in range(2):
        for part in range(3):
            nisa.nc_matmul(dst=ps, stationary=xsT[:, kk, t0:t0 + nt], moving=g[:, kk, part * E:(part + 1) * E],
                           accumulate=(i > 0))
            i += 1
    s = _tile(nt, (E,), nl.float32)
    nisa.activation(dst=s, op=nl.sigmoid, data=ps)
    sel = _tile(nt, (E,), nl.float32)
    nisa.tensor_tensor(dst=sel, data1=s, data2=bias[0:nt], op=nl.add)
    top8 = _tile(nt, (8,), nl.float32)
    nisa.max8(dst=top8, src=sel)
    wsel = _tile(nt, (E,), nl.float32)
    wsum = _tile(nt, (1,), nl.float32)
    nisa.scalar_tensor_tensor(dst=wsel, data=sel, op0=nl.greater_equal, operand0=top8[:, K - 1:K], op1=nl.multiply,
                              operand1=s, reduce_op=nl.add, reduce_res=wsum)
    nisa.tensor_scalar(dst=wsum, data=wsum, op0=nl.maximum, operand0=EPS)
    rsum = _tile(nt, (1,), nl.float32)
    nisa.reciprocal(dst=rsum, data=wsum)
    nisa.tensor_tensor(dst=rsum, data1=rsum, data2=valid, op=nl.multiply)
    wv_full = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
    wv = wv_full[0:nt]
    nisa.tensor_scalar(dst=wv, data=wsel, op0=nl.multiply, operand0=rsum, op1=nl.multiply, operand1=fc.route_scale)
    mb = nl.ndarray((P, E // 16, 16), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=mb[0:nt], data=wv_full.reshape((P, E // 16, 16))[0:nt], op0=nl.greater,
                              operand0=0.0, op1=nl.multiply, operand1=pw2.reshape((P, E // 16, 16))[0:nt])
    nisa.tensor_reduce(dst=bits, op=nl.add, data=mb[0:nt], axis=(2,))
    w8 = _tile(nt, (8,), nl.float32)
    nisa.max8(dst=w8, src=wv)
    i8 = _tile(nt, (8,), nl.uint32)
    scratch = _tile(nt, (E,), nl.float32)
    nisa.nc_match_replace8(dst=scratch, data=wv, vals=w8, imm=-1.0, dst_idx=i8)
    nisa.tensor_copy(dst=ids, src=i8[:, 0:K])
    nisa.tensor_copy(dst=wts, src=w8[:, 0:K])


def _sender(fc: FCfg, xn, row_mod, w, ws, mi, p: int, npg: int):
    y = fc.y
    H, heads, E, K, DH, KT = fc.H, fc.heads, fc.E, fc.top_k, fc.DH, fc.KT
    chips, Q, CU, MW, IW, B0 = fc.chips, y.Q, y.CU, y.MW, y.IW, y.B0
    NW = fc.flat // 16
    send = ws["y_send"]
    send16 = send.reshape((fc.ranks * CU * DH, 1)).view(nl.uint16)
    hc0s = [my.chip_heads(y, c)[0] for c in range(chips)]

    # router (all heads, partition = d within a 128 half) and selection bias on every partition
    g_all = _sb((P, heads, 2, 3 * E), nl.bfloat16)
    nisa.dma_copy(dst=g_all, src=_dyn(w["moe_router"], mi, [[3 * E, P], [DH * 3 * E, heads], [P * 3 * E, 2],
                                                             [1, 3 * E]]))
    bias_b = _sb((P, fc.flat), nl.float32)
    nisa.dma_copy(dst=bias_b, src=_dyn(w["moe_bias"], mi, [[0, P], [1, fc.flat]]))
    # 2^(e % 16) per expert column
    pe_i = _sb((P, E), nl.int32)
    nisa.iota(pe_i, pattern=[[1, E]], offset=0)
    nisa.tensor_scalar(dst=pe_i, data=pe_i, op0=nl.bitwise_and, operand0=15)
    one_i = _sb((P, E), nl.int32)
    nisa.memset(one_i, 1)
    nisa.tensor_tensor(dst=pe_i, data1=one_i, data2=pe_i, op=nl.left_shift)
    pw2 = _sb((P, E), nl.float32)
    nisa.tensor_copy(dst=pw2, src=pe_i)

    # the zero unit of every send chunk (the last one of the last chunk is xg's zero row ZX)
    if p == 0:
        z = _sb((fc.ranks, DH), nl.bfloat16)
        nisa.memset(z, 0.0)
        nisa.dma_copy(dst=send.ap(pattern=[[CU * DH, fc.ranks], [1, DH]], offset=(CU - 1) * DH), src=z)

    for (jj, r0, n) in program_blocks(fc, p, npg):
        tl = [(t0, min(P, n - t0)) for t0 in range(0, n, P)]
        xT = _sb((P, KT, n), nl.bfloat16)
        dk.load_rows_T(xn, r0, n, xT, KT, n)
        valid, xs_t, bits_t, ids_t, wts_t = [], [], [], [], []
        for (t0, nt) in tl:
            rm = _tile(nt, (1,), nl.int32)
            nisa.dma_copy(dst=rm, src=row_mod[r0 + t0:r0 + t0 + nt, :])
            vd = _tile(nt, (1,), nl.float32)
            nisa.tensor_scalar(dst=vd, data=rm, op0=nl.less, operand0=3)
            valid.append(vd)
            xs_t.append(_sb((P, heads, 2, P), nl.bfloat16))
            bits_t.append(_sb((P, NW), nl.float32))
            ids_t.append(_sb((P, heads, K), nl.uint16))
            wts_t.append(_sb((P, heads, K), nl.bfloat16))
        for h in range(heads):
            xsT = _sb((P, 2, n), nl.bfloat16)
            dk.split_head_T(xT, n, w["moe_wsplit"], mi, h, xsT)
            for ti, (t0, nt) in enumerate(tl):
                _route(fc, xsT, t0, nt, g_all[:, h], bias_b[:, h * E:(h + 1) * E], valid[ti], pw2,
                       bits_t[ti][0:nt, h * (E // 16):(h + 1) * (E // 16)], ids_t[ti][0:nt, h, :],
                       wts_t[ti][0:nt, h, :])
                pt = nl.ndarray((P, 2, P), dtype=nl.bfloat16, buffer=nl.psum)
                for kk in range(2):
                    nisa.nc_transpose(dst=pt[0:nt, kk, :], data=xsT[:, kk, t0:t0 + nt])
                nisa.tensor_copy(dst=xs_t[ti][0:nt, h], src=pt[0:nt])
        for ti, (t0, nt) in enumerate(tl):
            li = r0 + t0 - jj * Q
            meta = _sb((P, chips, MW), nl.uint16)
            nisa.tensor_copy(dst=meta[0:nt, :, 0:IW], src=bits_t[ti].reshape((P, chips, IW))[0:nt])
            idf = ids_t[ti].reshape((P, heads * K))
            wtf = wts_t[ti].view(nl.uint16).reshape((P, heads * K))
            for c in range(chips):
                h0 = hc0s[c]
                nisa.tensor_copy(dst=meta[0:nt, c, IW:IW + 2 * K], src=idf[0:nt, h0 * K:(h0 + 2) * K])
                nisa.tensor_copy(dst=meta[0:nt, c, IW + 2 * K:IW + 4 * K], src=wtf[0:nt, h0 * K:(h0 + 2) * K])
            for c in range(chips):
                h0 = hc0s[c]
                nisa.dma_copy(dst=send.ap(pattern=[[2 * DH, nt], [1, 2 * DH]],
                                          offset=((4 * c + jj) * CU + 2 * li) * DH), src=xs_t[ti][0:nt, h0:h0 + 2])
            nisa.dma_copy(dst=send16.ap(pattern=[[MW, nt], [4 * CU * DH, chips], [1, MW]],
                                        offset=jj * CU * DH + B0 + li * MW), src=meta[0:nt])


# ------------------------------------------------------------------------------------------------ combine


def _combine_dense(fc: FCfg, ws, p: int, npg: int):
    """cmb rows of this program = bf16(sum_k wc[row, k] ys[fc[row, k]]) over all 6 picks of every row-head (pads
    skipped by the gather): the exact fallback of _combine_compact."""
    y = fc.y
    K, DH, m = fc.top_k, y.DH, fc.m_comb
    mK = m * K
    G = P * m
    rows = y.NRH // npg
    assert rows % G == 0 and mK <= P, (rows, G, mK)
    ng = rows // G
    U = next(u for u in (4, 2, 1) if ng % u == 0)
    R0 = p * rows
    ff = ws["y_fc"].reshape((y.NRH * K // P, P))          # flat picks, 128 per row
    wcv = ws["y_wc"].reshape((y.NRH // m, mK))            # m row-heads' picks per row
    ys, cmb = ws["y_ys"], ws["y_cmb"]
    cmbv = cmb.reshape((y.NRH // m, m * DH))

    dpp = _sb((P, P), nl.int32)
    nisa.iota(dpp, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    ident = _sb((P, P), nl.bfloat16)
    nisa.tensor_scalar(dst=ident, data=dpp, op0=nl.equal, operand0=0)

    # gather buffers live across the loop: pad picks (fc = FPAD) are skipped by the gather and keep the buffer's
    # previous (finite) rows, which their zero weights cancel; zeroed once here
    gts = []
    for _ in range(U):
        g_ = _sb((P, mK, DH), nl.bfloat16)
        nisa.memset(g_, 0.0)
        gts.append(g_)

    def group(gi, u):
        # gi: group index within the program (int or runtime); rows [R0 + G gi, R0 + G gi + G)
        ftf = _sb((mK, P), nl.float32)
        nisa.dma_copy(dst=ftf, src=_dyn(ff, gi * mK, [[P, mK], [1, P]], offset=R0 * K))
        pt = nl.ndarray((P, mK), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=ftf)
        idx = _sb((P, mK), nl.int32)
        nisa.tensor_copy(dst=idx, src=pt)
        gt = gts[u]
        nisa.dma_copy(dst=gt, src=ys.ap(pattern=[[DH, P * mK], [1, DH]], offset=0, vector_offset=idx, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip)
        wt = _sb((P, mK), nl.bfloat16)
        nisa.dma_copy(dst=wt, src=_dyn(wcv, gi * P, [[mK, P], [1, mK]], offset=(R0 // m) * mK))
        dg = _sb((P, mK, P), nl.bfloat16)
        nisa.tensor_tensor(dst=dg, data1=ident.ap(pattern=[[P, P], [0, mK], [1, P]], offset=0),
                           data2=wt.ap(pattern=[[mK, P], [1, mK], [0, P]], offset=0), op=nl.multiply)
        out = _sb((P, m, DH), nl.bfloat16)
        for j2 in range(0, m, 2):
            acc = nl.ndarray((P, 2, DH), dtype=nl.float32, buffer=nl.psum)
            for jj in range(2):
                j = j2 + jj
                for k in range(K):
                    nisa.nc_matmul(dst=acc[:, jj, :], stationary=dg[:, j * K + k, :], moving=gt[:, j * K + k, :],
                                   accumulate=(k > 0))
            nisa.tensor_copy(dst=out[:, j2:j2 + 2, :], src=acc, engine=nisa.engine.scalar)
        nisa.dma_copy(dst=_dyn(cmbv, gi * P, [[m * DH, P], [1, m * DH]], offset=(R0 // m) * m * DH), src=out)

    if ng == U:
        for u in range(U):
            group(u, u)
    else:
        def body(i):
            for u in range(U):
                group(i * U + u, u)

        nl.fori_loop(0, ng // U, body, unroll=False)


def comb_geom(fc: FCfg, npg: int) -> tuple[int, int, int, int]:
    """(n_out, W, n_rnd, B) of the compact combine: a program's out tiles, out tiles per round (one per partition),
    rounds, rows li per out tile (out tile o = rows li in [B o, B o + B) of every chunk of the program, both heads:
    128 row-heads from different source ranks, so their pick counts are nearly independent)."""
    y = fc.y
    nchp = y.NCH // npg
    assert 64 % nchp == 0, ("compact combine: <= 64 chunks per program", nchp)
    B = 64 // nchp
    assert y.Q % B == 0, (y.Q, B)
    n_out = y.Q // B
    W = max(d for d in range(1, min(P, fc.comb_w) + 1) if n_out % d == 0)
    return n_out, W, n_out // W, B


def _combine_compact(fc: FCfg, ws, p: int, npg: int):
    """cmb rows of this program from the valid picks only (module docstring, step 6). Returns the overflow flag
    (runtime scalar, identical on both programs): 1 if an out tile had more than CAP / NQ valid picks in a half,
    whose cmb rows are then incomplete (the caller reruns _combine_dense).

    Out tile w = 128 row-heads j = (jl NCHP + c') 2 + hl (rows li = B w + jl of the program's chunks c0 + c', heads
    hl): 768 (row-head, pick) entries e = 6 j + k, ~19% valid; its output partition is j' = 64 hl + jl NCHP + c'. A round puts W out tiles on W partitions: valid
    flags, their inclusive prefix count, per half (384 entries) nc_find_index8 of the positions 1 .. CAP / 2 after
    the half's base -> the valid entries in order (missing ones -> a sentinel entry: slot FPAD, weight 0) -> slot,
    weight and j (nc_n_gather), PE-transposed so that pick c of a tile sits on partition c // CT, column c % CT
    (the order of an M = CT indirect gather). Per tile: one gather of CAP ys rows (pads skipped: stale finite
    rows, weight 0), S_u [pick, j'] = w [j'_pick == j'] (bf16, one DVE op per 128 picks), acc [j', :] = sum_u
    S_u^T Y_u (fp32 PSUM) -> bf16 cmb rows (one store per head)."""
    y = fc.y
    K, DH, CT, Q = fc.top_k, y.DH, fc.comb_tiles, y.Q
    NQ = 2
    CAP = CT * P
    CAPH = CAP // NQ
    E6 = P * K
    HE = E6 // NQ
    NE = E6 + 8                      # + sentinel entries (slot FPAD, weight 0, row 0)
    assert E6 < 1024 and CAPH % 8 == 0 and E6 % NQ == 0
    n_out, W, n_rnd, B = comb_geom(fc, npg)
    NCHP = y.NCH // npg
    c0 = p * NCHP
    UO = (4 if W % 4 == 0 else (2 if W % 2 == 0 else 1)) if B == 1 else 1   # out tiles per cmb store
    PR = 2 if W % 2 == 0 else 1                                             # out tiles per PSUM bank
    NY = 8
    ffl = ws["y_fc"].reshape((y.NRH * K,))
    wcl = ws["y_wc"].reshape((y.NRH * K,))
    ys, cmb = ws["y_ys"], ws["y_cmb"]
    cml = cmb.reshape((y.NRH * DH,))

    # constants: positions 1..CAPH, j = e // K per entry, j along the free axis
    pv = _sb((W, CAPH), nl.int32)
    nisa.iota(pv, pattern=[[1, CAPH]], offset=1)
    posv = _sb((W, CAPH), nl.float32)
    nisa.tensor_copy(dst=posv, src=pv)
    # entry e = 6 j + k of row-head j = (jl NCHP + c') 2 + hl -> output partition j' = 64 hl + jl NCHP + c'
    jt_i = _sb((W, P // 2, 2, K), nl.int32)
    nisa.iota(jt_i, pattern=[[1, P // 2], [P // 2, 2], [0, K]], offset=0)
    jtab = _sb((W, NE), nl.float32)
    nisa.memset(jtab[:, E6:NE], 0.0)
    nisa.tensor_copy(dst=jtab[:, 0:E6], src=jt_i.reshape((W, E6)))
    ij_i = _sb((P, P), nl.int32)
    nisa.iota(ij_i, pattern=[[1, P]], offset=0)
    iota_j = _sb((P, P), nl.float32)
    nisa.tensor_copy(dst=iota_j, src=ij_i)
    ft = _sb((W, NE), nl.float32)
    nisa.memset(ft[:, E6:NE], float(y.FPAD))
    wtf = _sb((W, NE), nl.float32)
    nisa.memset(wtf[:, E6:NE], 0.0)
    ybs = []
    for _ in range(NY):
        b = _sb((P, CT, DH), nl.bfloat16)
        nisa.memset(b, 0.0)
        ybs.append(b)
    ovf = _sb((W, 1), nl.float32)
    nisa.memset(ovf, 0.0)

    def entries(t, w0):
        """[W, B, NCHP, 2 K] view of table t (flat [NRH K]) for out tiles w0 .. w0 + W - 1 (entry order e)."""
        return t.ap(pattern=[[2 * K * B, W], [2 * K, B], [2 * K * Q, NCHP], [1, 2 * K]],
                    offset=(c0 * Q + B * w0) * 2 * K)

    for r in range(n_rnd):
        # ---- compaction: valid-pick lists of the round's out tiles
        w0 = r * W
        nisa.dma_copy(dst=ft[:, 0:E6], src=entries(ffl, w0))
        nisa.dma_copy(dst=wtf[:, 0:E6], src=entries(wcl, w0))
        vf = _sb((W, E6), nl.float32)
        nisa.tensor_scalar(dst=vf, data=ft[:, 0:E6], op0=nl.less, operand0=float(y.FPAD))
        pref = _sb((W, E6), nl.float32)
        nisa.tensor_scalar_cumulative(dst=pref, src=vf, op0=nl.add, op1=nl.add, imm0=0.0)
        pos = _sb((W, CAP), nl.uint32)
        for h in range(NQ):
            if h == 0:
                vals, base = posv, None
            else:
                base = pref[:, h * HE - 1:h * HE]
                vals = _sb((W, CAPH), nl.float32)
                nisa.tensor_scalar(dst=vals, data=posv, op0=nl.add, operand0=base)
            ph = pos[:, h * CAPH:(h + 1) * CAPH]
            for i in range(CAPH // 8):
                nisa.nc_find_index8(dst=ph[:, 8 * i:8 * i + 8], data=pref[:, h * HE:(h + 1) * HE],
                                    vals=vals[:, 8 * i:8 * i + 8])
            # missing (0xFFFFFFFF) -> 1023 + h HE -> the sentinel entry E6
            nisa.tensor_scalar(dst=ph, data=ph, op0=nl.bitwise_and, operand0=1023)
            nisa.tensor_scalar(dst=ph, data=ph, op0=nl.add, operand0=h * HE)
            nisa.tensor_scalar(dst=ph, data=ph, op0=nl.minimum, operand0=E6)
            oc = _sb((W, 1), nl.float32)
            if base is None:
                nisa.tensor_scalar(dst=oc, data=pref[:, HE - 1:HE], op0=nl.greater, operand0=float(CAPH))
            else:
                nisa.tensor_scalar(dst=oc, data=pref[:, (h + 1) * HE - 1:(h + 1) * HE], op0=nl.subtract,
                                   operand0=base, op1=nl.greater, operand1=float(CAPH))
            nisa.tensor_tensor(dst=ovf, data1=ovf, data2=oc, op=nl.add)
        lists = []
        for tab in (ft, wtf, jtab):
            l_ = _sb((W, CAP), nl.float32)
            nisa.nc_n_gather(dst=l_, data=tab, indices=pos)
            lists.append(l_)
        sl, wl, jl = lists
        # slots: partition c % 128, column c // 128 (the gather's index tile); w, j: partition c // CT, column c % CT
        ptx = nl.ndarray((P, CT, W), dtype=nl.float32, buffer=nl.psum)
        for t in range(CT):
            nisa.nc_transpose(dst=ptx[:, t, :], data=sl[:, t * P:(t + 1) * P])
        idxr = _sb((P, W, CT), nl.int32)
        nisa.tensor_copy(dst=idxr, src=ptx.ap(pattern=[[CT * W, P], [1, W], [W, CT]], offset=0))
        wq = _sb((P, W, CT), nl.float32)
        jq = _sb((P, W, CT), nl.float32)
        for l_, dst in ((wl, wq), (jl, jq)):
            ptw = nl.ndarray((P, CT, W), dtype=nl.float32, buffer=nl.psum)
            for u in range(CT):
                nisa.nc_transpose(dst=ptw[:, u, :], data=l_.ap(pattern=[[CAP, W], [CT, P]], offset=u))
            nisa.tensor_copy(dst=dst, src=ptw.ap(pattern=[[CT * W, P], [1, W], [W, CT]], offset=0))

        # ---- tiles: gather, one-hot x weight matmuls, cmb stores
        ob = None
        acc = None
        for o in range(W):
            yb = ybs[o % NY]
            nisa.dma_copy(dst=yb, src=ys.ap(pattern=[[DH, CAP], [1, DH]], offset=0, vector_offset=idxr[:, o, :],
                                            indirect_dim=0), oob_mode=nisa.oob_mode.skip)
            st = _sb((P, CT, P), nl.bfloat16)
            for u in range(CT):
                nisa.tensor_scalar(dst=st[:, u, :], data=iota_j, op0=nl.equal, operand0=jq[:, o, u:u + 1],
                                   op1=nl.multiply, operand1=wq[:, o, u:u + 1])
            if o % PR == 0:
                acc = nl.ndarray((P, PR, DH), dtype=nl.float32, buffer=nl.psum)
            for u in range(CT):
                nisa.nc_matmul(dst=acc[:, o % PR, :], stationary=st[:, u, :], moving=yb[:, u, :],
                               accumulate=(u > 0))
            if o % max(UO, PR) == 0:
                ob = _sb((P, max(UO, PR), DH), nl.bfloat16)
            if o % PR == PR - 1:
                a0 = o - (PR - 1)
                nisa.tensor_copy(dst=ob[:, a0 % max(UO, PR):a0 % max(UO, PR) + PR, :], src=acc,
                                 engine=nisa.engine.scalar)
            # cmb rows ((c0 + c') Q + li) 2 + hl of output partitions j' = 64 hl + jl NCHP + c'
            last = o % max(UO, PR) == max(UO, PR) - 1
            if last and B == 1:
                u0 = w0 + o - (UO - 1)          # first out tile (= row li) of the store
                for hl in range(2):
                    nisa.dma_copy(dst=cml.ap(pattern=[[2 * Q * DH, NCHP], [2 * DH, UO], [1, DH]],
                                             offset=(c0 * Q + u0) * 2 * DH + hl * DH),
                                  src=ob[64 * hl:64 * hl + 64, :, :])
            elif last:
                for v in range(PR):
                    wv = w0 + o - (PR - 1) + v
                    for hl in range(2):
                        for jl in range(B):
                            j0 = 64 * hl + jl * NCHP
                            nisa.dma_copy(dst=cml.ap(pattern=[[2 * Q * DH, NCHP], [1, DH]],
                                                     offset=(c0 * Q + B * wv + jl) * 2 * DH + hl * DH),
                                          src=ob[j0:j0 + NCHP, v, :])

    # ---- overflow flag: out tiles over capacity on this program -> both programs (HBM exchange) -> 0 / 1
    ones = _sb((W, 1), nl.bfloat16)
    nisa.memset(ones, 1.0)
    ovb = _sb((W, 1), nl.bfloat16)                     # <= NQ rounds: exact
    nisa.tensor_copy(dst=ovb, src=ovf)
    po = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=po, stationary=ovb, moving=ones)
    of = _sb((1, 1), nl.float32)
    nisa.tensor_scalar(dst=of, data=po, op0=nl.minimum, operand0=1.0)
    oi = _sb((1, 1), nl.int32)
    nisa.tensor_copy(dst=oi, src=of)
    if npg == 1:
        return nisa.scalar_load(oi[0:1, 0:1])
    xo = ws["y_ovf"]
    nisa.dma_copy(dst=xo[0:1, p:p + 1], src=oi)
    _bar(xo, npg)
    both = _sb((1, 2), nl.int32)
    nisa.dma_copy(dst=both, src=xo)
    fl = _sb((1, 1), nl.int32)
    nisa.tensor_tensor(dst=fl, data1=both[:, 0:1], data2=both[:, 1:2], op=nl.maximum)
    return nisa.scalar_load(fl[0:1, 0:1])


# ------------------------------------------------------------------------------------------------ assembly


def _assemble(fc: FCfg, ws, p: int, npg: int):
    """routed rows of this program from the chips' partials (back): one chip per head, two for a shared head."""
    y = fc.y
    Q, DH, chips, heads = y.Q, y.DH, fc.chips, fc.heads
    back, routed = ws["y_back"], ws["y_routed"]
    own = head_owners(fc)
    for (jj, r0, n) in program_blocks(fc, p, npg):
        for t0 in range(0, n, P):
            nt = min(P, n - t0)
            li = r0 + t0 - jj * Q
            bt = _sb((P, chips, 2, DH), nl.bfloat16)
            nisa.dma_copy(dst=bt[0:nt], src=back.ap(pattern=[[2 * DH, nt], [4 * Q * 2 * DH, chips], [1, 2 * DH]],
                                                     offset=(jj * Q * 2 + 2 * li) * DH))
            rt = _sb((P, heads, DH), nl.bfloat16)
            for h in range(heads):
                if len(own[h]) == 1:
                    c, hl = own[h][0]
                    nisa.tensor_copy(dst=rt[0:nt, h], src=bt[0:nt, c, hl])
                else:
                    (c0, h0), (c1, h1) = own[h]
                    nisa.tensor_tensor(dst=rt[0:nt, h], data1=bt[0:nt, c0, h0], data2=bt[0:nt, c1, h1], op=nl.add)
            nisa.dma_copy(dst=routed[r0 + t0:r0 + t0 + nt, :], src=rt[0:nt])


# ------------------------------------------------------------------------------------------------ the block


def _lref(lref, field, default=None):
    if isinstance(lref, dict):
        return lref.get(field, default)
    return getattr(lref, field, default)


def moe_fast_block(cfg, xn, yo, seg, row_mod, lref, w, ws, *, lag: int = 1):
    """Inline sub-kernel: yo [S, H] bf16 = the MoE MLP of xn [S, H] bf16 (layer lref; module docstring).

    lref: dict / LayerRef with ``moe_idx`` (int or NkiScalar; default l - 2). w: dict of FAST_WEIGHTS (stacked over
    the MoE layers; moe_rinfo [1, 8] int32 per rank). ws: dict of fast_workspace(cfg). row_mod [S, 1] int32 (3 =
    pad row: not routed); seg [1, 4] int32 (video_end, audio_end, text_end) for io's dense pieces."""
    fc = fcfg(cfg)
    fc.check()
    y = fc.y
    npg = nl.num_programs(0)
    p = nl.program_id(0) if npg > 1 else 0
    mi = _lref(lref, "moe_idx")
    if mi is None:
        mi = _lref(lref, "l") - 2
    g_all = ncc.ReplicaGroup([list(range(fc.ranks))])
    g_chip = ncc.ReplicaGroup(chip_groups(fc.ranks))

    dk.shared_msse(fc, xn, seg, mi, w, ws)
    _sender(fc, xn, row_mod, w, ws, mi, p, npg)
    _bar(ws["y_send"], npg)
    ncc.all_to_all(srcs=[ws["y_send"]], dsts=[ws["y_recv"]], replica_group=g_all, collective_dim=0)
    ncc.all_gather(srcs=[ws["y_recv"]], dsts=[ws["y_xg"]], replica_group=g_chip, collective_dim=0)
    my.y_sort(y, ws["y_xg"], w["moe_rinfo"], ws, mi, TU=SORT_TU)
    for name in ("y_tidx", "y_texp", "y_ntile", "y_fc", "y_wc"):
        _bar(ws[name], npg)
    rx.routed_experts(ws["y_xg"], ws["y_tidx"].reshape((y.NTMAX * 1024,)), ws["y_texp"].reshape((1, y.T_MAX)),
                      ws["y_ntile"], mi, w["rx_wgu"], w["rx_wd"], ws["y_ys"], GT=y.align, LAG=lag)
    _bar(ws["y_ys"], npg)
    if COMBINE == "dense":
        _combine_dense(fc, ws, p, npg)
    else:
        ovf = _combine_compact(fc, ws, p, npg)
        if COMBINE == "auto":
            nl.if_else(ovf, lambda: _combine_dense(fc, ws, p, npg), lambda: None)
    _bar(ws["y_cmb"], npg)
    ncc.reduce_scatter(srcs=[ws["y_cmb"]], dsts=[ws["y_rs"]], replica_group=g_chip, collective_dim=0, op=nl.add)
    ncc.all_to_all(srcs=[ws["y_rs"]], dsts=[ws["y_back"]], replica_group=g_all, collective_dim=0)
    _assemble(fc, ws, p, npg)
    _bar(ws["y_routed"], npg)
    _bar(ws["mlp_ysm"], npg)
    dk.merge_out(fc, ws["y_routed"], seg, mi, w, ws, yo)


# ------------------------------------------------------------------------------------------------ test entry


def make_test_kernel(fc: FCfg, dynamic: bool = False, mi: int = 0, debug: bool = False, reps: int = 1):
    """Standalone @nki.jit entry: (xn, seg, row_mod, <FAST_WEIGHTS>, mi_tab [1, 1] int32) -> yo (and routed with
    debug). With dynamic the MoE index is read at runtime (as in the giga layer loop); reps runs the block that many
    times (timing)."""

    @nki.jit
    def moe_fast_test(xn, seg, row_mod, moe_wsplit, moe_router, moe_bias, rx_wgu, rx_wd, moe_wmerge, moe_sh_w1,
                      moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_rinfo, mi_tab):
        npg = nl.num_programs(0)
        yo = nl.ndarray((fc.S, fc.H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="yo")
        ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
              for s in fast_workspace(fc, lnc=npg)}
        w = dict(moe_wsplit=moe_wsplit, moe_router=moe_router, moe_bias=moe_bias, rx_wgu=rx_wgu, rx_wd=rx_wd,
                 moe_wmerge=moe_wmerge, moe_sh_w1=moe_sh_w1, moe_sh_w2=moe_sh_w2, moe_msh_w1=moe_msh_w1,
                 moe_msh_w2=moe_msh_w2, moe_rinfo=moe_rinfo)
        if dynamic:
            tab = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tab, src=mi_tab)
            lref = {"moe_idx": nisa.scalar_load(tab[0:1, 0:1])}
        else:
            lref = {"moe_idx": mi}
        for _ in range(reps):
            moe_fast_block(fc, xn, yo, seg, row_mod, lref, w, ws)
        if not debug:
            return yo
        _bar(yo, npg)
        r = nl.ndarray((fc.S, fc.H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="dbg_routed")
        p = nl.program_id(0) if npg > 1 else 0
        if p == 0:
            for r0 in range(0, fc.S, P):
                nn = min(P, fc.S - r0)
                t = _sb((P, fc.H), nl.bfloat16)
                nisa.dma_copy(dst=t[0:nn], src=ws["y_routed"][r0:r0 + nn, :])
                nisa.dma_copy(dst=r[r0:r0 + nn, :], src=t[0:nn])
        return yo, r

    return moe_fast_test
