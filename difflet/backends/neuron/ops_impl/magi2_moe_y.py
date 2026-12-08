"""MAGI-2 MoE block, fast version ("design Y"): receiver sort and layouts. This is our own code. No reference giga kernel
was copied.

Placement and dispatch (design Y; difflet/backends/neuron/ops_impl/magi2/README.md):
- Rank r owns the flat experts [L r, L r + L), with L = heads E / ranks. Chip c = r // 4 owns CE = 4 L experts,
  which lie in its heads hc0 = (CE c) // E and hc0 + 1.
- Dispatch: an all_to_all over all ranks, then an all_gather in the chip. Afterwards every rank of chip c holds xg: all
  ranks' rows x its chip's 2 heads, together with each row's routing metadata.

xg layout: NCH = 4 ranks chunks. Chunk (jj, s) holds the rows [jj Q, jj Q + Q) of source rank s, with Q = S / 4. All
offsets below are in bf16 elements from the chunk start; a "unit" is DH = 256 elements.
  x      [Q rows, 2 heads, DH]           at 0                 (row-head li, hl = unit 2 li + hl)
  meta   [Q rows, MW u16]                 at B0 = 2 Q DH       (MW = 4 WL + 4 K per row, row-major):
         bits [4 ranks j, WL]  at 0       (rank j's L selection bits of the row, LSB first)
         idw  [4 K]            at IW = 4 WL (ids hl0[K] u16, ids hl1[K] u16, w hl0[K] bf16, w hl1[K] bf16;
                                           head-local ids, any order)
  zero unit                               at unit CU - 1       (the last unit of the last chunk is xg's zero row ZX)

Sort row order. Row g = b BR + q of block b = c nbpc + i is chunk c, row li = q nbpc + i, so a partition q reads
nbpc consecutive rows. The order is any fixed order: within an expert the slots follow g.

Outputs, in the workspace:
- tidx [T_MAX 128] int32: xg unit per slot, with ZX for pads.
- texp [T_MAX] int32 and ntile [1, 1].
- fc [NCH Q 2, K] fp32 (exact integers): the ys slot of row-head (chunk c, row li, head hl) pick k at row
  (c Q + li) 2 + hl (the combine's order); pads (picks owned by another rank) hold FPAD, an index past every ys
  row (the combine's gather skips them).
- wc [NCH Q 2, K] bf16: the weights, same order; 0 for pads.
- counts [n_moe, L] int32 (debug).
Expert regions start at multiples of 128 align slots and hold ceil(cnt / (128 align)) 128 align slots, with no gaps.

Sort algorithm (no scatter, count-robust):
1. M [BR q, L e] (0/1 fp8) per block, from the bits. Block counts come from PE column sums. Both programs exchange
   the counts through HBM.
2. P^T [e, q] is the PE inclusive prefix plus the global block carry, i.e. each row's global 1-based rank within
   its expert. Rows are stored per (e, block) in Pu (fp32, 128 columns: BR values, -1 pads, and column 127 =
   -(unit base + 2)).
3. The nonempty blocks of each expert come from nonzero_with_count. The compressed rows Pc = Pu[e, nonempty..]
   are gathered, followed by 8 sentinel rows.
4. A task is (expert, 8 consecutive slots). Window start k = #{nonempty blocks with inclusive count < rank},
   computed by a PE one-hot broadcast of the expert's counts and a compare-count. The task gathers 8 compressed
   blocks (4 KB) and runs nc_find_index8 for the 8 ranks. The first occurrence of rank r is the selected row.
5. F per row comes from the PE prefix of M^T plus the region start, transposed, and an n_gather by the row's
   local expert ids.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl
import nki.lnc

P = 128
BIG = float(1 << 23)          # search key of empty blocks (never < a rank)
WsSpec = namedtuple("WsSpec", "name shape dtype buffer")

try:  # the routed-expert stage fixes the per-expert tile alignment
    from ..magi2.mlp.routed_experts import RX_ALIGN as _RX_ALIGN
except Exception:  # pragma: no cover - routed_experts not importable
    _RX_ALIGN = 4


@dataclass(frozen=True)
class YCfg:
    S: int = 3712
    ranks: int = 32
    E: int = 256
    heads: int = 12
    top_k: int = 6
    align: int = _RX_ALIGN
    DH: int = 256
    n_moe: int = 36

    @property
    def L(self) -> int:
        return self.heads * self.E // self.ranks

    @property
    def CE(self) -> int:
        return 4 * self.L

    @property
    def Q(self) -> int:
        return self.S // 4

    @property
    def nbpc(self) -> int:
        n = 1
        while self.Q % n == 0 and self.Q // n > 126:
            n *= 2
        assert self.Q % n == 0 and self.Q // n <= 126, (self.Q, n)
        return n

    @property
    def BR(self) -> int:
        return self.Q // self.nbpc

    @property
    def NCH(self) -> int:
        return 4 * self.ranks

    @property
    def NB(self) -> int:
        return self.NCH * self.nbpc

    @property
    def NR(self) -> int:
        return self.ranks * self.S

    @property
    def WL(self) -> int:
        return self.L // 16

    @property
    def K(self) -> int:
        return self.top_k

    @property
    def B0(self) -> int:
        return 2 * self.Q * self.DH

    @property
    def MW(self) -> int:           # meta u16 per row: bits of the chip's 4 ranks, then ids / weights
        return 4 * self.WL + 4 * self.K

    @property
    def IW(self) -> int:           # idw offset within a row's meta
        return 4 * self.WL

    @property
    def CU(self) -> int:
        end = self.B0 + self.Q * self.MW
        return -(-end // self.DH) + 1

    @property
    def NRH(self) -> int:          # row-heads of xg (combine rows)
        return self.NCH * self.Q * 2

    @property
    def NU(self) -> int:
        return self.NCH * self.CU

    @property
    def ZX(self) -> int:
        return self.NU - 1

    @property
    def GPT(self) -> int:          # expert-aligned groups per task tile of 1024 slots
        return 8 // self.align

    @property
    def T_MAX(self) -> int:
        """Tiles of 128 slots: worst case 2 top_k picks per row (a rank holding experts of both chip heads), plus
        the alignment pad of each expert. A multiple of 128 align (so the group table is [128, GF])."""
        t = -(-2 * self.top_k * self.NR // P) + self.L * self.align
        m = P * self.align
        return -(-t // m) * m

    @property
    def G_MAX(self) -> int:
        return self.T_MAX // self.align

    @property
    def NTMAX(self) -> int:        # task tiles (1024 slots each)
        return self.T_MAX // 8

    @property
    def FPAD(self) -> int:         # fc of a pad pick: out of range of every ys (skipped by the gather), fp32-exact
        return 1 << 23

    @property
    def ZY(self) -> int:
        """ys zero row: past every row the expert stage may write ((ntile + 12 align) 128)."""
        return (self.T_MAX + 12 * self.align) * P

    def check(self):
        assert self.ranks % 4 == 0 and self.S % 4 == 0 and self.L % 16 == 0
        assert (self.heads * self.E) % self.ranks == 0 and self.E % 16 == 0
        assert 8 % self.align == 0
        for c in range(self.ranks // 4):
            off = (self.CE * c) % self.E
            assert off % 16 == 0 and off + self.CE <= 2 * self.E, "a chip must span at most 2 heads"
        assert self.L <= P and self.BR <= 126
        assert self.NB % 8 == 0
        assert self.ZY < (1 << 24) and self.NU < (1 << 24)


# ------------------------------------------------------------------------------------------------ host side


def chip_heads(k: YCfg, c: int) -> tuple[int, int]:
    """(hc0, off_c): chip c's first head and the head-local id of its first expert."""
    f0 = k.CE * c
    return f0 // k.E, f0 % k.E


def rank_info(k: YCfg, r: int) -> np.ndarray:
    """int32 [1, 8] runtime constants of rank r: bits offset within a chunk, D_hl (local index = id + D_hl), TH (local
    experts e >= TH belong to chip head 1), two_heads, hl0 (the head of local expert 0), 0, 0, 0."""
    c, j = divmod(r, 4)
    _, off = chip_heads(k, c)
    d0 = -off - k.L * j
    d1 = k.E + d0
    th = k.E + d0
    two = int(0 < th < k.L)
    hl0 = 0 if th > 0 else 1
    return np.array([[k.B0 + j * k.WL, d0, d1, th, two, hl0, 0, 0]], np.int32)


def owned_by(k: YCfg, h: int, e: int) -> tuple[int, int, int]:
    """(rank, chip, chip-local bit) holding head h's expert e (flat f = E h + e)."""
    f = k.E * h + e
    r = f // k.L
    return r, r // 4, f - k.CE * (r // 4)


def pack_xg_meta(k: YCfg, sel: np.ndarray, w: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    """Host model of xg for one chip c (tests). sel [ranks, S, heads, K] int (head-local ids, -1 = none),
    w [ranks, S, heads, K] float, x [ranks, S, heads, DH] or None. Returns a dict chip -> xg uint16 [NU, DH]
    (bf16 bit patterns)."""
    import ml_dtypes

    out = {}
    for c in range(k.ranks // 4):
        hc0, off = chip_heads(k, c)
        buf = np.zeros((k.NCH, k.CU * k.DH), np.uint16)
        for jj in range(4):
            for s in range(k.ranks):
                ch = buf[jj * k.ranks + s]
                rows = slice(jj * k.Q, jj * k.Q + k.Q)
                if x is not None:
                    xs = x[s, rows][:, [hc0, hc0 + 1]].astype(ml_dtypes.bfloat16).view(np.uint16)
                    ch[0:k.B0] = xs.reshape(-1)
                bits = np.zeros((4, k.Q, k.WL), np.uint16)
                idw = np.zeros((k.Q, 4 * k.K), np.uint16)
                for li in range(k.Q):
                    row = jj * k.Q + li
                    for hl in range(2):
                        h = hc0 + hl
                        for t in range(k.K):
                            e = int(sel[s, row, h, t]) if h < k.heads else -1
                            if e < 0:
                                continue
                            cb = hl * k.E + e - off
                            idw[li, hl * k.K + t] = e
                            idw[li, 2 * k.K + hl * k.K + t] = np.array(w[s, row, h, t], ml_dtypes.bfloat16).view(np.uint16)
                            if 0 <= cb < k.CE:
                                jr, lb = divmod(cb, k.L)
                                bits[jr, li, lb // 16] |= np.uint16(1 << (lb % 16))
                meta = np.concatenate([bits.transpose(1, 0, 2).reshape(k.Q, 4 * k.WL), idw], axis=1)
                ch[k.B0:k.B0 + k.Q * k.MW] = meta.reshape(-1)
        out[c] = buf.reshape(k.NU, k.DH)
    return out


def sort_ref(k: YCfg, xg_u16: np.ndarray, r: int):
    """numpy reference of rank r's sort outputs from its chip's xg: dict tidx (slot -> unit, ZX pads, first 128 ntile
    slots), texp, ntile, F [2, BR, NB, K] (slot or FPAD), W [2, BR, NB, K] float32, counts [L], and fc / wc [NRH, K]
    (F / W in the combine's row order, wc 0 for pads)."""
    import ml_dtypes

    ri = rank_info(k, r)[0]
    d = (int(ri[1]), int(ri[2]))
    ch = xg_u16.reshape(k.NCH, k.CU * k.DH)
    j = r % 4
    nb, br, nbpc = k.NB, k.BR, k.nbpc
    # M [NR(sort order), L], rows' units, ids/w
    M = np.zeros((nb, br, k.L), bool)
    ids = np.zeros((nb, br, 2, k.K), np.int64)
    ws = np.zeros((nb, br, 2, k.K), np.float32)
    for b in range(nb):
        c, i = divmod(b, nbpc)
        meta = ch[c, k.B0:k.B0 + k.Q * k.MW].reshape(k.Q, k.MW)
        bits = meta[:, j * k.WL:(j + 1) * k.WL]
        idw = meta[:, k.IW:k.IW + 4 * k.K]
        for q in range(br):
            li = q * nbpc + i
            for e in range(k.L):
                M[b, q, e] = (int(bits[li, e // 16]) >> (e % 16)) & 1
            ids[b, q] = idw[li, 0:2 * k.K].reshape(2, k.K)
            ws[b, q] = idw[li, 2 * k.K:].view(ml_dtypes.bfloat16).astype(np.float32).reshape(2, k.K)
    Mf = M.reshape(-1, k.L)
    cnt = Mf.sum(0)
    A = P * k.align
    ngr = -(-cnt // A)
    start = np.concatenate([[0], np.cumsum(ngr)[:-1]]) * A
    ntile = int(ngr.sum()) * k.align
    T = k.T_MAX * P
    tidx = np.full(T, k.ZX, np.int64)
    texp = np.full(k.T_MAX, -1, np.int64)
    slot_of = {}
    for e in range(k.L):
        rows = np.nonzero(Mf[:, e])[0]
        th = int(ri[3])
        hl = 1 if e >= th else 0
        for n, g in enumerate(rows):
            b, q = divmod(int(g), br)
            c, i = divmod(b, nbpc)
            tidx[start[e] + n] = c * k.CU + 2 * (q * nbpc + i) + hl
            slot_of[(int(g), e)] = start[e] + n
        texp[start[e] // P:(start[e] + ngr[e] * A) // P] = e
    F = np.full((2, br, nb, k.K), k.FPAD, np.int64)
    W = np.zeros((2, br, nb, k.K), np.float32)
    for b in range(nb):
        for q in range(br):
            g = b * br + q
            for hl in range(2):
                for t in range(k.K):
                    lid = int(ids[b, q, hl, t]) + d[hl]
                    W[hl, q, b, t] = ws[b, q, hl, t]
                    if 0 <= lid < k.L and M[b, q, lid]:
                        F[hl, q, b, t] = slot_of[(g, lid)]
    # combine order: row (c Q + li) 2 + hl, li = q nbpc + i, block b = c nbpc + i
    fc = F.reshape(2, br, k.NCH, nbpc, k.K).transpose(2, 1, 3, 0, 4).reshape(k.NRH, k.K)
    wc = (W * (F != k.FPAD)).reshape(2, br, k.NCH, nbpc, k.K).transpose(2, 1, 3, 0, 4).reshape(k.NRH, k.K)
    return dict(tidx=tidx[:ntile * P], texp=texp[:ntile], ntile=ntile, F=F, W=W, counts=cnt, fc=fc, wc=wc)


# ------------------------------------------------------------------------------------------------ workspace


def sort_workspace(k: YCfg, lnc: int = 2) -> list[WsSpec]:
    buf = nl.shared_hbm if lnc > 1 else nl.private_hbm
    LP = k.L // max(lnc, 1)
    nbx_rows = -(-LP * (k.NB + 8) // (P * 16)) * (P * 16) * max(lnc, 1)
    return [
        WsSpec("y_cnt", (k.L, k.NB), nl.float32, buf),
        WsSpec("y_pu", (k.L * (k.NB + 1), P), nl.float32, buf),
        WsSpec("y_nbx", (nbx_rows, 1), nl.int32, buf),
        WsSpec("y_pc", (nbx_rows + 8, P), nl.float32, buf),
        WsSpec("y_tidx", (k.NTMAX, 1024), nl.int32, buf),
        WsSpec("y_texp", (k.T_MAX, 1), nl.int32, buf),
        WsSpec("y_ntile", (1, 1), nl.int32, buf),
        WsSpec("y_fc", (k.NRH, k.K), nl.float32, buf),
        WsSpec("y_wc", (k.NRH, k.K), nl.bfloat16, buf),
        WsSpec("y_counts", (k.n_moe, k.L), nl.int32, buf),
    ]


# ------------------------------------------------------------------------------------------------ kernel helpers


def _sb(shape, dtype):
    return nl.ndarray(tuple(shape), dtype=dtype, buffer=nl.sbuf)


def _ps(shape, dtype=nl.float32):
    return nl.ndarray(tuple(shape), dtype=dtype, buffer=nl.psum)


def _bar(t, npg):
    if npg > 1:
        nki.lnc.core_barrier(t, (0, 1))


def _iota_f(shape, pattern, offset=0, cm=0):
    """fp32 iota (int32 generation, exact for |v| < 2^24)."""
    ti = _sb(shape, nl.int32)
    nisa.iota(ti, pattern=pattern, offset=offset, channel_multiplier=cm)
    tf = _sb(shape, nl.float32)
    nisa.tensor_copy(dst=tf, src=ti)
    return tf


def _parts3(x_f, n, shape_rest, dst_bf):
    """dst_bf [n, 3, *rest] bf16 = the 3 bytes (x & 0xFF, x & 0xFF00, x & 0xFF0000) of the integer fp32 tile
    x_f [n, *rest] (x < 2^24): every part is exact in bf16 and their fp32 sum is x."""
    xi = _sb((n,) + tuple(shape_rest), nl.int32)
    nisa.tensor_copy(dst=xi, src=x_f)
    for pi, m in enumerate((0xFF, 0xFF00, 0xFF0000)):
        t = _sb((n,) + tuple(shape_rest), nl.int32)
        nisa.tensor_scalar(dst=t, data=xi, op0=nl.bitwise_and, operand0=m)
        nisa.tensor_copy(dst=dst_bf[:, pi], src=t)


# ------------------------------------------------------------------------------------------------ the sort


def y_sort(k: YCfg, xg, rinfo, ws, mi, seg_blocks: int = 128, TU: int = 8):
    """Receiver sort of rank's routed row-heads (module docstring). xg [NU, DH] bf16 HBM (this rank's chip),
    rinfo [1, 8] int32 HBM (rank_info), ws: dict of sort_workspace, mi: moe layer index (counts row)."""
    k.check()
    npg = nl.num_programs(0)
    p = nl.program_id(0) if npg > 1 else 0
    L, BR, nbpc, NB, NCH, Q, WL, K, DH = k.L, k.BR, k.nbpc, k.NB, k.NCH, k.Q, k.WL, k.K, k.DH
    NBP, NCHP = NB // npg, NCH // npg
    c0, bg0 = p * NCHP, p * (NB // npg)
    A = k.align
    GPT = k.GPT
    xg16 = xg.reshape((k.NU * DH, 1)).view(nl.uint16)

    # ---- rank constants
    ri = _sb((1, 8), nl.int32)
    nisa.dma_copy(dst=ri, src=rinfo)
    boff = nisa.scalar_load(ri[0:1, 0:1])
    rif = _sb((P, 8), nl.float32)
    nisa.dma_copy(dst=rif, src=rinfo.ap(pattern=[[0, P], [1, 8]], offset=0))

    # ---- constants
    one8 = _sb((BR, 1), nl.float8_e4m3)
    nisa.memset(one8, 1.0)
    dq = _sb((BR, BR), nl.int32)
    nisa.iota(dq, pattern=[[1, BR]], offset=0, channel_multiplier=-1)          # q - q'
    U8 = _sb((BR, BR), nl.float8_e4m3)
    nisa.tensor_scalar(dst=U8, data=dq, op0=nl.greater_equal, operand0=0)        # u[q', q] = q >= q'
    I8 = _sb((BR, BR), nl.float8_e4m3)
    nisa.tensor_scalar(dst=I8, data=dq, op0=nl.equal, operand0=0)
    ie = _sb((L, 1), nl.float32)                                                   # partition index e
    ie_i = _sb((L, 1), nl.int32)
    nisa.iota(ie_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_copy(dst=ie, src=ie_i)

    # ---- 1. bits -> M (fp8, resident), block counts
    bits = _sb((BR, NCHP, nbpc * WL), nl.uint16)
    MW = k.MW
    nisa.dma_copy(dst=bits, src=xg16.ap(pattern=[[nbpc * MW, BR], [k.CU * DH, NCHP], [MW, nbpc], [1, WL]],
                                        offset=c0 * k.CU * DH, scalar_offset=boff, indirect_dim=0))
    pw_i = _sb((BR, 16), nl.int32)
    nisa.iota(pw_i, pattern=[[1, 16]], offset=0)
    one_i = _sb((BR, 16), nl.int32)
    nisa.memset(one_i, 1)
    pw = _sb((BR, 16), nl.int32)
    nisa.tensor_tensor(dst=pw, data1=one_i, data2=pw_i, op=nl.left_shift)
    pw16 = _sb((BR, 16), nl.uint16)
    nisa.tensor_copy(dst=pw16, src=pw)
    M8 = _sb((BR, NBP, L), nl.float8_e4m3)
    PB = 64                                      # blocks per expansion op
    for b0 in range(0, NBP, PB):
        nb_ = min(PB, NBP - b0)
        tmp = _sb((BR, nb_, WL, 16), nl.uint16)
        nisa.tensor_tensor(dst=tmp,
                           data1=bits.ap(pattern=[[NCHP * nbpc * WL, BR], [WL, nb_], [1, WL], [0, 16]],
                                         offset=b0 * WL),
                           data2=pw16.ap(pattern=[[16, BR], [0, nb_], [0, WL], [1, 16]], offset=0),
                           op=nl.bitwise_and)
        nisa.tensor_scalar(dst=M8[:, b0:b0 + nb_, :], data=tmp.reshape((BR, nb_, L)),
                           op0=nl.not_equal, operand0=0)
    cnt_ps = _ps((L, NBP))
    for b in range(NBP):
        nisa.nc_matmul(dst=cnt_ps[:, b:b + 1], stationary=M8[:, b, :], moving=one8)
    cnt_p = _sb((L, NBP), nl.float32)
    nisa.tensor_copy(dst=cnt_p, src=cnt_ps)
    nisa.dma_copy(dst=ws["y_cnt"][:, bg0:bg0 + NBP], src=cnt_p)
    _bar(ws["y_cnt"], npg)
    cnt = _sb((L, NB), nl.float32)
    nisa.dma_copy(dst=cnt, src=ws["y_cnt"])

    # ---- 2. carries, regions, tables
    cinc = _sb((L, NB), nl.float32)
    nisa.tensor_scalar_cumulative(dst=cinc, src=cnt, op0=nl.add, op1=nl.add, imm0=0.0)
    cexc = _sb((L, NB), nl.float32)
    nisa.tensor_tensor(dst=cexc, data1=cinc, data2=cnt, op=nl.subtract)
    tot = cinc[:, NB - 1:NB]
    sh = int(np.log2(P * A))
    tot_i = _sb((L, 1), nl.int32)
    nisa.tensor_scalar(dst=tot_i, data=tot, op0=nl.add, operand0=float(P * A - 1))
    ngr_i = _sb((L, 1), nl.int32)
    nisa.tensor_scalar(dst=ngr_i, data=tot_i, op0=nl.right_shift, operand0=sh)
    ngr = _sb((L, 1), nl.float32)
    nisa.tensor_copy(dst=ngr, src=ngr_i)
    # bf16-exact parts of ngr (lo 6 bits, the rest) -> exclusive prefix over experts and the total, on the PE
    lo_i = _sb((L, 1), nl.int32)
    nisa.tensor_scalar(dst=lo_i, data=ngr_i, op0=nl.bitwise_and, operand0=63)
    gparts = _sb((L, 2), nl.float32)
    nisa.tensor_copy(dst=gparts[:, 0:1], src=lo_i)
    nisa.tensor_tensor(dst=gparts[:, 1:2], data1=ngr, data2=gparts[:, 0:1], op=nl.subtract)
    gparts_b = _sb((L, 2), nl.bfloat16)
    nisa.tensor_copy(dst=gparts_b, src=gparts)
    de = _sb((L, L), nl.int32)
    nisa.iota(de, pattern=[[1, L]], offset=0, channel_multiplier=-1)              # m - k
    LT = _sb((L, L), nl.bfloat16)
    nisa.tensor_scalar(dst=LT, data=de, op0=nl.greater, operand0=0)              # k < m
    ONES = _sb((L, P), nl.bfloat16)
    nisa.memset(ONES, 1.0)
    pg = _ps((L, 4))
    nisa.nc_matmul(dst=pg[:, 0:2], stationary=LT, moving=gparts_b)
    nisa.nc_matmul(dst=pg[:, 2:4], stationary=ONES[:, 0:L], moving=gparts_b)
    gs = _sb((L, 1), nl.float32)                                                   # exclusive group start
    nisa.tensor_reduce(dst=gs, op=nl.add, data=pg[:, 0:2], axis=(1,))
    gtot = _sb((L, 1), nl.float32)
    nisa.tensor_reduce(dst=gtot, op=nl.add, data=pg[:, 2:4], axis=(1,))
    gend = _sb((L, 1), nl.float32)
    nisa.tensor_tensor(dst=gend, data1=gs, data2=ngr, op=nl.add)
    rs = _sb((L, 1), nl.float32)                                                   # region start slot
    nisa.tensor_scalar(dst=rs, data=gs, op0=nl.multiply, operand0=float(P * A))
    # ntile, counts (debug)
    nt_i = _sb((1, 1), nl.int32)
    nisa.tensor_scalar(dst=nt_i, data=gtot[0:1, :], op0=nl.multiply, operand0=float(A))
    if p == 0:
        nisa.dma_copy(dst=ws["y_ntile"], src=nt_i)
    ci = _sb((L, 1), nl.int32)
    nisa.tensor_copy(dst=ci, src=tot)
    cnt_view = ws["y_counts"]
    if isinstance(mi, int):
        nisa.dma_copy(dst=cnt_view.ap(pattern=[[1, L], [1, 1]], offset=mi * L), src=ci)
    else:
        nisa.dma_copy(dst=cnt_view.ap(pattern=[[1, L], [1, 1]], offset=0, scalar_offset=mi, indirect_dim=0), src=ci)

    # broadcast gend / ngr along the free axis to 128 partitions (diag trick, bf16 parts: lo 6 bits + rest)
    def parts2(v):
        vi = _sb((L, 1), nl.int32)
        nisa.tensor_copy(dst=vi, src=v)
        lo = _sb((L, 1), nl.int32)
        nisa.tensor_scalar(dst=lo, data=vi, op0=nl.bitwise_and, operand0=63)
        out = _sb((L, 2), nl.float32)
        nisa.tensor_copy(dst=out[:, 0:1], src=lo)
        nisa.tensor_tensor(dst=out[:, 1:2], data1=v, data2=out[:, 0:1], op=nl.subtract)
        return out

    ident_f = _sb((L, L), nl.float32)
    nisa.tensor_scalar(dst=ident_f, data=de, op0=nl.equal, operand0=0)
    dg = _sb((L, 4, L), nl.bfloat16)
    for vi_, v in enumerate((gend, ngr)):
        pv = parts2(v)
        for h in range(2):
            nisa.tensor_scalar(dst=dg[:, 2 * vi_ + h, :], data=ident_f, op0=nl.multiply, operand0=pv[:, h:h + 1])
    pbc = _ps((P, 4 * L))
    nisa.nc_matmul(dst=pbc, stationary=ONES, moving=dg.reshape((L, 4 * L)))
    bc = _sb((P, 2, L), nl.float32)                                                # [p, (gend, ngr), e]
    sbc = _sb((P, 2, 2, L), nl.float32)
    nisa.tensor_copy(dst=sbc.reshape((P, 4 * L)), src=pbc)
    nisa.tensor_tensor(dst=bc, data1=sbc[:, :, 0, :], data2=sbc[:, :, 1, :], op=nl.add)

    # texp: tile t = A g + a, g = p GF + f
    GF = k.G_MAX // P
    gidx = _iota_f((P, GF), [[1, GF]], 0, GF)
    cmp = _sb((P, GF, L), nl.float32)
    nisa.tensor_tensor(dst=cmp, data1=bc.ap(pattern=[[2 * L, P], [0, GF], [1, L]], offset=0),
                       data2=gidx.ap(pattern=[[GF, P], [1, GF], [0, L]], offset=0), op=nl.less_equal)
    gexp = _sb((P, GF), nl.float32)
    nisa.tensor_reduce(dst=gexp, op=nl.add, data=cmp, axis=(2,))
    nisa.tensor_scalar(dst=gexp, data=gexp, op0=nl.minimum, operand0=float(L - 1))
    tex = _sb((P, GF, A), nl.int32)
    nisa.tensor_copy(dst=tex, src=gexp.ap(pattern=[[GF, P], [1, GF], [0, A]], offset=0))
    if p == 0:
        nisa.dma_copy(dst=ws["y_texp"].ap(pattern=[[GF * A, P], [1, GF * A]], offset=0), src=tex)

    # task tables: E_T [128, NTMAX] (expert of the task's group), V_T (1-based rank of the task's first slot),
    # E2_T [L, NTMAX, GPT] (each group's expert on every expert partition, for the one-hot search broadcast)
    NTM = k.NTMAX
    ET = _sb((P, NTM), nl.float32)
    VT = _sb((P, NTM), nl.float32)
    E2T = _sb((L, NTM, GPT), nl.float32)
    SEL = _sb((L, GPT, P), nl.bfloat16)          # SEL[:, h, p] = 1 if task partition p is in group h of its tile
    pdiv = P // GPT
    for h in range(GPT):
        nisa.memset(SEL[:, h, :], 0.0)
        nisa.memset(SEL[:, h, h * pdiv:(h + 1) * pdiv], 1.0)
    ngp = parts2(ngr)
    ngp_b = _sb((L, 2), nl.float32)
    nisa.tensor_copy(dst=ngp_b, src=ngp)
    CHK = 480
    for u0 in range(0, NTM, CHK):
        nu = min(CHK, NTM - u0)
        Bh = _sb((L, GPT, 3, CHK), nl.bfloat16)          # (cmp, cmp ngr_lo, cmp ngr_hi) per group offset h
        for h in range(GPT):
            gu = _iota_f((L, CHK), [[GPT, CHK]], GPT * u0 + h, 0)
            cm = _sb((L, CHK), nl.float32)
            nisa.tensor_scalar(dst=cm, data=gu, op0=nl.greater_equal, operand0=gend)
            nisa.tensor_copy(dst=Bh[:, h, 0, 0:nu], src=cm[:, 0:nu])
            for t in range(2):
                nisa.tensor_scalar(dst=Bh[:, h, 1 + t, 0:nu], data=cm[:, 0:nu], op0=nl.multiply,
                                   operand0=ngp_b[:, t:t + 1])
        pe = _ps((P, CHK))
        pr = _ps((P, CHK))
        for h in range(GPT):
            nisa.nc_matmul(dst=pe[:, 0:nu], stationary=SEL[:, h, :], moving=Bh[:, h, 0, 0:nu], accumulate=(h > 0))
        i = 0
        for h in range(GPT):
            for t in range(2):
                nisa.nc_matmul(dst=pr[:, 0:nu], stationary=SEL[:, h, :], moving=Bh[:, h, 1 + t, 0:nu],
                               accumulate=(i > 0))
                i += 1
        nisa.tensor_scalar(dst=ET[:, u0:u0 + nu], data=pe[:, 0:nu], op0=nl.minimum, operand0=float(L - 1))
        # V = 1024 u + 8 p + 1 - 128 A R
        base = _iota_f((P, CHK), [[1024, CHK]], 1024 * u0 + 1, 8)
        nisa.scalar_tensor_tensor(dst=VT[:, u0:u0 + nu], data=pr[:, 0:nu], op0=nl.multiply,
                                  operand0=-float(P * A), op1=nl.add, operand1=base[:, 0:nu])
        for h in range(GPT):
            pe2 = _ps((L, CHK))
            nisa.nc_matmul(dst=pe2[:, 0:nu], stationary=ONES[:, 0:L], moving=Bh[:, h, 0, 0:nu])
            nisa.tensor_scalar(dst=E2T[:, u0:u0 + nu, h], data=pe2[:, 0:nu], op0=nl.minimum,
                               operand0=float(L - 1))

    # search keys: Cincl' = Cincl (nonempty block) or BIG, as 3 bf16 byte parts [L, 3, NB]
    ne0 = _sb((L, NB), nl.float32)
    nisa.tensor_scalar(dst=ne0, data=cnt, op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=BIG)
    key = _sb((L, NB), nl.float32)
    nisa.tensor_tensor(dst=key, data1=cinc, data2=ne0, op=nl.add)
    CP = _sb((L, 3, NB), nl.bfloat16)
    _parts3(key, L, (NB,), CP)

    # ---- 3. pass 2: P^T -> Pu, F / W
    pu = ws["y_pu"]
    pu3 = pu.reshape((L, NB + 1, P))
    ubn = _sb((L, NCHP, nbpc), nl.float32)          # -(unit base + 2) = -(c CU + 2 i + hl(e) + 2)
    nisa.iota(ubn, pattern=[[-k.CU, NCHP], [-2, nbpc]], offset=-(c0 * k.CU + 2))
    hle = _sb((L, 1), nl.float32)
    nisa.tensor_scalar(dst=hle, data=ie, op0=nl.greater_equal, operand0=rif[0:L, 3:4])
    nisa.tensor_scalar(dst=ubn, data=ubn, op0=nl.subtract, operand0=hle)
    ubn2 = ubn.reshape((L, NBP))
    ptb = []
    for _ in range(2):
        t = _sb((L, 4, P), nl.float32)
        nisa.memset(t, -1.0)
        ptb.append(t)
    vS = _sb((BR, 4 * (L + 1)), nl.float32)        # 2-D: nc_n_gather data must have one free dim (ISA check)
    nisa.memset(vS, 0.0)
    io4 = _iota_f((BR, 4, 2, K), [[L + 1, 4], [0, 2], [0, K]], 0, 0)   # (L + 1) i
    Fall = _sb((BR, NBP, 2, K), nl.float32)          # (block b = c nbpc + i, hl, k): the combine's row order
    SEG = min(seg_blocks, NBP)
    assert NBP % SEG == 0 and SEG % nbpc == 0 and SEG % 4 == 0
    for s0 in range(0, NBP, SEG):
        cs0, ncs = s0 // nbpc, SEG // nbpc
        idw = _sb((BR, ncs, nbpc, 4 * K), nl.uint16)
        nisa.dma_copy(dst=idw, src=xg16.ap(pattern=[[nbpc * MW, BR], [k.CU * DH, ncs], [MW, nbpc], [1, 4 * K]],
                                           offset=(c0 + cs0) * k.CU * DH + k.B0 + k.IW))
        idw3 = idw.reshape((BR, SEG, 4 * K))
        # weights (bf16 bits, both heads); written below as wc, 0 for pads
        Wseg = _sb((BR, SEG, 2 * K), nl.uint16)
        nisa.tensor_copy(dst=Wseg, src=idw3[:, :, 2 * K:4 * K])
        # gather indices: local expert id (or L) + (L + 1) (block % 4)
        idsf = _sb((BR, SEG, 2, K), nl.float32)
        nisa.tensor_copy(dst=idsf, src=idw3[:, :, 0:2 * K].reshape((BR, SEG, 2, K)))
        lid = _sb((BR, SEG, 2, K), nl.float32)
        nisa.tensor_tensor(dst=lid, data1=idsf, data2=rif.ap(pattern=[[8, BR], [0, SEG], [1, 2], [0, K]], offset=1),
                           op=nl.add)
        vld = _sb((BR, SEG * 2 * K), nl.float32)
        lid2 = lid.reshape((BR, SEG * 2 * K))
        nisa.tensor_scalar(dst=vld, data=lid2, op0=nl.greater_equal, operand0=0.0)
        nisa.scalar_tensor_tensor(dst=vld, data=lid2, op0=nl.less, operand0=float(L), op1=nl.multiply, operand1=vld)
        nisa.scalar_tensor_tensor(dst=lid2, data=lid2, op0=nl.subtract, operand0=float(L), op1=nl.multiply,
                                  operand1=vld)
        GI = _sb((BR, SEG, 2, K), nl.uint32)
        for b4 in range(0, SEG, 4):
            # (lid - L) valid + L + (L + 1) i
            t = _sb((BR, 4 * 2 * K), nl.float32)
            nisa.scalar_tensor_tensor(dst=t, data=lid2[:, b4 * 2 * K:(b4 + 4) * 2 * K], op0=nl.add,
                                      operand0=float(L), op1=nl.add, operand1=io4.reshape((BR, 4 * 2 * K)))
            nisa.tensor_copy(dst=GI[:, b4:b4 + 4].reshape((BR, 4 * 2 * K)), src=t)
        for b4 in range(0, SEG, 4):
            bl = s0 + b4                  # program-local block
            bg = bg0 + bl                 # global block
            psT = _ps((L, 4, P))
            psM = _ps((L, 4, P))
            for i in range(4):
                nisa.nc_matmul(dst=psT[:, i, 0:BR], stationary=M8[:, bl + i, :], moving=U8)
                nisa.nc_matmul(dst=psM[:, i, 0:BR], stationary=M8[:, bl + i, :], moving=I8)
            pt = ptb[(b4 // 4) % 2]
            nisa.tensor_tensor(dst=pt[:, :, 0:BR], data1=psT[:, :, 0:BR],
                               data2=cexc.ap(pattern=[[NB, L], [1, 4], [0, BR]], offset=bg), op=nl.add)
            nisa.tensor_copy(dst=pt[:, :, P - 1], src=ubn2[:, bl:bl + 4])
            nisa.dma_copy(dst=pu3[:, bg:bg + 4, :], src=pt)
            valT = _sb((L, 4, BR), nl.float32)
            nisa.scalar_tensor_tensor(dst=valT, data=pt[:, :, 0:BR], op0=nl.add, operand0=rs, op1=nl.multiply,
                                      operand1=psM[:, :, 0:BR])
            psV = _ps((BR, 4, L))
            for i in range(4):
                nisa.nc_transpose(dst=psV[:, i, :], data=valT[:, i, :])
            nisa.tensor_copy(dst=vS.reshape((BR, 4, L + 1))[:, :, 0:L], src=psV, engine=nisa.engine.scalar)
            fr2 = _sb((BR, 4 * 2 * K), nl.float32)
            nisa.nc_n_gather(dst=fr2, data=vS, indices=GI.reshape((BR, SEG * 2 * K))[:, b4 * 2 * K:(b4 + 4) * 2 * K])
            fr = fr2.reshape((BR, 4, 2, K))
            # F = fr - 1, pads (fr == 0) -> FPAD
            zt = _sb((BR, 4, 2, K), nl.float32)
            nisa.tensor_scalar(dst=zt, data=fr, op0=nl.equal, operand0=0.0, op1=nl.multiply,
                               operand1=float(k.FPAD + 1))
            for hl in range(2):
                nisa.scalar_tensor_tensor(dst=Fall[:, bl:bl + 4, hl, :], data=fr[:, :, hl, :], op0=nl.subtract,
                                          operand0=1.0, op1=nl.add, operand1=zt[:, :, hl, :])
        # wc = w (pick owned) else 0, the combine's row order: (c Q + q nbpc + i) 2 + hl
        own = _sb((BR, SEG * 2 * K), nl.float32)
        nisa.tensor_scalar(dst=own, data=Fall[:, s0:s0 + SEG].reshape((BR, SEG * 2 * K)), op0=nl.less,
                           operand0=float(k.FPAD))
        Wm = _sb((BR, SEG * 2 * K), nl.bfloat16)
        nisa.tensor_tensor(dst=Wm, data1=Wseg.view(nl.bfloat16).reshape((BR, SEG * 2 * K)), data2=own,
                           op=nl.multiply)
        nisa.dma_copy(dst=ws["y_wc"].ap(pattern=[[2 * nbpc * K, BR], [2 * Q * K, ncs], [1, 2 * nbpc * K]],
                                        offset=(c0 + cs0) * 2 * Q * K), src=Wm)
    nisa.dma_copy(dst=ws["y_fc"].ap(pattern=[[2 * nbpc * K, BR], [2 * Q * K, NCHP], [1, 2 * nbpc * K]],
                                    offset=c0 * 2 * Q * K), src=Fall.reshape((BR, NBP * 2 * K)))
    # sentinel block NB of this program's experts
    LP = L // npg
    e0 = p * LP
    sent = _sb((LP, P), nl.float32)
    nisa.memset(sent, -1.0)
    nisa.dma_copy(dst=pu3[e0:e0 + LP, NB, :], src=sent)
    _bar(pu, npg)

    # ---- 4. compression: nonempty block lists (this program's experts), Pc gather
    NI = LP // 8
    assert LP % 8 == 0
    nzs = _sb((P, NI, NB), nl.float32)
    nisa.memset(nzs, 0.0)
    for m in range(8):
        nisa.dma_copy(dst=nzs[16 * m:16 * m + 1, :, :],
                      src=ws["y_cnt"].ap(pattern=[[NB, 1], [8 * NB, NI], [1, NB]], offset=(e0 + m) * NB))
    nzd = _sb((P, NI, NB + 8), nl.int32)
    nisa.memset(nzd, 0)
    for i in range(NI):
        nisa.nonzero_with_count(dst=nzd[:, i, 0:NB + 1], src=nzs[:, i, :], index_offset=0, padding_val=NB)
    nisa.memset(nzd[:, :, NB:NB + 8], NB)
    # + (NB + 1) e,  e = e0 + 8 i + m on partitions 16 m
    pe_f = _iota_f((P, NI), [[8, NI]], e0, 0)                                 # e0 + 8 i
    pm_i = _sb((P, 1), nl.int32)
    nisa.iota(pm_i, pattern=[[0, 1]], offset=0, channel_multiplier=1)
    nisa.tensor_scalar(dst=pm_i, data=pm_i, op0=nl.right_shift, operand0=4)            # p // 16
    pm_f = _sb((P, 1), nl.float32)
    nisa.tensor_copy(dst=pm_f, src=pm_i)
    nisa.tensor_scalar(dst=pe_f, data=pe_f, op0=nl.add, operand0=pm_f, op1=nl.multiply,
                       operand1=float(NB + 1))
    nzf = _sb((P, NI, NB + 8), nl.float32)
    nisa.tensor_copy(dst=nzf, src=nzd)
    nisa.tensor_tensor(dst=nzf, data1=nzf, data2=pe_f.ap(pattern=[[NI, P], [1, NI], [0, NB + 8]], offset=0),
                       op=nl.add)
    nbx = ws["y_nbx"]
    nbx_rows_p = nbx.shape[0] // npg
    nb0 = p * nbx_rows_p
    # pad entries -> expert e0's sentinel row
    MG = 16
    padn = nbx_rows_p - LP * (NB + 8)
    if padn > 0:
        pad = _sb((1, padn), nl.float32)
        nisa.memset(pad, float(e0 * (NB + 1) + NB))
        nisa.dma_copy(dst=nbx.ap(pattern=[[padn, 1], [1, padn]], offset=nb0 + LP * (NB + 8)), src=pad)
    for m in range(8):
        nisa.dma_copy(dst=nbx.ap(pattern=[[NB + 8, 1], [8 * (NB + 8), NI], [1, NB + 8]],
                                 offset=nb0 + m * (NB + 8)),
                      src=nzf[16 * m:16 * m + 1, :, :])
    pc = ws["y_pc"]
    pu_rows = pu.reshape((L * (NB + 1), P))
    ident = _sb((P, P), nl.float32)
    dpp = _sb((P, P), nl.int32)
    nisa.iota(dpp, pattern=[[1, P]], offset=0, channel_multiplier=-1)
    nisa.tensor_scalar(dst=ident, data=dpp, op0=nl.equal, operand0=0)
    for t in range(nbx_rows_p // (P * MG)):
        n0 = nb0 + t * P * MG
        it = _sb((MG, P), nl.float32)
        nisa.dma_copy(dst=it, src=nbx.ap(pattern=[[P, MG], [1, P]], offset=n0))
        pi_ = _ps((P, MG))
        nisa.nc_transpose(dst=pi_, data=it)
        idx = _sb((P, MG), nl.int32)
        nisa.tensor_copy(dst=idx, src=pi_)
        gb = _sb((P, MG, P), nl.float32)
        nisa.dma_copy(dst=gb, src=pu_rows.ap(pattern=[[P, P * MG], [1, P]], offset=0, vector_offset=idx,
                                             indirect_dim=0))
        nisa.dma_copy(dst=pc.ap(pattern=[[MG * P, P], [1, MG * P]], offset=n0 * P), src=gb)
    _bar(pc, npg)

    # ---- 5. tasks
    # NT = ceil(ntile / 8) task tiles; program 1 takes the last NTP, program 0 the first NTP (overlap recomputed)
    nt_i2 = _sb((1, 1), nl.int32)
    nisa.tensor_scalar(dst=nt_i2, data=nt_i, op0=nl.add, operand0=7)
    nisa.tensor_scalar(dst=nt_i2, data=nt_i2, op0=nl.right_shift, operand0=3)
    if npg > 1:
        ntp = _sb((1, 2), nl.int32)
        nisa.tensor_scalar(dst=ntp[:, 0:1], data=nt_i2, op0=nl.add, operand0=1)
        nisa.tensor_scalar(dst=ntp[:, 0:1], data=ntp[:, 0:1], op0=nl.right_shift, operand0=1)   # NTP
        nisa.tensor_tensor(dst=ntp[:, 1:2], data1=nt_i2, data2=ntp[:, 0:1], op=nl.subtract)         # NT - NTP
        ntp_s = nisa.scalar_load(ntp[0:1, 0:1])
        u0_s = nisa.scalar_load(ntp[0:1, 1:2]) if p == 1 else None
    else:
        ntp_s = nisa.scalar_load(nt_i2[0:1, 0:1])
        u0_s = None
    pcf = pc
    io8 = _iota_f((P, 8), [[1, 8]], 0, 0)
    iox = _iota_f((P, 8, 8), [[0, 8], [1, 8]], 0, 0)
    tid = ws["y_tidx"]
    NBk = NB + 8

    # software pipeline: stage A (tables, window start, the window gather) of the next TU tasks runs next to stage
    # B (search, units, tidx store) of the current ones; windows / search values live in two static slot sets
    wins = [[_sb((P, 8, P), nl.float32) for _ in range(TU)] for _ in range(2)]
    vvs = [[_sb((P, 8), nl.float32) for _ in range(TU)] for _ in range(2)]

    def task_u(it):
        u = it if u0_s is None else it + u0_s
        if isinstance(u, int):
            return min(u, NTM - 1)
        return nisa.scalar_alu(u, NTM - 1, op=nl.minimum)   # tail tasks repeat the last table column

    def at(t, u, pattern, dim):
        """t.ap at index u (int or runtime) of dim ``dim``."""
        if isinstance(u, int):
            return t.ap(pattern=pattern, offset=u * int(np.prod(t.shape[dim + 1:])))
        return t.ap(pattern=pattern, offset=0, scalar_offset=u, indirect_dim=dim)

    # ---- 5a. tasks stage A
    def stage_a(it, win, vv):
        u = task_u(it)
        ev = _sb((P, 2), nl.float32)
        nisa.tensor_copy(dst=ev[:, 0:1], src=at(ET, u, [[NTM, P], [1, 1]], 1))
        nisa.tensor_copy(dst=ev[:, 1:2], src=at(VT, u, [[NTM, P], [1, 1]], 1))
        S1 = _sb((L, GPT, pdiv), nl.bfloat16)
        nisa.tensor_scalar(dst=S1, data=at(E2T, u, [[NTM * GPT, L], [1, GPT], [0, pdiv]], 1),
                           op0=nl.equal, operand0=ie)
        psC = _ps((P, NB))
        CW = min(512, NB)
        for c in range(0, NB, CW):
            for pi in range(3):
                nisa.nc_matmul(dst=psC[:, c:c + CW], stationary=S1.reshape((L, P)), moving=CP[:, pi, c:c + CW],
                               accumulate=(pi > 0))
        kk = _sb((P, 1), nl.float32)
        junk = _sb((P, NB), nl.float32)
        nisa.tensor_scalar_reduce(dst=junk, data=psC, op0=nl.less, operand0=ev[:, 1:2], reduce_op=nl.add,
                                  reduce_res=kk)
        # Pc row = e NBk + k (+ padn for the second program's experts)
        wf = _sb((P, 1), nl.float32)
        nisa.scalar_tensor_tensor(dst=wf, data=ev[:, 0:1], op0=nl.multiply, operand0=float(NBk), op1=nl.add,
                                  operand1=kk)
        widx = _sb((P, 1), nl.int32)
        if npg > 1 and padn > 0:
            pf = _sb((P, 1), nl.float32)
            nisa.tensor_scalar(dst=pf, data=ev[:, 0:1], op0=nl.greater_equal, operand0=float(LP), op1=nl.multiply,
                               operand1=float(padn))
            nisa.tensor_tensor(dst=widx, data1=wf, data2=pf, op=nl.add)
        else:
            nisa.tensor_copy(dst=widx, src=wf)
        nisa.dma_copy(dst=win, src=pcf.ap(pattern=[[P, P], [1, 8 * P]], offset=0, vector_offset=widx,
                                          indirect_dim=0))
        nisa.tensor_scalar(dst=vv, data=io8, op0=nl.add, operand0=ev[:, 1:2])

    # ---- 5b. tasks stage B
    def stage_b(it, win, vv):
        u = task_u(it)
        pos = _sb((P, 8), nl.uint32)
        nisa.nc_find_index8(dst=pos, data=win, vals=vv)
        ivu = _sb((P, 8), nl.uint32)
        nisa.tensor_scalar(dst=ivu, data=pos, op0=nl.right_shift, operand0=7)
        cvu = _sb((P, 8), nl.uint32)
        nisa.tensor_scalar(dst=cvu, data=pos, op0=nl.bitwise_and, operand0=127)
        ivf = _sb((P, 8), nl.float32)
        nisa.tensor_copy(dst=ivf, src=ivu)
        cvf = _sb((P, 8), nl.float32)
        nisa.tensor_copy(dst=cvf, src=cvu)
        oh = _sb((P, 8, 8), nl.float32)
        nisa.tensor_tensor(dst=oh, data1=ivf.ap(pattern=[[8, P], [1, 8], [0, 8]], offset=0), data2=iox,
                           op=nl.equal)
        nisa.tensor_tensor(dst=oh, data1=oh, data2=win.ap(pattern=[[8 * P, P], [0, 8], [P, 8]], offset=P - 1),
                           op=nl.multiply)
        ub = _sb((P, 8), nl.float32)
        nisa.tensor_reduce(dst=ub, op=nl.add, data=oh, axis=(2,))
        # unit = 2 nbpc col - ub - 2 (found), else ZX:  t = (2 nbpc col - ub - 2 - ZX) found + ZX
        un = _sb((P, 8), nl.float32)
        nisa.scalar_tensor_tensor(dst=un, data=cvf, op0=nl.multiply, operand0=float(2 * nbpc), op1=nl.subtract,
                                  operand1=ub)
        fd = _sb((P, 8), nl.float32)
        nisa.tensor_scalar(dst=fd, data=ivf, op0=nl.less, operand0=8.0)
        nisa.scalar_tensor_tensor(dst=un, data=un, op0=nl.subtract, operand0=float(2 + k.ZX), op1=nl.multiply,
                                  operand1=fd)
        ti = _sb((P, 8), nl.int32)
        nisa.tensor_scalar(dst=ti, data=un, op0=nl.add, operand0=float(k.ZX))
        nisa.dma_copy(dst=at(tid, u, [[8, P], [1, 8]], 0), src=ti)

    for j in range(TU):                       # prologue: stage A of batch 0 into slot set 0
        stage_a(j, wins[0][j], vvs[0][j])

    def pair(m):                              # batches 2m (slot set 0) and 2m + 1 (slot set 1)
        for sb in range(2):
            b0 = (m * 2 + sb) * TU
            for j in range(TU):
                stage_a(b0 + TU + j, wins[1 - sb][j], vvs[1 - sb][j])
                stage_b(b0 + j, wins[sb][j], vvs[sb][j])

    nl.fori_loop(0, (ntp_s + (2 * TU - 1)) // (2 * TU), pair, unroll=False)


# ------------------------------------------------------------------------------------------------ test entry


def make_sort_test_kernel(k: YCfg, mi: int = 0, seg_blocks: int = 128):
    """@nki.jit (xg [NU, DH] bf16, rinfo [1, 8] int32) -> (tidx [NTMAX, 1024], texp [T_MAX, 1], ntile [1, 1],
    fc [NRH, K] fp32, wc [NRH, K] bf16, counts [n_moe, L])."""

    @nki.jit
    def y_sort_test(xg, rinfo):
        npg = nl.num_programs(0)
        ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
              for s in sort_workspace(k, lnc=npg)}
        y_sort(k, xg, rinfo, ws, mi, seg_blocks)
        for name in ("y_tidx", "y_texp", "y_ntile", "y_fc", "y_wc", "y_counts"):
            _bar(ws[name], npg)
        outs = []
        for name in ("y_tidx", "y_texp", "y_ntile", "y_fc", "y_wc", "y_counts"):
            t = ws[name]
            o = nl.ndarray(t.shape, dtype=t.dtype, buffer=nl.shared_hbm, name="o_" + name)
            flat_n = int(np.prod(t.shape))
            fo = o.reshape((flat_n // t.shape[-1], t.shape[-1]))
            fi = t.reshape((flat_n // t.shape[-1], t.shape[-1]))
            rows = fo.shape[0]
            p = nl.program_id(0) if npg > 1 else 0
            if p == 0:
                for r0 in range(0, rows, P):
                    n = min(P, rows - r0)
                    sb = nl.ndarray((P, t.shape[-1]), dtype=t.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=sb[0:n], src=fi[r0:r0 + n, :])
                    nisa.dma_copy(dst=fo[r0:r0 + n, :], src=sb[0:n])
            outs.append(o)
        return tuple(outs)

    return y_sort_test
