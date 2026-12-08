"""MAGI-2 attention block as an inline NKI sub-kernel of the DiT giga kernel (trn2, LNC2).

xn [S, HID] bf16 -> yo [S, HID] bf16 = o_proj(attention(...) * sigmoid(gate)), per rank, CP over 16 ranks.
Contract: difflet/backends/neuron/ops_impl/magi2/giga_contract.md. Torch CPU oracle:
difflet/backends/cpu/ops_impl/magi2_attention.py.

Phases (both programs run every phase; trip counts are identical on both programs):

1. Projections, row split (program p owns local rows [p*S/2, (p+1)*S/2), up to 15 tiles of 128 rows on the
   128-row grid; the program-boundary tile is a 64-row tile). x^T is built once with PE transposes and stays in
   SBUF; W^T streams in 512-column chunks: K_c, V_c for the 6 chunks of 4 heads (c = 0..5), then Q_c, then the
   gate. Every chunk is evicted with the fp32 q/k RMSNorm (gain = w + 1) and RoPE fused in (token-major, 4 heads
   per PSUM bank). K and Q are PE-transposed to feature-major. V gets a 129th "ones" column = row validity
   (row_mod != pad), which makes the softmax denominator a by-product of the PV matmul and masks pad keys.
   Each K/V chunk goes to ws kv_src[c] and is all-gathered over the CP group (chunked, overlapped with the
   remaining projections).
   Layers whose three attention slots differ (multimodal layers 0, 1, 38, 39) take a 3-pass masked path
   (nl.if_else on the slots, so one traced body serves all 40 layers).
2. Attention, head split (program p: heads 4c + 2p + {0, 1}, c = 0..5), a K-stationary flash attention with a
   global constant softmax shift EXP_BIAS and a sink:
   MM1 scores[key, q] = K^T tile (stationary) x Q^T block (moving); exp(scale*s - EXP_BIAS) on ScalarE straight
   from PSUM into bf16 P (immediate bias: ~45 ns per [128, 1024] exp less than a per-head bias column);
   MM2 O_aug[q, 0:129] += P tile (stationary) x V_aug tile (moving). No running max and no rescaling: the logits
   are bounded by the norm gains, |scale*s| <= M_l = attn_shift[l] (1.01 * sqrt(128) max|qgain| max|kgain|,
   <= 77.2 over the 40 layers of the checkpoint; pack_attn asserts M_l <= SHIFT_BOUND_MAX = 79), so
   exp(scale*s - 8) lies in [e^-87, e^71]: fp32/bf16 normal range, no overflow of the fp32 sums.
   Epilogue: O = O_aug[:, :128] * sigmoid(gate) / (O_aug[:, 128] + exp(sink - EXP_BIAS)), PE-transposed to O^T.
3. o_proj, row split, from O^T (all heads, the program's rows) with W_o^T streamed in 512-column chunks.

Written from scratch for MAGI-2 (user rule: no reuse of reference kernels).
"""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

try:  # nki.lnc is a submodule
    import nki.lnc as _lnc
except Exception:  # pragma: no cover
    _lnc = None

P = 128
D = 128  # head_dim
DA = D + 1  # V_aug width (ones column)
ROT = 48  # rope half width (rotary dims = 96)
EPS = 1e-6
SCALE = D ** -0.5
CHUNK = 512  # projection output columns per PSUM bank (fp32)
HB = 4  # heads per projection / exchange chunk
QB_MAX = 1024  # attention query block (2 PSUM banks of fp32 scores)
# multimodal layers (0, 1, 38, 39): an all-video rank (15 of 16 per CP group) runs one modality pass of the
# projections / o_proj instead of three (the other passes add exact zeros): -2.2 TF per step per rank
ALL_VIDEO_1PASS = True   # False: the 3-pass path everywhere (tests compare the two)
EXP_BIAS = 8.0  # P = exp(scale*s - EXP_BIAS); valid while every layer's logit bound M_l <= 79


@dataclass(frozen=True)
class AttnCfg:
    """Static shapes of the attention block (the giga kernel's Magi2GigaCfg provides the same fields)."""

    S: int = 3712  # rows per rank
    HID: int = 3072
    CP: int = 16
    n_layers: int = 40
    n_slots: int = 48

    @property
    def H(self) -> int:
        return self.HID // D

    @property
    def T(self) -> int:
        return self.S // P

    @property
    def NCH(self) -> int:
        return self.H // HB

    @property
    def F(self) -> int:  # per (head, partition) elements of one K^T | V_aug block
        return self.S + self.T * DA


WsSpec = namedtuple("WsSpec", "name shape dtype buffer")


def attn_workspace(cfg, lnc: int = 2) -> list[WsSpec]:
    """HBM workspace of the block: (name, shape, dtype, buffer). Allocated once by the giga kernel.

    All shared_hbm at LNC2 (both programs address it). At LNC1 (tests) private_hbm: a collective's src must not
    be shared there."""
    c = _cfg(cfg)
    buf = nl.shared_hbm if lnc > 1 else nl.private_hbm
    ws = [
        WsSpec("attn_kv_src", (c.NCH, HB, P, c.F), nl.bfloat16, buf),
        WsSpec("attn_kv_recv0", (c.CP * HB, P, c.F), nl.bfloat16, buf),
        WsSpec("attn_qT", (c.H, P, c.S), nl.bfloat16, buf),
        WsSpec("attn_oT", (c.H, P, c.S), nl.bfloat16, buf),
        WsSpec("attn_gates", (c.S, c.H), nl.float32, buf),
    ]
    if c.NCH > 1:
        ws.append(WsSpec("attn_kv_recv1", ((c.NCH - 1) * c.CP * HB, P, c.F), nl.bfloat16, buf))
    return ws


def workspace_bytes(cfg) -> int:
    tot = 0
    for _, shape, dt, _ in attn_workspace(cfg):
        n = 1
        for s in shape:
            n *= s
        tot += n * (4 if dt == nl.float32 else 2)
    return tot


def _cfg(cfg) -> AttnCfg:
    """AttnCfg, or any object with S (rows per rank) and the hidden size as `hidden` / `HID` / `H` (3072)."""
    if isinstance(cfg, AttnCfg):
        return cfg
    hid = next(getattr(cfg, a) for a in ("hidden", "hidden_size", "HID", "H") if hasattr(cfg, a))
    return AttnCfg(S=cfg.S, HID=hid, CP=getattr(cfg, "CP", getattr(cfg, "cp", 16)),
                   n_layers=getattr(cfg, "n_layers", 40), n_slots=getattr(cfg, "n_slots", 48))


def _lref(lref, field):
    return lref[field] if isinstance(lref, dict) else getattr(lref, field)


# ----------------------------------------------------------------------------------------------------------------
# small helpers


def _stride0(t) -> int:
    n = 1
    for s in t.shape[1:]:
        n *= s
    return n


def _hbm(t, idx, pattern, offset=0):
    """View of HBM tensor `t` at leading index `idx` (Python int or runtime NkiScalar) plus a static pattern."""
    if isinstance(idx, int):
        return t.ap(pattern=pattern, offset=offset + idx * _stride0(t))
    return t.ap(pattern=pattern, offset=offset, scalar_offset=idx, indirect_dim=0)


def _barrier(t, np_):
    if np_ > 1:
        _lnc.core_barrier(t, (0, 1))


def _row_tiles(S, p, np_):
    """Tiles of program p's rows on the 128-row grid: (grid tile, partition offset, rows, local col offset)."""
    nr = S // np_
    r0 = p * nr
    out = []
    r = r0
    while r < r0 + nr:
        gt = r // P
        poff = r - gt * P
        n = min(r0 + nr, (gt + 1) * P) - r
        out.append((gt, poff, n, r - r0))
        r += n
    return r0, nr, out


def _qblocks(S):
    nt = S // P
    per = QB_MAX // P
    nb = -(-nt // per)
    base, rem = divmod(nt, nb)
    return [(base + (1 if i < rem else 0)) * P for i in range(nb)]


# ----------------------------------------------------------------------------------------------------------------
# phase 1: projections


class _ProjCtx:
    """Per-program SBUF state of the projection phase."""

    def __init__(self, c: AttnCfg, p, np_, xn, rope, row_mod, w, lref):
        self.c, self.p, self.np = c, p, np_
        self.r0, self.nr, self.tiles = _row_tiles(c.S, p, np_)
        self.nt = len(self.tiles)
        self.w = w
        self.slots = tuple(_lref(lref, "attn_slot"))
        KT = c.HID // P
        self.KT = KT
        # x^T [128 k, KT, nt*128] bf16, tile i at columns [128 i, 128 i + n_i)
        self.xT = nl.ndarray((P, KT, self.nt * P), dtype=nl.bfloat16, buffer=nl.sbuf)
        for i, (gt, poff, n, lc) in enumerate(self.tiles):
            row0 = gt * P + poff
            xt = nl.ndarray((P, c.HID), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xt[0:n, :], src=xn[row0:row0 + n, :])
            for k0 in range(0, KT, 8):
                kn = min(8, KT - k0)
                tp = nl.ndarray((P, 8, P), dtype=nl.bfloat16, buffer=nl.psum)
                for kk in range(kn):
                    nisa.nc_transpose(dst=tp[:, kk, 0:n], data=xt[0:n, (k0 + kk) * P:(k0 + kk + 1) * P])
                nisa.tensor_copy(dst=self.xT[:, k0:k0 + kn, i * P:i * P + n], src=tp[:, 0:kn, 0:n],
                                 engine=nisa.engine.scalar if (i + k0) % 2 == 0 else nisa.engine.vector)
        # rope tables per tile: sin [128, nt, 48], cos [128, nt, 48] fp32; row validity / modality masks [128, nt]
        self.sin = nl.ndarray((P, self.nt, ROT), dtype=nl.float32, buffer=nl.sbuf)
        self.cos = nl.ndarray((P, self.nt, ROT), dtype=nl.float32, buffer=nl.sbuf)
        rm_i = nl.ndarray((P, self.nt), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=rm_i, value=3)
        for i, (gt, poff, n, lc) in enumerate(self.tiles):
            row0 = gt * P + poff
            nisa.dma_copy(dst=self.sin[0:n, i, :], src=rope[row0:row0 + n, 0:ROT])
            nisa.dma_copy(dst=self.cos[0:n, i, :], src=rope[row0:row0 + n, ROT:2 * ROT])
            nisa.dma_copy(dst=rm_i[0:n, i:i + 1], src=row_mod[row0:row0 + n, 0:1])
        rm = nl.ndarray((P, self.nt), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=rm, src=rm_i)
        self.valid = nl.ndarray((P, self.nt), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.valid, data=rm, op0=nl.not_equal, operand0=3.0)
        self.rm = rm
        # q/k gains (w + 1, fp32) of the three modality slots, broadcast to all partitions: [128, 3, 128]
        self.qg = nl.ndarray((P, 3, D), dtype=nl.float32, buffer=nl.sbuf)
        self.kg = nl.ndarray((P, 3, D), dtype=nl.float32, buffer=nl.sbuf)
        for m in range(3):
            s = self.slots[m]
            nisa.dma_copy(dst=self.qg[:, m, :], src=_hbm(w["attn_qgain"], s, [[0, P], [1, D]]))
            nisa.dma_copy(dst=self.kg[:, m, :], src=_hbm(w["attn_kgain"], s, [[0, P], [1, D]]))

    def mod_masks(self):
        """Per-row modality masks [128, 3, nt] fp32 (pad rows count as text)."""
        mm = nl.ndarray((P, 3, self.nt), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mm[:, 0, :], data=self.rm, op0=nl.equal, operand0=0.0)
        nisa.tensor_scalar(dst=mm[:, 1, :], data=self.rm, op0=nl.equal, operand0=1.0)
        nisa.tensor_scalar(dst=mm[:, 2, :], data=self.rm, op0=nl.greater_equal, operand0=2.0)
        return mm

    # -- weights -------------------------------------------------------------------------------------------------
    def load_w(self, name, slot, col0, ncols):
        """W^T[slot][:, col0:col0+ncols] as [128 k, KT, ncols] bf16."""
        t = self.w[name]
        _, K, N = t.shape
        wb = nl.ndarray((P, self.KT, ncols), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wb, src=_hbm(t, slot, [[N, P], [P * N, self.KT], [1, ncols]], offset=col0))
        return wb

    def mm(self, ps, wb, i, ncols):
        gt, poff, n, lc = self.tiles[i]
        for kt in range(self.KT):
            nisa.nc_matmul(dst=ps[0:n, 0:ncols], stationary=self.xT[:, kt, i * P:i * P + n],
                           moving=wb[:, kt, 0:ncols], accumulate=(kt != 0))

    # -- eviction: q/k RMSNorm + RoPE for 4 heads ---------------------------------------------------------------
    def normrope(self, src, n, i, gain, out):
        """src [n, 4*128] (fp32 PSUM or bf16 SBUF) -> out [n, 4, 128] bf16 = rope(rmsnorm(src) * gain).

        gain: [n, 128] fp32 view (same for all 4 heads)."""
        x = src
        ssq = nl.ndarray((P, HB), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(HB):
            nisa.activation(dst=junk[0:n, :], op=nl.square, data=x[0:n, h, :], reduce_op=nl.add,
                            reduce_res=ssq[0:n, h:h + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rstd = nl.ndarray((P, HB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rstd[0:n, :], op=nl.rsqrt, data=ssq[0:n, :], scale=1.0 / D, bias=EPS)
        # y = x * gain (gain broadcast over heads), fp32
        y = nl.ndarray((P, HB, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=y[0:n], data1=x[0:n], data2=gain[0:n].expand_dim(1).broadcast(1, HB), op=nl.multiply)
        sn = self.sin[0:n, i, :].expand_dim(1).broadcast(1, HB)
        cs = self.cos[0:n, i, :].expand_dim(1).broadcast(1, HB)
        y1, y2 = y[0:n, :, 0:ROT], y[0:n, :, ROT:2 * ROT]
        r = nl.ndarray((P, HB, D), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, HB, ROT), dtype=nl.float32, buffer=nl.sbuf)
        t2 = nl.ndarray((P, HB, ROT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t1[0:n], data1=y1, data2=cs, op=nl.multiply)
        nisa.tensor_tensor(dst=t2[0:n], data1=y2, data2=sn, op=nl.multiply, engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=r[0:n, :, 0:ROT], data1=t1[0:n], data2=t2[0:n], op=nl.subtract)
        t3 = nl.ndarray((P, HB, ROT), dtype=nl.float32, buffer=nl.sbuf)
        t4 = nl.ndarray((P, HB, ROT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t3[0:n], data1=y2, data2=cs, op=nl.multiply, engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=t4[0:n], data1=y1, data2=sn, op=nl.multiply)
        nisa.tensor_tensor(dst=r[0:n, :, ROT:2 * ROT], data1=t3[0:n], data2=t4[0:n], op=nl.add)
        nisa.tensor_copy(dst=r[0:n, :, 2 * ROT:D], src=y[0:n, :, 2 * ROT:D], engine=nisa.engine.gpsimd)
        nisa.tensor_tensor(dst=out[0:n], data1=r[0:n],
                           data2=rstd[0:n, :].expand_dim(2).broadcast(2, D), op=nl.multiply)

    def transpose4(self, src, n, stage, lc):
        """src [n, 4, 128] bf16 token-major -> stage[:, h, lc:lc+n] (feature-major)."""
        tp = nl.ndarray((P, HB, P), dtype=nl.bfloat16, buffer=nl.psum)
        for h in range(HB):
            nisa.nc_transpose(dst=tp[:, h, 0:n], data=src[0:n, h, :])
        nisa.tensor_copy(dst=stage[:, :, lc:lc + n], src=tp[:, :, 0:n], engine=nisa.engine.vector)


def _proj_chunks(c: AttnCfg):
    """Static chunk list: (kind, chunk index, W^T column offset)."""
    out = []
    for ch in range(c.NCH):
        out.append(("k", ch, c.HID + ch * CHUNK))
        out.append(("v", ch, 2 * c.HID + ch * CHUNK))
    for ch in range(c.NCH):
        out.append(("q", ch, ch * CHUNK))
    return out


def _projections(ctx: _ProjCtx, ws, cp_group, multimodal: bool, npass: int = 3):
    """npass (multimodal path): modality passes; 1 = an all-video rank (every row's mask is (1, 0, 0), so passes 2-3
    only add exact zeros): same instructions and roundings as pass 1 of the 3-pass path, bit-identical output."""
    c = ctx.c
    np_ = ctx.np
    mm = ctx.mod_masks() if multimodal else None
    slots = ctx.slots if multimodal else (ctx.slots[0],)
    # per-tile gain tables for the multimodal path (rows pick their modality's gain): [128, nt, 128] fp32
    if multimodal:
        gq = nl.ndarray((P, ctx.nt, D), dtype=nl.float32, buffer=nl.sbuf)
        gk = nl.ndarray((P, ctx.nt, D), dtype=nl.float32, buffer=nl.sbuf)
        for (gt_, src) in ((gq, ctx.qg), (gk, ctx.kg)):
            for i in range(ctx.nt):
                nisa.tensor_scalar(dst=gt_[:, i, :], data=src[:, 0, :], op0=nl.multiply, operand0=mm[:, 0, i:i + 1])
                for m in range(1, npass):
                    nisa.scalar_tensor_tensor(dst=gt_[:, i, :], data=src[:, m, :], op0=nl.multiply,
                                              operand0=mm[:, m, i:i + 1], op1=nl.add, operand1=gt_[:, i, :])

    def gain(kind, i):
        if multimodal:
            return (gq if kind == "q" else gk)[:, i, :]
        return (ctx.qg if kind == "q" else ctx.kg)[:, 0, :]

    kv_src = ws["attn_kv_src"]
    qT = ws["attn_qT"]
    T = c.T
    # V_aug staging for one chunk: [128 rows, HB, nt, 129]; column 128 = row validity
    vst = nl.ndarray((P, HB, ctx.nt, DA), dtype=nl.bfloat16, buffer=nl.sbuf)
    for h in range(HB):
        nisa.tensor_copy(dst=vst[:, h, :, D:DA], src=ctx.valid.expand_dim(2), engine=nisa.engine.gpsimd)
    full = [(i, t) for i, t in enumerate(ctx.tiles) if t[1] == 0 and t[2] == P]
    part = [(i, t) for i, t in enumerate(ctx.tiles) if not (t[1] == 0 and t[2] == P)]

    def evict_chunk(kind, ch, acc_get):
        """acc_get(i) -> [n, 512] source of tile i (PSUM fp32 or SBUF bf16)."""
        if kind == "v":
            for i, (gt, poff, n, lc) in enumerate(ctx.tiles):
                src = acc_get(i)
                nisa.tensor_copy(dst=vst[0:n, :, i, 0:D], src=src[0:n], engine=nisa.engine.scalar)
            # store: full grid tiles (contiguous run) + the partial tile(s)
            for h in range(HB):
                if full:
                    i0, (gt0, _, _, _) = full[0]
                    nf = len(full)
                    nisa.dma_copy(dst=kv_src[ch, h, :, c.S + gt0 * DA:c.S + (gt0 + nf) * DA],
                                  src=vst[:, h, i0:i0 + nf, :])
                for i, (gt, poff, n, lc) in part:
                    nisa.dma_copy(dst=kv_src[ch, h, poff:poff + n, c.S + gt * DA:c.S + (gt + 1) * DA],
                                  src=vst[0:n, h, i, :])
            return
        stage = nl.ndarray((P, HB, ctx.nr), dtype=nl.bfloat16, buffer=nl.sbuf)
        for i, (gt, poff, n, lc) in enumerate(ctx.tiles):
            src = acc_get(i)
            ob = nl.ndarray((P, HB, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            ctx.normrope(src, n, i, gain(kind, i), ob)
            ctx.transpose4(ob, n, stage, lc)
        for h in range(HB):
            if kind == "k":
                nisa.dma_copy(dst=kv_src[ch, h, :, ctx.r0:ctx.r0 + ctx.nr], src=stage[:, h, :])
            else:
                nisa.dma_copy(dst=qT[ch * HB + h, :, ctx.r0:ctx.r0 + ctx.nr], src=stage[:, h, :])

    def run_chunk(wname, col0, ncols, evict, wb=None):
        """Project all tiles of this program for W^T columns [col0, col0+ncols), then evict(get).

        get(i) -> tile i's projection: [128, HB, D] for a 512-column chunk, [128, ncols] otherwise
        (fp32 PSUM on the single-slot path, bf16 SBUF on the multimodal path). wb: the chunk's weights if
        already loaded (single-slot path)."""
        heads = ncols == CHUNK
        if not multimodal:
            if wb is None:
                wb = ctx.load_w(wname, slots[0], col0, ncols)

            def get(i):
                ps = nl.ndarray((P, CHUNK), dtype=nl.float32, buffer=nl.psum)
                ctx.mm(ps, wb, i, ncols)
                return ps.reshape((P, HB, D)) if heads else ps[:, 0:ncols]

            evict(get)
            return
        acc = nl.ndarray((P, ctx.nt, ncols), dtype=nl.bfloat16, buffer=nl.sbuf)
        for m in range(npass):
            wb = ctx.load_w(wname, slots[m], col0, ncols)
            for i, (gt, poff, n, lc) in enumerate(ctx.tiles):
                ps = nl.ndarray((P, CHUNK), dtype=nl.float32, buffer=nl.psum)
                ctx.mm(ps, wb, i, ncols)
                if m == 0:
                    nisa.tensor_scalar(dst=acc[0:n, i, :], data=ps[0:n, 0:ncols], op0=nl.multiply,
                                       operand0=mm[0:n, 0, i:i + 1])
                else:
                    nisa.scalar_tensor_tensor(dst=acc[0:n, i, :], data=ps[0:n, 0:ncols], op0=nl.multiply,
                                              operand0=mm[0:n, m, i:i + 1], op1=nl.add, operand1=acc[0:n, i, :])
        if heads:
            acc4 = acc.reshape((P, ctx.nt, HB, D))
            evict(lambda i: acc4[:, i])
        else:
            evict(lambda i: acc[:, i, :])

    chunks = _proj_chunks(c)
    ahead = {}

    def prefetch(j):
        # single-slot path: chunk j's weights are issued one chunk ahead, before the previous chunk's eviction and
        # gather; issued after the gather they waited for it, and the last K/V chunk's projection then ran exposed
        # between the last two gathers (~1 ms per layer, profile 2026-12-07)
        if not multimodal and j < len(chunks):
            ahead[j] = ctx.load_w("attn_wqkv", slots[0], chunks[j][2], CHUNK)

    prefetch(0)
    for j, (kind, ch, col0) in enumerate(chunks):
        wb = ahead.pop(j, None)
        prefetch(j + 1)
        run_chunk("attn_wqkv", col0, CHUNK, lambda get, kind=kind, ch=ch: evict_chunk(kind, ch, get), wb=wb)
        if kind == "v":
            # K_c and V_c of both programs are in kv_src[ch]: gather them over the CP group
            _barrier(kv_src[ch], np_)
            dst = ws["attn_kv_recv0"] if ch == 0 else ws["attn_kv_recv1"][(ch - 1) * c.CP * HB:ch * c.CP * HB]
            if c.CP > 1:
                ncc.all_gather(srcs=[kv_src[ch]], dsts=[dst], replica_group=cp_group, collective_dim=0)
            else:  # CP = 1 (tests): the "gather" is a copy
                for h in range(HB):
                    if h % np_ == ctx.p:
                        tb = nl.ndarray((P, c.F), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.dma_copy(dst=tb, src=kv_src[ch, h])
                        nisa.dma_copy(dst=dst[h], src=tb)
    # gate: sigmoid(xn @ Wg^T) -> ws gates [S, H] fp32
    gates = ws["attn_gates"]

    def evict_gate(get):
        for i, (gt, poff, n, lc) in enumerate(ctx.tiles):
            src = get(i)
            gs = nl.ndarray((P, c.H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gs[0:n, :], op=nl.sigmoid, data=src[0:n, :])
            row0 = gt * P + poff
            nisa.dma_copy(dst=gates[row0:row0 + n, :], src=gs[0:n, :])

    run_chunk("attn_wg", 0, c.H, evict_gate)


# ----------------------------------------------------------------------------------------------------------------
# phase 2: attention (K-stationary const-max flash with sink)


def _attend_head(c: AttnCfg, h, kv_blk, qT, oT, tabs, LAG=2, NPB=4, NKV=3):
    """One head for all S query rows of this rank.

    h: global head (int or NkiScalar); kv_blk(r) -> HBM view [128, F] of rank r's K^T|V_aug block of head h.
    tabs: (sinkt [128, H], gates [128, T, H]) SBUF fp32."""
    sinkt_all, gates_all = tabs
    S, T, R, H = c.S, c.T, c.CP, c.H
    # head-specific columns (dynamic h): sink term [128, 1], gate [128, T]
    hb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    gh = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    if isinstance(h, int):
        nisa.tensor_copy(dst=hb[:, 0:1], src=sinkt_all[:, h:h + 1])
        nisa.tensor_copy(dst=gh, src=gates_all[:, :, h])
    else:
        nisa.tensor_copy(dst=hb[:, 0:1], src=sinkt_all.ap(pattern=[[H, P], [1, 1]], offset=0, scalar_offset=h,
                                                           indirect_dim=1))
        nisa.tensor_copy(dst=gh, src=gates_all.ap(pattern=[[T * H, P], [H, T]], offset=0, scalar_offset=h,
                                                  indirect_dim=2))
    q0 = 0
    for Bq in _qblocks(S):
        nq = Bq // P
        q_sb = nl.ndarray((P, Bq), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=_hbm(qT, h, [[S, P], [1, Bq]], offset=q0))
        o_ps = nl.ndarray((P, 3, 512), dtype=nl.float32, buffer=nl.psum)
        sc_ps = [nl.ndarray((P, QB_MAX), dtype=nl.float32, buffer=nl.psum) for b in range(2)]
        p_sb = nl.ndarray((P, NPB, Bq), dtype=nl.bfloat16, buffer=nl.sbuf)
        kv_sb = nl.ndarray((P, NKV, c.F), dtype=nl.bfloat16, buffer=nl.sbuf)

        def otile(j):
            return o_ps[:, j // 3, (j % 3) * DA:(j % 3) * DA + DA]

        def mm2(g, kvb, lt):
            v = kv_sb[:, kvb, S + lt * DA:S + (lt + 1) * DA]
            for j in range(nq):
                nisa.nc_matmul(dst=otile(j), stationary=p_sb[:, g % NPB, j * P:(j + 1) * P], moving=v,
                               accumulate=(g != 0))

        pending = []
        g = 0
        for r in range(R):
            kvb = r % NKV
            nisa.dma_copy(dst=kv_sb[:, kvb, :], src=kv_blk(r))
            for lt in range(T):
                sc = sc_ps[g % 2]
                for c0 in range(0, Bq, 512):
                    cw = min(512, Bq - c0)
                    nisa.nc_matmul(dst=sc[:, c0:c0 + cw], stationary=kv_sb[:, kvb, lt * P:(lt + 1) * P],
                                   moving=q_sb[:, c0:c0 + cw], accumulate=False)
                nisa.activation(dst=p_sb[:, g % NPB, :], op=nl.exp, data=sc[:, 0:Bq], bias=-EXP_BIAS,
                                scale=SCALE)
                pending.append((g, kvb, lt))
                if len(pending) > LAG:
                    mm2(*pending.pop(0))
                g += 1
        while pending:
            mm2(*pending.pop(0))
        # epilogue: O = O_aug[:, :128] * gate / (O_aug[:, 128] + exp(sink - EXP_BIAS)); transpose to O^T
        tp = nl.ndarray((P, QB_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        for j in range(nq):
            ot = otile(j)
            den = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=den, data1=ot[:, D:DA], data2=hb[:, 0:1], op=nl.add)
            rden = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rden, data=den)
            scl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            qt = q0 // P + j
            nisa.tensor_tensor(dst=scl, data1=rden, data2=gh[:, qt:qt + 1], op=nl.multiply)
            ob = nl.ndarray((P, D), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ob, data=ot[:, 0:D], op0=nl.multiply, operand0=scl)
            nisa.nc_transpose(dst=tp[:, j * P:(j + 1) * P], data=ob)
        ot_sb = nl.ndarray((P, QB_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ot_sb[:, 0:Bq], src=tp[:, 0:Bq], engine=nisa.engine.vector)
        nisa.dma_copy(dst=_hbm(oT, h, [[S, P], [1, Bq]], offset=q0), src=ot_sb[:, 0:Bq])
        q0 += Bq


def _attention(c: AttnCfg, p, np_, ws, w, lref):
    H, T, S, R = c.H, c.T, c.S, c.CP
    l = _lref(lref, "l")
    # per-layer tables broadcast to all partitions (attn_shift is only checked at pack time: EXP_BIAS is global)
    sink = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sink, src=_hbm(w["attn_sink"], l, [[0, P], [1, H]]))
    sinkt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sinkt, data=sink, op0=nl.add, operand0=-EXP_BIAS)
    nisa.activation(dst=sinkt, op=nl.exp, data=sinkt)
    gates = nl.ndarray((P, T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gates, src=ws["attn_gates"].ap(pattern=[[H, P], [P * H, T], [1, H]], offset=0))
    tabs = (sinkt, gates)
    qT, oT = ws["attn_qT"], ws["attn_oT"]
    hpp = HB // np_  # heads per program per chunk
    F = c.F

    # chunk 0: heads 0..3 (program p: hpp*p + j), from recv0 [R*HB, 128, F]
    recv0 = ws["attn_kv_recv0"]

    def body0(j):
        h = j + hpp * p
        _attend_head(c, h, lambda r: _hbm(recv0, h + r * HB, [[F, P], [1, F]]), qT, oT, tabs)

    # each program's gather call moves part of recv: sync before reading the other program's part
    _barrier(recv0, np_)
    nl.fori_loop(0, hpp, body0)
    if c.NCH > 1:
        recv1 = ws["attn_kv_recv1"]
        _barrier(recv1, np_)

        def body1(j):
            cc = j // hpp
            hh = j % hpp
            h = HB + cc * HB + hpp * p + hh
            base = cc * (R * HB) + hpp * p + hh
            _attend_head(c, h, lambda r: _hbm(recv1, base + r * HB, [[F, P], [1, F]]), qT, oT, tabs)

        nl.fori_loop(0, hpp * (c.NCH - 1), body1)


# ----------------------------------------------------------------------------------------------------------------
# phase 3: o_proj


def _oproj(c: AttnCfg, p, np_, ws, w, lref, yo, multimodal: bool, mm_masks=None, row_mod=None, npass: int = 3):
    r0, nr, tiles = _row_tiles(c.S, p, np_)
    nt = len(tiles)
    H = c.H
    oT = ws["attn_oT"]
    oTs = nl.ndarray((P, H, nt * P), dtype=nl.bfloat16, buffer=nl.sbuf)
    # rows of this program for every head: per partition H segments of nr elements
    for i, (gt, poff, n, lc) in enumerate(tiles):
        row0 = gt * P + poff
        nisa.dma_copy(dst=oTs[:, :, i * P:i * P + n], src=oT.ap(pattern=[[c.S, P], [P * c.S, H], [1, n]],
                                                                 offset=row0))
    slots = tuple(_lref(lref, "attn_slot"))
    # per-row masks from row_mod; pad rows (3) get 0 everywhere, so yo pad rows are exactly 0
    rm_i = nl.ndarray((P, nt), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=rm_i, value=3)
    for i, (gt, poff, n, lc) in enumerate(tiles):
        row0 = gt * P + poff
        nisa.dma_copy(dst=rm_i[0:n, i:i + 1], src=row_mod[row0:row0 + n, 0:1])
    rm = nl.ndarray((P, nt), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rm, src=rm_i)
    if multimodal:
        mm = nl.ndarray((P, 3, nt), dtype=nl.float32, buffer=nl.sbuf)
        for m in range(3):
            nisa.tensor_scalar(dst=mm[:, m, :], data=rm, op0=nl.equal, operand0=float(m))
    else:
        vm = nl.ndarray((P, nt), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=vm, data=rm, op0=nl.not_equal, operand0=3.0)
    wt = w["attn_wo"]
    _, K, N = wt.shape
    for co in range(0, c.HID, CHUNK):
        ob = nl.ndarray((P, nt, CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        for m in range(npass if multimodal else 1):
            wb = nl.ndarray((P, H, CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wb, src=_hbm(wt, slots[m], [[N, P], [P * N, H], [1, CHUNK]], offset=co))
            for i, (gt, poff, n, lc) in enumerate(tiles):
                ps = nl.ndarray((P, CHUNK), dtype=nl.float32, buffer=nl.psum)
                for kt in range(H):
                    nisa.nc_matmul(dst=ps[0:n, :], stationary=oTs[:, kt, i * P:i * P + n], moving=wb[:, kt, :],
                                   accumulate=(kt != 0))
                if not multimodal:
                    nisa.tensor_scalar(dst=ob[0:n, i, :], data=ps[0:n, :], op0=nl.multiply, operand0=vm[0:n, i:i + 1],
                                       engine=nisa.engine.scalar if i % 2 == 0 else nisa.engine.vector)
                elif m == 0:
                    nisa.tensor_scalar(dst=ob[0:n, i, :], data=ps[0:n, :], op0=nl.multiply,
                                       operand0=mm[0:n, 0, i:i + 1])
                else:
                    nisa.scalar_tensor_tensor(dst=ob[0:n, i, :], data=ps[0:n, :], op0=nl.multiply,
                                              operand0=mm[0:n, m, i:i + 1], op1=nl.add, operand1=ob[0:n, i, :])
        for i, (gt, poff, n, lc) in enumerate(tiles):
            row0 = gt * P + poff
            nisa.dma_copy(dst=yo[row0:row0 + n, co:co + CHUNK], src=ob[0:n, i, :])


# ----------------------------------------------------------------------------------------------------------------
# the block


def attn_block(cfg, xn, yo, rope, seg, row_mod, lref, w, ws, cp_group):
    """Inline sub-kernel (giga_contract v1.1).

    lref: LayerRef (or dict) with `l` and `attn_slot` = (v, a, t), each int or NkiScalar.
    w: dict of stacked weights (attn_wqkv, attn_wg, attn_wo, attn_qgain, attn_kgain, attn_sink, attn_shift).
    ws: dict name -> tensor of attn_workspace(cfg). cp_group: ReplicaGroup or the list of CP groups
    (e.g. [[0..15], [16..31]]). seg [1, 4] int32 (video_end, ...): on the multimodal layers an all-video rank
    (video_end >= S) runs one modality pass instead of three (bit-identical, ALL_VIDEO_1PASS)."""
    c = _cfg(cfg)
    if not isinstance(cp_group, ncc.ReplicaGroup):
        cp_group = ncc.ReplicaGroup([list(g) for g in cp_group])
    np_ = nl.num_programs()
    p = nl.program_id(0) if np_ > 1 else 0
    sv, sa, st = _lref(lref, "attn_slot")

    def phase1(multimodal, npass=3):
        def run():
            ctx = _ProjCtx(c, p, np_, xn, rope, row_mod, w, lref)
            _projections(ctx, ws, cp_group, multimodal, npass)
        return run

    if ALL_VIDEO_1PASS:
        sg = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sg, src=seg)
        ve = nisa.scalar_load(sg[0:1, 0:1])

        def multi(phase):     # the multimodal variant of phase 1 / 3: one pass on an all-video rank
            return lambda: nl.if_else(ve >= c.S, phase(True, 1), phase(True, 3))
    else:
        def multi(phase):
            return phase(True, 3)

    if isinstance(sv, int) and isinstance(sa, int) and isinstance(st, int):
        (phase1(False) if sv == sa == st else multi(phase1))()
    else:
        nl.if_else((sv != sa) + (sa != st), multi(phase1), phase1(False))
    # Q^T and gates of both programs are needed by both programs' heads
    _barrier(ws["attn_qT"], np_)
    _barrier(ws["attn_gates"], np_)
    _attention(c, p, np_, ws, w, lref)
    _barrier(ws["attn_oT"], np_)

    def phase3(multimodal, npass=3):
        return lambda: _oproj(c, p, np_, ws, w, lref, yo, multimodal, row_mod=row_mod, npass=npass)

    if isinstance(sv, int) and isinstance(sa, int) and isinstance(st, int):
        (phase3(False) if sv == sa == st else multi(phase3))()
    else:
        nl.if_else((sv != sa) + (sa != st), multi(phase3), phase3(False))


# ----------------------------------------------------------------------------------------------------------------
# standalone entry for tests (lref from Python ints, workspace allocated here)


def make_test_kernel(cfg: AttnCfg, layer: int, slots: tuple[int, int, int], cp_ranks: list[int],
                     dynamic_lref: bool = False):
    """Standalone @nki.jit entry. With dynamic_lref the layer and slots are read at runtime from the int32 input
    `lref_tab [1, 4]` = (l, slot_v, slot_a, slot_t) (NkiScalars, as inside the giga kernel's layer loop)."""
    group = ncc.ReplicaGroup([list(cp_ranks)])

    @nki.jit
    def attn_block_test(xn, rope, seg, row_mod, attn_wqkv, attn_wg, attn_wo, attn_qgain, attn_kgain, attn_sink,
                        attn_shift, lref_tab):
        yo = nl.ndarray((cfg.S, cfg.HID), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="yo")
        ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
              for s in attn_workspace(cfg, lnc=nl.num_programs())}
        w = dict(attn_wqkv=attn_wqkv, attn_wg=attn_wg, attn_wo=attn_wo, attn_qgain=attn_qgain,
                 attn_kgain=attn_kgain, attn_sink=attn_sink, attn_shift=attn_shift)
        if dynamic_lref:
            tab = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tab, src=lref_tab)
            vals = [nisa.scalar_load(tab[0:1, i:i + 1]) for i in range(4)]
            lref = {"l": vals[0], "attn_slot": (vals[1], vals[2], vals[3])}
        else:
            lref = {"l": layer, "attn_slot": slots}
        attn_block(cfg, xn, yo, rope, seg, row_mod, lref, w, ws, group)
        return yo

    return attn_block_test
