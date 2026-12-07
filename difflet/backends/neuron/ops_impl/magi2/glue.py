"""MAGI-2 giga kernel glue (NKI, inline in the giga trace): embedders, mHC boundaries, norms, final head.

Numerics follow vllm-omni's MAGI-2 preview (Apache-2.0) operation by operation:

- pre-adapter: fp32 Linear per modality, rounded once to bf16; the time embedding overwrites columns [0, 64).
- mHC logits: ``rmsnorm_fp32(X) * (w + 1) @ phi`` computed as ``rs * (X @ phi')`` with ``phi' = (w + 1) * phi``
  (fp32, split into bf16 hi + lo); pre = bf16(sigmoid(a s z + b)), post = bf16(2 sigmoid(...)),
  res = bf16(sinkhorn(a s z + b)), 20 iterations, eps 1e-12, columns first.
- hyper-connect: X' = bf16(bf16(sum_j res[i, j] X_j) + bf16(post[i] y)).
- branch input: bf16(sum_n pre[n] X_n); RMSNorm(eps 1e-6) * (w + 1) -> bf16 (pad rows 0).
- head: rmsnorm_fp32 * (w + 1) @ W (fp32), video rows -> cols [0, 48), audio rows -> [0, 64), others 0.

Layout (giga_contract.md): X [S, 4H] bf16 token-major, streams contiguous; per-row modality from row_mod.
Every function works on the row tiles of the calling program; the caller handles barriers.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

from .giga_cfg import Magi2GigaCfg

P = 128
COEF_COLS = 32           # coef buffer [S, 32] fp32: post 0..3, res 4..19
MC_A_PRE, MC_A_POST, MC_A_RES = 0, 1, 2      # mhc_coef [L, 2, 32]: alphas * scale
MC_B_PRE, MC_B_POST, MC_B_RES = 4, 8, 12     # biases (4, 4, 16)
HEAD_COLS = 64           # one modality block of the head (video padded 48 -> 64)


# --- small helpers --------------------------------------------------------------------------------------

def tile(n, rest, dtype, buffer=nl.sbuf):
    """[n, *rest] tile of a row tile with n <= P rows, carved from a full [P, *rest] buffer: every per-tile
    tensor then starts at partition 0, so instructions mixing tensors of a 64-row tail tile never see different
    base partitions (neuronx-cc NCC_IBIR297 when the allocator puts a 64-row tensor at partition 64)."""
    t = nl.ndarray((P,) + tuple(rest), dtype=dtype, buffer=buffer)
    return t if n == P else t[0:n]


def _stride0(t) -> int:
    s = 1
    for d in t.shape[1:]:
        s *= d
    return s


def dyn(t, idx, pattern, offset=0):
    """HBM view of ``t`` at leading index ``idx`` (Python int or runtime NkiScalar) plus a static element offset."""
    if isinstance(idx, int):
        return t.ap(pattern=pattern, offset=offset + idx * _stride0(t))
    return t.ap(pattern=pattern, offset=offset, scalar_offset=idx, indirect_dim=0)


def modality_masks(row_mod, r0, n):
    """fp32 [n, 1] masks (video, audio, text) and the int32 row_mod tile of rows [r0, r0 + n)."""
    rm = tile(n, (1,), nl.int32)
    nisa.dma_copy(dst=rm, src=row_mod[r0:r0 + n, :])
    masks = []
    for m in range(3):
        mk = tile(n, (1,), nl.float32)
        nisa.tensor_scalar(dst=mk, data=rm, op0=nl.equal, operand0=m)
        masks.append(mk)
    return rm, masks


def rms_rsqrt(x, n, width, eps, chunk=2048):
    """[n, 1] fp32 rsqrt(mean(x^2) + eps) over the free dim of the SBUF tile x [n, width]."""
    nch = (width + chunk - 1) // chunk
    parts = tile(n, (nch,), nl.float32)
    for c in range(nch):
        w = min(chunk, width - c * chunk)
        junk = tile(n, (w,), nl.float32)
        nisa.activation(dst=junk, op=nl.square, data=x[:, c * chunk:c * chunk + w], reduce_op=nl.add,
                        reduce_res=parts[:, c:c + 1], reduce_cmd=nisa.reduce_cmd.reset_reduce)
    rs = tile(n, (1,), nl.float32)
    if nch > 1:
        nisa.tensor_reduce(dst=rs, op=nl.add, data=parts, axis=1)
    else:
        nisa.tensor_copy(dst=rs, src=parts)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.multiply, operand0=1.0 / width, op1=nl.add, operand1=eps)
    nisa.activation(dst=rs, op=nl.rsqrt, data=rs)
    return rs



# --- pre-adapter ------------------------------------------------------------------------------------------

def embed(cfg: Magi2GigaCfg, X, x_tok, x0g, txt_idx, temb4, row_mod, emb_v, emb_vb, emb_a, emb_ab, tiles):
    """X rows of ``tiles`` = bf16(video/audio embedder(x_tok) + bias) or the text row, then cols [0, 64) = temb.

    x_tok [S, 64] fp32 (video channels [0, 48), audio [0, 64), text / pad rows 0); temb4 [4, 64] bf16 = the time
    embedding of a video / audio / text / pad row, gathered per row by row_mod.
    emb_v [2, 48, W] / emb_a [2, 64, W] bf16 (hi, lo of W^T fp32), emb_vb / emb_ab [2, 1, W] bf16 (bias hi, lo).
    x0g [cp * T, Wc] bf16: the branch's text pre-adapter rows by column slice (text_rows.py); a text row's columns
    [s Wc, (s + 1) Wc) are row s T + txt_idx of x0g (txt_idx [S, 1] int32, 0 on other rows, which are masked).
    """
    W, C, k_tok = cfg.W, cfg.emb_chunk, cfg.tok_ch
    T, Wc = cfg.text_max, cfg.txt_cols
    ch = {"v": cfg.video_ch, "a": cfg.audio_ch}
    # per tile: x hi / lo transposed [64, n] bf16 (exact PE transposes), masks, time embedding rows
    xs = []
    for (r0, n) in tiles:
        xf = tile(n, (k_tok,), nl.float32)
        nisa.dma_copy(dst=xf, src=x_tok[r0:r0 + n, :])
        xh = tile(n, (k_tok,), nl.bfloat16)
        nisa.tensor_copy(dst=xh, src=xf)
        xhf = tile(n, (k_tok,), nl.float32)
        nisa.tensor_copy(dst=xhf, src=xh)
        xl = tile(n, (k_tok,), nl.bfloat16)
        nisa.tensor_tensor(dst=xl, data1=xf, data2=xhf, op=nl.subtract)
        pt = nl.ndarray((k_tok, 2, n), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt[:, 0, :], data=xh)
        nisa.nc_transpose(dst=pt[:, 1, :], data=xl)
        xT = nl.ndarray((k_tok, 2, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xT, src=pt)
        rm, masks = modality_masks(row_mod, r0, n)
        tm = tile(n, (temb4.shape[1],), nl.bfloat16)
        nisa.dma_copy(dst=tm, src=temb4.vector_select(0, rm))
        it = tile(n, (1,), nl.int32)
        nisa.dma_copy(dst=it, src=txt_idx[r0:r0 + n, :])
        xs.append((xT[:, 0, :], xT[:, 1, :], masks, tm, it))
    ones = nl.ndarray((1, P), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    for c in range(W // C):
        wts = {}
        for key, w, wb in (("v", emb_v, emb_vb), ("a", emb_a, emb_ab)):
            k = ch[key]
            ws = nl.ndarray((k, 2, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=ws, src=w.ap(pattern=[[W, k], [k * W, 2], [1, C]], offset=c * C))
            bs = nl.ndarray((1, 2, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=bs, src=wb.ap(pattern=[[W, 1], [W, 2], [1, C]], offset=c * C))
            wts[key] = (k, ws, bs)
        for ti, (r0, n) in enumerate(tiles):
            xh, xl, masks, tm, it = xs[ti]
            ps = {}
            for key in ("v", "a"):
                k, ws, bs = wts[key]
                acc = tile(n, (C,), nl.float32, nl.psum)
                nisa.nc_matmul(dst=acc, stationary=xh[0:k, :], moving=ws[:, 0, :], accumulate=False)
                nisa.nc_matmul(dst=acc, stationary=xh[0:k, :], moving=ws[:, 1, :], accumulate=True)
                nisa.nc_matmul(dst=acc, stationary=xl[0:k, :], moving=ws[:, 0, :], accumulate=True)
                nisa.nc_matmul(dst=acc, stationary=ones[:, 0:n], moving=bs[:, 0, :], accumulate=True)
                nisa.nc_matmul(dst=acc, stationary=ones[:, 0:n], moving=bs[:, 1, :], accumulate=True)
                ps[key] = acc
            e = tile(n, (C,), nl.float32)
            nisa.tensor_scalar(dst=e, data=ps["v"], op0=nl.multiply, operand0=masks[0])
            nisa.scalar_tensor_tensor(dst=e, data=ps["a"], op0=nl.multiply, operand0=masks[1], op1=nl.add, operand1=e)
            sl, off = divmod(c * C, Wc)
            tx = tile(n, (C,), nl.bfloat16)
            nisa.dma_copy(dst=tx, src=x0g[sl * T:(sl + 1) * T, off:off + C].vector_select(0, it))
            xo = tile(n, (C,), nl.bfloat16)
            nisa.scalar_tensor_tensor(dst=xo, data=tx, op0=nl.multiply, operand0=masks[2], op1=nl.add, operand1=e)
            if c == 0:
                nisa.tensor_copy(dst=xo[:, 0:tm.shape[1]], src=tm)
            nisa.dma_copy(dst=X[r0:r0 + n, c * C:(c + 1) * C], src=xo)


# --- mHC boundary: leave the previous sub-block, enter the next one --------------------------------------

GR = 32                  # rows per stream-major group: 4 streams x 32 rows fill the 128 partitions
MIX_COLS = 512           # one fp32 PSUM bank per mixing / branch-input matmul
NBUF = 4                 # PSUM ring of [P, 512] fp32 accumulators (mixing, branch, branch input), program order
NTR = 3                  # contraction: PSUM ring of transposed 128-column chunks and SBUF ring of their copies
LOOK = 2                 # contraction: transposes this many chunks ahead of their matmuls (LOOK < NTR)
NSB = 3                  # SBUF ring of the rounded mix / branch halves of the leave
LEAVE_PATTERN = "AAB"    # leave chunk engines, A: ACT mix, DVE branch, GpSimd add; B: ACT mix + branch, DVE add
EXACT_LEAVE = True       # leave rounds like the reference (False: one rounding of the fp32 sum; trace-time switch)
ACT, DVE, POOL = nisa.engine.scalar, nisa.engine.vector, nisa.engine.gpsimd


def _dma(dst, src):
    """Plain loads / stores on the Sync queue's hardware DGE (keeps the compute engines' queues free of waits)."""
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


class GlueConsts:
    """Per-program 0/1 masks for the stream-major layout (built once per kernel, GpSimd iota + Vector):

    - ``sel[g]`` [P, 128] bf16: sel[g][p, (k, r)] = (p == 32 g + r) for k = 0..3 (picks row 32 g + r of a tile);
    - ``mask_r`` [P, 128] bf16: mask_r[p, (k, r)] = (r == p % 32);
    - ``mask_j`` [P, 16] fp32: mask_j[p, (i, k)] = (k == p // 32);
    - ``colq[g]`` [P, 128] bf16: colq[g][p, (g', r)] = (g' == g) (r == p % 32);
    - ``ident`` [P, P] bf16: the identity.
    """

    def __init__(self):
        ng = P // GR
        self.sel = []
        for g in range(ng):
            it = nl.ndarray((P, 4, GR), dtype=nl.float32, buffer=nl.sbuf)
            nisa.iota(dst=it, pattern=[[0, 4], [-1, GR]], offset=-GR * g, channel_multiplier=1)
            s = nl.ndarray((P, 4 * GR), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=s.reshape((P, 4, GR)), data=it, op0=nl.equal, operand0=0.0)
            self.sel.append(s)
        self.mask_r = nl.ndarray((P, 4 * GR), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=self.mask_r, data1=self.sel[0], data2=self.sel[1], op=nl.add)
        for g in range(2, ng):
            nisa.tensor_tensor(dst=self.mask_r, data1=self.mask_r, data2=self.sel[g], op=nl.add)
        it = nl.ndarray((P, 4, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=it, pattern=[[0, 4], [-GR, 4]], offset=0, channel_multiplier=1)     # p - 32 k
        ge = nl.ndarray((P, 4, 4), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ge, data=it, op0=nl.greater_equal, operand0=0.0)
        self.mask_j = nl.ndarray((P, 16), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=self.mask_j.reshape((P, 4, 4)), data=it, op0=nl.less, operand0=float(GR),
                                  op1=nl.multiply, operand1=ge)
        self.colq = []
        for g in range(ng):
            q = nl.ndarray((P, ng * GR), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=q, value=0.0)
            nisa.tensor_copy(dst=q[:, g * GR:(g + 1) * GR], src=self.mask_r[:, 0:GR])
            self.colq.append(q)
        it = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=it, pattern=[[-1, P]], offset=0, channel_multiplier=1)              # p - q
        self.ident = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=self.ident, data=it, op0=nl.equal, operand0=0.0)


def to_stream_major(gk: GlueConsts, vals, n, g, mask_cols):
    """[P, 1]-column broadcast helper: d[(k, r)] = vals[32 g + r, k] for a row-layout bf16 tile vals [n, K]
    (K = 4: one value per stream; K = 16: (i, k) blocks, giving d[(k, r), i]). Returns an fp32 SBUF tile
    [P, K // 4] (exact: selection matmul of bf16 values, then the k = p // 32 column)."""
    K = vals.shape[1]
    pr = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=pr, stationary=gk.sel[g][0:n, :], moving=vals)
    e = nl.ndarray((P, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=e, data1=pr, data2=mask_cols, op=nl.multiply)
    d = nl.ndarray((P, K // 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=d, op=nl.add, data=e.reshape((P, K // 4, 4)), axis=2)
    return d


def stream_view(T, cfg: Magi2GigaCfg, r0, n, j):
    """HBM view [32, n // 32, H] of stream j of rows [r0, r0 + n) of T [S, W]: element (r, g, c) is row
    r0 + 32 g + r, column j H + c (partitions 32 j .. 32 j + 31 of a stream-major tile)."""
    W, H = cfg.W, cfg.H
    return T.ap(pattern=[[W, GR], [GR * W, n // GR], [1, H]], offset=r0 * W + j * H)


def load_streams(cfg: Magi2GigaCfg, X, r0, n):
    """Rows [r0, r0 + n) of X [S, W] stream-major: t[32 j + r, g, c] = X[r0 + 32 g + r, j H + c]."""
    t = nl.ndarray((P, P // GR, cfg.H), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(cfg.n_streams):
        _dma(t[GR * j:GR * (j + 1), 0:n // GR, :], stream_view(X, cfg, r0, n, j))
    return t


def store_streams(cfg: Magi2GigaCfg, X, t, r0, n):
    for i in range(cfg.n_streams):
        _dma(stream_view(X, cfg, r0, n, i), t[GR * i:GR * (i + 1), 0:n // GR, :])


def load_inputs(cfg: Magi2GigaCfg, X, yo, coef, row_mod, r0, n, leave: bool):
    """One tile's DMA inputs (issued ahead of its compute): X stream-major, and for a leave y and coef rows."""
    d = {"xs": load_streams(cfg, X, r0, n)}
    if leave:
        d["y"] = tile(n, (cfg.H,), nl.bfloat16)
        _dma(d["y"], yo[r0:r0 + n, :])
        d["cf"] = tile(n, (COEF_COLS,), nl.float32)
        _dma(d["cf"], coef[r0:r0 + n, :])
    d["rm"] = tile(n, (1,), nl.int32)
    _dma(d["rm"], row_mod[r0:r0 + n, :])
    return d


def masks_of(rm):
    masks = []
    for m in range(3):
        mk = tile(rm.shape[0], (1,), nl.float32)
        nisa.tensor_scalar(dst=mk, data=rm, op0=nl.equal, operand0=m)
        masks.append(mk)
    return masks


def rsqrt_of(ss, n, width, eps):
    rs = tile(n, (1,), nl.float32)
    nisa.tensor_scalar(dst=rs, data=ss, op0=nl.multiply, operand0=1.0 / width, op1=nl.add, operand1=eps)
    nisa.activation(dst=rs, op=nl.rsqrt, data=rs)
    return rs


class EnterState:
    """Per-program, per-boundary state of an enter phase: weights in SBUF, coefficient accumulators."""

    def __init__(self, cfg: Magi2GigaCfg, mhc_phi, mhc_coef, gain, gstage, layer, branch: int, ntiles: int):
        kc, nc = cfg.W // P, cfg.n_coef
        self.phi = nl.ndarray((P, kc, 3 * 2 * nc), dtype=nl.bfloat16, buffer=nl.sbuf)
        n_l = mhc_phi.shape[1] * P * kc * 6 * nc
        nisa.dma_copy(dst=self.phi, src=dyn(mhc_phi, layer, [[kc * 6 * nc, P], [6 * nc, kc], [1, 6 * nc]],
                                            offset=branch * (n_l // mhc_phi.shape[1])))
        self.cf = nl.ndarray((P, COEF_COLS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=self.cf, src=dyn(mhc_coef, layer, [[0, P], [1, COEF_COLS]], offset=branch * COEF_COLS))
        # this layer's per-modality gains [4, H] -> private staging, gathered per row later
        nisa.dma_copy(dst=gstage, src=dyn(gain, layer, [[cfg.H, 4], [1, cfg.H]]))
        self.gstage = gstage
        self.res = nl.ndarray((P, ntiles, cfg.n_streams * cfg.n_streams), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=self.res, value=0.0)
        self.post = nl.ndarray((P, ntiles, cfg.n_streams), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=self.post, value=0.0)


def mhc_enter_finish(cfg: Magi2GigaCfg, st: EnterState, coef, tiles):
    """Batched Sinkhorn over the program's tiles, then post / res (bf16 values) -> coef rows."""
    ns, T = cfg.n_streams, len(tiles)
    M = st.res                                                   # [P, T, 16] logits
    M4 = M.reshape((P, T, ns, ns))                               # [p, t, i, j]
    mx = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=M, axis=2)
    nisa.tensor_tensor(dst=M, data1=M, data2=mx.reshape((P, T, 1)).broadcast(2, ns * ns), op=nl.subtract)
    nisa.activation(dst=M, op=nl.exp, data=M)
    s = nl.ndarray((P, T, ns), dtype=nl.float32, buffer=nl.sbuf)
    for _ in range(cfg.sinkhorn_iters):
        nisa.tensor_reduce(dst=s, op=nl.add, data=M4.permute((0, 1, 3, 2)), axis=3)      # column sums [p, t, j]
        nisa.tensor_scalar(dst=s, data=s, op0=nl.add, operand0=cfg.sinkhorn_eps)
        nisa.reciprocal(dst=s, data=s)
        nisa.tensor_tensor(dst=M4, data1=M4, data2=s.reshape((P, T, 1, ns)).broadcast(2, ns), op=nl.multiply)
        nisa.tensor_reduce(dst=s, op=nl.add, data=M4, axis=3)                             # row sums [p, t, i]
        nisa.tensor_scalar(dst=s, data=s, op0=nl.add, operand0=cfg.sinkhorn_eps)
        nisa.reciprocal(dst=s, data=s)
        nisa.tensor_tensor(dst=M4, data1=M4, data2=s.reshape((P, T, ns, 1)).broadcast(3, ns), op=nl.multiply)
    rb = nl.ndarray((P, T, ns * ns), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rb, src=M)
    out = nl.ndarray((P, T, COEF_COLS), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=out, value=0.0)
    nisa.tensor_copy(dst=out[:, :, 0:ns], src=st.post)
    nisa.tensor_copy(dst=out[:, :, ns:ns + ns * ns], src=rb)
    for ti, (r0, n) in enumerate(tiles):
        nisa.dma_copy(dst=coef[r0:r0 + n, :], src=out[0:n, ti, :])


# --- final head (post-adapter) --------------------------------------------------------------------------

def load_head(cfg: Magi2GigaCfg, head_w):
    """head_w [P, W/P, 4*64] bf16: (video hi | video lo | audio hi | audio lo), (w + 1) folded in."""
    hw = nl.ndarray((P, cfg.W // P, 4 * HEAD_COLS), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=hw, src=head_w)
    return hw


# --- one boundary over the program's tiles: software pipeline ----------------------------------------------
#
# Per tile, phase A = leave (X' formed in place in the loaded stream-major tile) + the logits / head contraction,
# which trails the leave by one 512-column step (throughput work on all engines); phase B = the enter (or head)
# tail: coefficients, branch input, RMSNorm, stores (a latency chain). Program order interleaves A(t + 1) with
# B(t) step by step, so the engines' in-order queues always hold independent work.

class Ring:
    """PSUM [P, 512] fp32 slots handed out in program order (shared by every phase of a boundary)."""

    def __init__(self):
        self.t = nl.ndarray((P, NBUF, MIX_COLS), dtype=nl.float32, buffer=nl.psum)
        self.k = 0

    def next(self):
        s = self.t[:, self.k % NBUF, :]
        self.k += 1
        return s


def run_interleaved(*gens):
    """Emit the given phase generators round-robin, one step each, until all are exhausted."""
    gens = [g for g in gens if g is not None]
    while gens:
        for g in list(gens):
            try:
                next(g)
            except StopIteration:
                gens.remove(g)


def phase_a(cfg, gk, ring, ld, n, leave: bool, exact: bool, w_sb, ncols, out: dict):
    """Leave (X' in place in ld["xs"]) and the contraction X' @ w_sb plus row sums of squares; leaves
    out["pl"] [n, ncols] fp32 SBUF and out["ss"] [n, 1] fp32."""
    H, ns = cfg.H, cfg.n_streams
    ng, ncc = n // GR, H // P
    xs = ld["xs"]
    if leave:
        y, cf = ld["y"], ld["cf"]
        resb = tile(n, (ns * ns,), nl.bfloat16)
        nisa.tensor_copy(dst=resb, src=cf[:, ns:ns + ns * ns])
        postb = tile(n, (ns,), nl.bfloat16)
        nisa.tensor_copy(dst=postb, src=cf[:, 0:ns])
        smats, bmats = [], []
        for g in range(ng):
            ej = to_stream_major(gk, resb, n, g, gk.mask_j)          # [(k, r), i] = res[r, i, k]
            smat = nl.ndarray((P, ns * GR), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=smat.reshape((P, ns, GR)), data1=gk.mask_r.reshape((P, ns, GR)),
                               data2=ej.reshape((P, ns, 1)).broadcast(2, GR), op=nl.multiply)
            bmat = tile(n, (ns * GR,), nl.bfloat16)
            nisa.tensor_tensor(dst=bmat.reshape((n, ns, GR)), data1=gk.sel[g][0:n, :].reshape((n, ns, GR)),
                               data2=postb.reshape((n, ns, 1)).broadcast(2, GR), op=nl.multiply)
            smats.append(smat)
            bmats.append(bmat)
        mring = [nl.ndarray((P, MIX_COLS), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(NSB)]
        bring = [nl.ndarray((P, MIX_COLS), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(NSB)]
    # PSUM is 8 banks of [P, 2 KiB] and every PSUM tensor takes whole banks: the logits / head accumulator and
    # the Gram matrix share one bank, the transposes' ring is one tensor (2 banks), the mixing ring 4 banks
    assert ncols <= MIX_COLS // 2
    ag = nl.ndarray((P, MIX_COLS), dtype=nl.float32, buffer=nl.psum)
    acc = ag[0:n, 0:ncols]
    gram = ag[0:n, MIX_COLS // 2:MIX_COLS // 2 + P]
    tring = nl.ndarray((P, NTR, ng, P), dtype=nl.bfloat16, buffer=nl.psum)
    xring = [nl.ndarray((P, ns, ng * GR), dtype=nl.bfloat16, buffer=nl.sbuf) for _ in range(NTR)]
    state = {"k": 0, "staged": 0, "mm": 0}

    def leave_step(c):
        cs = slice(c * MIX_COLS, (c + 1) * MIX_COLS)
        for g in range(ng):
            k = state["k"]
            state["k"] += 1
            kind = LEAVE_PATTERN[k % len(LEAVE_PATTERN)]
            pm = ring.next()
            nisa.nc_matmul(dst=pm, stationary=smats[g], moving=xs[:, g, cs], accumulate=False)
            if exact:
                pb = ring.next()
                nisa.nc_matmul(dst=pb, stationary=bmats[g], moving=y[:, cs], accumulate=False)
                mb, bb = mring[k % NSB], bring[k % NSB]
                nisa.tensor_copy(dst=mb, src=pm, engine=ACT)
                nisa.tensor_copy(dst=bb, src=pb, engine=DVE if kind == "A" else ACT)
                nisa.tensor_tensor(dst=xs[:, g, cs], data1=mb, data2=bb, op=nl.add,
                                   engine=POOL if kind == "A" else DVE)
            else:
                nisa.nc_matmul(dst=pm, stationary=bmats[g], moving=y[:, cs], accumulate=True)
                nisa.tensor_copy(dst=xs[:, g, cs], src=pm, engine=ACT)

    def stage(j):                         # transposes of 128-column chunk j, then the PSUM -> SBUF copy
        pt = tring[:, j % NTR, :, :]
        for g in range(ng):
            nisa.nc_transpose(dst=pt[:, g, :], data=xs[:, g, j * P:(j + 1) * P])
        nisa.tensor_copy(dst=xring[j % NTR].reshape((P, ns, ng, GR)).permute((0, 2, 1, 3)),
                         src=pt.reshape((P, ng, ns, GR)), engine=DVE if j % 3 != 2 else ACT)

    def mm(j):
        xT = xring[j % NTR]
        for i in range(ns):
            first = j == 0 and i == 0
            nisa.nc_matmul(dst=acc, stationary=xT[:, i, :], moving=w_sb[:, i * ncc + j, :], accumulate=not first)
            nisa.nc_matmul(dst=gram[:, 0:n], stationary=xT[:, i, :], moving=xT[:, i, :], accumulate=not first)

    def advance(upto):                    # stage chunks < upto, matmuls LOOK behind
        while state["staged"] < upto:
            stage(state["staged"])
            state["staged"] += 1
            if state["staged"] - state["mm"] > LOOK:
                mm(state["mm"])
                state["mm"] += 1

    per = MIX_COLS // P
    for c in range(H // MIX_COLS):
        if leave:
            leave_step(c)
            advance(c * per)              # chunks of the previous step
        else:
            advance((c + 1) * per)
        yield
    advance(ncc)
    while state["mm"] < ncc:
        mm(state["mm"])
        state["mm"] += 1
    pl = tile(n, (ncols,), nl.float32)
    nisa.tensor_copy(dst=pl, src=acc, engine=DVE)
    gd = tile(n, (n,), nl.float32)
    nisa.tensor_tensor(dst=gd, data1=gram[:, 0:n], data2=gk.ident[0:n, 0:n], op=nl.multiply)
    ss = tile(n, (1,), nl.float32)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=gd, axis=1)
    out["pl"], out["ss"] = pl, ss
    yield


def phase_b_enter(cfg, gk, st, ring, xs, rm, gn, xn, r0, n, ti, a: dict):
    """Coefficients, branch input bf16(sum_k pre_k X'_k), RMSNorm with the row's gain, store xn."""
    H, ns, nc = cfg.H, cfg.n_streams, cfg.n_coef
    pls, ss = a["pl"], a["ss"]
    masks = masks_of(rm)
    rs = rsqrt_of(ss, n, cfg.W, cfg.eps)
    z = tile(n, (nc,), nl.float32)
    for m in range(3):
        zm = tile(n, (nc,), nl.float32)
        nisa.tensor_tensor(dst=zm, data1=pls[:, 2 * m * nc:(2 * m + 1) * nc],
                           data2=pls[:, (2 * m + 1) * nc:(2 * m + 2) * nc], op=nl.add)
        if m == 0:
            nisa.tensor_scalar(dst=z, data=zm, op0=nl.multiply, operand0=masks[m])
        else:
            nisa.scalar_tensor_tensor(dst=z, data=zm, op0=nl.multiply, operand0=masks[m], op1=nl.add, operand1=z)
    nisa.tensor_scalar(dst=z, data=z, op0=nl.multiply, operand0=rs)
    cf = st.cf
    tp = tile(n, (ns,), nl.float32)
    nisa.scalar_tensor_tensor(dst=tp, data=z[:, 0:ns], op0=nl.multiply, operand0=cf[0:n, MC_A_PRE:MC_A_PRE + 1],
                              op1=nl.add, operand1=cf[0:n, MC_B_PRE:MC_B_PRE + ns])
    pre_b = tile(n, (ns,), nl.bfloat16)
    nisa.activation(dst=pre_b, op=nl.sigmoid, data=tp)
    yield
    tq = tile(n, (ns,), nl.float32)
    nisa.scalar_tensor_tensor(dst=tq, data=z[:, ns:2 * ns], op0=nl.multiply,
                              operand0=cf[0:n, MC_A_POST:MC_A_POST + 1], op1=nl.add,
                              operand1=cf[0:n, MC_B_POST:MC_B_POST + ns])
    nisa.activation(dst=tq, op=nl.sigmoid, data=tq)
    post_b = tile(n, (ns,), nl.bfloat16)
    nisa.tensor_scalar(dst=post_b, data=tq, op0=nl.multiply, operand0=2.0)
    nisa.tensor_copy(dst=st.post[0:n, ti, :], src=post_b)
    nisa.scalar_tensor_tensor(dst=st.res[0:n, ti, :], data=z[:, 2 * ns:nc], op0=nl.multiply,
                              operand0=cf[0:n, MC_A_RES:MC_A_RES + 1], op1=nl.add,
                              operand1=cf[0:n, MC_B_RES:MC_B_RES + ns * ns])
    qs = []
    for g in range(n // GR):
        e2 = to_stream_major(gk, pre_b, n, g, gk.mask_j[:, 0:ns])       # [(k, r), 1] = pre[r, k]
        q = nl.ndarray((P, n), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=q, data=gk.colq[g][:, 0:n], op0=nl.multiply, operand0=e2)
        qs.append(q)
    yield
    xin = tile(n, (H,), nl.bfloat16)
    for c in range(H // MIX_COLS):
        cs = slice(c * MIX_COLS, (c + 1) * MIX_COLS)
        px = ring.next()[0:n, :]
        for g, q in enumerate(qs):
            nisa.nc_matmul(dst=px, stationary=q, moving=xs[:, g, cs], accumulate=g > 0)
        nisa.tensor_copy(dst=xin[:, cs], src=px, engine=ACT)
        yield
    rs2 = rms_rsqrt(xin, n, H, cfg.eps)
    yield
    xo = tile(n, (H,), nl.bfloat16)
    nisa.scalar_tensor_tensor(dst=xo, data=xin, op0=nl.multiply, operand0=rs2, op1=nl.multiply, operand1=gn)
    _dma(xn[r0:r0 + n, :], xo)
    yield


def phase_b_head(cfg, rm, v, r0, n, a: dict):
    HC = HEAD_COLS
    phs, ss = a["pl"], a["ss"]
    masks = masks_of(rm)
    rs = rsqrt_of(ss, n, cfg.W, cfg.eps)
    out = tile(n, (HC,), nl.float32)
    for m in range(2):
        hm = tile(n, (HC,), nl.float32)
        nisa.tensor_tensor(dst=hm, data1=phs[:, 2 * m * HC:(2 * m + 1) * HC],
                           data2=phs[:, (2 * m + 1) * HC:(2 * m + 2) * HC], op=nl.add)
        nisa.tensor_scalar(dst=hm, data=hm, op0=nl.multiply, operand0=rs)
        if m == 0:
            nisa.tensor_scalar(dst=out, data=hm, op0=nl.multiply, operand0=masks[0])
        else:
            nisa.scalar_tensor_tensor(dst=out, data=hm, op0=nl.multiply, operand0=masks[1], op1=nl.add, operand1=out)
    _dma(v[r0:r0 + n, :], out)
    yield


def boundary(cfg, *, X, yo, coef, xn, v, row_mod, tiles, gstage, leave: bool, enter,
             layer=None, mhc_phi=None, mhc_coef=None, gain=None, head_w=None, gk=None, exact_leave=None):
    exact = EXACT_LEAVE if exact_leave is None else exact_leave
    if gk is None:
        gk = GlueConsts()
    st = hw = None
    if enter in ("attn", "mlp"):
        st = EnterState(cfg, mhc_phi, mhc_coef, gain, gstage, layer, 0 if enter == "attn" else 1, len(tiles))
        w_sb, ncols = st.phi, 6 * cfg.n_coef
    elif enter == "head":
        hw = load_head(cfg, head_w)
        w_sb, ncols = hw, 4 * HEAD_COLS
    else:
        raise ValueError(f"boundary: enter must be attn, mlp or head, not {enter!r}")
    ring = Ring()
    nxt = load_inputs(cfg, X, yo, coef, row_mod, *tiles[0], leave)
    prev = None                                     # B phase (generator factory) of the previous tile
    for ti, (r0, n) in enumerate(tiles):
        ld = nxt
        if ti + 1 < len(tiles):
            nxt = load_inputs(cfg, X, yo, coef, row_mod, *tiles[ti + 1], leave)
        a_out = {}
        run_interleaved(phase_a(cfg, gk, ring, ld, n, leave, exact, w_sb, ncols, a_out),
                        prev() if prev is not None else None)
        if leave:
            store_streams(cfg, X, ld["xs"], r0, n)
        prev = _b_factory(cfg, gk, st, ring, ld, xn, v, r0, n, ti, a_out)
    run_interleaved(prev())
    if st is not None:
        mhc_enter_finish(cfg, st, coef, tiles)


def _b_factory(cfg, gk, st, ring, ld, xn, v, r0, n, ti, a_out):
    if st is not None:
        gn = tile(n, (cfg.H,), nl.float32)
        nisa.dma_copy(dst=gn, src=st.gstage.vector_select(0, ld["rm"]))
        return lambda: phase_b_enter(cfg, gk, st, ring, ld["xs"], ld["rm"], gn, xn, r0, n, ti, a_out)
    return lambda: phase_b_head(cfg, ld["rm"], v, r0, n, a_out)
