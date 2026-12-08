"""MAGI-2 MLP block, dense GEMM side, as NKI 0.8 functions (trn2, LNC2): our own kernels.

Pieces (the MoE block is composed from them; difflet/backends/neuron/ops_impl/magi2/giga_contract.md sections 2-6):

* ``dense_mlp``: layers 0, 1, 38, 39, ``y = down_m(SwiGLU7(xn @ [gate_m | up_m]))`` with the weights of the
  row's modality m (3072 -> 2 x 8192 -> 3072);
* ``load_rows_T``: rows of an HBM [S, H] bf16 tensor -> their transpose in SBUF (PE transposes);
* MoE layers (composed into the MoE block): ``split_head_T`` (one head's split_linear columns, transposed, for
  the router), ``shared_msse`` (shared + modality shared expert -> ws["mlp_ysm"] fp32 rows; no collectives, runs
  while the dispatch all-to-all is in flight), ``merge_out`` (yo = bf16(merge_linear(routed) + ysm)). Between
  shared_msse and merge_out the caller must core_barrier ws["mlp_ysm"] (the two split rows differently).
  Packing (tile-major, ``pack_moe_dense``): moe_wsplit [n_moe, heads, 128, KT, DH]; moe_sh_w1 [n_moe, HT, 128, KT,
  256] and moe_msh_w1 [n_moe, 3, ...] (gate | up tile pairs, as wug); moe_sh_w2 [n_moe, CT, 128, HT, CW],
  moe_msh_w2 [n_moe, 3, ...] and moe_wmerge [n_moe, CT, 128, KT, CW] (as wd). The fc2s and merge run
  activation-stationary (rows out, so ysm is a rows tensor and runtime row counts stay in the DMAs).

GEMM orientation: weights-stationary everywhere, ``stationary = W[k-tile, 128 out]``, ``moving = act^T[k-tile, B
rows]`` (B <= 512 a static block width). The up projection's output ``h^T [128 hidden, B]`` lands in PSUM in exactly
the layout the down projection needs, and SwiGLU7 runs on the fp32 PSUM values at the eviction. The down projection's
``y^T`` is evicted to bf16 (the one rounding) and turned back into rows by PE transposes (exact), then written to HBM
6 KiB per row.

Static shapes, runtime rows only in DMAs: on trn2 compute instructions with runtime sizes (matmul / ACT / DVE
access patterns with a runtime count) run ~40% slower than static ones (measured: 5.20 vs 3.77 ms per layer), while
runtime DMA offsets / partition counts, runtime weight slots and fori loops cost nothing measurable. So a block always
computes B columns; a runtime row count n <= B only limits the rows read (the rest of the block's columns are
garbage) and the rows written.

Rows. An all-video rank (video_end == S, the 540p case for 30 of 32 ranks) runs static blocks (no loops): each LNC2
program does S / 2 rows as ceil(S / 1024) blocks (4 x 464 at S = 3712). Otherwise per modality m the row range
[lo_m, hi_m) (from seg) is split between the two programs as [lo, lo + half) and [hi - half, hi), half =
ceil(len / 2) (they share the middle row when len is odd; both write the same values), so both programs run the same
trip counts (LNC2 rule) and no block is empty: nb = ceil(half / B_m) blocks of ceil(half / nb) valid rows in a fori
loop, weights of slot ``mlp_slot[m]``. Pad rows [text_end, S) are written with zeros.

Weight packing (this module owns it; replaces giga_contract 6's K-major dense tensors), tile-major so every
weight DMA moves >= 12 KiB contiguous per partition:

* ``wug [slots, JT, 128, KT, 256]`` bf16: ``wug[s, j, p, k, c] = W_gate[128 k + p, 128 j + c]`` for c < 128 and
  ``W_up[128 k + p, 128 j + c - 128]`` for c >= 128 (W = the checkpoint weight transposed, [in, out]);
* ``wd [slots, CT, 128, JT, CW]`` bf16: ``wd[s, c, p, j, n] = W_down[128 j + p, CW c + n]`` ([in = hidden, out]).

SwiGLU7 (reference: g' = min(g, 7); g' * sigmoid(1.702 g') * (clamp(u, -7, 7) + 1), fp32): with
f(g) = g * sigmoid(1.702 g), f(min(g, 7)) = min(f(g), f(7)) for every g (f is increasing where it is
positive and f(7) > 0 > f(g) elsewhere), and clamp(u, -7, 7) + 1 = clamp(u + 1, -6, 8).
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
SWIGLU_ALPHA = 1.702
_g7 = np.float32(7.0)
#: f(7) = 7 sigmoid(1.702 * 7) in fp32, the reference's rounding.
F7 = float(np.float32(_g7 * np.float32(1.0 / (1.0 + np.exp(-np.float64(np.float32(SWIGLU_ALPHA) * _g7))))))


@dataclass(frozen=True)
class DenseDims:
    """One dense MLP: hidden H -> 2 x I -> H. CW = output columns per down-projection PSUM tile."""

    H: int = 3072
    I: int = 8192
    CW: int = 512

    @property
    def KT(self) -> int:
        return self.H // P

    @property
    def JT(self) -> int:
        return self.I // P

    @property
    def CT(self) -> int:
        return self.H // self.CW


# --------------------------------------------------------------------------------------------- packing


def _perm(x, axes):
    return x.permute(*axes) if hasattr(x, "permute") else x.transpose(axes)


def _contig(x):
    return x.contiguous() if hasattr(x, "contiguous") else np.ascontiguousarray(x)


def pack_dense_up(w_gate_t, w_up_t):
    """[H, I] gate and up (K-major, i.e. the checkpoint weight transposed) -> [JT, 128, KT, 256] (numpy or
    torch, dtype kept)."""
    H, I = w_gate_t.shape
    kt, jt = H // P, I // P
    g = _perm(w_gate_t.reshape(kt, P, jt, P), (2, 1, 0, 3))  # [j, p, k, c]
    u = _perm(w_up_t.reshape(kt, P, jt, P), (2, 1, 0, 3))
    if hasattr(g, "permute"):
        import torch
        return torch.cat([g, u], dim=-1).contiguous()
    return np.ascontiguousarray(np.concatenate([g, u], axis=-1))


def pack_dense_down(w_down_t, cw: int = 512):
    """[I, H] down (K-major) -> [CT, 128, JT, CW] (numpy or torch, dtype kept)."""
    I, H = w_down_t.shape
    jt, ct = I // P, H // cw
    return _contig(_perm(w_down_t.reshape(jt, P, ct, cw), (2, 1, 0, 3)))


def pack_dense_layer(up_gate, down, cw: int = 512):
    """One dense layer's 3 modality slots from the checkpoint layout: up_gate [3, 2I, H] (rows interleaved gate,
    up, gate, ...), down [3, H, I] -> (wug [3, JT, 128, KT, 256], wd [3, CT, 128, JT, CW]); torch in, torch out
    (numpy likewise)."""
    ug, dn = [], []
    for m in range(up_gate.shape[0]):
        ug.append(pack_dense_up(up_gate[m, 0::2, :].T, up_gate[m, 1::2, :].T))
        dn.append(pack_dense_down(down[m].T, cw))
    if hasattr(up_gate, "permute"):
        import torch
        return torch.stack(ug), torch.stack(dn)
    return np.stack(ug), np.stack(dn)


def pack_dense_mlp(cfg, ck, layers: list[int]) -> dict:
    """giga packer entry (replaces the K-major dmlp tensors of giga_contract 6; same signature as
    ``pack.pack_dense_mlp``): slots 3 d + m of the dense ``layers`` (checkpoint ids, in dense order d).
    dmlp_wug [3 n_dense, JT, 128, KT, 256] bf16, dmlp_wd [3 n_dense, CT, 128, JT, CW] bf16 (module docstring)."""
    import torch
    H, F = cfg.H, cfg.ffn_dense
    cw = min(512, H)
    wug, wd = [], []
    for l in layers:
        ug = ck.get(f"block.layers.{l}.mlp.up_gate_proj.weight").view(3, 2 * F, H)
        dn = ck.get(f"block.layers.{l}.mlp.down_proj.weight").view(3, H, F)
        a, b = pack_dense_layer(ug.to(torch.bfloat16), dn.to(torch.bfloat16), cw)
        wug.append(a)
        wd.append(b)
    return {"dmlp_wug": torch.cat(wug), "dmlp_wd": torch.cat(wd)}


# ------------------------------------------------------------------------------------------ primitives


def _imin(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return min(a, b)
    return nisa.scalar_alu(a, b, op=nl.minimum)


def _imax(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return max(a, b)
    return nisa.scalar_alu(a, b, op=nl.maximum)


def _slots(B: int) -> list[tuple[int, int]]:
    """(t, width) of the 128-row tile slots of a block of B rows (the last one may be narrower)."""
    return [(t, min(P, B - P * t)) for t in range((B + P - 1) // P)]


def _slot_rows(n, t: int, w: int, last=None):
    """(tt, m): tile slot t (width w) of a block with n valid rows holds the block's rows [128 tt, 128 tt + m).
    Static n (= B): tt = t, m = w. Runtime n (B % 128 == 0): slots past the last tile repeat the last tile
    (identical values, so its rows are written twice), ``last`` = ceil(n / 128) - 1."""
    if isinstance(n, int):
        return t, w
    tt = t if t == 0 else _imin(last, t)
    return tt, _imin(n - P * tt, P)


def _hbm_rows(t, r0, m, c0: int, ncol: int):
    """HBM ``t[r0:r0 + m, c0:c0 + ncol]`` (t [rows, W]); r0, m ints or runtime scalars."""
    if isinstance(r0, int) and isinstance(m, int):
        return t[r0:r0 + m, c0:c0 + ncol]
    W = t.shape[1]
    if isinstance(r0, int):
        return t.ap(pattern=[[W, m], [1, ncol]], offset=r0 * W + c0)
    return t.ap(pattern=[[W, m], [1, ncol]], offset=c0, scalar_offset=r0, indirect_dim=0)


def _sb_rows(t, m):
    """SBUF ``t[0:m, :]`` (t [p, F]); m an int or a runtime scalar."""
    if isinstance(m, int):
        return t[0:m, :]
    F = int(np.prod(t.shape[1:]))
    return t.ap(pattern=[[F, m], [1, F]], offset=0)


def swiglu7_evict(pg, pu, dst, B: int, act: str = "gelu", round_gu: bool = True):
    """dst [128, B] bf16 = SwiGLU7(gate = pg, up = pu) from fp32 PSUM [128, B]. ``round_gu``: the GEMM outputs are
    rounded to bf16 first (the model's rounding: its up_gate_proj output is a bf16 tensor)."""
    if round_gu:
        gb = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        ub = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gb, src=pg)
        nisa.tensor_copy(dst=ub, src=pu)
        pg, pu = gb, ub
    fg = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf)
    if act == "gelu":
        nisa.activation(dst=fg, op=nl.gelu_apprx_sigmoid, data=pg)
    else:  # sigmoid on ACT, the product on DVE
        s = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=s, op=nl.sigmoid, data=pg, scale=SWIGLU_ALPHA)
        nisa.tensor_tensor(dst=fg, data1=pg, data2=s, op=nl.multiply)
    u1 = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=u1, op=nl.copy, data=pu, bias=1.0)
    nisa.tensor_scalar(dst=u1, data=u1, op0=nl.maximum, operand0=-6.0, op1=nl.minimum, operand1=8.0)
    nisa.scalar_tensor_tensor(dst=dst, data=fg, op0=nl.minimum, operand0=F7, op1=nl.multiply, operand1=u1)


def load_rows_T(src, r0, n, xT, kt: int, B: int):
    """xT [128, kt, B] = src[r0:r0 + B, :]^T (bf16; columns past the block's n valid rows hold zeros or repeats).
    Static n must equal B. Runtime n (1 <= n <= B, B % 128 == 0): each row tile is zero-filled before its runtime
    row count is read into it, so every on-chip tensor is fully written in every iteration (a tensor read past a
    runtime-size write is a loop-carried dependency to neuronx-cc, NCC_IGCA108, unless allocated outside every
    enclosing loop, which a sub-kernel inside the giga layer loop cannot do)."""
    H = src.shape[1]
    assert isinstance(n, int) and n == B or B % P == 0, (n, B)
    last = None if isinstance(n, int) else (n + (P - 1)) // P - 1
    for t, w in _slots(B):
        tt, m = _slot_rows(n, t, w, last)
        if isinstance(n, int):
            xr = nl.ndarray((w, kt * P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=src[r0 + P * t:r0 + P * t + w, :])
        else:
            xr = nl.ndarray((P, kt * P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=xr, value=0.0)
            nisa.dma_copy(dst=_sb_rows(xr, m), src=_hbm_rows(src, r0 + P * tt, m, 0, H))
        for k0 in range(0, kt, 4):
            g = min(4, kt - k0)
            pt = nl.ndarray((P, g, w), dtype=nl.bfloat16, buffer=nl.psum)
            for kk in range(g):
                nisa.nc_transpose(dst=pt[:, kk, :], data=xr[0:w, P * (k0 + kk):P * (k0 + kk + 1)])
            nisa.tensor_copy(dst=xT[:, k0:k0 + g, P * t:P * t + w], src=pt)


def _slot_tile(w, slot, inner: tuple[int, ...], index: int, pattern, extra: int = 0):
    """View of ``w[slot, index]`` (``w`` [slots, N, *inner] in HBM) plus ``extra`` elements, read with
    ``pattern``; ``slot`` is an int or a runtime scalar (then a dynamic offset on dim 0)."""
    tile_elems = int(np.prod(inner))
    per_slot = w.shape[1] * tile_elems
    if isinstance(slot, int):
        return w.ap(pattern=pattern, offset=slot * per_slot + index * tile_elems + extra)
    return w.ap(pattern=pattern, offset=index * tile_elems + extra, scalar_offset=slot, indirect_dim=0)


def dense_up(xT, wug, slot, hT, d: DenseDims, B: int, act: str = "gelu", round_gu: bool = True):
    """hT[:, j, :] = SwiGLU7(x @ [gate | up] of hidden tile j) for every j (bf16); xT [128, KT, B]."""
    kt = d.KT
    for j in range(d.JT):
        w = nl.ndarray((P, kt, 2 * P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=_slot_tile(wug, slot, (P, kt, 2 * P), j,
                                            [[kt * 2 * P, P], [2 * P, kt], [1, 2 * P]]))
        pg = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum)
        pu = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum)
        for k in range(kt):
            nisa.nc_matmul(dst=pg, stationary=w[:, k, 0:P], moving=xT[:, k, :], accumulate=(k > 0))
        for k in range(kt):
            nisa.nc_matmul(dst=pu, stationary=w[:, k, P:2 * P], moving=xT[:, k, :], accumulate=(k > 0))
        swiglu7_evict(pg, pu, hT[:, j, :], B, act, round_gu)


def dense_down(hT, wd, slot, yo, r0, n, d: DenseDims, B: int, group: int = 8):
    """yo[r0:r0 + n, :] = bf16(h @ W_down), h^T = hT [128, JT, B] (r0, n ints or runtime; see load_rows_T)."""
    jt, cw, H = d.JT, d.CW, d.H
    nq = cw // P
    group = min(group, jt)
    slots = _slots(B)
    yr = [nl.ndarray((w, H), dtype=nl.bfloat16, buffer=nl.sbuf) for _, w in slots]  # the block's rows
    for c in range(d.CT):
        accs = [nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum) for _ in range(nq)]
        for g0 in range(0, jt, group):
            wt = nl.ndarray((P, group, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=_slot_tile(wd, slot, (P, jt, cw), c,
                                                 [[jt * cw, P], [cw, group], [1, cw]], extra=g0 * cw))
            for kk in range(group):
                k = g0 + kk
                for q in range(nq):
                    nisa.nc_matmul(dst=accs[q], stationary=wt[:, kk, P * q:P * (q + 1)], moving=hT[:, k, :],
                                   accumulate=(k > 0))
        yT = nl.ndarray((P, nq, B), dtype=nl.bfloat16, buffer=nl.sbuf)  # y^T of columns [cw c, cw c + cw)
        for q in range(nq):
            nisa.tensor_copy(dst=yT[:, q, :], src=accs[q])
        for t, w in slots:
            pt = nl.ndarray((w, nq, P), dtype=nl.bfloat16, buffer=nl.psum)
            for q in range(nq):
                nisa.nc_transpose(dst=pt[:, q, :], data=yT[:, q, P * t:P * t + w])
            nisa.tensor_copy(dst=yr[t][:, cw * c:cw * (c + 1)], src=pt)
    last = None if isinstance(n, int) else (n + (P - 1)) // P - 1
    for t, w in slots:
        tt, m = _slot_rows(n, t, w, last)
        nisa.dma_copy(dst=_hbm_rows(yo, r0 + P * tt, m, 0, H), src=_sb_rows(yr[t], m))


def dense_mlp_rows(xn, yo, wug, wd, slot, r0, n, d: DenseDims, B: int, act: str = "gelu", round_gu: bool = True):
    """One row block: rows [r0, r0 + n) of yo from xn with one weight slot (int or runtime scalar). The GEMMs
    always run on B columns (static shapes; runtime-size compute instructions cost ~40% on trn2); only the DMAs
    see n. Static n must equal B; runtime n: 1 <= n <= B, B % 128 == 0."""
    xT = nl.ndarray((P, d.KT, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    load_rows_T(xn, r0, n, xT, d.KT, B)
    hT = nl.ndarray((P, d.JT, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    dense_up(xT, wug, slot, hT, d, B, act, round_gu)
    dense_down(hT, wd, slot, yo, r0, n, d, B)


def split_rows(lo, hi, pid: int, npg: int, blk: int, fn):
    """Run ``fn(r0, n)`` over this program's share of rows [lo, hi) (runtime bounds) in blocks of <= blk rows.
    Shares: [lo, lo + half) and [hi - half, hi), half = ceil(len / 2); trip counts and block sizes depend on the
    length only (the same on both programs); every block has >= 1 row."""
    ln = hi - lo
    if npg == 1:
        half, start = ln, lo
    else:
        half = (ln + 1) // 2
        start = lo if pid == 0 else hi - half
    nb = (half + (blk - 1)) // blk
    size = (half + nb - 1) // _imax(nb, 1)

    def body(i):
        off = i * size
        fn(start + off, _imin(size, half - off))

    nl.fori_loop(0, nb, body)


def program_blocks(rows: int, n_prog: int, pid: int, block: int, balanced: bool = True) -> list[tuple[int, int]]:
    """Static (r0, n) blocks of program ``pid``'s contiguous share of ``rows``: as even as possible (weights-
    stationary GEMMs), or ``balanced=False``: full blocks then the rest (activation-stationary GEMMs, whose
    cost counts 128-row tiles)."""
    share = rows // n_prog
    base = pid * share
    nb = (share + block - 1) // block
    size = (share + nb - 1) // nb if balanced else block
    out, r = [], 0
    while r < share:
        n = min(size, share - r)
        out.append((base + r, n))
        r += n
    return out


# -------------------------------------------------------------------------------------------- the block


def dense_mlp_block(cfg, xn, yo, w_ug, w_d, mlp_slot, seg, ws=None, *, blocks: tuple[int, int, int] = (512, 256, 256),
                    act: str = "gelu", round_gu: bool = True, fast: bool = True):
    """The dense MLP block (giga_contract 3-5): yo[r] = down_m(SwiGLU7(xn[r] @ [gate_m | up_m])) with m the
    modality of row r (seg), yo = 0 on pad rows.

    cfg: S, H, ffn_dense (Magi2GigaCfg). w_ug / w_d: ``pack_dense`` stacks. mlp_slot: (v, a, t) slots, ints or
    runtime scalars. seg [1, 4] int32 HBM (video_end, audio_end, text_end, kv). ``fast``: a rank whose rows are
    all video (video_end == S) runs static blocks of S / 2 / ceil(S / 1024) rows. Otherwise each modality's
    rows run in fori loops of blocks of ``blocks[m]`` columns (multiples of 128). No HBM workspace. Callable
    inside fori_loop / if_else bodies."""
    S = cfg.S
    d = DenseDims(H=cfg.H, I=cfg.ffn_dense, CW=min(512, cfg.H))
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    sg = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sg, src=seg)
    ve, ae, te = (nisa.scalar_load(sg[0:1, i:i + 1]) for i in range(3))
    zero = nl.ndarray((P, d.H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)

    def rows(m):
        return lambda r0, n: dense_mlp_rows(xn, yo, w_ug, w_d, mlp_slot[m], r0, n, d, blocks[m], act, round_gu)

    def general():
        for m, (lo, hi) in enumerate(((0, ve), (ve, ae), (ae, te))):
            split_rows(lo, hi, pid, npg, blocks[m], rows(m))
        split_rows(te, S, pid, npg, P, lambda r0, n: nisa.dma_copy(dst=_hbm_rows(yo, r0, n, 0, d.H),
                                                                   src=_sb_rows(zero, n)))

    def static_video():
        for r0, n in program_blocks(S, npg, pid, 512):
            dense_mlp_rows(xn, yo, w_ug, w_d, mlp_slot[0], r0, n, d, n, act, round_gu)

    if fast:
        nl.if_else(ve >= S, static_video, general)
    else:
        general()


# ------------------------------------------------------------------ MoE layers: split / shared + msse / merge


WsSpec = namedtuple("WsSpec", "name shape dtype buffer")


@dataclass(frozen=True)
class MoEDenseDims:
    """The MoE layer's dense GEMMs: split / merge H x H, shared and modality experts H -> 2 x DS -> H."""

    H: int = 3072
    heads: int = 12
    DS: int = 1280
    CW: int = 512

    @property
    def KT(self) -> int:
        return self.H // P

    @property
    def HT(self) -> int:
        return self.DS // P

    @property
    def CT(self) -> int:
        return self.H // self.CW

    @property
    def DH(self) -> int:
        return self.H // self.heads


def moe_dense_dims(cfg) -> MoEDenseDims:
    H = cfg.H
    return MoEDenseDims(H=H, heads=getattr(cfg, "heads", 12), DS=getattr(cfg, "ffn_shared", 1280),
                        CW=512 if H % 512 == 0 else 256)


def moe_dense_workspace(cfg, lnc: int = 2) -> list:
    """HBM workspace of shared_msse -> merge_out: ``mlp_ysm`` [S, H] fp32 rows = shared(xn) + msse_m(xn)."""
    return [WsSpec("mlp_ysm", (cfg.S, cfg.H), nl.float32, nl.shared_hbm)]


def pack_split(split, heads: int):
    """split_linear.weight [H out, H in] -> [heads, 128, KT, DH]: [h, p, k, c] = W[DH h + c, 128 k + p]."""
    H = split.shape[0]
    return _contig(_perm(split.T.reshape(H // P, P, heads, H // heads), (2, 1, 0, 3)))


def pack_moe_dense_layer(split, merge, shared_fc1, shared_fc2, msse_fc1, msse_fc2, heads: int = 12,
                         cw: int = 512) -> dict:
    """One MoE layer's dense weights from the checkpoint layouts (torch or numpy, dtype kept): split / merge
    [H, H] (out, in); shared_fc1 [2 DS, H] rows interleaved (gate, up, ...), shared_fc2 [H, DS]; msse_fc1
    [3, 2 DS, H], msse_fc2 [3, H, DS]. Tile-major (module docstring of the MoE section)."""
    def fc1(w):
        return pack_dense_up(w[0::2].T, w[1::2].T)

    def stack(xs):
        if hasattr(xs[0], "permute"):
            import torch
            return torch.stack(xs)
        return np.stack(xs)

    return {"moe_wsplit": pack_split(split, heads),
            "moe_wmerge": pack_dense_down(merge.T, cw),
            "moe_sh_w1": fc1(shared_fc1),
            "moe_sh_w2": pack_dense_down(shared_fc2.T, cw),
            "moe_msh_w1": stack([fc1(msse_fc1[m]) for m in range(3)]),
            "moe_msh_w2": stack([pack_dense_down(msse_fc2[m].T, cw) for m in range(3)])}


def pack_moe_dense(cfg, ck, layers: list[int]) -> dict:
    """giga packer entry: the MoE layers' dense tensors (moe_wsplit, moe_wmerge, moe_sh_w1/w2, moe_msh_w1/w2),
    stacked over the MoE ``layers`` (checkpoint ids, kernel MoE order), bf16, tile-major."""
    import torch
    H = cfg.H
    md = moe_dense_dims(cfg)
    per = []
    for l in layers:
        p = f"block.layers.{l}.mlp."
        g = lambda n: ck.get(p + n).to(torch.bfloat16)  # noqa: E731
        per.append(pack_moe_dense_layer(
            g("split_linear.weight"), g("merge_linear.weight"), g("shared_expert_fc1.weight"),
            g("shared_expert_fc2.weight"), g("modality_specific_shared_expert_fc1.weight").view(3, -1, H),
            g("modality_specific_shared_expert_fc2.weight").view(3, H, -1), md.heads, md.CW))
    return {name: torch.stack([d[name] for d in per]) for name in per[0]}


def split_head_T(xT, B: int, w_split, mi, h: int, xsT):
    """xsT [128, DH / 128, B] bf16 = (x @ split^T)[:, DH h:DH (h + 1)]^T for the B rows held in xT [128, KT, B]
    (``load_rows_T``). w_split [n_moe, heads, 128, KT, DH] (pack_split); mi (moe index) int or runtime scalar;
    h static. Weights-stationary, one fp32 PSUM chain per 128 output columns, bf16 output as the reference."""
    kt, dh = xT.shape[1], w_split.shape[-1]
    w = nl.ndarray((P, kt, dh), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=_slot_tile(w_split, mi, (P, kt, dh), h, [[kt * dh, P], [dh, kt], [1, dh]]))
    for q in range(dh // P):
        ps = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum)
        for k in range(kt):
            nisa.nc_matmul(dst=ps, stationary=w[:, k, P * q:P * (q + 1)], moving=xT[:, k, :], accumulate=(k > 0))
        nisa.tensor_copy(dst=xsT[:, q, :], src=ps)


def _fc1_swiglu(xT, w1, slot, hT, j0: int, ht: int, kt: int, B: int, act: str, round_gu: bool):
    """hT[:, j0 + j, :] = SwiGLU7(x @ [gate | up] tile j) for j < ht (w1 [slots, ht, 128, kt, 256])."""
    for j in range(ht):
        w = nl.ndarray((P, kt, 2 * P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=w, src=_slot_tile(w1, slot, (P, kt, 2 * P), j, [[kt * 2 * P, P], [2 * P, kt], [1, 2 * P]]))
        pg = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum)
        pu = nl.ndarray((P, B), dtype=nl.float32, buffer=nl.psum)
        for k in range(kt):
            nisa.nc_matmul(dst=pg, stationary=w[:, k, 0:P], moving=xT[:, k, :], accumulate=(k > 0))
        for k in range(kt):
            nisa.nc_matmul(dst=pu, stationary=w[:, k, P:2 * P], moving=xT[:, k, :], accumulate=(k > 0))
        swiglu7_evict(pg, pu, hT[:, j0 + j, :], B, act, round_gu)


def _rows_gemm(aT, srcs, c: int, cw: int, B: int, evict, tgroup: int = 2):
    """Activation-stationary GEMM of the block's rows, output columns [cw c, cw c + cw): for each 128-row slot t,
    PSUM [w_t, cw] fp32 = sum over srcs of aT[:, k, rows of t]^T @ W[k-tile, cw c:cw c + cw] (one fp32 chain over
    all srcs), then ``evict(t, psum)``. srcs: [(w [slots, CT, 128, KT, cw] HBM, slot, k0 in aT, nk)]. The weights of
    the chunk are loaded once; the slots run in chains of ``tgroup`` (2 PSUM banks each, so one chain's eviction
    overlaps the next chain's matmuls: short K chains otherwise stall on the evictions)."""
    slots = _slots(B)
    wts = []
    for wsrc, slot, a0, nk in srcs:
        kt_w = wsrc.shape[3]
        wt = nl.ndarray((P, nk, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt, src=_slot_tile(wsrc, slot, (P, kt_w, cw), c, [[kt_w * cw, P], [cw, nk], [1, cw]]))
        wts.append((wt, a0, nk))
    for g0 in range(0, len(slots), tgroup):
        grp = slots[g0:g0 + tgroup]
        accs = [nl.ndarray((w, cw), dtype=nl.float32, buffer=nl.psum) for _, w in grp]
        i = 0
        for wt, a0, nk in wts:
            for k in range(nk):
                for (t, w), acc in zip(grp, accs):
                    nisa.nc_matmul(dst=acc, stationary=aT[:, a0 + k, P * t:P * t + w], moving=wt[:, k, :],
                                   accumulate=(i > 0))
                i += 1
        for (t, _), acc in zip(grp, accs):
            evict(t, acc)


def shared_msse_rows(xn, ysm, w, mi, m: int, r0, n, md: MoEDenseDims, B: int, act: str = "gelu",
                     round_gu: bool = True):
    """ysm rows [r0, r0 + n) (fp32) = shared(xn) + msse_m(xn) for one block of modality m (static)."""
    kt, ht, cw = md.KT, md.HT, md.CW
    xT = nl.ndarray((P, kt, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    load_rows_T(xn, r0, n, xT, kt, B)
    hT = nl.ndarray((P, 2 * ht, B), dtype=nl.bfloat16, buffer=nl.sbuf)  # [shared | modality] hidden, transposed
    msh_w1 = w["moe_msh_w1"]
    msh_w1 = msh_w1.reshape((msh_w1.shape[0] * 3, *msh_w1.shape[2:]))
    msh_w2 = w["moe_msh_w2"]
    msh_w2 = msh_w2.reshape((msh_w2.shape[0] * 3, *msh_w2.shape[2:]))
    ms = mi * 3 + m
    _fc1_swiglu(xT, w["moe_sh_w1"], mi, hT, 0, ht, kt, B, act, round_gu)
    _fc1_swiglu(xT, msh_w1, ms, hT, ht, ht, kt, B, act, round_gu)
    last = None if isinstance(n, int) else (n + (P - 1)) // P - 1
    widths = dict(_slots(B))
    for c in range(md.CT):
        def evict(t, acc, c=c):
            tt, mm = _slot_rows(n, t, widths[t], last)
            y = nl.ndarray((widths[t], cw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=y, src=acc)
            nisa.dma_copy(dst=_hbm_rows(ysm, r0 + P * tt, mm, cw * c, cw), src=_sb_rows(y, mm))

        _rows_gemm(hT, [(w["moe_sh_w2"], mi, 0, ht), (msh_w2, ms, ht, ht)], c, cw, B, evict)


def merge_rows(routed, ysm, w, mi, yo, r0, n, md: MoEDenseDims, B: int):
    """yo rows [r0, r0 + n) = bf16(routed @ merge^T + ysm) (one fp32 sum, one cast)."""
    kt, cw = md.KT, md.CW
    rT = nl.ndarray((P, kt, B), dtype=nl.bfloat16, buffer=nl.sbuf)
    load_rows_T(routed, r0, n, rT, kt, B)
    last = None if isinstance(n, int) else (n + (P - 1)) // P - 1
    widths = dict(_slots(B))
    for c in range(md.CT):
        yss = {}  # ysm of chunk c, issued before the chunk's matmuls
        for t, wd in _slots(B):
            tt, mm = _slot_rows(n, t, wd, last)
            ys = nl.ndarray((wd, cw), dtype=nl.float32, buffer=nl.sbuf)
            if not isinstance(mm, int):
                nisa.memset(dst=ys, value=0.0)  # fully written each iteration (NCC_IGCA108)
            nisa.dma_copy(dst=_sb_rows(ys, mm), src=_hbm_rows(ysm, r0 + P * tt, mm, cw * c, cw))
            yss[t] = ys

        def evict(t, acc, c=c, yss=yss):
            tt, mm = _slot_rows(n, t, widths[t], last)
            y = nl.ndarray((widths[t], cw), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=y, data1=acc, data2=yss[t], op=nl.add)
            nisa.dma_copy(dst=_hbm_rows(yo, r0 + P * tt, mm, cw * c, cw), src=_sb_rows(y, mm))

        _rows_gemm(rT, [(w["moe_wmerge"], mi, 0, kt)], c, cw, B, evict)


def _seg_scalars(seg):
    sg = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sg, src=seg)
    return tuple(nisa.scalar_load(sg[0:1, i:i + 1]) for i in range(3))


def shared_msse(cfg, xn, seg, mi, w, ws, *, blocks: tuple[int, int, int] = (512, 256, 256), act: str = "gelu",
                round_gu: bool = True, fast: bool = True, static_balanced: bool = False):
    """ws["mlp_ysm"] rows [0, text_end) (fp32) = shared_expert(xn) + modality_shared_expert_m(xn), m = the row's
    modality (seg); pad rows untouched. Rounding as the model: fc1 outputs bf16, SwiGLU7 in fp32 -> bf16 hidden,
    one fp32 chain over both fc2s. No collectives (overlaps the dispatch all-to-all). mi: moe index (int or
    runtime). Row blocks as dense_mlp_block (all-video rank: static blocks; else per-modality fori loops)."""
    S = cfg.S
    md = moe_dense_dims(cfg)
    ysm = ws["mlp_ysm"]
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    ve, ae, te = _seg_scalars(seg)

    def general():
        for m, (lo, hi) in enumerate(((0, ve), (ve, ae), (ae, te))):
            split_rows(lo, hi, pid, npg, blocks[m],
                       lambda r0, n, m=m: shared_msse_rows(xn, ysm, w, mi, m, r0, n, md, blocks[m], act, round_gu))

    def static_video():
        for r0, n in program_blocks(S, npg, pid, 512, balanced=static_balanced):
            shared_msse_rows(xn, ysm, w, mi, 0, r0, n, md, n, act, round_gu)

    if fast:
        nl.if_else(ve >= S, static_video, general)
    else:
        general()


def merge_out(cfg, routed, seg, mi, w, ws, yo, *, block: int = 512, fast: bool = True, static_balanced: bool = False):
    """yo rows [0, text_end) = bf16(routed @ merge_linear^T + ws["mlp_ysm"]) (one fp32 sum, one cast); pad rows 0.
    routed [S, H] bf16 rows (the routed experts' output; pad rows not read). mi: moe index (int or runtime)."""
    S = cfg.S
    md = moe_dense_dims(cfg)
    ysm = ws["mlp_ysm"]
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    _, _, te = _seg_scalars(seg)
    zero = nl.ndarray((P, md.H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)

    def general():
        split_rows(0, te, pid, npg, block, lambda r0, n: merge_rows(routed, ysm, w, mi, yo, r0, n, md, block))
        split_rows(te, S, pid, npg, P, lambda r0, n: nisa.dma_copy(dst=_hbm_rows(yo, r0, n, 0, md.H),
                                                                   src=_sb_rows(zero, n)))

    def static_all():
        for r0, n in program_blocks(S, npg, pid, 512, balanced=static_balanced):
            merge_rows(routed, ysm, w, mi, yo, r0, n, md, n)

    if fast:
        nl.if_else(te >= S, static_all, general)
    else:
        general()


# ------------------------------------------------------------------------------------- test entries


@dataclass(frozen=True)
class _Cfg:
    S: int
    H: int
    ffn_dense: int


@nki.jit
def dense_mlp_entry(xn, wug, wd, seg, slot_tab=None, slots=(0, 1, 2), I: int = 8192, blocks=(512, 256, 256),
                    act: str = "gelu", round_gu: bool = True, fast: bool = True, reps: int = 1):
    """Standalone test / benchmark entry of ``dense_mlp_block``: xn [S, H] bf16, wug [slots, JT, 128, KT, 256],
    wd [slots, CT, 128, JT, CW], seg [1, 4] int32 -> yo [S, H] bf16. Slots: Python ints ``slots`` or, with
    ``slot_tab`` [1, 3] int32, runtime scalars read from it."""
    S, H = xn.shape
    yo = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    if slot_tab is not None:
        st = nl.ndarray((1, 3), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=slot_tab)
        slots = tuple(nisa.scalar_load(st[0:1, i:i + 1]) for i in range(3))
    for _ in range(reps):
        dense_mlp_block(_Cfg(S, H, I), xn, yo, wug, wd, slots, seg, blocks=tuple(blocks), act=act,
                        round_gu=round_gu, fast=fast)
    return yo


@nki.jit
def dense_mlp_fast_entry(xn, wug, wd, slot: int = 0, H: int = 3072, I: int = 8192, block: int = 512,
                         act: str = "gelu", round_gu: bool = True, reps: int = 1):
    """Benchmark entry: one weight slot for every row, static blocks (the all-video path alone).
    Program p of the LNC2 pair computes rows [S p / 2, S (p + 1) / 2) in blocks of <= ``block`` rows."""
    d = DenseDims(H=H, I=I, CW=min(512, H))
    S = xn.shape[0]
    pid, n_prog = nl.program_id(0), nl.num_programs()
    yo = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for _ in range(reps):
        for r0, n in program_blocks(S, n_prog, pid, block):
            dense_mlp_rows(xn, yo, wug, wd, slot, r0, n, d, n, act, round_gu)
    return yo


@nki.jit
def moe_dense_entry(xn, routed, seg, moe_wsplit, moe_wmerge, moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2,
                    mi_tab=None, mi: int = 0, heads: int = 12, DS: int = 1280, fast: bool = True,
                    blocks=(512, 256, 256), reps: int = 1, parts: str = "split,shared,merge"):
    """Standalone test / benchmark entry of the MoE layers' dense pieces: returns (yo [S, H] bf16,
    xsT_all [H, S] bf16 = split_linear(xn)^T (heads in order), ysm [S, H] fp32). ``mi_tab`` [1, 1] int32: the
    moe index as a runtime scalar (else the int ``mi``)."""
    S, H = xn.shape
    cfg = _MoECfg(S, H, heads, DS)
    md = moe_dense_dims(cfg)
    yo = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    xs_out = nl.ndarray((H, S), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer) for s in moe_dense_workspace(cfg)}
    w = dict(moe_wsplit=moe_wsplit, moe_wmerge=moe_wmerge, moe_sh_w1=moe_sh_w1, moe_sh_w2=moe_sh_w2,
             moe_msh_w1=moe_msh_w1, moe_msh_w2=moe_msh_w2)
    if mi_tab is not None:
        t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=mi_tab)
        mi = nisa.scalar_load(t[0:1, 0:1])
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    for _ in range(reps):
        if "split" in parts:  # the MoE block's phase A loop, here: static blocks of the program's rows
            for r0, n in program_blocks(S, npg, pid, 512):
                xT = nl.ndarray((P, md.KT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
                load_rows_T(xn, r0, n, xT, md.KT, n)
                for h in range(md.heads):
                    xsT = nl.ndarray((P, md.DH // P, n), dtype=nl.bfloat16, buffer=nl.sbuf)
                    split_head_T(xT, n, moe_wsplit, mi, h, xsT)
                    for q in range(md.DH // P):
                        nisa.dma_copy(dst=xs_out[md.DH * h + P * q:md.DH * h + P * (q + 1), r0:r0 + n],
                                      src=xsT[:, q, :])
        if "shared" in parts:
            shared_msse(cfg, xn, seg, mi, w, ws, blocks=tuple(blocks), fast=fast)
            if npg > 1:
                nki.lnc.core_barrier(ws["mlp_ysm"], (0, 1))
        if "merge" in parts:
            merge_out(cfg, routed, seg, mi, w, ws, yo, block=blocks[0], fast=fast)
    return yo, xs_out, ws["mlp_ysm"]


@dataclass(frozen=True)
class _MoECfg:
    S: int
    H: int
    heads: int
    ffn_shared: int
