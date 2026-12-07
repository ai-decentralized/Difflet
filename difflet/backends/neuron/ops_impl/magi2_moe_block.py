"""MAGI-2 MoE MLP block (layers 2-37) as an inline NKI sub-kernel of the giga kernel (giga_contract v1.2).

v0: exact and slow, the integration version. Our own code; no reference giga kernel was used.

y = merge_linear(routed) + shared_expert(xn) + modality_shared_expert(xn), on one rank's S rows, EP over the
ep_group (32 ranks; rank r owns flat experts [L r, L r + L), L = 96, flat id = head * 256 + expert).

Phases (both LNC2 programs run every phase; "own rows" = the program's row tiles, "own srcs" = s = p mod 2):
  A  sender, own rows: xs = bf16(xn @ Wsplit); routing weights w (fp32 router, bf16 dense [rows, 3072], 0 for
     unselected experts and pad rows); xs head slices -> xs_send (rank r gets the 2 heads of its window
     hs(r), hs(r) + 1, hs(r) = (L r) // 256); w^T -> wt_send [3072, S] (rank r gets rows [L r, L r + L)).
  B  all_to_all of xs_send and wt_send (uniform chunks).
  C  owner: per group of 4 local experts (runtime loop) and source pair (static): the 8 (expert, source)
     row lists come from one GpSimd nonzero_with_count on the received w^T rows; program p takes the source
     2i + p, both programs loop max(blocks of the two sources) times (identical control flow, LNC2 rule).
     Per 128-row block: indices by PE transpose of the list, gather the x rows (indirect DMA) and the routing
     weights, expert FFN (fp32 PSUM, SwiGLU7 in fp32, bf16 hidden, routing weight in the eviction), DMA
     scatter-add (read-modify-write, unique rows per instruction) into acc [src, hsel, t, 256] fp32.
     The two programs touch disjoint sources, so their scatter-adds never meet.
  D  acc -> bf16 partials (cmb_send), all_to_all back to the senders.
  E  sender, own rows: routed = bf16(sum over owners of the partials, fp32); fc1 of the shared and of the 3
     modality experts (bf16 outputs, as the reference), SwiGLU7 in fp32 -> bf16, the modality hidden masked per
     row; y = bf16(routed Wmerge + h_sh Wsh2 + sum_m h_m Wms2_m) in one fp32 PSUM chain -> yo.

Rounding: as ``reference.moe_block_ep_sim`` except that the routing weight is the reference's bf16 value and the
fc1 outputs are rounded to bf16 first (both as the reference model). Pad rows (row_mod 3) are not routed and
get no modality expert; yo pad rows are finite (shared expert of a zero row).

Layout limits of v0 (asserted in pack_mlp): moe_place must be the contiguous default; S a multiple of 128.
"""
from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
import torch

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import nki.lnc

from ..magi2.mlp.expert_kernel import expert_ffn

P = 128
DH = 256              # d_head (router / expert input width)
G = 4                 # local experts per group in phase C (G x sources-per-step <= 8 GpSimd lists)
BIG = 1 << 24         # list padding: an out-of-range row index (skipped by the indirect DMAs)
EPS = 1e-12

WsSpec = namedtuple("WsSpec", "name shape dtype buffer")


@dataclass(frozen=True)
class MoEKCfg:
    """Static shapes of the block. Defaults: MAGI-2 preview, 540p, 32 ranks."""

    S: int = 3712
    H: int = 3072
    E: int = 256              # experts per head
    top_k: int = 6
    d_exp: int = 1280
    d_sh: int = 1280          # shared and modality-shared expert hidden size
    ranks: int = 32
    n_moe: int = 36
    route_scale: float = 4.9
    alpha: float = 1.702
    limit: float = 7.0
    act: str = "sigmoid"      # expert SwiGLU7 variant (expert_kernel): "sigmoid" (exact path) or "gelu"

    @property
    def heads(self) -> int:
        return self.H // DH

    @property
    def flat(self) -> int:
        return self.heads * self.E

    @property
    def L(self) -> int:
        return self.flat // self.ranks

    def hs(self, r: int) -> int:
        """First head of rank r's 2-head window (contiguous placement)."""
        return (self.L * r) // self.E

    @property
    def cc(self) -> int:
        """Output column chunk of the H-wide GEMMs (one PSUM bank)."""
        return 512 if self.H % 512 == 0 else 256

    def check(self):
        assert self.H % DH == 0 and self.S % P == 0 and self.flat % self.ranks == 0
        assert self.L % G == 0 and self.L <= self.E, (self.L, self.E)
        assert self.E & (self.E - 1) == 0 and self.E >= 8
        assert self.d_exp % P == 0 and self.d_sh % 256 == 0


def kcfg(cfg) -> MoEKCfg:
    """MoEKCfg from a MoEKCfg or the giga config (S, H, ranks, n_moe)."""
    if isinstance(cfg, MoEKCfg):
        return cfg
    return MoEKCfg(S=cfg.S, H=cfg.H, ranks=cfg.ranks, n_moe=getattr(cfg, "n_moe", 36))


# ------------------------------------------------------------------------------------------------ workspace


def moe_workspace(cfg, lnc: int = 2) -> list[WsSpec]:
    """HBM workspace (allocated once by the giga kernel). shared_hbm at LNC2, private_hbm at LNC1 (tests)."""
    k = kcfg(cfg)
    buf = nl.shared_hbm if lnc > 1 else nl.private_hbm
    rows = k.ranks * 2 * k.S
    return [
        WsSpec("moe_xs_send", (rows, DH), nl.bfloat16, buf),
        WsSpec("moe_xs_recv", (rows, DH), nl.bfloat16, buf),
        WsSpec("moe_wt_send", (k.ranks * k.L, k.S), nl.bfloat16, buf),
        WsSpec("moe_wt_recv", (k.ranks * k.L, k.S), nl.bfloat16, buf),
        WsSpec("moe_acc", (rows, DH), nl.float32, buf),
        WsSpec("moe_cmb_send", (rows, DH), nl.bfloat16, buf),
        WsSpec("moe_cmb_recv", (rows, DH), nl.bfloat16, buf),
    ]


def mlp_workspace(cfg, lnc: int = 2) -> list[WsSpec]:
    """The MLP lane's workspace (contract name). The dense MLP (io) needs none so far."""
    return moe_workspace(cfg, lnc)


def workspace_bytes(cfg) -> int:
    tot = 0
    for s in moe_workspace(cfg):
        tot += int(np.prod(s.shape)) * (4 if s.dtype == nl.float32 else 2)
    return tot


# ------------------------------------------------------------------------------------------------ packing


def _deint(fc1: torch.Tensor) -> torch.Tensor:
    """[2 d, H] interleaved rows (gate_0, up_0, ...) -> [H, gate d | up d] (K-major)."""
    return torch.cat([fc1[0::2], fc1[1::2]], 0).t().contiguous()


def pack_moe_shared_layer(w, k: MoEKCfg) -> dict[str, torch.Tensor]:
    """The rank-independent tensors of one MoE layer (reference.MoEWeights fields, checkpoint layouts)."""
    from ..magi2.mlp.router_kernel import pack_router

    return {
        "moe_wsplit": w.split.t().contiguous(),
        "moe_wmerge": w.merge.t().contiguous(),
        "moe_router": pack_router(w.gate, k.heads),
        "moe_bias": w.bias.float().contiguous(),
        "moe_sh_w1": _deint(w.shared_fc1),
        "moe_sh_w2": w.shared_fc2.t().contiguous(),
        "moe_msh_w1": torch.stack([_deint(w.msse_fc1[m]) for m in range(3)]),
        "moe_msh_w2": torch.stack([w.msse_fc2[m].t().contiguous() for m in range(3)]),
    }


def placement(k: MoEKCfg, rank: int) -> torch.Tensor:
    """Local slot -> flat expert id of ``rank`` (v0: contiguous [L rank, L rank + L))."""
    return torch.arange(k.L * rank, k.L * rank + k.L)


def pack_moe_layer(w, k: MoEKCfg, rank: int) -> dict[str, torch.Tensor]:
    """One MoE layer (reference.MoEWeights, checkpoint layouts) -> this rank's tensors (no layer axis)."""
    place = placement(k, rank)
    out = pack_moe_shared_layer(w, k)
    out.update({"moe_wg": w.w_gate[place].contiguous(), "moe_wu": w.w_up[place].contiguous(),
                "moe_wdn": w.w_down[place].contiguous(), "moe_place": place.to(torch.int32)})
    return out


def _layer_weights(ck, l: int, H: int):
    """reference.MoEWeights of checkpoint layer l without the routed experts (rank-independent part)."""
    from ..magi2.mlp.reference import MoEWeights

    p = f"block.layers.{l}.mlp."
    return MoEWeights(
        split=ck.get(p + "split_linear.weight"), gate=ck.get(p + "moe_mlp.gate").float(),
        bias=ck.get(p + "moe_mlp.router.expert_bias_ema").float(), w_gate=None, w_up=None, w_down=None,
        merge=ck.get(p + "merge_linear.weight"), shared_fc1=ck.get(p + "shared_expert_fc1.weight"),
        shared_fc2=ck.get(p + "shared_expert_fc2.weight"),
        msse_fc1=ck.get(p + "modality_specific_shared_expert_fc1.weight").view(3, -1, H),
        msse_fc2=ck.get(p + "modality_specific_shared_expert_fc2.weight").view(3, H, -1))


def pack_mlp_shared(cfg, ck, layers: list[int]) -> dict[str, torch.Tensor]:
    """Rank-independent MoE tensors (identical on every rank), stacked over the MoE ``layers`` (checkpoint ids in
    kernel MoE order): moe_wsplit, moe_wmerge, moe_router, moe_bias, moe_sh_w1/w2, moe_msh_w1/w2 (~4.9 GB)."""
    k = kcfg(cfg)
    per = [pack_moe_shared_layer(_layer_weights(ck, l, k.H), k) for l in layers]
    return {name: torch.stack([d[name] for d in per]) for name in per[0]}


def pack_mlp_experts(cfg, ck, layers: list[int], rank: int) -> dict[str, torch.Tensor]:
    """``rank``'s expert tensors (moe_wg, moe_wu, moe_wdn, moe_place; ~6.8 GB), stacked over ``layers``. Reads
    only the rank's expert rows if ``ck`` has ``get_slice`` (safetensors ``safe_open(...).get_slice``)."""
    k = kcfg(cfg)
    k.check()
    place = placement(k, rank)
    lo, hi = int(place[0]), int(place[-1]) + 1
    assert torch.equal(place, torch.arange(lo, hi))
    per = []
    for l in layers:
        p = f"block.layers.{l}.mlp."
        get = (lambda n: ck.get_slice(p + n)[lo:hi]) if hasattr(ck, "get_slice") else \
            (lambda n: ck.get(p + n)[lo:hi].contiguous())
        per.append({"moe_wg": get("moe_mlp.W_gate"), "moe_wu": get("moe_mlp.W_up"),
                    "moe_wdn": get("moe_mlp.W_down"), "moe_place": place.to(torch.int32)})
    return {name: torch.stack([d[name] for d in per]) for name in per[0]}


def pack_mlp(cfg, ck, layers: list[int], rank: int) -> dict[str, torch.Tensor]:
    """All MoE tensors of ``rank`` (contract section 6) = pack_mlp_shared + pack_mlp_experts."""
    out = pack_mlp_shared(cfg, ck, layers)
    out.update(pack_mlp_experts(cfg, ck, layers, rank))
    return out


MOE_WEIGHTS = ("moe_wsplit", "moe_wmerge", "moe_router", "moe_bias", "moe_wg", "moe_wu", "moe_wdn", "moe_sh_w1",
               "moe_sh_w2", "moe_msh_w1", "moe_msh_w2", "moe_place")


# ------------------------------------------------------------------------------------------------ helpers


def _tile(n, rest, dtype, buffer=nl.sbuf):
    """[n, *rest] carved from a full [128, *rest] buffer (a 64-row tail tile then starts at partition 0;
    neuronx-cc NCC_IBIR297 otherwise)."""
    t = nl.ndarray((P,) + tuple(rest), dtype=dtype, buffer=buffer)
    return t if n == P else t[0:n]


def _dyn(t, idx, pattern, offset=0, unit=None):
    """HBM view of ``t``: static ``offset`` + ``idx`` (int or NkiScalar) leading-dim units (``unit`` elements;
    default: the stride of dim 0)."""
    if unit is None:
        unit = int(np.prod(t.shape[1:]))
    if isinstance(idx, int):
        return t.ap(pattern=pattern, offset=offset + idx * unit)
    return t.ap(pattern=pattern, offset=offset, scalar_offset=idx, indirect_dim=0)


def _bar(t, npg):
    if npg > 1:
        nki.lnc.core_barrier(t, (0, 1))


def _program_tiles(S, p, npg):
    per = S // npg
    lo = p * per
    return [(r, min(P, lo + per - r)) for r in range(lo, lo + per, P)]


def _transpose_rows(x, n, c0, nk, dst):
    """dst [128, nk, n] bf16 = (x[:n, c0 : c0 + 128 nk])^T in 128-column chunks (PE transposes, exact)."""
    for g0 in range(0, nk, 4):
        gs = min(4, nk - g0)
        pt = nl.ndarray((P, 4, P), dtype=nl.bfloat16, buffer=nl.psum)
        for q in range(gs):
            j = g0 + q
            nisa.nc_transpose(dst=pt[:, q, 0:n], data=x[:, c0 + j * P:c0 + (j + 1) * P])
        nisa.tensor_copy(dst=dst[:, g0:g0 + gs, :], src=pt[:, 0:gs, 0:n])


# ------------------------------------------------------------------------------------------------ phase A


def _route_head(k: MoEKCfg, xsT, g, bias_h, valid, n, out):
    """out [n, E] bf16 = routing weights of one head (0 for unselected experts and invalid rows).
    xsT [128, 2, n] bf16, g [128, 2, 3E] bf16 (hi|mid|lo of W^T), bias_h [n, E] fp32, valid [n, 1] fp32."""
    E = k.E
    ps = _tile(n, (E,), nl.float32, nl.psum)
    i = 0
    for kk in range(2):
        for part in range(3):
            nisa.nc_matmul(dst=ps, stationary=xsT[:, kk, 0:n], moving=g[:, kk, part * E:(part + 1) * E],
                           accumulate=(i > 0))
            i += 1
    s = _tile(n, (E,), nl.float32)
    nisa.activation(dst=s, op=nl.sigmoid, data=ps)
    sel = _tile(n, (E,), nl.float32)
    nisa.tensor_tensor(dst=sel, data1=s, data2=bias_h, op=nl.add)
    top8 = _tile(n, (8,), nl.float32)
    nisa.max8(dst=top8, src=sel)
    wsel = _tile(n, (E,), nl.float32)
    wsum = _tile(n, (1,), nl.float32)
    nisa.scalar_tensor_tensor(dst=wsel, data=sel, op0=nl.greater_equal, operand0=top8[:, k.top_k - 1:k.top_k],
                              op1=nl.multiply, operand1=s, reduce_op=nl.add, reduce_res=wsum)
    nisa.tensor_scalar(dst=wsum, data=wsum, op0=nl.maximum, operand0=EPS)
    rsum = _tile(n, (1,), nl.float32)
    nisa.reciprocal(dst=rsum, data=wsum)
    nisa.tensor_tensor(dst=rsum, data1=rsum, data2=valid, op=nl.multiply)
    nisa.tensor_scalar(dst=out, data=wsel, op0=nl.multiply, operand0=rsum, op1=nl.multiply,
                       operand1=k.route_scale)


def _phase_a(k: MoEKCfg, tiles, xn, row_mod, w, ws, mi):
    H, S, E, R, heads, flat = k.H, k.S, k.E, k.ranks, k.heads, k.flat
    KH = H // P
    xs_send, wt_send = ws["moe_xs_send"], ws["moe_wt_send"]
    # router weights of all heads, the selection bias on every partition
    g_all = nl.ndarray((P, heads, 2, 3 * E), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=g_all, src=_dyn(w["moe_router"], mi, [[3 * E, P], [DH * 3 * E, heads], [P * 3 * E, 2],
                                                            [1, 3 * E]]))
    bias_b = nl.ndarray((P, flat), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_b, src=_dyn(w["moe_bias"], mi, [[0, P], [1, flat]]))
    for (r0, n) in tiles:
        xt = _tile(n, (H,), nl.bfloat16)
        nisa.dma_copy(dst=xt, src=xn[r0:r0 + n, :])
        xT = nl.ndarray((P, KH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_rows(xt, n, 0, KH, xT[:, :, 0:n])
        rm = _tile(n, (1,), nl.int32)
        nisa.dma_copy(dst=rm, src=row_mod[r0:r0 + n, :])
        valid = _tile(n, (1,), nl.float32)
        nisa.tensor_scalar(dst=valid, data=rm, op0=nl.less, operand0=3)
        # split_linear
        xs = _tile(n, (H,), nl.bfloat16)
        CC = k.cc
        for c in range(H // CC):
            wb = nl.ndarray((P, KH, CC), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wb, src=_dyn(w["moe_wsplit"], mi, [[H, P], [P * H, KH], [1, CC]], offset=c * CC))
            acc = _tile(n, (CC,), nl.float32, nl.psum)
            for j in range(KH):
                nisa.nc_matmul(dst=acc, stationary=xT[:, j, 0:n], moving=wb[:, j, :], accumulate=(j > 0))
            nisa.tensor_copy(dst=xs[:, c * CC:(c + 1) * CC], src=acc)
        # head slices to the owners' windows
        for r in range(R):
            for hh in range(2):
                head = k.hs(r) + hh
                if head < heads:
                    row = (2 * r + hh) * S + r0
                    nisa.dma_copy(dst=xs_send[row:row + n, :], src=xs[:, head * DH:(head + 1) * DH])
        # router -> dense weights
        wd = _tile(n, (flat,), nl.bfloat16)
        for h in range(heads):
            xsT = nl.ndarray((P, 2, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            _transpose_rows(xs, n, h * DH, 2, xsT[:, :, 0:n])
            _route_head(k, xsT, g_all[:, h], bias_b[0:n, h * E:(h + 1) * E], valid, n,
                        wd[:, h * E:(h + 1) * E])
        # w^T blocks -> wt_send [flat, S]
        for b0 in range(0, flat, P):
            nb = min(P, flat - b0)
            pt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt[0:nb, 0:n], data=wd[:, b0:b0 + nb])
            wtb = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wtb[0:nb, 0:n], src=pt[0:nb, 0:n])
            nisa.dma_copy(dst=wt_send[b0:b0 + nb, r0:r0 + n], src=wtb[0:nb, 0:n])


# ------------------------------------------------------------------------------------------------ phase C


def _zero_acc(k: MoEKCfg, p, npg, acc):
    S = k.S
    z = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=z, value=0.0)
    for s in range(p, k.ranks, npg):
        for c in range(4 * S // 512):
            nisa.dma_copy(dst=acc.ap(pattern=[[4 * S, P], [1, 512]], offset=s * 2 * S * DH + c * 512), src=z)


def _phase_c(k: MoEKCfg, p, npg, w, ws, mi):
    S, L, R, E = k.S, k.L, k.ranks, k.E
    d_exp = k.d_exp
    NH = d_exp // P
    xs_recv, wt_recv, acc = ws["moe_xs_recv"], ws["moe_wt_recv"], ws["moe_acc"]
    wt_flat = wt_recv.reshape((R * L * S, 1))
    wg_v = w["moe_wg"].reshape((k.n_moe * L, DH, d_exp))
    wu_v = w["moe_wu"].reshape((k.n_moe * L, DH, d_exp))
    wdn_v = w["moe_wdn"].reshape((k.n_moe * L, d_exp, DH))
    base = mi * L

    # per local expert j: hsel_j * S and j * S (fp32, on every partition)
    place = nl.ndarray((P, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=place, src=_dyn(w["moe_place"], mi, [[0, P], [1, L]]))
    head_i = nl.ndarray((P, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=head_i, data=place, op0=nl.right_shift, operand0=int(np.log2(E)))
    head_f = nl.ndarray((P, L), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=head_f, src=head_i)
    tab = nl.ndarray((P, L, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=tab[:, :, 0], data=head_f, op0=nl.subtract, operand0=head_f[:, 0:1], op1=nl.multiply,
                       operand1=float(S))
    jS = nl.ndarray((P, L), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(jS, pattern=[[S, L]], offset=0)
    nisa.tensor_copy(dst=tab[:, :, 1], src=jS)

    # list buffers (rows other than the GpSimd ones stay 0: they pass through the PE transposes)
    m = nl.ndarray((P, S), dtype=nl.float32, buffer=nl.sbuf)
    d = nl.ndarray((P, S + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=d, value=0)
    xg = nl.ndarray((P, DH), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=xg, value=0.0)
    wv = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=wv, value=0.0)

    def group(g):
        wgu = nl.ndarray((P, G, 2, 2 * d_exp), dtype=nl.bfloat16, buffer=nl.sbuf)
        pat = [[d_exp, P], [DH * d_exp, G], [P * d_exp, 2], [1, d_exp]]
        nisa.dma_copy(dst=wgu[:, :, :, 0:d_exp], src=_dyn(wg_v, base + G * g, pat))
        nisa.dma_copy(dst=wgu[:, :, :, d_exp:2 * d_exp], src=_dyn(wu_v, base + G * g, pat))
        wd = nl.ndarray((P, G, NH, DH), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wd, src=_dyn(wdn_v, base + G * g, [[DH, P], [d_exp * DH, G], [P * DH, NH], [1, DH]]))
        offs = nl.ndarray((P, 2 * G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=offs, src=tab.ap(pattern=[[2 * L, P], [1, 2 * G]], offset=0, scalar_offset=g * G,
                                              indirect_dim=1))  # dim 1 = expert (stride 2)
        for i in range(R // npg):
            srcs = [npg * i + pp for pp in range(npg)]
            for q in range(G):
                for pp, s in enumerate(srcs):
                    slot = q * npg + pp
                    nisa.dma_compute(dst=m[16 * slot:16 * slot + 1, :],
                                     srcs=[wt_recv.ap(pattern=[[S, 1], [1, S]], offset=(s * L + q) * S,
                                                      scalar_offset=G * g, indirect_dim=0)],
                                     reduce_op=nl.add)
            nisa.nonzero_with_count(dst=d, src=m, index_offset=0, padding_val=BIG)
            s = srcs[p]
            for q in range(G):
                cnt = [nisa.scalar_load(d[16 * (q * npg + pp):16 * (q * npg + pp) + 1, S:S + 1])
                       for pp in range(npg)]
                cmax = cnt[0] if npg == 1 else cnt[0] + (cnt[1] - cnt[0]) * (cnt[1] > cnt[0])
                trips = (cmax + (P - 1)) // P
                col = 16 * (q * npg + p)

                def block(b, q=q, s=s, col=col):
                    dfb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=dfb, src=d.ap(pattern=[[S + 1, P], [1, P]], offset=0, scalar_offset=b * P,
                                                       indirect_dim=1))
                    pt = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=pt, data=dfb)
                    ix = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=ix, data=pt[:, col:col + 1], op0=nl.add, operand0=offs[:, 2 * q:2 * q + 1],
                                       op1=nl.add, operand1=float(2 * s * S))
                    iw = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=iw, data=pt[:, col:col + 1], op0=nl.add,
                                       operand0=offs[:, 2 * q + 1:2 * q + 2], op1=nl.add, operand1=float(s * L * S))
                    nisa.dma_copy(dst=xg, src=xs_recv.ap(pattern=[[DH, P], [1, DH]], offset=0, vector_offset=ix,
                                                         indirect_dim=0), oob_mode=nisa.oob_mode.skip)
                    nisa.dma_copy(dst=wv, src=wt_flat.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=iw,
                                                         indirect_dim=0), oob_mode=nisa.oob_mode.skip)
                    scl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=scl, src=wv)
                    xT = nl.ndarray((P, 2, P), dtype=nl.bfloat16, buffer=nl.sbuf)
                    _transpose_rows(xg, P, 0, 2, xT)
                    y = nl.ndarray((P, 1, DH), dtype=nl.float32, buffer=nl.sbuf)
                    expert_ffn(xT, wgu[:, q], wd[:, q], scl, y, 1, k.act)
                    view = acc.ap(pattern=[[DH, P], [1, DH]], offset=0, vector_offset=ix, indirect_dim=0)
                    nisa.dma_compute(dst=view, srcs=[view, y[:, 0, :]], reduce_op=nl.add,
                                     oob_mode=nisa.oob_mode.skip)

                nl.fori_loop(0, trips, block, unroll=False)

    nl.fori_loop(0, L // G, group, unroll=False)


# ------------------------------------------------------------------------------------------------ phase D / E


def _phase_d(k: MoEKCfg, p, npg, acc, cmb_send):
    S = k.S
    for s in range(p, k.ranks, npg):
        for c in range(4 * S // 512):
            pat = dict(pattern=[[4 * S, P], [1, 512]], offset=s * 2 * S * DH + c * 512)
            t = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=t, src=acc.ap(**pat))
            tb = nl.ndarray((P, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tb, src=t)
            nisa.dma_copy(dst=cmb_send.ap(**pat), src=tb)


def _swiglu_bf16_in(k: MoEKCfg, pg, pu, n, C, out):
    """out [n, C] bf16 = SwiGLU7(bf16(g), bf16(u)) with fp32 math (the reference rounds fc1's output to bf16)."""
    gb = _tile(n, (C,), nl.bfloat16)
    nisa.tensor_copy(dst=gb, src=pg)
    ub = _tile(n, (C,), nl.bfloat16)
    nisa.tensor_copy(dst=ub, src=pu)
    g = _tile(n, (C,), nl.float32)
    nisa.tensor_scalar(dst=g, data=gb, op0=nl.minimum, operand0=k.limit)
    s = _tile(n, (C,), nl.float32)
    nisa.activation(dst=s, op=nl.sigmoid, data=g, scale=k.alpha)
    u = _tile(n, (C,), nl.float32)
    nisa.tensor_scalar(dst=u, data=ub, op0=nl.maximum, operand0=-k.limit, op1=nl.minimum, operand1=k.limit)
    nisa.tensor_scalar(dst=u, data=u, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst=g, data1=g, data2=s, op=nl.multiply)
    nisa.tensor_tensor(dst=out, data1=g, data2=u, op=nl.multiply)


def _phase_e(k: MoEKCfg, tiles, xn, yo, row_mod, w, ws, mi):
    H, S, R, heads, ds = k.H, k.S, k.ranks, k.heads, k.d_sh
    KH, NS = H // P, ds // P
    C1 = 256
    cmb_recv = ws["moe_cmb_recv"]
    msh_w1 = w["moe_msh_w1"].reshape((k.n_moe * 3, H, 2 * ds))
    msh_w2 = w["moe_msh_w2"].reshape((k.n_moe * 3, ds, H))
    for (r0, n) in tiles:
        # routed = bf16(sum of the owners' bf16 partials, fp32)
        cr = _tile(n, (2 * R, DH), nl.bfloat16)
        nisa.dma_copy(dst=cr, src=cmb_recv.ap(pattern=[[DH, n], [S * DH, 2 * R], [1, DH]], offset=r0 * DH))
        racc = _tile(n, (H,), nl.float32)
        nisa.memset(dst=racc, value=0.0)
        for r in range(R):
            for hh in range(2):
                head = k.hs(r) + hh
                if head < heads:
                    sl = racc[:, head * DH:(head + 1) * DH]
                    nisa.tensor_tensor(dst=sl, data1=sl, data2=cr[:, 2 * r + hh, :], op=nl.add)
        routed = _tile(n, (H,), nl.bfloat16)
        nisa.tensor_copy(dst=routed, src=racc)
        rT = nl.ndarray((P, KH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_rows(routed, n, 0, KH, rT[:, :, 0:n])
        xt = _tile(n, (H,), nl.bfloat16)
        nisa.dma_copy(dst=xt, src=xn[r0:r0 + n, :])
        xT = nl.ndarray((P, KH, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_rows(xt, n, 0, KH, xT[:, :, 0:n])
        rm = _tile(n, (1,), nl.int32)
        nisa.dma_copy(dst=rm, src=row_mod[r0:r0 + n, :])
        masks = []
        for mod in range(3):
            mk = _tile(n, (1,), nl.float32)
            nisa.tensor_scalar(dst=mk, data=rm, op0=nl.equal, operand0=mod)
            masks.append(mk)
        # hidden of the shared expert (e = 0) and the modality experts (e = 1 + m), transposed
        hT = nl.ndarray((P, 4, NS, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        for e in range(4):
            if e == 0:
                w1, idx = w["moe_sh_w1"], mi
            else:
                w1, idx = msh_w1, mi * 3 + (e - 1)
            for c in range(ds // C1):
                ps = []
                for off in (0, ds):
                    wb = nl.ndarray((P, KH, C1), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=wb, src=_dyn(w1, idx, [[2 * ds, P], [P * 2 * ds, KH], [1, C1]],
                                                   offset=off + c * C1))
                    a = _tile(n, (C1,), nl.float32, nl.psum)
                    for j in range(KH):
                        nisa.nc_matmul(dst=a, stationary=xT[:, j, 0:n], moving=wb[:, j, :], accumulate=(j > 0))
                    ps.append(a)
                h = _tile(n, (C1,), nl.bfloat16)
                _swiglu_bf16_in(k, ps[0], ps[1], n, C1, h)
                if e > 0:
                    nisa.tensor_scalar(dst=h, data=h, op0=nl.multiply, operand0=masks[e - 1])
                _transpose_rows(h, n, 0, C1 // P, hT[:, e, c * (C1 // P):(c + 1) * (C1 // P), 0:n])
        # y = routed Wmerge + h_sh Wsh2 + sum_m h_m Wms2_m (one fp32 PSUM chain per 512 columns)
        CC = k.cc
        for c in range(H // CC):
            a = _tile(n, (CC,), nl.float32, nl.psum)
            wm = nl.ndarray((P, KH, CC), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=wm, src=_dyn(w["moe_wmerge"], mi, [[H, P], [P * H, KH], [1, CC]], offset=c * CC))
            for j in range(KH):
                nisa.nc_matmul(dst=a, stationary=rT[:, j, 0:n], moving=wm[:, j, :], accumulate=(j > 0))
            for e in range(4):
                if e == 0:
                    w2, idx = w["moe_sh_w2"], mi
                else:
                    w2, idx = msh_w2, mi * 3 + (e - 1)
                wb = nl.ndarray((P, NS, CC), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wb, src=_dyn(w2, idx, [[H, P], [P * H, NS], [1, CC]], offset=c * CC))
                for j in range(NS):
                    nisa.nc_matmul(dst=a, stationary=hT[:, e, j, 0:n], moving=wb[:, j, :], accumulate=True)
            out = _tile(n, (CC,), nl.bfloat16)
            nisa.tensor_copy(dst=out, src=a)
            nisa.dma_copy(dst=yo[r0:r0 + n, c * CC:(c + 1) * CC], src=out)


# ------------------------------------------------------------------------------------------------ the block


def _lref(lref, field, default=None):
    if isinstance(lref, dict):
        return lref.get(field, default)
    return getattr(lref, field, default)


def moe_block(cfg, xn, yo, seg, row_mod, lref, w, ws, ep_group):
    """Inline sub-kernel (giga_contract v1.2): yo [S, H] bf16 = the MoE MLP of xn [S, H] bf16 (layer lref.l).

    lref: LayerRef or dict with ``l`` (int or NkiScalar) and optionally ``moe_idx`` (default l - 2).
    w: dict of the stacked MoE weights (MOE_WEIGHTS). ws: dict of moe_workspace(cfg). ep_group: ReplicaGroup or
    the list of groups ([[0..31]]). seg is not needed (row_mod carries the same information per row)."""
    k = kcfg(cfg)
    k.check()
    if not isinstance(ep_group, ncc.ReplicaGroup):
        ep_group = ncc.ReplicaGroup([list(g) for g in ep_group])
    npg = nl.num_programs(0)
    p = nl.program_id(0) if npg > 1 else 0
    mi = _lref(lref, "moe_idx")
    if mi is None:
        mi = _lref(lref, "l") - 2
    tiles = _program_tiles(k.S, p, npg)

    _phase_a(k, tiles, xn, row_mod, w, ws, mi)
    _bar(ws["moe_xs_send"], npg)
    _bar(ws["moe_wt_send"], npg)
    ncc.all_to_all(srcs=[ws["moe_xs_send"]], dsts=[ws["moe_xs_recv"]], replica_group=ep_group, collective_dim=0)
    ncc.all_to_all(srcs=[ws["moe_wt_send"]], dsts=[ws["moe_wt_recv"]], replica_group=ep_group, collective_dim=0)
    _zero_acc(k, p, npg, ws["moe_acc"])
    _phase_c(k, p, npg, w, ws, mi)
    _phase_d(k, p, npg, ws["moe_acc"], ws["moe_cmb_send"])
    _bar(ws["moe_cmb_send"], npg)
    ncc.all_to_all(srcs=[ws["moe_cmb_send"]], dsts=[ws["moe_cmb_recv"]], replica_group=ep_group,
                   collective_dim=0)
    _phase_e(k, tiles, xn, yo, row_mod, w, ws, mi)


# ------------------------------------------------------------------------------------------------ test entry


def make_test_kernel(k: MoEKCfg, dynamic_lref: bool = False, layer: int = 2, debug: bool = False):
    """Standalone @nki.jit entry: (xn, seg, row_mod, <MOE_WEIGHTS>, lref_tab [1, 4] int32 = (l, moe_idx, 0, 0))
    -> yo. With dynamic_lref the layer is read at runtime (NkiScalar, as in the giga layer loop)."""
    group = [list(range(k.ranks))]

    @nki.jit
    def moe_block_test(xn, seg, row_mod, moe_wsplit, moe_wmerge, moe_router, moe_bias, moe_wg, moe_wu, moe_wdn,
                       moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_place, lref_tab):
        yo = nl.ndarray((k.S, k.H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="yo")
        ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
              for s in moe_workspace(k, lnc=nl.num_programs(0))}
        w = dict(moe_wsplit=moe_wsplit, moe_wmerge=moe_wmerge, moe_router=moe_router, moe_bias=moe_bias,
                 moe_wg=moe_wg, moe_wu=moe_wu, moe_wdn=moe_wdn, moe_sh_w1=moe_sh_w1, moe_sh_w2=moe_sh_w2,
                 moe_msh_w1=moe_msh_w1, moe_msh_w2=moe_msh_w2, moe_place=moe_place)
        if dynamic_lref:
            tab = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=tab, src=lref_tab)
            lref = {"l": nisa.scalar_load(tab[0:1, 0:1]), "moe_idx": nisa.scalar_load(tab[0:1, 1:2])}
        else:
            lref = {"l": layer}
        moe_block(k, xn, yo, seg, row_mod, lref, w, ws, group)
        if debug:  # the workspace too (copied to outputs; private buffers cannot be returned)
            outs = [yo]
            for s in moe_workspace(k, lnc=nl.num_programs(0)):
                o = nl.ndarray(s.shape, dtype=s.dtype, buffer=nl.shared_hbm, name="dbg_" + s.name)
                rows = s.shape[0]
                for r0 in range(0, rows, P):
                    n = min(P, rows - r0)
                    t = nl.ndarray((P, s.shape[1]), dtype=s.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=t[0:n], src=ws[s.name][r0:r0 + n, :])
                    nisa.dma_copy(dst=o[r0:r0 + n, :], src=t[0:n])
                outs.append(o)
            return tuple(outs)
        return yo

    return moe_block_test
