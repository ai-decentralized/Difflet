"""MAGI-2 text pre-adapter rows on the device, once per request (NKI): the x0g input of the giga kernel.

The reference embeds a branch's text tokens with an fp32 Linear (``pre_adapter.text_embedder``, 5120 -> 4H) and
rounds the result once to bf16 (vllm-omni MAGI-2 preview, Apache-2.0). Here every rank of a CP group holds the same
branch embedding and computes one column slice c (its CP index) of those rows:

    x0p[i, :] = bf16(ctx[i] @ W^T[:, c Wc:(c + 1) Wc] + b[c Wc:(c + 1) Wc]),  i < n_text,  Wc = W / cp

with the fp32 weight split into bf16 hi + mid + lo (exact to fp32 rounding; ctx is bf16, so three PE products in
fp32 PSUM reproduce the fp32 Linear up to accumulation order) and the bias added in fp32. The slices are
all-gathered over the CP group into x0g [cp * T, Wc]: slice s, row i at x0g[s * T + i]. The giga kernel's embed
gathers a text row's slices with its txt_idx (giga_cfg.rank_tables); rows i >= n_text are never read.

Inputs: ctx [T, 5120] bf16 (T = cfg.text_max, rows >= n_text zero), tinfo [1, 4] int32 (giga_cfg.text_info),
w_txt [P, 5120 / P, 3, Wc] bf16 (K-major hi / mid / lo of this rank's slice), b_txt [1, Wc] fp32.
"""
from __future__ import annotations

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import nki.lnc

from .giga_cfg import Magi2GigaCfg

P = 128


def text_cfg_registry():
    from .giga import CFGS
    return CFGS


@nki.jit
def magi2_text_rows(ctx, tinfo, w_txt, b_txt, cfg_name="540p"):
    cfg: Magi2GigaCfg = text_cfg_registry()[cfg_name]
    T, K, Wc, cp = cfg.text_max, cfg.text_ch, cfg.txt_cols, cfg.cp
    kc = K // P
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    Wp = Wc // npg                                   # this program's columns of the slice
    C = min(Wp, 512)                                 # one PSUM bank of fp32
    assert Wp * npg == Wc and Wp % C == 0 and T % P == 0

    x0p = nl.ndarray((T, Wc), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="txt_x0p")

    bias = nl.ndarray((P, Wp), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias, src=b_txt.ap(pattern=[[0, P], [1, Wp]], offset=pid * Wp))
    ti = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ti, src=tinfo)
    ntiles = nisa.scalar_load(ti[0:1, 1:2])

    def body(j):
        r0 = j * P
        x = nl.ndarray((P, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=ctx.ap(pattern=[[K, P], [1, K]], offset=0, scalar_offset=r0, indirect_dim=0))
        xT = nl.ndarray((P, kc, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        for g0 in range(0, kc, 8):
            gs = min(8, kc - g0)
            pt = nl.ndarray((P, gs, P), dtype=nl.bfloat16, buffer=nl.psum)
            for q in range(gs):
                nisa.nc_transpose(dst=pt[:, q, :], data=x[:, (g0 + q) * P:(g0 + q + 1) * P])
            nisa.tensor_copy(dst=xT[:, g0:g0 + gs, :], src=pt)
        for cc in range(Wp // C):
            col = pid * Wp + cc * C
            acc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.psum)
            for part in range(3):
                w = nl.ndarray((P, kc, C), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w, src=w_txt[:, :, part, col:col + C])
                for k in range(kc):
                    nisa.nc_matmul(dst=acc, stationary=xT[:, k, :], moving=w[:, k, :],
                                   accumulate=(part > 0 or k > 0))
            o = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=o, data1=acc, data2=bias[:, cc * C:(cc + 1) * C], op=nl.add)
            nisa.dma_copy(dst=x0p.ap(pattern=[[Wc, P], [1, C]], offset=col, scalar_offset=r0, indirect_dim=0),
                          src=o)

    nl.fori_loop(0, ntiles, body, unroll=False)
    if cp == 1:
        return x0p
    # gather into a work buffer, then copy to the output (neuronx-cc rejects a collective writing an output)
    gath = nl.ndarray((cp * T, Wc), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="txt_gath")
    x0g = nl.ndarray((cp * T, Wc), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="txt_x0g")
    if npg > 1:
        nki.lnc.core_barrier(x0p, (0, 1))
    ncc.all_gather(srcs=[x0p], dsts=[gath], replica_group=ncc.ReplicaGroup(cfg.cp_groups()), collective_dim=0)
    if npg > 1:
        nki.lnc.core_barrier(gath, (0, 1))
    for t in range(pid, cp * T // P, npg):
        tb = nl.ndarray((P, Wc), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=tb, src=gath[t * P:(t + 1) * P, :])
        nisa.dma_copy(dst=x0g[t * P:(t + 1) * P, :], src=tb)
    return x0g
