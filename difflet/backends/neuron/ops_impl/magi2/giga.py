"""MAGI-2 giga kernel entry: one denoising step of the 40-layer DiT on one rank (one NKI trace, LNC2).

The rolled layer loop (``nl.fori_loop`` + ``nl.if_else`` on the runtime layer table), the glue, the barriers and
the buffers are the real design (giga_contract.md section 5); the attention block is magi2_attn_block, the MoE
layers' MLP magi2_moe_fast (EP over all ranks), the dense layers' MLP dense_kernels.dense_mlp_block.
"""
from __future__ import annotations

import os

import nki
import nki.isa as nisa
import nki.language as nl
import nki.lnc
from nki.compiler import Allocation, AllocationMode, CompileConfig

from . import giga_cfg as gc
from .giga_cfg import Magi2GigaCfg
from .glue import COEF_COLS, HEAD_COLS, P, boundary, dyn, embed
from ..magi2_attn_block import attn_block, attn_workspace
from ..magi2_moe_fast import FAST_WEIGHTS, fast_workspace, moe_fast_block
from ...magi2.mlp.dense_kernels import dense_mlp_block

CFGS: dict[str, Magi2GigaCfg] = {"540p": Magi2GigaCfg()}


def register_cfg(name: str, cfg: Magi2GigaCfg) -> None:
    CFGS[name] = cfg


def _layer_ref(cfg: Magi2GigaCfg, ltab, l):
    """LayerRef dict of layer ``l``: Python ints for a static l, NkiScalars read from ltab for a runtime l."""
    if isinstance(l, int):
        row = gc.layer_table(cfg)[l]
        vals = [int(x) for x in row]
    else:
        t = nl.ndarray((1, gc.LTAB_COLS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=dyn(ltab, l, [[gc.LTAB_COLS, 1], [1, gc.LTAB_COLS]]))
        vals = [nisa.scalar_load(t[0:1, i:i + 1]) for i in range(gc.LT_MLP_T + 1)]
        vals[gc.LT_L] = l
    return {"l": l, "is_moe": vals[gc.LT_IS_MOE], "moe_idx": vals[gc.LT_MOE_IDX],
            "attn_slot": tuple(vals[gc.LT_ATTN_V:gc.LT_ATTN_T + 1]),
            "mlp_slot": tuple(vals[gc.LT_MLP_V:gc.LT_MLP_T + 1])}


# NKI allocates SBUF and schedules (the flow the standalone builds use). Left to the backend's coloring allocator,
# which may not spill inside kernels, the fast MoE block's buffers do not fit (NCC_EGCA111).
# SBUF tiles in RING mode: a load into a new tile gets a fresh address and does not wait for the readers of an
# earlier tile (FAST reuses just-freed addresses: every weight-streaming GEMM ran ~2x slower, -0.16 s/step).
# PSUM / HBM stay FAST (RING OOMs PSUM in the attention block). RING can fragment SBUF: a kernel shape that does
# not fit falls back to FAST, then MAX_REUSE (the 1-layer gate kernel does). MAGI2_GIGA_SBUF=fast: the old mode.
_SBUF_MODE = {"fast": AllocationMode.FAST, "ring": AllocationMode.RING}[os.environ.get("MAGI2_GIGA_SBUF", "ring")]
GIGA_COMPILE = CompileConfig(allocation=Allocation.LINEAR, scheduling=True, experimental_allocation_mode=AllocationMode.FAST,
                             experimental_sbuf_allocation_mode=_SBUF_MODE, sbuf_allocation_fallback=True)


@nki.jit(compile_config=GIGA_COMPILE)
def magi2_giga_step(x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab,
                    emb_v, emb_vb, emb_a, emb_ab, mhc_phi, mhc_coef, attn_gain, mlp_gain, head_w,
                    attn_wqkv, attn_wg, attn_wo, attn_qgain, attn_kgain, attn_sink, attn_shift,
                    dmlp_wug, dmlp_wd, moe_wsplit, moe_router, moe_bias, rx_wgu, rx_wd, moe_wmerge,
                    moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_rinfo, cfg_name="540p", rolled=True,
                    debug_x=False, skip=""):
    """One DiT step on one rank: the attention block, the MoE block (EP over all ranks),
    the dense SwiGLU7 MLP block on the dense layers. Returns v [S, 64] fp32 (and the final residual X with
    debug_x). Without MoE layers (cfg.n_moe == 0) the moe_* inputs are unused. Profiling only: skip is a comma list
    of "attn", "mlp" (dense and MoE) and "moe" (MoE layers only); skipped blocks leave yo as it was."""
    cfg = CFGS[cfg_name]
    S, W, H, L = cfg.S, cfg.W, cfg.H, cfg.n_layers
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    tiles = cfg.program_tiles(pid, npg)

    X = nl.ndarray((S, W), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="giga_X")
    xn = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="giga_xn")
    yo = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="giga_yo")
    coef = nl.ndarray((S, COEF_COLS), dtype=nl.float32, buffer=nl.shared_hbm, name="giga_coef")
    gstage = nl.ndarray((4, H), dtype=nl.float32, buffer=nl.private_hbm, name="giga_gstage")
    v = nl.ndarray((S, HEAD_COLS), dtype=nl.float32, buffer=nl.shared_hbm, name="giga_v")
    attn_ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
               for s in attn_workspace(cfg, lnc=npg)}
    attn_w = dict(attn_wqkv=attn_wqkv, attn_wg=attn_wg, attn_wo=attn_wo, attn_qgain=attn_qgain,
                  attn_kgain=attn_kgain, attn_sink=attn_sink, attn_shift=attn_shift)
    cp_groups = cfg.cp_groups()
    moe_w = dict(zip(FAST_WEIGHTS, (moe_wsplit, moe_router, moe_bias, rx_wgu, rx_wd, moe_wmerge, moe_sh_w1,
                                    moe_sh_w2, moe_msh_w1, moe_msh_w2, moe_rinfo)))
    mlp_ws = ({s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer, name=s.name)
               for s in fast_workspace(cfg, lnc=npg)} if cfg.n_moe > 0 and not {"mlp", "moe"} & set(skip.split(","))
              else None)

    def bar(t):
        if npg > 1:
            nki.lnc.core_barrier(t, (0, 1))

    bkw = dict(X=X, yo=yo, coef=coef, xn=xn, v=v, row_mod=row_mod, tiles=tiles, gstage=gstage,
               mhc_phi=mhc_phi, mhc_coef=mhc_coef, head_w=head_w)    # GlueConsts per boundary: no SBUF held
                                                                     # across the attention / MLP blocks

    if skip:   # profiling builds: a skipped block leaves yo as it was, so start from zeros (deterministic runs)
        zt = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=zt, value=0.0)
        for r0, n in tiles:
            nisa.dma_copy(dst=yo[r0:r0 + n, :], src=zt[0:n, :])
        bar(yo)
    embed(cfg, X, x_tok, x0g, txt_idx, temb4, row_mod, emb_v, emb_vb, emb_a, emb_ab, tiles)
    boundary(cfg, leave=False, enter="attn", layer=0, gain=attn_gain, **bkw)

    def body(l):
        lref = _layer_ref(cfg, ltab, l)
        bar(xn)
        if "attn" not in skip:
            attn_block(cfg, xn, yo, rope, seg, row_mod, lref, attn_w, attn_ws, cp_groups)
        bar(yo)
        boundary(cfg, leave=True, enter="mlp", layer=l, gain=mlp_gain, **bkw)
        bar(xn)
        if "mlp" not in skip:
            def dense():
                dense_mlp_block(cfg, xn, yo, dmlp_wug, dmlp_wd, lref["mlp_slot"], seg)

            if cfg.n_moe > 0 and "moe" in skip:
                nl.if_else(lref["is_moe"], lambda: None, dense)
            elif cfg.n_moe > 0:
                nl.if_else(lref["is_moe"],
                           lambda: moe_fast_block(cfg, xn, yo, seg, row_mod, lref, moe_w, mlp_ws), dense)
            else:
                dense()
        bar(yo)
        nl.if_else(l < L - 1,
                   lambda: boundary(cfg, leave=True, enter="attn", layer=l + 1, gain=attn_gain, **bkw),
                   lambda: boundary(cfg, leave=True, enter="head", **bkw))

    if rolled:
        nl.fori_loop(0, L, body, unroll=False)
    else:
        for l in range(L):
            body(l)
    bar(v)
    if debug_x:
        bar(X)
        return v, X
    return v
