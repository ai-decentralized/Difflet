"""Compile + bench (core 32) the MoE-layer dense pieces at 540p with seg / mi baked into internal HBM.
argv: part (split | shared | merge | all) seg (video | r31) reps(comma) [bench]"""
import os
import json
import sys

import ml_dtypes
import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nkc_io import bench_neff, compile_neff  # noqa: E402
from build_dense2 import _const_i32  # noqa: E402

from difflet.backends.neuron.magi2.mlp import dense_kernels as dk  # noqa: E402

bf = ml_dtypes.bfloat16
S, H, NM = 3712, 3072, 2
SEGS = {"video": (S, S, S), "r31": (1664, 1914, 2343), "r15": (1664, 1914, 1922)}


@nki.jit
def bench_moe_dense(xn, routed, moe_wsplit, moe_wmerge, moe_sh_w1, moe_sh_w2, moe_msh_w1, moe_msh_w2,
                    seg_vals=(S, S, S), part="all", reps=1, bal=False):
    cfg = dk._MoECfg(S, H, 12, 1280)
    md = dk.moe_dense_dims(cfg)
    yo = nl.ndarray((S, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    xs_out = nl.ndarray((H, S), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    ws = {s.name: nl.ndarray(s.shape, dtype=s.dtype, buffer=s.buffer) for s in dk.moe_dense_workspace(cfg)}
    w = dict(moe_wsplit=moe_wsplit, moe_wmerge=moe_wmerge, moe_sh_w1=moe_sh_w1, moe_sh_w2=moe_sh_w2,
             moe_msh_w1=moe_msh_w1, moe_msh_w2=moe_msh_w2)
    seg = _const_i32((*seg_vals, 0))
    t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=_const_i32((1,)))
    mi = nisa.scalar_load(t[0:1, 0:1])
    npg = nl.num_programs(0)
    pid = nl.program_id(0) if npg > 1 else 0
    for _ in range(reps):
        if part in ("split", "all"):
            for r0, n in dk.program_blocks(S, npg, pid, 512):
                xT = nl.ndarray((128, md.KT, n), dtype=nl.bfloat16, buffer=nl.sbuf)
                dk.load_rows_T(xn, r0, n, xT, md.KT, n)
                for h in range(md.heads):
                    xsT = nl.ndarray((128, 2, n), dtype=nl.bfloat16, buffer=nl.sbuf)
                    dk.split_head_T(xT, n, moe_wsplit, mi, h, xsT)
                    for q in range(2):
                        nisa.dma_copy(dst=xs_out[256 * h + 128 * q:256 * h + 128 * (q + 1), r0:r0 + n], src=xsT[:, q, :])
        if part in ("shared", "all"):
            dk.shared_msse(cfg, xn, seg, mi, w, ws, static_balanced=bal)
        if part in ("merge", "all"):
            dk.merge_out(cfg, routed, seg, mi, w, ws, yo, static_balanced=bal)
    return yo, xs_out


if __name__ == "__main__":
    part, segn = sys.argv[1], sys.argv[2]
    reps = [int(r) for r in sys.argv[3].split(",")]
    md = dk.MoEDenseDims()
    z = lambda *s: np.zeros(s, bf)  # noqa: E731
    args = (z(S, H), z(S, H), z(NM, 12, 128, md.KT, 256), z(NM, md.CT, 128, md.KT, 512), z(NM, md.HT, 128, md.KT, 256),
            z(NM, md.CT, 128, md.HT, 512), z(NM, 3, md.HT, 128, md.KT, 256), z(NM, 3, md.CT, 128, md.HT, 512))
    res = {}
    for r in reps:
        c = compile_neff(bench_moe_dense, *args, out_dir=os.environ.get("MAGI2_WORK", "magi2_work") + f"/neff/m_{part}_{segn}_R{r}",
                         seg_vals=SEGS[segn], part=part, reps=r, bal=("bal" in sys.argv))
        res[r] = {k: c[k] for k in ("trace_s", "neff_s", "instr")}
        if "bench" in sys.argv and c["neff"]:
            res[r].update(bench_neff(c["neff"]))
        print(part, segn, r, json.dumps(res[r]), flush=True)
