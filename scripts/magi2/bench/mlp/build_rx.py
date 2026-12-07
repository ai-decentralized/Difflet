"""Bench routed_experts on one LNC2 core, tables built on-chip (neuron-bench zero-fills inputs).
argv: tag reps [CG LAG GT] [bench] [sigma=<lognormal skew>] [seed=<n>]"""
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

from difflet.backends.neuron.magi2.mlp import routed_experts as rx  # noqa: E402

bf = ml_dtypes.bfloat16
P, D = 128, 256
NR = 2 * 32 * 3712
TOTAL_ROWS = 267_264  # contributions per rank per layer at 540p (S 3712 x 12 heads x top-6 / 1)


def expert_runs(seed=0, sigma=0.5, align=4):
    """tiles per local expert (multiples of align) for ~TOTAL_ROWS rows, lognormal expert-load skew."""
    r = np.random.default_rng(seed)
    w = r.lognormal(0.0, sigma, 96)
    rows = np.floor(w / w.sum() * TOTAL_ROWS).astype(int)
    return [int(-(-n // (P * align)) * align) for n in rows]


@nki.jit
def bench_rx(xg, wgu, wd, runs=(4,), T=2560, reps=1, CG=8, LAG=3, GT=4):
    TB = T // P
    te = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=te, value=0)
    a = 0
    for e, n in enumerate(runs):
        if n:
            nisa.memset(dst=te[0:1, a:a + n], value=e)
        a += n
    texp = nl.ndarray((1, T), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=texp, src=te)
    # tidx[(TB a + b) 128 + p] = 911 p + 37 (TB a + b) < NR (spread rows), partition a holds tiles TB a .. TB a + TB - 1
    assert 911 * (P - 1) + 37 * T < NR
    ti = nl.ndarray((P, TB, P), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=ti, pattern=[[37, TB], [911, P]], offset=0, channel_multiplier=37 * TB)
    tidx = nl.ndarray((1, T * P), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=tidx.ap(pattern=[[TB * P, P], [1, TB * P]], offset=0), src=ti)
    tn = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=tn, value=int(sum(runs)))
    ntile = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.private_hbm)
    nisa.dma_copy(dst=ntile, src=tn)
    ys = nl.ndarray((T * P, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    for _ in range(reps):
        rx.routed_experts(xg, tidx, texp, ntile, 0, wgu, wd, ys, GT=GT, CG=CG, LAG=LAG)
    return ys


if __name__ == "__main__":
    tag, reps = sys.argv[1], int(sys.argv[2])
    nums = [int(a) for a in sys.argv[3:] if a.isdigit()]
    CG, LAG, GT = (nums + [16, 0, 4][len(nums):])[:3]
    kw = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
    runs = expert_runs(int(kw.get("seed", 0)), float(kw.get("sigma", 0.5)), GT)
    T = -(-(sum(runs) + 16 * GT) // P) * P
    args = (np.zeros((NR + 1, D), bf), np.zeros((1, 96, P, 2, 2560), bf), np.zeros((1, 96, P, 10, D), bf))
    c = compile_neff(bench_rx, *args, out_dir=os.environ.get("MAGI2_WORK", "magi2_work") + f"/neff/rx_{tag}_R{reps}", runs=tuple(runs),
                     T=T, reps=reps, CG=CG, LAG=LAG, GT=GT)
    r = {k: c[k] for k in ("trace_s", "neff_s", "instr")}
    r.update(ntile=sum(runs), groups=sum(runs) // GT)
    if "bench" in sys.argv and c["neff"]:
        r.update(bench_neff(c["neff"]))
    print(tag, reps, json.dumps(r), flush=True)
