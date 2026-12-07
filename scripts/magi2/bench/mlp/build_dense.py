"""Compile dense_mlp_fast_entry at 540p size (S=3712, H=3072, I=8192) for reps R; optionally bench on core."""
import os
import json
import sys

import ml_dtypes
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nkc_io import bench_neff, compile_neff  # noqa: E402

from difflet.backends.neuron.magi2.mlp import dense_kernels as dk  # noqa: E402

bf = ml_dtypes.bfloat16
tag = sys.argv[1]
reps = [int(r) for r in sys.argv[2].split(",")]
block = int(sys.argv[3]) if len(sys.argv) > 3 else 464
act = sys.argv[4] if len(sys.argv) > 4 else "gelu"
do_bench = "bench" in sys.argv
S, H, I = 3712, 3072, 8192
d = dk.DenseDims(H=H, I=I)
xn = np.zeros((S, H), bf)
wug = np.zeros((1, d.JT, 128, d.KT, 256), bf)
wd = np.zeros((1, d.CT, 128, d.JT, d.CW), bf)
for R in reps:
    out = os.environ.get("MAGI2_WORK", "magi2_work") + f"/neff/{tag}_R{R}"
    r = compile_neff(dk.dense_mlp_fast_entry, xn, wug, wd, slot=0, H=H, I=I, block=block, act=act, reps=R, out_dir=out)
    r.update(tag=tag, R=R, block=block, act=act)
    if do_bench and r["neff"]:
        r["bench"] = bench_neff(r["neff"])
    print(json.dumps(r), flush=True)
