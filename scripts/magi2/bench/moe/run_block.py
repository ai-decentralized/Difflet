"""Device run of moe_block v0 on 32 ranks: real layer weights, random N(0,1) xn with the 540p
row layout; correctness vs the torch emulation on chosen ranks; wall-clock time per execution.
Usage: python run_block.py OUT [--layer 10] [--check 0,15,31] [--no-time]"""
import argparse
import json
import sys
import time
from pathlib import Path

import ml_dtypes
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

from difflet.backends.neuron.magi2.mlp import reference as ref  # noqa: E402
from difflet.backends.neuron.ops_impl import magi2_moe_block as mb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--layer", type=int, default=10)
ap.add_argument("--check", default="0,15,31")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--reuse", action="store_true", help="reuse neff + inputs in OUT")
a = ap.parse_args()
out = Path(a.out)
K = mb.MoEKCfg(n_moe=1)
R, S, H = K.ranks, K.S, K.H
bf = ml_dtypes.bfloat16


def bfnp(t):
    return t.contiguous().view(torch.int16).numpy().view(bf)


# 540p layout: cond branch (ranks 0-15) video 57344, audio 250, text 8; uncond (16-31) text 429
def row_mod_of(r):
    text = 8 if r < 16 else 429
    b = np.cumsum([57344, 250, text])
    g = (r % 16) * S + np.arange(S)
    m = np.full(S, 3, np.int32)
    m[g < b[2]] = 2
    m[g < b[1]] = 1
    m[g < b[0]] = 0
    return m


t0 = time.monotonic()
w = ref.load_moe_weights(a.layer)
print("weights loaded", round(time.monotonic() - t0, 1), "s", flush=True)
shared = {n: (bfnp(t[None]) if t.dtype == torch.bfloat16 else t[None].numpy())
          for n, t in mb.pack_moe_shared_layer(w, K).items()}
per_rank, xns, mods = [], [], []
for r in range(R):
    g = torch.Generator().manual_seed(1000 + r)
    mod = row_mod_of(r)
    x = torch.randn(S, H, generator=g).to(torch.bfloat16)
    x[torch.from_numpy(mod == 3)] = 0
    xns.append(x)
    mods.append(mod)
    d = dict(shared)
    pl = mb.placement(K, r)
    d.update({"moe_wg": bfnp(w.w_gate[pl][None]), "moe_wu": bfnp(w.w_up[pl][None]),
              "moe_wdn": bfnp(w.w_down[pl][None]), "moe_place": pl.to(torch.int32)[None].numpy()})
    d.update({"xn": bfnp(x), "seg": np.zeros((1, 4), np.int32), "row_mod": mod.reshape(S, 1),
              "lref_tab": np.array([[a.layer, 0, 0, 0]], np.int32)})
    per_rank.append(d)
for n in ("seg", "lref_tab"):
    for d in per_rank[1:]:
        d[n] = per_rank[0][n]

if a.reuse and (out / "neff" / "neff.json").exists():
    meta = json.load(open(out / "neff" / "neff.json"))
else:
    kern = mb.make_test_kernel(K, dynamic_lref=True)
    meta = harness.compile_neff(kern, {n: per_rank[0][n] for n in ["xn", "seg", "row_mod"] + list(mb.MOE_WEIGHTS)
                                       + ["lref_tab"]}, out / "neff")
    print("compiled", meta["trace_s"], meta["ncc_s"], flush=True)
ifmaps = harness.write_inputs(per_rank, meta["inputs"], out / "in")
print("inputs written", round(time.monotonic() - t0, 1), "s", flush=True)
res = harness.capture(meta["neff"], ifmaps, out / "run", num_exec=2)
print("capture rc", res["rc"], "wall", res["wall_s"], flush=True)
if res["rc"]:
    print(res["tail"])
    sys.exit(1)
summary = {"layer": a.layer, "capture_wall_s": res["wall_s"]}
dims = ref.MoEDims()
for r in [int(x) for x in a.check.split(",") if x]:
    y = torch.from_numpy(harness.load_output(out / "run", meta, r, 2).astype(np.float32))
    t1 = time.monotonic()
    e = ref.moe_block_kernel_emul(xns[r], torch.from_numpy(mods[r]), w, dims).float()
    te = int((mods[r] < 3).sum())
    d = (y - e).abs()
    summary[f"rank{r}"] = dict(finite=bool(torch.isfinite(y).all()), max_err=float(d[:te].max()),
                               mean_err=float(d[:te].mean()), scale=float(e[:te].abs().max()),
                               rel_l2=float((y[:te] - e[:te]).norm() / e[:te].norm()),
                               frac_gt_1ulp=float((d[:te] > e[:te].abs() * 2 ** -7 + 1e-6).float().mean()),
                               emul_s=round(time.monotonic() - t1, 1))
    print(r, summary[f"rank{r}"], flush=True)
if not a.no_time:
    summary["time"] = harness.time_exec(meta["neff"], ifmaps, out / "time")
    print("time", summary["time"], flush=True)
json.dump(summary, open(out / "summary.json", "w"), indent=1)
