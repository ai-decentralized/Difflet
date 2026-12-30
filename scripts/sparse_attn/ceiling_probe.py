#!/usr/bin/env python3
"""Speed ceiling of sparse attention for MiniMax-H3 on one logical core: the shipped key-bounded
const-max route (``DIFFLET_EXP_ATTN_CONSTMAX=1``, ``ops_impl/attention_const_max_kernel.py``) at
H3's TP4 x CP2 gather_kv per-rank shape, with physically shorter K/V.

Shape (1344x768, 124 frames): 14 heads x S_q 18,944 query rows x d 128; the dense call attends
S_k = 37,888 keys. Each arm keeps q and cuts k, v to ``fraction * 37,888`` keys (rounded to a
multiple of 128), with every key valid (bound_max = S_k), so the kernel loads and computes that
many K/V tiles per query block and nothing else changes. The key bound itself is a mask (a masked
key is still loaded), which is why the keys are cut and not bounded.

What it gives: a(f) = ms(1.0) / ms(f), the attention speedup of a block-sparse kernel that kept a
fraction f of the keys with no selection cost, contiguous K/V loads and no indirect DMA: an upper
bound. Timing only: no control flow in the kernel depends on the data, so q, k are unit-RMS
N(0, 1) rows (score sigma 1, passed as ``constmax_sigma``) and v ~ N(0, 1); the worker reports the
non-finite count of the first output as a sanity check, not an accuracy result.

Time (bounded_probe.py's method): per worker process, one first call (compile or cache hit), one
warm call, ``--calls`` calls and one sync; ``--runs`` processes per arm, the arm order reversed
on odd runs; median and (max - min) / median per arm.

usage: ceiling_probe.py --out FILE [--fractions 1.0,0.5,0.3,0.2] [--runs 3] [--calls 10] [--list]
env: NEURON_RT_VISIBLE_CORES=<one logical core>; pin CPUs with taskset around the command.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

D = 128
BH = 14          # 56 heads / TP4
SQ = 18944       # 37,888 packed rows / CP2
SK_FULL = 37888  # the gathered key length
SCALE = D ** -0.5
SIGMA = 1.0      # score sigma of unit-RMS q, k at scale 1/sqrt(d)


def key_length(fraction: float) -> int:
    """The arm's key length: fraction * 37,888 rounded to a multiple of 128, at least 128."""
    return max(128, round(fraction * SK_FULL / 128) * 128)


def require_idle_core() -> dict:
    cores = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    if not cores.isdigit():
        raise SystemExit(f"NEURON_RT_VISIBLE_CORES must name one logical core, got {cores!r}")
    device = int(cores) // 4
    done = subprocess.run(["fuser", f"/dev/neuron{device}"], capture_output=True)
    # This worker may already hold the device (the runtime opens it before the first tensor moves).
    others = sorted({int(p) for p in done.stdout.decode(errors="replace").split() if p.isdigit()} - {os.getpid()})
    if others:
        raise SystemExit(f"/dev/neuron{device} is held by other processes: {others}")
    return {"device": device, "core": int(cores), "at": datetime.datetime.now().isoformat(timespec="seconds")}


def worker(args) -> None:
    os.environ.setdefault("DIFFLET_COMPILE_CACHE", str(Path.home() / "sparse-ceiling/cache"))
    os.environ.setdefault("DIFFLET_NKI_TRACE_CACHE", "1")
    os.environ["DIFFLET_EXP_ATTN_CONSTMAX"] = "1"
    sys.path.insert(0, str(REPO))
    import torch

    from difflet.backends import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    get_backend("neuron").prepare_runtime(DiffletParallelConfig())
    from difflet.backends.neuron.compile import compile_region
    from difflet.backends.neuron.ops_impl import attention as attn

    assert attn._CONST_MAX_BOUNDED_OP is not None, "the key-bounded const-max op did not load"
    sk = int(args.sk)

    class Region(torch.nn.Module):
        def forward(self, q, k, v, lo, hi, sigma):
            return attn.attention(q, k, v, scale=SCALE, causal=False, bound_min=lo, bound_max=hi,
                                  tp_q=True, tp_k=True, tp_out=False, constmax_sigma=sigma)

    region = compile_region(Region(), backend="neuron")
    fuser = require_idle_core()
    gen = torch.Generator().manual_seed(0)

    def unit(rows: int) -> torch.Tensor:
        x = torch.randn(BH, rows, D, generator=gen)
        return (x / x.square().mean(-1, keepdim=True).sqrt()).bfloat16()

    q, k = unit(SQ), unit(sk)
    v = torch.randn(BH, sk, D, generator=gen).bfloat16()
    hi = torch.full((BH, SQ, 1), sk, dtype=torch.int32)
    dev = [t.to("neuron") for t in (q, k, v, torch.zeros_like(hi), hi, torch.full((128, 1), SIGMA))]

    t0 = time.perf_counter()
    out = region(*dev).cpu()
    first = time.perf_counter() - t0
    assert tuple(out.shape) == (BH, SQ, D), out.shape
    region(*dev)[0, 0, 0].item()  # warm
    t0 = time.perf_counter()
    for _ in range(args.calls):
        out_dev = region(*dev)
    out_dev[0, 0, 0].item()  # one sync
    ms = 1000 * (time.perf_counter() - t0) / args.calls
    args.worker.write_text(json.dumps({"sk": sk, "ms": ms, "first_call_s": first,
                                       "nonfinite": int((~out.isfinite()).sum()), "fuser": fuser}))


def checkout() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {"path": str(REPO), "head": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "difflet/backends/neuron/ops_impl/"))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--fractions", default="1.0,0.5,0.3,0.2")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--list", action="store_true", help="print the arms and exit")
    p.add_argument("--sk", type=int, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0

    fractions = [float(f) for f in args.fractions.split(",")]
    if 1.0 not in fractions:
        raise SystemExit("--fractions must include 1.0 (the dense arm every speedup is taken against)")
    arms = list(dict.fromkeys(key_length(f) for f in fractions))  # key lengths, dense first if listed first
    if args.list:
        for sk in arms:
            print(f"S_k {sk:>6}  {sk // 128:>3} key tiles  {sk / SK_FULL:.3f} of the keys")
        return 0
    if args.out is None:
        raise SystemExit("--out FILE is required")

    stem = args.out.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    runs: dict[int, list[dict]] = {sk: [] for sk in arms}
    for i in range(args.runs):
        for sk in (arms if i % 2 == 0 else arms[::-1]):
            run = Path(f"{stem}.sk{sk}.run{i}.json")
            with Path(f"{stem}.sk{sk}.run{i}.log").open("w") as f:
                subprocess.run([sys.executable, __file__, "--sk", str(sk), "--calls", str(args.calls),
                                "--worker", str(run)], stdout=f, stderr=subprocess.STDOUT, check=True)
            runs[sk].append(json.loads(run.read_text()))
            print(json.dumps(runs[sk][-1]), flush=True)

    rows = []
    for sk in arms:
        ms = [r["ms"] for r in runs[sk]]
        med = statistics.median(ms)
        rows.append({"sk": sk, "fraction": sk / SK_FULL, "runs_ms": ms, "median_ms": med,
                     "spread": (max(ms) - min(ms)) / med,
                     "nonfinite": max(r["nonfinite"] for r in runs[sk]),
                     "first_call_s": [r["first_call_s"] for r in runs[sk]]})
    dense = next(r["median_ms"] for r in rows if r["sk"] == SK_FULL)
    for r in rows:
        r["speedup"] = dense / r["median_ms"]       # a(f), measured
        r["ideal"] = SK_FULL / r["sk"]              # 1 / f: time proportional to the keys
    result = {"shape": {"heads": BH, "sq": SQ, "sk_full": SK_FULL, "d": D}, "calls": args.calls,
              "rows": rows, "cpus": sorted(os.sched_getaffinity(0)), "tree": checkout(),
              "fuser": {sk: [r["fuser"] for r in rs] for sk, rs in runs.items()}}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'S_k':>6} {'keys':>6} {'ms/call':>9} {'spread':>7} {'a':>6} {'1/f':>6}")
    for r in rows:
        print(f"{r['sk']:>6} {r['fraction']:>6.3f} {r['median_ms']:>9.2f} {r['spread']:>7.3f} "
              f"{r['speedup']:>6.2f} {r['ideal']:>6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
