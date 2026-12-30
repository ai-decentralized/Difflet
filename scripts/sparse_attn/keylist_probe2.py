#!/usr/bin/env python3
"""Step 2 of the sparse attention kernel: the key-list const-max kernel (keylist_kernel.py) with
static sparse key lists, at MiniMax-H3's TP4 x CP2 gather_kv per-rank shape on one logical core
(14 heads x S_q 18,944 x S_k 37,888 x d 128). Every sparse arm keeps 59 of the 296 key tiles
(128 keys each, 19.9%) per query block of 512 rows; the arms differ only in where those tiles are.

Arms:
  dense      the shipped key-bounded const-max route (``ops_impl.attention.attention``), all keys
  contig     one range, key tiles 0..58, for every query block
  window     key tiles 0..4 (the text and audio rows) and 54 consecutive tiles around the query
             block's own position: at most two ranges per query block
  scattered  key tiles 0..4 and 54 tiles drawn at random per query block (seed 0): adjacent tiles
             merge into one range, about 45 ranges per query block

Accuracy: rel L2 (float64) against fp32 attention of the same bf16 inputs on the CPU, restricted
to each query block's listed keys, over every ``--ref-stride``-th query row; non-finite counts
over every row. Inputs as step 1: q, k unit-RMS N(0, 1) rows, v ~ N(0, 1), seed 0.
Time (bounded_probe.py's method): per worker process, one first call, one warm call, ``--calls``
calls and one sync; ``--runs`` processes per arm, the order alternated; median and
(max - min) / median per arm.

usage: keylist_probe2.py --out FILE [--arms dense,contig,window,scattered] [--runs 3] [--calls 10]
       keylist_probe2.py --list
env: NEURON_RT_VISIBLE_CORES=<one logical core>
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if "--worker" not in sys.argv:  # the parent scores on the CPU only
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch  # noqa: E402

D = 128
BH = 14          # 56 heads / TP4
SQ = 18944       # 37,888 packed rows / CP2
SK = 37888       # the gathered key length
QB = 512         # the kernel's query block on Trn2 (gemm_moving_fmax); the kernel asserts the count
NQ = SQ // QB    # 37 query blocks
T = SK // 128    # 296 key tiles
KEEP = 59        # key tiles kept per query block (19.9%)
PREFIX = 5       # key tiles 0..4: text and audio rows, always kept
SCALE = D ** -0.5
SIGMA = 1.0
ARMS = ("dense", "contig", "window", "scattered")


def tiles_to_runs(tiles: list[int]) -> tuple:
    """Sorted key tiles -> merged key ranges ((lo, hi), ...) in keys."""
    runs, start, prev = [], tiles[0], tiles[0]
    for t in tiles[1:]:
        if t != prev + 1:
            runs.append((start * 128, (prev + 1) * 128))
            start = t
        prev = t
    runs.append((start * 128, (prev + 1) * 128))
    return tuple(runs)


def pattern_tiles(name: str) -> list[list[int]]:
    """The kept key tiles of each query block, sorted."""
    rng = random.Random(0)
    out = []
    for b in range(NQ):
        if name == "contig":
            tiles = list(range(KEEP))
        elif name == "window":
            width = KEEP - PREFIX
            lo = min(max(4 * b + 2 - width // 2, PREFIX), T - width)  # centred on the block's own keys
            tiles = list(range(PREFIX)) + list(range(lo, lo + width))
        elif name == "scattered":
            tiles = list(range(PREFIX)) + rng.sample(range(PREFIX, T), KEEP - PREFIX)
        else:
            raise ValueError(name)
        assert len(set(tiles)) == KEEP
        out.append(sorted(tiles))
    return out


def pattern_runs(name: str) -> tuple:
    return tuple(tiles_to_runs(tiles) for tiles in pattern_tiles(name))


def make_inputs():
    gen = torch.Generator().manual_seed(0)

    def unit(rows: int) -> torch.Tensor:
        x = torch.randn(BH, rows, D, generator=gen)
        return (x / x.square().mean(-1, keepdim=True).sqrt()).bfloat16()

    q, k = unit(SQ), unit(SK)
    v = torch.randn(BH, SK, D, generator=gen).bfloat16()
    return q, k, v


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
    sys.path.insert(0, str(HERE))
    from difflet.backends import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    get_backend("neuron").prepare_runtime(DiffletParallelConfig())
    from difflet.backends.neuron.compile import compile_region
    from difflet.backends.neuron.ops_impl import attention as attn

    assert attn._CONST_MAX_BOUNDED_OP is not None, "the key-bounded const-max op did not load"

    if args.arm == "dense":
        class Region(torch.nn.Module):
            def forward(self, q, k, v, lo, hi, sigma):
                return attn.attention(q, k, v, scale=SCALE, causal=False, bound_min=lo, bound_max=hi,
                                      tp_q=True, tp_k=True, tp_out=False, constmax_sigma=sigma)
    else:
        import importlib

        keylist_attention_const_max = importlib.import_module(args.kernel).keylist_attention_const_max
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores
        from torch_neuronx.nki_hop import nki_op

        runs = pattern_runs(args.arm)

        @nki_op(f"difflet_neuron::{args.kernel}_{args.arm}", mutates_args={})
        def keylist_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                       softmax_max: torch.Tensor) -> torch.Tensor:
            lnc = int(get_logical_neuron_cores())
            return keylist_attention_const_max[lnc](q, k, v, softmax_max, softmax_scale=scale, runs=runs)

        class Region(torch.nn.Module):
            def forward(self, q, k, v, lo, hi, sigma):  # lo, hi unused: the key list is static
                softmax_max = sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))
                return keylist_op(q.contiguous(), k.contiguous(), v.contiguous(), SCALE, softmax_max.contiguous())

    region = compile_region(Region(), backend="neuron")
    fuser = require_idle_core()
    q, k, v = make_inputs()
    hi = torch.full((BH, SQ, 1), SK, dtype=torch.int32)
    dev = [t.to("neuron") for t in (q, k, v, torch.zeros_like(hi), hi, torch.full((128, 1), SIGMA))]

    t0 = time.perf_counter()
    out = region(*dev).cpu()
    first = time.perf_counter() - t0
    assert tuple(out.shape) == (BH, SQ, D), out.shape
    if args.save:
        torch.save(out, args.save)
    region(*dev)[0, 0, 0].item()  # warm
    t0 = time.perf_counter()
    for _ in range(args.calls):
        out_dev = region(*dev)
    out_dev[0, 0, 0].item()  # one sync
    ms = 1000 * (time.perf_counter() - t0) / args.calls
    args.worker.write_text(json.dumps({"arm": args.arm, "ms": ms, "first_call_s": first,
                                       "nonfinite": int((~out.isfinite()).sum()), "fuser": fuser}))


def reference_rel_l2(arm: str, out: torch.Tensor, q, k, v, stride: int) -> float:
    """rel L2 (float64) against fp32 attention restricted to each query block's listed keys,
    over query rows ::stride."""
    tiles = None if arm == "dense" else pattern_tiles(arm)
    num = den = 0.0
    for b in range(NQ):
        rows = torch.arange(b * QB, (b + 1) * QB, stride)
        if tiles is None:
            keys = torch.arange(SK)
        else:
            keys = (torch.tensor(tiles[b])[:, None] * 128 + torch.arange(128)[None, :]).reshape(-1)
        for h in range(BH):
            scores = q[h, rows].float() @ k[h, keys].float().T * SCALE
            ref = (torch.softmax(scores, -1) @ v[h, keys].float()).double()
            got = out[h, rows].double()
            num += float((got - ref).square().sum())
            den += float(ref.square().sum())
    return math.sqrt(num / den)


def checkout() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {"path": str(REPO), "head": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "difflet/backends/neuron/ops_impl/"))}


def ranges_per_block(arm: str) -> float:
    return 1.0 if arm == "dense" else statistics.mean(len(r) for r in pattern_runs(arm))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--ref-stride", type=int, default=64)
    p.add_argument("--list", action="store_true", help="print each arm's key list statistics and exit")
    p.add_argument("--kernel", default="keylist_kernel", help="the kernel module the sparse arms run")
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in ARMS for a in arms) or "dense" not in arms:
        raise SystemExit(f"--arms must be drawn from {ARMS} and include dense")
    if args.list:
        for arm in arms:
            if arm == "dense":
                print(f"{arm:>10}  {T} key tiles, 1 range per query block")
                continue
            runs = pattern_runs(arm)
            n = [len(r) for r in runs]
            print(f"{arm:>10}  {KEEP} key tiles ({KEEP / T:.3f}), ranges per query block: "
                  f"mean {statistics.mean(n):.1f}, min {min(n)}, max {max(n)}; query block 0: {runs[0][:4]}...")
        return 0
    if args.out is None:
        raise SystemExit("--out FILE is required")

    stem = args.out.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "TORCH_DEVICE_BACKEND_AUTOLOAD"}
    runs: dict[str, list[dict]] = {arm: [] for arm in arms}
    for i in range(args.runs):
        for arm in (arms if i % 2 == 0 else arms[::-1]):
            run = Path(f"{stem}.{arm}.run{i}.json")
            save = ["--save", f"{stem}.{arm}.pt"] if i == 0 else []
            with Path(f"{stem}.{arm}.run{i}.log").open("w") as f:
                subprocess.run([sys.executable, __file__, "--arm", arm, "--calls", str(args.calls),
                                "--kernel", args.kernel, "--worker", str(run), *save], stdout=f, stderr=subprocess.STDOUT,
                               check=True, env=env)
            runs[arm].append(json.loads(run.read_text()))
            print(json.dumps(runs[arm][-1]), flush=True)

    torch.set_num_threads(len(os.sched_getaffinity(0)))
    q, k, v = make_inputs()
    result = {"shape": {"heads": BH, "sq": SQ, "sk": SK, "d": D, "query_block": QB, "kept_tiles": KEEP},
              "calls": args.calls, "ref_stride": args.ref_stride, "tree": checkout(), "arms": {},
              "fuser": {arm: [r["fuser"] for r in rs] for arm, rs in runs.items()}}
    for arm in arms:
        ms = [r["ms"] for r in runs[arm]]
        med = statistics.median(ms)
        out = torch.load(f"{stem}.{arm}.pt").float()
        result["arms"][arm] = {"runs_ms": ms, "median_ms": med, "spread": (max(ms) - min(ms)) / med,
                               "ranges_per_block": ranges_per_block(arm),
                               "nonfinite": max(r["nonfinite"] for r in runs[arm]),
                               "first_call_s": [r["first_call_s"] for r in runs[arm]],
                               "vs_fp32_rel_l2": reference_rel_l2(arm, out, q, k, v, args.ref_stride)}
    dense = result["arms"]["dense"]["median_ms"]
    for r in result["arms"].values():
        r["speedup"] = dense / r["median_ms"]
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>10} {'ranges':>7} {'ms/call':>9} {'spread':>7} {'a':>6} {'vs fp32':>10} {'nonfinite':>10}")
    for arm in arms:
        r = result["arms"][arm]
        print(f"{arm:>10} {r['ranges_per_block']:>7.1f} {r['median_ms']:>9.2f} {r['spread']:>7.3f} "
              f"{r['speedup']:>6.2f} {r['vs_fp32_rel_l2']:>10.2e} {r['nonfinite']:>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
