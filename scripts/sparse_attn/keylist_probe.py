#!/usr/bin/env python3
"""Step 1 of the sparse attention kernel: the key-list const-max kernel (keylist_kernel.py) with
every key listed, against the shipped key-bounded const-max route, at MiniMax-H3's TP4 x CP2
gather_kv per-rank shape on one logical core (14 heads x S_q 18,944 x S_k 37,888 x d 128).

Arms: ``dense`` calls ``ops_impl.attention.attention`` as the H3 processor does (bound_max = S_k);
``keylist`` calls the key-list kernel with one range (0, S_k) for every query block and the same
shift, 0.88 sigma sqrt(2 ln S_k). Same inputs in both: q, k unit-RMS N(0, 1) rows (score sigma 1),
v ~ N(0, 1), seed 0.

Accuracy: rel L2 (float64) of keylist against dense over every row, and of each against fp32
attention of the same bf16 inputs on the CPU over every ``--ref-stride``-th query row; non-finite
counts over every row.
Time (bounded_probe.py's method): per worker process, one first call, one warm call, ``--calls``
calls and one sync; ``--runs`` processes per arm, the order alternated; median and
(max - min) / median per arm.

usage: keylist_probe.py --out FILE [--runs 3] [--calls 10] [--ref-stride 64]
env: NEURON_RT_VISIBLE_CORES=<one logical core>
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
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
SCALE = D ** -0.5
SIGMA = 1.0      # score sigma of unit-RMS q, k at scale 1/sqrt(d)
RUNS = (((0, SK),),)  # one entry, used for every query block: every key
ARMS = ("dense", "keylist")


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
        from keylist_kernel import keylist_attention_const_max
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores
        from torch_neuronx.nki_hop import nki_op

        @nki_op("difflet_neuron::keylist_const_max_all", mutates_args={})
        def keylist_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                       softmax_max: torch.Tensor) -> torch.Tensor:
            lnc = int(get_logical_neuron_cores())
            return keylist_attention_const_max[lnc](q, k, v, softmax_max, softmax_scale=scale, runs=RUNS)

        class Region(torch.nn.Module):
            def forward(self, q, k, v, lo, hi, sigma):  # lo, hi unused: every key is listed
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


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return ((a - b).square().sum() / b.square().sum()).sqrt().item()


def reference(q, k, v, stride: int) -> torch.Tensor:
    """fp32 attention of the bf16 inputs over query rows ::stride, [BH, S_q / stride, d]."""
    out = []
    for h in range(BH):
        scores = q[h, ::stride].float() @ k[h].float().T * SCALE
        out.append(torch.softmax(scores, -1) @ v[h].float())
    return torch.stack(out)


def checkout() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    return {"path": str(REPO), "head": git("rev-parse", "--short", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "difflet/backends/neuron/ops_impl/"))}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--ref-stride", type=int, default=64)
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0
    if args.out is None:
        raise SystemExit("--out FILE is required")

    stem = args.out.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "TORCH_DEVICE_BACKEND_AUTOLOAD"}
    runs: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for i in range(args.runs):
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            run = Path(f"{stem}.{arm}.run{i}.json")
            save = ["--save", f"{stem}.{arm}.pt"] if i == 0 else []
            with Path(f"{stem}.{arm}.run{i}.log").open("w") as f:
                subprocess.run([sys.executable, __file__, "--arm", arm, "--calls", str(args.calls),
                                "--worker", str(run), *save], stdout=f, stderr=subprocess.STDOUT,
                               check=True, env=env)
            runs[arm].append(json.loads(run.read_text()))
            print(json.dumps(runs[arm][-1]), flush=True)

    torch.set_num_threads(len(os.sched_getaffinity(0)))
    q, k, v = make_inputs()
    ref = reference(q, k, v, args.ref_stride)
    outs = {arm: torch.load(f"{stem}.{arm}.pt").float() for arm in ARMS}
    result = {"shape": {"heads": BH, "sq": SQ, "sk": SK, "d": D}, "calls": args.calls,
              "ref_stride": args.ref_stride, "tree": checkout(),
              "keylist_vs_dense_rel_l2": rel_l2(outs["keylist"], outs["dense"]),
              "fuser": {arm: [r["fuser"] for r in rs] for arm, rs in runs.items()}}
    for arm in ARMS:
        ms = [r["ms"] for r in runs[arm]]
        med = statistics.median(ms)
        result[arm] = {"runs_ms": ms, "median_ms": med, "spread": (max(ms) - min(ms)) / med,
                       "nonfinite": max(r["nonfinite"] for r in runs[arm]),
                       "first_call_s": [r["first_call_s"] for r in runs[arm]],
                       "vs_fp32_rel_l2": rel_l2(outs[arm][:, ::args.ref_stride], ref)}
    result["keylist_over_dense"] = result["keylist"]["median_ms"] / result["dense"]["median_ms"]
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>8} {'ms/call':>9} {'spread':>7} {'vs fp32':>10} {'nonfinite':>10}")
    for arm in ARMS:
        r = result[arm]
        print(f"{arm:>8} {r['median_ms']:>9.2f} {r['spread']:>7.3f} {r['vs_fp32_rel_l2']:>10.2e} {r['nonfinite']:>10}")
    print(f"keylist vs dense rel L2: {result['keylist_vs_dense_rel_l2']:.2e}   "
          f"keylist / dense time: {result['keylist_over_dense']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
