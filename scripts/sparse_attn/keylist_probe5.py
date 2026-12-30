#!/usr/bin/env python3
"""Sparse attention under serving-like load: the dense route and the complete top-k call
(keylist_probe4.py's ``dense`` and ``topk`` arms) with 1 and with 4 ranks running at once on one
chip, one worker process per logical core, each at MiniMax-H3's TP4 x CP2 gather_kv per-rank
shape (14 heads x S_q 18,944 x S_k 37,888 x d 128). Serving runs four such ranks per chip.

Per cell (arm, ranks): every worker compiles (or hits the cache), makes one warm call and reports
ready; when all are ready the parent releases them together and each times ``--calls`` calls and
one sync. ``--runs`` rounds, the cell order reversed on odd rounds. Reported per cell: the mean
over cores of ms per call (median over rounds), and the slowest and fastest core.

usage: keylist_probe5.py --out FILE [--ranks 1,4] [--runs 3] [--calls 60]
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
import keylist_probe2 as p2  # noqa: E402  (sets TORCH_DEVICE_BACKEND_AUTOLOAD=0 in the parent)
import keylist_probe4 as p4  # noqa: E402
import torch  # noqa: E402

ARMS = ("dense", "topk")


def worker(args) -> None:
    os.environ.setdefault("DIFFLET_COMPILE_CACHE", str(Path.home() / "sparse-ceiling/cache"))
    os.environ.setdefault("DIFFLET_NKI_TRACE_CACHE", "1")
    os.environ["DIFFLET_EXP_ATTN_CONSTMAX"] = "1"
    sys.path.insert(0, str(REPO))
    from difflet.backends import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    get_backend("neuron").prepare_runtime(DiffletParallelConfig())
    from difflet.backends.neuron.compile import compile_region
    from difflet.backends.neuron.ops_impl import attention as attn

    assert attn._CONST_MAX_BOUNDED_OP is not None, "the key-bounded const-max op did not load"
    q, k, v = p2.make_inputs()
    sigma = torch.full((128, 1), p2.SIGMA)

    if args.arm == "dense":
        hi = torch.full((p2.BH, p2.SQ, 1), p2.SK, dtype=torch.int32)
        extra = [torch.zeros_like(hi), hi]

        class Region(torch.nn.Module):
            def forward(self, q, k, v, sigma, lo, hi):
                return attn.attention(q, k, v, scale=p2.SCALE, causal=False, bound_min=lo, bound_max=hi,
                                      tp_q=True, tp_k=True, tp_out=False, constmax_sigma=sigma)
    else:
        from keylist_kernel3 import keylist_attention_const_max as gather_kernel
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores
        from torch_neuronx.nki_hop import nki_op

        @nki_op(f"difflet_neuron::keylist_kernel3_g{p4.GROUP}", mutates_args={})
        def gather_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                      softmax_max: torch.Tensor, k_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
            lnc = int(get_logical_neuron_cores())
            return gather_kernel[lnc](q, k, v, softmax_max, k_idx, v_idx, softmax_scale=scale, group=p4.GROUP)

        extra = p4.selection_constants()

        class Region(torch.nn.Module):
            def forward(self, q, k, v, sigma, force, p_row, onehot, part):
                tiles = p4.select_tiles(q, k, force)
                k_idx, v_idx = p4.gather_tables(tiles, p_row, onehot, part)
                softmax_max = sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))
                out = gather_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                softmax_max.contiguous(), k_idx.contiguous(), v_idx.contiguous())
                return out, tiles

    region = compile_region(Region(), backend="neuron")
    dev = [t.to("neuron") for t in (q, k, v, sigma, *extra)]

    def first_of(result):
        return result[0] if isinstance(result, tuple) else result

    out = first_of(region(*dev)).cpu()  # compile or cache hit
    first_of(region(*dev)).reshape(-1)[0].item()  # warm
    args.ready.touch()
    while not args.go.exists():
        time.sleep(0.002)
    t0 = time.perf_counter()
    for _ in range(args.calls):
        result = region(*dev)
    first_of(result).reshape(-1)[0].item()  # one sync
    ms = 1000 * (time.perf_counter() - t0) / args.calls
    args.worker.write_text(json.dumps({"arm": args.arm, "core": os.environ.get("NEURON_RT_VISIBLE_CORES"),
                                       "ms": ms, "nonfinite": int((~out.isfinite()).sum())}))


def device_holders() -> list[int]:
    done = subprocess.run(["fuser", "/dev/neuron0"], capture_output=True)
    return sorted(int(p) for p in done.stdout.decode(errors="replace").split() if p.isdigit())


def run_cell(stem: Path, arm: str, ranks: int, rnd: int, calls: int, env: dict) -> list[dict]:
    holders = device_holders()
    if holders:
        raise SystemExit(f"/dev/neuron0 is held by other processes: {holders}")
    tag = f"{stem}.{arm}.n{ranks}.run{rnd}"
    go = Path(f"{tag}.go")
    go.unlink(missing_ok=True)
    procs, readies, outs, logs = [], [], [], []
    for core in range(ranks):
        ready, out = Path(f"{tag}.c{core}.ready"), Path(f"{tag}.c{core}.json")
        ready.unlink(missing_ok=True)
        log = Path(f"{tag}.c{core}.log").open("w")
        procs.append(subprocess.Popen(
            [sys.executable, __file__, "--arm", arm, "--calls", str(calls), "--worker", str(out),
             "--ready", str(ready), "--go", str(go)],
            stdout=log, stderr=subprocess.STDOUT, env={**env, "NEURON_RT_VISIBLE_CORES": str(core)}))
        readies.append(ready)
        outs.append(out)
        logs.append(log)
    while not all(r.exists() for r in readies):
        if any(p.poll() not in (None, 0) for p in procs):
            for p in procs:
                p.kill()
            raise SystemExit(f"a worker of {arm} x{ranks} failed before the start: see {tag}.c*.log")
        time.sleep(0.05)
    go.touch()
    for p in procs:
        if p.wait() != 0:
            raise SystemExit(f"a worker of {arm} x{ranks} failed: see {tag}.c*.log")
    for log in logs:
        log.close()
    go.unlink(missing_ok=True)
    for r in readies:
        r.unlink(missing_ok=True)
    return [json.loads(o.read_text()) for o in outs]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--ranks", default="1,4")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--calls", type=int, default=60)
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--ready", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--go", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0
    if args.out is None:
        raise SystemExit("--out FILE is required")
    ranks = [int(r) for r in args.ranks.split(",")]
    if any(r < 1 or r > 4 for r in ranks):
        raise SystemExit("--ranks must be between 1 and 4 (one chip has 4 logical cores)")

    stem = args.out.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("TORCH_DEVICE_BACKEND_AUTOLOAD", "NEURON_RT_VISIBLE_CORES")}
    cells = [(arm, n) for n in ranks for arm in ARMS]
    rounds: dict[tuple, list[list[dict]]] = {c: [] for c in cells}
    for rnd in range(args.runs):
        for arm, n in (cells if rnd % 2 == 0 else cells[::-1]):
            res = run_cell(stem, arm, n, rnd, args.calls, env)
            rounds[(arm, n)].append(res)
            print(json.dumps({"arm": arm, "ranks": n, "round": rnd, "ms": [round(r["ms"], 3) for r in res]}), flush=True)

    result = {"shape": {"heads": p2.BH, "sq": p2.SQ, "sk": p2.SK, "d": p2.D, "kept_tiles": p2.KEEP},
              "calls": args.calls, "tree": p2.checkout(), "cells": []}
    for arm, n in cells:
        means = [statistics.mean(r["ms"] for r in res) for res in rounds[(arm, n)]]
        every = [r["ms"] for res in rounds[(arm, n)] for r in res]
        result["cells"].append({"arm": arm, "ranks": n, "mean_ms": statistics.median(means),
                                "min_core_ms": min(every), "max_core_ms": max(every),
                                "nonfinite": max(r["nonfinite"] for res in rounds[(arm, n)] for r in res),
                                "rounds_ms": [[r["ms"] for r in res] for res in rounds[(arm, n)]]})
    by = {(c["arm"], c["ranks"]): c for c in result["cells"]}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>6} {'ranks':>6} {'ms/call':>9} {'fastest':>9} {'slowest':>9} {'vs 1 rank':>10} {'a':>6}")
    for arm, n in cells:
        c = by[(arm, n)]
        base = by.get((arm, 1))
        rel = f"{c['mean_ms'] / base['mean_ms']:.3f}" if base else "-"
        a = by[("dense", n)]["mean_ms"] / c["mean_ms"]
        print(f"{arm:>6} {n:>6} {c['mean_ms']:>9.2f} {c['min_core_ms']:>9.2f} {c['max_core_ms']:>9.2f} {rel:>10} {a:>6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
