#!/usr/bin/env python3
"""The key bound in the gather kernel (keylist_kernel4.py): keys at rows past the bound are
masked inside the listed tiles, as the shipped bounded dense route masks them. MiniMax-H3's
TP4 x CP2 gather_kv per-rank shape on one logical core; 59 of 296 key tiles per query block.

H3's packed sequence is 37,838 live rows padded to 37,888: the last key tile (295) holds 78 live
rows and 50 padded ones. Arms:
  dense       the shipped bounded route, bound 37,838 (H3's own call)
  topk        keylist_kernel3, no bound (step 4's arm): the time reference
  g_bound     keylist_kernel4, step 3's scattered table, bound 30,000: 11 listed tiles per query
              block on average lie wholly past the bound, and tile 234 is cut by it where listed
  topk_bound  keylist_kernel4 behind the selection, bound 37,838, tile 295 forced into every
              list so the partly padded tile is always exercised

Accuracy: rel L2 against fp32 attention over each query block's listed keys below the bound,
over every ``--ref-stride``-th query row.

usage: keylist_probe6.py --out FILE [--arms dense,topk,g_bound,topk_bound] [--runs 3] [--calls 10]
env: NEURON_RT_VISIBLE_CORES=<one logical core>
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
import keylist_probe3 as p3  # noqa: E402
import keylist_probe4 as p4  # noqa: E402
import torch  # noqa: E402

ARMS = ("dense", "topk", "g_bound", "topk_bound")
LIVE = 37838        # H3's live rows at 1344x768, 124 frames
BOUND_MID = 30000   # g_bound's bound
BOUND = {"dense": LIVE, "topk": None, "g_bound": BOUND_MID, "topk_bound": LIVE}


def bounded_constants() -> list[torch.Tensor]:
    """p4.selection_constants with the last key tile forced in as well."""
    force, p_row, onehot, part = p4.selection_constants()
    force[p2.T - 1] = p4.FORCE
    return [force, p_row, onehot, part]


def bound_tensor(bound: int) -> torch.Tensor:
    return torch.full((p2.BH, p2.SQ, 1), bound, dtype=torch.int32)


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

    def shift_of(k, sigma):
        return (sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))).contiguous()

    if args.arm == "dense":
        hi = bound_tensor(LIVE)
        extra = [torch.zeros_like(hi), hi]

        class Region(torch.nn.Module):
            def forward(self, q, k, v, sigma, lo, hi):
                return attn.attention(q, k, v, scale=p2.SCALE, causal=False, bound_min=lo, bound_max=hi,
                                      tp_q=True, tp_k=True, tp_out=False, constmax_sigma=sigma)
    else:
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores
        from torch_neuronx.nki_hop import nki_op

        if args.arm == "topk":
            from keylist_kernel3 import keylist_attention_const_max as kernel3

            @nki_op(f"difflet_neuron::keylist_kernel3_g{p4.GROUP}", mutates_args={})
            def gather_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                          softmax_max: torch.Tensor, k_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
                lnc = int(get_logical_neuron_cores())
                return kernel3[lnc](q, k, v, softmax_max, k_idx, v_idx, softmax_scale=scale, group=p4.GROUP)

            extra = p4.selection_constants()

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma, force, p_row, onehot, part):
                    tiles = p4.select_tiles(q, k, force)
                    k_idx, v_idx = p4.gather_tables(tiles, p_row, onehot, part)
                    out = gather_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                    shift_of(k, sigma), k_idx.contiguous(), v_idx.contiguous())
                    return out, tiles
        else:
            from keylist_kernel4 import keylist_attention_const_max as kernel4

            @nki_op(f"difflet_neuron::keylist_kernel4_g{p4.GROUP}", mutates_args={})
            def bounded_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                           softmax_max: torch.Tensor, k_idx: torch.Tensor, v_idx: torch.Tensor,
                           hi: torch.Tensor) -> torch.Tensor:
                lnc = int(get_logical_neuron_cores())
                return kernel4[lnc](q, k, v, softmax_max, k_idx, v_idx, softmax_scale=scale,
                                    group=p4.GROUP, key_bound=hi)

            if args.arm == "g_bound":
                extra = [*p3.tables("scattered", p4.GROUP), bound_tensor(BOUND_MID)]

                class Region(torch.nn.Module):
                    def forward(self, q, k, v, sigma, k_idx, v_idx, hi):
                        return bounded_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                          shift_of(k, sigma), k_idx.contiguous(), v_idx.contiguous(),
                                          hi.contiguous())
            else:
                extra = [*bounded_constants(), bound_tensor(LIVE)]

                class Region(torch.nn.Module):
                    def forward(self, q, k, v, sigma, force, p_row, onehot, part, hi):
                        tiles = p4.select_tiles(q, k, force)
                        k_idx, v_idx = p4.gather_tables(tiles, p_row, onehot, part)
                        out = bounded_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                         shift_of(k, sigma), k_idx.contiguous(), v_idx.contiguous(),
                                         hi.contiguous())
                        return out, tiles

    region = compile_region(Region(), backend="neuron")
    fuser = p2.require_idle_core()
    dev = [t.to("neuron") for t in (q, k, v, sigma, *extra)]

    def first_of(result):
        return result[0] if isinstance(result, tuple) else result

    t0 = time.perf_counter()
    result = region(*dev)
    out = first_of(result).cpu()
    first = time.perf_counter() - t0
    if args.save:
        saved = {"out": out}
        if isinstance(result, tuple):
            saved["tiles"] = result[-1].cpu()
        torch.save(saved, args.save)
    first_of(region(*dev)).reshape(-1)[0].item()  # warm
    t0 = time.perf_counter()
    for _ in range(args.calls):
        result = region(*dev)
    first_of(result).reshape(-1)[0].item()  # one sync
    ms = 1000 * (time.perf_counter() - t0) / args.calls
    args.worker.write_text(json.dumps({"arm": args.arm, "ms": ms, "first_call_s": first,
                                       "nonfinite": int((~out.isfinite()).sum()), "fuser": fuser}))


def reference_rel_l2(tiles, bound, out: torch.Tensor, q, k, v, stride: int) -> float:
    """rel L2 (float64) against fp32 attention over each query block's ``tiles`` (None: every
    key), keeping key rows below ``bound`` (None: no bound)."""
    num = den = 0.0
    for b in range(p2.NQ):
        rows = torch.arange(b * p2.QB, (b + 1) * p2.QB, stride)
        if tiles is None:
            keys = torch.arange(p2.SK)
        else:
            keys = (torch.tensor(sorted(tiles[b]))[:, None] * 128 + torch.arange(128)[None, :]).reshape(-1)
        if bound is not None:
            keys = keys[keys < bound]
        for h in range(p2.BH):
            scores = q[h, rows].float() @ k[h, keys].float().T * p2.SCALE
            ref = (torch.softmax(scores, -1) @ v[h, keys].float()).double()
            got = out[h, rows].double()
            num += float((got - ref).square().sum())
            den += float(ref.square().sum())
    return math.sqrt(num / den)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--arms", default=",".join(ARMS))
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
    arms = [a for a in args.arms.split(",") if a]
    if any(a not in ARMS for a in arms) or "dense" not in arms:
        raise SystemExit(f"--arms must be drawn from {ARMS} and include dense")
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
                                "--worker", str(run), *save], stdout=f, stderr=subprocess.STDOUT,
                               check=True, env=env)
            runs[arm].append(json.loads(run.read_text()))
            print(json.dumps(runs[arm][-1]), flush=True)

    torch.set_num_threads(len(os.sched_getaffinity(0)))
    q, k, v = p2.make_inputs()
    result = {"shape": {"heads": p2.BH, "sq": p2.SQ, "sk": p2.SK, "d": p2.D, "kept_tiles": p2.KEEP},
              "bounds": BOUND, "calls": args.calls, "ref_stride": args.ref_stride,
              "tree": p2.checkout(), "arms": {},
              "fuser": {arm: [r["fuser"] for r in rs] for arm, rs in runs.items()}}
    for arm in arms:
        ms = [r["ms"] for r in runs[arm]]
        med = statistics.median(ms)
        saved = torch.load(f"{stem}.{arm}.pt")
        tiles = None
        if "tiles" in saved:
            tiles = [[int(x) for x in t] for t in saved["tiles"]]
        if arm == "g_bound":
            tiles = p2.pattern_tiles("scattered")
        row = {"runs_ms": ms, "median_ms": med, "spread": (max(ms) - min(ms)) / med,
               "nonfinite": max(r["nonfinite"] for r in runs[arm]),
               "first_call_s": [r["first_call_s"] for r in runs[arm]],
               "vs_fp32_rel_l2": reference_rel_l2(tiles, BOUND[arm], saved["out"].float(), q, k, v, args.ref_stride)}
        if arm == "topk_bound":
            row["last_tile_listed"] = all(p2.T - 1 in t for t in tiles)
        if arm == "g_bound":
            row["tiles_past_bound"] = statistics.mean(sum(128 * t >= BOUND_MID for t in ts) for ts in tiles)
        result["arms"][arm] = row
    dense = result["arms"]["dense"]["median_ms"]
    for r in result["arms"].values():
        r["speedup"] = dense / r["median_ms"]
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>11} {'bound':>7} {'ms/call':>9} {'spread':>7} {'a':>6} {'vs fp32':>10} {'nonfinite':>10}")
    for arm in arms:
        r = result["arms"][arm]
        print(f"{arm:>11} {str(BOUND[arm]):>7} {r['median_ms']:>9.2f} {r['spread']:>7.3f} {r['speedup']:>6.2f} "
              f"{r['vs_fp32_rel_l2']:>10.2e} {r['nonfinite']:>10}")
    for arm in arms:
        r = result["arms"][arm]
        if "last_tile_listed" in r:
            print(f"{arm}: tile {p2.T - 1} in every list: {r['last_tile_listed']}")
        if "tiles_past_bound" in r:
            print(f"{arm}: listed tiles wholly past the bound, mean per query block: {r['tiles_past_bound']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
