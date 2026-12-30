#!/usr/bin/env python3
"""Step 3 of the sparse attention kernel: the key list read at run time (keylist_kernel3.py,
indirect DMA gathers) against the static key list (keylist_kernel2.py), at MiniMax-H3's TP4 x CP2
gather_kv per-rank shape on one logical core. Lists, inputs, accuracy and timing as step 2
(keylist_probe2.py): 59 of 296 key tiles per query block of 512 rows.

Arms:
  dense        the shipped key-bounded const-max route, all keys
  scattered    keylist_kernel2, the static scattered list (step 2's arm)
  g_scattered  keylist_kernel3, the same scattered list from index tables
  g_contig     keylist_kernel3, key tiles 0..58 from index tables (the gather's cost on a list
               that needs none; compare with step 2's contig)

usage: keylist_probe3.py --out FILE [--arms dense,scattered,g_scattered,g_contig] [--runs 3] [--calls 10] [--group 16]
       keylist_probe3.py --selftest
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
import torch  # noqa: E402

ARMS = ("dense", "scattered", "g_scattered", "g_contig")


def pattern_of(arm: str) -> str:
    return arm[2:] if arm.startswith("g_") else arm


def k_gather_table(tiles: list[int]) -> torch.Tensor:
    """[128, T] int32: entry [p, t] = 128 * tiles[t] + p."""
    t = torch.tensor(tiles, dtype=torch.int32)
    return t[None, :] * 128 + torch.arange(128, dtype=torch.int32)[:, None]


def v_gather_table(tiles: list[int], group: int) -> torch.Tensor:
    """[128, T] int32, per gather group of n columns starting at c0: dma_copy reads the group's
    [128, n] table column-major (entry m at [m % 128, m // 128]) and fills the destination
    row-major (entry m to partition m // n, slot m % n), so entry m names key row
    128 * tiles[c0 + m % n] + m // n."""
    out = torch.zeros(128, len(tiles), dtype=torch.int32)
    for c0 in range(0, len(tiles), group):
        g = torch.tensor(tiles[c0:c0 + group], dtype=torch.int32)
        n = len(g)
        m = torch.arange(128 * n)
        tbl = torch.zeros(128, n, dtype=torch.int32)
        tbl[m % 128, m // 128] = g[m % n] * 128 + (m // n).to(torch.int32)
        out[:, c0:c0 + n] = tbl
    return out


def tables(pattern: str, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """k_idx, v_idx: [NQ, 128, KEEP] int32."""
    tiles = p2.pattern_tiles(pattern)
    return (torch.stack([k_gather_table(t) for t in tiles]).contiguous(),
            torch.stack([v_gather_table(t, group) for t in tiles]).contiguous())


def selftest(group: int) -> None:
    """Emulate both gathers on the CPU from the tables and check they produce each tile's rows."""
    src = torch.arange(p2.SK)  # row r holds the value r
    for pattern in ("contig", "scattered"):
        k_idx, v_idx = tables(pattern, group)
        tiles = p2.pattern_tiles(pattern)
        for b in (0, p2.NQ - 1):
            for c0 in range(0, p2.KEEP, group):
                n = min(group, p2.KEEP - c0)
                want = torch.tensor(tiles[b][c0:c0 + n])[None, :] * 128 + torch.arange(128)[:, None]  # [p, t]
                # K: flat = indices.T.flatten(); dst[:, j] = src[flat[j]]; tile t = columns 128 t .. 128 t + 127
                flat = k_idx[b][:, c0:c0 + n].T.flatten().long()
                assert torch.equal(src[flat].view(n, 128).T, want), (pattern, b, c0, "k")
                # V: read column-major, fill row-major: dst[p, t] = src[colmajor[p * n + t]]
                colmajor = v_idx[b][:, c0:c0 + n].T.flatten().long()
                assert torch.equal(src[colmajor].view(128, n), want), (pattern, b, c0, "v")
    print(f"selftest ok: group {group}, tables {tuple(k_idx.shape)}")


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
    hi = torch.full((p2.BH, p2.SQ, 1), p2.SK, dtype=torch.int32)
    sigma = torch.full((128, 1), p2.SIGMA)
    extra = [torch.zeros_like(hi), hi]

    if args.arm == "dense":
        class Region(torch.nn.Module):
            def forward(self, q, k, v, sigma, lo, hi):
                return attn.attention(q, k, v, scale=p2.SCALE, causal=False, bound_min=lo, bound_max=hi,
                                      tp_q=True, tp_k=True, tp_out=False, constmax_sigma=sigma)
    else:
        from torch_neuronx.neuron_dynamo_backend.decompositions import get_logical_neuron_cores
        from torch_neuronx.nki_hop import nki_op

        if args.arm == "scattered":
            from keylist_kernel2 import keylist_attention_const_max as static_kernel

            runs = p2.pattern_runs("scattered")
            extra = []

            @nki_op("difflet_neuron::keylist_kernel2_scattered", mutates_args={})
            def keylist_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                           softmax_max: torch.Tensor) -> torch.Tensor:
                lnc = int(get_logical_neuron_cores())
                return static_kernel[lnc](q, k, v, softmax_max, softmax_scale=scale, runs=runs)

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma):
                    softmax_max = sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))
                    return keylist_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                      softmax_max.contiguous())
        else:
            from keylist_kernel3 import keylist_attention_const_max as gather_kernel

            group = int(args.group)
            extra = list(tables(pattern_of(args.arm), group))

            @nki_op(f"difflet_neuron::keylist_kernel3_g{group}", mutates_args={})
            def gather_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                          softmax_max: torch.Tensor, k_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
                lnc = int(get_logical_neuron_cores())
                return gather_kernel[lnc](q, k, v, softmax_max, k_idx, v_idx, softmax_scale=scale, group=group)

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma, k_idx, v_idx):
                    softmax_max = sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))
                    return gather_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                                     softmax_max.contiguous(), k_idx.contiguous(), v_idx.contiguous())

    region = compile_region(Region(), backend="neuron")
    fuser = p2.require_idle_core()
    dev = [t.to("neuron") for t in (q, k, v, sigma, *extra)]

    t0 = time.perf_counter()
    out = region(*dev).cpu()
    first = time.perf_counter() - t0
    assert tuple(out.shape) == (p2.BH, p2.SQ, p2.D), out.shape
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--ref-stride", type=int, default=64)
    p.add_argument("--group", type=int, default=16, help="key tiles per gather")
    p.add_argument("--selftest", action="store_true", help="check the index tables on the CPU and exit")
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0
    if args.selftest:
        selftest(args.group)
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
                                "--group", str(args.group), "--worker", str(run), *save],
                               stdout=f, stderr=subprocess.STDOUT, check=True, env=env)
            runs[arm].append(json.loads(run.read_text()))
            print(json.dumps(runs[arm][-1]), flush=True)

    torch.set_num_threads(len(os.sched_getaffinity(0)))
    q, k, v = p2.make_inputs()
    result = {"shape": {"heads": p2.BH, "sq": p2.SQ, "sk": p2.SK, "d": p2.D, "query_block": p2.QB,
                        "kept_tiles": p2.KEEP, "group": args.group},
              "calls": args.calls, "ref_stride": args.ref_stride, "tree": p2.checkout(), "arms": {},
              "fuser": {arm: [r["fuser"] for r in rs] for arm, rs in runs.items()}}
    for arm in arms:
        ms = [r["ms"] for r in runs[arm]]
        med = statistics.median(ms)
        out = torch.load(f"{stem}.{arm}.pt").float()
        result["arms"][arm] = {"runs_ms": ms, "median_ms": med, "spread": (max(ms) - min(ms)) / med,
                               "nonfinite": max(r["nonfinite"] for r in runs[arm]),
                               "first_call_s": [r["first_call_s"] for r in runs[arm]],
                               "vs_fp32_rel_l2": p2.reference_rel_l2(pattern_of(arm), out, q, k, v, args.ref_stride)}
    dense = result["arms"]["dense"]["median_ms"]
    for r in result["arms"].values():
        r["speedup"] = dense / r["median_ms"]
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>12} {'ms/call':>9} {'spread':>7} {'a':>6} {'vs fp32':>10} {'nonfinite':>10}")
    for arm in arms:
        r = result["arms"][arm]
        print(f"{arm:>12} {r['median_ms']:>9.2f} {r['spread']:>7.3f} {r['speedup']:>6.2f} "
              f"{r['vs_fp32_rel_l2']:>10.2e} {r['nonfinite']:>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
