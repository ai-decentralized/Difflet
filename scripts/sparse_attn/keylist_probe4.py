#!/usr/bin/env python3
"""Step 4 of the sparse attention kernel: block scoring and top-k selection in front of the
gather kernel (keylist_kernel3.py), one compiled attention call, at MiniMax-H3's TP4 x CP2
gather_kv per-rank shape on one logical core. Budget, inputs, accuracy and timing as steps 2-3:
59 of 296 key tiles per query block of 512 rows.

Selection (in the compiled region, torch ops on the device), shared by the rank's 14 heads:
    q_bar[h, b] = mean of q over query block b's 512 rows      [14, 37, 128]
    k_bar[h, t] = mean of k over key tile t's 128 rows         [14, 296, 128]
    score[b, t] = sum_h q_bar[h, b] . k_bar[h, t]              [37, 296]
    tiles[b]    = top 59 of score[b] with key tiles 0..4 forced in (text and audio rows)
The gather tables follow from ``tiles`` by arithmetic (keylist_kernel3's k_idx, v_idx).

Arms:
  dense        the shipped key-bounded const-max route, all keys
  g_scattered  keylist_kernel3 with a supplied scattered table (step 3's arm): no selection
  select       the selection and the tables only (no attention)
  topk         the selection, the tables and keylist_kernel3

Accuracy (topk): rel L2 against fp32 attention restricted to the tiles the device selected,
over every ``--ref-stride``-th query row; and the share of those tiles a CPU fp32 selection of
the same inputs also picks.

usage: keylist_probe4.py --out FILE [--arms dense,g_scattered,select,topk] [--runs 3] [--calls 10]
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
import torch  # noqa: E402

ARMS = ("dense", "g_scattered", "select", "topk")
GROUP = 16
FORCE = 1e30  # added to the forced tiles' scores


def selection_constants() -> list[torch.Tensor]:
    """force [T] f32; p_row [128, 1] f32; v_onehot [KEEP, 128 * KEEP] f32; v_part [128, KEEP] f32.
    v_idx[b, r, c] = 128 * tiles[b, col(r, c)] + part(r, c), the layout of p3.v_gather_table:
    (tiles @ v_onehot) picks tiles[b, col(r, c)] at flat position r * KEEP + c."""
    force = torch.zeros(p2.T)
    force[:p2.PREFIX] = FORCE
    p_row = torch.arange(128, dtype=torch.float32)[:, None]
    col = torch.zeros(128, p2.KEEP, dtype=torch.long)
    part = torch.zeros(128, p2.KEEP)
    for c0 in range(0, p2.KEEP, GROUP):
        n = min(GROUP, p2.KEEP - c0)
        m = torch.arange(128 * n)
        col[m % 128, c0 + m // 128] = c0 + m % n
        part[m % 128, c0 + m // 128] = (m // n).float()
    onehot = torch.zeros(p2.KEEP, 128 * p2.KEEP)
    onehot[col.reshape(-1), torch.arange(128 * p2.KEEP)] = 1.0
    return [force, p_row, onehot, part]


def select_tiles(q: torch.Tensor, k: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
    """[NQ, KEEP] f32 key tile ids (unordered), the docstring's selection."""
    q_bar = q.float().reshape(p2.BH, p2.NQ, p2.QB, p2.D).mean(dim=2)
    k_bar = k.float().reshape(p2.BH, p2.T, 128, p2.D).mean(dim=2)
    score = torch.einsum("hbd,htd->bt", q_bar, k_bar) + force
    return torch.topk(score, p2.KEEP, dim=1).indices.to(torch.float32)


def gather_tables(tiles: torch.Tensor, p_row, onehot, part) -> tuple[torch.Tensor, torch.Tensor]:
    """k_idx, v_idx [NQ, 128, KEEP] int32 from tiles [NQ, KEEP] f32 (exact: every value < 2^24)."""
    k_idx = tiles[:, None, :] * 128.0 + p_row[None, :, :]
    v_idx = (tiles @ onehot).reshape(p2.NQ, 128, p2.KEEP) * 128.0 + part[None, :, :]
    return k_idx.to(torch.int32), v_idx.to(torch.int32)


def selftest() -> None:
    """The in-graph table arithmetic against step 3's table builders, on the CPU."""
    force, p_row, onehot, part = selection_constants()
    q, k, _ = p2.make_inputs()
    tiles = select_tiles(q, k, force)
    k_idx, v_idx = gather_tables(tiles, p_row, onehot, part)
    for b in (0, p2.NQ - 1):
        t = [int(x) for x in tiles[b]]
        assert len(set(t)) == p2.KEEP and set(range(p2.PREFIX)) <= set(t)
        assert torch.equal(k_idx[b], p3.k_gather_table(t)) and torch.equal(v_idx[b], p3.v_gather_table(t, GROUP))
    print(f"selftest ok: tiles {tuple(tiles.shape)}, tables {tuple(k_idx.shape)}")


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

        @nki_op(f"difflet_neuron::keylist_kernel3_g{GROUP}", mutates_args={})
        def gather_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                      softmax_max: torch.Tensor, k_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
            lnc = int(get_logical_neuron_cores())
            return gather_kernel[lnc](q, k, v, softmax_max, k_idx, v_idx, softmax_scale=scale, group=GROUP)

        def attend(q, k, v, sigma, k_idx, v_idx):
            softmax_max = sigma.float() * (0.88 * math.sqrt(2 * math.log(k.shape[-2])))
            return gather_op(q.contiguous(), k.contiguous(), v.contiguous(), p2.SCALE,
                             softmax_max.contiguous(), k_idx.contiguous(), v_idx.contiguous())

        if args.arm == "g_scattered":
            extra = list(p3.tables("scattered", GROUP))

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma, k_idx, v_idx):
                    return attend(q, k, v, sigma, k_idx, v_idx)
        elif args.arm == "select":
            extra = selection_constants()

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma, force, p_row, onehot, part):
                    tiles = select_tiles(q, k, force)
                    k_idx, v_idx = gather_tables(tiles, p_row, onehot, part)
                    return k_idx, v_idx, tiles
        else:
            extra = selection_constants()

            class Region(torch.nn.Module):
                def forward(self, q, k, v, sigma, force, p_row, onehot, part):
                    tiles = select_tiles(q, k, force)
                    k_idx, v_idx = gather_tables(tiles, p_row, onehot, part)
                    return attend(q, k, v, sigma, k_idx, v_idx), tiles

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
    nonfinite = int((~out.isfinite()).sum()) if out.is_floating_point() else 0
    args.worker.write_text(json.dumps({"arm": args.arm, "ms": ms, "first_call_s": first,
                                       "nonfinite": nonfinite, "fuser": fuser}))


def reference_rel_l2(tiles, out: torch.Tensor, q, k, v, stride: int) -> float:
    """rel L2 (float64) against fp32 attention over each query block's ``tiles`` (None: every key)."""
    num = den = 0.0
    for b in range(p2.NQ):
        rows = torch.arange(b * p2.QB, (b + 1) * p2.QB, stride)
        if tiles is None:
            keys = torch.arange(p2.SK)
        else:
            keys = (torch.tensor(sorted(tiles[b]))[:, None] * 128 + torch.arange(128)[None, :]).reshape(-1)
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
    p.add_argument("--selftest", action="store_true", help="check the table arithmetic on the CPU and exit")
    p.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        worker(args)
        return 0
    if args.selftest:
        selftest()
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
    cpu_tiles = select_tiles(q, k, selection_constants()[0])
    result = {"shape": {"heads": p2.BH, "sq": p2.SQ, "sk": p2.SK, "d": p2.D, "query_block": p2.QB,
                        "kept_tiles": p2.KEEP, "group": GROUP},
              "calls": args.calls, "ref_stride": args.ref_stride, "tree": p2.checkout(), "arms": {},
              "fuser": {arm: [r["fuser"] for r in rs] for arm, rs in runs.items()}}
    for arm in arms:
        ms = [r["ms"] for r in runs[arm]]
        med = statistics.median(ms)
        row = {"runs_ms": ms, "median_ms": med, "spread": (max(ms) - min(ms)) / med,
               "nonfinite": max(r["nonfinite"] for r in runs[arm]),
               "first_call_s": [r["first_call_s"] for r in runs[arm]]}
        saved = torch.load(f"{stem}.{arm}.pt")
        tiles = None
        if "tiles" in saved:
            tiles = [[int(x) for x in t] for t in saved["tiles"]]
            row["tiles_distinct"] = all(len(set(t)) == p2.KEEP for t in tiles)
            row["prefix_kept"] = all(set(range(p2.PREFIX)) <= set(t) for t in tiles)
            row["cpu_overlap"] = statistics.mean(
                len(set(t) & {int(x) for x in c}) / p2.KEEP for t, c in zip(tiles, cpu_tiles))
        if arm == "g_scattered":
            tiles = p2.pattern_tiles("scattered")
        if arm != "select":
            row["vs_fp32_rel_l2"] = reference_rel_l2(tiles, saved["out"].float(), q, k, v, args.ref_stride)
        result["arms"][arm] = row
    dense = result["arms"]["dense"]["median_ms"]
    for r in result["arms"].values():
        r["speedup"] = dense / r["median_ms"]
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{'arm':>12} {'ms/call':>9} {'spread':>7} {'a':>6} {'vs fp32':>10} {'cpu overlap':>12}")
    for arm in arms:
        r = result["arms"][arm]
        acc = f"{r['vs_fp32_rel_l2']:.2e}" if "vs_fp32_rel_l2" in r else "-"
        ov = f"{r['cpu_overlap']:.3f}" if "cpu_overlap" in r else "-"
        print(f"{arm:>12} {r['median_ms']:>9.2f} {r['spread']:>7.3f} {r['speedup']:>6.2f} {acc:>10} {ov:>12}")
    for arm in arms:
        r = result["arms"][arm]
        if "tiles_distinct" in r:
            print(f"{arm}: tiles distinct {r['tiles_distinct']}, tiles 0..{p2.PREFIX - 1} kept {r['prefix_kept']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
