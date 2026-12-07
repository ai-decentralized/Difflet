"""MAGI-2 sampler step on the neuron device vs the same step on the CPU: parity and step time.

Launch (32 ranks, one half trn2.48xlarge):

    NEURON_RT_VISIBLE_CORES=0-31 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    DIFFLET_COMPILE_CACHE=$MAGI2_WORK/cache \
    torchrun --nproc-per-node 32 scripts/magi2_sampler_device.py --steps 100

Rank r = c + 16 * branch holds slice c of its branch at the 540p layout (video 57,344, audio 250,
text 8 cond / 429 uncond, 16 x 3,712 rows). Each rank compiles ``Magi2SamplerStep`` (one graph,
all-gather over its cfg pair inside), runs ``--steps`` steps on seeded noise with seeded random
velocities (NaN on text/pad rows), and repeats them on the CPU with the same module eagerly (the
cfg pair's velocities computed locally from the same seeds). Rank 0 prints one ``RESULT`` JSON
line: max |device - cpu| over all steps and ranks, the step count that was bit-equal, whether the
cfg pairs stayed identical, and the device step time (median, after the first).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

import sys
from pathlib import Path

# torchrun puts scripts/ (not the worktree) on sys.path; the editable install points at another
# checkout, so put this checkout first.
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    from difflet.backends.neuron.magi2.step import Magi2SamplerStep
    from difflet.backends.neuron.ops_impl.collectives import get_cfg_group
    from difflet.backends.registry import get_backend
    from difflet.models.magi2.layout import Magi2RowLayout
    from difflet.models.magi2.unipc import FlowUniPCTable
    from difflet.pipeline.parallel_config import DiffletParallelConfig
    from difflet.backends.neuron.ops_impl import parallel_mesh

    parallel = DiffletParallelConfig(cp_degree=16, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    parallel_mesh.init_parallel_mesh(parallel.mesh_spec)
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    rank, world = dist.get_rank(), dist.get_world_size()
    c, branch = rank % 16, rank // 16
    layouts = [Magi2RowLayout(video=57344, audio=250, text=n) for n in (8, 429)]
    lay = layouts[branch]
    seg = lay.seg(c)
    table = FlowUniPCTable.build(args.steps, shift=7.0)
    rows = lay.rows

    def noise(seed: int) -> torch.Tensor:  # same rows on both branches (video/audio rows coincide)
        g = torch.Generator().manual_seed(seed * 1000 + c)
        x = torch.randn(rows, 64, generator=g)
        x[:, 48:][: int(seg[0, 0])] = 0  # video rows use 48 channels
        x[int(seg[0, 1]):] = 0
        return x

    def velocity(step: int, b: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(10_000 * (step + 1) + 100 * b + c)
        v = torch.randn(rows, 64, generator=g)
        v[int(layouts[b].seg(c)[0, 1]):] = float("nan")
        return v

    device = torch.device("neuron")
    step_dev = torch.compile(Magi2SamplerStep(get_cfg_group()), backend="neuron", fullgraph=True,
                             dynamic=False)
    step_cpu = Magi2SamplerStep(None)
    coeffs = table.coeffs.to(device)
    seg_dev = seg.to(device)
    x = noise(0).to(device)
    last, m1, m2 = (torch.zeros(rows, 64, device=device) for _ in range(3))
    xc, lastc, m1c, m2c = noise(0), torch.zeros(rows, 64), torch.zeros(rows, 64), torch.zeros(rows, 64)
    max_abs, bit_equal, times = 0.0, 0, []
    with torch.no_grad():
        for i in range(args.steps):
            v_cond, v_uncond = velocity(i, 0), velocity(i, 1)
            v_dev = (v_cond if branch == 0 else v_uncond).to(device)
            torch.neuron.synchronize()
            t = time.perf_counter()
            x, last, m1, m2 = step_dev(x, last, m1, m2, v_dev, seg_dev, coeffs[i])
            torch.neuron.synchronize()
            times.append(time.perf_counter() - t)
            xc, lastc, m1c, m2c = step_cpu(xc, lastc, m1c, m2c, torch.stack([v_cond, v_uncond]), seg,
                                           table.coeffs[i])
            got = x.cpu()
            max_abs = max(max_abs, float((got - xc).abs().max()))
            bit_equal += int(torch.equal(got, xc))
            # follow the device trajectory: per-step error, not accumulated drift
            xc, lastc, m1c, m2c = got, last.cpu(), m1.cpu(), m2.cpu()
        # cfg pairs identical: compare a signature over the whole world
        sig = torch.stack([x.sum(), x.abs().sum(), m1.sum()])[None]
        sig = fc.all_gather_single(sig.contiguous(), 0, dist.group.WORLD)
        sig = (sig.wait() if isinstance(sig, fc.AsyncCollectiveTensor) else sig).cpu()
    pairs_equal = bool(all(torch.equal(sig[r], sig[r + 16]) for r in range(16)))
    stats = torch.tensor([max_abs, float(bit_equal)], device=device)[None]
    stats = fc.all_gather_single(stats.contiguous(), 0, dist.group.WORLD)
    stats = (stats.wait() if isinstance(stats, fc.AsyncCollectiveTensor) else stats).cpu()
    if rank == 0:
        print("RESULT " + json.dumps({
            "world": world, "steps": args.steps,
            "max_abs_vs_cpu_per_step": float(stats[:, 0].max()),
            "bit_equal_steps_min_over_ranks": int(stats[:, 1].min()),
            "cfg_pairs_identical": pairs_equal,
            "first_step_s": round(times[0], 3),
            "step_s_median": round(statistics.median(times[1:]), 5) if len(times) > 1 else None,
        }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
