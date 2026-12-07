"""Full-32 run of the MAGI-2 giga kernel through the torch host wrapper (Magi2GigaDiT), the pipeline's DiT protocol.

32 ranks = cfg 2 x cp 16 on 32 LNC2 cores (half a trn2.48xlarge). Real text embeddings (the golden fox prompt and
default negative prompt), seeded noise rows, t / 1000 = 0.999 (first step). All 40 layers real (the
MoE block on layers 2-37). Rank 0 prints one RESULT JSON line (load/prepare/compile/step times, v stats).
--skip: comma list of attn / mlp / moe (mlp = dense and MoE) leaves blocks out (profiling breakdown only).

  scripts/magi2/run32.sh LOG scripts/magi2/dit_step.py --steps 3
"""
from __future__ import annotations

import os
import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

WORK = Path(os.environ.get("MAGI2_WORK", "magi2_work"))  # goldens, runs, logs (MAGI2_WORK)
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@dataclass(frozen=True)
class Layout:  # duck type of Magi2RowLayout
    video: int
    audio: int
    text: int
    rows: int = 3712
    cp: int = 16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    ap.add_argument("--skip", default="")
    ap.add_argument("--layers", type=int, default=40, help="truncated model: checkpoint layers 0..L-1")
    ap.add_argument("--inspect", default="", help="rank 0 only: runtime device profile (session NTFF) into DIR")
    args = ap.parse_args()
    if args.inspect and int(os.environ.get("RANK", "0")) == 0:
        os.environ.update(NEURON_RT_INSPECT_ENABLE="1", NEURON_RT_INSPECT_DEVICE_PROFILE="session",
                          NEURON_RT_INSPECT_SYSTEM_PROFILE="0", NEURON_RT_INSPECT_OUTPUT_DIR=args.inspect)

    from difflet.backends.neuron.ops_impl import parallel_mesh
    from difflet.backends.neuron.ops_impl.magi2.dit import Magi2GigaDiT
    from difflet.backends.registry import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    parallel = DiffletParallelConfig(cp_degree=16, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    parallel_mesh.init_parallel_mesh(parallel.mesh_spec)
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 32, world
    c, branch = rank % 16, rank // 16
    device = torch.device("neuron")
    emb = torch.load(WORK / "text_embeds_ref_bf16.pt")  # golden/golden_text.py
    context = (emb["context"] if branch == 0 else emb["context_null"]).to(torch.bfloat16)
    lay = Layout(video=57344, audio=250, text=int(context.shape[1]))

    times = {}
    t0 = time.perf_counter()
    kw = {}
    if args.layers != 40:
        from difflet.backends.neuron.ops_impl.magi2 import giga_cfg as gc
        from difflet.backends.neuron.ops_impl.magi2.dit import FULL_DENSE
        from difflet.backends.neuron.ops_impl.magi2.giga import register_cfg
        layers = list(range(args.layers))
        name = f"dit32_L{args.layers}"
        register_cfg(name, gc.Magi2GigaCfg(n_layers=args.layers,
                                           dense_layers=tuple(i for i, l in enumerate(layers) if l in FULL_DENSE)))
        kw = dict(cfg_name=name, layers=layers)
    dit = Magi2GigaDiT(args.checkpoint, device="neuron", timesteps=torch.tensor([0.999]), skip=args.skip, **kw)
    dit.load(rank)
    torch.neuron.synchronize()
    times["load_s"] = time.perf_counter() - t0
    times.update({k: round(v, 2) for k, v in dit.timings.items()})

    t0 = time.perf_counter()
    dit.prepare(context.to(device), lay, rank)
    torch.neuron.synchronize()
    times["prepare_first_s"] = time.perf_counter() - t0

    g = torch.Generator().manual_seed(1000 + c)          # same rows on both branches
    x = torch.randn(lay.rows, 64, generator=g)
    lo = c * lay.rows
    gidx = torch.arange(lo, lo + lay.rows)[:, None]
    x = torch.where(gidx < lay.video, torch.cat([x[:, :48], torch.zeros(lay.rows, 16)], 1), x)
    x = torch.where(gidx < lay.video + lay.audio, x, torch.zeros(()))
    x = x.to(device)
    t_dev = torch.tensor(0.999, device=device)
    step_s = []
    with torch.no_grad():
        for i in range(args.steps):
            torch.neuron.synchronize()
            t = time.perf_counter()
            v = dit(x, t_dev, 0)
            torch.neuron.synchronize()
            step_s.append(time.perf_counter() - t)
        vc = v.cpu()
    valid = (gidx < lay.video + lay.audio).squeeze(1)
    st = torch.tensor([float(torch.isfinite(vc).all()), float(vc[valid].abs().max()) if valid.any() else 0.0,
                       float(vc[~valid].abs().max()) if (~valid).any() else 0.0, float(vc[valid].float().std())
                       if valid.sum() > 1 else 0.0], device=device)[None]
    st = fc.all_gather_single(st.contiguous(), 0, dist.group.WORLD)
    st = (st.wait() if isinstance(st, fc.AsyncCollectiveTensor) else st).cpu()
    if rank == 0:
        print("RESULT " + json.dumps({
            "world": world, "skip": args.skip, "layers": args.layers, **{k: round(v, 2) for k, v in times.items()},
            "first_step_s": round(step_s[0], 3),
            "step_s_median": round(statistics.median(step_s[1:]), 4) if len(step_s) > 1 else None,
            "step_s_all": [round(s, 4) for s in step_s],
            "v_all_finite": bool(st[:, 0].min() == 1), "v_valid_absmax": float(st[:, 1].max()),
            "v_nonvalid_absmax": float(st[:, 2].max()), "v_std_rank0": float(st[0, 3]),
        }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
