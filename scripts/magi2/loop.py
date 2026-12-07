"""MAGI-2 denoising loop on the 32 ranks: device text encoder -> giga DiT + device CFG+UniPC step
x 100. No decoders. Measures the warm 100-step DiT-loop time and the per-step overhead outside the giga call.

32 ranks = cfg 2 x cp 16 on 32 LNC2 cores (half a trn2.48xlarge). Same request flow as Magi2NeuronPipeline.generate
(difflet/backends/neuron/magi2/pipeline.py, io): encode_pair -> Magi2RowLayout -> draw_noise -> dit.prepare ->
per step ``v = dit(x, t_i / 1000, i)`` then the compiled ``Magi2SamplerStep`` (all-gather of v over the cfg
pair r <-> r + 16, CFG combine, FlowUniPC update), the state staying on the device.

Phases (rank 0 prints one RESULT JSON line):
  warmup  --warmup steps from the noise, synced per step (compiles the giga call and the sampler graph);
  synced-loop (--synced-loop 1) the same --steps steps synced after the DiT and after the sampler: per-step
          giga and sampler times along the trajectory (the giga time depends on the state: MoE routing);
  loop    --steps steps from the noise again, queued back to back (as generate), one sync at the end;
          host enqueue time of each step is recorded (is the host ahead of the device?);
  giga    --n-giga DiT calls back to back on the final state, one sync: the giga call alone;
  sampler --n-samp sampler steps back to back on a fixed v, one sync: the sampler graph alone;
  synced  --n-sync steps with a sync after the DiT and after the sampler (each part's synced wall time).
per-step overhead outside the giga call = (loop - sum of the synced loop's giga times) / steps (loop / steps - giga
per call on one state is biased: run 1 found the giga time varies along the trajectory, 5.21 s at step 1 vs 4.75 s
on the final state).
Final latents (after the loop phase) are gathered over the cp group; rank 0 saves them with --save.

  scripts/magi2/run32.sh LOG scripts/magi2/loop.py --steps 100
"""
from __future__ import annotations

import os
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    ap.add_argument("--prompt", default="A red fox walks through fresh snow.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--synced-loop", type=int, default=0, help="1: also run the steps synced per part first")
    ap.add_argument("--n-giga", type=int, default=6)
    ap.add_argument("--n-samp", type=int, default=50)
    ap.add_argument("--n-sync", type=int, default=4)
    ap.add_argument("--save", default="", help="rank 0: final latents (video, audio) to this .pt")
    ap.add_argument("--inspect", default="", help="rank 0 only: runtime device profile (session NTFF) into DIR")
    args = ap.parse_args()
    if args.inspect and int(os.environ.get("RANK", "0")) == 0:
        os.environ.update(NEURON_RT_INSPECT_ENABLE="1", NEURON_RT_INSPECT_DEVICE_PROFILE="session",
                          NEURON_RT_INSPECT_SYSTEM_PROFILE="0", NEURON_RT_INSPECT_OUTPUT_DIR=args.inspect)

    from difflet.backends.neuron.magi2.pipeline import Magi2NeuronPipeline, draw_noise
    from difflet.backends.neuron.magi2.text_encoder import NeuronMagi2TextEncoderApplication
    from difflet.backends.neuron.ops_impl import parallel_mesh
    from difflet.backends.neuron.ops_impl.collectives import get_cfg_group, get_cp_group
    from difflet.backends.neuron.ops_impl.magi2.dit import Magi2GigaDiT
    from difflet.backends.registry import get_backend
    from difflet.models.magi2.layout import Magi2RowLayout
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    parallel = DiffletParallelConfig(cp_degree=16, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    def wait(t):
        return t.wait() if isinstance(t, fc.AsyncCollectiveTensor) else t

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 32, world
    cp = 16
    c, branch = rank % cp, rank // cp
    device = torch.device("neuron")
    sync = torch.neuron.synchronize
    T: dict = {}

    # ---------------------------------------------------------------- load (pipe.load without the decoders)
    pipe = Magi2NeuronPipeline(args.checkpoint, dit=None, parallel=parallel, exec_mode="compile")
    t0 = time.perf_counter()
    pipe.text = NeuronMagi2TextEncoderApplication(model_path=pipe.root / "text_encoder", parallel=parallel,
                                                  exec_mode="compile", device=device)
    pipe.text.load()
    T["text_load_s"] = time.perf_counter() - t0
    parallel_mesh.init_parallel_mesh(parallel.mesh_spec)
    t0 = time.perf_counter()
    pipe.load_sampler(get_cfg_group(), get_cp_group())
    T["sampler_load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dit = Magi2GigaDiT(args.checkpoint, device="neuron", timesteps=pipe.timesteps.cpu())
    dit.load(rank)
    sync()
    T["dit_load_s"] = time.perf_counter() - t0
    T.update({f"dit_{k}": v for k, v in dit.timings.items()})
    pipe.dit = dit

    # ---------------------------------------------------------------- request (generate steps 1-3)
    with torch.no_grad():
        t0 = time.perf_counter()
        context, context_null = pipe.text.encode_pair(args.prompt, None)
        sync()
        T["text_encode_s"] = time.perf_counter() - t0
        lengths = (int(context.shape[1]), int(context_null.shape[1]))
        layout = Magi2RowLayout(video=int(np.prod(pipe.video_shape[2:])), audio=pipe.audio_shape[1],
                                text=lengths[branch], rows=pipe.rows, cp=cp)
        seg = layout.seg(c).to(device)
        t0 = time.perf_counter()
        video_noise, audio_noise = draw_noise(args.seed, pipe.video_shape, pipe.audio_shape)
        x_noise = layout.pack(video_noise, audio_noise)[c].to(device)
        sync()
        T["noise_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        dit.prepare(context if branch == 0 else context_null, layout, rank)
        sync()
        T["dit_prepare_s"] = time.perf_counter() - t0
        ts, ks = pipe.timesteps, pipe.coeffs

        def fresh():
            x = x_noise.clone()
            return x, torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)

        # ------------------------------------------------------------ warmup (compiles)
        x, last, m1, m2 = fresh()
        warm = []
        for i in range(args.warmup):
            t0 = time.perf_counter()
            v = dit(x, ts[i], i)
            sync()
            t1 = time.perf_counter()
            x, last, m1, m2 = pipe.step(x, last, m1, m2, v, seg, ks[i])
            sync()
            warm.append((round(t1 - t0, 3), round(time.perf_counter() - t1, 3)))
        T["warmup_dit_sampler_s"] = warm

        # ------------------------------------------------------------ synced loop (per-step giga / sampler times)
        xs_final = None
        if args.synced_loop:
            x, last, m1, m2 = fresh()
            sync()
            dist.barrier()
            gs, ss = [], []
            t0 = time.perf_counter()
            for i in range(args.steps):
                ta = time.perf_counter()
                v = dit(x, ts[i], i)
                sync()
                tb = time.perf_counter()
                x, last, m1, m2 = pipe.step(x, last, m1, m2, v, seg, ks[i])
                sync()
                gs.append(tb - ta)
                ss.append(time.perf_counter() - tb)
            T["synced_loop_s"] = time.perf_counter() - t0
            T["synced_giga_sum_s"] = sum(gs)
            T["synced_sampler_sum_s"] = sum(ss)
            T["synced_giga_step_ms"] = [round(g * 1e3, 1) for g in gs]
            T["synced_sampler_step_ms"] = [round(g * 1e3, 2) for g in ss]
            xs_final = x

        # ------------------------------------------------------------ the loop (as generate)
        x, last, m1, m2 = fresh()
        sync()
        dist.barrier()
        enq = []
        t0 = time.perf_counter()
        for i in range(args.steps):
            v = dit(x, ts[i], i)
            x, last, m1, m2 = pipe.step(x, last, m1, m2, v, seg, ks[i])
            enq.append(time.perf_counter() - t0)
        sync()
        loop_s = time.perf_counter() - t0
        T["loop_s"] = loop_s
        T["loop_per_step_s"] = loop_s / args.steps
        T["enqueue_s_first5"] = [round(e, 4) for e in enq[:5]]
        T["enqueue_s_last"] = round(enq[-1], 3)
        x_final = x
        if xs_final is not None:  # same trajectory, synced vs queued: bitwise equal?
            T["synced_vs_queued_equal"] = bool(torch.equal(xs_final.cpu(), x_final.cpu()))
            T["overhead_vs_synced_giga_per_step_s"] = (loop_s - T["synced_giga_sum_s"]) / args.steps

        # final latents and their stats (every rank: this branch's slice)
        rows = wait(fc.all_gather_single(x_final.contiguous(), 0, pipe.cp_group))
        video_lat, audio_lat = layout.unpack(rows.reshape(cp, pipe.rows, -1), pipe.video_shape[2:])
        vl, al = video_lat.float().cpu(), audio_lat.float().cpu()
        T["latent_video_std_mean"] = [float(vl.std()), float(vl.mean())]
        T["latent_audio_std_mean"] = [float(al.std()), float(al.mean())]
        T["latent_finite"] = bool(torch.isfinite(vl).all() and torch.isfinite(al).all())
        if rank == 0 and args.save:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"video": vl, "audio": al, "prompt": args.prompt, "seed": args.seed,
                        "steps": args.steps, "text_lengths": lengths}, args.save)
        # cond and uncond ranks hold the same state (bit-identical by construction)
        pair = wait(fc.all_gather_single(x_final.contiguous(), 0, pipe.cfg_group))
        T["cfg_pair_state_equal"] = bool(torch.equal(pair[:pipe.rows].cpu(), pair[pipe.rows:].cpu()))

        # ------------------------------------------------------------ the giga call alone
        sync()
        dist.barrier()
        t0 = time.perf_counter()
        for j in range(args.n_giga):
            v = dit(x, ts[j], j)
        sync()
        T["giga_per_call_s"] = (time.perf_counter() - t0) / args.n_giga

        # ------------------------------------------------------------ the sampler graph alone
        xs, ls, a1, a2 = x, last, m1, m2
        sync()
        dist.barrier()
        t0 = time.perf_counter()
        for j in range(args.n_samp):
            xs, ls, a1, a2 = pipe.step(x, last, m1, m2, v, seg, ks[j])
        sync()
        T["sampler_per_call_s"] = (time.perf_counter() - t0) / args.n_samp

        # ------------------------------------------------------------ synced steps
        sy = []
        for j in range(args.n_sync):
            sync()
            t0 = time.perf_counter()
            v = dit(x, ts[j], j)
            sync()
            t1 = time.perf_counter()
            xs, ls, a1, a2 = pipe.step(x, last, m1, m2, v, seg, ks[j])
            sync()
            sy.append((t1 - t0, time.perf_counter() - t1))
        T["synced_dit_s"] = [round(a, 4) for a, _ in sy]
        T["synced_sampler_s"] = [round(b, 4) for _, b in sy]

    T["overhead_per_step_s"] = T["loop_per_step_s"] - T["giga_per_call_s"]
    T["text_lengths"] = lengths
    T["text_timings"] = {k: round(v, 4) for k, v in pipe.text.timings.items()}
    # every rank's loop / giga time (they wait for each other in the collectives; report the spread)
    st = torch.tensor([[T["loop_s"], T["giga_per_call_s"], T["sampler_per_call_s"],
                        float(T["latent_finite"]), float(T["cfg_pair_state_equal"])]], device=device)
    st = wait(fc.all_gather_single(st.contiguous(), 0, dist.group.WORLD)).cpu()
    if rank == 0:
        out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in T.items()}
        out["all_ranks"] = {"loop_s_minmax": [float(st[:, 0].min()), float(st[:, 0].max())],
                            "giga_minmax": [float(st[:, 1].min()), float(st[:, 1].max())],
                            "sampler_minmax": [float(st[:, 2].min()), float(st[:, 2].max())],
                            "latent_finite": bool(st[:, 3].min() == 1),
                            "cfg_pair_state_equal": bool(st[:, 4].min() == 1)}
        out["synced_dit_median_s"] = round(statistics.median(T["synced_dit_s"]), 4) if sy else None
        print("RESULT " + json.dumps(out, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
