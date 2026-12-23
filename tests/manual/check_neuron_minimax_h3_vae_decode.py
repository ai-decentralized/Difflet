"""Manual (Trainium): the MiniMax-H3 video VAE decode alone, on latents a server run dumped.

A server started with DIFFLET_H3_VAE_DUMP=<dir> saves its last request's final latents
(latents.pt) and decoded video (video.pt). This decodes those latents with
``decode_video_on_ranks``, the serving path's decode, and compares the video with the dumped
one, so a decoder change is timed and checked on fixed input in minutes, without the denoise:

  OMP_NUM_THREADS=$((192 / 8)) torchrun --nproc-per-node 8 \
      tests/manual/check_neuron_minimax_h3_vae_decode.py --dump DIR --dtype fp32 --shard 1

--shard 1 head-shards the decoder over all ranks (one tile group); --shard 0 puts the whole
decoder on every rank (one group per rank). DIFFLET_H3_VAE_BATCH sets tiles per call and
DIFFLET_H3_VAE_TIMING=1 prints the per-stage split. OMP_NUM_THREADS matters: torchrun sets 1
per rank, which slows the host stitch several-fold against serving (cores / ranks).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dump", required=True)
    p.add_argument("--model-id", default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--shard", type=int, choices=[0, 1], default=1)
    p.add_argument("--reps", type=int, default=3, help="decodes; the first is the warm-up")
    p.add_argument("--scratch", default=None, help="tile scratch dir (default: the tmp dir)")
    p.add_argument("--save", default=None, help="save rank 0's last video here (.pt)")
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    from difflet.backends import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    world = int(os.environ.get("WORLD_SIZE", "1"))
    parallel = DiffletParallelConfig(tp_degree=world)
    get_backend("neuron").prepare_runtime(parallel)

    from difflet.backends.neuron.core.distributed import world_info
    from difflet.backends.neuron.minimax_h3.vae import (
        DeviceTileDecoder,
        NeuronMiniMaxH3VideoVaeApplication,
        decode_video_on_ranks,
    )

    rank, world = world_info()
    model_dir = Path(snapshot_download(args.model_id, local_files_only=True))
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    start = time.perf_counter()
    app = NeuronMiniMaxH3VideoVaeApplication(model_path=str(model_dir / "vae"), parallel=parallel,
                                             dtype=dtype, tp_shard=bool(args.shard))
    app.load()
    decoder = DeviceTileDecoder(app)
    group, groups, writer = app.tile_groups(rank, world)
    if rank == 0:
        print(f"[h3-vae-bench] world {world}, {args.dtype}, shard {args.shard}: groups {groups}, "
              f"loaded in {time.perf_counter() - start:.1f}s, "
              f"{app.weight_bytes / 2**30:.2f} GiB/rank", flush=True)

    dump = Path(args.dump)
    saved = torch.load(dump / "latents.pt")
    latents = saved["latents"]
    cfg = app.vae_config
    for key in ("latents_mean", "latents_std", "clip_length", "token_drop"):
        if saved["cfg"].get(key) != cfg.get(key):
            raise SystemExit(f"dumped cfg[{key!r}] differs from this checkpoint's")
    reference = torch.load(dump / "video.pt") if rank == 0 else None
    scratch = args.scratch or os.path.join(os.environ.get("TMPDIR", "/tmp"), "h3-vae-bench")

    import torch.distributed as dist

    times = []
    video = None
    for rep in range(args.reps):
        if dist.is_initialized():
            dist.barrier()
        t0 = time.perf_counter()
        video = decode_video_on_ranks(decoder, latents, cfg, rank=group, world=groups,
                                      scratch_dir=scratch, device=app.device, writer=writer)
        times.append(time.perf_counter() - t0)
        if rank == 0:
            print(f"[h3-vae-bench] rep {rep}: decode {times[-1]:.2f}s", flush=True)

    if rank != 0:
        return
    measured = sorted(times[1:]) if len(times) > 1 else times
    median = measured[len(measured) // 2]
    ref = reference.float()
    out = video.float()
    if out.shape != ref.shape:
        raise SystemExit(f"shape {tuple(out.shape)} != reference {tuple(ref.shape)}")
    identical = torch.equal(out, ref)
    diff = (out - ref).abs()
    mse = diff.pow(2).mean().item()
    peak = (ref.max() - ref.min()).item()
    psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(peak**2 / mse)).item()
    print(f"[h3-vae-bench] RESULT world {world} {args.dtype} shard {args.shard}: decode median "
          f"{median:.2f}s over {len(measured)} (all: {', '.join(f'{t:.2f}' for t in times)}); "
          f"vs dumped video: bit-identical {identical}, max abs {diff.max().item():.3e}, "
          f"PSNR {psnr:.1f} dB (range {ref.min().item():.2f}..{ref.max().item():.2f})", flush=True)
    if args.save:
        torch.save(video, args.save)


if __name__ == "__main__":
    main()
