"""MAGI-2 decoders on the neuron device: parity vs the CPU golden decode, decode times, mux check.

Launch (32 ranks, one half trn2.48xlarge):

    NEURON_RT_VISIBLE_CORES=0-31 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    DIFFLET_COMPILE_CACHE=$MAGI2_WORK/cache \
    torchrun --nproc-per-node 32 scripts/magi2_decoders_device.py \
        --golden-video $MAGI2_WORK/video_parity_seed1234.pt \
        --golden-audio $MAGI2_WORK/audio_parity_seed1234.pt \
        --mux $MAGI2_WORK/device_decoders.mp4

Golden files (``scripts/magi2/golden/parity_decoders.py video|audio``): the seed-1234
latents and vllm-omni's CPU outputs (video bf16 ``[1, 3, 125, 512, 896]``, waveform ``[441000, 2]``).
Every rank decodes its latent row strip (``Magi2DeviceDecoders``, row halos over the 32 ranks)
twice (the first decode compiles); rank 0 also decodes the audio. Each rank writes its uint8 strip
into one shared host file (``/dev/shm``); rank 0 compares the frames and the waveform with the
golden ones, muxes the mp4 and checks it (125 frames, 25/2 fps, 44.1 kHz stereo). Rank 0 prints
one ``RESULT`` JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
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
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    ap.add_argument("--golden-video", default=os.path.join(os.environ.get("MAGI2_WORK", "magi2_work"), "video_parity_seed1234.pt"))
    ap.add_argument("--golden-audio", default=os.path.join(os.environ.get("MAGI2_WORK", "magi2_work"), "audio_parity_seed1234.pt"))
    ap.add_argument("--exec-mode", default="compile", choices=["compile", "eager"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--mux", default="")
    args = ap.parse_args()

    from difflet.backends.neuron.magi2.decoders import Magi2DeviceDecoders, resample_audio
    from difflet.backends.registry import get_backend
    from difflet.models.magi2.turbo_vae import video_to_uint8
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    world = int(os.environ.get("WORLD_SIZE", "1"))
    parallel = DiffletParallelConfig(cp_degree=world // 2, cfg_parallel_enabled=True) if world > 1 else None
    get_backend("neuron").prepare_runtime(parallel)
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    rank = dist.get_rank() if dist.is_initialized() else 0
    golden_v = torch.load(args.golden_video)
    latent = golden_v["latent"]
    golden_a = torch.load(args.golden_audio) if rank == 0 else None

    dec = Magi2DeviceDecoders(args.checkpoint, exec_mode=args.exec_mode)
    dec.load()
    times, audio_times = [], []
    for _ in range(max(1, args.repeats)):
        t = time.perf_counter()
        strip = dec.decode_video(latent)
        times.append(time.perf_counter() - t)
        if rank == 0:
            t = time.perf_counter()
            raw = dec.decode_audio(golden_a["latent"])
            audio_times.append(time.perf_counter() - t)

    frames_n, rows, width = strip.shape[0], strip.shape[1], strip.shape[2]
    path = f"/dev/shm/magi2_io_frames_{os.environ.get('TORCHELASTIC_RUN_ID', 'run')}.u8"
    shape = (frames_n, rows * dec.world, width, 3)
    if rank == 0:
        np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=shape).flush()
    done = torch.ones(1, device="neuron")
    if dist.is_initialized():  # file exists before anyone writes into it
        done = fc.all_reduce(done, "sum", dist.group.WORLD)
        done = done.wait() if isinstance(done, fc.AsyncCollectiveTensor) else done
        torch.neuron.synchronize()
    mm = np.load(path, mmap_mode="r+")
    mm[:, rank * rows:(rank + 1) * rows] = strip.numpy()
    mm.flush()
    del mm
    if dist.is_initialized():  # every strip written
        done = fc.all_reduce(torch.ones(1, device="neuron"), "sum", dist.group.WORLD)
        done = done.wait() if isinstance(done, fc.AsyncCollectiveTensor) else done
        float(done.cpu()[0])

    if rank == 0:
        frames = torch.from_numpy(np.load(path))
        ref = video_to_uint8(golden_v["ref_video_bf16"])
        d = (frames.int() - ref.int()).abs()
        wave = resample_audio(raw)
        ref_wave = golden_a["ref_waveform"].float()
        result = {
            "world": dec.world, "exec_mode": args.exec_mode, "load_s": round(dec.timings["load_s"], 1),
            "video_decode_s": [round(x, 3) for x in times], "audio_decode_s": [round(x, 3) for x in audio_times],
            "frames": list(frames.shape), "uint8_equal": bool(torch.equal(frames, ref)),
            "uint8_max_abs": int(d.max()), "uint8_frac_diff": float((d > 0).float().mean()),
            "uint8_mean_abs": float(d.float().mean()),
            "audio_shape": list(wave.shape), "audio_max_abs": float((wave - ref_wave).abs().max()),
        }
        if args.mux:
            from difflet.models.magi2.media import check_magi2_mp4, write_magi2_mp4

            t = time.perf_counter()
            write_magi2_mp4(args.mux, frames, wave)
            result["mux_s"] = round(time.perf_counter() - t, 2)
            result["mp4"] = check_magi2_mp4(args.mux)
        print("RESULT " + json.dumps(result, default=str), flush=True)
        os.unlink(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
