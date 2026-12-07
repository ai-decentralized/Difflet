"""Decode the 100-step loop's latents on the device (Magi2DeviceDecoders) and mux the mp4.

32 ranks on 32 LNC2 cores (half a trn2.48xlarge). Same decode path as Magi2NeuronPipeline.generate (io): every rank
decodes its TurboVAE latent row strip (row halos over the 32 ranks), rank 0 also runs the Oobleck audio decoder,
the uint8 strips meet in one /dev/shm array (gather_strips_on_host), rank 0 resamples the audio to 44.1 kHz on the
host and muxes the mp4 (write_magi2_mp4), then checks it (125 frames, 25/2 fps, 44.1 kHz stereo) and writes three
frames read back from the mp4 (first, middle, last) as PNG next to it. --repeats decodes (the first compiles);
rank 0 prints one RESULT JSON line with per-part times of every repeat.

  scripts/magi2/run32.sh LOG scripts/magi2/decode.py \
      --latents $MAGI2_WORK/loop/latents.pt --out $MAGI2_WORK/out/magi2.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

WORK = Path(os.environ.get("MAGI2_WORK", "magi2_work"))  # goldens, runs, logs (MAGI2_WORK)
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    ap.add_argument("--latents", default=str(WORK / "loop" / "latents.pt"))
    ap.add_argument("--out", default=str(WORK / "out" / "magi2.mp4"))
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    from difflet.backends.neuron.magi2.decoders import Magi2DeviceDecoders, resample_audio
    from difflet.backends.neuron.magi2.pipeline import gather_strips_on_host
    from difflet.backends.registry import get_backend
    from difflet.models.magi2.media import check_magi2_mp4, probe_mp4, write_magi2_mp4
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    parallel = DiffletParallelConfig(cp_degree=16, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    def wait(t):
        return t.wait() if isinstance(t, fc.AsyncCollectiveTensor) else t

    def barrier():
        float(wait(fc.all_reduce(torch.ones(1, device="neuron"), "sum", dist.group.WORLD)).cpu()[0])

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 32, world
    lat = torch.load(args.latents)
    video_latent, audio_latent = lat["video"], lat["audio"]  # [1, 48, 32, 32, 56], [1, 250, 64] fp32 (host)

    t0 = time.perf_counter()
    dec = Magi2DeviceDecoders(args.checkpoint, exec_mode="compile")
    dec.load()
    load_s = time.perf_counter() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for rep in range(max(1, args.repeats)):
        T: dict = {}
        barrier()
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        strip = dec.decode_video(video_latent)
        T["video_decode_s"] = time.perf_counter() - t0
        raw = None
        if rank == dec.audio_rank:
            t0 = time.perf_counter()
            raw = dec.decode_audio(audio_latent)
            T["audio_decode_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        frames = gather_strips_on_host(strip, rank, world, f"/dev/shm/magi2_dit_frames_{rep}.npy", barrier)
        T["gather_frames_s"] = time.perf_counter() - t0
        if rank == 0:
            t0 = time.perf_counter()
            wave = resample_audio(raw)
            T["resample_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            write_magi2_mp4(out, torch.from_numpy(frames), wave)
            T["mux_s"] = time.perf_counter() - t0
        T["total_s"] = time.perf_counter() - t_all
        # every rank's video decode time (the slowest strip sets the pace)
        vt = wait(fc.all_gather_single(torch.tensor([T["video_decode_s"]], device="neuron"), 0,
                                       dist.group.WORLD)).cpu()
        T["video_decode_minmax_s"] = [float(vt.min()), float(vt.max())]
        runs.append(T)

    if rank == 0:
        import av
        from PIL import Image

        info = check_magi2_mp4(out)
        probe = probe_mp4(out)
        stats = {"frames_shape": list(frames.shape), "frames_mean": float(frames.mean()),
                 "frames_std": float(frames.std()), "wave_shape": list(wave.shape),
                 "wave_rms": float(wave.float().pow(2).mean().sqrt()), "wave_absmax": float(wave.abs().max())}
        # three frames read back from the mp4
        n = info["video"]["nb_frames"]
        want = {0: "first", n // 2: "middle", n - 1: "last"}
        pngs = []
        with av.open(str(out)) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in want:
                    p = out.with_name(f"{out.stem}_{want[i]}_f{i:03d}.png")
                    Image.fromarray(fr.to_ndarray(format="rgb24")).save(p)
                    pngs.append(str(p))
        r = {"load_s": round(load_s, 1), "dec_timings": {k: round(v, 3) for k, v in dec.timings.items()},
             "runs": [{k: (round(v, 3) if isinstance(v, float) else
                           [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in T.items()}
                      for T in runs],
             "mp4": str(out), "mp4_bytes": out.stat().st_size, "probe": probe, "pngs": pngs, **stats,
             "latents": args.latents, "prompt": lat.get("prompt"), "seed": lat.get("seed")}
        print("RESULT " + json.dumps(r, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
