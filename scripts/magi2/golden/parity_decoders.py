"""Parity + host timing: Difflet MAGI-2 decoders vs the vllm-omni reference, on CPU.

usage: parity_decoders.py {audio|video|video_chunk} [threads]
"""
import os
import sys
import time

import torch

import refload
from difflet.models.magi2.audio_decoder import Magi2AudioDecoder
from difflet.models.magi2.turbo_vae import Magi2TurboVAEDecoder, video_to_uint8

ROOT = os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview")
WORK = os.environ.get("MAGI2_WORK", "magi2_work")
what = sys.argv[1]
if len(sys.argv) > 2:
    torch.set_num_threads(int(sys.argv[2]))
print("threads", torch.get_num_threads(), flush=True)


def stats(name, a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    print(f"{name}: shape={tuple(a.shape)} max_abs={d.max().item():.3e} mean_abs={d.mean().item():.3e} "
          f"ref_absmax={b.abs().max().item():.3f} cos={cos:.8f} equal={torch.equal(a, b)}", flush=True)


if what == "audio":
    g = torch.Generator().manual_seed(1234)
    lat = torch.randn(1, 250, 64, generator=g)
    ref_mod = refload.audio_decoder()
    t0 = time.perf_counter(); ref = ref_mod.Magi2AudioDecoder(f"{ROOT}/stable-audio-open-1.0"); print(f"ref load {time.perf_counter()-t0:.2f}s")
    t0 = time.perf_counter(); mine = Magi2AudioDecoder(f"{ROOT}/stable-audio-open-1.0"); print(f"mine load {time.perf_counter()-t0:.2f}s")
    from scipy.signal import resample
    for rep in range(2):
        t0 = time.perf_counter()
        wav = ref.decode(lat.transpose(1, 2))
        a = wav.squeeze(0).transpose(0, 1).float().cpu().numpy()
        t1 = time.perf_counter()
        ref_out = torch.from_numpy(resample(a, int(a.shape[0] * 441 / 512)))
        t2 = time.perf_counter()
        print(f"ref rep{rep}: oobleck {t1-t0:.2f}s resample {t2-t1:.2f}s", flush=True)
    for rep in range(2):
        t0 = time.perf_counter(); raw = mine.decode(lat.transpose(1, 2)); t1 = time.perf_counter()
        out = mine.decode_to_waveform(lat); t2 = time.perf_counter()
        print(f"mine rep{rep}: oobleck {t1-t0:.2f}s full {t2-t1:.2f}s", flush=True)
    stats("oobleck raw", raw, wav)
    stats("waveform 44.1k", out, ref_out)
    torch.save({"latent": lat, "ref_waveform": ref_out}, os.path.join(WORK, "audio_parity_seed1234.pt"))

elif what in ("video", "video_chunk"):
    g = torch.Generator().manual_seed(1234)
    lat = torch.randn(1, 48, 32, 32, 56, generator=g)
    dtype = torch.bfloat16
    ref_mod = refload.turbo_vae()
    cfg = f"{ROOT}/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
    ckpt = f"{ROOT}/turbo_vae/checkpoint.ckpt"
    t0 = time.perf_counter(); ref = ref_mod.Magi2TurboVAEDecoder(cfg, ckpt, dtype=dtype); print(f"ref load {time.perf_counter()-t0:.2f}s", flush=True)
    t0 = time.perf_counter(); mine = Magi2TurboVAEDecoder(cfg, ckpt, dtype=dtype); print(f"mine load {time.perf_counter()-t0:.2f}s", flush=True)
    if what == "video_chunk":
        z, pad = mine.prepare_latent(lat.to(dtype))
        _, plan = mine.chunk_plan(32)
        left, right, first, cl, cr = plan[1]
        zc = z[:, :, left:right]
        with torch.inference_mode():
            from torch.utils.flop_counter import FlopCounterMode
            fc = FlopCounterMode(display=False)
            t0 = time.perf_counter()
            with fc:
                a = mine.decoder(zc, is_first_chunk=False)
            t_mine = time.perf_counter() - t0
            t0 = time.perf_counter()
            b = ref.decoder(zc, is_first_chunk=False)
            t_ref = time.perf_counter() - t0
        print(f"chunk {tuple(zc.shape)} -> {tuple(a.shape)}: mine {t_mine:.2f}s ref {t_ref:.2f}s, "
              f"{fc.get_total_flops()/1e12:.1f} TFLOP/chunk, plan={plan}", flush=True)
        stats("turbo chunk", a, b)
    else:
        for rep in range(1):
            t0 = time.perf_counter()
            ref_video = ref.decode(lat.to(dtype), output_offload=True)
            print(f"ref decode {time.perf_counter()-t0:.2f}s {tuple(ref_video.shape)}", flush=True)
        t0 = time.perf_counter()
        video = mine.decode(lat.to(dtype), output_offload=True)
        print(f"mine decode {time.perf_counter()-t0:.2f}s {tuple(video.shape)}", flush=True)
        stats("turbo video", video, ref_video)
        ref_u8 = (ref_video[0].float().mul_(0.5).add_(0.5).clamp_(0, 1)).permute(1, 2, 3, 0).mul_(255).byte()
        mine_u8 = video_to_uint8(video)
        print("uint8 equal:", torch.equal(ref_u8, mine_u8), flush=True)
        torch.save({"latent": lat, "ref_video_bf16": ref_video}, os.path.join(WORK, "video_parity_seed1234.pt"))
