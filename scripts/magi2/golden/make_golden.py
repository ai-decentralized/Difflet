"""CPU golden tensors for the MAGI-2 Preview DiT from vllm-omni's reference implementation.

The model code is vllm-omni's (Apache-2.0), importable without vllm from $MAGI2_VLLM_OMNI_SHIM (vllm framework
imports shimmed; not part of this repo);
this harness only (a) streams the 40 layers one at a time from the real checkpoint (build,
load, run, free) so a full-size model never sits in host memory, and (b) records every
layer's output. The forward glue below calls the reference modules in exactly the order of
``Magi2PreviewTransformer.forward`` / ``Magi2TransformerBlock.forward``.

Usage (CPU only):
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$MAGI2_VLLM_OMNI_SHIM \
    python scripts/magi2/golden/make_golden.py --dtype bf16 --out golden/bf16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.environ.get("MAGI2_VLLM_OMNI_SHIM", ""))  # vllm-omni model code, importable without vllm

from safetensors import safe_open  # noqa: E402

from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2PreviewConfig  # noqa: E402
from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher  # noqa: E402
from vllm_omni.diffusion.models.magi2.modeling_magi2 import (  # noqa: E402
    Magi2MultiHeadMoELayer,
    Magi2PostAdapter,
    Magi2PreAdapter,
    Magi2TransformerLayer,
    Modality,
)
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE  # noqa: E402
from vllm_omni.diffusion.models.magi2.parallel import Magi2SequenceDispatcher  # noqa: E402
from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy  # noqa: E402
from vllm_omni.diffusion.models.magi2.sampler_magi2 import (  # noqa: E402
    CFGConfig,
    Magi2PreviewSampler,
    build_magi2_preview_schedulers,
)

CKPT = os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "preview")


class Ckpt:
    def __init__(self, root: str):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]

    def load_into(self, module: torch.nn.Module, prefix: str) -> None:
        """Strict load of ``prefix``* checkpoint tensors into ``module`` (the reference
        ``load_weights`` semantics: copy with a cast to the parameter dtype; the router's
        selection bias is ``expert_bias_ema`` (MAGI2_ROUTER_BIAS_SOURCE default))."""
        targets = module.state_dict(keep_vars=True)
        loaded = set()
        by_file: dict[str, list[str]] = {}
        for key, fname in self.map.items():
            if key.startswith(prefix):
                by_file.setdefault(fname, []).append(key)
        for fname, keys in by_file.items():
            with safe_open(os.path.join(self.root, fname), framework="pt") as f:
                for key in keys:
                    name = key[len(prefix):]
                    if name not in targets:
                        raise ValueError(f"unexpected checkpoint key {key}")
                    t = f.get_tensor(key)
                    tgt = targets[name]
                    if tuple(tgt.shape) != tuple(t.shape):
                        raise ValueError(f"{key}: {tuple(t.shape)} vs {tuple(tgt.shape)}")
                    with torch.no_grad():
                        tgt.copy_(t.to(tgt.dtype))
                    loaded.add(name)
        for mname, m in module.named_modules():
            if isinstance(m, Magi2MultiHeadMoE):
                with torch.no_grad():
                    m.router.expert_bias.copy_(m.router.expert_bias_ema)
                loaded.add(f"{mname}.router.expert_bias".lstrip("."))
        missing = set(targets) - loaded
        if missing:
            raise ValueError(f"missing {sorted(missing)[:8]}")


def build(cls, *args):
    with torch.device("meta"):
        m = cls(*args)
    return m.to_empty(device="cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--frames", type=int, default=4, help="latent frames")
    p.add_argument("--height", type=int, default=256, help="pixels (272p = 448x256)")
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--audio", type=int, default=32, help="audio latent tokens")
    p.add_argument("--txt-cond", type=int, default=40)
    p.add_argument("--txt-uncond", type=int, default=29)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step-index", type=int, default=5, help="scheduler step whose t is used")
    p.add_argument("--layers", type=int, default=40, help="run only the first N layers (debug)")
    p.add_argument("--threads", type=int, default=48)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    (out / "layers").mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    config = Magi2PreviewConfig(params_dtype=dtype)
    ckpt = Ckpt(CKPT)

    # ---------------- inputs (pipeline conventions: fp32 noise, bf16 text features)
    g = torch.Generator().manual_seed(args.seed)
    lh, lw = args.height // 16, args.width // 16
    latent = torch.randn(1, 48, args.frames, lh, lw, generator=g, dtype=torch.float32)
    audio_latent = torch.randn(1, args.audio, 64, generator=g, dtype=torch.float32)
    txt = torch.randn(1, args.txt_cond, 5120, generator=g, dtype=torch.float32).to(torch.bfloat16)
    null_txt = torch.randn(1, args.txt_uncond, 5120, generator=g, dtype=torch.float32).to(torch.bfloat16)
    vs, aus = build_magi2_preview_schedulers(100, device="cpu", shift=7.0)
    t = vs.timesteps[args.step_index]
    sampler = Magi2PreviewSampler(model=None, data_proxy=Magi2DataProxy())
    cfg = CFGConfig(video_txt_guidance_scale=5.0, audio_txt_guidance_scale=7.0)
    mi = sampler.prepare_model_input(
        latent=latent, audio_latent=audio_latent, txt_feat=txt, null_txt_feat=null_txt,
        ref_audio_feat=torch.zeros(1, 0, 64), ref_video_feat=None, t=t, cfg_config=cfg)
    packed = sampler.data_proxy.process_input(mi)
    x, coords, modality, varlen, time_seq = packed.model_args
    torch.save({
        "latent": latent, "audio_latent": audio_latent, "txt_feat": txt, "null_txt_feat": null_txt,
        "t": t, "step_index": args.step_index, "token_sequence": x, "coords_mapping": coords,
        "modality_mapping": modality, "cu_seqlens": varlen.cu_seqlens_q, "time_token_sequence": time_seq,
        "args": vars(args),
    }, out / "inputs.pt")
    print(f"tokens={x.shape[0]} cu_seqlens={varlen.cu_seqlens_q.tolist()} t={int(t)}", flush=True)

    # ---------------- the reference forward, layers streamed
    with torch.no_grad():
        pre = build(Magi2PreAdapter, config)
        ckpt.load_into(pre, "pre_adapter.")
        post = build(Magi2PostAdapter, config)
        ckpt.load_into(post, "post_adapter.")

        # == Magi2PreviewTransformer.forward ==
        dispatcher = Magi2SequenceDispatcher()
        x = dispatcher.dispatch(x)
        coords = dispatcher.dispatch(coords)
        modality = dispatcher.dispatch(modality)
        time_seq = dispatcher.dispatch(time_seq)
        cp_split_sizes = dispatcher.split_sizes
        rope = pre.rope(coords)
        time_mask = modality == int(Modality.TIME)
        modality = torch.where(time_mask, int(Modality.TEXT), modality)
        md = ModalityDispatcher(modality, 3)
        vi = torch.nonzero(modality == int(Modality.VIDEO)).flatten()
        ai = torch.nonzero(modality == int(Modality.AUDIO)).flatten()
        ti = torch.nonzero(modality == int(Modality.TEXT)).flatten()
        h = pre(x, vi, ai, ti)
        if time_seq is not None and time_seq.shape[-1] > 0:
            h[:, : time_seq.shape[-1]] = time_seq.to(h.dtype)
        torch.save({"rope": rope, "pre_adapter": h.clone()}, out / "pre.pt")

        # == Magi2TransformerBlock.forward, one layer resident at a time ==
        h = md.permute(h)
        timings = []
        for i in range(args.layers):
            t0 = time.time()
            layer = build(Magi2TransformerLayer, config, i)
            ckpt.load_into(layer, f"block.layers.{i}.")
            t1 = time.time()
            h = layer(h, rope, varlen, md, cp_split_sizes)
            t2 = time.time()
            torch.save(md.inverse_permute(h).clone(), out / "layers" / f"{i:02d}.pt")
            kind = "moe" if isinstance(layer.mlp, Magi2MultiHeadMoELayer) else "dense"
            timings.append((i, kind, round(t1 - t0, 1), round(t2 - t1, 1)))
            print(f"layer {i:2d} {kind:5s} load {t1 - t0:6.1f}s run {t2 - t1:6.1f}s "
                  f"absmax {h.float().abs().max().item():.3e}", flush=True)
            del layer
        h = md.inverse_permute(h)
        output = post(h, vi, ai)
        output = dispatcher.undispatch(output)

        video, audio = packed.output_layout.depack_token_sequence(output)
        cfg_video, cfg_audio = sampler.cfg_velocity((video, audio), 5.0, 7.0, cfg, latent, audio_latent)
        next_latent = vs.step(cfg_video, t, latent, return_dict=False)[0]
        next_audio = aus.step(cfg_audio, t, audio_latent, return_dict=False)[0]
        torch.save({
            "output": output, "video": video, "audio": audio, "cfg_video": cfg_video,
            "cfg_audio": cfg_audio, "next_latent": next_latent, "next_audio": next_audio,
            "timings": timings,
        }, out / "output.pt")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
