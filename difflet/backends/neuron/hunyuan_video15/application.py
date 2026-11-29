"""HunyuanVideo 1.5 text-to-video as one resident application per rank on the native neuron
backend: the three stages of ``difflet generate`` (``difflet/cli/orchestrators/hunyuan_video_15.py``)
in the rank processes ``difflet serve`` keeps loaded.

* Text: diffusers' ``HunyuanVideo15Pipeline.encode_prompt`` (Qwen2.5-VL and ByT5, bf16) on rank 0's
  host, as the encode stage; every rank receives the prompt's and the negative prompt's embeddings
  by broadcast, in the DiT's dtype (the denoiser casts them to it anyway; masks are 0/1).
* DiT: ``TorchNeuronHunyuanVideo15Pipeline``, the transformer stage's loop, on every rank of the
  TP x CFG x CP layout; every rank draws the same noise from its identically seeded generator.
* VAE: ``NeuronHunyuanVideo15VaeDecoderApplication``, the tiled bf16 decode, its tiles split over
  all the ranks through a CPU (gloo) group, bit-identical to one core; the video on rank 0.

The VAE runs eager, and a multi-rank eager decode cannot compile its kernels on a cold cache (the
CLI builds them on one core first, ``_warm_vae_kernels``). Load does the same in-process: rank 0
warms the one-core decode (compiling the kernels into the NEFF cache) while the other ranks wait,
then every rank warms the tile-parallel decode, which only loads them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from difflet.backends.neuron.core.distributed import collective_phase, is_rank0, rank0_call, world_info
from difflet.backends.neuron.core.model_application import broadcast_from_rank0, intra_op_threads
from difflet.backends.neuron.hunyuan_video15.pipeline import TorchNeuronHunyuanVideo15Pipeline
from difflet.backends.neuron.hunyuan_video15.vae import NeuronHunyuanVideo15VaeDecoderApplication

_EMBED_NAMES = ("prompt_embeds", "prompt_embeds_mask", "prompt_embeds_2", "prompt_embeds_mask_2")


@dataclass
class HunyuanVideo15Output:
    #: ``[B, C, F, H, W]`` in [-1, 1] on the host, fp32, on rank 0; None on the other ranks and
    #: for ``output_type="latent"``.
    frames: torch.Tensor | None
    latents: torch.Tensor


class TorchNeuronHunyuanVideo15Application:
    """``load()``, then ``__call__(prompt=..., negative_prompt=..., num_inference_steps=...,
    guidance_scale=..., generator=...)``. ``shape`` is the static ``height``/``width``/
    ``num_frames``; ``guidance_scale`` defaults to the snapshot guider's (6.0). The TeaCache and
    MXFP8 options are the transformer stage's (``TorchNeuronHunyuanVideo15Pipeline``)."""

    def __init__(self, *, model_path: str, parallel, dtype: Any, shape: dict[str, int | None],
                 guidance_scale: float | None = None, exec_mode: str | None = None,
                 teacache_cadence: int | None = None, teacache_online_delta_alpha: float | None = None,
                 quant=None, quant_checkpoint: str | None = None, encoder_threads: int = 12,
                 vae_tile_size: int = 128, device: str = "neuron") -> None:
        self.model_path = str(model_path)
        self.dtype = dtype
        self.device = torch.device(device)
        self.encoder_threads = int(encoder_threads)
        height, width, frames = int(shape["height"]), int(shape["width"]), int(shape["num_frames"])
        self.denoiser = TorchNeuronHunyuanVideo15Pipeline(
            model_path=self.model_path, parallel=parallel, height=height, width=width,
            num_frames=frames, dtype=dtype, exec_mode=exec_mode, device=device,
            guidance_scale=guidance_scale, teacache_cadence=teacache_cadence,
            teacache_online_delta_alpha=teacache_online_delta_alpha, quant=quant,
            quant_checkpoint=quant_checkpoint)
        #: The layout's guidance scale; None runs one conditional pass per step.
        self.default_guidance_scale = self.denoiser.guidance_scale
        self.vae = NeuronHunyuanVideo15VaeDecoderApplication(
            model_path=os.path.join(self.model_path, "vae"), height=height, width=width,
            num_frames=frames, tile_size=vae_tile_size, dtype=dtype, device=device)
        self._encoder = None  # rank 0's diffusers pipeline, text encoders only

    @property
    def phase_seconds(self) -> dict[str, float]:
        return {**{f"dit {k}": v for k, v in self.denoiser.dit.phase_seconds.items()},
                **{f"vae {k}": v for k, v in self.vae.phase_seconds.items()}}

    def load(self, compiled_path: str | None = None, skip_warmup: bool = False) -> None:
        del compiled_path  # the NEFFs live in the content-keyed compile cache
        self.denoiser.load(skip_warmup=skip_warmup)
        rank0_call(self._load_encoder, device=self.device, what="hv15 text encoder load")
        rank0_call(self.vae.load, skip_warmup=skip_warmup, device=self.device,
                   what="hv15 vae load and one-core warm-up")
        with collective_phase("hv15 vae load", device=self.device):
            if not is_rank0():
                self.vae.load(skip_warmup=True)
        if world_info()[1] > 1:
            import torch.distributed as dist

            self.vae.group = dist.new_group(backend="gloo")  # every rank: a collective
            if not skip_warmup:  # the tile-parallel decode, from the kernels rank 0 built
                self.vae.decode(torch.zeros(self.vae.latent_shape, dtype=self.dtype))

    def _load_encoder(self) -> None:
        from diffusers import HunyuanVideo15Pipeline

        # As the encode stage: the pipeline's __init__ reads vae.config, so the host VAE loads too
        # (bf16, unused here).
        self._encoder = HunyuanVideo15Pipeline.from_pretrained(
            self.model_path, transformer=None, torch_dtype=torch.bfloat16)

    def _encode_on_rank0(self, prompt: str, negative_prompt: str | None, cfg: bool):
        with intra_op_threads(self.encoder_threads), torch.no_grad():
            texts = (prompt, negative_prompt or "") if cfg else (prompt,)
            out = []
            for text in texts:
                out += self._encoder.encode_prompt(prompt=text, device="cpu", dtype=torch.bfloat16)
        return [t.to(self.dtype) for t in out]

    def encode(self, prompt: str, negative_prompt: str | None, *, cfg: bool) -> dict[str, torch.Tensor]:
        """The denoiser's embedding kwargs on every rank (with the negative ones under CFG)."""
        encoded = rank0_call(self._encode_on_rank0, prompt, negative_prompt, cfg,
                             device=self.device, what="hv15 prompt encode")
        tensors = broadcast_from_rank0(encoded, 8 if cfg else 4, device=self.device)
        embeds = dict(zip(_EMBED_NAMES, tensors[:4]))
        if cfg:
            embeds |= {f"negative_{n}": t for n, t in zip(_EMBED_NAMES, tensors[4:])}
        return embeds

    @torch.no_grad()
    def __call__(self, *, prompt: str, negative_prompt: str | None = None,
                 num_inference_steps: int = 50, guidance_scale: float | None = None,
                 generator=None, output_type: str = "pt") -> HunyuanVideo15Output:
        if output_type not in ("pt", "latent"):
            raise ValueError(f"output_type must be 'pt' or 'latent', got {output_type!r}")
        scale = self.default_guidance_scale if guidance_scale is None else float(guidance_scale)
        cfg = scale is not None and scale > 1.0
        if self.denoiser.dit.cfg > 1 and not cfg:
            raise ValueError(f"guidance_scale={guidance_scale}: this layout runs CFG parallel, which "
                             "needs classifier-free guidance (guidance_scale > 1)")
        self.denoiser.guidance_scale = scale if cfg else None
        embeds = self.encode(prompt, negative_prompt, cfg=cfg)
        latents = self.denoiser(**embeds, num_inference_steps=int(num_inference_steps),
                                generator=generator)
        if output_type == "latent":
            return HunyuanVideo15Output(frames=None, latents=latents)
        video = self.vae.decode(latents)  # with a group, on rank 0 only
        # To the host first, then fp32 (as the vae stage): a device-side cast is an eager kernel
        # the warm-up never built.
        frames = None if video is None else video.cpu().float()
        return HunyuanVideo15Output(frames=frames, latents=latents)


__all__ = ["HunyuanVideo15Output", "TorchNeuronHunyuanVideo15Application"]
