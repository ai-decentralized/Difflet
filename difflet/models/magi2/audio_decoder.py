"""MAGI-2's audio decoder: Stable Audio Open 1.0's Oobleck VAE decoder. Backend-neutral.

A port of vLLM-Omni's ``vllm_omni/diffusion/models/magi2/audio_decoder.py`` (Apache-2.0, adapted
from SandAI's MAGI-2 Preview): diffusers' ``AutoencoderOobleck`` decoder with the checkpoint's
``pretransform.model.decoder.*`` keys renamed, run in fp32.

Then the pipeline's ``_decode_audio`` post-processing: the DiT emits 25 latent frames/s while
Oobleck's native rate is 44100/2048, so the ``[1, 2, 2048 * n]`` waveform is Fourier-resampled by
441/512 (``scipy.signal.resample`` along time; reproduced here with ``torch.fft`` so the model
code needs no SciPy). 540p, 10 s: ``[1, 250, 64]`` latent -> 512,000 samples -> 441,000 samples
of stereo 44.1 kHz, returned as ``[441000, 2]`` float32 (the reference's numpy layout).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_CHECKPOINT_PREFIX = "pretransform.model.decoder."
_BLOCK_COMPONENTS = {0: "snake1", 1: "conv_t1"}
_RESIDUAL_COMPONENTS = {0: "snake1", 1: "conv1", 2: "snake2", 3: "conv2"}


def convert_stable_audio_decoder_key(key: str) -> str | None:
    """One Stable Audio decoder key in diffusers' Oobleck decoder naming (``None``: not decoder)."""
    if not key.startswith(_CHECKPOINT_PREFIX):
        return None
    parts = key[len(_CHECKPOINT_PREFIX) :].split(".")
    if len(parts) < 3 or parts[0] != "layers":
        raise ValueError(f"unsupported Stable Audio decoder key: {key}")
    layer = int(parts[1])
    tail = parts[2:]
    if layer == 0 and len(tail) == 1:
        return f"conv1.{tail[0]}"
    if 1 <= layer <= 5:
        block = layer - 1
        if len(tail) == 3 and tail[0] == "layers":
            return f"block.{block}.{_BLOCK_COMPONENTS[int(tail[1])]}.{tail[2]}"
        if len(tail) == 5 and tail[0] == "layers" and tail[2] == "layers":
            residual = int(tail[1]) - 1
            if residual not in (1, 2, 3):
                raise ValueError(f"unsupported Stable Audio decoder key: {key}")
            return f"block.{block}.res_unit{residual}.{_RESIDUAL_COMPONENTS[int(tail[3])]}.{tail[4]}"
    if layer == 6 and len(tail) == 1:
        return f"snake1.{tail[0]}"
    if layer == 7 and len(tail) == 1:
        return f"conv2.{tail[0]}"
    raise ValueError(f"unsupported Stable Audio decoder key: {key}")


def convert_stable_audio_decoder_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        target = convert_stable_audio_decoder_key(key)
        if target is None:
            continue
        if target in converted:
            raise ValueError(f"duplicate converted Stable Audio key: {target}")
        if target.endswith((".alpha", ".beta")):
            value = value.reshape(1, -1, 1)
        converted[target] = value
    return converted


def load_oobleck_config(model_path: str | Path) -> tuple[dict[str, Any], int]:
    full = json.loads((Path(model_path) / "model_config.json").read_text(encoding="utf-8"))
    pretransform = full["model"]["pretransform"]
    config = pretransform["config"]
    decoder = config["decoder"]
    decoder_config = decoder["config"]
    if pretransform.get("type") != "autoencoder" or decoder.get("type") != "oobleck":
        raise ValueError("MAGI-2 requires an Oobleck Stable Audio pretransform")
    if decoder_config.get("use_nearest_upsample", False) or decoder_config.get("final_tanh", True):
        raise ValueError("MAGI-2 requires the Oobleck decoder with transposed-conv upsampling and no final tanh")
    strides = list(decoder_config["strides"])
    ratio = int(config["downsampling_ratio"])
    product = 1
    for stride in strides:
        product *= int(stride)
    if product != ratio:
        raise ValueError("Stable Audio strides do not match downsampling_ratio")
    kwargs = {
        "encoder_hidden_size": int(config["encoder"]["config"]["channels"]),
        "downsampling_ratios": strides,
        "channel_multiples": list(decoder_config["c_mults"]),
        "decoder_channels": int(decoder_config["channels"]),
        "decoder_input_channels": int(decoder_config["latent_dim"]),
        "audio_channels": int(decoder_config["out_channels"]),
        "sampling_rate": int(full["sample_rate"]),
    }
    return kwargs, ratio


def fourier_resample(x: torch.Tensor, num: int, dim: int = 0) -> torch.Tensor:
    """``scipy.signal.resample(x, num, axis=dim)`` for real input (rfft path, no window)."""
    x = x.movedim(dim, -1)
    n_x = x.shape[-1]
    s_fac = n_x / num
    m = min(num, n_x)
    spectrum = torch.fft.rfft(x, dim=-1)[..., : m // 2 + 1]
    if m % 2 == 0 and num != n_x:
        spectrum = spectrum.clone()
        spectrum[..., m // 2] *= 2 if num < n_x else 0.5
    out = torch.fft.irfft(spectrum / s_fac, n=num, dim=-1)
    return out.movedim(-1, dim)


class Magi2AudioDecoder(nn.Module):
    """``decode(latent [1, T, 64]) -> [1, 2, 2048 T]``; ``decode_to_waveform`` adds the reference
    resampling and returns ``[round_down(2048 T * 441/512), 2]`` float32 (CPU)."""

    def __init__(self, model_path: str | Path, *, dtype: torch.dtype = torch.float32, device="cpu") -> None:
        super().__init__()
        from diffusers import AutoencoderOobleck
        from safetensors import safe_open

        model_path = Path(model_path)
        kwargs, self.downsampling_ratio = load_oobleck_config(model_path)
        self.sample_rate = int(kwargs["sampling_rate"])
        autoencoder = AutoencoderOobleck(**kwargs)
        self.decoder = autoencoder.decoder
        del autoencoder
        selected = {}
        with safe_open(str(model_path / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                if key.startswith(_CHECKPOINT_PREFIX):
                    selected[key] = checkpoint.get_tensor(key)
        converted = {k: v.to(dtype) for k, v in convert_stable_audio_decoder_state_dict(selected).items()}
        self.decoder.load_state_dict(converted, strict=True)
        self.decoder.to(device=device, dtype=dtype)
        self.eval().requires_grad_(False)

    @property
    def latent_fps(self) -> float:
        return self.sample_rate / self.downsampling_ratio

    @torch.inference_mode()
    def decode(self, latents_bct: torch.Tensor) -> torch.Tensor:
        """``[1, 64, T]`` -> ``[1, 2, 2048 T]`` (the Oobleck decoder alone)."""
        weight = next(self.decoder.parameters())
        return self.decoder(latents_bct.to(device=weight.device, dtype=weight.dtype))

    @torch.inference_mode()
    def decode_to_waveform(self, audio_latent: torch.Tensor) -> torch.Tensor:
        """The pipeline's ``_decode_audio``: ``[1, T, 64]`` DiT latent -> ``[S, 2]`` float32 at 44.1 kHz."""
        waveform = self.decode(audio_latent.transpose(1, 2))
        audio = waveform.squeeze(0).transpose(0, 1).float().cpu()
        target = int(audio.shape[0] * 441 / 512)
        return fourier_resample(audio, target, dim=0)

    forward = decode


__all__ = [
    "Magi2AudioDecoder",
    "convert_stable_audio_decoder_key",
    "convert_stable_audio_decoder_state_dict",
    "fourier_resample",
    "load_oobleck_config",
]
