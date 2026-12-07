"""MAGI-2's TurboVAED video decoder (``turbo_vae/TurboV3-Wan22-TinyShallow_7_7``). Backend-neutral.

A port of vLLM-Omni's ``vllm_omni/diffusion/models/magi2/turbo_vae.py`` (Apache-2.0, adapted from
SandAI's MAGI-2 Preview) without einops or the distributed-VAE executor; same module names, so
the checkpoint's ``ema_state_dict`` ``decoder.*`` tensors load strictly.

Decode of a ``[1, 48, T, H, W]`` latent (540p: T=32, H=32, W=56):

1. de-normalise with the Wan2.2 latent mean/std;
2. pad T with copies of the last frame so ``T = first_chunk + k * step`` (7 + 7k: 32 -> 35);
3. decode temporal chunks with one latent frame of overlap on each side (the first chunk
   ``[0, 8)``, then ``[6, 15)``, ``[13, 22)``, ``[20, 29)``, ``[27, 35)``), crop the overlap's
   ``temporal_compression_ratio`` (4) output frames, concatenate, drop the padding's frames.
   540p: 25 + 4 * 28 - 12 = 125 frames of 512 x 896, values in about [-1, 1].

The decoder per chunk: conv_in, 3 resnets at 512 ch (latent res), up-block 0 (temporal x2 +
spatial x2, 3 resnets at 512), up-block 1 (512 -> 256, temporal x2 + spatial x2, 2 resnets),
up-block 2 (256 -> 128, spatial x2, 2 resnets), up-block 3 (128 -> 64, 2 resnets), RMS norm,
SiLU, conv_out to 12 ch, 2 x 2 unpatchify. RMS norms are parameter-free (eps 1e-8, or 1e-6 on
the shortcut), computed in fp32 and cast back; upsampling is nearest-exact in fp32.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

WAN22_LATENT_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)  # fmt: skip
WAN22_LATENT_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)  # fmt: skip


def turbo_unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    batch, patched_channels, frames, height, width = x.shape
    channels = patched_channels // (patch_size * patch_size)
    x = x.view(batch, channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch, channels, frames, height * patch_size, width * patch_size)


class _RMSNorm(nn.Module):
    """Parameter-free channel RMS norm (dim 1), fp32 statistics."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        variance = x.float().pow(2).mean(1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(dtype)


class _CausalConv3d(nn.Module):
    """Checkpoint-compatible non-causal 3-D conv: spatial zero padding, temporal edge replication.

    ``halo`` (None by default) is the row-parallel hook (``set_row_halo``): a callable
    ``halo(x, dim)`` that returns ``x`` with ``k // 2`` rows of the neighbouring strips (zeros at
    the frame's edges) added on both sides of ``dim``; the conv then pads only the width."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size=3, stride=1) -> None:
        super().__init__()
        self.halo = None
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size,) * 3
        stride = stride if isinstance(stride, tuple) else (stride,) * 3
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            self.kernel_size,
            stride=stride,
            padding=(0, self.kernel_size[1] // 2, self.kernel_size[2] // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (self.kernel_size[0] - 1) // 2
        if pad:
            x = torch.cat(
                [x[:, :, :1].repeat(1, 1, pad, 1, 1), x, x[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2
            )
        if self.halo is not None and self.kernel_size[1] > 1:
            conv = self.conv
            return F.conv3d(self.halo(x, 3), conv.weight, conv.bias, conv.stride,
                            (0, 0, self.kernel_size[2] // 2))
        return self.conv(x)


class _ResNetBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None, *, is_upsampler_modified: bool = False):
        super().__init__()
        out_channels = out_channels or in_channels
        self.nonlinearity = nn.SiLU()
        self.replace_nonlinearity = nn.ReLU()
        self.is_upsampler_modified = is_upsampler_modified
        self.norm1 = _RMSNorm()
        self.conv1 = _CausalConv3d(in_channels, out_channels)
        self.norm2 = _RMSNorm()
        self.conv2 = _CausalConv3d(out_channels, out_channels)
        self.norm3 = _RMSNorm(eps=1e-6) if in_channels != out_channels else None
        self.conv_shortcut = (
            _CausalConv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inputs)
        x = self.replace_nonlinearity(x) if self.is_upsampler_modified else self.nonlinearity(x)
        x = self.conv1(x)
        x = self.conv2(self.nonlinearity(self.norm2(x)))
        residual = self.norm3(inputs) if self.norm3 is not None else inputs
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return x + residual


class _HaloConv2d(nn.Conv2d):
    """``nn.Conv2d`` (3 x 3, zero padding 1) with the row-parallel ``halo`` hook of
    ``_CausalConv3d``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.halo = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.halo is None:
            return super().forward(x)
        return F.conv2d(self.halo(x, 2), self.weight, self.bias, self.stride, (0, self.padding[1]))


class _WanUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class _WanResample(nn.Module):
    def __init__(self, channels: int, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.resample = nn.Sequential(
            _WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
            _HaloConv2d(channels, channels, 3, padding=1),
        )
        if mode == "upsample3d":
            self.time_conv = _CausalConv3d(channels, channels * 2, (3, 1, 1))

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        batch, channels, frames, height, width = x.shape
        if self.mode == "upsample3d":
            x = self.time_conv(x)
            # "b (split c) t h w -> b c (t split) h w", split=2
            x = x.view(batch, 2, channels, frames, height, width).permute(0, 2, 3, 1, 4, 5)
            x = x.reshape(batch, channels, frames * 2, height, width)
            if is_first_chunk:
                x = x[:, :, 1:]
        frames = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        x = self.resample(x)
        x = x.view(batch, frames, channels, x.shape[-2], x.shape[-1]).permute(0, 2, 1, 3, 4)
        return x.contiguous()


class _MidBlock3d(nn.Module):
    def __init__(self, channels: int, num_layers: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList([_ResNetBlock3d(channels) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        return x


class _UpBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers, *, spatio_temporal_scale, spatio_only):
        super().__init__()
        self.conv_in = _ResNetBlock3d(in_channels, out_channels) if in_channels != out_channels else None
        self.upsamplers = (
            nn.ModuleList([_WanResample(out_channels, "upsample2d" if spatio_only else "upsample3d")])
            if spatio_temporal_scale
            else None
        )
        self.resnets = nn.ModuleList(
            [_ResNetBlock3d(out_channels, is_upsampler_modified=spatio_temporal_scale) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            x = resnet(x)
        return x


class TurboDecoder3d(nn.Module):
    def __init__(
        self,
        *,
        latent_channels: int,
        out_channels: int,
        block_out_channels,
        layers_per_block,
        spatio_temporal_scaling,
        spatio_only,
        patch_size: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        blocks = tuple(reversed(block_out_channels))
        scaling = tuple(reversed(spatio_temporal_scaling))
        layers = tuple(reversed(layers_per_block))
        spatial_only = tuple(reversed(spatio_only))
        current = blocks[0]
        self.conv_in = _CausalConv3d(latent_channels, current)
        self.mid_block = _MidBlock3d(current, layers[0])
        self.up_blocks = nn.ModuleList()
        for index, output in enumerate(blocks):
            self.up_blocks.append(
                _UpBlock3d(
                    current,
                    output,
                    layers[index + 1],
                    spatio_temporal_scale=scaling[index],
                    spatio_only=spatial_only[index],
                )
            )
            current = output
        self.conv_act = nn.SiLU()
        self.conv_out = _CausalConv3d(current, out_channels * patch_size * patch_size)

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        x = self.mid_block(self.conv_in(x))
        for block in self.up_blocks:
            x = block(x, is_first_chunk=is_first_chunk)
        dtype = x.dtype
        x = (x * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-8)).to(dtype)
        return turbo_unpatchify(self.conv_out(self.conv_act(x)), self.patch_size)


def load_turbo_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as file:
        config = json.load(file)
    unsupported = {
        "decoder_causal": config.get("decoder_causal", False),
        "decoder_is_dw_conv": any(config.get("decoder_is_dw_conv", [])),
        "use_unpatchify": not config.get("use_unpatchify", False),
        "patch_size": int(config.get("patch_size", 0)) != 2,
    }
    enabled = [name for name, value in unsupported.items() if value]
    if enabled:
        raise ValueError(f"unsupported TurboVAED configuration: {', '.join(enabled)}")
    return config


def extract_turbo_decoder_state_dict(checkpoint) -> dict[str, torch.Tensor]:
    """The decoder EMA tensors, training ``module.`` prefix stripped."""
    state = checkpoint
    if "ema_state_dict" in state:
        state = state["ema_state_dict"]
    elif "state_dict" in state:
        state = state["state_dict"]
    result = {}
    for key, value in state.items():
        target = key[7:] if key.startswith("module.") else key
        if target.startswith("decoder."):
            result[target] = value
    if not result:
        raise ValueError("TurboVAED checkpoint contains no decoder tensors")
    return result


def turbo_chunk_plan(frames: int, first: int = 7, step: int = 7, overlap: int = 4):
    """``(padding, [(left, right, is_first, crop_left, crop_right), ...])`` for ``frames`` latent
    frames, exactly as the reference ``_prepare_latent`` / ``_chunk_tasks``."""
    if frames < first:
        padding = first - frames
    elif (frames - first) % step:
        padding = step - (frames - first) % step
    else:
        padding = 0
    total = frames + padding
    if total == first:
        return padding, [(0, total, True, 0, 0)]
    plan = [(0, first + 1, True, 0, overlap)]
    for index in range(first, total, step):
        last = index + step == total
        plan.append((index - 1, index + step if last else index + step + 1, False, overlap, 0 if last else overlap))
    return padding, plan


class Magi2TurboVAEDecoder(nn.Module):
    """Load and run MAGI-2's default distilled video decoder; ``decode`` returns ``[1, 3, F, H, W]``
    in the decoder dtype (values ~[-1, 1])."""

    def __init__(self, config_path, checkpoint_path, *, dtype: torch.dtype = torch.bfloat16, device="cpu"):
        super().__init__()
        config = load_turbo_config(config_path)
        self.z_dim = int(config["latent_channels"])
        self.first_chunk_size = int(config["first_chunk_size"])
        self.step_size = int(config["step_size"])
        self.temporal_compression_ratio = int(config["temporal_compression_ratio"])
        self.spatial_compression_ratio = int(config["spatial_compression_ratio"])
        self.decoder = TurboDecoder3d(
            latent_channels=self.z_dim,
            out_channels=int(config["out_channels"]),
            block_out_channels=tuple(config["decoder_block_out_channels"]),
            layers_per_block=tuple(config["decoder_layers_per_block"]),
            spatio_temporal_scaling=tuple(config["decoder_spatio_temporal_scaling"]),
            spatio_only=tuple(config["decoder_spatio_only"]),
            patch_size=int(config["patch_size"]),
        )
        self.register_buffer("latent_mean", torch.tensor(WAN22_LATENT_MEAN, dtype=torch.float32), persistent=False)
        self.register_buffer("latent_std", torch.tensor(WAN22_LATENT_STD, dtype=torch.float32), persistent=False)
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True, mmap=True)
        self.load_state_dict(extract_turbo_decoder_state_dict(checkpoint), strict=True)
        del checkpoint
        self.decoder.to(device=device, dtype=dtype)
        self.latent_mean = self.latent_mean.to(device)
        self.latent_std = self.latent_std.to(device)
        self.eval().requires_grad_(False)

    def prepare_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        z = z.to(device=self.latent_std.device)
        dtype = z.dtype
        z = z * self.latent_std.view(1, -1, 1, 1, 1) + self.latent_mean.view(1, -1, 1, 1, 1)
        z = z.to(dtype)
        padding, _ = turbo_chunk_plan(z.shape[2], self.first_chunk_size, self.step_size)
        if padding:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, padding, 1, 1)], dim=2)
        return z, padding

    def chunk_plan(self, frames: int):
        return turbo_chunk_plan(frames, self.first_chunk_size, self.step_size, self.temporal_compression_ratio)

    def decode_chunk(self, z_chunk: torch.Tensor, is_first: bool, crop_left: int, crop_right: int) -> torch.Tensor:
        out = self.decoder(z_chunk, is_first_chunk=is_first)
        right = out.shape[2] - crop_right if crop_right else out.shape[2]
        return out[:, :, crop_left:right]

    @torch.inference_mode()
    def decode(self, z: torch.Tensor, *, output_offload: bool = False) -> torch.Tensor:
        """``z``: ``[1, 48, T, H, W]`` normalised latent (any float dtype; the reference passes bf16)."""
        z = z.to(self.decoder.conv_in.conv.weight.dtype)
        frames = z.shape[2]
        z, padding = self.prepare_latent(z)
        _, plan = self.chunk_plan(frames)
        chunks = []
        for left, right, is_first, crop_left, crop_right in plan:
            out = self.decode_chunk(z[:, :, left:right], is_first, crop_left, crop_right)
            chunks.append(out.cpu() if output_offload else out)
        video = torch.cat(chunks, dim=2)
        if padding:
            video = video[:, :, : -padding * self.temporal_compression_ratio]
        return video

    forward = decode


def set_row_halo(module: nn.Module, halo) -> int:
    """Row-parallel decode: give every spatial 3 x 3 conv of ``module`` the ``halo`` hook (None
    restores the whole-frame convs). Every other op of the decoder is per pixel or per row pair
    (channel RMS norms, SiLU/ReLU, the 1 x 1 shortcut, the 3 x 1 x 1 time conv, nearest-exact x2
    upsampling, unpatchify), so a rank decoding latent rows ``[a, b)`` with the halo exchanged
    before each 3 x 3 conv produces exactly output rows ``[16a, 16b)``. Returns the number of
    convs hooked."""
    count = 0
    for sub in module.modules():
        if isinstance(sub, _CausalConv3d) and sub.kernel_size[1] > 1:
            sub.halo = halo
            count += 1
        elif isinstance(sub, _HaloConv2d):
            sub.halo = halo
            count += 1
    return count


def video_to_uint8(video: torch.Tensor) -> torch.Tensor:
    """Reference post-processing: ``[1, 3, F, H, W]`` in [-1, 1] -> ``[F, H, W, 3]`` uint8
    (x * 0.5 + 0.5, clamp, * 255, truncate)."""
    frames = video[0].float().mul(0.5).add_(0.5).clamp_(0, 1)
    return frames.permute(1, 2, 3, 0).mul_(255).to(torch.uint8).contiguous()


__all__ = [
    "Magi2TurboVAEDecoder",
    "TurboDecoder3d",
    "extract_turbo_decoder_state_dict",
    "load_turbo_config",
    "set_row_halo",
    "turbo_chunk_plan",
    "turbo_unpatchify",
    "video_to_uint8",
]
