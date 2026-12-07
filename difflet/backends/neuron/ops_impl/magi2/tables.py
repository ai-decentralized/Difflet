"""Constant tables of the MAGI-2 giga kernel, built once on the host (torch CPU, fp32 as the reference).

- rope rows [N, 96] fp32 of a branch in packed order [video | audio | text]: MAGI-2's element-wise Fourier
  embedding of the nine-coordinate rows (t, h, w, T, H, W, ref_T, ref_H, ref_W) with the checkpoint's
  ``pre_adapter.rope.bands``: proj = (xyz - centre) * scale * bands, rows = [sin(proj) | cos(proj)] flattened
  (t, h, w) x bands. Video coords (t, h, w) on the latent grid ("extra" interpolation: ref = size), audio
  (i, 0, 0) with ref_T = (A - 1) // 8 + 1, text (i - n, 0, 0) with ref = 1 (projection 0 for n > 1).
- time-embedding table [steps, 4, 64] bf16: rows of a video / audio / text / pad token at each step; the
  reference's per-token diffusion time is t / 1000 for video and audio, 0 for text, embedded as
  [cos(1000 t f) | sin(1000 t f)], f = exp(-ln(1e4) k / 32), then cast to the residual dtype (bf16).

Both follow vllm-omni's MAGI-2 preview data proxy and ElementWiseFourierEmbed (Apache-2.0); these are
constants of the configuration and the schedule, so they are computed once on the host in fp32 exactly as the
reference does and uploaded with the weights.
"""
from __future__ import annotations

import math

import torch

from .giga_cfg import BranchLayout, Magi2GigaCfg


def _coords(shape, ref, offset_t=0.0) -> torch.Tensor:
    t, h, w = shape
    grid = torch.meshgrid(torch.arange(t, dtype=torch.float32) + offset_t, torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing="ij")
    xyz = torch.stack(grid, -1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref], dtype=torch.float32).expand(xyz.shape[0], 6)
    return torch.cat([xyz, meta], 1)


def branch_coords(video_thw: tuple[int, int, int], n_audio: int, n_text: int) -> torch.Tensor:
    """[N, 9] fp32 coordinate rows of one branch, packed order (patch size 1, "extra" spatial interpolation)."""
    audio_ref_t = (n_audio - 1) // 8 + 1
    return torch.cat([_coords(video_thw, video_thw),
                      _coords((n_audio, 1, 1), (audio_ref_t, 1, 1)),
                      _coords((n_text, 1, 1), (1, 1, 1), offset_t=-float(n_text))])


def fourier_rope(coords: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:
    """[N, 9] coords, [16] bands -> [N, 96] fp32 (sin | cos)."""
    xyz, sizes, refs = coords[:, :3], coords[:, 3:6], coords[:, 6:9]
    scales = (refs - 1) / (sizes - 1)
    scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
    if not torch.isfinite(scales).all():
        raise ValueError("invalid MAGI-2 coordinate scale")
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands.float()
    return torch.cat((proj.sin(), proj.cos()), 1).flatten(1)


def rank_rope(cfg: Magi2GigaCfg, rope: torch.Tensor, c: int) -> torch.Tensor:
    """Rows [c S, (c + 1) S) of a branch's rope rows, zero past the valid rows: [S, 96] fp32."""
    out = torch.zeros(cfg.S, rope.shape[1], dtype=torch.float32)
    lo, hi = c * cfg.S, min((c + 1) * cfg.S, rope.shape[0])
    if hi > lo:
        out[:hi - lo] = rope[lo:hi]
    return out


def sinusoid64(position: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """[n] fp32 diffusion time (t / 1000) -> [n, dim] fp32 = [cos | sin] of (1000 t) * f."""
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freq = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half)
    args = position[:, None].float() * freq[None]
    return torch.cat((torch.cos(args), torch.sin(args)), -1)


def time_table(t_norm: torch.Tensor) -> torch.Tensor:
    """[steps] fp32 t / 1000 -> temb table [steps, 4, 64] bf16 (video, audio, text, pad rows)."""
    t_norm = t_norm.reshape(-1).to(torch.float32).cpu()
    e = sinusoid64(t_norm)
    e0 = sinusoid64(torch.zeros(1)).expand_as(e)
    return torch.stack([e, e, e0, torch.zeros_like(e)], 1).to(torch.bfloat16).contiguous()


def layout_of(video_thw: tuple[int, int, int], n_audio: int, n_text: int) -> BranchLayout:
    return BranchLayout(video_thw[0] * video_thw[1] * video_thw[2], n_audio, n_text)
