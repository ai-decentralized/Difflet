"""MAGI-2 per-step sampler on the device: CFG combine across the cfg pair + FlowUniPC update.

Runs on every rank after the DiT step, as one small static graph (``torch.compile`` with the
``neuron`` backend) that serves all 100 steps: the step's coefficients are a runtime row
(``difflet.models.magi2.unipc.FlowUniPCTable.coeffs[i]``) and the row modalities come from the
kernel's runtime ``seg`` tensor, so neither the step nor the rank is a Python constant.

Rows (``difflet/models/magi2/layout.py``): this rank's ``[S, 64]`` fp32 rows of its branch, the
giga kernel's ``x_tok`` / ``v`` layout. ``seg [1, 4]`` int32 = (video_end, audio_end, text_end,
kv_valid_len) in local rows: rows ``< video_end`` are video (CFG scale 5), rows in
``[video_end, audio_end)`` audio (scale 7), the rest text and pad (inactive: their velocities are
replaced by 0 with ``where``, so a NaN there cannot leak, and their state stays 0). Cond rank
``r`` and uncond rank ``r + 16`` hold the same video and audio rows, so one all-gather over the
cfg pair gives both velocities and both ranks compute the same update: their states stay
bit-identical, and the new ``x`` is the next step's ``x_tok`` on both branches.
"""

from __future__ import annotations

import torch

from difflet.models.magi2.unipc import cfg_unipc_step

VIDEO_SCALE, AUDIO_SCALE = 5.0, 7.0


def cfg_pair_gather(v: torch.Tensor, group) -> tuple[torch.Tensor, torch.Tensor]:
    """``(v_cond, v_uncond)`` for this rank's rows: one all-gather over the 2-rank cfg group
    (group rank 0 = cond branch). ``group=None``: one process, ``v`` is ``[2, rows, C]``."""
    if group is None:
        return v[0], v[1]
    import torch.distributed._functional_collectives as fc

    both = fc.all_gather_single(v.contiguous(), 0, group)
    if isinstance(both, fc.AsyncCollectiveTensor):
        both = both.wait()
    rows = v.shape[0]
    return both[:rows], both[rows:]


def row_scales(seg: torch.Tensor, rows: int, *, video_scale: float = VIDEO_SCALE,
               audio_scale: float = AUDIO_SCALE) -> tuple[torch.Tensor, torch.Tensor]:
    """``(scale [rows, 1] fp32, active [rows, 1] bool)`` from ``seg [1, 4]`` (traceable)."""
    index = torch.arange(rows, device=seg.device, dtype=seg.dtype)[:, None]
    video = index < seg[:, 0:1]
    audio = (index >= seg[:, 0:1]) & (index < seg[:, 1:2])
    scale = torch.where(video, video_scale, torch.where(audio, audio_scale, 0.0)).to(torch.float32)
    return scale, video | audio


class Magi2SamplerStep(torch.nn.Module):
    """``forward(x, last, m1, m2, v, seg, k) -> (x, last, m1, m2)``: state and ``v`` ``[S, 64]``
    fp32 (``v`` ``[2, S, 64]`` without a cfg group), ``seg [1, 4]`` int32, ``k [13]`` fp32."""

    def __init__(self, cfg_group=None, *, video_scale: float = VIDEO_SCALE,
                 audio_scale: float = AUDIO_SCALE) -> None:
        super().__init__()
        self.cfg_group = cfg_group
        self.video_scale, self.audio_scale = float(video_scale), float(audio_scale)

    def forward(self, x, last, m1, m2, v, seg, k):
        v_cond, v_uncond = cfg_pair_gather(v, self.cfg_group)
        scale, active = row_scales(seg, x.shape[0], video_scale=self.video_scale,
                                   audio_scale=self.audio_scale)
        v_cond = torch.where(active, v_cond, torch.zeros_like(v_cond))
        v_uncond = torch.where(active, v_uncond, torch.zeros_like(v_uncond))
        return cfg_unipc_step(x, last, m1, m2, v_cond, v_uncond, scale, k)


__all__ = ["AUDIO_SCALE", "VIDEO_SCALE", "Magi2SamplerStep", "cfg_pair_gather", "row_scales"]
