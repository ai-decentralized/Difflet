"""MAGI-2's per-rank token rows (the giga kernel's layout), for the sampler state and the latents.

One CFG branch is the reference's packed sequence ``[video | audio | text | pad]``
(``Magi2PreviewTransformer.forward``'s ``x``; patch size 1, so one video token per latent voxel in
``(t, h, w)`` order with 48 channels, one audio token per latent frame with 64), padded at the
tail to ``cp * rows`` and split into ``cp`` contiguous slices of ``rows`` rows. Rank ``r`` of the
32 holds slice ``c = r % cp`` of branch ``r // cp`` (0 = cond, 1 = uncond). The video and audio
rows sit at the same places in both branches (text comes after them), so CFG pairs row ``i`` of
rank ``r`` with row ``i`` of rank ``r + cp``.

The sampler state and the DiT's input and output are ``[rows, 64]`` fp32 per rank: video rows use
channels ``[0, 48)`` (the rest stay 0), audio rows all 64, text and pad rows are 0
(``difflet/backends/neuron/ops_impl/magi2/giga_contract.md`` section 8). ``seg`` is the kernel's per-rank ``[1, 4]`` int32
``(video_end, audio_end, text_end, kv_valid_len)``: the first three in local rows, the last the
branch's valid token count.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

VIDEO_CH, AUDIO_CH, TOK_CH = 48, 64, 64


@dataclass(frozen=True)
class Magi2RowLayout:
    """Token counts of one branch and its split: ``video``, ``audio`` and ``text`` tokens over
    ``cp`` ranks of ``rows`` rows (540p: 57,344 / 250 / 8 or 429 over 16 x 3,712)."""

    video: int
    audio: int
    text: int
    rows: int = 3712
    cp: int = 16

    def __post_init__(self) -> None:
        if self.valid > self.rows * self.cp:
            raise ValueError(f"{self.valid} tokens do not fit {self.cp} x {self.rows} rows")

    @property
    def valid(self) -> int:
        return self.video + self.audio + self.text

    def seg(self, c: int) -> torch.Tensor:
        """``[1, 4]`` int32 of cp slice ``c``: local (video_end, audio_end, text_end), kv_valid_len."""
        base = c * self.rows
        ends = [self.video, self.video + self.audio, self.valid]
        local = [min(max(e - base, 0), self.rows) for e in ends]
        return torch.tensor([[*local, self.valid]], dtype=torch.int32)

    def pack(self, video_latent: torch.Tensor, audio_latent: torch.Tensor) -> torch.Tensor:
        """``video [1, 48, T, H, W]`` and ``audio [1, Na, 64]`` -> ``[cp, rows, 64]`` fp32 (text and
        pad rows 0, video channels 48..63 0)."""
        if video_latent.shape[:2] != (1, VIDEO_CH) or audio_latent.shape[0::2] != (1, AUDIO_CH):
            raise ValueError(f"latents {tuple(video_latent.shape)} / {tuple(audio_latent.shape)}")
        video = video_latent[0].permute(1, 2, 3, 0).reshape(-1, VIDEO_CH)
        audio = audio_latent[0]
        if video.shape[0] != self.video or audio.shape[0] != self.audio:
            raise ValueError(f"layout has {self.video} video / {self.audio} audio tokens, latents give "
                             f"{video.shape[0]} / {audio.shape[0]}")
        out = torch.zeros(self.cp * self.rows, TOK_CH, dtype=torch.float32)
        out[: self.video, :VIDEO_CH] = video.float()
        out[self.video : self.video + self.audio] = audio.float()
        return out.reshape(self.cp, self.rows, TOK_CH)

    def unpack(self, rows: torch.Tensor, video_shape) -> tuple[torch.Tensor, torch.Tensor]:
        """``[cp, rows, 64]`` -> ``(video [1, 48, T, H, W], audio [1, Na, 64])``;
        ``video_shape = (T, H, W)``."""
        flat = rows.reshape(self.cp * self.rows, TOK_CH)
        t, h, w = (int(s) for s in video_shape)
        video = flat[: self.video, :VIDEO_CH].reshape(t, h, w, VIDEO_CH).permute(3, 0, 1, 2)[None]
        audio = flat[self.video : self.video + self.audio][None]
        return video.contiguous(), audio.contiguous()


__all__ = ["AUDIO_CH", "Magi2RowLayout", "TOK_CH", "VIDEO_CH"]
