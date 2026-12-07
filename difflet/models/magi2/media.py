"""MAGI-2 output muxing: 125 frames at 12.5 fps (25/2) + stereo 44.1 kHz AAC in one MP4.

Uses Difflet's serving encoder (``difflet.serving.video_media.encode_tensor_to_mp4``: libx264
yuv420p + AAC through PyAV, then a full decode-validate). The frames are the reference's uint8
post-processing (``turbo_vae.video_to_uint8``), so the MP4 sees exactly what vLLM-Omni returns.
``probe_mp4`` reads the ffprobe fields the acceptance check names (``nb_frames``,
``avg_frame_rate``, ``sample_rate``, ``channels``) from the container with PyAV (libavformat, the
same fields ffprobe prints).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

MAGI2_FPS = Fraction(25, 2)
MAGI2_AUDIO_SAMPLE_RATE = 44_100


def write_magi2_mp4(
    path: str | Path,
    frames: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    fps: Fraction = MAGI2_FPS,
    sample_rate: int = MAGI2_AUDIO_SAMPLE_RATE,
    crf: int | None = 18,
    preset: str | None = "veryfast",
):
    """``frames``: ``[F, H, W, 3]`` uint8; ``audio``: ``[S, 2]`` float (the reference layout) or
    ``None``. Returns the validated ``VideoMediaMetadata``."""
    from difflet.serving.video_media import encode_tensor_to_mp4

    if frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be [F, H, W, 3] uint8, got {tuple(frames.shape)} {frames.dtype}")
    audio_bcs = None
    if audio is not None:
        audio = torch.as_tensor(audio)
        if audio.ndim != 2 or audio.shape[1] != 2:
            raise ValueError(f"audio must be [samples, 2], got {tuple(audio.shape)}")
        audio_bcs = audio.float().transpose(0, 1).unsqueeze(0).contiguous()
    return encode_tensor_to_mp4(
        frames.cpu().numpy(),
        Path(path).absolute(),
        fps=fps,
        layout="FHWC",
        value_range="uint8",
        crf=crf,
        preset=preset,
        audio=audio_bcs,
        audio_sample_rate=sample_rate if audio_bcs is not None else None,
    )


def probe_mp4(path: str | Path) -> dict[str, Any]:
    """ffprobe-style stream fields of an MP4 (container metadata, no decode)."""
    import av

    out: dict[str, Any] = {}
    with av.open(str(path)) as container:
        for stream in container.streams:
            if stream.type == "video":
                rate = stream.average_rate
                out["video"] = {
                    "codec_name": stream.codec_context.name,
                    "width": stream.codec_context.width,
                    "height": stream.codec_context.height,
                    "pix_fmt": stream.codec_context.format.name if stream.codec_context.format else None,
                    "nb_frames": int(stream.frames),
                    "avg_frame_rate": f"{rate.numerator}/{rate.denominator}" if rate else None,
                    "duration_s": float(stream.duration * stream.time_base) if stream.duration else None,
                }
            elif stream.type == "audio":
                out["audio"] = {
                    "codec_name": stream.codec_context.name,
                    "sample_rate": int(stream.codec_context.sample_rate),
                    "channels": int(stream.codec_context.channels),
                    "duration_s": float(stream.duration * stream.time_base) if stream.duration else None,
                }
    return out


def check_magi2_mp4(path: str | Path, *, num_frames: int = 125) -> dict[str, Any]:
    """Raise unless the MP4 has ``num_frames`` frames at 25/2 fps and stereo 44.1 kHz audio."""
    info = probe_mp4(path)
    video, audio = info.get("video"), info.get("audio")
    problems = []
    if video is None or video["nb_frames"] != num_frames:
        problems.append(f"nb_frames={video and video['nb_frames']} (want {num_frames})")
    if video is None or video["avg_frame_rate"] != "25/2":
        problems.append(f"avg_frame_rate={video and video['avg_frame_rate']} (want 25/2)")
    if audio is None or audio["sample_rate"] != MAGI2_AUDIO_SAMPLE_RATE or audio["channels"] != 2:
        problems.append(f"audio={audio} (want 44100 Hz, 2 channels)")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return info


__all__ = ["MAGI2_AUDIO_SAMPLE_RATE", "MAGI2_FPS", "check_magi2_mp4", "probe_mp4", "write_magi2_mp4"]
