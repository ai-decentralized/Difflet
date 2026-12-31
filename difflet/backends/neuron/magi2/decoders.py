"""MAGI-2 decoders on the neuron device: TurboVAED video row-parallel over the ranks, Oobleck audio
on one rank.

Video (``difflet/models/magi2/turbo_vae.py``, about 265 TFLOP at 540p, 55.6 per temporal chunk):
every rank holds the whole 107M-parameter decoder (bf16, 0.2 GB) and decodes the latent rows
``[rank * h, (rank + 1) * h)`` (``h = H / world``: one of the 32 latent rows on 32 ranks) through
the reference's temporal chunk plan, exchanging one row with each neighbour strip before every
3 x 3 conv (``RowHalo``, ``set_row_halo``). Every other op is per pixel, so the strips are the
whole-frame decode's rows: output rows ``[16 h rank, 16 h (rank + 1))``, a 1/32 share of the
FLOPs and of the activations (a few tens of MB per rank). ``decode_video`` returns this rank's
uint8 strip ``[F, 16 h, 16 W, 3]`` on the host (``video_to_uint8``'s truncation, computed on the
device).

Audio (``difflet/models/magi2/audio_decoder.py``, about 1.2 TFLOP fp32): the Oobleck decoder on
``audio_rank`` only, fp32 as the reference, weight norm folded at load (the same weights, computed
once). The 441/512 Fourier resample (``resample_audio``, a 512k-point FFT, about 30 ms on the
host) stays on the host with the mp4 encode.

In compile mode each resnet, each up-block, ``conv_in`` and ``conv_out`` of the video decoder is a
compiled region (the halo exchange inside), and the audio decoder is one region; the chunk plan's
first / middle / last chunks give three shapes per region. ``video_to_uint8`` is a region too: run as
eager neuron ops it took ~40 s per request (measured 2026-12-07; ~2 ms compiled, the same bytes).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from difflet.backends.neuron.magi2.halo import RowHalo
from difflet.models.magi2.audio_decoder import Magi2AudioDecoder, fourier_resample
from difflet.models.magi2.turbo_vae import Magi2TurboVAEDecoder, set_row_halo, video_to_uint8

TURBO_CONFIG = "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
TURBO_CHECKPOINT = "turbo_vae/checkpoint.ckpt"
AUDIO_DIR = "stable-audio-open-1.0"
#: Dynamo cache entries per region class: resnets at five (resolution, channels) levels times the
#: three chunk shapes, more than the default limit of 8.
RECOMPILE_LIMIT = 64


def fold_weight_norm(module: torch.nn.Module) -> int:
    """Replace every weight-normed conv's ``(g, v)`` by its weight ``g * v / ||v||``."""
    count = 0
    for sub in module.modules():
        if hasattr(sub, "weight_g") and hasattr(sub, "weight_v"):
            torch.nn.utils.remove_weight_norm(sub)
            count += 1
        elif hasattr(sub, "parametrizations") and "weight" in sub.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(sub, "weight", leave_parametrized=True)
            count += 1
    return count


def resample_audio(raw: torch.Tensor) -> torch.Tensor:
    """The reference's ``scipy.signal.resample(x, int(len * 441 / 512))``, on the host."""
    return fourier_resample(raw, int(raw.shape[0] * 441 / 512), dim=0)


class _VideoToUint8(torch.nn.Module):
    """``video_to_uint8`` as a module, so that it compiles as a region."""

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return video_to_uint8(video)


class Magi2DeviceDecoders:
    """``load()``, then ``decode_video(latent)`` on every rank and ``decode_audio(latent)`` on
    ``audio_rank``. ``group``/``rank``/``world`` default to the default process group."""

    def __init__(self, checkpoint_root: str | Path, *, device: str | torch.device = "neuron",
                 exec_mode: str = "compile", group=None, rank: int | None = None,
                 world: int | None = None, audio_rank: int = 0,
                 video_dtype: torch.dtype = torch.bfloat16,
                 audio_dtype: torch.dtype = torch.float32, compile_backend=None) -> None:
        import torch.distributed as dist

        ready = dist.is_available() and dist.is_initialized()
        self.root = Path(checkpoint_root)
        self.device = torch.device(device)
        self.exec_mode = exec_mode
        self.group = group if group is not None else (dist.group.WORLD if ready else None)
        self.rank = int(rank if rank is not None else (dist.get_rank() if ready else 0))
        self.world = int(world if world is not None else (dist.get_world_size() if ready else 1))
        self.audio_rank = int(audio_rank)
        self.video_dtype, self.audio_dtype = video_dtype, audio_dtype
        self.compile_backend = compile_backend or ("neuron" if self.device.type == "neuron" else "aot_eager")
        self.video: Magi2TurboVAEDecoder | None = None
        self.to_uint8 = _VideoToUint8()
        self.audio: Magi2AudioDecoder | None = None
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        start = time.perf_counter()
        video = Magi2TurboVAEDecoder(self.root / TURBO_CONFIG, self.root / TURBO_CHECKPOINT,
                                     dtype=self.video_dtype, device="cpu")
        set_row_halo(video.decoder, RowHalo(self.group, self.world, self.rank, self.device))
        self.video = video.to(self.device)
        if self.rank == self.audio_rank:
            audio = Magi2AudioDecoder(self.root / AUDIO_DIR, dtype=self.audio_dtype)
            fold_weight_norm(audio.decoder)
            self.audio = audio.to(self.device)
        if self.exec_mode == "compile":
            self._compile()
        self.timings["load_s"] = time.perf_counter() - start

    def _compile(self) -> None:
        import torch._dynamo as dynamo

        from difflet.backends.neuron.compile import compile_region

        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, RECOMPILE_LIMIT)
        dec = self.video.decoder
        for region in (dec.conv_in, dec.conv_out, *dec.mid_block.resnets, *dec.up_blocks):
            compile_region(region, backend=self.compile_backend)
        compile_region(self.to_uint8, backend=self.compile_backend)
        if self.audio is not None:
            compile_region(self.audio.decoder, backend=self.compile_backend)

    # ------------------------------------------------------------------ decode

    def strip_rows(self, latent_height: int) -> tuple[int, int]:
        """Latent rows ``[start, stop)`` this rank decodes."""
        if latent_height % self.world:
            raise ValueError(f"latent height {latent_height} does not split over {self.world} ranks")
        per = latent_height // self.world
        return self.rank * per, (self.rank + 1) * per

    @torch.no_grad()
    def decode_video(self, latent: torch.Tensor) -> torch.Tensor:
        """``latent [1, 48, T, H, W]`` (the whole normalised latent, host or device; every rank
        passes the same) -> this rank's uint8 rows ``[F, 16 h, 16 W, 3]`` on the host."""
        start = time.perf_counter()
        a, b = self.strip_rows(latent.shape[3])
        strip = latent[:, :, :, a:b].to(device=self.device, dtype=self.video_dtype)
        frames = self.to_uint8(self.video.decode(strip)).cpu()
        self.timings["video_decode_s"] = time.perf_counter() - start
        return frames

    @torch.no_grad()
    def decode_audio(self, audio_latent: torch.Tensor) -> torch.Tensor:
        """``[1, T, 64]`` DiT audio latent -> ``[2048 T, 2]`` fp32 on the host, before the
        reference's 441/512 resample (``resample_audio``)."""
        if self.audio is None:
            raise RuntimeError(f"rank {self.rank} holds no audio decoder (audio_rank={self.audio_rank})")
        start = time.perf_counter()
        with torch.inference_mode():  # the decoder returns an inference tensor (device run 12:50)
            wave = self.audio.decode(audio_latent.to(self.device).transpose(1, 2))
            out = wave.squeeze(0).transpose(0, 1).float().cpu().clone()
        self.timings["audio_decode_s"] = time.perf_counter() - start
        return out


__all__ = ["Magi2DeviceDecoders", "RECOMPILE_LIMIT", "fold_weight_norm", "resample_audio"]
