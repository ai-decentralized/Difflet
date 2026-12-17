"""Single-process, four-chip MiniMax-H3 resident over ``furiosa-opt-engine``."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from difflet.backends.furiosa.minimax_h3 import teacache
from difflet.models.minimax_h3.contracts import (
    AUDIO_CHANNELS,
    PIXEL_MEAN,
    PIXEL_STD,
    VAE_SPATIAL_COMPRESSION,
    build_padded_t2va_layout,
)
from difflet.platforms.furiosa import RNGD_CHIP_COUNT, RNGD_PE_COUNT, raise_open_file_limit

if TYPE_CHECKING:
    import torch

    from difflet.models.minimax_h3.pipeline import MiniMaxH3LatentOutput
    from difflet.pipeline.teacache import TeaCacheCalibration, TeaCacheController

_SAMPLE_RATE = 32_000
_TEXT_DIM = 5120
_VIDEO_CHANNELS = 24
_AUDIO_CHANNELS = 32


@dataclass(frozen=True, slots=True)
class EncodedPrompt:
    """Encoded prompt hidden states ``(num_tokens, 5120)`` in bf16 on CPU."""

    hidden: torch.Tensor
    num_tokens: int


@dataclass(frozen=True, slots=True)
class DecodedMedia:
    """Decoded video ``(1, 3, F, H, W)`` in ``[0, 1]`` and stereo audio ``(1, 2, N)`` in ``[-1, 1]``."""

    video: torch.Tensor
    audio: torch.Tensor
    sample_rate: int


class Resident:
    """Resident four-chip MiniMax-H3 pipeline on ``furiosa-opt-engine``."""

    def __init__(
        self,
        *,
        model_dir: str,
        resolved_source_id: str,
        height: int,
        width: int,
        num_frames: int,
        max_text_tokens: int,
        replica_index: int = 0,
        log: Callable[[str], None],
        cache: TeaCacheCalibration | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.resolved_source_id = resolved_source_id
        self.height = int(height)
        self.width = int(width)
        self.num_frames = int(num_frames)
        self.max_text_tokens = int(max_text_tokens)
        self.replica_index = int(replica_index)
        self._log = log
        self.cache = cache
        self.pipeline: Any = None
        self.tokenizer: Any = None
        self.video_stats: tuple[torch.Tensor, torch.Tensor] | None = None
        self.audio_stats: tuple[torch.Tensor, torch.Tensor] | None = None
        self.video_scheduler: Any = None
        self.audio_scheduler: Any = None
        self.sample_rate = _SAMPLE_RATE

    def load(self) -> None:
        import furiosa_opt_engine as engine
        from transformers import AutoTokenizer

        from difflet.models.minimax_h3.pipeline import load_minimax_h3_schedulers

        started = time.perf_counter()
        raise_open_file_limit(self._log)
        profile = getattr(getattr(engine, "minimax_h3", None), "Pipeline", None)
        if profile is None:
            raise RuntimeError("furiosa-opt-engine lacks MiniMax-H3 pipeline support")
        v_path = self.model_dir / "video_vae" / "config.json"
        a_path = self.model_dir / "audio_vae" / "config.json"
        self.video_stats = _latent_stats(
            json.loads(v_path.read_text()), v_path, _VIDEO_CHANNELS, (1, -1, 1, 1, 1)
        )
        audio_cfg = json.loads(a_path.read_text())
        self.audio_stats = _latent_stats(audio_cfg, a_path, _AUDIO_CHANNELS, (1, -1, 1))
        self.sample_rate = int(
            audio_cfg.get("sample_rate", audio_cfg.get("sampling_rate", _SAMPLE_RATE))
        )
        if self.sample_rate != _SAMPLE_RATE:
            raise ValueError(f"MiniMax-H3 checkpoint must use {_SAMPLE_RATE} Hz audio")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir / "tokenizer", local_files_only=True
        )
        checkpoint = engine.Checkpoint(self.model_dir)
        options = engine.LoadOptions()
        options.parse(checkpoint)
        start = self.replica_index * RNGD_CHIP_COUNT
        placement = engine.Placement.visible(
            range(start, start + RNGD_CHIP_COUNT), range(RNGD_PE_COUNT)
        )
        pipeline = options.load(checkpoint, engine.Device(placement))
        if not isinstance(pipeline, profile):
            raise TypeError(f"loaded {type(pipeline).__name__}, expected MiniMax-H3 Pipeline")
        if self.max_text_tokens > int(pipeline.max_text_tokens):
            raise ValueError(
                f"max_text_tokens {self.max_text_tokens} exceeds engine {pipeline.max_text_tokens}"
            )
        # Scheduler configs sit beside FL2VA at the snapshot root.
        self.video_scheduler, self.audio_scheduler = load_minimax_h3_schedulers(
            self.model_dir.parent
        )
        self.pipeline = pipeline
        try:
            ver = version("furiosa-opt-engine")
        except PackageNotFoundError:
            ver = "unknown"
        self._log(
            f"opt-engine {ver} loaded {self.resolved_source_id} on chips {placement.chips} "
            f"({self.width}x{self.height}, {self.num_frames}f; cache {teacache.label(self.cache)}) "
            f"in {time.perf_counter() - started:.1f}s"
        )

    def generate(
        self,
        prompt: str,
        *,
        steps: int,
        seed: int,
        on_step: Callable[[], None] | None = None,
    ) -> DecodedMedia:
        if self.pipeline is None or self.tokenizer is None:
            raise RuntimeError("Resident.load() must run before generation")
        self.pipeline.transformer.reset_cache()
        steps = int(steps)
        calls = max(steps - 1, 0)
        ctrl = teacache.controller(self.cache, steps=steps)
        if self.cache is not None and ctrl is None:
            self._log(
                f"teacache off for request: {calls} DiT calls (steps={steps}), "
                f"calibration expects num_steps={self.cache.num_steps}"
            )
        try:
            t0 = time.perf_counter()
            encoded = self.encode(prompt)
            t_text = time.perf_counter() - t0
            if on_step is not None:
                on_step()

            t0 = time.perf_counter()
            latents = self.denoise(
                encoded, steps=steps, seed=int(seed), cache=ctrl, on_step=on_step
            )
            t_denoise = time.perf_counter() - t0
            if on_step is not None:
                on_step()

            t0 = time.perf_counter()
            media = self.decode(latents)
            t_decode = time.perf_counter() - t0
        finally:
            self.pipeline.transformer.reset_cache()

        parts = [
            f"text {t_text:.2f}s",
            f"denoise {t_denoise:.2f}s",
            f"dit_step_mean {t_denoise / max(calls, 1):.2f}s",
            *(
                (f"dit_calls {calls}", f"cached_steps {ctrl.skipped_steps}")
                if ctrl is not None
                else ()
            ),
            f"decode {t_decode:.2f}s",
        ]
        self._log("request: " + ", ".join(parts))
        return media

    def encode(self, prompt: str) -> EncodedPrompt:
        import numpy as np
        import torch

        tokens = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][
            0
        ]
        count = int(tokens.numel())
        if not 1 <= count <= self.max_text_tokens:
            raise ValueError(f"prompt token count {count} out of range 1..{self.max_text_tokens}")
        raw = self.pipeline.text_encoder.prepare(tokens.to(dtype=torch.int64)).forward().to_host()
        arr = np.asarray(raw)
        if arr.dtype.itemsize != 2:
            raise RuntimeError(f"text encoder returned {arr.dtype}, expected 16-bit bf16 buffer")
        hidden = torch.from_numpy(arr if arr.flags.writeable else arr.copy()).view(torch.bfloat16)
        if tuple(hidden.shape) != (count, _TEXT_DIM):
            raise RuntimeError(f"text encoder returned unexpected shape {tuple(hidden.shape)}")
        return EncodedPrompt(hidden=hidden.contiguous(), num_tokens=count)

    def denoise(
        self,
        prompt: EncodedPrompt,
        *,
        steps: int,
        seed: int,
        cache: TeaCacheController | None = None,
        on_step: Callable[[], None] | None = None,
    ) -> MiniMaxH3LatentOutput:
        import furiosa_opt_engine as engine
        import numpy as np
        import torch

        from difflet.models.minimax_h3.pipeline import (
            MiniMaxH3LatentOutput,
            patchify_video_latents,
            unpatchify_video_latents,
        )

        layout = build_padded_t2va_layout(
            num_text_tokens=prompt.num_tokens,
            max_text_tokens=prompt.num_tokens,
            height=self.height,
            width=self.width,
            num_frames=self.num_frames,
            sequence_alignment=128,
        )
        latent_h = self.height // VAE_SPATIAL_COMPRESSION
        latent_w = self.width // VAE_SPATIAL_COMPRESSION
        gen = torch.Generator(device="cpu").manual_seed(seed)
        video_rows = patchify_video_latents(
            torch.randn(
                1,
                _VIDEO_CHANNELS,
                layout.num_latent_frames,
                latent_h,
                latent_w,
                generator=gen,
                dtype=torch.float32,
            )
        )
        audio_rows = torch.randn(
            1,
            layout.num_audio_latents * AUDIO_CHANNELS,
            _AUDIO_CHANNELS,
            generator=gen,
            dtype=torch.float32,
        )
        self.video_scheduler.set_timesteps(steps, device="cpu")
        self.audio_scheduler.set_timesteps(steps, device="cpu")

        seq = layout.sequence_length
        v_idx = layout.video_indices.to(torch.int64)
        a_idx = layout.audio_indices.to(torch.int64)
        t_idx = layout.text_indices[: prompt.num_tokens].to(torch.int64)
        n_v, n_a = int(v_idx.numel()), int(a_idx.numel())
        bounds = [0, prompt.num_tokens + n_a + n_v, seq]
        v_list, a_list, t_list = v_idx.tolist(), a_idx.tolist(), t_idx.tolist()
        v_mask, a_mask = [True] * n_v, [True] * n_a
        prompt_host = engine.HostTensor.from_dlpack(prompt.hidden)
        pos_host = engine.HostTensor.from_dlpack(layout.position_ids.to(torch.float64).contiguous())
        video_buf = torch.zeros((seq, int(video_rows.shape[2])), dtype=torch.float32)
        audio_buf = torch.zeros((seq, int(audio_rows.shape[2])), dtype=torch.float32)
        v_shape, a_shape = (n_v, int(video_rows.shape[2])), (n_a, int(audio_rows.shape[2]))

        for idx, (video_t, audio_t) in enumerate(
            zip(self.video_scheduler.timesteps, self.audio_scheduler.timesteps)
        ):
            video_buf[v_idx] = video_rows[0]
            audio_buf[a_idx] = audio_rows[0]
            prepared = self.pipeline.transformer.prepare(
                prompt=prompt_host,
                video=engine.HostTensor.from_dlpack(video_buf),
                audio=engine.HostTensor.from_dlpack(audio_buf),
                positions=pos_host,
                times=(float(video_t.item()), float(audio_t.item())),
                text_rows=t_list,
                audio_rows=a_list,
                video_rows=v_list,
                selected_video=v_list,
                bounds=bounds,
                video_mask=v_mask,
                audio_mask=a_mask,
            )
            if cache is None:
                (v_out, a_out), ran_full = prepared.forward().to_host(), True
            else:
                (v_out, a_out), ran_full = teacache.step(prepared, cache, idx)

            v_arr, a_arr = np.asarray(v_out), np.asarray(a_out)
            if v_arr.shape != v_shape or a_arr.shape != a_shape:
                raise RuntimeError(
                    f"H3 engine returned {v_arr.shape}/{a_arr.shape}, expected {v_shape}/{a_shape}"
                )
            v_pred = torch.from_numpy(v_arr).unsqueeze(0)
            a_pred = torch.from_numpy(a_arr).unsqueeze(0)
            if cache is not None:
                if ran_full:
                    cache.record_full_step(v_pred)
                else:
                    cache.skip_noise_pred()
                    cache.prev_noise_pred = v_pred.detach()

            video_rows = self.video_scheduler.step(
                v_pred.float(), video_t, video_rows, return_dict=False
            )[0]
            audio_rows = self.audio_scheduler.step(
                a_pred.float(), audio_t, audio_rows, return_dict=False
            )[0]
            if on_step is not None:
                on_step()

        video_latents = unpatchify_video_latents(
            video_rows,
            channels=_VIDEO_CHANNELS,
            num_latent_frames=layout.num_latent_frames,
            latent_height=latent_h,
            latent_width=latent_w,
        )
        audio_latents = audio_rows.reshape(
            AUDIO_CHANNELS, layout.num_audio_latents, _AUDIO_CHANNELS
        ).permute(0, 2, 1)
        return MiniMaxH3LatentOutput(
            video_latents=video_latents.contiguous(),
            audio_latents=audio_latents.contiguous(),
        )

    def decode(self, latents: MiniMaxH3LatentOutput) -> DecodedMedia:
        import numpy as np
        import torch

        if self.video_stats is None or self.audio_stats is None:
            raise RuntimeError("VAE latent statistics are not loaded")
        v_mean, v_std = self.video_stats
        v_lat = (latents.video_latents.float() * v_std + v_mean).contiguous()
        v_raw = np.asarray(
            self.pipeline.video_vae.prepare(v_lat, frame_num=self.num_frames).forward().to_host()
        )
        video = torch.from_numpy(v_raw if v_raw.flags.writeable else v_raw.copy())
        if video.ndim == 4:
            video = video.unsqueeze(0)
        expected = (1, 3, self.num_frames, self.height, self.width)
        if tuple(video.shape) != expected:
            raise RuntimeError(f"video decoder returned {tuple(video.shape)}, expected {expected}")
        pixel_mean = torch.tensor(PIXEL_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, dtype=torch.float32).view(1, 3, 1, 1, 1)
        video = (video.float() * pixel_std + pixel_mean).clamp(0, 1).contiguous()

        a_mean, a_std = self.audio_stats
        a_lat = (latents.audio_latents.float() * a_std + a_mean).contiguous()
        a_raw = np.asarray(self.pipeline.audio_vae.prepare(a_lat).forward().to_host())
        audio = torch.from_numpy(a_raw if a_raw.flags.writeable else a_raw.copy())
        if audio.ndim != 3 or audio.shape[:2] != (AUDIO_CHANNELS, 1):
            raise RuntimeError(f"audio decoder returned unexpected shape {tuple(audio.shape)}")
        audio = audio.permute(1, 0, 2).contiguous().clamp(-1, 1)
        return DecodedMedia(video=video, audio=audio, sample_rate=self.sample_rate)

    def shutdown(self) -> None:
        self.pipeline = None
        self.tokenizer = None
        self.video_stats = None
        self.audio_stats = None
        gc.collect()


def _latent_stats(
    config: dict[str, Any], path: Path, channels: int, shape: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    try:
        mean = torch.tensor(config["latents_mean"], dtype=torch.float32)
        std = torch.tensor(config["latents_std"], dtype=torch.float32)
    except KeyError as exc:
        raise ValueError(f"missing VAE latent stats key {exc} in {path}") from exc
    if (
        mean.shape != (channels,)
        or std.shape != (channels,)
        or not bool(torch.isfinite(mean).all() and torch.isfinite(std).all())
        or bool((std <= 0).any())
    ):
        raise ValueError(f"MiniMax-H3 VAE latent statistics are invalid in {path}")
    return mean.view(*shape), std.view(*shape)


__all__ = ["DecodedMedia", "EncodedPrompt", "Resident"]
