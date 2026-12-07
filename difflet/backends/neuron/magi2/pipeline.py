"""MAGI-2 Preview T2VA on the neuron backend: one request end to end on the 32 ranks.

Every component runs on the device inside the same 32 rank processes (one per LNC2 core of one
half trn2.48xlarge); the host tokenizes, orchestrates, resamples the audio and encodes the mp4.

Per request (``Magi2NeuronPipeline.generate``):

1. text: the prompt on the device pipeline (``NeuronMagi2TextEncoderApplication``, all ranks get
   the same embedding); the negative prompt's embedding is cached on the device at load;
2. layout: each branch is ``[video 57,344 | audio 250 | text n | pad]`` over 16 x 3,712 rows
   (``Magi2RowLayout``), n = the branch's own text length (8 cond, 429 uncond); rank
   ``r = c + 16 b`` holds slice ``c`` of branch ``b`` and its ``seg``;
3. noise: the reference's CPU draw (``torch.manual_seed(seed)``, video ``[1, 48, 32, 32, 56]``
   then audio ``[1, 250, 64]``, fp32), packed into this rank's rows;
4. 100 steps: the DiT (``dit(x, timestep, step) -> v``, the giga kernel's host wrapper)
   then ``Magi2SamplerStep`` (CFG over the cfg pair + FlowUniPC), state on the device;
5. latents: an all-gather of the 16 slices of this rank's branch, unpacked on the device;
6. decode: TurboVAE row strips on all 32 ranks, Oobleck on rank 0 (``Magi2DeviceDecoders``);
7. host: the strips meet in one ``/dev/shm`` array, rank 0 resamples the audio to 441000 samples
   and writes the mp4 (125 frames at 25/2 fps, AAC 44.1 kHz stereo).

The DiT is a callable with ``prepare(context, layout, rank)`` (once per request: this branch's
text embedding ``[1, n, 5120]`` on the device, the branch layout, the global rank) and
``__call__(x [S, 64] fp32, timestep [] fp32 (t / 1000), step) -> v [S, 64] fp32`` on the device.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from difflet.backends.neuron.magi2.decoders import Magi2DeviceDecoders, resample_audio
from difflet.backends.neuron.magi2.step import Magi2SamplerStep
from difflet.backends.neuron.magi2.text_encoder import NeuronMagi2TextEncoderApplication
from difflet.models.magi2.layout import Magi2RowLayout
from difflet.models.magi2.unipc import FlowUniPCTable

#: 540p, 10 s: latent [1, 48, 32, 32, 56] (57,344 video tokens), 250 audio tokens.
VIDEO_LATENT_SHAPE = (1, 48, 32, 32, 56)
AUDIO_LATENT_SHAPE = (1, 250, 64)
ROWS_PER_RANK = 3712
CP = 16


def draw_noise(seed: int, video_shape=VIDEO_LATENT_SHAPE, audio_shape=AUDIO_LATENT_SHAPE
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's draw on the CPU: video noise first, then audio, fp32."""
    gen = torch.Generator().manual_seed(int(seed))
    video = torch.randn(*video_shape, generator=gen, dtype=torch.float32)
    audio = torch.randn(*audio_shape, generator=gen, dtype=torch.float32)
    return video, audio


def _wait(t):
    import torch.distributed._functional_collectives as fc

    return t.wait() if isinstance(t, fc.AsyncCollectiveTensor) else t


def gather_strips_on_host(strip: torch.Tensor, rank: int, world: int, path: str, sync) -> np.ndarray | None:
    """Each rank's uint8 rows ``[F, h, W, 3]`` into one ``/dev/shm`` array; rank 0 gets the whole
    ``[F, world * h, W, 3]`` (others None). ``sync()`` is a collective barrier."""
    frames, rows, width = strip.shape[:3]
    if rank == 0:
        np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                  shape=(frames, rows * world, width, 3)).flush()
    sync()
    mm = np.load(path, mmap_mode="r+")
    mm[:, rank * rows:(rank + 1) * rows] = strip.numpy()
    mm.flush()
    del mm
    sync()
    if rank != 0:
        return None
    out = np.load(path)
    os.unlink(path)
    return out


class Magi2NeuronPipeline:
    """``load()`` once per process (every rank), then ``generate(prompt, seed=..., out_path=...)``
    per request (every rank, same arguments). Rank ``r`` = slice ``r % cp`` of branch ``r // cp``
    (``cp`` = the parallel config's ``cp_degree``; 16 on the 32 ranks). The shapes default to the
    benchmark's 540p, 10 s request (tests pass small ones)."""

    def __init__(self, checkpoint_root: str | Path, *, dit=None, parallel=None,
                 exec_mode: str = "compile", steps: int = 100, shift: float = 7.0,
                 device: str = "neuron", video_shape=VIDEO_LATENT_SHAPE,
                 audio_shape=AUDIO_LATENT_SHAPE, rows: int = ROWS_PER_RANK,
                 cp: int | None = None) -> None:
        self.root = Path(checkpoint_root)
        self.dit = dit
        self.parallel = parallel
        self.exec_mode = exec_mode
        self.steps, self.shift = int(steps), float(shift)
        self.device = torch.device(device)
        self.video_shape, self.audio_shape = tuple(video_shape), tuple(audio_shape)
        self.rows = int(rows)
        self.cp = int(cp if cp is not None else (parallel.cp_degree if parallel is not None else CP))
        self.text: NeuronMagi2TextEncoderApplication | None = None
        self.decoders: Magi2DeviceDecoders | None = None
        self.step = None
        self.cfg_group = self.cp_group = None
        self.table = FlowUniPCTable.build(self.steps, shift=self.shift)
        self.timings: dict[str, Any] = {}
        #: Rank 0, after ``generate``: the frames ``[F, H, W, 3]`` uint8 and the audio ``[S, 2]``.
        self.last_frames: torch.Tensor | None = None
        self.last_audio: torch.Tensor | None = None
        #: Every rank, after ``generate``: the final latents (video, audio) on the device.
        self.last_latents: tuple[torch.Tensor, torch.Tensor] | None = None

    # ------------------------------------------------------------------ load

    def _dist(self):
        import torch.distributed as dist

        rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        return dist, rank, world

    def load(self) -> None:
        """Text encoder (initialises the parallel mesh), sampler step, decoders."""
        from difflet.backends.neuron.ops_impl import parallel_mesh
        from difflet.backends.neuron.ops_impl.collectives import get_cfg_group, get_cp_group

        t0 = time.perf_counter()
        self.text = NeuronMagi2TextEncoderApplication(
            model_path=self.root / "text_encoder", parallel=self.parallel, exec_mode=self.exec_mode,
            device=self.device)
        self.text.load()
        self.timings["text_load_s"] = time.perf_counter() - t0
        if self.parallel is not None:
            parallel_mesh.init_parallel_mesh(self.parallel.mesh_spec)  # idempotent
        t0 = time.perf_counter()
        self.load_sampler(get_cfg_group(), get_cp_group())
        self.timings["sampler_load_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.decoders = Magi2DeviceDecoders(self.root, device=self.device, exec_mode=self.exec_mode)
        self.decoders.load()
        self.timings["decoders_load_s"] = time.perf_counter() - t0

    def load_sampler(self, cfg_group, cp_group) -> None:
        """The compiled per-step graph (CFG over ``cfg_group``) and the step table on the device;
        ``cp_group`` gathers the final latents."""
        self.cfg_group, self.cp_group = cfg_group, cp_group
        step = Magi2SamplerStep(cfg_group)
        if self.exec_mode == "compile":
            backend = "neuron" if self.device.type == "neuron" else "aot_eager"
            step = torch.compile(step, backend=backend, fullgraph=True, dynamic=False)
        self.step = step
        self.coeffs = self.table.coeffs.to(self.device)
        self.timesteps = (self.table.timesteps.to(torch.float32) / 1000.0).to(self.device)

    # ------------------------------------------------------------------ generate

    def _sync(self) -> None:
        if self.device.type == "neuron":
            torch.neuron.synchronize()

    def _barrier(self) -> None:
        dist, _, _ = self._dist()
        if not dist.is_initialized():
            return
        import torch.distributed._functional_collectives as fc

        float(_wait(fc.all_reduce(torch.ones(1, device=self.device), "sum", dist.group.WORLD)).cpu()[0])

    def _shared_tag(self) -> int:
        """A per-request number every rank agrees on (rank 0's draw, summed with zeros)."""
        dist, rank, _ = self._dist()
        tag = float(int.from_bytes(os.urandom(3), "little")) if rank == 0 else 0.0
        if not dist.is_initialized():
            return int(tag)
        import torch.distributed._functional_collectives as fc

        out = _wait(fc.all_reduce(torch.tensor([tag], device=self.device), "sum", dist.group.WORLD))
        return int(out.cpu()[0])

    @torch.no_grad()
    def generate(self, prompt: str, *, seed: int = 42, out_path: str | None = None,
                 negative_prompt: str | None = None) -> dict[str, Any]:
        """Run one request; rank 0 writes ``out_path`` (mp4). Returns this rank's timings.
        ``negative_prompt=None``: the reference's default (its embedding cached at load)."""
        dist, rank, world = self._dist()
        cp = self.cp
        c, branch = rank % cp, rank // cp
        times: dict[str, Any] = {}
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        context, context_null = self.text.encode_pair(prompt, negative_prompt)
        self._sync()
        times["text_s"] = time.perf_counter() - t0
        lengths = (int(context.shape[1]), int(context_null.shape[1]))
        layout = Magi2RowLayout(video=int(np.prod(self.video_shape[2:])), audio=self.audio_shape[1],
                                text=lengths[branch], rows=self.rows, cp=cp)
        seg = layout.seg(c).to(self.device)

        video_noise, audio_noise = draw_noise(seed, self.video_shape, self.audio_shape)
        x = layout.pack(video_noise, audio_noise)[c].to(self.device)
        last, m1, m2 = (torch.zeros_like(x) for _ in range(3))
        self.dit.prepare(context if branch == 0 else context_null, layout, rank)

        t0 = time.perf_counter()
        step_times = []
        for i in range(self.steps):
            ts = time.perf_counter()
            v = self.dit(x, self.timesteps[i], i)
            x, last, m1, m2 = self.step(x, last, m1, m2, v, seg, self.coeffs[i])
            if i < 2:  # first steps include compiles; later ones are queued back to back
                self._sync()
                step_times.append(time.perf_counter() - ts)
        self._sync()
        times["denoise_s"] = time.perf_counter() - t0
        times["first_steps_s"] = step_times

        t0 = time.perf_counter()
        rows = x
        if dist.is_initialized():
            import torch.distributed._functional_collectives as fc

            rows = _wait(fc.all_gather_single(x.contiguous(), 0, self.cp_group))
        video_latent, audio_latent = layout.unpack(rows.reshape(cp, self.rows, -1), self.video_shape[2:])
        self.last_latents = (video_latent, audio_latent)
        self._sync()
        times["gather_latents_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        strip = self.decoders.decode_video(video_latent)
        times["video_decode_s"] = time.perf_counter() - t0
        raw = None
        if rank == self.decoders.audio_rank:
            t0 = time.perf_counter()
            raw = self.decoders.decode_audio(audio_latent)
            times["audio_decode_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        path = f"/dev/shm/magi2_frames_{self._shared_tag()}.npy"
        frames = gather_strips_on_host(strip, rank, world, path, self._barrier)
        times["gather_frames_s"] = time.perf_counter() - t0
        if rank == 0:
            t0 = time.perf_counter()
            self.last_frames = torch.from_numpy(frames)
            self.last_audio = resample_audio(raw)
            times["resample_s"] = time.perf_counter() - t0
            if out_path:
                from difflet.models.magi2.media import write_magi2_mp4

                t0 = time.perf_counter()
                write_magi2_mp4(out_path, self.last_frames, self.last_audio)
                times["mux_s"] = time.perf_counter() - t0
        times["total_s"] = time.perf_counter() - t_all
        times["text_lengths"] = lengths
        self.timings.update(times)
        return times


#: ``pkg.module:callable`` of the DiT factory, called as ``factory(model_path, parallel, device)``.
DIT_FACTORY_ENV = "DIFFLET_MAGI2_DIT"
DEFAULT_DIT_FACTORY = "difflet.backends.neuron.magi2.dit:create_magi2_dit"


def load_dit_factory(reference: str | None = None):
    """The DiT factory ``reference`` (default: ``$DIFFLET_MAGI2_DIT``, else the giga kernel's)."""
    import importlib

    reference = reference or os.environ.get(DIT_FACTORY_ENV) or DEFAULT_DIT_FACTORY
    module, _, name = reference.partition(":")
    if not module or not name:
        raise ValueError(f"{DIT_FACTORY_ENV}={reference!r}: expected 'pkg.module:callable'")
    return getattr(importlib.import_module(module), name)


def create_magi2_pipeline(*, model_path, parallel=None, **kwargs) -> Magi2NeuronPipeline:
    """The registry's factory: the pipeline for ``model_path`` with the configured DiT factory
    (``load()`` it, then set ``.dit`` with ``load_dit_factory()(model_path, parallel, device)``)."""
    kwargs.pop("dtype", None)
    kwargs.pop("shape", None)
    return Magi2NeuronPipeline(model_path, parallel=parallel, **kwargs)


__all__ = ["DEFAULT_DIT_FACTORY", "DIT_FACTORY_ENV", "Magi2NeuronPipeline", "create_magi2_pipeline", "draw_noise",
           "gather_strips_on_host", "load_dit_factory"]
