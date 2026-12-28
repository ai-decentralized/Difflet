"""Wan on the GPU flow: Wan 2.2's two experts (Wan 2.1's one transformer), UMT5 and the VAE
on one GPU, driven by the backend-neutral ``WanOrchestrator``.

* Each DiT expert (two on Wan 2.2, one on Wan 2.1) is a ``CudaWanTransformerApplication``:
  the neutral ``WanTransformer3DModel`` on ``difflet.ops``, loaded from its own diffusers
  directory and compiled into its own artifact subdirectory. In eager mode its blocks run the
  fused forward of ``backends/cuda/wan/fused_block.py`` (see ``transformer.py``).
* UMT5 (``transformers.UMT5EncoderModel``) sits behind the ``(input_ids, attention_mask) →
  embeds`` callable ``WanOrchestrator.encode_prompt`` expects.
* diffusers' ``AutoencoderKLWan`` sits behind a decoder callable whose ``.config`` carries
  ``latents_mean``/``latents_std``, so the orchestrator denormalises as ``WanPipeline`` does.

**Expert residency.** Wan 2.2 A14B's two 14B experts are ~57 GB in bf16 together; with UMT5
(~11 GB) and the VAE they fit a 96 GB card, so ``enable_transformer_2`` defaults to True here
(the Trainium/TPU default stays False). Timesteps at or above ``boundary_ratio × 1000``
(``model_index.json``) run ``transformer``, below it ``transformer_2``.

**CFG.** ``guidance_scale > 1`` is the orchestrator's sequential cond + uncond passes per step
(on one GPU, one stacked batch-2 call); ``guidance_scale_2`` applies below the boundary, and a
snapshot without one (Wan 2.1) refuses it. Loop latents are fp32 (UniPC's corrector collapses in
bf16). On one GPU they stay on the device for the whole loop, so the CFG combine and the UniPC
step run there and a step's output never crosses to the host; otherwise they stay on the host
and the DiT callables move tensors to the device per call and return host tensors. The VAE
callable returns host frames either way.

**Context parallel.** With ``cp_degree > 1`` (``difflet run`` re-execs itself under
``torchrun``) every process runs the whole pipeline on the same inputs, and each expert's
forward splits the patch sequence over the CP group (``cp_mode`` ``ulysses``, ``ring`` or
``gather_kv``, ``SPEC.cp_modes``) and all-gathers its output, so every rank's loop sees the
full prediction.

**TeaCache.** ``teacache_cadence`` (``--teacache-cadence N``) is the orchestrator's probe-free
controller: inside ``[warmup, steps - cooldown)`` every N-th step reuses the last full step's
noise prediction plus its residual instead of running the DiT, and a switch between the two
experts drops the cached residual. The decision depends on the step index alone, so under
CFG, tensor or context parallelism every rank skips the same steps and no collective is left
unmatched. The modes that need a calibration file or a per-step signal are refused (``SPEC``).
"""

from __future__ import annotations

import os
from typing import Any

import torch

from difflet.backends.gpu.application import GpuApplication
from difflet.models.wan.dit_config import WanDiTConfig
from difflet.models.wan.pipeline import _read_boundary_ratio
from difflet.models.wan.spec import SPEC

DEFAULT_STEPS = SPEC.default_steps
# Every step on Wan 2.1, the high-noise stage on Wan 2.2.
DEFAULT_GUIDANCE_SCALE = SPEC.default_guidance_scale
DEFAULT_GUIDANCE_SCALE_2 = 3.0  # Wan 2.2's low-noise stage (below the boundary)


def _timestep_dtype(value: Any, model_dtype: torch.dtype) -> torch.dtype:
    """``"float32"`` (the default: diffusers' exact timestep) or ``"model"`` (the model-dtype
    cast, kept for A/B comparisons). ``None`` means unset, i.e. the default."""
    if value is None or value == "float32":
        return torch.float32
    if value == "model":
        return model_dtype
    raise ValueError(
        f"Unsupported timestep_dtype for Wan: {value!r}; expected 'float32' or 'model'"
    )


class _CudaTextEncoder:
    """UMT5 on the device behind ``WanOrchestrator.encode_prompt``'s callable.

    The orchestrator tokenizes to ``text_seq_len`` on the host; the padded tail is trimmed
    before the model runs and zero-filled after, returning ``(B, text_seq_len, text_dim)`` on
    the host in the model dtype. T5 attention is masked, so real tokens never attend to
    padding and the result is the same tensor for a fraction of the work.
    """

    def __init__(self, model_path: str, text_dim: int, text_seq_len: int, dtype, device):
        from transformers import UMT5EncoderModel

        self.text_dim = int(text_dim)
        self.text_seq_len = int(text_seq_len)
        self.dtype = dtype
        self.device = torch.device(device)
        model = UMT5EncoderModel.from_pretrained(
            os.path.join(model_path, "text_encoder"), dtype=dtype
        )
        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)

    def __call__(self, input_ids, attention_mask):
        batch = int(input_ids.shape[0])
        valid = max(int(attention_mask.sum(dim=-1).max()), 1)
        mask = attention_mask[:, :valid].to(self.device, torch.int64)
        with torch.no_grad():
            hidden = self.model(
                input_ids[:, :valid].to(self.device, torch.int64), mask
            ).last_hidden_state
        # Zero past each row's own mask too: with batch > 1 the trimmed prefix is the
        # longest row's.
        hidden = (hidden * mask.unsqueeze(-1).to(hidden.dtype)).to(self.dtype).cpu()
        embeds = torch.zeros(batch, self.text_seq_len, self.text_dim, dtype=self.dtype)
        embeds[:, :valid] = hidden
        return embeds


class _CudaDiT:
    """One expert behind the orchestrator's DiT callable.

    The orchestrator holds the loop latents in fp32, on the host or (one GPU) on the device;
    each call moves the latents and text to the device in the model dtype, the timestep in
    ``timestep_dtype`` (fp32 by default: the exact integer diffusers passes; the sinusoidal
    projection computes in fp32 anyway), and returns the output where the latents were.
    ``dtype``, ``timestep_dtype`` and ``config`` are what the orchestrator reads off a
    component.
    """

    def __init__(self, app, dtype, device, timestep_dtype=torch.float32, batched_cfg=False):
        self.app = app
        self.dtype = dtype
        self.timestep_dtype = timestep_dtype
        self.device = torch.device(device)
        self.config = getattr(app, "dit_config", None)
        # One GPU: the orchestrator hands a guided step's two branches over as one stacked
        # batch-2 call (WanOrchestrator._denoise).
        self.batched_cfg = bool(batched_cfg)
        # The last host text tensor and its device copy: within a request the orchestrator
        # passes the same text every step, so it crosses to the device once, and the device
        # tensor is the same object every call (the key of cached_forward's text K/V).
        self._text: tuple[torch.Tensor, Any, torch.Tensor] | None = None

    def _device_text(self, text: torch.Tensor) -> torch.Tensor:
        cached = self._text
        try:
            version = text._version
        except RuntimeError:  # an inference tensor tracks no version counter
            version = None
        if cached is not None and cached[0] is text and cached[1] == version:
            return cached[2]
        on_device = text.to(self.device, self.dtype)
        self._text = (text, version, on_device)
        return on_device

    def release(self) -> None:
        """Drop the text this call site and its expert keep between the steps of a request."""
        self._text = None
        module = self.app.module
        if module is not None:
            from difflet.backends.cuda.wan.cached_forward import release_text_cache

            release_text_cache(module)

    def __call__(self, hidden_states, timestep, encoder_hidden_states):
        with torch.no_grad():
            out = self.app(
                hidden_states.to(self.device, self.dtype),
                timestep.to(self.device, self.timestep_dtype),
                self._device_text(encoder_hidden_states),
            )
        return out if out.device == hidden_states.device else out.cpu()


class _CudaVaeDecoder:
    """``AutoencoderKLWan`` on the device behind the orchestrator's decoder callable.

    ``.config`` is the VAE's own, so ``WanOrchestrator._decode_latents`` denormalises with
    ``latents_mean``/``latents_std``; this decodes and does nothing else: the result is
    diffusers' ``(B, 3, F, H, W)`` float32 tensor in ``[-1, 1]``, on the host.
    """

    def __init__(self, vae):
        self.vae = vae
        self.config = vae.config
        self.dtype = vae.dtype
        self.device = vae.device

    def __call__(self, latents):
        with torch.no_grad():
            frames = self.vae.decode(latents.to(self.device, self.dtype), return_dict=False)[0]
        return frames.float().cpu()


class CudaWanApplication(GpuApplication):
    spec = SPEC
    expert_subdirectories = True

    def _configure(self, kwargs: dict[str, Any]) -> None:
        self.timestep_dtype = _timestep_dtype(kwargs.get("timestep_dtype"), self.dtype)
        self.text_seq_len = int(kwargs.get("text_seq_len", 512))
        self.batch_size = int(kwargs.get("batch_size", 1))
        # See the module docstring: both experts fit a 96 GB card, so on the GPU flow the
        # low-noise expert is resident by default.
        self.enable_transformer_2 = bool(kwargs.get("enable_transformer_2", True))
        self.load_text_encoder = bool(kwargs.get("load_text_encoder", True))
        self.load_vae = bool(kwargs.get("load_vae", True))
        cadence = kwargs.get("teacache_cadence")
        self.teacache_cadence = int(cadence) if cadence is not None else None
        self.transformer_2_path = os.path.join(self.model_path, "transformer_2")
        self.transformer_2 = None
        self.text_encoder = None
        self.vae_decoder = None
        self.pipeline = None

    def _one_gpu(self) -> bool:
        """No CFG, context or tensor parallelism: the expert's whole forward on this device."""
        parallel = self.parallel
        return (
            not parallel.cfg_parallel_enabled and self._cp_degree() == 1 and parallel.tp_degree == 1
        )

    def _device_loop(self) -> bool:
        """Whether the denoise loop's latents stay on the device: one GPU on a CUDA device. Each
        step's output then stays where the next step uses it, which saves the device-to-host
        copy, the host CFG combine and UniPC step, and the copy back: about 2 ms of idle GPU per
        step at 480x832x9."""
        return self.device.type == "cuda" and self._one_gpu()

    def _build_transformers(self) -> None:
        from difflet.backends.cuda.wan.transformer import CudaWanTransformerApplication

        self.config = self._expert_config(self.transformer_path)
        self.transformer = CudaWanTransformerApplication(
            model_path=self.transformer_path,
            config=self.config,
            device=self.device,
            torch_compile=self.torch_compile,
            cp_degree=self._cp_degree(),
            batched_cfg=self._one_gpu(),
        )
        if not self.enable_transformer_2:
            return
        if os.path.exists(os.path.join(self.transformer_2_path, "config.json")):
            # Both A14B experts share one config, but read the second one's own config.json
            # anyway: a variant where they diverge would otherwise load against the wrong
            # geometry.
            self.transformer_2 = CudaWanTransformerApplication(
                model_path=self.transformer_2_path,
                config=self._expert_config(self.transformer_2_path),
                device=self.device,
                torch_compile=self.torch_compile,
                cp_degree=self._cp_degree(),
                batched_cfg=self._one_gpu(),
            )
        elif _read_boundary_ratio(self.model_path) is not None:
            # boundary_ratio marks a two-expert (Wan 2.2) snapshot; without transformer_2
            # the low-noise steps would silently run on the high-noise expert.
            raise FileNotFoundError(
                f"{self.transformer_2_path!r} is missing: {self.model_path!r} is a two-expert "
                "Wan 2.2 snapshot (model_index.json has boundary_ratio), so this is a "
                "partial download. Re-download the snapshot, or pass "
                "enable_transformer_2=False to run the high-noise expert alone."
            )

    def _cp_degree(self) -> int:
        return int(self.parallel.cp_degree)

    def _expert_config(self, transformer_path: str) -> WanDiTConfig:
        parallel = self.parallel
        cfg_parallel = bool(getattr(parallel, "cfg_parallel_enabled", False))
        return WanDiTConfig.from_pretrained(
            transformer_path,
            height=self.shape["height"],
            width=self.shape["width"],
            num_frames=self.shape["num_frames"],
            text_seq_len=self.text_seq_len,
            # CFG-parallel: the orchestrator's cfg branch hands the expert the
            # [uncond, cond] stack and the modeling asserts batch 2, so the warm-up and
            # the input contract are batch 2 too.
            batch_size=2 if cfg_parallel else self.batch_size,
            tp_degree=int(getattr(parallel, "tp_degree", 1) or 1),
            torch_dtype=self.dtype,
            # Context parallel: each process holds one sequence shard of every forward and
            # the modeling scatters and gathers it; the orchestrator's calls are unchanged.
            context_parallel_enabled=self._cp_degree() > 1,
            cp_mode=parallel.cp_mode,
            cfg_parallel_enabled=cfg_parallel,
            sp_enabled=bool(getattr(parallel, "sp_enabled", False)),
        )

    def named_transformers(self):
        named = [("transformer", self.transformer)]
        if self.transformer_2 is not None:
            named.append(("transformer_2", self.transformer_2))
        return named

    # ------------------------------------------------ encoders / VAE / loop

    def load_companions(self) -> None:
        """UMT5 and the VAE on the device (or the injected callables), then the orchestrator."""
        from difflet.models.wan.pipeline import WanOrchestrator

        if self.load_text_encoder:
            self.text_encoder = _CudaTextEncoder(
                self.model_path,
                int(self.config.text_dim),
                self.text_seq_len,
                self.dtype,
                self.device,
            )
        else:
            self.text_encoder = self.kwargs.get("text_encoder")
        if self.load_vae:
            from diffusers import AutoencoderKLWan

            vae = AutoencoderKLWan.from_pretrained(
                os.path.join(self.model_path, "vae"), torch_dtype=self.dtype
            )
            vae = vae.to(self.device).eval()
            vae.requires_grad_(False)
            self.vae_decoder = _CudaVaeDecoder(vae)
        else:
            self.vae_decoder = self.kwargs.get("vae_decoder")

        batched_cfg = self._one_gpu()
        transformer_2 = None
        if self.transformer_2 is not None:
            transformer_2 = _CudaDiT(
                self.transformer_2, self.dtype, self.device, self.timestep_dtype, batched_cfg
            )
        self.pipeline = WanOrchestrator(
            model_path=self.model_path,
            text_encoder=self.text_encoder,
            transformer=_CudaDiT(
                self.transformer, self.dtype, self.device, self.timestep_dtype, batched_cfg
            ),
            transformer_2=transformer_2,
            vae_decoder=self.vae_decoder,
            dtype=self.dtype,
            height=self.shape["height"],
            width=self.shape["width"],
            num_frames=self.shape["num_frames"],
            max_text_length=self.text_seq_len,
            teacache_cadence=self.teacache_cadence,
        )

    # ------------------------------------------------------------- DiT API

    def dit_input_contract(self) -> dict[str, dict[str, Any]]:
        cfg = self._require_transformer("input contract").dit_config
        batch = int(cfg.batch_size)
        return {
            "hidden_states": {
                "shape": (
                    batch,
                    int(cfg.in_channels),
                    cfg.latent_frames,
                    cfg.latent_height,
                    cfg.latent_width,
                ),
                "dtype": self.dtype,
            },
            "timestep": {"shape": (batch,), "dtype": self.dtype},
            "encoder_hidden_states": {
                "shape": (batch, int(cfg.text_seq_len), int(cfg.text_dim)),
                "dtype": self.dtype,
            },
        }

    # ---------------------------------------------------------- generation

    def _low_noise_guidance_scale(self, guidance_scale_2: float | None) -> float | None:
        """The scale the orchestrator applies below the expert boundary, or ``None`` when the
        snapshot has no boundary, where a given value would be accepted and never read."""
        if self.pipeline.boundary_ratio is None:
            if guidance_scale_2 is not None:
                raise ValueError(
                    f"guidance_scale_2 has no effect on {self.model_path!r}: it has one "
                    "transformer and no expert boundary (model_index.json has no "
                    "boundary_ratio), so every step uses guidance_scale"
                )
            return None
        if guidance_scale_2 is None:
            return DEFAULT_GUIDANCE_SCALE_2
        return float(guidance_scale_2)

    def generate(
        self,
        prompt: str | list[str],
        *,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        guidance_scale_2: float | None = None,
        negative_prompt: str | list[str] | None = None,
        seed: int | None = None,
        latents: torch.Tensor | None = None,
        num_frames: int | None = None,
        output_type: str = "pt",
    ):
        """Text → video through the orchestrator's denoise loop with the snapshot's experts.

        ``latents`` is ``(B, C, F', H', W')`` initial noise used verbatim (the end-to-end
        oracle feeds the same tensor to stock diffusers); otherwise ``seed`` draws it with a
        host generator (``prepare_latents`` draws on the host). On one GPU the loop then runs
        on the device (``_device_loop``). One shape is loaded, so a different ``num_frames``
        is refused.

        ``guidance_scale_2`` is the low-noise stage's scale on a snapshot with an expert
        boundary (Wan 2.2; ``DEFAULT_GUIDANCE_SCALE_2`` when unset). A snapshot without one
        (Wan 2.1) runs every step at ``guidance_scale`` and refuses ``guidance_scale_2``.

        Returns the ``(B, 3, F, H, W)`` frames tensor in ``[-1, 1]`` for ``"pt"``, the
        latents for ``"latent"``.
        """
        if self.pipeline is None:
            raise RuntimeError("application is not loaded; call load() first")
        guidance_scale_2 = self._low_noise_guidance_scale(guidance_scale_2)
        if not isinstance(prompt, str) and len(prompt) > 1:
            raise NotImplementedError(
                f"Wan generates one prompt at a time on the GPU flow, got {len(prompt)}; "
                "batch > 1 is not supported yet"
            )
        loaded_frames = self.shape["num_frames"]
        if num_frames is not None and int(num_frames) != loaded_frames:
            raise ValueError(
                f"Wan was loaded for num_frames={loaded_frames}, got num_frames={num_frames}; "
                "one shape per process (more is not supported yet)"
            )
        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(int(seed))
        if self._device_loop():
            if latents is None:
                latents = self.pipeline.prepare_latents(
                    batch_size=1,
                    channels=int(self.config.in_channels),
                    num_frames=loaded_frames,
                    dtype=torch.float32,
                    generator=generator,
                )
            latents = latents.to(self.device, torch.float32)
        try:
            out = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=int(num_inference_steps),
                guidance_scale=float(guidance_scale),
                guidance_scale_2=guidance_scale_2,
                latents=latents,
                channels=int(self.config.in_channels),
                num_frames=loaded_frames,
                generator=generator,
                output_type=output_type,
                return_dict=False,
            )[0]
            return out.cpu()  # the latents of a device loop; frames are host tensors already
        finally:
            # The per-request text K/V (cached_forward.py) hold memory only while it runs.
            for dit in (self.pipeline.transformer, self.pipeline.transformer_2):
                if dit is not None:
                    dit.release()


__all__ = [
    "CudaWanApplication",
    "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_GUIDANCE_SCALE_2",
    "DEFAULT_STEPS",
]
