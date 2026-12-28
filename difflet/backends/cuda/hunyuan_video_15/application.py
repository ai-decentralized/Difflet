"""Standard 1.5 conditioning, CFG and scheduler semantics from the Diffusers driver.

**TeaCache.** ``teacache_cadence`` (``--teacache-cadence N``) is the probe-free fixed cadence of
the Trainium loop: inside ``[warmup, steps - cooldown)`` every N-th step reuses the last full
step's prediction plus its residual instead of running the DiT. HunyuanVideo15Pipeline's loop is
stock diffusers, so the adapter does the skipping (``difflet/backends/gpu/teacache.py``). The
guider calls the DiT once per branch and step, in ``cache_context("pred_cond")`` and
``cache_context("pred_uncond")``, and each branch extrapolates its own prediction. The
checkpoint's guider combines the two linearly with a fixed scale on every step, so this equals
extrapolating the guided prediction, which is what the Trainium loop caches; a guider that left
CFG off on some steps would fail the request's per-branch step count. The decision depends on
the step index alone, so under CFG-parallel, tensor, sequence and context parallelism every
rank skips the same steps, and CFG-parallel's all-gather of the two predictions runs on every
step, skipped or not. The modes that need a calibration file or a per-step signal are refused
(``SPEC``).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import partial

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from difflet.backends.cuda.hunyuan_video_15.conditioning import configure_conditioning
from difflet.backends.cuda.hunyuan_video_15.dit_config import HunyuanVideo15DiTConfig
from difflet.backends.gpu.application import GpuApplication
from difflet.backends.gpu.teacache import CadenceTeaCache
from difflet.models.hunyuan_video_15.spec import SPEC


class HunyuanVideo15DiTAdapter(torch.nn.Module):
    """The transformer with the call signature HunyuanVideo15Pipeline uses. With a
    ``CadenceTeaCache`` (``--teacache-cadence``) a call on a skipped step returns its branch's
    cached extrapolation instead of running the transformer."""

    def __init__(self, component, teacache: CadenceTeaCache | None = None):
        super().__init__()
        self.component = component
        self.teacache = teacache
        self.config = component.dit_config

    @property
    def dtype(self):
        return self.component.dtype

    @property
    def device(self):
        return self.component.device

    @contextmanager
    def cache_context(self, name):
        """The guider enters this around each branch's call; its name is the TeaCache branch
        whose cache the call uses. Without TeaCache nothing is cached across it."""
        with nullcontext() if self.teacache is None else self.teacache.branch(name):
            yield

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_attention_mask_2,
        image_embeds,
        attention_kwargs=None,
        return_dict=True,
    ):
        dit = partial(
            self._dit,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_attention_mask_2,
            image_embeds,
        )
        result = dit() if self.teacache is None else self.teacache(dit)
        return Transformer2DModelOutput(sample=result) if return_dict else (result,)

    def _dit(self, *values):
        # Every input is cast to the transformer's dtype, as Diffusers' HunyuanVideo 1.5 driver
        # does. Unlike the original HunyuanVideo adapter, the timestep is not kept in FP32.
        inputs = tuple(
            t.to(device=self.device, dtype=torch.bool if i in (3, 5) else self.dtype)
            for i, t in enumerate(values)
        )
        return self.component(*inputs, return_dict=False)[0]


class CudaHunyuanVideo15Application(GpuApplication):
    spec = SPEC

    def _configure(self, kwargs):
        self.local_files_only = bool(kwargs.get("local_files_only", True))
        cadence = kwargs.get("teacache_cadence")
        self.teacache = None
        if cadence is not None:
            height, width, frames = (self.shape[k] for k in ("height", "width", "num_frames"))
            self.teacache = CadenceTeaCache(
                int(cadence), model=self.spec.model_type, shape_label=f"{height}x{width}x{frames}"
            )
        self.pipe = None
        self.adapter = None
        self._guider_config = None

    def _build_transformers(self):
        from difflet.backends.cuda.hunyuan_video_15.transformer import (
            CudaHunyuanVideo15TransformerApplication,
        )

        # Context parallelism: every process runs the whole pipeline on the same inputs, and
        # the transformer splits the video tokens over the CP group (``modeling.py``).
        self.config = HunyuanVideo15DiTConfig.from_pretrained(
            self.transformer_path,
            **self.shape,
            torch_dtype=self.dtype,
            tp_degree=int(self.parallel.tp_degree),
            sp_enabled=bool(self.parallel.sp_enabled),
            cp_degree=int(self.parallel.cp_degree),
            cp_mode=self.parallel.cp_mode,
        )
        self.transformer = CudaHunyuanVideo15TransformerApplication(
            model_path=self.transformer_path,
            config=self.config,
            device=self.device,
            torch_compile=self.torch_compile,
            cfg_parallel=self.parallel.cfg_parallel_enabled,
        )
        self.adapter = HunyuanVideo15DiTAdapter(self.transformer, teacache=self.teacache)

    def load_companions(self):
        from diffusers import HunyuanVideo15Pipeline

        base = HunyuanVideo15Pipeline.from_pretrained(
            self.model_path,
            transformer=None,
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
        )
        # Diffusers' native overlapping spatial tiles (256 px, 25% overlap) keep the decode
        # within one GPU at 121 frames.
        base.vae.enable_tiling()
        for name in ("text_encoder", "text_encoder_2", "vae"):
            getattr(base, name).to(self.device).requires_grad_(False).eval()
        self.pipe = HunyuanVideo15Pipeline(**{**base.components, "transformer": self.adapter})
        configure_conditioning(self.pipe)
        self._guider_config = dict(base.guider.config)

    def dit_input_contract(self):
        c = self._require_transformer("input contract").dit_config
        shapes = (
            ("hidden_states", (1, c.in_channels, c.latent_frames, c.latent_height, c.latent_width)),
            ("timestep", (1,)),
            ("encoder_hidden_states", (1, c.text_seq_len, c.text_embed_dim)),
            ("encoder_attention_mask", (1, c.text_seq_len)),
            ("encoder_hidden_states_2", (1, c.text_2_seq_len, c.text_embed_2_dim)),
            ("encoder_attention_mask_2", (1, c.text_2_seq_len)),
            ("image_embeds", (1, c.image_tokens, c.image_embed_dim)),
        )
        return {
            name: {"shape": shape, "dtype": torch.bool if "mask" in name else self.dtype}
            for name, shape in shapes
        }

    def generate(
        self,
        prompt,
        *,
        negative_prompt=None,
        num_inference_steps=50,
        guidance_scale=6.0,
        seed=None,
        latents=None,
        output_type="pt",
        height=None,
        width=None,
        num_frames=None,
    ):
        from diffusers import ClassifierFreeGuidance

        from difflet.backends.cuda.hunyuan_video_15.guidance import CfgParallelGuidance

        if self.pipe is None:
            raise RuntimeError("application is not loaded; call load() first")
        if not isinstance(prompt, str):
            raise ValueError("HunyuanVideo 1.5 generates one prompt per request")
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be at least 1")
        for key, value in (("height", height), ("width", width), ("num_frames", num_frames)):
            if value is not None and value != self.shape[key]:
                raise ValueError(f"{key} differs from the loaded shape {self.shape[key]}")
        if output_type not in ("pt", "latent"):
            raise ValueError("HunyuanVideo 1.5 output_type must be pt or latent")
        generator = None
        if latents is not None:
            c = self.config
            expected = (1, c.out_channels, c.latent_frames, c.latent_height, c.latent_width)
            if tuple(latents.shape) != expected:
                raise ValueError(f"latents must have shape {expected}")
        elif seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        guider = (
            CfgParallelGuidance if self.parallel.cfg_parallel_enabled else ClassifierFreeGuidance
        )
        self.pipe.guider = guider.from_config(
            {**self._guider_config, "guidance_scale": float(guidance_scale)}
        )
        with nullcontext() if self.teacache is None else self.teacache.request(num_inference_steps):
            output = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=self.shape["height"],
                width=self.shape["width"],
                num_frames=self.shape["num_frames"],
                num_inference_steps=num_inference_steps,
                generator=generator,
                latents=latents,
                output_type=output_type,
            ).frames
        if output_type == "latent":
            return output
        return output.permute(0, 2, 1, 3, 4).to(device="cpu", dtype=torch.float32) * 2 - 1
