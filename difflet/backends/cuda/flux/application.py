"""Flux on the GPU flow: Difflet's DiT inside diffusers' ``FluxPipeline``.

The DiT is ``CudaFluxTransformerApplication`` (the neutral ``NeuronFluxTransformer2DModel`` on
``difflet.ops``), wrapped in ``FluxDiTAdapter`` so that diffusers' own ``FluxPipeline`` drives
CLIP, T5, the scheduler, the DiT and the VAE on one device. Only the DiT is Difflet code.
Under context parallelism each process runs the whole pipeline on its own GPU, and the DiT
splits its tokens over them (``modeling.py``).

``__call__`` accepts a ``FluxDiTInputBundle`` or the six DiT tensors as keywords (parity
scripts), and ``prompt=`` for the whole text-to-image path.

**TeaCache.** ``teacache_cadence`` (``--teacache-cadence N``) is the probe-free fixed cadence
of the Trainium and TPU loops: inside ``[warmup, steps - cooldown)`` every N-th step reuses the
last full step's prediction plus its residual instead of running the DiT. FluxPipeline's loop is
stock diffusers, so the adapter does the skipping (``difflet/backends/gpu/teacache.py``). The
decision depends on the step index alone, so under tensor and sequence parallelism every rank
skips the same steps. The modes that need a calibration file or a per-step signal are refused
(``SPEC``).
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch

from difflet.backends.gpu.application import GpuApplication
from difflet.models.flux.contract import FluxDiTInputBundle
from difflet.models.flux.dit_config import FluxDiTConfig
from difflet.models.flux.spec import MAX_SEQUENCE_LENGTH, SPEC

DEFAULT_STEPS = SPEC.default_steps
DEFAULT_GUIDANCE_SCALE = SPEC.default_guidance_scale


class CudaFluxApplication(GpuApplication):
    spec = SPEC
    input_bundle_type = FluxDiTInputBundle

    def _configure(self, kwargs: dict[str, Any]) -> None:
        self.load_text_encoders = bool(kwargs.get("load_text_encoders", True))
        self.load_vae = bool(kwargs.get("load_vae", True))
        self.local_files_only = bool(kwargs.get("local_files_only", True))
        if kwargs.get("fuse_proj_out") and int(self.parallel.tp_degree) > 1:
            # The fused gemm would drop the reduce of the split projections' partials.
            raise ValueError("fuse_proj_out runs at tp_degree 1 only")
        cadence = kwargs.get("teacache_cadence")
        self.teacache = None
        if cadence is not None:
            from difflet.backends.gpu.teacache import CadenceTeaCache

            self.teacache = CadenceTeaCache(
                int(cadence),
                model=self.spec.model_type,
                shape_label=f"{self.shape['height']}x{self.shape['width']}",
            )
        self.adapter = None
        self.pipe = None

    def _build_transformers(self) -> None:
        from difflet.backends.cuda.flux.transformer import (
            CudaFluxTransformerApplication,
            FluxDiTAdapter,
        )

        parallel = self.parallel
        # Context parallelism: every process runs the whole pipeline on the same inputs, and
        # the DiT splits the tokens over the CP group (``modeling.py``).
        cp_degree = int(parallel.cp_degree)
        self.config = FluxDiTConfig.from_pretrained(
            self.transformer_path,
            height=self.shape["height"],
            width=self.shape["width"],
            tp_degree=int(parallel.tp_degree),
            sp_enabled=bool(parallel.sp_enabled),
            torch_dtype=self.dtype,
            context_parallel_enabled=cp_degree > 1,
            cp_mode=parallel.cp_mode,
        )
        self.transformer = CudaFluxTransformerApplication(
            model_path=self.transformer_path,
            config=self.config,
            device=self.device,
            torch_compile=self.torch_compile,
            fuse_proj_out=bool(self.kwargs.get("fuse_proj_out", False)),
            cp_degree=cp_degree,
        )
        self.adapter = FluxDiTAdapter(self.transformer, teacache=self.teacache)

    # ------------------------------------------------ encoders / VAE / loop

    def load_companions(self) -> None:
        """CLIP, T5, tokenizers, scheduler and VAE from the snapshot, on the device, around
        the adapter.

        ``from_pretrained`` checks a passed component against ``model_index.json``'s class
        (``FluxTransformer2DModel``, a diffusers ``ModelMixin``) and refuses the adapter, so
        the transformer is skipped there (``transformer=None``) and the pipeline is rebuilt
        with the adapter through the constructor, which takes any module. The components are
        moved one by one: ``pipe.to(device)`` would also move the adapter's DiT.
        """
        from diffusers import FluxPipeline

        skipped: dict[str, None] = {"transformer": None}
        if not self.load_text_encoders:
            skipped.update(text_encoder=None, text_encoder_2=None)
        if not self.load_vae:
            skipped["vae"] = None
        base = FluxPipeline.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
            **skipped,
        )
        for name in ("text_encoder", "text_encoder_2", "vae"):
            module = getattr(base, name, None)
            if module is not None:
                module.to(self.device)
        self.pipe = FluxPipeline(**{**base.components, "transformer": self.adapter})

    # ------------------------------------------------------------- DiT API

    def dit_input_contract(self) -> dict[str, dict[str, Any]]:
        cfg = self._require_transformer("input contract").dit_config
        batch = 1
        image_seq_len = int(cfg.image_seq_len)
        return {
            "hidden_states": {
                "shape": (batch, image_seq_len, int(cfg.in_channels)),
                "dtype": self.dtype,
            },
            "encoder_hidden_states": {
                "shape": (batch, MAX_SEQUENCE_LENGTH, int(cfg.joint_attention_dim)),
                "dtype": self.dtype,
            },
            "pooled_projections": {
                "shape": (batch, int(cfg.pooled_projection_dim)),
                "dtype": self.dtype,
            },
            "timestep": {"shape": (batch,), "dtype": self.dtype},
            # schnell (guidance_embeds=False) takes an empty guidance tensor.
            "guidance": {"shape": (batch,) if cfg.guidance_embeds else (0,), "dtype": self.dtype},
            "image_rotary_emb": {
                "shape": (MAX_SEQUENCE_LENGTH + image_seq_len, int(cfg.attention_head_dim), 2),
                "dtype": self.dtype,
            },
        }

    # ---------------------------------------------------------- generation

    def generate(
        self,
        prompt: str | list[str],
        *,
        num_inference_steps: int = DEFAULT_STEPS,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        seed: int | None = None,
        latents: torch.Tensor | None = None,
        height: int | None = None,
        width: int | None = None,
        output_type: str = "pil",
    ):
        """Text → image on the device through ``FluxPipeline`` with the Difflet DiT.

        ``latents`` is packed ``(B, S, 64)`` initial noise used verbatim (the end-to-end
        oracle feeds the same tensor to stock diffusers); otherwise ``seed`` draws it.
        ``guidance_scale`` is FLUX.1-dev's distilled guidance (one pass, no CFG); for
        schnell (``guidance_embeds=False``) FluxPipeline does not pass it to the DiT.

        Returns the images for ``"pil"``/``"np"``, and the ``FluxPipelineOutput`` for
        ``"pt"``/``"latent"``.
        """
        if self.pipe is None:
            raise RuntimeError("application is not loaded; call load() first")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
        steps = int(num_inference_steps)
        teacache = (
            contextlib.nullcontext() if self.teacache is None else self.teacache.request(steps)
        )
        with teacache:
            out = self.pipe(
                prompt=prompt,
                height=int(height or self.shape["height"]),
                width=int(width or self.shape["width"]),
                num_inference_steps=steps,
                guidance_scale=float(guidance_scale),
                generator=generator,
                latents=latents,
                output_type=output_type,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
            )
        if output_type in {"pt", "latent"}:
            return out
        return out.images


__all__ = ["CudaFluxApplication", "DEFAULT_GUIDANCE_SCALE", "DEFAULT_STEPS"]
