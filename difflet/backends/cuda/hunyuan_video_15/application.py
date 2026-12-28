"""Standard 1.5 conditioning, CFG and scheduler semantics from the Diffusers driver."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from difflet.backends.cuda.hunyuan_video_15.conditioning import configure_conditioning
from difflet.backends.cuda.hunyuan_video_15.dit_config import HunyuanVideo15DiTConfig
from difflet.backends.gpu.application import GpuApplication
from difflet.models.hunyuan_video_15.spec import SPEC


class HunyuanVideo15DiTAdapter(torch.nn.Module):
    def __init__(self, component):
        super().__init__()
        self.component = component
        self.config = component.dit_config

    @property
    def dtype(self):
        return self.component.dtype

    @property
    def device(self):
        return self.component.device

    @contextmanager
    def cache_context(self, name):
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
        # Every input is cast to the transformer's dtype, as Diffusers' HunyuanVideo 1.5 driver
        # does. Unlike the original HunyuanVideo adapter, the timestep is not kept in FP32.
        values = (
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_attention_mask_2,
            image_embeds,
        )
        inputs = tuple(
            t.to(device=self.device, dtype=torch.bool if i in (3, 5) else self.dtype)
            for i, t in enumerate(values)
        )
        result = self.component(*inputs, return_dict=False)[0]
        return Transformer2DModelOutput(sample=result) if return_dict else (result,)


class CudaHunyuanVideo15Application(GpuApplication):
    spec = SPEC

    def _configure(self, kwargs):
        self.local_files_only = bool(kwargs.get("local_files_only", True))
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
        self.adapter = HunyuanVideo15DiTAdapter(self.transformer)

    def load_companions(self):
        from diffusers import HunyuanVideo15Pipeline
        from difflet.backends.cuda.hunyuan_video_15.fused_adaln import _sub_enabled

        base = HunyuanVideo15Pipeline.from_pretrained(
            self.model_path,
            transformer=None,
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
        )
        # Diffusers' native overlapping spatial tiles (256 px, 25% overlap) keep the decode
        # within one GPU at 121 frames. On >=120 GiB GPUs at <=480x848x49, untiled decode
        # stays well under 60 GiB peak and avoids redundant overlap convolutions.
        use_untiled_vae = False
        if _sub_enabled("DIFFLET_HV15_UNTILED_VAE", True) and self.device.type == "cuda":
            total_vram = torch.cuda.get_device_properties(self.device).total_memory
            voxel_count = (
                self.shape["height"] * self.shape["width"] * self.shape["num_frames"]
            )
            if total_vram >= 120 * (1024**3) and voxel_count <= 480 * 848 * 49:
                use_untiled_vae = True
        if use_untiled_vae:
            base.vae.disable_tiling()
            print(
                f"[difflet hv15 candidate] runtime_hit untiled_vae=True "
                f"shape={self.shape['height']}x{self.shape['width']}x{self.shape['num_frames']}",
                flush=True,
            )
        else:
            base.vae.enable_tiling()
        for name in ("text_encoder", "text_encoder_2", "vae"):
            getattr(base, name).to(self.device).requires_grad_(False).eval()
        self.pipe = HunyuanVideo15Pipeline(**{**base.components, "transformer": self.adapter})
        configure_conditioning(self.pipe)
        self._guider_config = dict(base.guider.config)
        self._postproc_pin_buf = None
        self._logged_fast_postproc = False

        # Hook scheduler.set_timesteps so deterministic schedules precompute AdaLN modulations once.
        mod = getattr(self.transformer, "module", None)
        if mod is not None and hasattr(mod, "precompute_modulation_table"):
            from functools import wraps

            orig_set_timesteps = self.pipe.scheduler.set_timesteps

            @wraps(orig_set_timesteps)
            def _precomputing_set_timesteps(*args, **kwargs):
                res = orig_set_timesteps(*args, **kwargs)
                ts = getattr(self.pipe.scheduler, "timesteps", None)
                if ts is not None and isinstance(ts, torch.Tensor) and ts.numel() > 0:
                    mod.precompute_modulation_table(ts)
                return res

            self.pipe.scheduler.set_timesteps = _precomputing_set_timesteps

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
        from difflet.backends.cuda.hunyuan_video_15.fused_adaln import _sub_enabled

        if _sub_enabled("DIFFLET_HV15_FAST_POSTPROC", True) and output.is_cuda:
            if not getattr(self, "_logged_fast_postproc", False):
                self._logged_fast_postproc = True
                print("[difflet hv15 candidate] runtime_hit fast_postproc=True", flush=True)
            gpu_fp32 = (output.float() * 2.0 - 1.0).permute(0, 2, 1, 3, 4).contiguous()
            pin_buf = getattr(self, "_postproc_pin_buf", None)
            if pin_buf is None or tuple(pin_buf.shape) != tuple(gpu_fp32.shape):
                pin_buf = torch.empty(gpu_fp32.shape, dtype=torch.float32, pin_memory=True)
                self._postproc_pin_buf = pin_buf
            pin_buf.copy_(gpu_fp32, non_blocking=False)
            return pin_buf.clone()
        return output.permute(0, 2, 1, 3, 4).to(device="cpu", dtype=torch.float32) * 2 - 1
