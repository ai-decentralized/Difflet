"""LTX-2 audiovisual transformer on the generic single-device GPU lifecycle."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch

from difflet.backends._torch_megatron.checkpoint import load_checkpoint_into
from difflet.backends.cuda.ltx_2.dit_config import Ltx2DiTConfig
from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.gpu.application import GpuComponent
from difflet.pipeline.parallel_mesh import MeshSpec


class CudaLtx2TransformerApplication(GpuComponent):
    """Strict diffusers checkpoint loading and the ten-tensor Difflet DiT interface.

    Under CFG-parallel two processes each hold the whole transformer on a cfg=2 mesh: the
    module splits guidance's batch of 2 by cfg rank and all-gathers both outputs, so every
    rank returns the full batch. The warm-up's example inputs are then batch 2.

    Under tensor parallelism ``tp_degree`` processes each hold their shard of every block on a
    tp mesh and read only that slice of the checkpoint; every rank returns the full prediction.
    With CFG-parallel as well the mesh is cfg=2 x tp, one TP group per CFG branch.
    """

    # Fused bf16 modulation and gated residuals must retain eager intermediate
    # rounding. Otherwise small block differences accumulate during denoising.
    compile_options = {
        "emulate_precision_casts": True,
        # Expanded-bias GEMM autotuning can select different BF16 rounding from
        # eager addmm. Retain eager's GEMM selection while compiling the block.
        "max_autotune": False,
        "max_autotune_gemm": False,
    }

    def __init__(
        self,
        *,
        model_path: str,
        config: Ltx2DiTConfig,
        device=None,
        torch_compile: bool = False,
        generation_profile: str = "diffusers",
    ):
        # The application validated the profile and dtype; the config validated itself.
        self.generation_profile = generation_profile
        mesh = MeshSpec(cfg=2 if config.cfg_parallel_enabled else 1, tp=int(config.tp_degree))
        super().__init__(
            config=mesh, device=device, dtype=config.torch_dtype, torch_compile=torch_compile
        )
        self.model_path = model_path
        self.dit_config = config
        self.load_report = None
        #: Whether load installed Difflet's transformer forward (``fused_forward.install``).
        self.difflet_forward = False

    def _refuse_load_without_its_world(self) -> None:
        """A cfg=2 or tp>1 transformer holds one CFG branch or one weight shard per process:
        loading it needs a process group of the mesh's world size (the CLI re-execs itself under
        torchrun for this). Refuse before the weights are read rather than fail in the warm-up's
        first collective. Compile needs no group: the CLI parent writes the manifest before
        torchrun starts the ranks."""
        need = self.config.world_size
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"LTX-2 {self._parallel_label()} runs one process per GPU on {need} GPUs, "
                f"but this process has {'no' if have is None else f'a world-{have}'} "
                "torch.distributed process group: run under "
                f"`torchrun --nproc_per_node={need}` (the difflet CLI does this for "
                "--cfg-parallel and --tp-degree)"
            )

    def _parallel_label(self) -> str:
        modes = ["CFG-parallel"] if self.config.cfg > 1 else []
        if self.config.tp > 1:
            modes.append(f"tensor parallelism at tp={self.config.tp}")
        return " with ".join(modes)

    def load(
        self,
        compiled_model_path,
        start_rank_id=None,
        local_ranks_size=None,
        skip_warmup: bool = False,
    ) -> None:
        self._refuse_load_without_its_world()
        super().load(
            compiled_model_path,
            start_rank_id=start_rank_id,
            local_ranks_size=local_ranks_size,
            skip_warmup=skip_warmup,
        )

    def build_module(self) -> torch.nn.Module:
        from accelerate import init_empty_weights

        from .modeling import CudaLtx2TransformerModule

        self._init_runtime()
        with init_empty_weights(include_buffers=False):
            return CudaLtx2TransformerModule(self.dit_config)

    def load_weights(self, module: torch.nn.Module) -> None:
        # Each rank reads only its slice of a sharded tensor (the dim its layer declares);
        # unsharded tensors load whole.
        self.load_report = load_checkpoint_into(
            module,
            self.model_path,
            tp_size=self._mesh().tp,
            tp_rank=parallel_mesh.get_tp_rank(),
            prefix="transformer.",
            dtype=self.dtype,
            strict=True,
        )
        if self.load_report["unexpected"]:
            raise ValueError(
                f"Unexpected LTX-2 checkpoint parameters: {self.load_report['unexpected'][:5]}"
            )

    def apply_load_time_swaps(self, module: torch.nn.Module) -> None:
        if self.generation_profile == "ltx_official_bf16":
            from .official_compatibility import (
                configure_official_forward,
                configure_official_transformer,
            )

            configure_official_transformer(module.transformer)
            configure_official_forward(module.transformer)
        if self.torch_compile:
            from .compile_policy import preserve_native_rms_norm

            preserve_native_rms_norm(module)
        elif self.device.type == "cuda":
            # Compiled blocks reach the one-pass block norm through compile_policy's operator.
            from .block_norm import install_block_norms

            install_block_norms(module)
        if (
            self.generation_profile == "diffusers"
            and self.config.tp == 1
            and self.device.type == "cuda"
        ):
            # Prompt keys and values once per request, no all-zero text bias and in eager mode
            # the fused kernels. Tensor parallelism and the official profile keep their forward.
            from .fused_forward import install

            self.difflet_forward = install(module.transformer, eager_kernels=not self.torch_compile)

    def prompt_cache(self):
        """Context for one request: with Difflet's forward installed, the prompt's keys and
        values are computed at its first transformer call and reused while the same prompt
        tensors come back (``fused_forward``); ``release_prompt_cache`` frees them before the
        request ends."""
        if not self.difflet_forward:
            return nullcontext()
        from .fused_forward import prompt_cache

        return prompt_cache(self.module.transformer)

    def release_prompt_cache(self) -> None:
        if self.difflet_forward:
            from .fused_forward import release_prompt_cache

            release_prompt_cache(self.module.transformer)

    def repeated_blocks(self, module: torch.nn.Module) -> list[torch.nn.ModuleList]:
        return [module.transformer.transformer_blocks]

    def get_example_inputs(self) -> tuple[torch.Tensor, ...]:
        from difflet.models.ltx_2.coords import make_audio_coords, make_video_coords

        cfg = self.dit_config
        # Under CFG-parallel the transformer is called with guidance's pair.
        batch = 2 if cfg.cfg_parallel_enabled else 1
        video_coords = make_video_coords(
            batch_size=batch,
            num_frames=cfg.latent_num_frames,
            height=cfg.latent_height,
            width=cfg.latent_width,
            patch_size=cfg.patch_size,
            patch_size_t=cfg.patch_size_t,
            scale_factors=cfg.vae_scale_factors,
            causal_offset=cfg.causal_offset,
            fps=cfg.frame_rate,
        )
        audio_coords = make_audio_coords(
            batch_size=batch,
            audio_num_frames=cfg.audio_num_frames,
            patch_size_t=cfg.audio_patch_size_t,
            scale_factor=cfg.audio_scale_factor,
            causal_offset=cfg.causal_offset,
            sampling_rate=cfg.audio_sampling_rate,
            hop_length=cfg.audio_hop_length,
        )
        return (
            torch.zeros(batch, cfg.video_seq_len, cfg.in_channels, dtype=self.dtype),
            torch.zeros(batch, cfg.audio_seq_len, cfg.audio_in_channels, dtype=self.dtype),
            torch.zeros(batch, cfg.text_seq_len, cfg.video_text_dim, dtype=self.dtype),
            torch.zeros(batch, cfg.text_seq_len, cfg.audio_text_dim, dtype=self.dtype),
            torch.full((batch,), 500.125, dtype=torch.float32),
            torch.full((batch,), 0.500125, dtype=torch.float32),
            torch.ones(batch, cfg.text_seq_len, dtype=torch.bool),
            torch.ones(batch, cfg.text_seq_len, dtype=torch.bool),
            video_coords,
            audio_coords,
        )


class Ltx2DiTAdapter(torch.nn.Module):
    """Expose the complete stock diffusers call on the loaded Difflet component.

    The fixed ten-tensor API remains on the component. The pipeline-facing API
    calls its loaded inner transformer directly to preserve independent modality
    timesteps, sigmas, coordinates, masks and all upstream guidance arguments.
    Both profiles call it by keyword; under CFG-parallel the module splits the call.
    """

    def __init__(self, app: CudaLtx2TransformerApplication):
        super().__init__()
        if not app.is_loaded or app.module is None:
            raise RuntimeError("LTX-2 transformer is not loaded; call load() first")
        self.app = app

    @property
    def config(self):
        return self.app.module.transformer.config

    @property
    def dtype(self) -> torch.dtype:
        return self.app.module.transformer.dtype

    @property
    def device(self) -> torch.device:
        return self.app.module.transformer.device

    @property
    def rope(self):
        return self.app.module.transformer.rope

    @property
    def audio_rope(self):
        return self.app.module.transformer.audio_rope

    @contextmanager
    def cache_context(self, name: str):
        with self.app.module.transformer.cache_context(name):
            yield

    def forward(self, **kwargs):
        return self.app.module.transformer_call(**kwargs)


__all__ = ["CudaLtx2TransformerApplication", "Ltx2DiTAdapter"]
