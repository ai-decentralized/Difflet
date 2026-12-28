"""Difflet HunyuanVideo transformer through the shared GPU component lifecycle.

Each rank keeps its tensor-parallel shards of the diffusers checkpoint (at tp=1 the full
tensors load as they are). Under ``torchrun`` with ``--tp-degree N`` the modeling's Megatron
layers run their collectives over the TP group, the AdaLN modulation linears are made
column-parallel as on Trainium, and ``--sp`` shards the video stream of the dual-stream blocks
across the group. The reference-rounding swaps in ``numerics.py`` apply at tp=1 only.
"""

from __future__ import annotations

import torch

from difflet.backends._torch_megatron.checkpoint import build_weight_map
from difflet.backends.gpu.application import GpuComponent
from difflet.backends.cuda.hunyuan_video.checkpoint import split_single_block_projections
from difflet.backends.cuda.hunyuan_video.dit_config import HunyuanVideoDiTConfig
from difflet.pipeline.parallel_mesh import MeshSpec


class CudaHunyuanVideoTransformerApplication(GpuComponent):
    """The DiT on one GPU, sharded over a TP group (see the module docstring), or under context
    parallelism on each of ``config.cp_degree`` processes of a cp mesh: each carries one block of
    the video tokens through the blocks and every one returns the whole prediction."""

    # One GPU sums some BF16 GEMM partials in BF16 in the token refiner and the text stream,
    # which every CP rank computes whole, so FP32 reductions there would move a rank away from
    # one GPU. With the setting kept, the video GEMMs on a rank's half of the rows run one
    # GPU's kernels.
    cp_fp32_gemm_reductions = False

    def __init__(
        self,
        *,
        model_path: str,
        config: HunyuanVideoDiTConfig,
        device=None,
        torch_compile=False,
    ):
        super().__init__(
            config=MeshSpec(cp=config.cp_degree, tp=int(config.tp_degree)),
            device=device,
            dtype=config.torch_dtype,
            torch_compile=torch_compile,
        )
        self.model_path = model_path
        self.dit_config = config

    def _refuse_load_without_its_world(self):
        """A tp>1 or cp>1 transformer holds one weight shard or one block of the video tokens per
        process: loading it needs a process group of the mesh's world size (the CLI re-execs
        itself under torchrun for this). Refuse before the weights are read rather than fail in
        the warm-up's first collective. Compile needs no group: the CLI parent writes the manifest
        before torchrun starts the ranks."""
        need = self.config.world_size
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"HunyuanVideo on mesh {self.config} runs one process per GPU on {need} GPUs, "
                f"but this process has {'no' if have is None else f'a world-{have}'} "
                "torch.distributed process group: run under "
                f"`torchrun --nproc_per_node={need}` (the difflet CLI does this for --tp-degree "
                "and --cp-degree)"
            )

    def load(
        self, compiled_model_path, start_rank_id=None, local_ranks_size=None, skip_warmup=False
    ):
        self._refuse_load_without_its_world()
        super().load(
            compiled_model_path,
            start_rank_id=start_rank_id,
            local_ranks_size=local_ranks_size,
            skip_warmup=skip_warmup,
        )

    def build_module(self):
        from accelerate import init_empty_weights

        from difflet.backends.cuda.hunyuan_video.modeling import (
            CudaHunyuanVideoTransformer3DModel,
        )

        self._init_runtime()
        with init_empty_weights(include_buffers=False):
            module = CudaHunyuanVideoTransformer3DModel(self.dit_config).to(dtype=self.dtype)
            if self._mesh().tp > 1:
                from difflet.models.hunyuan_video.modeling_hunyuan_video import (
                    shard_modulation_linears,
                )

                # The blocks' AdaLN linears are 6.8 GB of plain nn.Linear in bf16; each rank
                # loads its rows of the unchanged checkpoint keys instead.
                shard_modulation_linears(module)
        return module

    def get_state_dict(self):
        """The full checkpoint under the modeling's names; the base class keeps this rank's
        shards of it (norms and row-parallel biases load whole)."""
        from safetensors.torch import load_file

        state = {}
        for file in sorted(set(build_weight_map(self.model_path).values())):
            state.update(load_file(file))
        cfg = self.dit_config
        return split_single_block_projections(
            state, num_single_layers=cfg.num_single_layers, inner_dim=cfg.inner_dim, clone=False
        )

    def repeated_blocks(self, module):
        return [module.transformer_blocks, module.single_transformer_blocks]

    def _prepare_module(self):
        # Keep the shared GPU lifecycle unchanged; only Hunyuan requests these
        # BF16 cast-preserving compiler options.
        if self.module is None:
            module = self.build_module()
            if any(p.is_meta for p in module.parameters()) or any(
                b.is_meta for b in module.buffers()
            ):
                from difflet.backends._torch_megatron.weights import materialize_meta_

                materialize_meta_(module, device=self.device, dtype=self.dtype)
            self.load_weights(module)
            module.to(self.device).requires_grad_(False).eval()
            self._assert_on_device(module)
            self.apply_load_time_swaps(module)
            from difflet.backends.cuda.hunyuan_video.fused_ops import (
                install_hv10_fast_runner,
                opt_enabled,
            )

            use_hv10_opt = (
                opt_enabled()
                and self.config.tp == 1
                and self.config.cp == 1
                and not self.dit_config.sp_enabled
            )
            if use_hv10_opt:
                install_hv10_fast_runner(
                    module, mode_label="compiled" if self.torch_compile else "eager"
                )
            elif self.torch_compile:
                from difflet.backends.gpu.application import COMPILE_MODE

                options = {
                    **torch._inductor.list_mode_options(COMPILE_MODE),
                    "emulate_precision_casts": True,
                    "max_autotune_gemm_backends": "ATEN",
                }
                for blocks in self.repeated_blocks(module):
                    for i, block in enumerate(blocks):
                        blocks[i] = torch.compile(
                            block, dynamic=self.compile_dynamic, fullgraph=False, options=options
                        )
            self.module = module
        return self.module

    def apply_load_time_swaps(self, module):
        from difflet.backends.cuda.hunyuan_video.numerics import (
            fuse_single_projection,
            restore_reference_row_bias,
        )

        self.numerics_swaps = {"projections": 0, "biased_rows": 0}
        # At tp > 1 the split projections and the row-parallel layers each reduce a partial
        # over the TP group, which the fused and biased reference layers would drop.
        if self.config.tp == 1:
            self.numerics_swaps = {
                "projections": sum(
                    fuse_single_projection(block, tp_degree=self.config.tp)
                    for block in module.single_transformer_blocks
                ),
                "biased_rows": restore_reference_row_bias(module, tp_degree=self.config.tp),
            }
        from difflet.backends.cuda.hunyuan_video.fused_ops import opt_enabled

        if self.torch_compile and not (
            opt_enabled()
            and self.config.tp == 1
            and self.config.cp == 1
            and not self.dit_config.sp_enabled
        ):
            from difflet.backends.cuda.hunyuan_video.numerics import (
                preserve_reference_compiled_ops,
            )

            self.reference_compile_ops = preserve_reference_compiled_ops(
                self.repeated_blocks(module)
            )

    def get_example_inputs(self):
        cfg = self.dit_config
        mask = torch.arange(cfg.text_seq_len)[None] < min(37, cfg.text_seq_len)
        return (
            torch.zeros(
                1,
                cfg.in_channels,
                cfg.latent_frames,
                cfg.latent_height,
                cfg.latent_width,
                dtype=self.dtype,
            ),
            torch.zeros(1, dtype=torch.float32),
            torch.zeros(1, cfg.text_seq_len, cfg.text_embed_dim, dtype=self.dtype),
            mask,
            torch.zeros(1, cfg.pooled_projection_dim, dtype=self.dtype),
            torch.tensor([6.0], dtype=self.dtype) * 1000,
        )
