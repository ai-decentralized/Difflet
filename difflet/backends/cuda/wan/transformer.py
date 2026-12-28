"""One Wan DiT expert as a GPU component.

The module is the backend-neutral ``WanTransformer3DModel``
(``difflet/models/wan/modeling_wan.py``), whose ``difflet.ops`` calls bind to the
selected backend at import time. It is built on the meta device, materialized in the
requested dtype, and filled from one expert's diffusers safetensors directory
(``transformer/`` or ``transformer_2/``) through the shared checkpoint loader with
the FFN rename (``checkpoint_key``), which reads each rank's tensor-parallel slice of a sharded
tensor from the safetensors (at tp=1 every tensor loads whole). In eager mode on a
CUDA device a bf16 expert's blocks then run ``fused_block.py``'s forward where they fit the
layout it computes (``apply_load_time_swaps``).

The expert is the unit, as on TPU: Wan 2.2 A14B ships two independent experts (Wan 2.1
one) and the application decides how many are resident.
"""

from __future__ import annotations

import torch

from difflet.backends._torch_megatron.checkpoint import load_checkpoint_into
from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.gpu.application import GpuComponent, _fp32_gemm_reductions
from difflet.models.wan.dit_config import WanDiTConfig, checkpoint_key
from difflet.pipeline.parallel_mesh import MeshSpec


class CudaWanTransformerApplication(GpuComponent):
    """One Wan DiT expert on one device.

    Under CFG-parallel two processes each hold the whole expert on a cfg=2 mesh:
    the modeling scatters the [uncond, cond] batch of 2 by cfg rank and all-gathers
    the outputs, so every rank returns the full batch. ``config.batch_size`` is then 2,
    which the warm-up's example inputs follow.

    Under context parallelism ``cp_degree`` processes each hold the whole expert on a cp
    mesh: the modeling scatters the patch sequence by cp rank, attends across the CP group
    (``config.cp_mode``) and all-gathers the output, so every rank returns the full
    prediction for the same batch.

    Under tensor parallelism ``tp_degree`` processes each hold their shard of the expert on a
    tp mesh: every attention's heads and the FFN's hidden columns are split across the TP group
    and the row-parallel projections sum over it, so every rank returns the full prediction.
    With ``sp_enabled`` the patch sequence between the projections is split across the same
    group (Megatron sequence parallelism).
    """

    def __init__(
        self,
        *,
        model_path: str,
        config: WanDiTConfig,
        device=None,
        torch_compile: bool = False,
        cp_degree: int = 1,
    ):
        mesh = MeshSpec(
            cfg=2 if config.cfg_parallel_enabled else 1,
            cp=cp_degree if config.context_parallel_enabled else 1,
            tp=int(config.tp_degree),
        )
        super().__init__(
            config=mesh, device=device, dtype=config.torch_dtype, torch_compile=torch_compile
        )
        # This expert's diffusers directory (``transformer/`` or ``transformer_2/``).
        self.model_path = model_path
        self.dit_config = config
        self._fused_runner = None

    def _refuse_load_without_its_world(self) -> None:
        """A cfg=2, cp>1 or tp>1 expert holds one CFG branch, sequence shard or weight shard per
        process: loading it needs a process group of the mesh's world size (the CLI re-execs
        itself under torchrun for this). Refuse before the weights are read rather than fail in the
        warm-up's first collective. Compile needs no group: the CLI parent writes the manifest
        before torchrun starts the ranks."""
        need = int(self.config.world_size)
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"Wan on mesh {self.config} runs one process per GPU on {need} GPUs, "
                f"but this process has {'no' if have is None else f'a world-{have}'} "
                "torch.distributed process group: run under "
                f"`torchrun --nproc_per_node={need}` (the difflet CLI does this for "
                "--cfg-parallel, --cp-degree and --tp-degree)"
            )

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

        from difflet.models.wan.modeling_wan import WanTransformer3DModel

        # Before the build: WanAttention sizes its head shard from the tp size in its
        # own __init__.
        self._init_runtime()
        # include_buffers=False: the 3D RoPE frequency grid is computed for real in
        # __init__, and that arithmetic fails on meta buffers.
        with init_empty_weights(include_buffers=False):
            return WanTransformer3DModel(self.dit_config, dtype=self.dit_config.torch_dtype)

    def load_weights(self, module: torch.nn.Module) -> None:
        from difflet.backends.cuda.wan.fused_ops import (
            fast_load_wan_checkpoint,
            wan_fast_load_enabled,
        )

        if self._mesh().tp == 1 and self.device.type == "cuda" and wan_fast_load_enabled():
            fast_load_wan_checkpoint(
                module,
                self.model_path,
                dtype=self.dit_config.torch_dtype,
                device=self.device,
                rename=checkpoint_key,
                strict=True,
            )
            return
        # Each rank reads only its slice of a sharded tensor (the dim its layer declares), so the
        # host never holds the whole expert; norms and row-parallel biases load whole.
        load_checkpoint_into(
            module,
            self.model_path,
            tp_size=self._mesh().tp,
            tp_rank=parallel_mesh.get_tp_rank(),
            dtype=self.dit_config.torch_dtype,
            # difflet's FFN is net_in/net_out where diffusers has net.0.proj/net.2.
            rename=checkpoint_key,
            # strict: a parameter with no checkpoint entry would keep the
            # uninitialized storage materialize_meta_ gave it.
            strict=True,
        )

    def _forward_scope(self):
        """At tp > 1, as under context parallelism (the base class's scope), the forward's GEMMs
        keep their split-K partial sums in FP32. A rank's GEMMs are narrower than one GPU's (its
        heads and FFN columns), and with ``--sp`` the 5120-to-64 output projection sees 1/tp of
        the rows, the shape at which cuBLAS sums in BF16 for a CP rank. One GPU's own output does
        not change with the setting at Wan's shapes."""
        if self._mesh().tp > 1:
            return _fp32_gemm_reductions()
        return super()._forward_scope()

    def _can_use_fused_runner(self) -> bool:
        mesh = self._mesh()
        return (
            self.device.type == "cuda"
            and self.dtype == torch.bfloat16
            and mesh.tp == 1
            and mesh.cp == 1
            and mesh.cfg == 1
            and not bool(self.dit_config.sp_enabled)
        )

    def apply_load_time_swaps(self, module: torch.nn.Module) -> None:
        from difflet.backends.cuda.wan.fused_ops import WanFusedRunner, wan_opt_enabled

        if wan_opt_enabled() and self._can_use_fused_runner():
            self._fused_runner = WanFusedRunner(module)
            return
        # Eager on a CUDA device: each block's elementwise chains as fused Triton kernels
        # (``fused_block.py``). Under compile inductor fuses them itself, so the blocks keep
        # the modeling's forward; so does an fp32 model, since the kernels round to bf16.
        if self.torch_compile or self.device.type != "cuda" or self.dtype != torch.bfloat16:
            return
        from difflet.backends.cuda.wan.fused_block import fuse_blocks

        fuse_blocks(module)

    def repeated_blocks(self, module: torch.nn.Module) -> list[torch.nn.ModuleList]:
        if self._fused_runner is not None:
            return []
        # One static shape per process, so the compile is static (dynamic=False).
        return [module.blocks]

    def forward(self, *args, **kwargs):
        if self._fused_runner is not None and not kwargs and len(args) == 3:
            if self.module is None or not self.is_loaded:
                raise RuntimeError("model is not loaded; call load() first")
            with self._forward_scope():
                return self._fused_runner.forward_direct(*args)
        return super().forward(*args, **kwargs)

    def get_example_inputs(self) -> tuple:
        """Unpatchified 5D latents, a per-sample timestep and the text embeddings."""
        cfg = self.dit_config
        dtype = cfg.torch_dtype
        batch = int(cfg.batch_size)
        return (
            torch.zeros(
                batch,
                int(cfg.in_channels),
                cfg.latent_frames,
                cfg.latent_height,
                cfg.latent_width,
                dtype=dtype,
            ),
            torch.zeros(batch, dtype=dtype),
            torch.zeros(batch, int(cfg.text_seq_len), int(cfg.text_dim), dtype=dtype),
        )


__all__ = ["CudaWanTransformerApplication"]
