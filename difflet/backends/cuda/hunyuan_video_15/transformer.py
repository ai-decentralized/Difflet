"""HunyuanVideo 1.5 transformer loading through the shared GPU lifecycle.

Each rank keeps its tensor-parallel shards of the diffusers checkpoint (at tp=1 every tensor
loads whole). Under ``torchrun`` with ``--tp-degree N`` the dual-stream blocks' Megatron layers
run their collectives over the TP group and ``--sp`` shards the video stream across it
(``modeling.py``); with ``--cfg-parallel`` as well, each CFG branch runs on its own TP group.
"""

from __future__ import annotations

import torch

from difflet.backends._torch_megatron.checkpoint import build_weight_map
from difflet.backends.gpu.application import GpuComponent
from difflet.pipeline.parallel_mesh import MeshSpec


class CudaHunyuanVideo15TransformerApplication(GpuComponent):
    """The transformer on one device: whole, or this rank's tensor-parallel shards.

    Under CFG-parallel the mesh is cfg=2 (by tp): each CFG branch's processes hold the
    transformer and the guider (``guidance.py``) hands it one branch per step, so every call,
    the warm-up included, stays batch 1.

    Under context parallelism ``config.cp_degree`` processes each hold the whole transformer on
    a cp mesh; each carries one block of the video tokens through the blocks and every one
    returns the whole prediction.
    """

    # Timing-based reduction choices can change BF16 trajectories between processes; bind
    # stable ones per compiled block, without changing Inductor's global policy.
    compile_options = {"deterministic": True}
    # One GPU sums some BF16 GEMM partials in BF16 in the token refiner and the text stream,
    # which every CP rank computes whole, so FP32 reductions there would move a rank away from
    # one GPU. With the setting kept, the video GEMMs on a rank's half of the rows run one
    # GPU's kernels: every block's output equals one GPU's at 480x848x33 and 480x848x121.
    cp_fp32_gemm_reductions = False

    def __init__(self, *, model_path, config, device=None, torch_compile=False, cfg_parallel=False):
        super().__init__(
            config=MeshSpec(
                cfg=2 if cfg_parallel else 1, cp=config.cp_degree, tp=int(config.tp_degree)
            ),
            device=device,
            dtype=config.torch_dtype,
            torch_compile=torch_compile,
        )
        self.model_path = model_path
        self.dit_config = config

    def _refuse_load_without_its_world(self):
        """A cfg=2, cp>1 or tp>1 transformer holds one CFG branch, one block of the video tokens
        or one shard of the blocks per process: loading it needs a process group of the mesh's
        world size (the CLI re-execs itself under torchrun for this). Refuse before the weights
        are read rather than fail in the warm-up's or the first step's first collective. Compile
        needs no group: the CLI parent writes the manifest before torchrun starts the ranks."""
        need = self.config.world_size
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"HunyuanVideo 1.5 on mesh {self.config} runs one process per GPU on {need} "
                f"GPUs, but this process has {'no' if have is None else f'a world-{have}'} "
                "torch.distributed process group: run under "
                f"`torchrun --nproc_per_node={need}` (the difflet CLI does this for "
                "--cfg-parallel, --cp-degree and --tp-degree)"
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
        from difflet.backends.cuda.hunyuan_video_15.modeling import (
            HunyuanVideo15Transformer3DModel,
        )

        self._init_runtime()
        with init_empty_weights(include_buffers=False):
            return HunyuanVideo15Transformer3DModel(self.dit_config).to(dtype=self.dtype)

    def get_state_dict(self):
        """The full checkpoint; the base class keeps this rank's shards of it and loads them
        strictly."""
        from safetensors.torch import load_file

        state = {}
        for file in sorted(set(build_weight_map(self.model_path).values())):
            state.update(load_file(file))
        return state

    def apply_load_time_swaps(self, module):
        # On the device and before compile: one QKV GEMM per stream for the joint attention
        # path (weights become views; memory and keys unchanged). On one device (CFG-parallel
        # included, one branch per GPU) the blocks also take the fused forward
        # (``fused_block.py``), eager or compiled: its steps are custom ops, and compiled
        # blocks mark the trimmed context's length dynamic, so one graph serves every prompt
        # length. Eager context-parallel blocks fuse the steps around their own attention, so
        # CP stays equal to one device; tensor-parallel blocks keep the modeling's forward,
        # whose parallel linears carry the collectives. Compiled tensor- or context-parallel
        # blocks keep the prefix path, one static-shape graph for every length.
        from difflet.backends.cuda.hunyuan_video_15.fused_block import fuse_blocks
        from difflet.backends.cuda.hunyuan_video_15.modeling import joint_attention_supported

        attn = module.transformer_blocks[0].attn
        if not joint_attention_supported(attn.to_q.weight, attn.norm_q.weight.shape[0]):
            return
        one_device = self.config.tp == 1 and self.config.cp == 1
        if self.torch_compile and not one_device:
            return
        module.pack_attention_projections()
        if one_device:
            fuse_blocks(module)
            module.dynamic_context = self.torch_compile
        elif self.config.tp == 1:
            fuse_blocks(module, joint_attention=False)

    def repeated_blocks(self, module):
        return [module.transformer_blocks]

    def get_example_inputs(self):
        c = self.dit_config
        return (
            torch.zeros(
                1, c.in_channels, c.latent_frames, c.latent_height, c.latent_width, dtype=self.dtype
            ),
            torch.full((1,), 500.0, dtype=self.dtype),
            torch.zeros(1, c.text_seq_len, c.text_embed_dim, dtype=self.dtype),
            torch.arange(c.text_seq_len)[None] < min(3, c.text_seq_len),
            torch.zeros(1, c.text_2_seq_len, c.text_embed_2_dim, dtype=self.dtype),
            torch.zeros(1, c.text_2_seq_len, dtype=torch.bool),
            torch.zeros(1, c.image_tokens, c.image_embed_dim, dtype=self.dtype),
        )
