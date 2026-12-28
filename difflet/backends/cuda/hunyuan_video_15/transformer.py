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
        from difflet.backends.cuda.hunyuan_video_15.fused_adaln import (
            install_fast_runner,
            opt_enabled,
        )
        from difflet.backends.cuda.hunyuan_video_15.modeling import joint_attention_supported

        mode_label = "compiled" if self.torch_compile else "eager"
        attn = module.transformer_blocks[0].attn
        if not opt_enabled():
            if not self.torch_compile and joint_attention_supported(
                attn.to_q.weight, attn.norm_q.weight.shape[0]
            ):
                module.pack_attention_projections()
            print(
                f"[difflet hv15 candidate] load mode={mode_label} opt=False",
                flush=True,
            )
            return

        packed_joint = False
        if joint_attention_supported(
            attn.to_q.weight, attn.norm_q.weight.shape[0]
        ):
            module.pack_attention_projections()
            packed_joint = True
            orig_ready = module._joint_attention_ready
            seen_joint = [False]

            def _tracked_joint_ready(hidden_states):
                ready = orig_ready(hidden_states)
                if ready and not seen_joint[0]:
                    seen_joint[0] = True
                    print(
                        f"[difflet hv15 candidate] runtime_hit joint_attention=True "
                        f"mode={mode_label} video_tokens={hidden_states.shape[1]}",
                        flush=True,
                    )
                return ready

            module._joint_attention_ready = _tracked_joint_ready

        runner = install_fast_runner(module, mode_label=mode_label) if packed_joint else None
        fused_adaln_blocks = len(module.transformer_blocks) if runner is not None else 0
        print(
            f"[difflet hv15 candidate] load mode={mode_label} opt=True "
            f"packed_joint_qkv={packed_joint} fused_adaln_blocks={fused_adaln_blocks} "
            f"fused_gelu={bool(runner and runner.use_fused_gelu)} "
            f"mod_table={bool(runner and runner.use_mod_table)} "
            f"cudagraph={bool(runner and runner.use_cudagraph)}",
            flush=True,
        )

    def repeated_blocks(self, module):
        if getattr(module, "_fast_runner", None) is not None:
            return []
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
