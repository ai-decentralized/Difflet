"""Qwen-Image DiT as a GPU component.

The module is ``CudaQwenImageTransformer`` (``modeling.py``): the backend-neutral
``_QwenImageTransformerTraceModule``, whose ``difflet.ops`` calls bind to the selected backend
at import time, with CUDA's context-parallel forward. It is built on the meta device,
materialized in the requested dtype, and filled from the diffusers ``transformer/``
safetensors through the shared checkpoint loader, which reads each rank's tensor-parallel
slice of a sharded tensor (at tp=1 every rank's slice is the whole tensor). Under
``torchrun`` with ``--tp-degree N`` the modeling's Megatron layers split every block's
attention heads and MLP columns across the TP group and sum the row-parallel projections over
it; ``--sp`` also splits both streams' tokens across the group between the projections
(``modeling_qwen``'s SP fork). In eager mode on one CUDA device a bf16 DiT's blocks then run
``fused_block.py``'s forward (``apply_load_time_swaps``).
"""

from __future__ import annotations

import os

import torch

from difflet.backends._torch_megatron.checkpoint import load_checkpoint_into
from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.gpu.application import GpuComponent
from difflet.models.qwen_image.dit_config import QwenImageDiTConfig
from difflet.pipeline.parallel_mesh import MeshSpec

CHECKPOINT_PREFIX = "transformer."
# The warm-up prompt length: trimmed like a real prompt (so warm-up compiles the shape the
# run will use, not the 1024-token padded one), and a length nothing else in the graph has
# (dynamo's duck sizing ties equal sizes together at trace time; 16 would collide with
# out_channels, 1024 with the text table).
WARMUP_VALID_TEXT_TOKENS = 37


class CudaQwenImageTransformerApplication(GpuComponent):
    """The DiT on one device, or one shard of it per process under ``--tp-degree``.

    Under context parallelism ``cp_degree`` processes each hold the whole DiT on a cp mesh;
    each carries one block of the image tokens through the blocks, and every one returns the
    whole prediction (``modeling.py``). TP and CP never run together (the shared policy
    refuses the pair before load).
    """

    # dynamic=True: one graph for every prompt length. dynamic=False specialised per trimmed
    # prompt length and hit dynamo's recompile limit; dynamic=None's automatic-dynamic graph
    # failed its own guard on the next length and compiled a third graph (torch 2.11 / 2.14,
    # see test_compiled_blocks_do_not_recompile_per_prompt_length).
    compile_dynamic = True
    # dynamo's guard on a None block argument errors once ("'NoneType' object has no attribute
    # 'size'") and forces a second compile; the second warm-up takes it at load.
    warmup_passes_when_compiled = 2
    # Every CP rank computes the text stream and the timestep modulation whole, with one GPU's
    # GEMM shapes; FP32 reductions there could move a rank away from one GPU's numbers. The
    # image rows' GEMMs on a rank's half keep one GPU's kernels with the setting kept, and the
    # skinny proj_out runs on every row after the gather (modeling.py).
    cp_fp32_gemm_reductions = False

    def __init__(
        self,
        *,
        model_path: str,
        config: QwenImageDiTConfig,
        device=None,
        torch_compile: bool = False,
        cp_degree: int = 1,
    ):
        if cp_degree > 1:
            _refuse_an_uneven_token_split(config, cp_degree)
        super().__init__(
            config=MeshSpec(cp=cp_degree, tp=int(config.tp_degree)),
            device=device,
            dtype=config.torch_dtype,
            torch_compile=torch_compile,
        )
        self.model_path = model_path
        self.dit_config = config

    def _refuse_load_without_its_world(self) -> None:
        """A cp>1 or tp>1 DiT holds one block of the image tokens or one shard of the blocks
        per process: loading it needs a process group of the mesh's world size (the CLI
        re-execs itself under torchrun for this). Refuse before the weights are read rather
        than fail in the warm-up's first collective. Compile needs no group: the CLI parent
        writes the manifest before torchrun starts the ranks."""
        need = self.config.world_size
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"Qwen-Image on mesh {self.config} runs one process per GPU on {need} GPUs, but "
                f"this process has {'no' if have is None else f'a world-{have}'} "
                "torch.distributed process group: run under "
                f"`torchrun --nproc_per_node={need}` (the difflet CLI does this for "
                "--cp-degree and --tp-degree)"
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

    def build_module(self) -> torch.nn.Module:
        from accelerate import init_empty_weights

        from difflet.backends.cuda.qwen_image.modeling import CudaQwenImageTransformer

        self._init_runtime()
        # Eager GPU execution lets the prompt padding mask reach the attention
        # (Trainium/TPU keep dropping it: the mask path does not trace under XLA), and
        # the padding is sliced off before the DiT: same output, flash SDPA back.
        # Under SP the trim runs in ``forward`` instead (``trim_text_to_shards``).
        with init_empty_weights(include_buffers=False):
            module = CudaQwenImageTransformer(
                self.dit_config, trim_text_padding=self._text_shards() == 1
            )
        return module

    def _text_shards(self) -> int:
        """How many ranks the text stream is split across: the TP group under SP, else one."""
        cfg = self.dit_config
        return int(cfg.tp_degree) if cfg.sp_enabled else 1

    def load_weights(self, module: torch.nn.Module) -> None:
        load_checkpoint_into(
            module,
            self.model_path,
            tp_size=self._mesh().tp,
            tp_rank=parallel_mesh.get_tp_rank(),
            prefix=CHECKPOINT_PREFIX,
            dtype=self.dit_config.torch_dtype,
            strict=True,
        )

    def apply_load_time_swaps(self, module: torch.nn.Module) -> None:
        # bf16 on one CUDA device: each block's q/k norms, rotary, norms, modulations and gated
        # residuals as fused Triton kernels, its q/k/v projections packed into one GEMM per
        # stream and its GEMMs' epilogues fused (``linear.py``), its text stream on a second
        # CUDA stream, and its modulation kept per timestep (``fused_block.py``). Compile leaves
        # the fused blocks as they are (``repeated_blocks``). TP, SP and CP keep the modeling's
        # forward.
        mesh = self.config
        if (
            self.device.type != "cuda"
            or self.dtype != torch.bfloat16
            or mesh.tp != 1
            or mesh.cp != 1
        ):
            return
        from difflet.backends.cuda.qwen_image.fused_block import (
            fuse_blocks,
            install_modulation_cache,
        )

        fuse_blocks(module.transformer)
        install_modulation_cache(module.transformer)

    def repeated_blocks(self, module: torch.nn.Module) -> list[torch.nn.ModuleList]:
        # Each block is compiled on its own: one graph reused 60x, and the prompt trim's host
        # sync stays outside the graph, so ``self.module`` is still the trace module. Fused
        # blocks are left as they are (``fused_block.COMPILE_CORES``): their kernels are
        # Triton already, and their eager forward runs the text stream on a second CUDA stream,
        # which a compiled graph does not.
        from difflet.backends.cuda.qwen_image import fused_block

        cores = fused_block.core_list(module.transformer)
        if cores is None:
            return [module.transformer.transformer_blocks]
        return [cores] if fused_block.COMPILE_CORES else []

    def get_example_inputs(self) -> tuple:
        cfg = self.dit_config
        batch = int(cfg.batch_size)
        dtype = cfg.torch_dtype
        mask = torch.zeros(batch, int(cfg.text_seq_len), dtype=torch.bool)
        mask[:, : min(WARMUP_VALID_TEXT_TOKENS, int(cfg.text_seq_len))] = True
        text = torch.zeros(batch, int(cfg.text_seq_len), int(cfg.joint_attention_dim), dtype=dtype)
        if self._text_shards() > 1:
            # ``warmup`` calls the module directly, so it gets the text ``forward`` would pass.
            text, mask = trim_text_to_shards(text, mask, self._text_shards())
        return (
            torch.zeros(batch, int(cfg.image_seq_len), int(cfg.in_channels), dtype=dtype),
            torch.zeros(batch, dtype=dtype),
            text,
            mask,
            None,
        )

    def prefill_modulation(self, timesteps: torch.Tensor, batch: int = 1) -> int:
        """Keep every block's modulation for a request's whole schedule before its first step
        (``ModulationCache.prefill``): ``timesteps`` are the scheduler's, which the Qwen-Image
        orchestrator hands the DiT as ``bf16(t) / 1000`` in the DiT's dtype, the values each
        step's lookup is keyed by. Returns the steps added (0 without the cache)."""
        cache = getattr(getattr(self.module, "transformer", None), "_difflet_modulation", None)
        if cache is None:
            return 0
        values = (timesteps.to(device=self.device, dtype=self.dtype) / 1000.0).to(self.dtype)
        with torch.no_grad():
            return cache.prefill(self.module.transformer, values, int(batch))

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_hidden_states_mask=None,
        guidance=None,
    ):
        if self.module is None or not self.is_loaded:
            raise RuntimeError("model is not loaded; call load() first")
        shards = self._text_shards()
        if shards > 1 and encoder_hidden_states_mask is not None:
            encoder_hidden_states, encoder_hidden_states_mask = trim_text_to_shards(
                encoder_hidden_states, encoder_hidden_states_mask, shards
            )
        args = (
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_hidden_states_mask,
            guidance,
        )
        cache = getattr(self.module.transformer, "_difflet_modulation", None)
        if cache is None:
            return self.module(*args)
        # Each block's modulation is kept under this forward's timestep (``fused_block``).
        with cache.step(timestep, self.dtype):
            return self.module(*args)


def trim_text_to_shards(
    encoder_hidden_states: torch.Tensor, mask: torch.Tensor, shards: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The prompt trim (``_trim_text_padding``) with its length rounded up to a multiple of
    ``shards``, so that sequence parallelism can split the text stream evenly across the TP group.

    The rows kept past the last valid token stay masked, so the image output is the trimmed
    prompt's; the mask is dropped only when every kept row is valid (then the attention takes
    the flash kernel, as on one GPU). With a mask SDPA runs its memory-efficient kernel, about
    2.5x slower than flash per attention at 1024x1024, so a prompt whose valid length is not a
    multiple of ``shards`` makes a slower request and rounds differently from ``--tp-degree``
    alone.
    """
    from difflet.models.qwen_image.modeling_qwen_image import _trim_text_padding

    trimmed, trimmed_mask = _trim_text_padding(encoder_hidden_states, mask)
    length = int(trimmed.shape[1])
    rounded = -(-length // shards) * shards
    if rounded == length:
        return trimmed, trimmed_mask
    return encoder_hidden_states[:, :rounded], mask[:, :rounded].to(torch.bool)


def _refuse_an_uneven_token_split(config: QwenImageDiTConfig, cp_degree: int) -> None:
    """Refuse, before any load, a shape whose image tokens do not split evenly over the CP
    group. (An uneven Ulysses head split is refused earlier, by the shared GPU policy.)"""
    tokens = config.image_seq_len
    if tokens % cp_degree:
        raise ValueError(
            f"Qwen-Image context parallelism splits the image tokens evenly over --cp-degree "
            f"{cp_degree}, but {config.height}x{config.width} has {tokens} ({config.packed_height}"
            f" x {config.packed_width} after the VAE and the 2x2 patches): pick a shape whose "
            "token count divides by the CP degree"
        )


def transformer_dir(model_path: str) -> str:
    return os.path.join(model_path, "transformer")


__all__ = [
    "CHECKPOINT_PREFIX",
    "WARMUP_VALID_TEXT_TOKENS",
    "CudaQwenImageTransformerApplication",
    "transformer_dir",
    "trim_text_to_shards",
]
