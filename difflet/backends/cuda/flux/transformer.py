"""Flux DiT as a GPU component.

The module is ``CudaFluxTransformer`` (``modeling.py``): the backend-neutral
``NeuronFluxTransformer2DModel``, whose ``difflet.ops`` calls bind to the selected backend at
import time, with CUDA's context-parallel forward. It is built on the meta device,
materialized in the requested dtype, and filled from the diffusers ``transformer/``
safetensors through ``convert_flux_hf_state_dict`` (``get_state_dict``); the base class keeps
each rank's tensor-parallel shards (at tp=1 the full tensors load as they are). Under
``torchrun`` with ``--tp-degree N`` the modeling's Megatron layers run their collectives over
the TP group, and ``--sp`` shards the image stream of the double-stream blocks across it; with
``--cp-degree N`` each rank carries its share of the tokens (``modeling.py``).

``FluxDiTAdapter`` gives the application the call signature ``FluxPipeline`` uses for
its transformer (ids instead of a rope tensor, optional guidance, ``return_dict``),
doing on the host what Trainium's ``ModelWrapperFluxBackbone.forward`` does. With a
``CadenceTeaCache`` (``difflet/backends/gpu/teacache.py``) it also skips the DiT on the
cadence's steps.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import partial

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from difflet.backends._torch_megatron.checkpoint import build_weight_map
from difflet.backends.gpu.application import GpuComponent
from difflet.backends.gpu.teacache import CadenceTeaCache
from difflet.layers.embeddings import FluxPosEmbed
from difflet.models.flux.dit_config import FluxDiTConfig
from difflet.pipeline.parallel_mesh import MeshSpec

# FluxPipeline's T5 prompt length (max_sequence_length) — the warm-up shape.
TEXT_SEQ_LEN = 512
ROPE_THETA = 10000


class CudaFluxTransformerApplication(GpuComponent):
    """The DiT on one device, or one shard of it per process under ``--tp-degree``.

    Under context parallelism ``cp_degree`` processes each hold the whole DiT on a cp mesh;
    each carries one block of the tokens through the blocks, and every one returns the whole
    prediction (``modeling.py``). TP and CP never run together (the shared policy refuses the
    pair before load).
    """

    # Every CP rank computes the text stream and the timestep modulation whole, with one GPU's
    # GEMM shapes; FP32 reductions there could move a rank away from one GPU's numbers. The
    # skinny proj_out runs on every row after the gather (modeling.py).
    cp_fp32_gemm_reductions = False

    def __init__(
        self,
        *,
        model_path: str,
        config: FluxDiTConfig,
        device=None,
        torch_compile: bool = False,
        fuse_proj_out: bool = False,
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
        # The diffusers ``transformer/`` directory (sharded index or a single shard).
        self.model_path = model_path
        self.dit_config = config
        # The single block's proj_out as one gemm (``proj_out.py``): off by default.
        self.fuse_proj_out = bool(fuse_proj_out)

    def _refuse_load_without_its_world(self) -> None:
        """A cp>1 or tp>1 DiT holds one block of the tokens or one shard of the blocks per
        process: loading it needs a process group of the mesh's world size (the CLI re-execs
        itself under torchrun for this). Refuse before the weights are read rather than fail in
        the warm-up's first collective. Compile needs no group: the CLI parent writes the
        manifest before torchrun starts the ranks."""
        need = self.config.world_size
        if need == 1:
            return
        dist = torch.distributed
        have = dist.get_world_size() if dist.is_available() and dist.is_initialized() else None
        if have != need:
            raise RuntimeError(
                f"Flux on mesh {self.config} runs one process per GPU on {need} GPUs, but this "
                f"process has {'no' if have is None else f'a world-{have}'} "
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

        from difflet.backends.cuda.flux.modeling import CudaFluxTransformer

        self._init_runtime()
        with init_empty_weights(include_buffers=False):
            module = CudaFluxTransformer(self.dit_config)
        return module

    def get_state_dict(self) -> dict[str, torch.Tensor]:
        """The full checkpoint under the modeling's names; the base class keeps this rank's
        shards of it."""
        from safetensors.torch import load_file

        from difflet.models.flux.modeling_flux import convert_flux_hf_state_dict

        cfg = self.dit_config
        state: dict[str, torch.Tensor] = {}
        for path in sorted(set(build_weight_map(self.model_path).values())):
            state.update(load_file(path))
        # ``clone=False``: the untouched tensors are aliased, not copied (the load copies them
        # into the parameters), so the host holds the checkpoint once plus the split
        # ``proj_out`` slices; the fused ``proj_out`` tensors go with ``state`` on return.
        return convert_flux_hf_state_dict(
            state,
            num_single_layers=int(cfg.num_single_layers),
            inner_dim=cfg.inner_dim,
            clone=False,
        )

    def apply_load_time_swaps(self, module: torch.nn.Module) -> None:
        if not self.fuse_proj_out:
            return
        # Opt-in (see ``proj_out.py``); the base class runs swaps before any compile, so the
        # graph sees the fused layer.
        from difflet.backends.cuda.flux.proj_out import fuse_proj_out

        for block in module.single_transformer_blocks:
            fuse_proj_out(block)

    def repeated_blocks(self, module: torch.nn.Module) -> list[torch.nn.ModuleList]:
        # One static shape per process, so the compile is static (dynamic=False).
        return [module.transformer_blocks, module.single_transformer_blocks]

    def get_example_inputs(self) -> tuple:
        cfg = self.dit_config
        dtype = cfg.torch_dtype
        image_seq_len = int(cfg.image_seq_len)
        guidance = (
            torch.tensor([3.5], dtype=dtype)
            if cfg.guidance_embeds
            else torch.tensor([], dtype=dtype)
        )
        return (
            torch.zeros(1, image_seq_len, int(cfg.in_channels), dtype=dtype),
            torch.zeros(1, TEXT_SEQ_LEN, int(cfg.joint_attention_dim), dtype=dtype),
            torch.zeros(1, int(cfg.pooled_projection_dim), dtype=dtype),
            torch.zeros(1, dtype=dtype),
            guidance,
            torch.zeros(TEXT_SEQ_LEN + image_seq_len, int(cfg.attention_head_dim), 2, dtype=dtype),
        )

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        guidance,
        image_rotary_emb,
    ):
        if self.module is None or not self.is_loaded:
            raise RuntimeError("model is not loaded; call load() first")
        return self.module(
            hidden_states,
            encoder_hidden_states,
            pooled_projections,
            timestep,
            guidance,
            image_rotary_emb,
        )


def _refuse_an_uneven_token_split(config: FluxDiTConfig, cp_degree: int) -> None:
    """Refuse, before any load, a shape whose tokens do not split evenly over the CP group: the
    image tokens in the double-stream blocks, the prompt and the image tokens together in the
    single-stream ones. (An uneven Ulysses head split is refused earlier, by the shared GPU
    policy.)"""
    tokens = config.image_seq_len
    if tokens % cp_degree or (TEXT_SEQ_LEN + tokens) % cp_degree:
        latent = 2 * int(config.vae_scale_factor)
        raise ValueError(
            f"Flux context parallelism splits the image tokens, and the {TEXT_SEQ_LEN} prompt "
            f"tokens with them, evenly over --cp-degree {cp_degree}, but {config.height}x"
            f"{config.width} has {tokens} image tokens ({int(config.height) // latent} x "
            f"{int(config.width) // latent} after the VAE and the 2x2 patches): pick a shape "
            "whose token counts divide by the CP degree"
        )


class FluxDiTAdapter(torch.nn.Module):
    """``FluxPipeline``'s transformer interface over a loaded ``CudaFluxTransformerApplication``.

    The pipeline reads ``config.in_channels``, ``config.guidance_embeds`` and ``dtype``,
    enters ``cache_context(name)``, and calls the transformer with ``txt_ids``/``img_ids``;
    the Difflet DiT takes the stacked ``(S, head_dim, 2)`` rope instead, computed here
    with ``FluxPosEmbed`` and cast to the model dtype (as the Trainium wrapper does).

    ``teacache`` (``--teacache-cadence``) runs each call through the cadence: on a skipped step
    the DiT does not run and the call returns the cached extrapolation.
    """

    def __init__(
        self, app: CudaFluxTransformerApplication, teacache: CadenceTeaCache | None = None
    ):
        super().__init__()
        self.app = app
        self.teacache = teacache
        self.config = app.dit_config
        self.dtype = app.dit_config.torch_dtype
        self.pos_embed = FluxPosEmbed(theta=ROPE_THETA, axes_dim=self.config.axes_dims_rope)
        # (key, txt_ids, img_ids, rope): the denoising loop passes the same ids every step.
        self._rope_cache = None

    @property
    def device(self) -> torch.device:
        """``DiffusionPipeline.device`` reads ``.device`` off its first module, which is this
        adapter when the pipeline holds no text encoder."""
        return self.app.device

    @contextmanager
    def cache_context(self, name: str):
        """FluxPipeline enters this around each forward. Its name is the TeaCache branch whose
        cache the forward uses; without TeaCache nothing is cached across it."""
        with nullcontext() if self.teacache is None else self.teacache.branch(name):
            yield

    def rotary_embedding(self, txt_ids: torch.Tensor, img_ids: torch.Tensor) -> torch.Tensor:
        """The DiT's ``image_rotary_emb`` for these ids, cached per ids shape."""
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        key = (tuple(txt_ids.shape), tuple(img_ids.shape))
        cached = self._rope_cache
        # Shapes alone are not enough: a 2x8 and an 8x2 latent grid have equal-shaped
        # img_ids with different positions, so the ids themselves must match too.
        if (
            cached is not None
            and cached[0] == key
            and torch.equal(cached[1], txt_ids)
            and torch.equal(cached[2], img_ids)
        ):
            return cached[3]
        ids = torch.cat((txt_ids, img_ids), dim=0)
        rope = torch.stack(self.pos_embed(ids), dim=2).to(device=self.app.device, dtype=self.dtype)
        self._rope_cache = (key, txt_ids.clone(), img_ids.clone(), rope)
        return rope

    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        pooled_projections=None,
        timestep=None,
        img_ids=None,
        txt_ids=None,
        guidance=None,
        joint_attention_kwargs=None,
        return_dict=True,
        **ignored,
    ):
        del joint_attention_kwargs, ignored
        dit = partial(
            self._dit,
            hidden_states,
            encoder_hidden_states,
            pooled_projections,
            timestep,
            img_ids,
            txt_ids,
            guidance,
        )
        out = dit() if self.teacache is None else self.teacache(dit)
        if not return_dict:
            return (out,)
        return Transformer2DModelOutput(sample=out)

    def _dit(
        self,
        hidden_states,
        encoder_hidden_states,
        pooled_projections,
        timestep,
        img_ids,
        txt_ids,
        guidance,
    ):
        device = self.app.device
        if guidance is None:
            guidance = torch.tensor([], dtype=self.dtype, device=device)
        elif not isinstance(guidance, torch.Tensor):
            guidance = torch.tensor([guidance], dtype=self.dtype, device=device)
        else:
            guidance = guidance.to(self.dtype)
        return self.app(
            hidden_states,
            encoder_hidden_states,
            pooled_projections,
            timestep.to(self.dtype),
            guidance,
            self.rotary_embedding(txt_ids, img_ids),
        )


__all__ = ["CudaFluxTransformerApplication", "FluxDiTAdapter", "TEXT_SEQ_LEN"]
