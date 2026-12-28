"""Flux DiT as a GPU component.

The module is the backend-neutral ``NeuronFluxTransformer2DModel``, whose
``difflet.ops`` calls bind to the selected backend at import time. It is built on the
meta device, materialized in the requested dtype, and filled from the diffusers
``transformer/`` safetensors through ``convert_flux_hf_state_dict`` (``get_state_dict``); the
base class keeps each rank's tensor-parallel shards (at tp=1 the full tensors load as they
are). Under ``torchrun`` with ``--tp-degree N`` the modeling's Megatron layers run their
collectives over the TP group, and ``--sp`` shards the image stream of the double-stream blocks
across it. In eager mode on one CUDA device a bf16 DiT's blocks then run ``fused_block.py``'s
forwards (``apply_load_time_swaps``).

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
    def __init__(
        self,
        *,
        model_path: str,
        config: FluxDiTConfig,
        device=None,
        torch_compile: bool = False,
        fuse_proj_out: bool = False,
    ):
        super().__init__(
            config=MeshSpec(tp=int(config.tp_degree)),
            device=device,
            dtype=config.torch_dtype,
            torch_compile=torch_compile,
        )
        # The diffusers ``transformer/`` directory (sharded index or a single shard).
        self.model_path = model_path
        self.dit_config = config
        # The single block's proj_out as one gemm (``proj_out.py``): off by default.
        self.fuse_proj_out = bool(fuse_proj_out)

    def build_module(self) -> torch.nn.Module:
        from accelerate import init_empty_weights

        from difflet.models.flux.modeling_flux import NeuronFluxTransformer2DModel

        self._init_runtime()
        with init_empty_weights(include_buffers=False):
            module = NeuronFluxTransformer2DModel(self.dit_config)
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
        if self.fuse_proj_out:
            # Opt-in (see ``proj_out.py``); the base class runs swaps before any compile, so
            # the graph sees the fused layer.
            from difflet.backends.cuda.flux.proj_out import fuse_proj_out

            for block in module.single_transformer_blocks:
                fuse_proj_out(block)
        # bf16 on one CUDA device: each block's q/k norms, rotary, modulations and bias + gate
        # + residual updates as fused Triton kernels, its projections of one input packed into
        # one GEMM, the GEMMs listed for this device on Triton with the op after them fused in,
        # cuDNN attention and cuBLASLt's GELU epilogue (``fused_block.py``, ``linear.py``),
        # eager or compiled. TP, SP, CP and CFG parallelism keep the modeling's forward.
        mesh = self.config
        if (
            self.device.type != "cuda"
            or self.dtype != torch.bfloat16
            or (mesh.tp, mesh.cp, mesh.cfg) != (1, 1, 1)
        ):
            return
        from difflet.backends.cuda.flux.fused_block import fuse_blocks

        fuse_blocks(module)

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
        # The id tensors of the last call as passed, with their versions: FluxPipeline passes
        # the same two tensors at every step of a request, so a call with these objects
        # unchanged reuses the rope without comparing values (a device-to-host sync per step).
        self._rope_args = None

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
        """The DiT's ``image_rotary_emb`` for these ids, cached per ids shape.

        The same two id tensors as the previous call, not modified since, return the cached
        rope at once; other tensors are compared by value with the cached ids (on the device
        that waits for the queued work, once per request)."""
        args = self._rope_args
        if (
            args is not None
            and self._rope_cache is not None
            and args[0] is txt_ids
            and args[1] is img_ids
            and args[2] == (txt_ids._version, img_ids._version)
        ):
            return self._rope_cache[3]
        rope = self._rotary_embedding(txt_ids, img_ids)
        self._rope_args = (txt_ids, img_ids, (txt_ids._version, img_ids._version))
        return rope

    def _rotary_embedding(self, txt_ids: torch.Tensor, img_ids: torch.Tensor) -> torch.Tensor:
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
