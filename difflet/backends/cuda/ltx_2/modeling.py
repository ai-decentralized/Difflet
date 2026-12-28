"""LTX-2 wrapper for the CUDA backend; shared accelerator modeling is unchanged.

Under CFG-parallel each of two processes holds the whole transformer. A call carrying
guidance's ``[negative, positive]`` batch of 2 runs this rank's branch at batch 1 and
all-gathers both outputs over the CFG group, so every rank returns the full batch.

Under tensor parallelism each rank of the TP group holds 1/tp of every block's attention heads
and feed-forward columns, in both streams (``shard_blocks``); the rest of the transformer (the
input and output projections, timestep embeddings, modulation tables and the blocks' own norms)
is small and stays whole on every rank. The two compose: CFG-parallel splits guidance's batch
over the CFG group before the sharded transformer runs on each TP group.
"""

from __future__ import annotations

import torch
from torch import nn

from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_tensor_model_parallel_region_with_dim,
    reduce_tp,
    scatter_tp_dim,
    scatter_to_process_group_spmd,
)

#: Each block's attentions: video and audio self-attention, the two text cross-attentions, and
#: the audio-to-video (queries from video) and video-to-audio (queries from audio) attentions.
_ATTENTIONS = (
    "attn1",
    "audio_attn1",
    "attn2",
    "audio_attn2",
    "audio_to_video_attn",
    "video_to_audio_attn",
)
#: The rotary tables those attentions take: video, audio, and the two cross-modal ones.
_ROPES = ("rope", "audio_rope", "cross_attn_rope", "cross_attn_audio_rope")

#: The transformer's keyword arguments that carry guidance's batch of 2, in both profiles'
#: calls: the latent streams, the prompt embeddings and masks, timesteps, sigmas and
#: coordinates. The others are shapes and flags, or inputs only a batch-1 call carries.
_CFG_BATCHED = (
    "hidden_states",
    "audio_hidden_states",
    "encoder_hidden_states",
    "audio_encoder_hidden_states",
    "timestep",
    "audio_timestep",
    "sigma",
    "audio_sigma",
    "encoder_attention_mask",
    "audio_encoder_attention_mask",
    "video_coords",
    "audio_coords",
)


class AcrossHeadsRMSNorm(nn.Module):
    """``norm_q`` / ``norm_k`` of an attention whose heads are split across the TP group.

    LTX-2 normalizes queries and keys over all heads at once (``rms_norm_across_heads``), but a
    rank holds 1/tp of the features. It sums the squares of its own, all-reduces that sum over
    the TP group in FP32, and scales by its slice of the learned weight; as in diffusers' norm,
    the statistics, scaling and affine run in FP32 with one rounding to the input dtype.
    """

    def __init__(self, norm: nn.RMSNorm, tp: int):
        super().__init__()
        (self.full_dim,) = norm.normalized_shape
        self.eps = norm.eps
        if norm.weight is None:
            self.register_parameter("weight", None)
        else:
            self.weight = nn.Parameter(
                torch.empty(self.full_dim // tp, dtype=norm.weight.dtype, device=norm.weight.device)
            )
        # The weight is this rank's slice: the loader reads it along dim 0, as for q/k/v rows.
        self._difflet_shard = {"weight": 0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(x.dtype).eps if self.eps is None else self.eps
        squares = reduce_tp(x.float().pow(2).sum(dim=-1, keepdim=True))
        out = x.float() * torch.rsqrt(squares / self.full_dim + eps)
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(x.dtype)


def _this_ranks_heads(_module, _args, freqs):
    """Forward hook on a rotary module: keep this rank's heads of its ``(cos, sin)``.

    Split tables are ``(B, heads, T, r)``; interleaved ones are ``(B, T, heads * d)``, with each
    head's features contiguous. Either way the slice matches the column-parallel q/k rows."""
    dim = 1 if freqs[0].ndim == 4 else -1
    return tuple(scatter_tp_dim(table, dim=dim) for table in freqs)


def shard_blocks(transformer: nn.Module, tp: int) -> None:
    """Split every block of diffusers' ``LTX2VideoTransformer3DModel`` across ``tp`` ranks.

    In each of the six attentions q, k and v are column-parallel (this rank's heads) and the
    output projection row-parallel (its partial sum all-reduced, the bias added once); the q/k
    norms become ``AcrossHeadsRMSNorm``. Each feed-forward's up projection is column-parallel
    and its down projection row-parallel. The stock attention processor then runs unchanged on
    this rank's heads, with the rotary tables sliced to them once per forward. Called on the
    meta-device module before the weights load: the loader reads each rank's slice.
    """
    from difflet.backends.cuda.ops_impl.linear import ColumnParallelLinear, RowParallelLinear

    def column(linear: nn.Linear) -> nn.Module:
        return ColumnParallelLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            gather_output=False,
        )

    def row(linear: nn.Linear) -> nn.Module:
        # The GPU layers sum the partials in the activation dtype, BF16, as Trainium's LTX-2
        # does by default.
        return RowParallelLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            input_is_parallel=True,
            reduce_dtype=torch.bfloat16,
        )

    for block in transformer.transformer_blocks:
        for name in _ATTENTIONS:
            attn = getattr(block, name)
            if attn.heads % tp:
                raise ValueError(
                    f"LTX-2 {name} has {attn.heads} heads, which tp={tp} does not divide"
                )
            attn.to_q = column(attn.to_q)
            attn.to_k = column(attn.to_k)
            attn.to_v = column(attn.to_v)
            attn.to_out[0] = row(attn.to_out[0])
            attn.norm_q = AcrossHeadsRMSNorm(attn.norm_q, tp)
            attn.norm_k = AcrossHeadsRMSNorm(attn.norm_k, tp)
            attn.heads //= tp
            attn.inner_dim //= tp
            attn.inner_kv_dim //= tp
        for ff in (block.ff, block.audio_ff):
            ff.net[0].proj = column(ff.net[0].proj)
            ff.net[2] = row(ff.net[2])
    for name in _ROPES:
        getattr(transformer, name).register_forward_hook(_this_ranks_heads)


class CudaLtx2TransformerModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel

        self.config = config
        self.fast_runner = None  # set at load for the official profile (``fused_ops.py``)
        self.cfg_group = None
        if config.cfg_parallel_enabled:
            # The component initialised the cfg=2 mesh before building this module.
            self.cfg_group = parallel_mesh.get_cfg_group()
            self.cfg_rank = parallel_mesh.get_axis_rank("cfg")
        self.transformer = LTX2VideoTransformer3DModel(
            in_channels=int(config.in_channels),
            out_channels=int(config.out_channels),
            patch_size=int(config.patch_size),
            patch_size_t=int(config.patch_size_t),
            num_attention_heads=int(config.num_attention_heads),
            attention_head_dim=int(config.attention_head_dim),
            cross_attention_dim=int(config.cross_attention_dim),
            vae_scale_factors=tuple(config.vae_scale_factors),
            pos_embed_max_pos=int(config.pos_embed_max_pos),
            base_height=int(config.base_height),
            base_width=int(config.base_width),
            gated_attn=bool(config.gated_attn),
            cross_attn_mod=bool(config.cross_attn_mod),
            audio_in_channels=int(config.audio_in_channels),
            audio_out_channels=int(config.audio_out_channels),
            audio_patch_size=int(config.audio_patch_size),
            audio_patch_size_t=int(config.audio_patch_size_t),
            audio_num_attention_heads=int(config.audio_num_attention_heads),
            audio_attention_head_dim=int(config.audio_attention_head_dim),
            audio_cross_attention_dim=int(config.audio_cross_attention_dim),
            audio_scale_factor=int(config.audio_scale_factor),
            audio_pos_embed_max_pos=int(config.audio_pos_embed_max_pos),
            audio_sampling_rate=int(config.audio_sampling_rate),
            audio_hop_length=int(config.audio_hop_length),
            audio_gated_attn=bool(config.audio_gated_attn),
            audio_cross_attn_mod=bool(config.audio_cross_attn_mod),
            num_layers=int(config.num_layers),
            activation_fn=str(config.activation_fn),
            qk_norm=str(config.qk_norm),
            norm_elementwise_affine=bool(config.norm_elementwise_affine),
            norm_eps=float(config.norm_eps),
            caption_channels=int(config.caption_channels),
            attention_bias=bool(config.attention_bias),
            attention_out_bias=bool(config.attention_out_bias),
            rope_theta=float(config.rope_theta),
            rope_double_precision=bool(config.rope_double_precision),
            causal_offset=int(config.causal_offset),
            timestep_scale_multiplier=int(config.timestep_scale_multiplier),
            cross_attn_timestep_scale_multiplier=int(config.cross_attn_timestep_scale_multiplier),
            rope_type=str(config.rope_type),
            use_prompt_embeddings=bool(config.use_prompt_embeddings),
            perturbed_attn=bool(config.perturbed_attn),
        )
        if config.tp_degree > 1:
            shard_blocks(self.transformer, int(config.tp_degree))

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        audio_encoder_attention_mask: torch.Tensor,
        video_coords: torch.Tensor,
        audio_coords: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transformer_call(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            audio_encoder_hidden_states=audio_encoder_hidden_states,
            timestep=timestep,
            audio_timestep=timestep,
            sigma=sigma,
            audio_sigma=sigma,
            encoder_attention_mask=encoder_attention_mask,
            audio_encoder_attention_mask=audio_encoder_attention_mask,
            num_frames=int(self.config.latent_num_frames),
            height=int(self.config.latent_height),
            width=int(self.config.latent_width),
            fps=float(self.config.frame_rate),
            audio_num_frames=int(self.config.audio_num_frames),
            video_coords=video_coords,
            audio_coords=audio_coords,
            isolate_modalities=False,
            spatio_temporal_guidance_blocks=None,
            perturbation_mask=None,
            use_cross_timestep=bool(self.config.use_cross_timestep),
            return_dict=False,
        )

    def transformer_call(self, **kwargs):
        """The inner transformer's keyword call, one CFG branch per rank under CFG-parallel.

        A batch of 1 (a request without guidance) has no pair to split: every rank runs it
        whole, so the result is one GPU's.
        """
        if self.fast_runner is not None and self.fast_runner.accepts(kwargs):
            return self.fast_runner(kwargs)
        if self.cfg_group is None or kwargs["hidden_states"].shape[0] == 1:
            return self.transformer(**kwargs)
        for name in _CFG_BATCHED:
            if kwargs.get(name) is not None:
                kwargs[name] = scatter_to_process_group_spmd(
                    kwargs[name], 0, self.cfg_rank, process_group=self.cfg_group
                )
        video, audio = self.transformer(**kwargs)
        return tuple(
            gather_from_tensor_model_parallel_region_with_dim(out, 0, process_group=self.cfg_group)
            for out in (video, audio)
        )
