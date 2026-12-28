"""Instance-local HunyuanVideo CUDA attention and compact bias preparation.

The shared model and its Trainium/Neuron attention methods remain unchanged.
CUDA prepares the additive bias before the regionally compiled blocks, keeping
mask storage linear in sequence length. With ``sp_enabled`` (Megatron sequence
parallelism inside the TP group) the video stream is sharded across the group
through the dual-stream blocks, as in the shared model: each dual-stream
attention gathers it before its projections and reduce-scatters its output.

Context parallelism (``config.cp_degree > 1``): each process carries one contiguous
block of the video tokens, with its rotary rows, through the dual- and single-stream
blocks; the text stream and the key mask stay whole on every process. Each joint
attention attends the whole sequence across the CP group, by Ulysses
(``joint_ulysses_attention``) or by all-gathering the video keys and values
(``gather_kv``), with the same keys in the same order as one GPU, or by passing the video
keys and values around the group (``ring``, ``joint_ring_attention``) and merging the
partial attentions. The blocks' output is all-gathered before the output norm, so
``norm_out`` and ``proj_out`` see every token, as on one GPU.
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.distributed as dist
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from difflet.models.hunyuan_video.modeling_hunyuan_video import (
    HunyuanVideoAttention,
    HunyuanVideoTransformer3DModel,
    _apply_hunyuan_rotary,
    _check_stream_shapes,
    _flatten_attention_mask,
    _sp_unbias,
)
from difflet.backends.cuda.ops_impl.attention import (
    attention,
    joint_ring_attention,
    joint_ulysses_attention,
)
from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region_with_dim,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_process_group_spmd,
)
from difflet.backends.cuda.ops_impl.parallel_mesh import get_cp_group


def _prepare_compact_joint_bias(keep_mask, dtype):
    return torch.zeros_like(keep_mask, dtype=dtype).masked_fill(~keep_mask, float("-inf"))


def dual_stream_attention(
    latent_q: torch.Tensor,
    latent_k: torch.Tensor,
    latent_v: torch.Tensor,
    context_q: torch.Tensor,
    context_k: torch.Tensor,
    context_v: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HunyuanVideo joint attention over latent and context streams.

    Inputs follow diffusers' HunyuanVideo processor shape:
    ``(batch, sequence, heads, head_dim)``. The implementation concatenates
    latent and context Q/K/V along sequence, runs one non-causal attention via
    ``difflet.ops.attention``, and splits the result back into the two streams.

    Under context parallelism the latent query is sharded across CP ranks while
    the latent K/V have already been gathered to the full sequence, so the latent
    query length may be shorter than the latent K/V length (``q_len != kv_len``).
    """
    _check_stream_shapes(context_q, context_k, context_v, name="context")
    if latent_k.shape != latent_v.shape:
        raise ValueError(
            f"latent K and V must share shape: k={tuple(latent_k.shape)} v={tuple(latent_v.shape)}"
        )
    if latent_q.ndim != 4 or latent_k.ndim != 4:
        raise ValueError("latent Q/K/V must be 4D (batch, sequence, heads, head_dim)")
    if latent_q.shape[0] != latent_k.shape[0] or latent_q.shape[2:] != latent_k.shape[2:]:
        raise ValueError(
            f"latent Q must share batch, heads, and head_dim with latent K/V: q={tuple(latent_q.shape)} k={tuple(latent_k.shape)}"
        )
    if latent_q.shape[0] != context_q.shape[0] or latent_q.shape[2:] != context_q.shape[2:]:
        raise ValueError(
            f"latent and context streams must share batch, heads, and head_dim: latent={tuple(latent_q.shape)} context={tuple(context_q.shape)}"
        )
    batch, q_latent_seq, heads, head_dim = latent_q.shape
    kv_latent_seq = latent_k.shape[1]
    context_seq = context_q.shape[1]
    q_len = q_latent_seq + context_seq
    kv_len = kv_latent_seq + context_seq
    scale = 1.0 / math.sqrt(head_dim) if scale is None else scale
    q = torch.cat([latent_q, context_q], dim=1)
    k = torch.cat([latent_k, context_k], dim=1)
    v = torch.cat([latent_v, context_v], dim=1)
    q_flat = q.permute(0, 2, 1, 3).reshape(batch * heads, q_len, head_dim)
    k_flat = k.permute(0, 2, 1, 3).reshape(batch * heads, kv_len, head_dim)
    v_flat = v.permute(0, 2, 1, 3).reshape(batch * heads, kv_len, head_dim)
    mask_flat = _flatten_attention_mask(attention_mask, batch=batch, heads=heads)
    out = attention(
        q_flat,
        k_flat,
        v_flat,
        scale=scale,
        causal=False,
        attention_mask=mask_flat,
        tp_q=True,
        tp_k=True,
        tp_out=False,
    )
    out = out.reshape(batch, heads, q_len, head_dim).permute(0, 2, 1, 3)
    return (out[:, :q_latent_seq], out[:, q_latent_seq:])


@torch.compiler.disable
def context_parallel_attention(
    latent_q: torch.Tensor,
    latent_k: torch.Tensor,
    latent_v: torch.Tensor,
    context_q: torch.Tensor,
    context_k: torch.Tensor,
    context_v: torch.Tensor,
    *,
    attention_mask: torch.Tensor,
    scale: float,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``dual_stream_attention`` on a context-parallel rank, ``(batch, sequence, heads,
    head_dim)`` in and out.

    The latent streams are this rank's block of the video tokens and the context streams the
    whole text, the same on every rank. ``attention_mask`` is the model's ``[B, 1, 1, S]`` key
    mask over the whole ``[video | text]`` sequence (the compact additive bias, 0 where a key
    is kept): every video key is valid, then the text's valid prefix. ``ulysses`` hands the
    streams to ``joint_ulysses_attention`` with that count of valid keys; ``gather_kv``
    all-gathers the video keys and values over the CP group and attends this rank's queries to
    every key. Either way each query sees the keys one GPU's attention sees, in the same order.
    ``ring`` hands this rank's ``[video | text]`` queries to ``joint_ring_attention``, which
    passes the video keys and values around the group and masks the text keys past the text's
    valid count; its partials merge in FP32, so it rounds differently from one GPU's single
    attention. Opaque to the compiler, so the collectives run outside the compiled blocks'
    graphs.
    """
    if mode == "ring":
        video, text = latent_q.shape[1], context_k.shape[1]
        out = joint_ring_attention(
            torch.cat((latent_q, context_q), dim=1).transpose(1, 2),
            latent_k.transpose(1, 2),
            latent_v.transpose(1, 2),
            context_k.transpose(1, 2),
            context_v.transpose(1, 2),
            scale=scale,
            text_valid_len=(attention_mask[:, 0, 0, -text:] == 0).sum(dim=-1),
        ).transpose(1, 2)
        return out[:, :video], out[:, video:]
    if mode == "ulysses":
        keep = attention_mask[:, 0, 0] == 0
        q_img, q_txt, k_img, v_img, k_txt, v_txt = (
            t.transpose(1, 2)
            for t in (latent_q, context_q, latent_k, latent_v, context_k, context_v)
        )
        video, text = joint_ulysses_attention(
            q_img, q_txt, k_img, v_img, k_txt, v_txt, scale=scale, key_valid_len=keep.sum(dim=-1)
        )
        return video.transpose(1, 2), text.transpose(1, 2)
    latent_k, latent_v = gather_from_tensor_model_parallel_region_with_dim(
        torch.stack((latent_k, latent_v)), 2, process_group=get_cp_group()
    )
    return dual_stream_attention(
        latent_q,
        latent_k,
        latent_v,
        context_q,
        context_k,
        context_v,
        attention_mask=attention_mask,
        scale=scale,
    )


def _attention_forward(
    self,
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # SP: the dual-stream video stream arrives sequence-sharded and is gathered before the
    # projections; the single-stream attention (pre_only) gets full tensors.
    if self.sp_enabled and not self.pre_only:
        hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
    if self.add_q_proj is None and encoder_hidden_states is not None:
        latent_seq = hidden_states.shape[1]
        joined = torch.cat([hidden_states, encoder_hidden_states], dim=1)
        query = self._shape(self.to_q(joined))
        key = self._shape(self.to_k(joined))
        value = self._shape(self.to_v(joined))
        query = self.norm_q(query)
        key = self.norm_k(key)
        latent_q, context_q = (query[:, :latent_seq], query[:, latent_seq:])
        latent_k, context_k = (key[:, :latent_seq], key[:, latent_seq:])
        latent_v, context_v = (value[:, :latent_seq], value[:, latent_seq:])
        if image_rotary_emb is not None:
            latent_q = _apply_hunyuan_rotary(latent_q, image_rotary_emb)
            latent_k = _apply_hunyuan_rotary(latent_k, image_rotary_emb)
    else:
        if encoder_hidden_states is None:
            raise ValueError(
                "HunyuanVideoAttention requires encoder_hidden_states for dual-stream attention"
            )
        latent_q = self.norm_q(self._shape(self.to_q(hidden_states)))
        latent_k = self.norm_k(self._shape(self.to_k(hidden_states)))
        latent_v = self._shape(self.to_v(hidden_states))
        if image_rotary_emb is not None:
            latent_q = _apply_hunyuan_rotary(latent_q, image_rotary_emb)
            latent_k = _apply_hunyuan_rotary(latent_k, image_rotary_emb)
        context_q = self._shape(self.add_q_proj(encoder_hidden_states))
        context_k = self._shape(self.add_k_proj(encoder_hidden_states))
        context_v = self._shape(self.add_v_proj(encoder_hidden_states))
        if self.norm_added_q is not None:
            context_q = self.norm_added_q(context_q)
        if self.norm_added_k is not None:
            context_k = self.norm_added_k(context_k)
    streams = (latent_q, latent_k, latent_v, context_q, context_k, context_v)
    scale = 1.0 / math.sqrt(self.head_dim)
    if self.cuda_cp_mode is None:
        hidden_states, encoder_hidden_states = dual_stream_attention(
            *streams, attention_mask=attention_mask, scale=scale
        )
    else:
        hidden_states, encoder_hidden_states = context_parallel_attention(
            *streams, attention_mask=attention_mask, scale=scale, mode=self.cuda_cp_mode
        )
    hidden_states = hidden_states.flatten(2, 3).to(latent_q.dtype)
    encoder_hidden_states = encoder_hidden_states.flatten(2, 3).to(latent_q.dtype)
    if self.to_out is not None:
        hidden_states = self.to_out[0](hidden_states)
        if self.sp_enabled:
            # The row-parallel partials are summed by the reduce-scatter back to this rank's
            # sequence shard; the partials each carried the full bias.
            hidden_states = reduce_scatter_to_sequence_parallel_region(hidden_states, dim=1)
            hidden_states = _sp_unbias(hidden_states, self.to_out[0])
        hidden_states = self.to_out[1](hidden_states)
    if self.to_add_out is not None:
        encoder_hidden_states = self.to_add_out(encoder_hidden_states)
    return (hidden_states, encoder_hidden_states)


class CudaHunyuanVideoTransformer3DModel(HunyuanVideoTransformer3DModel):
    def __init__(self, config):
        super().__init__(config)
        self.joint_attention_mask_mode = config.joint_attention_mask_mode
        # Context parallelism runs through the compact attention below.
        self.cp_degree = config.cp_degree
        if config.joint_attention_mask_mode == "compact":
            for layer in self.modules():
                if isinstance(layer, HunyuanVideoAttention):
                    layer.forward = types.MethodType(_attention_forward, layer)
                    layer.cuda_cp_mode = config.cp_mode if config.cp_degree > 1 else None

    def _shard_video(self, hidden_states, image_rotary_emb):
        """This context-parallel rank's contiguous block of the video tokens and its rotary
        rows."""
        if self.cp_degree == 1:
            return hidden_states, image_rotary_emb
        local = hidden_states.shape[1] // self.cp_degree  # the config refuses an uneven split
        start = dist.get_rank(get_cp_group()) * local
        return (
            hidden_states.narrow(1, start, local).contiguous(),
            tuple(t.narrow(0, start, local) for t in image_rotary_emb),
        )

    def _gather_video(self, hidden_states):
        if self.cp_degree == 1:
            return hidden_states
        return gather_from_tensor_model_parallel_region_with_dim(
            hidden_states, 1, process_group=get_cp_group()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        pooled_projections: torch.Tensor,
        guidance: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> tuple[torch.Tensor] | Transformer2DModelOutput:
        del attention_kwargs
        batch_size, _, num_frames, height, width = hidden_states.shape
        p, p_t = (self.config.patch_size, self.config.patch_size_t)
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p
        post_patch_width = width // p
        image_rotary_emb = self.rope(hidden_states)
        temb, token_replace_emb = self.time_text_embed(timestep, pooled_projections, guidance)
        if token_replace_emb is not None:
            raise NotImplementedError(
                "token_replace conditioning is not enabled in HunyuanVideo M3"
            )
        hidden_states = self.x_embedder(hidden_states)
        encoder_hidden_states = self.context_embedder(
            encoder_hidden_states, timestep, encoder_attention_mask
        )
        latent_sequence_length = hidden_states.shape[1]
        condition_sequence_length = encoder_hidden_states.shape[1]
        sequence_length = latent_sequence_length + condition_sequence_length
        attention_mask = torch.ones(
            batch_size, sequence_length, device=hidden_states.device, dtype=torch.bool
        )
        effective_condition_sequence_length = encoder_attention_mask.sum(dim=1, dtype=torch.int)
        effective_sequence_length = latent_sequence_length + effective_condition_sequence_length
        indices = torch.arange(sequence_length, device=hidden_states.device).unsqueeze(0)
        mask_indices = indices >= effective_sequence_length.unsqueeze(1)
        attention_mask = attention_mask.masked_fill(mask_indices, False)
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
        if self.joint_attention_mask_mode == "compact":
            attention_mask = _prepare_compact_joint_bias(attention_mask, hidden_states.dtype)
        # SP: only the video stream is sharded; the text stream, the mask and the rotary
        # tables stay full, since each attention gathers the video stream back first.
        if self.sp_enabled:
            hidden_states = scatter_to_process_group_spmd(
                hidden_states, partition_dim=1, rank=self.global_rank.get_rank()
            )
        # Context parallelism: the key mask keeps the whole sequence's length; each attention
        # attends this rank's queries to every key.
        hidden_states, image_rotary_emb = self._shard_video(hidden_states, image_rotary_emb)
        for block in self.transformer_blocks:
            hidden_states, encoder_hidden_states = block(
                hidden_states, encoder_hidden_states, temb, attention_mask, image_rotary_emb
            )
        # SP: the single-stream blocks run on the full joint sequence.
        if self.sp_enabled:
            hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
        for block in self.single_transformer_blocks:
            hidden_states, encoder_hidden_states = block(
                hidden_states, encoder_hidden_states, temb, attention_mask, image_rotary_emb
            )
        hidden_states = self._gather_video(hidden_states)
        hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, -1, p_t, p, p
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
        hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if not return_dict:
            return (hidden_states,)
        return Transformer2DModelOutput(sample=hidden_states)
