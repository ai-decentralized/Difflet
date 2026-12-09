"""Flux's DiT module on the CUDA backend.

On one GPU this is the shared ``NeuronFluxTransformer2DModel``
(``difflet/models/flux/modeling_flux.py``) unchanged. ``CudaFluxTransformer`` changes only the
context-parallel forward (``config.context_parallel_enabled``), so that each rank computes one
GPU's numbers for the rows it holds:

- **Double-stream blocks.** Each rank carries one contiguous block of the image tokens, with
  their rotary rows, through the 19 blocks; the 512 text tokens stay whole on every rank, so the
  text stream's GEMMs keep one GPU's shapes. The attention keeps one GPU's ``[text ‖ image]``
  key order: Ulysses through ``joint_ulysses_attention`` with ``text_first``, gather-KV by
  all-gathering the image keys and values behind the text's. Ring
  (``joint_ring_attention``) passes the image keys and values around the CP group and folds in
  the text's.
- **Single-stream blocks.** The image rows are all-gathered once, joined behind the text as on
  one GPU, and each rank takes one contiguous block of that joint sequence (and of the rotary
  rows) through the 38 blocks. Contiguous blocks in rank order are the joint sequence in one
  GPU's order, so ``ulysses_attention`` and an all-gather of the keys and values both attend
  in that order, with no text row computed twice; ring passes those blocks around the CP group
  as ``ring_attention`` passes any sequence's.

Ulysses and gather-KV compute one GPU's numbers; ring's partials merge by their log-sum-exp, so
it matches one GPU to rounding, not bit for bit.
- **Output.** The joint rows are all-gathered before the text is dropped and ``norm_out``
  runs, so ``norm_out`` and the 3072-to-64 ``proj_out`` run on every image token, as on one
  GPU: on half of the rows that projection rounds differently.
- **The 12288-to-3072 projections** (the image stream's feed-forward output and the single
  blocks' ``proj_out_mlp``) run on a rank's share of the rows with a zero bias
  (``_one_gpu_kernel_forward``): without a bias, cuBLAS picks another kernel for a rank's rows
  than for one GPU's, and the rows come out different.

The attention's collectives run eagerly, outside a compiled block's graph; the projections
around them still compile.
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F

from difflet.layers.embeddings import apply_rotary_emb
from difflet.models.flux.modeling_flux import (
    NeuronFluxTransformer2DModel,
    attention_wrapper_sharded_without_swap,
)
from difflet.ops import (
    gather_from_tensor_model_parallel_region_with_dim,
    get_cp_rank_spmd,
    joint_ring_attention,
    joint_ulysses_attention,
    ring_attention,
    scatter_to_process_group_spmd,
    ulysses_attention,
)


@torch.compiler.disable
def _attend(query, key, value, *, text_len: int, cp_mode: str, group) -> torch.Tensor:
    """This rank's rows of one GPU's attention, ``[B, H, S_local, d]`` in and out.

    ``text_len`` > 0 (a double block): the first ``text_len`` rows are the whole text and the
    rest this rank's image block; the keys are ``[text ‖ every image token]``. ``text_len`` 0
    (a single block): the rows are this rank's block of the joint sequence. ``cp_mode`` is
    ``ulysses``, ``ring`` or ``gather_kv``."""
    scale = 1.0 / math.sqrt(query.shape[-1])
    if cp_mode == "ring":
        if not text_len:
            return ring_attention(query, key, value, scale=scale)
        return joint_ring_attention(
            query,
            key[:, :, text_len:],
            value[:, :, text_len:],
            key[:, :, :text_len],
            value[:, :, :text_len],
            scale=scale,
            text_first=True,
        )
    if cp_mode == "ulysses":
        if not text_len:
            return ulysses_attention(query, key, value, scale=scale)
        text, image = (
            tuple(t[:, :, :text_len] for t in (query, key, value)),
            tuple(t[:, :, text_len:] for t in (query, key, value)),
        )
        img_out, txt_out = joint_ulysses_attention(
            image[0], text[0], image[1], image[2], text[1], text[2], scale=scale, text_first=True
        )
        return torch.cat([txt_out, img_out], dim=2)
    # Gather-KV: one all-gather of the stacked keys and values, then one GPU's attention call
    # on this rank's queries.
    sharded = torch.stack([key[:, :, text_len:], value[:, :, text_len:]])
    key, value = (
        torch.cat([whole[:, :, :text_len], gathered], dim=2) if text_len else gathered
        for whole, gathered in zip(
            (key, value),
            gather_from_tensor_model_parallel_region_with_dim(
                sharded, gather_dim=3, process_group=group
            ).unbind(0),
        )
    )
    return attention_wrapper_sharded_without_swap(query, key, value)


def _context_parallel_attention_forward(
    self,
    hidden_states: torch.Tensor,
    image_rotary_emb: torch.Tensor,
    attention_mask=None,
    encoder_hidden_states: torch.Tensor | None = None,
    rotary_emb_text=None,
    rotary_emb_image=None,
):
    """``NeuronFluxAttention.forward`` on a context-parallel rank at tp=1: one GPU's
    projections, norms and rotary on this rank's rows (``image_rotary_emb`` is their rotary
    rows), with ``_attend`` across the CP group. Bound to each block's ``attn`` by
    ``CudaFluxTransformer``; the Neuron context-parallel branches it replaces split the text
    stream too and attend out of one GPU's key order."""
    del attention_mask, rotary_emb_text, rotary_emb_image  # Flux passes no mask on GPUs
    batch = hidden_states.shape[0]
    query, key, value = (p(hidden_states) for p in (self.to_q, self.to_k, self.to_v))
    head_dim = key.shape[-1] // self.heads

    def heads(x):
        return x.view(batch, -1, self.heads, head_dim).transpose(1, 2)

    query, key, value = heads(query), heads(key), heads(value)
    query, key = self.norm_q(query), self.norm_k(key)
    text_len = 0
    if encoder_hidden_states is not None:
        text_len = encoder_hidden_states.shape[1]
        txt_query, txt_key, txt_value = (
            heads(p(encoder_hidden_states))
            for p in (self.add_q_proj, self.add_k_proj, self.add_v_proj)
        )
        txt_query, txt_key = self.norm_added_q(txt_query), self.norm_added_k(txt_key)
        query, key, value = (
            torch.cat(pair, dim=2)
            for pair in ((txt_query, query), (txt_key, key), (txt_value, value))
        )
    query = apply_rotary_emb(query, image_rotary_emb)
    key = apply_rotary_emb(key, image_rotary_emb)
    out = _attend(query, key, value, text_len=text_len, cp_mode=self.cp_mode, group=self.cp_group)
    out = out.transpose(1, 2).reshape(batch, -1, self.heads * head_dim).to(query.dtype)
    if encoder_hidden_states is None:
        return out
    txt_out, img_out = out[:, :text_len], out[:, text_len:]
    return self.to_out[1](self.to_out[0](img_out)), self.to_add_out(txt_out)


def _one_gpu_kernel_forward(self, x):
    """``RowParallelLinear.forward`` at tp=1, with the GEMM given a zero bias.

    A context-parallel rank runs this projection on 1/cp of the rows one GPU runs it on. For
    Flux's bias-free 12288-to-3072 GEMM, cuBLAS picks one kernel at one GPU's 4096 (or 4608) rows
    and another at a rank's 2048 (2304), and the same rows come out different. With a bias the
    GEMM goes through cuBLASLt's bias epilogue, which picks, at a rank's rows, the kernel one
    GPU's bias-free call picks at its rows (measured on RTX PRO 6000, torch 2.11 with CUDA
    12.8); a zero bias leaves the sums as they are. The text stream's projection keeps the
    bias-free call: every rank runs it on all 512 rows, as one GPU does, and there the two paths
    differ."""
    out = F.linear(x, self.weight, self.weight.new_zeros(self.weight.shape[0]))
    if self.skip_bias_add:
        return out, self.bias
    return out if self.bias is None else out + self.bias


class CudaFluxTransformer(NeuronFluxTransformer2DModel):
    """The shared Flux DiT with CUDA's context-parallel forward (the module docstring)."""

    def __init__(self, config):
        super().__init__(config)
        if not self.context_parallel_enabled:
            return
        for block in (*self.transformer_blocks, *self.single_transformer_blocks):
            block.attn.forward = types.MethodType(_context_parallel_attention_forward, block.attn)
        split_rows = [block.ff.net[2] for block in self.transformer_blocks] + [
            block.proj_out_mlp for block in self.single_transformer_blocks
        ]
        for projection in split_rows:
            projection.forward = types.MethodType(_one_gpu_kernel_forward, projection)

    def _split(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        rank = get_cp_rank_spmd(self.global_rank.get_rank())
        return scatter_to_process_group_spmd(
            tensor, partition_dim=dim, rank=rank, process_group=self.cp_group
        )

    def _gather(self, tensor: torch.Tensor) -> torch.Tensor:
        return gather_from_tensor_model_parallel_region_with_dim(
            tensor, gather_dim=1, process_group=self.cp_group
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        guidance: torch.Tensor,
        image_rotary_emb: torch.Tensor,
    ) -> torch.Tensor:
        if not self.context_parallel_enabled:
            return super().forward(
                hidden_states,
                encoder_hidden_states,
                pooled_projections,
                timestep,
                guidance,
                image_rotary_emb,
            )
        # The embeddings as the shared forward computes them, on every row.
        dtype = self.config.neuron_config.torch_dtype
        timestep = timestep.to(dtype) * 1000
        if guidance is not None and guidance.numel() > 0:
            guidance = guidance.to(dtype)
        hidden_states = self.x_embedder(hidden_states)
        if guidance is not None:
            guidance = guidance * 1000
        temb = (
            self.time_text_embed(timestep, guidance, pooled_projections)
            if self.config.guidance_embeds
            else self.time_text_embed(timestep, pooled_projections)
        )
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        text_len = encoder_hidden_states.shape[1]
        rotary = torch.cat(
            [image_rotary_emb[:text_len], self._split(image_rotary_emb[text_len:], dim=0)]
        )
        hidden_states = self._split(hidden_states, dim=1)
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=rotary,
            )
        hidden_states = torch.cat([encoder_hidden_states, self._gather(hidden_states)], dim=1)
        hidden_states = self._split(hidden_states, dim=1)
        rotary = self._split(image_rotary_emb, dim=0)
        for block in self.single_transformer_blocks:
            hidden_states = block(hidden_states=hidden_states, temb=temb, image_rotary_emb=rotary)
        hidden_states = self._gather(hidden_states)[:, text_len:]
        return self.proj_out(self.norm_out(hidden_states, temb))


__all__ = ["CudaFluxTransformer"]
