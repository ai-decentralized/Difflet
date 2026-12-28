"""Qwen-Image's DiT module on the CUDA backend.

On one GPU this is the shared ``_QwenImageTransformerTraceModule``
(``difflet/models/qwen_image/modeling_qwen_image.py``) unchanged: the prompt padding is trimmed
off and a ragged batch's text mask reaches the attention. ``CudaQwenImageTransformer`` changes
only the context-parallel forward (``config.context_parallel_enabled``). There, as in the shared
module, each process carries one contiguous block of the image tokens, with its rotary rows,
through the 60 blocks, and the text stays whole on every process. Three things differ from the
shared CP path, each so that a rank computes one GPU's numbers:

- **Attention order.** One GPU attends ``[text ‖ image]``; the CP attention keeps that order
  (``_ContextParallelAttnProcessor``). Ulysses calls ``joint_ulysses_attention`` with
  ``text_first``; gather-KV all-gathers the image keys and values into
  ``[text ‖ every image token]``. Ring (``joint_ring_attention``) passes the image keys and
  values around the CP group and folds in the text's; its partials merge by their log-sum-exp,
  so ring matches one GPU to rounding, not bit for bit.
- **Output.** The blocks' image rows are all-gathered before ``norm_out``, so ``norm_out`` and
  the 3072-to-64 ``proj_out`` run on every token, as on one GPU. On half of the rows cuBLAS may
  run that skinny projection as a split-K GEMM one GPU's does not use.
- **Prompt padding.** The padding is trimmed as on one GPU (``_trim_text_padding``). Diffusers'
  joint key mask would cover only this rank's image rows, so each row's valid text length goes
  to the attention instead, which masks a row whose prompt is shorter than the trimmed text
  (ring: in its text partial).
"""

from __future__ import annotations

import math

import torch

from difflet.models.qwen_image.modeling_qwen_image import (
    _QwenImageTrainiumAttnProcessor,
    _QwenImageTransformerTraceModule,
    _trim_text_padding,
)
from difflet.ops import (
    attention,
    gather_from_tensor_model_parallel_region_with_dim,
    get_cp_rank_spmd,
    joint_ring_attention,
    joint_ulysses_attention,
    scatter_to_process_group_spmd,
)


class _ContextParallelAttnProcessor(_QwenImageTrainiumAttnProcessor):
    """The shared double-stream attention on a context-parallel rank, attending in one GPU's
    ``[text ‖ image]`` order.

    ``CudaQwenImageTransformer`` passes every block each row's valid text length (a host int
    tensor), the shared processor's form for a padded prompt under CP, so every call reaches
    ``_masked_joint_attention``. The projections, norms and rotary before it are the shared
    processor's."""

    def __init__(self, *, cp_group, cp_mode: str):
        super().__init__(context_parallel_enabled=True, cp_group=cp_group, cp_mode=cp_mode)

    # The collectives and the host-side padding check run eagerly, outside a compiled block's
    # graph; the projections around them still compile.
    @torch.compiler.disable
    def _masked_joint_attention(
        self,
        img_query,
        img_key,
        img_value,
        txt_query,
        txt_key,
        txt_value,
        *,
        text_valid_len: torch.Tensor,
        image_seq_len: int,
        cm: dict | None = None,
        constmax_ok: bool = True,
    ) -> torch.Tensor:
        """``[B, S, H, d]`` in (this rank's image rows, the whole text), ``[B, S_txt +
        S_img/cp, H, d]`` out in ``[text ‖ image]`` order. ``cp_mode`` is ``ulysses``, ``ring``
        or ``gather_kv``."""
        del cm, constmax_ok  # the neuron backend's const-max attention
        scale = 1.0 / math.sqrt(txt_query.shape[-1])
        # A host tensor, so no device sync: mask only a row shorter than the trimmed text.
        padded = bool((text_valid_len < txt_query.shape[1]).any())
        if self.cp_mode == "ring":
            out = joint_ring_attention(
                *(
                    t.transpose(1, 2)
                    for t in (
                        torch.cat([txt_query, img_query], dim=1),
                        img_key,
                        img_value,
                        txt_key,
                        txt_value,
                    )
                ),
                scale=scale,
                text_valid_len=text_valid_len if padded else None,
                text_first=True,
            )
            return out.transpose(1, 2)
        if self.cp_mode == "ulysses":
            img_out, txt_out = joint_ulysses_attention(
                *(
                    t.transpose(1, 2)
                    for t in (img_query, txt_query, img_key, img_value, txt_key, txt_value)
                ),
                scale=scale,
                key_valid_len=text_valid_len + image_seq_len if padded else None,
                text_first=True,
            )
            return torch.cat([txt_out, img_out], dim=2).transpose(1, 2)
        # Gather-KV: K and V all-gathered separately, then one GPU's attention call on this
        # rank's queries.
        img_key, img_value = (
            gather_from_tensor_model_parallel_region_with_dim(
                t, gather_dim=1, process_group=self.cp_group
            )
            for t in (img_key, img_value)
        )
        q, k, v = (
            torch.cat(pair, dim=1).transpose(1, 2)
            for pair in ((txt_query, img_query), (txt_key, img_key), (txt_value, img_value))
        )
        if padded:
            # diffusers' joint key mask, [text_mask | ones(image)], over every image key.
            keys = torch.arange(k.shape[2])
            mask = (keys < text_valid_len.view(-1, 1)) | (keys >= txt_query.shape[1])
            mask = mask.view(-1, 1, 1, k.shape[2]).to(q.device)
            return attention(q, k, v, scale=scale, causal=False, attention_mask=mask).transpose(
                1, 2
            )
        b, h, s_q, d = q.shape
        out = attention(
            q.reshape(b * h, s_q, d),
            k.reshape(b * h, k.shape[2], d),
            v.reshape(b * h, k.shape[2], d),
            scale=scale,
            causal=False,
            attention_mask=None,
        )
        return out.reshape(b, h, s_q, d).transpose(1, 2)


class CudaQwenImageTransformer(_QwenImageTransformerTraceModule):
    """The shared Qwen-Image trace module with CUDA's prompt trim and text mask, and its
    context-parallel forward (the module docstring)."""

    def __init__(self, config, *, trim_text_padding: bool = True):
        # The component passes False under sequence parallelism, which trims the prompt to a
        # multiple of the TP degree before the module instead; CP never runs beside TP.
        super().__init__(config, apply_text_mask=True, trim_text_padding=trim_text_padding)
        if not self.context_parallel_enabled:
            return
        for block in self.transformer.transformer_blocks:
            block.attn.processor = _ContextParallelAttnProcessor(
                cp_group=self.cp_group, cp_mode=self.cp_mode
            )
        # A pre-hook keeps norm_out's parameter names, which the checkpoint loader matches.
        self.transformer.norm_out.register_forward_pre_hook(self._gather_image_rows)

    def _gather_image_rows(self, _norm_out, args):
        hidden_states, temb = args
        hidden_states = gather_from_tensor_model_parallel_region_with_dim(
            hidden_states, gather_dim=1, process_group=self.cp_group
        )
        return hidden_states, temb

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.context_parallel_enabled:
            return super().forward(
                hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_mask, guidance
            )
        batch, image_seq_len = hidden_states.shape[:2]
        text_valid_len = None
        if encoder_hidden_states_mask is not None:
            encoder_hidden_states, mask = _trim_text_padding(
                encoder_hidden_states, encoder_hidden_states_mask
            )
            if mask is not None:
                # The encoder pads on the right, so a row's mask is its first n tokens.
                text_valid_len = mask.sum(dim=1).cpu()
        if text_valid_len is None:
            text_valid_len = torch.full((batch,), encoder_hidden_states.shape[1])
        rank = get_cp_rank_spmd(self.global_rank.get_rank())
        hidden_states = scatter_to_process_group_spmd(
            hidden_states, partition_dim=1, rank=rank, process_group=self.cp_group
        )
        return self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            encoder_hidden_states_mask=None,
            guidance=guidance if self.guidance_embeds else None,
            img_shapes=self.img_shapes * batch,
            attention_kwargs={"text_valid_len": text_valid_len, "image_seq_len": image_seq_len},
            return_dict=False,
        )[0]


__all__ = ["CudaQwenImageTransformer"]
