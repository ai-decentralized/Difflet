"""LTX-2's transformer forward on one CUDA device: prompt keys and values reused across steps,
all-valid text masks dropped, and fused eager kernels.

``install`` gives a loaded diffusers ``LTX2VideoTransformer3DModel`` (the LTX-2.0 checkpoint,
default profile, one device or CFG-parallel) Difflet's own forward. It computes what diffusers'
forward computes, with three differences:

1. **Text masks.** The default pipeline's text masks are all ones: LTX-2's connectors replace
   the prompt's padding with learned registers. Diffusers still turns such a mask into an
   all-zero additive bias, which sends the text cross-attentions to PyTorch's memory-efficient
   SDPA kernel and materializes a ``(B, heads, S, 1024)`` bias per call. A mask whose bias is
   zero everywhere is dropped, so those attentions run on the flash kernel, as the
   self-attentions do. Adding zero changes no score, so only the kernel's own rounding differs.
   Any other mask keeps diffusers' bias.
2. **Prompt keys and values.** Each block's text cross-attentions (``attn2``, ``audio_attn2``)
   project the prompt to keys and values that do not change during a request. Inside
   ``prompt_cache`` (the application enters it around one request) the caption projections and
   every block's normalized keys and values are computed once, at the first denoising step, and
   reused while the same prompt tensors come back; outside it they are computed on every call.
   The same modules compute them on the same inputs, so they equal the per-step ones.
3. **Fused eager kernels.** In eager mode the blocks' normalization and modulation, gated
   residuals and split rotary embedding run as ``kernels``' one-pass Triton kernels, which
   equal diffusers' arithmetic bit for bit. Compiled blocks keep plain torch ops, which
   Inductor fuses itself.

Calls the forward does not cover (spatio-temporal guidance, isolated modalities, attention
kwargs, masks that are not ``(B, L)``, LTX-2.3's prompt modulation) and blocks it does not fit
(gated or prompt-modulated attention, perturbed attention, another attention processor) keep
diffusers' forward.
"""

from __future__ import annotations

import inspect
import types
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_ltx2 import (
    AudioVisualModelOutput,
    LTX2AudioVideoAttnProcessor,
    LTX2VideoTransformer3DModel,
    LTX2VideoTransformerBlock,
    apply_split_rotary_emb,
)

from . import kernels

_STOCK_FORWARD = LTX2VideoTransformer3DModel.forward
_SIGNATURE = inspect.signature(_STOCK_FORWARD)


# ---------------------------------------------------------------------------------------- ops


class _TorchOps:
    """Diffusers' elementwise expressions as diffusers writes them (compiled blocks, and any
    call the kernels do not cover)."""

    @staticmethod
    def norm_modulate(norm, x, scale, shift):
        return norm(x) * (1 + scale) + shift

    @staticmethod
    def norm_modulate2(norm, x, scale, shift, scale2, shift2):
        n = norm(x)
        return n * (1 + scale) + shift, n * (1 + scale2) + shift2

    @staticmethod
    def gated(residual, update, gate):
        return residual + update * gate

    @staticmethod
    def rope(x, freqs):
        return apply_split_rotary_emb(x, freqs)


class _KernelOps(_TorchOps):
    """The same expressions through ``kernels`` where they apply (eager mode on CUDA)."""

    @staticmethod
    def norm_modulate(norm, x, scale, shift):
        if kernels.norm_modulate_supported(x, scale, shift):
            return kernels.norm_modulate(x, norm.eps, scale, shift)
        return _TorchOps.norm_modulate(norm, x, scale, shift)

    @staticmethod
    def norm_modulate2(norm, x, scale, shift, scale2, shift2):
        if kernels.norm_modulate_supported(x, scale, shift, scale2, shift2):
            return kernels.norm_modulate(x, norm.eps, scale, shift, scale2, shift2)
        return _TorchOps.norm_modulate2(norm, x, scale, shift, scale2, shift2)

    @staticmethod
    def gated(residual, update, gate):
        if kernels.gated_residual_supported(residual, update, gate):
            return kernels.gated_residual(residual, update, gate)
        return _TorchOps.gated(residual, update, gate)

    @staticmethod
    def rope(x, freqs):
        if kernels.split_rope_supported(x, freqs):
            return kernels.split_rope(x, freqs)
        return _TorchOps.rope(x, freqs)


# ---------------------------------------------------------------------------------- attention


def _attend(attn, query, key, value, bias):
    """``LTX2AudioVideoAttnProcessor``'s attention on normalized, rotated ``(B, S, heads * D)``
    projections, through PyTorch's SDPA as diffusers' native backend calls it."""
    query, key, value = (t.unflatten(2, (attn.heads, -1)) for t in (query, key, value))
    out = F.scaled_dot_product_attention(
        query.permute(0, 2, 1, 3),
        key.permute(0, 2, 1, 3),
        value.permute(0, 2, 1, 3),
        attn_mask=bias,
        dropout_p=0.0,
        is_causal=False,
    )
    out = out.permute(0, 2, 1, 3).flatten(2, 3).to(query.dtype)
    out = attn.to_out[0](out)
    return attn.to_out[1](out)


def _self_attention(ops, attn, x, freqs):
    query, key = attn.norm_q(attn.to_q(x)), attn.norm_k(attn.to_k(x))
    return _attend(attn, ops.rope(query, freqs), ops.rope(key, freqs), attn.to_v(x), None)


def _cross_modal_attention(ops, attn, x, context, query_freqs, key_freqs):
    query, key = attn.norm_q(attn.to_q(x)), attn.norm_k(attn.to_k(context))
    return _attend(
        attn, ops.rope(query, query_freqs), ops.rope(key, key_freqs), attn.to_v(context), None
    )


def _text_attention(attn, x, key, value, bias):
    return _attend(attn, attn.norm_q(attn.to_q(x)), key, value, bias)


# -------------------------------------------------------------------------------------- block


def _block(
    ops, block, hidden_states, audio_hidden_states, temb, temb_audio, temb_ca_scale_shift,
    temb_ca_audio_scale_shift, temb_ca_gate, temb_ca_audio_gate, video_rotary_emb,
    audio_rotary_emb, ca_video_rotary_emb, ca_audio_rotary_emb, prompt,
):  # fmt: skip
    """``LTX2VideoTransformerBlock.forward`` for the LTX-2.0 block (``_fits``), with the
    prompt's keys, values and biases precomputed: ``prompt = (key, value, bias, audio_key,
    audio_value, audio_bias)``."""
    text_key, text_value, text_bias, audio_text_key, audio_text_value, audio_text_bias = prompt
    batch_size = hidden_states.size(0)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.get_mod_params(
        block.scale_shift_table, temb, batch_size
    )
    a_shift_msa, a_scale_msa, a_gate_msa, a_shift_mlp, a_scale_mlp, a_gate_mlp = (
        block.get_mod_params(block.audio_scale_shift_table, temb_audio, batch_size)
    )

    # 1. Self-attention, video then audio.
    norm_hidden_states = ops.norm_modulate(block.norm1, hidden_states, scale_msa, shift_msa)
    attn_hidden_states = _self_attention(ops, block.attn1, norm_hidden_states, video_rotary_emb)
    hidden_states = ops.gated(hidden_states, attn_hidden_states, gate_msa)

    norm_audio = ops.norm_modulate(block.audio_norm1, audio_hidden_states, a_scale_msa, a_shift_msa)
    attn_audio = _self_attention(ops, block.audio_attn1, norm_audio, audio_rotary_emb)
    audio_hidden_states = ops.gated(audio_hidden_states, attn_audio, a_gate_msa)

    # 2. Text cross-attention on the precomputed prompt keys and values.
    attn_hidden_states = _text_attention(
        block.attn2, block.norm2(hidden_states), text_key, text_value, text_bias
    )
    hidden_states = hidden_states + attn_hidden_states
    attn_audio = _text_attention(
        block.audio_attn2,
        block.audio_norm2(audio_hidden_states),
        audio_text_key,
        audio_text_value,
        audio_text_bias,
    )
    audio_hidden_states = audio_hidden_states + attn_audio

    # 3. Audio-to-video and video-to-audio cross-attention, both from one normalization of
    #    each stream taken before either update.
    v_a2v_scale, v_a2v_shift, v_v2a_scale, v_v2a_shift = block.get_mod_params(
        block.video_a2v_cross_attn_scale_shift_table[:4, :], temb_ca_scale_shift, batch_size
    )
    (a2v_gate,) = block.get_mod_params(
        block.video_a2v_cross_attn_scale_shift_table[4:, :], temb_ca_gate, batch_size
    )
    a_a2v_scale, a_a2v_shift, a_v2a_scale, a_v2a_shift = block.get_mod_params(
        block.audio_a2v_cross_attn_scale_shift_table[:4, :], temb_ca_audio_scale_shift, batch_size
    )
    (v2a_gate,) = block.get_mod_params(
        block.audio_a2v_cross_attn_scale_shift_table[4:, :], temb_ca_audio_gate, batch_size
    )
    video_a2v, video_v2a = ops.norm_modulate2(
        block.audio_to_video_norm, hidden_states,
        v_a2v_scale.squeeze(2), v_a2v_shift.squeeze(2), v_v2a_scale.squeeze(2),
        v_v2a_shift.squeeze(2),
    )  # fmt: skip
    audio_a2v, audio_v2a = ops.norm_modulate2(
        block.video_to_audio_norm, audio_hidden_states,
        a_a2v_scale.squeeze(2), a_a2v_shift.squeeze(2), a_v2a_scale.squeeze(2),
        a_v2a_shift.squeeze(2),
    )  # fmt: skip
    a2v = _cross_modal_attention(
        ops, block.audio_to_video_attn, video_a2v, audio_a2v, ca_video_rotary_emb,
        ca_audio_rotary_emb,
    )  # fmt: skip
    hidden_states = ops.gated(hidden_states, a2v, a2v_gate.squeeze(2))
    v2a = _cross_modal_attention(
        ops, block.video_to_audio_attn, audio_v2a, video_v2a, ca_audio_rotary_emb,
        ca_video_rotary_emb,
    )  # fmt: skip
    audio_hidden_states = ops.gated(audio_hidden_states, v2a, v2a_gate.squeeze(2))

    # 4. Feed-forward.
    ff_output = block.ff(ops.norm_modulate(block.norm3, hidden_states, scale_mlp, shift_mlp))
    hidden_states = ops.gated(hidden_states, ff_output, gate_mlp)
    audio_ff = block.audio_ff(
        ops.norm_modulate(block.audio_norm3, audio_hidden_states, a_scale_mlp, a_shift_mlp)
    )
    audio_hidden_states = ops.gated(audio_hidden_states, audio_ff, a_gate_mlp)
    return hidden_states, audio_hidden_states


def _block_forward(ops):
    def forward(self, *args, difflet_prompt=None, **kwargs):
        """Diffusers' block forward, or Difflet's (``_block``) when called with the prompt's
        precomputed keys and values."""
        if difflet_prompt is None:
            return LTX2VideoTransformerBlock.forward(self, *args, **kwargs)
        return _block(ops, self, *args, prompt=difflet_prompt)

    return forward


def _fits(block) -> bool:
    """Whether ``_block`` computes this block's forward: the LTX-2.0 block (no gated or
    prompt-modulated attention, no perturbed attention) with stock processors on diffusers'
    native SDPA backend and the split rotary embedding."""
    if type(block) is not LTX2VideoTransformerBlock:
        return False
    attentions = (
        block.attn1, block.audio_attn1, block.attn2, block.audio_attn2,
        block.audio_to_video_attn, block.video_to_audio_attn,
    )  # fmt: skip
    return (
        not block.perturbed_attn
        and not block.video_cross_attn_adaln
        and not block.audio_cross_attn_adaln
        and all(
            type(a.processor) is LTX2AudioVideoAttnProcessor
            and a.processor._attention_backend is None
            and a.processor._parallel_config is None
            and a.to_gate_logits is None
            and a.rope_type == "split"
            and isinstance(a.norm_q, torch.nn.RMSNorm)
            for a in attentions
        )
    )


# ------------------------------------------------------------------------------ prompt cache


def _source_key(tensor):
    """What identifies a prompt tensor's contents while a reference to it is held: its memory,
    layout and version counter. ``False`` when there is no version counter (an inference-mode
    tensor), which is never reused."""
    if tensor is None:
        return None
    try:
        version = tensor._version
    except RuntimeError:
        return False
    return (
        tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype,
        tensor.device, version,
    )  # fmt: skip


def _text_bias(attn, mask, batch_size, dtype):
    """Diffusers' additive bias for a ``(B, L)`` text mask, as the processor prepares it, or
    None when it is zero everywhere (an all-ones mask)."""
    if mask is None:
        return None
    bias = ((1 - mask.to(dtype)) * -10000.0).unsqueeze(1)
    bias = attn.prepare_attention_mask(bias, mask.shape[-1], batch_size)
    bias = bias.view(batch_size, attn.heads, -1, bias.shape[-1])
    # One host sync, once per request inside ``prompt_cache``: whether the bias can be dropped
    # decides which attention kernel the whole request uses.
    return None if bool((bias == 0).all()) else bias


def _blocks(transformer):
    # Compiled blocks are wrappers around the module that holds the weights.
    return [getattr(b, "_orig_mod", b) for b in transformer.transformer_blocks]


def _prompt(transformer, encoder_hidden_states, audio_encoder_hidden_states, mask, audio_mask,
            batch_size, video_dim, audio_dim, dtype, audio_dtype):  # fmt: skip
    """Every block's ``(key, value, bias, audio_key, audio_value, audio_bias)``."""
    text = transformer.caption_projection(encoder_hidden_states).view(batch_size, -1, video_dim)
    audio_text = transformer.audio_caption_projection(audio_encoder_hidden_states).view(
        batch_size, -1, audio_dim
    )
    blocks = _blocks(transformer)
    first = blocks[0]
    bias = _text_bias(first.attn2, mask, batch_size, dtype)
    audio_bias = _text_bias(first.audio_attn2, audio_mask, batch_size, audio_dtype)
    prompt = []
    for block in blocks:
        attn, audio_attn = block.attn2, block.audio_attn2
        prompt.append(
            (
                attn.norm_k(attn.to_k(text)),
                attn.to_v(text),
                bias,
                audio_attn.norm_k(audio_attn.to_k(audio_text)),
                audio_attn.to_v(audio_text),
                audio_bias,
            )
        )
    return prompt


def _cached_prompt(transformer, sources, build):
    """``build()``, reused inside ``prompt_cache`` while ``sources`` are the same tensors."""
    cache = transformer._difflet_prompt_cache
    if cache is None:
        return build()
    key = tuple(_source_key(t) for t in sources)
    if False in key:
        return build()
    if cache.get("key") != key:
        cache.clear()
        # The references keep the sources alive, so no other tensor can take their memory
        # while the key is held.
        cache.update(key=key, sources=sources, prompt=build())
    return cache["prompt"]


def release_prompt_cache(transformer) -> None:
    """Drop the cached keys and values now (after the request's last transformer call), keeping
    the scope open; a later call in the scope computes them again. For an ``install``-ed
    transformer."""
    if transformer._difflet_prompt_cache is not None:
        transformer._difflet_prompt_cache.clear()


@contextmanager
def prompt_cache(transformer):
    """Reuse the prompt's keys and values across the calls of one request (module docstring,
    2); the cache is dropped on exit. For an ``install``-ed transformer."""
    if transformer._difflet_prompt_cache is not None:
        yield  # nested: the outer scope owns the cache
        return
    transformer._difflet_prompt_cache = {}
    try:
        yield
    finally:
        transformer._difflet_prompt_cache = None


# ------------------------------------------------------------------------------- the forward


def _covered(self, a: dict[str, Any]) -> bool:
    attention_kwargs = a["attention_kwargs"]
    masks = (a["encoder_attention_mask"], a["audio_encoder_attention_mask"])
    return (
        not a["isolate_modalities"]
        and not a["spatio_temporal_guidance_blocks"]
        and a["perturbation_mask"] is None
        and not attention_kwargs
        and not (torch.is_grad_enabled() and self.gradient_checkpointing)
        and not self.prompt_modulation
        and self.config.use_prompt_embeddings
        and all(m is None or m.ndim == 2 for m in masks)
    )


def fused_forward(self, *args, **kwargs):
    """``LTX2VideoTransformer3DModel.forward`` with the prompt's keys and values precomputed
    (cached inside ``prompt_cache``), all-valid text masks dropped and Difflet's block forward
    (module docstring). Anything it does not cover runs diffusers' forward."""
    bound = _SIGNATURE.bind(self, *args, **kwargs)
    bound.apply_defaults()
    a = bound.arguments
    if not _covered(self, a):
        return _STOCK_FORWARD(self, *args, **kwargs)

    hidden_states = a["hidden_states"]
    audio_hidden_states = a["audio_hidden_states"]
    timestep = a["timestep"]
    audio_timestep = a["audio_timestep"] if a["audio_timestep"] is not None else timestep
    sigma = a["sigma"]
    audio_sigma = a["audio_sigma"] if a["audio_sigma"] is not None else sigma
    use_cross_timestep = a["use_cross_timestep"]
    batch_size = hidden_states.size(0)
    device = hidden_states.device

    # 1. RoPE.
    video_coords, audio_coords = a["video_coords"], a["audio_coords"]
    if video_coords is None:
        video_coords = self.rope.prepare_video_coords(
            batch_size, a["num_frames"], a["height"], a["width"], device, fps=a["fps"]
        )
    if audio_coords is None:
        audio_coords = self.audio_rope.prepare_audio_coords(
            batch_size, a["audio_num_frames"], audio_hidden_states.device
        )
    video_rotary_emb = self.rope(video_coords, device=device)
    audio_rotary_emb = self.audio_rope(audio_coords, device=audio_hidden_states.device)
    ca_video_rotary_emb = self.cross_attn_rope(video_coords[:, 0:1, :], device=device)
    ca_audio_rotary_emb = self.cross_attn_audio_rope(
        audio_coords[:, 0:1, :], device=audio_hidden_states.device
    )

    # 2. Input projections.
    hidden_states = self.proj_in(hidden_states)
    audio_hidden_states = self.audio_proj_in(audio_hidden_states)

    # 3. Timestep embeddings and the global cross-attention modulation.
    gate_factor = self.config.cross_attn_timestep_scale_multiplier / (
        self.config.timestep_scale_multiplier
    )
    temb, embedded_timestep = self.time_embed(
        timestep.flatten(), batch_size=batch_size, hidden_dtype=hidden_states.dtype
    )
    temb = temb.view(batch_size, -1, temb.size(-1))
    embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.size(-1))
    temb_audio, audio_embedded_timestep = self.audio_time_embed(
        audio_timestep.flatten(), batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype
    )
    temb_audio = temb_audio.view(batch_size, -1, temb_audio.size(-1))
    audio_embedded_timestep = audio_embedded_timestep.view(
        batch_size, -1, audio_embedded_timestep.size(-1)
    )
    video_ca_timestep = audio_sigma.flatten() if use_cross_timestep else timestep.flatten()
    video_ca_scale_shift, _ = self.av_cross_attn_video_scale_shift(
        video_ca_timestep, batch_size=batch_size, hidden_dtype=hidden_states.dtype
    )
    video_ca_a2v_gate, _ = self.av_cross_attn_video_a2v_gate(
        video_ca_timestep * gate_factor, batch_size=batch_size, hidden_dtype=hidden_states.dtype
    )
    video_ca_scale_shift = video_ca_scale_shift.view(batch_size, -1, video_ca_scale_shift.shape[-1])
    video_ca_a2v_gate = video_ca_a2v_gate.view(batch_size, -1, video_ca_a2v_gate.shape[-1])
    audio_ca_timestep = sigma.flatten() if use_cross_timestep else audio_timestep.flatten()
    audio_ca_scale_shift, _ = self.av_cross_attn_audio_scale_shift(
        audio_ca_timestep, batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype
    )
    audio_ca_v2a_gate, _ = self.av_cross_attn_audio_v2a_gate(
        audio_ca_timestep * gate_factor,
        batch_size=batch_size,
        hidden_dtype=audio_hidden_states.dtype,
    )
    audio_ca_scale_shift = audio_ca_scale_shift.view(batch_size, -1, audio_ca_scale_shift.shape[-1])
    audio_ca_v2a_gate = audio_ca_v2a_gate.view(batch_size, -1, audio_ca_v2a_gate.shape[-1])

    # 4. The prompt's keys, values and biases for every block.
    sources = (
        a["encoder_hidden_states"], a["audio_encoder_hidden_states"],
        a["encoder_attention_mask"], a["audio_encoder_attention_mask"],
    )  # fmt: skip
    prompt = _cached_prompt(
        self,
        sources,
        lambda: _prompt(
            self,
            *sources,
            batch_size,
            hidden_states.size(-1),
            audio_hidden_states.size(-1),
            hidden_states.dtype,
            audio_hidden_states.dtype,
        ),  # fmt: skip
    )

    # 5. Blocks.
    for block, block_prompt in zip(self.transformer_blocks, prompt, strict=True):
        hidden_states, audio_hidden_states = block(
            hidden_states, audio_hidden_states, temb, temb_audio, video_ca_scale_shift,
            audio_ca_scale_shift, video_ca_a2v_gate, audio_ca_v2a_gate, video_rotary_emb,
            audio_rotary_emb, ca_video_rotary_emb, ca_audio_rotary_emb,
            difflet_prompt=block_prompt,
        )  # fmt: skip

    # 6. Output layers.
    scale_shift_values = self.scale_shift_table[None, None] + embedded_timestep[:, :, None]
    shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]
    hidden_states = self.norm_out(hidden_states)
    hidden_states = hidden_states * (1 + scale) + shift
    output = self.proj_out(hidden_states)

    audio_scale_shift_values = (
        self.audio_scale_shift_table[None, None] + audio_embedded_timestep[:, :, None]
    )
    audio_shift, audio_scale = audio_scale_shift_values[:, :, 0], audio_scale_shift_values[:, :, 1]
    audio_hidden_states = self.audio_norm_out(audio_hidden_states)
    audio_hidden_states = audio_hidden_states * (1 + audio_scale) + audio_shift
    audio_output = self.audio_proj_out(audio_hidden_states)

    if not a["return_dict"]:
        return output, audio_output
    return AudioVisualModelOutput(sample=output, audio_sample=audio_output)


def install(transformer, *, eager_kernels: bool) -> bool:
    """Give a loaded LTX-2.0 transformer Difflet's forward (module docstring), its blocks the
    fused block forward and, with ``eager_kernels``, the Triton kernels. Called once at load,
    before compile; returns False (nothing changed) when a block does not ``_fits``."""
    if type(transformer) is not LTX2VideoTransformer3DModel:
        return False
    blocks = _blocks(transformer)
    if not all(_fits(b) for b in blocks):
        return False
    forward = _block_forward(_KernelOps if eager_kernels and kernels.HAS_TRITON else _TorchOps)
    for block in blocks:
        block.forward = types.MethodType(forward, block)
    transformer.forward = types.MethodType(fused_forward, transformer)
    transformer._difflet_prompt_cache = None  # a dict while ``prompt_cache`` is open
    return True


__all__ = ["fused_forward", "install", "prompt_cache", "release_prompt_cache"]
