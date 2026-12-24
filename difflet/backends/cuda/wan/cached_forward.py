"""Wan's DiT forward on one GPU, with the work that repeats across a request done once.

Within one request an expert is called with the same text at every step (the orchestrator's
stacked ``[uncond, cond]`` embeddings, or one prompt's) and the same latent shape. The modeling's
forward recomputes, on every call, what depends on those alone: the 3-D rotary tables, the text
projection, and in every block the cross-attention's keys and values (``to_k`` with its RMS norm,
and ``to_v``): two GEMMs over the 512 text rows per block, eighty per forward. ``cached_forward``
keeps them:

* the rotary tables per latent shape, for the module's life;
* the text projection's per-block cross-attention K and V for the last text tensor the module was
  called with, keyed on that tensor's identity and version counter, not its values (a new tensor
  with equal values recomputes them, which is only slower). ``release_text_cache`` drops them; the
  application does so after each request, so they hold memory only while it runs.

Each block then takes ``(k, v)`` in place of the text: ``fused_block.fused_block_forward`` for a
bf16 model in either mode (compiled per block, its kernels custom ops), ``block_forward`` below
otherwise (the modeling's block with the cross-attention's K and V given). With every block
fused, ``fused_block.fused_blocks_forward`` runs them in turn and merges each FFN residual with
the norm after it. The final LayerNorm and its modulation run as
``fused_block.layer_norm``'s one kernel in both modes: outside the compiled blocks the
modeling's tail is an unfused fp32 chain either way.

The CUDA transformer installs this for one GPU only (``install_cached_forward``): under CFG,
context or tensor parallelism the modeling's forward scatters and gathers around the blocks and
keeps its own path. A call this forward does not cover (a per-token timestep, a timestep that is
not one per sample) takes the modeling's forward, whose blocks compute K and V themselves.
"""

from __future__ import annotations

import math
import types

import torch

from difflet.backends.cuda.wan.fused_block import (
    HAS_TRITON,
    cross_attention_kv,
    cudnn_attention,
    fused_block_forward,
    fused_blocks_forward,
    layer_norm,
    sdpa,
)
from difflet.models.wan.modeling_wan import apply_rotary_emb_half_split
from difflet.ops import apply_rotary_emb_slices

_TEXT_CACHE = "_difflet_text_cache"
_ROTARY_CACHE = "_difflet_rotary_cache"


def _version(t: torch.Tensor):
    try:
        return t._version
    except RuntimeError:  # an inference tensor tracks no version counter
        return None


def release_text_cache(model) -> None:
    """Drop the per-request text K/V ``cached_forward`` keeps on ``model``."""
    model.__dict__.pop(_TEXT_CACHE, None)


def _blocks(model):
    """The blocks as modules, under their ``torch.compile`` wrappers when compiled."""
    return [getattr(block, "_orig_mod", block) for block in model.blocks]


def _fused(blocks) -> bool:
    """Whether every block runs ``fused_block_forward`` (``fuse_blocks``)."""
    return all(block.forward.__func__ is fused_block_forward for block in blocks)


#: The text rows the fused blocks' short cross-attention reads (``_short_text_bias``).
SHORT_TEXT_ROWS = 64


def _short_text_bias(text: torch.Tensor) -> torch.Tensor | None:
    """The per-key bias that lets the first ``SHORT_TEXT_ROWS`` rows of ``text`` stand for all of
    them, or ``None`` when they cannot.

    A prompt shorter than the text length is zero-padded, and Wan's cross-attention has no mask:
    every zero row projects to the same key and value, so its ``n`` padding rows are one key
    whose softmax weight is ``n`` times one row's, an added ``log(n)`` on its score. When every
    sample's nonzero rows end before row ``SHORT_TEXT_ROWS - 1``, the first rows hold them all
    and at least one padding row: the bias is 0 for the rows before the first all-zero row
    across the batch (a shorter sample's own padding among them counts once each),
    ``log(rows left)`` for that row, and ``-inf`` for the rest. One check per request (a host
    sync while the text K/V are built)."""
    rows = text.shape[1]
    present = torch.nonzero((text != 0).any(dim=-1).any(dim=0))
    used = int(present[-1]) + 1 if present.numel() else 0
    if rows <= SHORT_TEXT_ROWS or used >= SHORT_TEXT_ROWS:
        return None
    bias = torch.full((SHORT_TEXT_ROWS,), float("-inf"), dtype=torch.float32, device=text.device)
    bias[:used] = 0.0
    bias[used] = math.log(rows - used)
    return bias


def _text_kv(model, text: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
    """Every block's cross-attention ``(k, v)`` for ``text`` (B, L, text_dim): the text projection
    once, then each block's ``cross_attention_kv``; from the cache when ``text`` is the tensor of
    the last call and unchanged since. With every block fused and a short text
    (``_short_text_bias``), each block gets ``(k, v, bias)`` over the first ``SHORT_TEXT_ROWS``
    rows instead (``fused_block.short_attention``): a fixed key count, so a compiled block takes
    any such prompt without recompiling."""
    cached = model.__dict__.get(_TEXT_CACHE)
    if cached is not None and cached[0] is text and cached[1] == _version(text):
        return cached[2]
    blocks = _blocks(model)
    bias = None
    if _fused(blocks):
        bias = _short_text_bias(text)
    if bias is None:
        projected = model.condition_embedder.text_embedder(text)
        kv = [cross_attention_kv(block.attn2, projected) for block in blocks]
    else:
        projected = model.condition_embedder.text_embedder(text[:, :SHORT_TEXT_ROWS])
        kv = [(*cross_attention_kv(block.attn2, projected), bias) for block in blocks]
    model.__dict__[_TEXT_CACHE] = (text, _version(text), kv)
    return kv


def _rotary(model, hidden_states: torch.Tensor):
    """The rotary tables for this latent shape, built once per shape (they depend on it alone)."""
    cache = model.__dict__.setdefault(_ROTARY_CACHE, {})
    key = (tuple(hidden_states.shape[2:]), model.rope_layout, hidden_states.device)
    if key not in cache:
        cache[key] = model.rope(hidden_states, model.rope_layout)
    return cache[key]


def _cross_attention(attn, hidden_states, k, v) -> torch.Tensor:
    """``WanAttention.forward`` for a cross-attention on one rank with its keys and values given
    (``cross_attention_kv``): the q projection and RMS norm, attention on the head views, and the
    output projection."""
    q = attn._global_rms_norm(attn.norm_q, attn.to_q(hidden_states))
    batch, tokens = q.shape[:2]
    q, k, v = (
        t.unflatten(-1, (attn.local_heads, attn.head_dim)).transpose(1, 2) for t in (q, k, v)
    )
    out = sdpa(q, k, v, attn.head_dim**-0.5, attn._difflet_cudnn)
    out = out.transpose(1, 2).reshape(batch, tokens, -1)
    return attn.to_out[1](attn.to_out[0](out))


def _self_attention(attn, hidden_states, rotary_emb) -> torch.Tensor:
    """``WanAttention.forward`` for a self-attention on one rank, its SDPA on cuDNN's kernel:
    the q/k/v projections, the q/k RMS norms, the rotary, attention on the head views and the
    output projection, the modeling's math otherwise."""
    q = attn._global_rms_norm(attn.norm_q, attn.to_q(hidden_states))
    k = attn._global_rms_norm(attn.norm_k, attn.to_k(hidden_states))
    v = attn.to_v(hidden_states)
    q, k, v = (t.unflatten(-1, (attn.local_heads, attn.head_dim)) for t in (q, k, v))
    rotate = (
        apply_rotary_emb_half_split if attn.rope_layout == "half_split" else apply_rotary_emb_slices
    )
    cos, sin = rotary_emb
    q, k = rotate(q, cos, sin), rotate(k, cos, sin)
    batch, tokens = q.shape[:2]
    out = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn.head_dim**-0.5, True)
    out = out.transpose(1, 2).reshape(batch, tokens, -1)
    return attn.to_out[1](attn.to_out[0](out))


def block_forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb):
    """``WanTransformerBlock.forward`` (one timestep per sample) taking the cross-attention's
    ``(k, v)`` in place of the text; the block's own forward when it gets the text. The modeling's
    math otherwise, op for op: the one-GPU forward of a block without the fused kernels (an fp32
    model)."""
    if not isinstance(encoder_hidden_states, tuple):
        return type(block).forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb)
    if temb.ndim != 3:
        raise ValueError("precomputed cross-attention K/V need one timestep per sample")
    k, v = encoder_hidden_states
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        block.scale_shift_table + temb.float()
    ).chunk(6, dim=1)
    norm_h = (block.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(
        hidden_states
    )
    if block.attn1._difflet_cudnn:
        attn_out = _self_attention(block.attn1, norm_h, rotary_emb)
    else:
        attn_out = block.attn1(norm_h, None, rotary_emb)
    hidden_states = (hidden_states.float() + attn_out * gate_msa).type_as(hidden_states)

    norm_h = block.norm2(hidden_states.float()).type_as(hidden_states)
    hidden_states = hidden_states + _cross_attention(block.attn2, norm_h, k, v)

    norm_h = (block.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
        hidden_states
    )
    ff_out = block.ffn(norm_h)
    return (hidden_states.float() + ff_out.float() * c_gate_msa).type_as(hidden_states)


def cached_forward(model, hidden_states, timestep, encoder_hidden_states, timestep_seq_len=None):
    """``WanTransformer3DModel.forward`` on one GPU with the rotary tables and the text's
    cross-attention K/V cached (module docstring); the modeling's forward for any call with other
    than one timestep per sample."""
    batch = hidden_states.shape[0]
    if timestep.ndim != 1 or timestep.shape[0] != batch or timestep_seq_len is not None:
        return type(model).forward(
            model, hidden_states, timestep, encoder_hidden_states, timestep_seq_len
        )
    _, _, frames, height, width = hidden_states.shape
    p_t, p_h, p_w = model.config.patch_size
    ppf, pph, ppw = frames // p_t, height // p_h, width // p_w

    rotary_emb = _rotary(model, hidden_states)
    hidden_states = model.patch_embedding(hidden_states).flatten(2).transpose(1, 2).contiguous()

    # WanTimeTextEmbedding.forward's timestep half; its text half is in _text_kv.
    embedder = model.condition_embedder
    t = embedder.timesteps_proj(timestep)
    target_dtype = next(iter(embedder.time_embedder.parameters())).dtype
    if t.dtype != target_dtype and target_dtype != torch.int8:
        t = t.to(target_dtype)
    temb = embedder.time_embedder(t).type_as(encoder_hidden_states)
    timestep_proj = embedder.time_proj(embedder.act_fn(temb)).unflatten(1, (6, -1))

    kvs = _text_kv(model, encoder_hidden_states)
    shift, scale = (model.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)
    kernels = HAS_TRITON and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
    if kernels and _fused(_blocks(model)):
        # Every block fused (compiled or not): each FFN residual and the norm after it in one
        # kernel.
        hidden_states = fused_blocks_forward(
            model.blocks, hidden_states, kvs, timestep_proj, rotary_emb,
            (model.norm_out.eps, shift, scale),
        )  # fmt: skip
    elif kernels:
        for block, kv in zip(model.blocks, kvs):
            hidden_states = block(hidden_states, kv, timestep_proj, rotary_emb)
        hidden_states = layer_norm(hidden_states, model.norm_out.eps, shift=shift, scale=scale)
    else:
        for block, kv in zip(model.blocks, kvs):
            hidden_states = block(hidden_states, kv, timestep_proj, rotary_emb)
        hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(
            hidden_states
        )
    hidden_states = model.proj_out(hidden_states)

    hidden_states = hidden_states.reshape(batch, ppf, pph, ppw, p_t, p_h, p_w, -1)
    hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def install_cached_forward(model) -> int:
    """Give a loaded one-GPU ``WanTransformer3DModel`` ``cached_forward``, and every block a forward
    that takes the cross-attention's ``(k, v)``: the fused eager one where ``fuse_blocks`` set it,
    ``block_forward`` otherwise. Call before the blocks are compiled. Returns the number of blocks
    given ``block_forward``. Where cuDNN's SDPA runs (``fused_block.cudnn_attention``), every
    attention of the model uses it: about 7% faster than flash at 480x832x9 on an RTX PRO 6000."""
    param = next(model.parameters())
    cudnn = cudnn_attention(param.device, param.dtype, model.blocks[0].attn1.head_dim)
    swapped = 0
    for block in model.blocks:
        if block.forward.__func__ is not fused_block_forward:
            block.forward = types.MethodType(block_forward, block)
            swapped += 1
        for attn in (block.attn1, block.attn2):
            # A const-max sigma (an experiment's) needs the modeling's attention kernel.
            attn._difflet_cudnn = cudnn and not hasattr(attn, "constmax_sigma")
    model.forward = types.MethodType(cached_forward, model)
    return swapped


__all__ = ["block_forward", "cached_forward", "install_cached_forward", "release_text_cache"]
