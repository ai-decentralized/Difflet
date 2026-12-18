"""Fused eager CUDA kernels for Qwen-Image's dual-stream blocks (Triton).

In eager mode each Qwen-Image block runs its q/k RMS norms and rotary embedding as chains of
separate elementwise kernels over every token and head (Diffusers' ``RMSNorm``: a cast to fp32,
a square, a mean, a multiply, a cast back and the weight; the real-valued rotary: a negation, a
stack, two casts, two products, a sum and a cast back), copies q, k and v twice on their way to
attention (the ``[text ‖ image]`` concatenation, then a head-major copy), and applies each adaLN
modulation and gated residual as two kernels. The kernels below do each chain in one pass, and
attention reads the joint q, k and v in place.

Each kernel computes what the modeling computes, with its fp32 arithmetic and its bf16 rounding
points, so a block's outputs are bit-identical to the modeling's:

- ``joint_qk_norm_rope``: per token and head the RMS statistic sums the 128 squares in the
  order of PyTorch's CUDA ``mean`` over a contiguous row (32 lanes each add four adjacent
  squares in sequence, then the lanes fold in halves: lane i + lane i+16, then i+8, i+4, i+2,
  i+1), times 1/128, plus eps, ``rsqrt``; then ``bf16(x * rstd)``, ``bf16(that * weight)`` and
  the rotary ``bf16(round(n * cos) + round(rotate(n) * sin))``. The products and their sum are
  scalar PTX with explicit rounding: Triton lowers plain fp32 arithmetic to packed ``f32x2``
  instructions on sm_100 and later, which ptxas contracts into FMAs even with
  ``enable_fp_fusion=False``, and an FMA moves the sum off PyTorch's at bf16 rounding ties.
  Text rows come first in each sample, then image rows, as the modeling concatenates them; V is
  copied into the same layout.
- ``modulate``: ``bf16(bf16(x * bf16(1 + scale)) + shift)``, Diffusers' ``_modulate``.
- ``gated_residual``: ``bf16(residual + bf16(gate * update))``.

``fuse_blocks`` replaces each block's ``forward`` with ``fused_block_forward`` at load. The CUDA
transformer does this for a bf16 model in eager mode on a one-device mesh: under
``--torch-compile`` inductor fuses the chains itself, and tensor, sequence and context
parallelism keep the modeling's forward. A call the fused forward does not cover (a text mask,
per-row text lengths, a ``modulate_index``) is handed back to the modeling's forward.
"""

from __future__ import annotations

import math
import types

import torch
from diffusers.models.normalization import RMSNorm

from difflet.ops import attention
from difflet.models.qwen_image.modeling_qwen_image import (
    _qwen_rope_as_real,
    _QwenImageTrainiumAttnProcessor,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = None

HAS_TRITON = triton is not None
HEAD_DIM = 128
_ROW_BLOCK = 1024

if HAS_TRITON:

    @triton.jit
    def _square(x):
        """``round(x * x)`` as scalar PTX, so ptxas cannot fuse it into the sum that follows."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _mul_sub(a, b, c, d):
        """``round(round(a * b) - round(c * d))`` as scalar PTX (no FMA)."""
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t1, t2; mul.rn.f32 t1, $1, $2; mul.rn.f32 t2, $3, $4; "
            "sub.rn.f32 $0, t1, t2; }",
            "=r,r,r,r,r", [a, b, c, d], dtype=tl.float32, is_pure=True, pack=1,
        )  # fmt: skip

    @triton.jit
    def _mul_add(a, b, c, d):
        """``round(round(a * b) + round(c * d))`` as scalar PTX (no FMA)."""
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t1, t2; mul.rn.f32 t1, $1, $2; mul.rn.f32 t2, $3, $4; "
            "add.rn.f32 $0, t1, t2; }",
            "=r,r,r,r,r", [a, b, c, d], dtype=tl.float32, is_pure=True, pack=1,
        )  # fmt: skip

    @triton.jit
    def _norm_rope_heads(
        src, weight, cos_row, sin_row, dst, mask, eps, HEAD: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        """One token's heads: ``src`` and ``dst`` are ``[BLOCK_H, HEAD]`` pointer tiles."""
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        # PyTorch's mean over 128 contiguous values, in its order (module docstring).
        e02, e13 = tl.split(tl.reshape(_square(x), [BLOCK_H, 32, 2, 2]))
        e0, e2 = tl.split(e02)
        e1, e3 = tl.split(e13)
        acc = ((e0 + e1) + e2) + e3
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [BLOCK_H, 2, 16]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [BLOCK_H, 2, 8]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [BLOCK_H, 2, 4]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [BLOCK_H, 2, 2]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(acc)
        rstd = tl.rsqrt((lo + hi) * (1.0 / HEAD) + eps)
        n = (x * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        w = tl.load(weight + tl.arange(0, HEAD)).to(tl.float32)
        n = (n * w[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        # n * cos + rotate(n) * sin with rotate(n) = (-odd, even): round(-o * s) = -round(o * s).
        even, odd = tl.split(tl.reshape(n, [BLOCK_H, HEAD // 2, 2]))
        c_even, c_odd = tl.split(tl.reshape(tl.load(cos_row + tl.arange(0, HEAD)), [HEAD // 2, 2]))
        s_even, s_odd = tl.split(tl.reshape(tl.load(sin_row + tl.arange(0, HEAD)), [HEAD // 2, 2]))
        pair: tl.constexpr = [BLOCK_H, HEAD // 2]
        out_even = _mul_sub(
            even,
            tl.broadcast_to(c_even[None, :], pair),
            odd,
            tl.broadcast_to(s_even[None, :], pair),
        )
        out_odd = _mul_add(
            odd, tl.broadcast_to(c_odd[None, :], pair), even, tl.broadcast_to(s_odd[None, :], pair)
        )
        out = tl.reshape(tl.join(out_even, out_odd), [BLOCK_H, HEAD])
        tl.store(dst, out.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)

    @triton.jit
    def _joint_qk_norm_rope_kernel(
        tq, tk, tv, iq, ik, iv, wtq, wtk, wiq, wik, tcos, tsin, icos, isin,
        q_out, k_out, v_out, s_txt, s_img, heads,
        t_stride_b, t_stride_s, i_stride_b, i_stride_s, eps,
        HEAD: tl.constexpr, BLOCK_H: tl.constexpr,
    ):  # fmt: skip
        """Axis 0: one joint row (``[text ‖ image]`` per sample); axis 1: q, k or v."""
        row = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        sample = row // (s_txt + s_img)
        token = row % (s_txt + s_img)
        head = tl.arange(0, BLOCK_H).to(tl.int64)[:, None]
        dim = tl.arange(0, HEAD)[None, :]
        mask = (head < heads) & (dim < HEAD)
        dst = (row * heads + head) * HEAD + dim
        if token < s_txt:
            src = sample * t_stride_b + token * t_stride_s + head * HEAD + dim
            table = token * HEAD
            if which == 0:
                _norm_rope_heads(
                    tq + src, wtq, tcos + table, tsin + table, q_out + dst, mask, eps, HEAD, BLOCK_H
                )
            elif which == 1:
                _norm_rope_heads(
                    tk + src, wtk, tcos + table, tsin + table, k_out + dst, mask, eps, HEAD, BLOCK_H
                )
            else:
                tl.store(v_out + dst, tl.load(tv + src, mask=mask), mask=mask)
        else:
            src = sample * i_stride_b + (token - s_txt) * i_stride_s + head * HEAD + dim
            table = (token - s_txt) * HEAD
            if which == 0:
                _norm_rope_heads(
                    iq + src, wiq, icos + table, isin + table, q_out + dst, mask, eps, HEAD, BLOCK_H
                )
            elif which == 1:
                _norm_rope_heads(
                    ik + src, wik, icos + table, isin + table, k_out + dst, mask, eps, HEAD, BLOCK_H
                )
            else:
                tl.store(v_out + dst, tl.load(iv + src, mask=mask), mask=mask)

    @triton.jit
    def _modulate_kernel(x, shift, scale, out, rows_per_sample, n, mod_stride, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        sample = row // rows_per_sample
        v = tl.load(x + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(scale + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(shift + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        one_plus = (1.0 + s).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        m = (v * one_plus).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(
            out + row * n + cols, (m + b).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask
        )

    @triton.jit
    def _gated_residual_kernel(
        res, upd, gate, out, rows_per_sample, n, gate_stride, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        sample = row // rows_per_sample
        r = tl.load(res + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(upd + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate + sample * gate_stride + cols, mask=mask, other=0.0).to(tl.float32)
        gu = (g * u).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(
            out + row * n + cols, (r + gu).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask
        )


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``bf16(bf16(x * bf16(1 + scale)) + shift)`` for a bf16 ``(B, S, C)`` ``x``; ``shift`` and
    ``scale`` are ``(B, C)`` bf16 chunks of the block's modulation (unit stride across channels,
    one shared row stride)."""
    batch, tokens, channels = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    if out.numel() == 0:
        return out
    if not (shift.stride(-1) == scale.stride(-1) == 1 and shift.stride(0) == scale.stride(0)):
        shift, scale = shift.contiguous(), scale.contiguous()
    _modulate_kernel[(batch * tokens, triton.cdiv(channels, _ROW_BLOCK))](
        x, shift, scale, out, tokens, channels, shift.stride(0),
        BLOCK=_ROW_BLOCK, num_warps=4, enable_fp_fusion=False,
    )  # fmt: skip
    return out


def gated_residual(
    residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """``bf16(residual + bf16(gate * update))``: bf16 ``(B, S, C)`` residual and update, a
    ``(B, C)`` bf16 gate."""
    batch, tokens, channels = residual.shape
    residual, update = residual.contiguous(), update.contiguous()
    out = torch.empty_like(residual)
    if out.numel() == 0:
        return out
    if gate.stride(-1) != 1:
        gate = gate.contiguous()
    _gated_residual_kernel[(batch * tokens, triton.cdiv(channels, _ROW_BLOCK))](
        residual, update, gate, out, tokens, channels, gate.stride(0),
        BLOCK=_ROW_BLOCK, num_warps=4, enable_fp_fusion=False,
    )  # fmt: skip
    return out


def joint_qk_norm_rope(txt_qkv, img_qkv, norms, txt_rope, img_rope, eps: float, heads: int):
    """The joint ``[text ‖ image]`` q, k and v, each a new contiguous bf16
    ``(B, S_txt + S_img, heads, 128)``: q and k RMS-normalised with their stream's weights and
    rotated by their stream's ``(cos, sin)`` fp32 ``(S, 128)`` tables, v copied.
    ``txt_qkv``/``img_qkv`` are each stream's three ``(B, S, heads * 128)`` projections;
    ``norms`` are the weights ``(text q, text k, image q, image k)``."""
    tq, tk, tv = (t.contiguous() for t in txt_qkv)
    iq, ik, iv = (t.contiguous() for t in img_qkv)
    batch, s_txt, _ = tq.shape
    s_img = iq.shape[1]
    joint = (batch, s_txt + s_img, heads, HEAD_DIM)
    q_out, k_out, v_out = (torch.empty(joint, dtype=tq.dtype, device=tq.device) for _ in range(3))
    if q_out.numel() == 0:
        return q_out, k_out, v_out
    (tcos, tsin), (icos, isin) = txt_rope, img_rope
    _joint_qk_norm_rope_kernel[(batch * (s_txt + s_img), 3)](
        tq, tk, tv, iq, ik, iv, *(w.contiguous() for w in norms),
        tcos.contiguous(), tsin.contiguous(), icos.contiguous(), isin.contiguous(),
        q_out, k_out, v_out, s_txt, s_img, heads,
        tq.stride(0), tq.stride(1), iq.stride(0), iq.stride(1), float(eps),
        HEAD=HEAD_DIM, BLOCK_H=triton.next_power_of_2(heads), num_warps=4,
        enable_fp_fusion=False,
    )  # fmt: skip
    return q_out, k_out, v_out


def _attention(attn, hidden_states, encoder_hidden_states, image_rotary_emb):
    """``_QwenImageTrainiumAttnProcessor``'s joint attention on one device without a mask: the
    q/k norms, rotary and joint layout in one kernel, SDPA on ``(B, H, S, D)`` views of it."""
    img = (attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states))
    txt = (
        attn.add_q_proj(encoder_hidden_states),
        attn.add_k_proj(encoder_hidden_states),
        attn.add_v_proj(encoder_hidden_states),
    )
    img_freqs, txt_freqs = image_rotary_emb
    norms = (
        attn.norm_added_q.weight,
        attn.norm_added_k.weight,
        attn.norm_q.weight,
        attn.norm_k.weight,
    )
    q, k, v = joint_qk_norm_rope(
        txt, img, norms, _qwen_rope_as_real(txt_freqs), _qwen_rope_as_real(img_freqs),
        attn.norm_q.eps, attn.heads,
    )  # fmt: skip
    out = attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        scale=1.0 / math.sqrt(HEAD_DIM), causal=False,
    )  # fmt: skip
    out = out.transpose(1, 2).flatten(2, 3)
    s_txt = encoder_hidden_states.shape[1]
    img_out = attn.to_out[0](out[:, s_txt:].contiguous())
    if len(attn.to_out) > 1:
        img_out = attn.to_out[1](img_out)
    return img_out, attn.to_add_out(out[:, :s_txt].contiguous())


def fused_block_forward(
    block,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_hidden_states_mask: torch.Tensor | None,
    temb: torch.Tensor,
    image_rotary_emb=None,
    joint_attention_kwargs: dict | None = None,
    modulate_index: torch.Tensor | None = None,
):
    """``QwenImageTransformerBlock.forward`` with the fused kernels (module docstring). A text
    mask, per-row text lengths, a missing rotary or a ``modulate_index`` take the modeling's
    forward."""
    kwargs = joint_attention_kwargs or {}
    if (
        modulate_index is not None
        or image_rotary_emb is None
        or encoder_hidden_states_mask is not None
        or kwargs.get("attention_mask") is not None
        or kwargs.get("text_valid_len") is not None
    ):
        return type(block).forward(
            block, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb,
            image_rotary_emb, joint_attention_kwargs, modulate_index,
        )  # fmt: skip
    img_mod1, img_mod2 = block.img_mod(temb).chunk(2, dim=-1)
    txt_mod1, txt_mod2 = block.txt_mod(temb).chunk(2, dim=-1)
    i_shift1, i_scale1, i_gate1 = img_mod1.chunk(3, dim=-1)
    t_shift1, t_scale1, t_gate1 = txt_mod1.chunk(3, dim=-1)
    img_in = modulate(block.img_norm1(hidden_states), i_shift1, i_scale1)
    txt_in = modulate(block.txt_norm1(encoder_hidden_states), t_shift1, t_scale1)
    img_attn, txt_attn = _attention(block.attn, img_in, txt_in, image_rotary_emb)
    hidden_states = gated_residual(hidden_states, img_attn, i_gate1)
    encoder_hidden_states = gated_residual(encoder_hidden_states, txt_attn, t_gate1)

    i_shift2, i_scale2, i_gate2 = img_mod2.chunk(3, dim=-1)
    img_mlp = block.img_mlp(modulate(block.img_norm2(hidden_states), i_shift2, i_scale2))
    hidden_states = gated_residual(hidden_states, img_mlp, i_gate2)
    t_shift2, t_scale2, t_gate2 = txt_mod2.chunk(3, dim=-1)
    txt_mlp = block.txt_mlp(modulate(block.txt_norm2(encoder_hidden_states), t_shift2, t_scale2))
    encoder_hidden_states = gated_residual(encoder_hidden_states, txt_mlp, t_gate2)
    return encoder_hidden_states, hidden_states


def _fits(block) -> bool:
    """Whether ``fused_block_forward`` computes this block's forward, checked once at load: the
    one-device processor without context parallelism or a const-max sigma (set only on the
    layers its table routes), whole heads of 128 with Diffusers' RMS q/k norms and LayerNorms
    without affine. A block whose ``attn`` is not an attention (the zero-attention diagnostic)
    has no processor and keeps the modeling's forward."""
    attn = block.attn
    processor = getattr(attn, "processor", None)
    if type(processor) is not _QwenImageTrainiumAttnProcessor or processor.context_parallel_enabled:
        return False
    norms = (attn.norm_q, attn.norm_k, attn.norm_added_q, attn.norm_added_k)
    return (
        getattr(attn, "constmax_sigma", None) is None
        and all(
            type(n) is RMSNorm and n.weight is not None and n.weight.numel() == HEAD_DIM
            for n in norms
        )
        and len({n.eps for n in norms}) == 1  # one eps for the four norms
        and attn.to_q.out_features == attn.heads * HEAD_DIM
        and all(
            not ln.elementwise_affine
            for ln in (block.img_norm1, block.img_norm2, block.txt_norm1, block.txt_norm2)
        )
    )


def fuse_blocks(transformer) -> int:
    """Give every block of a loaded bf16 Qwen-Image DiT that ``_fits`` the fused forward; other
    blocks keep the modeling's. Returns the number of blocks changed (0 without Triton)."""
    if not HAS_TRITON:
        return 0
    fused = [b for b in transformer.transformer_blocks if _fits(b)]
    for block in fused:
        block.forward = types.MethodType(fused_block_forward, block)
    return len(fused)


__all__ = ["fuse_blocks", "fused_block_forward", "gated_residual", "joint_qk_norm_rope", "modulate"]
