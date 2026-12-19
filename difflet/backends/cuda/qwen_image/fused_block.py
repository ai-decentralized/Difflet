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

The block's GEMMs stay cuBLAS or move to ``linear.py``, whose Triton GEMM writes the bias, the
tanh GELU or the gated residual in its epilogue with the same rounding points; a GEMM shape
without a measured, bit-identical tile configuration stays on cuBLAS. ``pack_qkv`` concatenates
each stream's q, k and v weights into one tensor at load and leaves the three projections as
views of it, so one GEMM produces q, k and v (each output column is the same dot product) and
no second copy of the weights is kept. ``ModulationCache`` keeps each block's adaLN
modulation per timestep: it depends on the timestep alone, and a request repeats the previous
request's schedule when the step count and resolution match.

``fuse_blocks`` replaces each block's ``forward`` with ``fused_block_forward`` at load. The CUDA
transformer does this for a bf16 model on a one-device mesh, eager or compiled; tensor,
sequence and context parallelism keep the modeling's forward. Under ``--torch-compile`` the
kernels are registered as custom operators (``torch.ops.difflet_qwen_image``), so each compiled
block calls them as opaque nodes and inductor compiles what lies between them. A call the fused
forward does not cover (a text mask, per-row text lengths, a ``modulate_index``) is handed back
to the modeling's forward.
"""

from __future__ import annotations

import math
import types
from collections import OrderedDict
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from diffusers.models.activations import GELU
from diffusers.models.normalization import RMSNorm

from difflet.backends.cuda.qwen_image import linear as qlinear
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


def _same_layout(qkv):
    """A stream's q, k and v as the kernel reads them: one row stride and batch stride for the
    three, unit stride across channels. The column slices of one packed projection already are;
    anything else is copied."""
    if all(t.stride(-1) == 1 for t in qkv) and len({t.stride()[:-1] for t in qkv}) == 1:
        return tuple(qkv)
    return tuple(t.contiguous() for t in qkv)


def joint_qk_norm_rope(txt_qkv, img_qkv, norms, txt_rope, img_rope, eps: float, heads: int):
    """The joint ``[text ‖ image]`` q, k and v, each a new contiguous bf16
    ``(B, S_txt + S_img, heads, 128)``: q and k RMS-normalised with their stream's weights and
    rotated by their stream's ``(cos, sin)`` fp32 ``(S, 128)`` tables, v copied.
    ``txt_qkv``/``img_qkv`` are each stream's three ``(B, S, heads * 128)`` projections (the
    column slices of one packed projection are read in place);
    ``norms`` are the weights ``(text q, text k, image q, image k)``."""
    tq, tk, tv = _same_layout(txt_qkv)
    iq, ik, iv = _same_layout(img_qkv)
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
    packed = getattr(attn, "_difflet_packed_qkv", None)
    if packed is not None:
        # One GEMM per stream (``pack_qkv``): its columns are the three projections' bit for bit.
        (img_w, img_b), (txt_w, txt_b) = packed
        inner = attn.to_q.out_features
        img = F.linear(hidden_states, img_w, img_b).split(inner, dim=-1)
        txt = F.linear(encoder_hidden_states, txt_w, txt_b).split(inner, dim=-1)
    else:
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
    (tcos, tsin), (icos, isin) = _qwen_rope_as_real(txt_freqs), _qwen_rope_as_real(img_freqs)
    q, k, v = _op("joint_qk_norm_rope")(
        [*txt, *img], list(norms), [tcos, tsin, icos, isin], attn.norm_q.eps, attn.heads
    )
    out = attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        scale=1.0 / math.sqrt(HEAD_DIM), causal=False,
    )  # fmt: skip
    out = out.transpose(1, 2).flatten(2, 3)
    s_txt = encoder_hidden_states.shape[1]
    return out[:, s_txt:], out[:, :s_txt]


def _project(x, weight, bias, epilogue, residual=None, gate=None):
    """``F.linear(x, weight, bias)`` and the op after it (``linear``'s epilogues): one Triton
    kernel when ``linear.CONFIGS`` lists the GEMM, else cuBLAS and the separate kernel."""
    k, n = weight.shape[1], weight.shape[0]
    config = qlinear.config_for(x.numel() // k, k, n, epilogue) if x.is_cuda else None
    if config is not None:
        return _op("linear")(
            x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=config
        )
    y = F.linear(x if x.is_contiguous() else x.contiguous(), weight, bias)
    if epilogue == qlinear.EPI_GELU:
        return F.gelu(y, approximate="tanh")
    if epilogue == qlinear.EPI_GATED:
        return _op("gated_residual")(residual, y, gate)
    return y


def _op(name: str):
    """The kernel wrapper ``name``: the function itself in eager mode, its opaque custom op
    (``compile_ops``) while dynamo traces, so inductor runs the kernel as it is."""
    if torch.compiler.is_compiling():
        return getattr(torch.ops.difflet_qwen_image, name)
    return globals()[_EAGER[name]]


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
        block.training
        or modulate_index is not None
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
    modulate_ = _op("modulate")
    img_in = modulate_(block.img_norm1(hidden_states), i_shift1, i_scale1)
    txt_in = modulate_(block.txt_norm1(encoder_hidden_states), t_shift1, t_scale1)
    attn = block.attn
    img_attn, txt_attn = _attention(attn, img_in, txt_in, image_rotary_emb)
    gated = qlinear.EPI_GATED
    hidden_states = _project(
        img_attn, attn.to_out[0].weight, attn.to_out[0].bias, gated, hidden_states, i_gate1
    )
    encoder_hidden_states = _project(
        txt_attn, attn.to_add_out.weight, attn.to_add_out.bias, gated, encoder_hidden_states,
        t_gate1,
    )  # fmt: skip

    i_shift2, i_scale2, i_gate2 = img_mod2.chunk(3, dim=-1)
    hidden_states = _mlp(
        block.img_mlp, modulate_(block.img_norm2(hidden_states), i_shift2, i_scale2),
        hidden_states, i_gate2,
    )  # fmt: skip
    t_shift2, t_scale2, t_gate2 = txt_mod2.chunk(3, dim=-1)
    encoder_hidden_states = _mlp(
        block.txt_mlp, modulate_(block.txt_norm2(encoder_hidden_states), t_shift2, t_scale2),
        encoder_hidden_states, t_gate2,
    )  # fmt: skip
    return encoder_hidden_states, hidden_states


def _mlp(mlp, x, residual, gate):
    """``residual + gate * mlp(x)`` for Diffusers' tanh-GELU ``FeedForward`` (``net``: the GELU's
    projection, a dropout that is the identity in eval mode, the output projection)."""
    up, down = mlp.net[0].proj, mlp.net[2]
    h = _project(x, up.weight, up.bias, qlinear.EPI_GELU)
    return _project(h, down.weight, down.bias, qlinear.EPI_GATED, residual, gate)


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
        and len(attn.to_out) <= 2
        and all(isinstance(m, torch.nn.Dropout) for m in list(attn.to_out)[1:])
        and all(_is_tanh_gelu_mlp(mlp) for mlp in (block.img_mlp, block.txt_mlp))
    )


def _is_tanh_gelu_mlp(mlp) -> bool:
    """Diffusers' ``FeedForward`` with ``activation_fn="gelu-approximate"``, as ``_mlp`` runs it."""
    net = getattr(mlp, "net", ())
    return (
        len(net) == 3
        and type(net[0]) is GELU
        and net[0].approximate == "tanh"
        and isinstance(net[1], torch.nn.Dropout)
        and type(net[2]) is torch.nn.Linear
    )


class _PackedProjections:
    """A stream's q, k and v from its packed GEMM, for the shared processor's ``fused_qkv`` and
    ``fused_add_qkv`` hooks (the modeling's forward: a masked call, and compiled blocks). Each is
    made contiguous, as the separate projections' outputs were, so the ops after them see the
    tensors they saw before."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, inner: int):
        self.weight, self.bias, self.inner = weight, bias, inner

    def __call__(self, x: torch.Tensor):
        qkv = F.linear(x, self.weight, self.bias).split(self.inner, dim=-1)
        return tuple(t.contiguous() for t in qkv)


def pack_qkv(attn) -> bool:
    """Pack each stream's q, k and v projections into one ``(3 * inner, dim)`` weight and bias.

    The three projections' parameters become views of the packed tensors (no second copy). The
    fused forward runs one GEMM per stream and reads q, k and v as column slices of it; the
    modeling's forward reaches the same GEMM through the processor's ``fused_qkv`` hooks.
    cuBLAS computes each column of the packed GEMM as the separate GEMM computes it, K in the
    same order on the same instruction, so the packed projections are bit-identical to the
    three. Returns False, packing nothing, when a projection has no bias."""
    groups = (
        (attn.to_q, attn.to_k, attn.to_v),
        (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj),
    )
    if any(proj.bias is None for group in groups for proj in group):
        return False
    packed = []
    for group in groups:
        weight = torch.cat([proj.weight.detach() for proj in group])
        bias = torch.cat([proj.bias.detach() for proj in group])
        for i, proj in enumerate(group):
            rows = slice(i * proj.out_features, (i + 1) * proj.out_features)
            proj.weight = torch.nn.Parameter(weight[rows], requires_grad=False)
            proj.bias = torch.nn.Parameter(bias[rows], requires_grad=False)
        packed.append((weight, bias))
    attn._difflet_packed_qkv = tuple(packed)
    inner = attn.to_q.out_features
    attn.fused_qkv = _PackedProjections(*packed[0], inner)
    attn.fused_add_qkv = _PackedProjections(*packed[1], inner)
    return True


class ModulationCache:
    """Every block's adaLN modulation (``img_mod(temb)``, ``txt_mod(temb)``) per timestep.

    A Qwen-Image block's modulation is a function of the timestep alone (``temb`` is the
    timestep's embedding; no guidance embedding), yet each denoise step recomputes it: 120
    GEMVs that read 13.6 GB of weights. The CUDA transformer sets ``key`` (the bf16 timestep
    values the DiT embeds) around each forward; the first forward at a timestep computes the
    modulations as the modeling does and keeps them, and a later forward at the same timestep
    (the next request on the same schedule) reuses those tensors, so its output is bit-identical.
    At most ``max_steps`` timesteps are kept, least recently used first out (about 4.4 MB each
    for one image at Qwen-Image's width). Without a key nothing is cached."""

    def __init__(self, max_steps: int = 64):
        self.max_steps = int(max_steps)
        self.key = None
        self._steps: OrderedDict = OrderedDict()

    def get(self, slot):
        entry = self._steps.get(self.key) if self.key is not None else None
        if entry is None:
            return None
        self._steps.move_to_end(self.key)
        return entry.get(slot)

    def put(self, slot, value: torch.Tensor) -> None:
        if self.key is None or self.max_steps <= 0:
            return
        entry = self._steps.get(self.key)
        if entry is None:
            entry = self._steps[self.key] = {}
            while len(self._steps) > self.max_steps:
                self._steps.popitem(last=False)
        entry[slot] = value

    def clear(self) -> None:
        self._steps.clear()

    @contextmanager
    def step(self, timestep: torch.Tensor, dtype: torch.dtype):
        """Key the blocks' lookups to this forward's timestep: its values in the DiT's dtype
        (the diffusers forward casts the timestep to it before embedding it). Reads the
        timestep on the host: the forward's prompt trim syncs at the same point."""
        values = timestep.detach().to(dtype).reshape(-1)
        self.key = (str(dtype), tuple(values.view(_BITS[values.element_size()]).tolist()))
        try:
            yield
        finally:
            self.key = None

    def install(self, modulation: torch.nn.Module, slot) -> None:
        """Route ``modulation`` (a block's ``img_mod`` or ``txt_mod``) through this cache. The
        lookup runs eagerly: under ``torch.compile`` the block's graph breaks around it."""
        compute = type(modulation).forward

        @torch.compiler.disable
        def forward(temb: torch.Tensor) -> torch.Tensor:
            out = self.get(slot)
            if out is None:
                out = compute(modulation, temb)
                self.put(slot, out)
            return out

        modulation.forward = forward


_BITS = {2: torch.int16, 4: torch.int32}


def install_modulation_cache(transformer, *, max_steps: int = 64) -> ModulationCache | None:
    """Give every block's modulation a shared ``ModulationCache``, kept on the transformer as
    ``_difflet_modulation``. None (nothing changed) when the timestep embedding is not the
    timestep's alone (a guidance embedding or an additional condition) or ``max_steps`` is 0."""
    if (
        max_steps <= 0
        or bool(getattr(transformer.config, "guidance_embeds", False))
        or bool(getattr(transformer.time_text_embed, "use_additional_t_cond", False))
    ):
        return None
    cache = ModulationCache(max_steps)
    for index, block in enumerate(transformer.transformer_blocks):
        cache.install(block.img_mod, (index, "img"))
        cache.install(block.txt_mod, (index, "txt"))
    transformer._difflet_modulation = cache
    return cache


def fuse_blocks(transformer, *, pack: bool = True) -> int:
    """Give every block of a loaded bf16 Qwen-Image DiT that ``_fits`` the fused forward and its
    packed q/k/v projections (``pack_qkv``); other blocks keep the modeling's. Returns the
    number of blocks changed (0 without Triton)."""
    if not HAS_TRITON:
        return 0
    fused = [b for b in transformer.transformer_blocks if _fits(b)]
    for block in fused:
        block.forward = types.MethodType(fused_block_forward, block)
        if pack:
            pack_qkv(block.attn)
    return len(fused)


def _joint_qk_norm_rope_flat(qkv, norms, rope, eps: float, heads: int):
    """``joint_qk_norm_rope`` on flat lists, the custom op's signature: ``qkv`` is text q, k, v
    then image q, k, v; ``rope`` text cos, sin then image cos, sin."""
    return joint_qk_norm_rope(
        qkv[:3], qkv[3:], norms, (rope[0], rope[1]), (rope[2], rope[3]), eps, heads
    )


def _eager_linear(*args, **kwargs):
    return qlinear.linear(*args, **kwargs)


#: Each op's eager function, by its global name here (looked up per call).
_EAGER = {
    "modulate": "modulate",
    "gated_residual": "gated_residual",
    "joint_qk_norm_rope": "_joint_qk_norm_rope_flat",
    "linear": "_eager_linear",
}


def _register_compile_ops() -> None:
    """Register each kernel wrapper as a ``difflet_qwen_image`` custom op with its output's
    shape (a fake), so a compiled block traces through ``fused_block_forward`` and inductor
    calls the kernels as opaque ops: its own fusions would round differently."""
    lib = "difflet_qwen_image::"

    @torch.library.custom_op(lib + "modulate", mutates_args=())
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return modulate(x, shift, scale)

    @_modulate.register_fake
    def _modulate_fake(x, shift, scale):
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "gated_residual", mutates_args=())
    def _gated(residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return gated_residual(residual, update, gate)

    @_gated.register_fake
    def _gated_fake(residual, update, gate):
        return torch.empty_like(residual, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "joint_qk_norm_rope", mutates_args=())
    def _joint(
        qkv: list[torch.Tensor], norms: list[torch.Tensor], rope: list[torch.Tensor],
        eps: float, heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
        return _joint_qk_norm_rope_flat(qkv, norms, rope, eps, heads)

    @_joint.register_fake
    def _joint_fake(qkv, norms, rope, eps, heads):
        batch, s_txt, s_img = qkv[0].shape[0], qkv[0].shape[1], qkv[3].shape[1]
        shape = (batch, s_txt + s_img, heads, HEAD_DIM)
        return tuple(qkv[0].new_empty(shape) for _ in range(3))

    @torch.library.custom_op(lib + "linear", mutates_args=())
    def _linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, epilogue: int,
        residual: torch.Tensor | None, gate: torch.Tensor | None, config: list[int],
    ) -> torch.Tensor:  # fmt: skip
        return qlinear.linear(
            x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=tuple(config)
        )

    @_linear.register_fake
    def _linear_fake(x, weight, bias, epilogue, residual, gate, config):
        return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _compile_ops_registered() -> bool:
    try:
        torch.ops.difflet_qwen_image.modulate  # noqa: B018 - raises when not registered
    except (AttributeError, RuntimeError):
        return False
    return True


if HAS_TRITON and not _compile_ops_registered():  # a second import (a reload) keeps the first's
    _register_compile_ops()


__all__ = [
    "ModulationCache",
    "fuse_blocks",
    "fused_block_forward",
    "gated_residual",
    "install_modulation_cache",
    "joint_qk_norm_rope",
    "modulate",
    "pack_qkv",
]
