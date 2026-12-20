"""Fused eager CUDA kernels for Qwen-Image's dual-stream blocks (Triton).

In eager mode each Qwen-Image block runs its q/k RMS norms and rotary embedding as chains of
separate elementwise kernels over every token and head (Diffusers' ``RMSNorm``: a cast to fp32,
a square, a mean, a multiply, a cast back and the weight; the real-valued rotary: a negation, a
stack, two casts, two products, a sum and a cast back), copies q, k and v twice on their way to
attention (the ``[text ‖ image]`` concatenation, then a head-major copy), and applies each adaLN
modulation and gated residual as two kernels. The kernels below do each chain in one pass, and
attention reads the joint q, k and v in place.

Each kernel but one computes what the modeling computes, with its fp32 arithmetic and its bf16
rounding points:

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
- ``norm_modulate``: the LayerNorm before each modulation and the modulation in one pass. Its
  FP32 mean and variance reduce in another order than PyTorch's LayerNorm, so a few of its bf16
  outputs differ from the two ops' by one step; it is as close to the exact result.

The GEMMs run on ``linear.py``'s Triton GEMM, which writes the bias, the tanh GELU or the gated
residual in its epilogue with the same rounding points, where ``linear.CONFIGS`` lists them for
the device and row count, and on cuBLAS elsewhere. Its split tail and the text stream's configs
add in another order than cuBLAS, so the block is not bit for bit the modeling's; it is as close
to the block in FP32 (``tests/unit/backends/test_cuda_qwen_image_fused_block.py``).
``pack_qkv`` concatenates each stream's q, k and v weights into one tensor at load and leaves the
three projections as views of it, so one GEMM produces q, k and v with no second copy of the
weights. ``ModulationCache`` keeps each block's adaLN modulation per timestep: it depends on the
timestep alone, so the CUDA transformer fills it for a request's whole schedule before the first
step (``ModulationCache.prefill``), and a request repeats the previous request's schedule when
the step count and resolution match.

In eager mode the text stream's work runs on a second CUDA stream beside the image stream's
(``fused_block_body``). ``fuse_blocks`` replaces each block's ``forward`` with
``fused_block_forward`` at load. The CUDA transformer does this for a bf16 model on a one-device
mesh, eager or compiled; tensor, sequence and context parallelism keep the modeling's forward.
Under ``--torch-compile`` the fused blocks stay as they are (``COMPILE_CORES``); with it on, the
kernels are registered as custom operators (``torch.ops.difflet_qwen_image``), so each compiled
block core calls them as opaque nodes and inductor compiles what lies between them. A call the
fused forward does not cover (a text mask, per-row text lengths, a ``modulate_index``) is handed
back to the modeling's forward.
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
    def _rms_rows(x, R: tl.constexpr, HEAD: tl.constexpr):
        """The sum of squares of each row of an FP32 ``[R, HEAD]`` tile in the order of PyTorch's
        CUDA ``mean`` over a contiguous row (the module docstring)."""
        e02, e13 = tl.split(tl.reshape(_square(x), [R, 32, 2, 2]))
        e0, e2 = tl.split(e02)
        e1, e3 = tl.split(e13)
        acc = ((e0 + e1) + e2) + e3
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [R, 2, 16]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [R, 2, 8]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [R, 2, 4]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [R, 2, 2]), (0, 2, 1)))
        acc = lo + hi
        lo, hi = tl.split(acc)
        return lo + hi

    @triton.jit
    def _norm_rope(x, w, c, s, eps, R: tl.constexpr, HEAD: tl.constexpr):
        """RMS norm with weight ``w`` and the rotary of each row of an FP32 ``[R, HEAD]`` tile of
        bf16 values: ``bf16(x * rstd)``, ``bf16(that * w)``, then ``bf16(round(n * cos) +
        round(rotate(n) * sin))`` with ``rotate(n) = (-odd, even)`` and the row's ``cos``/``sin``
        (``[R, HEAD]`` or ``[1, HEAD]``)."""
        rstd = tl.rsqrt(_rms_rows(x, R, HEAD) * (1.0 / HEAD) + eps)
        n = (x * rstd[:, None]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        n = (n * w[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        even, odd = tl.split(tl.reshape(n, [R, HEAD // 2, 2]))
        c_even, c_odd = tl.split(tl.reshape(tl.broadcast_to(c, [R, HEAD]), [R, HEAD // 2, 2]))
        s_even, s_odd = tl.split(tl.reshape(tl.broadcast_to(s, [R, HEAD]), [R, HEAD // 2, 2]))
        out_even = _mul_sub(even, c_even, odd, s_even)
        out_odd = _mul_add(odd, c_odd, even, s_odd)
        return tl.reshape(tl.join(out_even, out_odd), [R, HEAD]).to(
            tl.bfloat16, fp_downcast_rounding="rtne"
        )

    @triton.jit
    def _norm_rope_heads(
        src, weight, cos_row, sin_row, dst, mask, eps, HEAD: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        """One token's heads: ``src`` and ``dst`` are ``[BLOCK_H, HEAD]`` pointer tiles
        (``_norm_rope``: the RMS norm, its weight and the rotary)."""
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        d = tl.arange(0, HEAD)
        w = tl.load(weight + d).to(tl.float32)
        c = tl.load(cos_row + d)[None, :]
        s = tl.load(sin_row + d)[None, :]
        tl.store(dst, _norm_rope(x, w, c, s, eps, BLOCK_H, HEAD), mask=mask)

    @triton.jit
    def _joint_qk_norm_rope_kernel(
        tq, tk, tv, iq, ik, iv, wtq, wtk, wiq, wik, tcos, tsin, icos, isin,
        q_out, k_out, v_out, s_txt, s_img, heads,
        t_stride_b, t_stride_s, i_stride_b, i_stride_s, eps,
        HEAD: tl.constexpr, BLOCK_H: tl.constexpr,
    ):  # fmt: skip
        """Axis 0: one joint row (``[text ‖ image]`` per sample); axis 1: q, k or v."""
        which = tl.program_id(1)
        row = tl.program_id(0).to(tl.int64)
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
    def _norm_modulate_kernel(
        x, shift, scale, out, rows_per_sample, n, mod_stride, eps, BLOCK: tl.constexpr
    ):
        """One row: the LayerNorm without affine in FP32 (mean, then the mean square of the
        centred row), rounded to bf16, then ``_modulate_kernel``'s modulation."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        sample = row // rows_per_sample
        v = tl.load(x + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(v, axis=0) / n
        d = tl.where(mask, v - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(d * d, axis=0) / n + eps)
        y = (d * rstd).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        s = tl.load(scale + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(shift + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        one_plus = (1.0 + s).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        m = (y * one_plus).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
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


def norm_modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    """``modulate(layer_norm(x), shift, scale)`` in one pass, for a LayerNorm without affine:
    the norm's statistics in FP32 over each row, its output rounded to bf16, then the
    modulation's rounding points (``modulate``)."""
    batch, tokens, channels = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    if out.numel() == 0:
        return out
    if not (shift.stride(-1) == scale.stride(-1) == 1 and shift.stride(0) == scale.stride(0)):
        shift, scale = shift.contiguous(), scale.contiguous()
    _norm_modulate_kernel[(batch * tokens,)](
        x, shift, scale, out, tokens, channels, shift.stride(0), float(eps),
        BLOCK=triton.next_power_of_2(channels), num_warps=8, enable_fp_fusion=False,
    )  # fmt: skip
    return out


NORM_MODULATE = True  # each LayerNorm and its modulation as one kernel (``norm_modulate``, eager)


def _norm_mod(norm, x, shift, scale):
    """``modulate(norm(x), shift, scale)``: one kernel in eager mode (``norm_modulate``), else
    the norm and the modulation kernel."""
    if NORM_MODULATE and not torch.compiler.is_compiling() and x.is_cuda:
        return norm_modulate(x, shift, scale, norm.eps)
    return _op("modulate")(norm(x), shift, scale)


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


def _joint_attention(attn, img, txt, image_rotary_emb):
    """``_QwenImageTrainiumAttnProcessor``'s joint attention on one device without a mask, from
    each stream's ``(q, k, v)``: the q/k norms, rotary and joint layout in one kernel, SDPA on
    ``(B, H, S, D)`` views of it. Returns the image and text rows of its output."""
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
    return _sdpa_joint(q, k, v, txt[0].shape[1])


def _sdpa_joint(q, k, v, s_txt: int):
    """SDPA on ``(B, H, S, D)`` views of the joint ``(B, S, H, D)`` q, k and v; the image and
    text rows of its output."""
    out = attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        scale=1.0 / math.sqrt(HEAD_DIM), causal=False,
    )  # fmt: skip
    out = out.transpose(1, 2).flatten(2, 3)
    return out[:, s_txt:], out[:, :s_txt]


def _qkv(x, packed, projections, gemms):
    """One stream's q, k and v: one GEMM on the packed weight (``pack_qkv``) where ``gemms``
    lists it at this many rows (Triton, or cuBLAS for ``linear.CUBLAS``), read as column slices;
    else the three projections."""
    config = None
    if packed is not None:
        weight, bias = packed
        config = qlinear.config_for(
            x.numel() // weight.shape[1], weight.shape[1], weight.shape[0], qlinear.EPI_BIAS, gemms
        )
    if config is None:
        return tuple(proj(x) for proj in projections)
    if config == qlinear.CUBLAS:
        qkv = F.linear(x if x.is_contiguous() else x.contiguous(), weight, bias)
    else:
        qkv = _op("linear")(
            x, weight, bias, epilogue=qlinear.EPI_BIAS, residual=None, gate=None, config=config
        )
    return qkv.split(projections[0].out_features, dim=-1)


def _project(x, weight, bias, epilogue, gemms, residual=None, gate=None):
    """``F.linear(x, weight, bias)`` and the op after it (``linear``'s epilogues): one Triton
    kernel when ``gemms`` (``linear.configs_for``) lists the GEMM at this many rows, else cuBLAS
    and the separate kernel."""
    k, n = weight.shape[1], weight.shape[0]
    config = qlinear.config_for(x.numel() // k, k, n, epilogue, gemms)
    if config is not None and config != qlinear.CUBLAS:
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
    img_mod, txt_mod = block.img_mod(temb), block.txt_mod(temb)
    slot = block.__dict__.get("_difflet_core")
    if slot is not None:
        core = slot[0][slot[1]]
        if not isinstance(core, BlockCore):  # its compiled wrapper (``BlockCore``)
            return core(hidden_states, encoder_hidden_states, img_mod, txt_mod, image_rotary_emb)
    return fused_block_body(
        block, hidden_states, encoder_hidden_states, img_mod, txt_mod, image_rotary_emb
    )


def fused_block_body(
    block, hidden_states, encoder_hidden_states, img_mod, txt_mod, image_rotary_emb
):
    """``fused_block_forward`` after the modulations: ``img_mod`` and ``txt_mod`` are the block's
    ``img_mod(temb)`` and ``txt_mod(temb)``.

    In eager mode on CUDA the text stream's work (its norms, modulations, q/k/v, output
    projection and MLP: a few hundred rows against the same weights as the image stream's
    thousands, so bound by reading the weights) runs on a second CUDA stream
    (``text_stream``) beside the image stream's compute-bound GEMMs, joining for the joint
    attention and at the end of the block. Each kernel computes what it computes on one stream."""
    side = text_stream(hidden_states)
    main = torch.cuda.current_stream(hidden_states.device) if side is not None else None
    img_mod1, img_mod2 = img_mod.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod.chunk(2, dim=-1)
    i_shift1, i_scale1, i_gate1 = img_mod1.chunk(3, dim=-1)
    t_shift1, t_scale1, t_gate1 = txt_mod1.chunk(3, dim=-1)
    attn = block.attn
    gemms = getattr(block, "_difflet_gemms", None) or {}
    gated = qlinear.EPI_GATED

    _fork(side, main, encoder_hidden_states, txt_mod)
    with _on(side):
        txt_in = _norm_mod(block.txt_norm1, encoder_hidden_states, t_shift1, t_scale1)
        txt = _qkv(
            txt_in, getattr(attn, "_difflet_packed_txt_qkv", None),
            (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj), gemms,
        )  # fmt: skip
    img_in = _norm_mod(block.img_norm1, hidden_states, i_shift1, i_scale1)
    img = _qkv(
        img_in, getattr(attn, "_difflet_packed_qkv", None), (attn.to_q, attn.to_k, attn.to_v),
        gemms,
    )  # fmt: skip
    _join(side, main, *txt)
    img_attn, txt_attn = _joint_attention(attn, img, txt, image_rotary_emb)

    _fork(side, main, txt_attn)
    with _on(side):
        encoder_hidden_states = _project(
            txt_attn, attn.to_add_out.weight, attn.to_add_out.bias, gated, gemms,
            encoder_hidden_states, t_gate1,
        )  # fmt: skip
        t_shift2, t_scale2, t_gate2 = txt_mod2.chunk(3, dim=-1)
        encoder_hidden_states = _mlp(
            block.txt_mlp, _norm_mod(block.txt_norm2, encoder_hidden_states, t_shift2, t_scale2),
            encoder_hidden_states, t_gate2, gemms,
        )  # fmt: skip
    hidden_states = _project(
        img_attn, attn.to_out[0].weight, attn.to_out[0].bias, gated, gemms, hidden_states,
        i_gate1,
    )  # fmt: skip
    i_shift2, i_scale2, i_gate2 = img_mod2.chunk(3, dim=-1)
    hidden_states = _mlp(
        block.img_mlp, _norm_mod(block.img_norm2, hidden_states, i_shift2, i_scale2),
        hidden_states, i_gate2, gemms,
    )  # fmt: skip
    _join(side, main, encoder_hidden_states)
    return encoder_hidden_states, hidden_states


TEXT_STREAM = True  # run the text stream on its own CUDA stream in eager mode (``text_stream``)
# Compile the cores under ``--torch-compile``. Off: Inductor's graph of a core runs the same
# opaque kernels on one stream, with its own LayerNorm, and measured slower than the eager
# forward (which overlaps the text stream) on the one-GPU 1024x1024 DiT forward.
COMPILE_CORES = False
_TEXT_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def text_stream(x: torch.Tensor):
    """The CUDA stream the text stream's kernels run on beside the image stream's, one per
    device: in eager mode on CUDA while ``TEXT_STREAM`` is on, else None (one stream; under
    ``torch.compile`` the block's graph keeps its order)."""
    if not TEXT_STREAM or x.device.type != "cuda" or torch.compiler.is_compiling():
        return None
    stream = _TEXT_STREAMS.get(x.device)
    if stream is None:
        stream = _TEXT_STREAMS[x.device] = torch.cuda.Stream(x.device)
    return stream


@contextmanager
def _on(stream):
    """``torch.cuda.stream(stream)``, or nothing for None."""
    if stream is None:
        yield
        return
    with torch.cuda.stream(stream):
        yield


def _fork(side, main, *used):
    """``side`` waits for the work queued on ``main`` so far; ``used`` (tensors from ``main``
    that ``side`` reads) stay allocated until ``side``'s work on them is done."""
    if side is None:
        return
    side.wait_stream(main)
    for t in used:
        t.record_stream(side)


def _join(side, main, *made):
    """``main`` waits for the work queued on ``side``; ``made`` (tensors from ``side`` that
    ``main`` reads) stay allocated until ``main``'s work on them is done."""
    if side is None:
        return
    main.wait_stream(side)
    for t in made:
        t.record_stream(main)


def _mlp(mlp, x, residual, gate, gemms):
    """``residual + gate * mlp(x)`` for Diffusers' tanh-GELU ``FeedForward`` (``net``: the GELU's
    projection, a dropout that is the identity in eval mode, the output projection)."""
    up, down = mlp.net[0].proj, mlp.net[2]
    h = _project(x, up.weight, up.bias, qlinear.EPI_GELU, gemms)
    return _project(h, down.weight, down.bias, qlinear.EPI_GATED, gemms, residual, gate)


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


def pack_qkv(attn) -> bool:
    """Pack each stream's q, k and v projections into one ``(3 * inner, dim)`` weight and bias
    (``attn._difflet_packed_qkv`` for the image stream, ``attn._difflet_packed_txt_qkv`` for the
    text stream); the projections' parameters become views of it (no second copy).

    The fused forward then runs a stream's q, k and v as one GEMM where ``linear`` lists it
    (``linear.CONFIGS``), reading q, k and v as column slices of its output. Anywhere else (other
    row counts, another device, the modeling's forward) the three projections run as before on
    their views. Returns False, packing nothing, when a projection has no bias."""
    streams = (
        ("_difflet_packed_qkv", (attn.to_q, attn.to_k, attn.to_v)),
        ("_difflet_packed_txt_qkv", (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)),
    )
    if any(proj.bias is None for _, group in streams for proj in group):
        return False
    for name, group in streams:
        weight = torch.cat([proj.weight.detach() for proj in group])
        bias = torch.cat([proj.bias.detach() for proj in group])
        for i, proj in enumerate(group):
            rows = slice(i * proj.out_features, (i + 1) * proj.out_features)
            proj.weight = torch.nn.Parameter(weight[rows], requires_grad=False)
            proj.bias = torch.nn.Parameter(bias[rows], requires_grad=False)
        setattr(attn, name, (weight, bias))
    return True


class ModulationCache:
    """Every block's adaLN modulation (``img_mod(temb)``, ``txt_mod(temb)``) per timestep.

    A Qwen-Image block's modulation is a function of the timestep alone (``temb`` is the
    timestep's embedding; no guidance embedding), yet each denoise step recomputes it: 120
    GEMVs that read 13.6 GB of weights. The CUDA transformer sets ``key`` (the bf16 timestep
    values the DiT embeds) around each forward and reuses what is kept under it. Before a
    request's first step the CUDA application fills in its whole schedule (``prefill``): per
    block and stream one GEMM over the steps not kept yet, so each weight is read once a
    request instead of once a step (the same products, summed by a GEMM kernel rather than a
    GEMV, so the last bits can differ from a step's own). A forward at a timestep that is not
    kept computes the modulations as the modeling does and keeps them. At most ``max_steps``
    timesteps are kept, least recently used first out (about 4.4 MB each for one image at
    Qwen-Image's width). Without a key nothing is cached."""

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

    @staticmethod
    def _key(values: torch.Tensor, dtype: torch.dtype) -> tuple:
        values = values.detach().to(dtype).reshape(-1)
        return (str(dtype), tuple(values.view(_BITS[values.element_size()]).tolist()))

    def prefill(self, transformer, timesteps: torch.Tensor, batch: int = 1) -> int:
        """Keep every block's modulation for the timestep values ``timesteps`` (one per step,
        the DiT's input values in its dtype), each step's for ``batch`` images, before the steps
        run: one timestep embedding for the steps not kept yet and, per block, one GEMM over
        them for ``img_mod`` and one for ``txt_mod``, so each weight is read once rather than
        once per step. Returns the number of steps added; 0 (nothing changed) when the schedule
        would not fit in ``max_steps``."""
        values = timesteps.detach().reshape(-1)
        bits = values.view(_BITS[values.element_size()]).tolist()
        steps = {}  # each step's key, first occurrence, in schedule order
        for i, b in enumerate(bits):
            steps.setdefault((str(values.dtype), (b,) * batch), i)
        if len(steps) > self.max_steps:
            return 0
        new = [(key, i) for key, i in steps.items() if key not in self._steps]
        if not new:
            return 0
        rows = values[[i for _, i in new]]
        temb = transformer.time_text_embed(rows, rows)  # (its hidden_states argument: the dtype)
        for index, block in enumerate(transformer.transformer_blocks):
            for name in ("img", "txt"):
                modulation = getattr(block, f"{name}_mod")
                out = type(modulation).forward(modulation, temb)
                for row, (key, _) in enumerate(new):
                    self.key = key
                    value = out[row : row + 1]
                    self.put((index, name), value if batch == 1 else value.repeat(batch, 1))
        self.key = None
        return len(new)

    @contextmanager
    def step(self, timestep: torch.Tensor, dtype: torch.dtype):
        """Key the blocks' lookups to this forward's timestep: its values in the DiT's dtype
        (the diffusers forward casts the timestep to it before embedding it). Reads the
        timestep on the host: the forward's prompt trim syncs at the same point."""
        self.key = self._key(timestep, dtype)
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


class BlockCore(torch.nn.Module):
    """A fused block's work after its modulations (``fused_block_body``), as a module: what
    ``torch.compile`` wraps. The block's forward looks its modulations up eagerly (the
    ``ModulationCache`` reads host-side keys) and then calls its core, so the compiled graph
    has no break in it. Cores are kept in ``transformer._difflet_cores``, a list outside the
    transformer's module tree (``core_list``), and each block finds its own there by index, so
    the compiled wrapper that replaces a core in the list is what the block calls."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, hidden_states, encoder_hidden_states, img_mod, txt_mod, image_rotary_emb):
        return fused_block_body(
            self.block, hidden_states, encoder_hidden_states, img_mod, txt_mod, image_rotary_emb
        )


def core_list(transformer) -> torch.nn.ModuleList | None:
    """The fused blocks' ``BlockCore`` list when every block is fused (what the CUDA transformer
    compiles instead of the blocks), else None."""
    cores = transformer.__dict__.get("_difflet_cores")
    if cores is None or len(cores) != len(transformer.transformer_blocks):
        return None
    return cores


def fuse_blocks(transformer, *, pack: bool = True) -> int:
    """Give every block of a loaded bf16 Qwen-Image DiT that ``_fits`` the fused forward, its
    core (``BlockCore``) and its packed q/k/v projections (``pack_qkv``); other blocks keep the
    modeling's. Returns the number of blocks changed (0 without Triton)."""
    if not HAS_TRITON:
        return 0
    fused = [b for b in transformer.transformer_blocks if _fits(b)]
    cores = torch.nn.ModuleList([BlockCore(block) for block in fused])
    transformer.__dict__["_difflet_cores"] = cores  # not a submodule: no second copy of keys
    for index, block in enumerate(fused):
        block.forward = types.MethodType(fused_block_forward, block)
        block._difflet_gemms = qlinear.configs_for(next(block.parameters()).device)
        block.__dict__["_difflet_core"] = (cores, index)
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
