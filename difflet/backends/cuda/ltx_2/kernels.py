"""Fused eager CUDA kernels for LTX-2's transformer blocks (Triton), bit-identical to diffusers'.

In eager mode diffusers runs each of a block's elementwise chains as several full-size kernels
over the 2 x 6144 x 4096 video stream (guidance's pair): every adaLN modulation is a product and
a sum after the normalization, every gated residual a product and a sum, and the split rotary
embedding of a query or key widens it to FP32, multiplies, runs two in-place ``addcmul``, makes
it contiguous again and narrows it back, about 1.5 GB of memory traffic each. The kernels below
read their inputs and write their outputs once, with diffusers' FP32 operations, in its order,
rounded where it rounds, so their outputs equal diffusers' bit for bit:

- ``norm_modulate``: the block's unlearned RMSNorm (``block_norm``'s statistic, in PyTorch's
  CUDA order), then ``bf16(bf16(n * bf16(1 + scale)) + shift)``; with a second ``(scale,
  shift)`` it writes both modulations of one normalization (the audio-video cross-attentions).
- ``gated_residual``: ``bf16(residual + bf16(update * gate))``.
- ``split_rope``: diffusers' ``apply_split_rotary_emb`` on a BF16 ``(B, S, heads * D)`` query
  or key with FP32 ``(B, heads, S, D / 2)`` tables: with ``x = (a, b)`` the two halves of a
  head, ``a' = addcmul(round(a * cos), -sin, b)`` and ``b' = addcmul(round(b * cos), sin, a)``,
  each rounded to BF16. PyTorch's CUDA ``addcmul`` computes ``self + t1 * t2`` as one FMA (a
  rounded product and a separate sum differ from it on the GPU), so the kernel does too.

Products and sums are scalar PTX with an explicit rounding mode, as in ``block_norm``: ptxas
contracts Triton's packed FP32 arithmetic into FMAs on sm_120 even with ``enable_fp_fusion``
off. Every function checks its inputs with a ``*_supported`` predicate; the caller keeps
diffusers' arithmetic for anything else.
"""

from __future__ import annotations

import torch

from .block_norm import HAS_TRITON, MIN_ROWS, SUPPORTED_DIMS

if HAS_TRITON:
    import triton
    import triton.language as tl

    from .block_norm import _add, _mul, _row_rstd

_ROW_BLOCK = 1024

if HAS_TRITON:

    @triton.jit
    def _fma(a, b, c):
        """``round(a * b + c)`` as scalar PTX."""
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True,
            pack=1,
        )  # fmt: skip

    @triton.jit
    def _bf16(x):
        """Round an FP32 value to BF16 (nearest even) and widen it back."""
        return x.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

    @triton.jit
    def _modulate(n, scale, shift):
        """``bf16(bf16(n * bf16(1 + scale)) + shift)`` on FP32 copies of BF16 values."""
        one_plus = _bf16(_add(scale, tl.full(scale.shape, 1.0, tl.float32)))
        return _add(_bf16(_mul(n, one_plus)), shift).to(tl.bfloat16, fp_downcast_rounding="rtne")

    @triton.jit
    def _norm_modulate_kernel(
        x, y, scale, shift, y2, scale2, shift2, n_rows, rows_per_sample, mod_stride, mod_stride2,
        eps, N: tl.constexpr, TWO: tl.constexpr,
    ):  # fmt: skip
        rows = tl.program_id(0) + tl.arange(0, 1)
        live = (rows < n_rows)[:, None]
        offsets = rows.to(tl.int64)[:, None] * N + tl.arange(0, 128)[None, :]
        r = _row_rstd(x, offsets, live, eps, N, 1)
        sample = (rows // rows_per_sample).to(tl.int64)[:, None]
        for j in tl.static_range(N // 128):
            cols = j * 128 + tl.arange(0, 128)[None, :]
            v = tl.load(x + offsets + j * 128, mask=live, other=0.0).to(tl.float32)
            n = _bf16(_mul(v, r))
            s = tl.load(scale + sample * mod_stride + cols, mask=live, other=0.0).to(tl.float32)
            b = tl.load(shift + sample * mod_stride + cols, mask=live, other=0.0).to(tl.float32)
            tl.store(y + offsets + j * 128, _modulate(n, s, b), mask=live)
            if TWO:
                s2 = tl.load(scale2 + sample * mod_stride2 + cols, mask=live, other=0.0)
                b2 = tl.load(shift2 + sample * mod_stride2 + cols, mask=live, other=0.0)
                out2 = _modulate(n, s2.to(tl.float32), b2.to(tl.float32))
                tl.store(y2 + offsets + j * 128, out2, mask=live)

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
        y = _add(r, _bf16(_mul(u, g))).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(out + row * n + cols, y, mask=mask)

    @triton.jit
    def _split_rope_kernel(
        x, cos, sin, y, seq, x_stride_b, x_stride_s, c_stride_b, c_stride_h, c_stride_s,
        HEADS: tl.constexpr, R: tl.constexpr, BLOCK_H: tl.constexpr,
    ):  # fmt: skip
        """Axis 0: one token, all heads. ``x``/``y`` rows are ``heads`` heads of ``2 R``."""
        token = tl.program_id(0).to(tl.int64)
        b = token // seq
        s = token % seq
        h = tl.arange(0, BLOCK_H).to(tl.int64)[:, None]
        j = tl.arange(0, R)[None, :]
        mask = (h < HEADS) & (j < R)
        src = x + b * x_stride_b + s * x_stride_s + h * (2 * R) + j
        first = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        second = tl.load(src + R, mask=mask, other=0.0).to(tl.float32)
        table = b * c_stride_b + h * c_stride_h + s * c_stride_s + j
        c = tl.load(cos + table, mask=mask, other=0.0).to(tl.float32)
        sn = tl.load(sin + table, mask=mask, other=0.0).to(tl.float32)
        first_c = _mul(first, c)
        second_c = _mul(second, c)
        out_first = _fma(-sn, second, first_c)
        out_second = _fma(sn, first, second_c)
        dst = y + (b * seq + s) * (HEADS * 2 * R) + h * (2 * R) + j
        tl.store(dst, out_first.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)
        tl.store(dst + R, out_second.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


def _mod_ok(x: torch.Tensor, *params: torch.Tensor) -> bool:
    """``(B, 1, C)`` BF16 modulation rows on ``x``'s device, unit stride over channels."""
    batch, _, channels = x.shape
    return all(
        p.dtype is torch.bfloat16
        and p.device == x.device
        and p.dim() == 3
        and tuple(p.shape) == (batch, 1, channels)
        and p.stride(-1) == 1
        for p in params
    )


def norm_modulate_supported(x: torch.Tensor, *params: torch.Tensor) -> bool:
    """Whether ``norm_modulate`` computes diffusers' result: BF16 CUDA ``(B, S, C)`` activations
    that ``block_norm`` covers and ``(B, 1, C)`` modulation rows."""
    return (
        HAS_TRITON
        and x.is_cuda
        and x.dtype is torch.bfloat16
        and x.dim() == 3
        and x.shape[-1] in SUPPORTED_DIMS
        and x.shape[0] * x.shape[1] >= MIN_ROWS
        and x.is_contiguous()
        and _mod_ok(x, *params)
    )


def norm_modulate(x, eps: float, scale, shift, scale2=None, shift2=None):
    """``rms_norm(x) * (1 + scale) + shift`` as diffusers computes it, and with ``scale2`` and
    ``shift2`` also the second modulation of the same normalization (a pair is returned)."""
    two = scale2 is not None
    batch, tokens, channels = x.shape
    out = torch.empty_like(x)
    out2 = torch.empty_like(x) if two else out
    _norm_modulate_kernel[(batch * tokens,)](
        x, out, scale, shift, out2, scale2 if two else scale, shift2 if two else shift,
        batch * tokens, tokens, scale.stride(0), (scale2 if two else scale).stride(0), float(eps),
        N=channels, TWO=two, num_warps=2, enable_fp_fusion=False,
    )  # fmt: skip
    return (out, out2) if two else out


def gated_residual_supported(residual, update, gate) -> bool:
    """BF16 CUDA ``(B, S, C)`` residual and update of one shape and a ``(B, 1, C)`` gate."""
    return (
        HAS_TRITON
        and residual.is_cuda
        and residual.dtype is torch.bfloat16
        and update.dtype is torch.bfloat16
        and residual.dim() == 3
        and update.shape == residual.shape
        and update.device == residual.device
        and residual.is_contiguous()
        and update.is_contiguous()
        and _mod_ok(residual, gate)
    )


def gated_residual(residual, update, gate):
    """``residual + update * gate`` as diffusers computes it in BF16."""
    batch, tokens, channels = residual.shape
    out = torch.empty_like(residual)
    if out.numel():
        _gated_residual_kernel[(batch * tokens, triton.cdiv(channels, _ROW_BLOCK))](
            residual, update, gate, out, tokens, channels, gate.stride(0),
            BLOCK=_ROW_BLOCK, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return out


def split_rope_supported(x, freqs) -> bool:
    """A BF16 CUDA ``(B, S, heads * D)`` input with unit channel stride and FP32 ``(B, heads, S,
    D / 2)`` cos and sin of one layout, as LTX-2's split rotary modules return them."""
    if not (HAS_TRITON and x.is_cuda and x.dtype is torch.bfloat16 and x.dim() == 3):
        return False
    cos, sin = freqs
    if cos.dim() != 4 or cos.shape != sin.shape or cos.stride() != sin.stride():
        return False
    batch, heads, seq, half = cos.shape
    return (
        cos.dtype is torch.float32
        and sin.dtype is torch.float32
        and cos.device == x.device
        and tuple(x.shape) == (batch, seq, heads * 2 * half)
        and x.stride(-1) == 1
        and cos.stride(-1) == 1
        and half & (half - 1) == 0
        and heads <= 64
    )


def split_rope(x, freqs):
    """``apply_split_rotary_emb(x, freqs)`` as diffusers computes it, into a new contiguous
    BF16 tensor of ``x``'s shape."""
    cos, sin = freqs
    batch, heads, seq, half = cos.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if out.numel():
        _split_rope_kernel[(batch * seq,)](
            x, cos, sin, out, seq, x.stride(0), x.stride(1),
            cos.stride(0), cos.stride(1), cos.stride(2),
            HEADS=heads, R=half, BLOCK_H=triton.next_power_of_2(heads),
            num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return out


__all__ = [
    "gated_residual",
    "gated_residual_supported",
    "norm_modulate",
    "norm_modulate_supported",
    "split_rope",
    "split_rope_supported",
]
