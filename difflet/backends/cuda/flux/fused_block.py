"""Fused eager CUDA kernels for Flux's double- and single-stream blocks (Triton).

In eager mode each Flux block runs its q/k RMS norms and rotary embedding as chains of separate
kernels over every token and head: a copy of the head-major view before each ``F.rms_norm``, then
the real rotary as a negation, a stack, two casts to fp32, two products, a sum and a cast back. A
double block also concatenates q, k and v into ``[text ‖ image]``, every attention output is
copied out of its head-major layout, and each adaLN modulation (``x * (1 + scale) + shift``) and
each bias + gate + residual after a row-parallel projection is two to four elementwise kernels.
The kernels below do each chain in one pass, and attention reads q, k and v in place.

Each kernel computes what the modeling computes, with its fp32 arithmetic and its bf16 rounding
points, so its output is bit-identical to the modeling's ops:

- ``qk_norm_rope``: per token and head, ``F.rms_norm``'s CUDA kernel (PyTorch's vectorized
  layer-norm kernel in its RMS mode) sums the 128 squares as 32 lanes, each adding four adjacent
  squares with fused multiply-adds, then folds the lanes in halves (lane i + lane i+16, then i+8,
  i+4, i+2, i+1); divides by 128, adds eps and takes ``rsqrt``; and writes
  ``bf16(weight * (rstd * x))``. Then the rotary ``bf16(round(n * cos) + round(rotate(n) * sin))``
  on that bf16 ``n``. The rotary products and their sum are scalar PTX with explicit rounding:
  Triton lowers plain fp32 arithmetic to packed ``f32x2`` instructions on sm_100 and later, which
  ptxas contracts into FMAs even with ``enable_fp_fusion=False``, and an FMA moves the sum off
  PyTorch's at bf16 rounding ties. The output is token-major ``(B, S, H, 128)``; a double block
  writes its text rows first, then its image rows, as the modeling concatenates them, and copies
  V into the same layout.
- ``modulate``: ``bf16(bf16(x * bf16(1 + scale)) + shift)``, the adaLN modulation.
- ``bias_gate_residual``: ``bf16(residual + bf16(gate * bf16(out + bias)))``, a row-parallel
  projection's deferred bias, its gate and the residual; with a second projection ``mlp`` (the
  single block's split ``proj_out``), ``out`` is first ``bf16(out + mlp)``.

Around the kernels, each block's projections of one input run as one GEMM (``pack_projections``:
a stream's q, k and v), whose column slices equal the separate GEMMs' outputs bit for bit, and
the row-parallel projections with their bias, gate and residual run as one Triton GEMM where
``linear.CONFIGS`` lists them (equal to cuBLAS and ``bias_gate_residual``, and faster). Two
faster choices round differently from the modeling, each as close to fp32 as what it replaces:
attention runs on cuDNN's SDPA where it is available (``_attention``), and the image streams'
tanh-GELU projections apply the GELU in cuBLASLt's epilogue, to the fp32 sum rather than to its
bf16 rounding (``_project``).

``fuse_blocks`` replaces each block's ``forward`` with ``fused_double_forward`` or
``fused_single_forward`` at load. The CUDA transformer does this for a bf16 model on a one-device
mesh; tensor, sequence and context parallelism keep the modeling's forward, and a call the fused
forward does not cover (split rotary tables, which only context parallelism passes) is handed
back to the modeling's forward. Under ``--torch-compile`` the kernels and the cuBLAS projections
are opaque custom ops in each block's graph (inductor's own fusions would round differently, and
its GEMM templates were slower in place) and inductor fuses the rest.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from difflet.backends.cuda.flux import linear as flinear
from difflet.backends.cuda.ops_impl.norm import RMSNorm
from difflet.models.flux.modeling_flux import (
    NeuronFluxAttention,
    NeuronFluxSingleTransformerBlock,
    NeuronFluxTransformerBlock,
    attention_wrapper_sharded_without_swap,
)

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = None

HAS_TRITON = triton is not None
HEAD_DIM = 128
_ROW_BLOCK = 1024
_HEAD_BLOCK = 8

if HAS_TRITON:

    @triton.jit
    def _bf16(x):
        """Round fp32 to bf16 (to nearest even) and back: a bf16 tensor's value in fp32."""
        return x.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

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
    def _fold(acc, BLOCK_H: tl.constexpr, LANES: tl.constexpr):
        """``acc[:, i] + acc[:, i + LANES // 2]`` for the lower half of the lanes."""
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [BLOCK_H, 2, LANES // 2]), (0, 2, 1)))
        return lo + hi

    @triton.jit
    def _norm_rope_heads(
        src, weight, table, dst, mask, eps, HEAD: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        """One token's ``BLOCK_H`` heads: ``src`` and ``dst`` are ``[BLOCK_H, HEAD]`` pointer
        tiles, ``table`` this token's ``(HEAD, 2)`` row of (cos, sin) pairs."""
        x = tl.load(src, mask=mask, other=0.0).to(tl.float32)
        # F.rms_norm's sum of squares, in its order (module docstring): lane i holds the four
        # adjacent values 4i..4i+3 and accumulates them with FMAs, then the lanes fold in halves.
        x02, x13 = tl.split(tl.reshape(x, [BLOCK_H, 32, 2, 2]))
        x0, x2 = tl.split(x02)
        x1, x3 = tl.split(x13)
        acc = tl.fma(x3, x3, tl.fma(x2, x2, tl.fma(x1, x1, x0 * x0)))
        acc = _fold(acc, BLOCK_H, 32)
        acc = _fold(acc, BLOCK_H, 16)
        acc = _fold(acc, BLOCK_H, 8)
        acc = _fold(acc, BLOCK_H, 4)
        lo, hi = tl.split(acc)
        # The sum over 128 is a power of two: the scaling is exact, as the kernel's division is.
        rstd = tl.rsqrt((lo + hi) * (1.0 / HEAD) + eps)
        w = tl.load(weight + tl.arange(0, HEAD)).to(tl.float32)
        n = _bf16(w[None, :] * (rstd[:, None] * x))
        # n * cos + rotate(n) * sin with rotate(n) = (-odd, even): round(-o * s) = -round(o * s).
        even, odd = tl.split(tl.reshape(n, [BLOCK_H, HEAD // 2, 2]))
        pairs = tl.reshape(tl.load(table + tl.arange(0, 2 * HEAD)).to(tl.float32), [HEAD, 2])
        cos, sin = tl.split(pairs)
        c_even, c_odd = tl.split(tl.reshape(cos, [HEAD // 2, 2]))
        s_even, s_odd = tl.split(tl.reshape(sin, [HEAD // 2, 2]))
        shape: tl.constexpr = [BLOCK_H, HEAD // 2]
        out_even = _mul_sub(
            even,
            tl.broadcast_to(c_even[None, :], shape),
            odd,
            tl.broadcast_to(s_even[None, :], shape),
        )
        out_odd = _mul_add(
            odd,
            tl.broadcast_to(c_odd[None, :], shape),
            even,
            tl.broadcast_to(s_odd[None, :], shape),
        )
        out = tl.reshape(tl.join(out_even, out_odd), [BLOCK_H, HEAD])
        tl.store(dst, out.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)

    @triton.jit
    def _qk_norm_rope_kernel(
        q_src, k_src, v_src, q_weight, k_weight, rope, q_dst, k_dst, v_dst,
        tokens, heads, src_stride_b, src_stride_s, dst_stride_b, dst_row0, rope_row0, q_eps,
        k_eps, HEAD: tl.constexpr, BLOCK_H: tl.constexpr, HAS_V: tl.constexpr,
    ):  # fmt: skip
        """Axis 0: one token of one sample; axis 1: (q, k or v) x head group."""
        row = tl.program_id(0).to(tl.int64)
        groups = tl.cdiv(heads, BLOCK_H)
        which = tl.program_id(1) // groups
        group = tl.program_id(1) % groups
        sample = row // tokens
        token = row % tokens
        head = (group * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)[:, None]
        dim = tl.arange(0, HEAD)[None, :]
        mask = (head < heads) & (dim < HEAD)
        src = sample * src_stride_b + token * src_stride_s + head * HEAD + dim
        dst = sample * dst_stride_b + (dst_row0 + token) * (heads * HEAD) + head * HEAD + dim
        table = rope + (rope_row0 + token) * (2 * HEAD)
        if which == 0:
            _norm_rope_heads(q_src + src, q_weight, table, q_dst + dst, mask, q_eps, HEAD, BLOCK_H)
        elif which == 1:
            _norm_rope_heads(k_src + src, k_weight, table, k_dst + dst, mask, k_eps, HEAD, BLOCK_H)
        elif HAS_V:
            tl.store(v_dst + dst, tl.load(v_src + src, mask=mask), mask=mask)

    @triton.jit
    def _modulate_kernel(x, shift, scale, out, rows_per_sample, n, mod_stride, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        sample = row // rows_per_sample
        v = tl.load(x + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(scale + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(shift + sample * mod_stride + cols, mask=mask, other=0.0).to(tl.float32)
        m = _bf16(v * _bf16(1.0 + s))
        tl.store(
            out + row * n + cols, (m + b).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask
        )

    @triton.jit
    def _bias_gate_residual_kernel(
        res, upd, mlp, bias, gate, out, rows_per_sample, n, gate_stride,
        HAS_MLP: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        sample = row // rows_per_sample
        r = tl.load(res + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(upd + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_MLP:
            u = _bf16(u + tl.load(mlp + row * n + cols, mask=mask, other=0.0).to(tl.float32))
        u = _bf16(u + tl.load(bias + cols, mask=mask, other=0.0).to(tl.float32))
        g = tl.load(gate + sample * gate_stride + cols, mask=mask, other=0.0).to(tl.float32)
        gu = _bf16(g * u)
        tl.store(
            out + row * n + cols, (r + gu).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask
        )


def _row_grid(rows: int, channels: int) -> tuple[int, int]:
    return (rows, triton.cdiv(channels, _ROW_BLOCK))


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
    _modulate_kernel[_row_grid(batch * tokens, channels)](
        x, shift, scale, out, tokens, channels, shift.stride(0),
        BLOCK=_ROW_BLOCK, num_warps=4, enable_fp_fusion=False,
    )  # fmt: skip
    return out


def bias_gate_residual(
    residual: torch.Tensor,
    update: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    mlp: torch.Tensor | None = None,
) -> torch.Tensor:
    """``bf16(residual + bf16(gate * bf16(update + bias)))``, with ``update`` first
    ``bf16(update + mlp)`` when ``mlp`` is given: bf16 ``(B, S, C)`` residual, update and mlp, a
    ``(C,)`` bias and a ``(B, C)`` gate."""
    batch, tokens, channels = residual.shape
    residual, update = residual.contiguous(), update.contiguous()
    out = torch.empty_like(residual)
    if out.numel() == 0:
        return out
    if gate.stride(-1) != 1:
        gate = gate.contiguous()
    has_mlp = mlp is not None
    _bias_gate_residual_kernel[_row_grid(batch * tokens, channels)](
        residual, update, mlp.contiguous() if has_mlp else update, bias.contiguous(), gate, out,
        tokens, channels, gate.stride(0), HAS_MLP=has_mlp, BLOCK=_ROW_BLOCK, num_warps=4,
        enable_fp_fusion=False,
    )  # fmt: skip
    return out


def _same_layout(tensors):
    """``tensors`` as the q/k kernel reads them: one batch and row stride for all, unit stride
    across channels. The column slices of one packed projection already are (read in place);
    anything else is copied."""
    if all(t.stride(-1) == 1 for t in tensors) and len({t.stride()[:-1] for t in tensors}) == 1:
        return tuple(tensors)
    return tuple(t.contiguous() for t in tensors)


def qk_norm_rope(streams, rope: torch.Tensor, heads: int):
    """The joint q, k and v of one attention, each token-major ``(B, S, heads, 128)`` bf16.

    ``streams`` lists, in joint order, each stream's ``(q, k, v, norm_q, norm_k)``: its three
    ``(B, S_i, heads * 128)`` projections (``v`` may be None; column slices of one packed
    projection are read in place) and its q/k RMS norms (modules with ``weight`` and ``eps``).
    ``rope`` is the ``(S, 128, 2)`` (cos, sin) table of the joint sequence. q and k are
    RMS-normalised with their stream's weights and rotated; v, when every stream has one, is
    copied into the joint layout (else None is returned for it)."""
    first = streams[0][0]
    batch = first.shape[0]
    total = sum(s[0].shape[1] for s in streams)
    has_v = all(s[2] is not None for s in streams)
    shape = (batch, total, heads, HEAD_DIM)
    q_out, k_out = (torch.empty(shape, dtype=first.dtype, device=first.device) for _ in range(2))
    v_out = torch.empty(shape, dtype=first.dtype, device=first.device) if has_v else None
    if rope.shape != (total, HEAD_DIM, 2):
        raise ValueError(f"rope {tuple(rope.shape)} does not cover {total} tokens of {HEAD_DIM}")
    if q_out.numel() == 0:
        return q_out, k_out, v_out
    rope = rope.contiguous()
    block_h = _HEAD_BLOCK if heads % _HEAD_BLOCK == 0 else triton.next_power_of_2(heads)
    groups = triton.cdiv(heads, block_h)
    row0 = 0
    for q, k, v, norm_q, norm_k in streams:
        tokens = q.shape[1]
        q, k, v = _same_layout((q, k, v) if has_v else (q, k, q))
        _qk_norm_rope_kernel[(batch * tokens, (3 if has_v else 2) * groups)](
            q, k, v, norm_q.weight, norm_k.weight, rope, q_out, k_out,
            v_out if has_v else q_out, tokens, heads, q.stride(0), q.stride(1),
            total * heads * HEAD_DIM, row0, row0, float(norm_q.eps), float(norm_k.eps),
            HEAD=HEAD_DIM, BLOCK_H=block_h, HAS_V=has_v, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
        row0 += tokens
    return q_out, k_out, v_out


def _attention(q, k, v, cudnn: bool):
    """Attention on ``(B, H, S, 128)`` views of token-major q, k and v; returns
    ``(B, S, H * 128)``. With ``cudnn`` (``_cudnn_attention_available``, decided at load),
    cuDNN's SDPA: about 8% faster than the modeling's flash attention at Flux's sequence,
    deterministic, and as far from fp32 attention, with other bits. Else the modeling's call
    (``attention_wrapper_sharded_without_swap``)."""
    batch, tokens, heads, _ = q.shape
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if cudnn:
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            out = F.scaled_dot_product_attention(q, k, v)
    else:
        out = attention_wrapper_sharded_without_swap(q, k, v)
    return out.transpose(1, 2).reshape(batch, tokens, heads * HEAD_DIM)


def _cudnn_attention_available(device: torch.device) -> bool:
    """cuDNN SDPA needs NVIDIA cuDNN 9 and sm_80+."""
    return bool(
        torch.version.hip is None
        and torch.backends.cudnn.is_available()
        and (torch.backends.cudnn.version() or 0) >= 90000
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


def _qk_norm_rope(streams, rope, heads):
    """``qk_norm_rope``, through its custom op while dynamo traces (flat lists of the streams'
    projections, norm weights and eps)."""
    if not torch.compiler.is_compiling():
        return qk_norm_rope(streams, rope, heads)
    has_v = all(s[2] is not None for s in streams)
    qkv = [t for s in streams for t in (s[:3] if has_v else s[:2])]
    weights = [n.weight for s in streams for n in s[3:]]
    eps = [float(n.eps) for s in streams for n in s[3:]]
    out = getattr(torch.ops, _LIB).qk_norm_rope(qkv, weights, eps, rope, heads)
    return out[0], out[1], (out[2] if has_v else None)


#: From this many rows a tanh-GELU projection runs with cuBLASLt's GELU-bias epilogue
#: (``_linear_gelu``): faster than the GEMM and a separate GELU at Flux's image rows (4096, 4608),
#: slower at its 512 text rows.
LT_GELU_ROWS = 2048


def _linear_gelu(x, weight, bias):
    """The tanh GELU of ``x @ weight.T + bias`` in cuBLASLt's GELU-bias epilogue: the GELU of the
    fp32 sum, where the modeling's ``F.gelu(F.linear(...))`` takes it of the bf16-rounded sum."""
    k, n = weight.shape[1], weight.shape[0]
    out = torch._addmm_activation(bias, x.reshape(-1, k), weight.t(), use_gelu=True)
    return out.view(*x.shape[:-1], n)


def _project(x, weight, bias, *, gelu: bool = False):
    """``F.linear(x, weight, bias)``, with ``gelu`` its tanh GELU: from ``LT_GELU_ROWS`` rows in
    cuBLASLt's epilogue (``_linear_gelu``), else as the modeling computes it. While dynamo
    traces, the cuBLAS calls go through the opaque ``cublas_linear``."""
    lt_gelu = gelu and x.numel() // weight.shape[1] >= LT_GELU_ROWS
    if torch.compiler.is_compiling() and (lt_gelu or not gelu):
        return getattr(torch.ops, _LIB).cublas_linear(x, weight, bias, gelu)
    if lt_gelu:
        return _linear_gelu(x, weight, bias)
    out = F.linear(x, weight, bias)
    return F.gelu(out, approximate="tanh") if gelu else out


def _gated(x, layer, residual, gate, gemms, second=None, x2=None):
    """``bias_gate_residual(residual, x @ layer.weight.T, layer.bias, gate)`` for a tp=1
    row-parallel ``layer`` (its deferred bias; the reduce is the identity on one device), with
    the second projection ``x2 @ second.weight.T`` (the single block's split ``proj_out``) as
    its ``mlp``: one Triton GEMM when ``gemms`` (``linear.configs_for``) lists it at this many
    rows, else cuBLAS and the fused elementwise kernel."""
    weight, bias = layer.weight, layer.bias
    weight2 = None if second is None else second.weight
    k, n = weight.shape[1], weight.shape[0]
    k2 = 0 if weight2 is None else weight2.shape[1]
    config = flinear.config_for(x.numel() // k, k, k2, n, gemms)
    if config is not None:
        return _op("gated_linear")(x, weight, bias, residual, gate, list(config), x2, weight2)
    mlp = None if x2 is None else F.linear(x2, weight2)
    return _op("bias_gate_residual")(residual, F.linear(x, weight), bias, gate, mlp)


def _projections(x, weight, bias, layers):
    """Each of ``layers``' projections of ``x``: the column slices of one GEMM with their packed
    ``weight`` and ``bias`` (``pack_projections``)."""
    return _project(x, weight, bias).split([layer.weight.shape[0] for layer in layers], dim=-1)


def fused_double_forward(
    block,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb=None,
    rotary_emb_text=None,
    rotary_emb_image=None,
    joint_attention_kwargs=None,
):
    """``NeuronFluxTransformerBlock.forward`` with the fused kernels (module docstring). A call
    without the joint rotary table, or with the split tables context parallelism passes, takes
    the modeling's forward."""
    if image_rotary_emb is None or rotary_emb_text is not None or rotary_emb_image is not None:
        return type(block).forward(
            block, hidden_states, encoder_hidden_states, temb, image_rotary_emb,
            rotary_emb_text, rotary_emb_image, joint_attention_kwargs,
        )  # fmt: skip
    attn = block.attn
    gemms = block._difflet_gemms
    modulate_ = _op("modulate")
    emb = block.norm1.linear(block.norm1.silu(temb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
    c_emb = block.norm1_context.linear(block.norm1_context.silu(temb))
    c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = c_emb.chunk(
        6, dim=1
    )
    img_in = modulate_(block.norm1.norm(hidden_states), shift_msa, scale_msa)
    txt_in = modulate_(block.norm1_context.norm(encoder_hidden_states), c_shift_msa, c_scale_msa)

    txt = _projections(
        txt_in, attn._difflet_added_qkv_weight, attn._difflet_added_qkv_bias,
        (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj),
    )  # fmt: skip
    img = _projections(
        img_in, attn._difflet_qkv_weight, attn._difflet_qkv_bias, (attn.to_q, attn.to_k, attn.to_v)
    )
    q, k, v = _qk_norm_rope(
        ((*txt, attn.norm_added_q, attn.norm_added_k), (*img, attn.norm_q, attn.norm_k)),
        image_rotary_emb,
        attn.heads,
    )
    out = _attention(q, k, v, block._difflet_cudnn)
    text_tokens = encoder_hidden_states.shape[1]
    hidden_states = _gated(out[:, text_tokens:], attn.to_out[0], hidden_states, gate_msa, gemms)
    hidden_states = _feed_forward(
        block.ff, modulate_(block.norm2(hidden_states), shift_mlp, scale_mlp), hidden_states,
        gate_mlp, gemms,
    )  # fmt: skip

    encoder_hidden_states = _gated(
        out[:, :text_tokens], attn.to_add_out, encoder_hidden_states, c_gate_msa, gemms
    )
    encoder_hidden_states = _feed_forward(
        block.ff_context,
        modulate_(block.norm2_context(encoder_hidden_states), c_shift_mlp, c_scale_mlp),
        encoder_hidden_states, c_gate_mlp, gemms,
    )  # fmt: skip
    return encoder_hidden_states, hidden_states


def _feed_forward(ff, x, residual, gate, gemms):
    """``residual + gate * ff(x)`` for the modeling's dense feed-forward (``net``: the tanh
    GELU's projection, a zero dropout, a row-parallel projection with a deferred bias)."""
    up = ff.net[0].proj
    return _gated(_project(x, up.weight, up.bias, gelu=True), ff.net[2], residual, gate, gemms)


def fused_single_forward(
    block,
    hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb=None,
    joint_attention_kwargs=None,
    rotary_emb_text=None,
    rotary_emb_image=None,
):
    """``NeuronFluxSingleTransformerBlock.forward`` with the fused kernels (module docstring),
    falling back to the modeling's forward as ``fused_double_forward`` does."""
    if image_rotary_emb is None or rotary_emb_text is not None or rotary_emb_image is not None:
        return type(block).forward(
            block, hidden_states, temb, image_rotary_emb, joint_attention_kwargs,
            rotary_emb_text, rotary_emb_image,
        )  # fmt: skip
    attn = block.attn
    gemms = block._difflet_gemms
    emb = block.norm.linear(block.norm.silu(temb))
    shift, scale, gate = emb.chunk(3, dim=1)
    x = _op("modulate")(block.norm.norm(hidden_states), shift, scale)
    batch, tokens, _ = x.shape
    q, k, v = _projections(
        x, attn._difflet_qkv_weight, attn._difflet_qkv_bias, (attn.to_q, attn.to_k, attn.to_v)
    )
    # The MLP input on its own: its GELU then reads a contiguous output (a column slice of a
    # GEMM packed with q/k/v takes PyTorch's strided elementwise path, slower than the GEMM
    # the packing saves).
    mlp = _project(x, block.proj_mlp.weight, block.proj_mlp.bias, gelu=True)
    q, k, _ = _qk_norm_rope(((q, k, None, attn.norm_q, attn.norm_k),), image_rotary_emb, attn.heads)
    # V straight from the projection (a column slice when packed): SDPA reads its strides.
    out = _attention(q, k, v.view(batch, tokens, attn.heads, HEAD_DIM), block._difflet_cudnn)
    return _gated(out, block.proj_out_attn, hidden_states, gate, gemms, block.proj_out_mlp, mlp)


def _one_device_linear(layer, *, bias: bool = True) -> bool:
    """A row-parallel layer whose reduce is the identity, with a bias (which the kernels add)
    when ``bias``, else without one."""
    return (
        layer.input_size_per_partition == layer.input_size
        and layer.tensor_parallel_group is None
        and (layer.bias is not None) == bias
    )


def _plain_linear(layer, dim: int) -> bool:
    """A projection of a ``dim``-wide input with a bias and the class's forward: on one device
    (which ``_one_device_linear`` on the block's row-parallel layers establishes) a column-parallel
    layer's forward is ``F.linear(x, weight, bias)``."""
    return "forward" not in vars(layer) and layer.bias is not None and layer.weight.shape[1] == dim


def _inert_dropout(module) -> bool:
    return isinstance(module, torch.nn.Dropout) and module.p == 0


def _feed_forward_fits(ff) -> bool:
    """The modeling's dense feed-forward: projection + tanh GELU, a zero dropout, a row-parallel
    projection with its bias (the fused forward skips the dropout and adds the bias)."""
    return (
        not ff.sp_enabled
        and len(ff.net) == 3
        and ff.net[0].approximate == "tanh"
        and "forward" not in vars(ff.net[0])
        and _plain_linear(ff.net[0].proj, ff.net[0].proj.weight.shape[1])
        and _inert_dropout(ff.net[1])
        and _one_device_linear(ff.net[2])
    )


def _attention_fits(attn, norms) -> bool:
    """One-device Flux attention of whole 128-wide heads with CUDA ``F.rms_norm`` q/k norms,
    running the modeling's own ``forward`` (the fused block forward does not call it)."""
    dim = attn.to_q.weight.shape[1]
    return (
        type(attn) is NeuronFluxAttention
        and "forward" not in vars(attn)
        and not attn.context_parallel_enabled
        and not attn.sp_enabled
        # Set only by the const-max experiment; the modeling reads it the same way.
        and getattr(attn, "constmax_sigma", None) is None
        and attn.padded_inner_dim == attn.out_dim == attn.heads * HEAD_DIM
        and attn.to_q.weight.shape[0] == attn.heads * HEAD_DIM
        and all(_plain_linear(p, dim) for p in (attn.to_q, attn.to_k, attn.to_v))
        and all(type(n) is RMSNorm and n.weight.numel() == HEAD_DIM for n in norms)
    )


def _fits(block) -> bool:
    """Whether the fused forward computes this block's forward, checked once at load: a bf16
    block on one device (no tensor, sequence or context parallelism, no const-max sigma), whole
    heads of 128 with ``F.rms_norm`` q/k norms, plain biased q/k/v projections, zero dropouts,
    tanh-GELU feed-forwards and the modeling's split single-block projection. A block or
    attention whose ``forward`` was already replaced (``fuse_proj_out``) keeps it."""
    if "forward" in vars(block) or any(p.dtype != torch.bfloat16 for p in block.parameters()):
        return False
    if type(block) is NeuronFluxTransformerBlock:
        attn = block.attn
        norms = (attn.norm_q, attn.norm_k, attn.norm_added_q, attn.norm_added_k)
        added = (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
        dim = attn.add_q_proj.weight.shape[1]
        return (
            not block.context_parallel_enabled
            and not block.sp_enabled
            and block.norm1.emb is None
            and block.norm1_context.emb is None
            and _attention_fits(attn, norms)
            and all(_plain_linear(p, dim) for p in added)
            and len(attn.to_out) == 2
            and _inert_dropout(attn.to_out[1])
            and _one_device_linear(attn.to_out[0])
            and _one_device_linear(attn.to_add_out)
            and _feed_forward_fits(block.ff)
            and _feed_forward_fits(block.ff_context)
        )
    if type(block) is NeuronFluxSingleTransformerBlock:
        attn = block.attn
        return (
            not block.context_parallel_enabled
            and block.proj_out_attn is not None
            and block.proj_out_mlp is not None
            and block.proj_out_attn.skip_bias_add
            and _one_device_linear(block.proj_out_attn)
            and _one_device_linear(block.proj_out_mlp, bias=False)
            and _plain_linear(block.proj_mlp, attn.to_q.weight.shape[1])
            and type(block.act_mlp) is torch.nn.GELU
            and block.act_mlp.approximate == "tanh"
            and _attention_fits(attn, (attn.norm_q, attn.norm_k))
        )
    return False


def pack_projections(module, name: str, layers) -> None:
    """Pack ``layers`` (projections of one input, ``_plain_linear``) into one weight and bias,
    kept on ``module`` as the non-persistent buffers ``_difflet_<name>_weight``/``_bias``; each
    layer's parameters become row views of them, so the weights are held once.

    The fused forwards then run the projections as one GEMM and read each as a column slice of
    its output. Each column is the dot product the layer's own GEMM computes: where cuBLAS runs
    the packed GEMM without splitting K, as it runs the separate ones (measured on an RTX PRO
    6000 at Flux's row counts), the slices equal the separate outputs bit for bit."""
    weight = torch.cat([layer.weight.detach() for layer in layers])
    bias = torch.cat([layer.bias.detach() for layer in layers])
    row = 0
    for layer in layers:
        rows = slice(row, row + layer.weight.shape[0])
        layer.weight = torch.nn.Parameter(weight[rows], requires_grad=False)
        layer.bias = torch.nn.Parameter(bias[rows], requires_grad=False)
        row = rows.stop
    module.register_buffer(f"_difflet_{name}_weight", weight, persistent=False)
    module.register_buffer(f"_difflet_{name}_bias", bias, persistent=False)


def prepare_block(block) -> None:
    """Give a block what its fused forward reads (``fuse_blocks`` does this at load): its packed
    projections (``pack_projections``: each stream's q, k and v), the Triton GEMMs measured on
    its device (``linear.configs_for``) and whether cuDNN's SDPA runs there."""
    attn = block.attn
    pack_projections(attn, "qkv", (attn.to_q, attn.to_k, attn.to_v))
    if attn.added_kv_proj_dim is not None:
        pack_projections(attn, "added_qkv", (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj))
    device = attn.to_q.weight.device
    block._difflet_gemms = flinear.configs_for(device)
    block._difflet_cudnn = device.type == "cuda" and _cudnn_attention_available(device)


def fuse_blocks(transformer) -> int:
    """Give every block of a loaded bf16 Flux DiT that ``_fits`` the fused forward
    (``prepare_block`` first); other blocks keep theirs. Returns the number of blocks changed (0
    without Triton, or when the DiT runs context, sequence or CFG parallelism)."""
    if not HAS_TRITON or (
        transformer.context_parallel_enabled
        or transformer.sp_enabled
        or transformer.cfg_parallel_enabled
    ):
        return 0
    count = 0
    for block in transformer.transformer_blocks:
        if _fits(block):
            prepare_block(block)
            block.forward = types.MethodType(fused_double_forward, block)
            count += 1
    for block in transformer.single_transformer_blocks:
        if _fits(block):
            prepare_block(block)
            block.forward = types.MethodType(fused_single_forward, block)
            count += 1
    return count


# --- the kernels as custom ops, for --torch-compile ------------------------------------------


def _qk_norm_rope_flat(qkv, weights, eps, rope, heads):
    """``qk_norm_rope`` on flat lists (the custom op's signature): ``qkv`` holds each stream's
    q, k and v in joint order (or only q and k, for one stream without v), ``weights`` and
    ``eps`` each stream's q and k norms'. Returns q, k and v (None without v)."""
    per = 3 if len(qkv) == 3 * (len(weights) // 2) else 2
    streams = []
    for i in range(len(weights) // 2):
        q, k = qkv[per * i], qkv[per * i + 1]
        v = qkv[per * i + 2] if per == 3 else None
        streams.append(
            (q, k, v, _Norm(weights[2 * i], eps[2 * i]), _Norm(weights[2 * i + 1], eps[2 * i + 1]))
        )
    return qk_norm_rope(tuple(streams), rope, heads)


class _Norm:
    """A q/k norm's ``weight`` and ``eps``, as ``qk_norm_rope`` reads them."""

    __slots__ = ("weight", "eps")

    def __init__(self, weight, eps):
        self.weight, self.eps = weight, eps


def _gated_linear_flat(x, weight, bias, residual, gate, config, x2, weight2):
    return flinear.gated_linear(x, weight, bias, residual, gate, tuple(config), x2, weight2)


#: Each op's eager function, by its global name here (looked up per call, so tests can swap it).
_EAGER = {
    "modulate": "modulate",
    "bias_gate_residual": "bias_gate_residual",
    "gated_linear": "_gated_linear_flat",
}
_LIB = "difflet_flux"


def _op(name: str):
    """The kernel wrapper ``name``: the function itself in eager mode, its opaque custom op
    (``_register_compile_ops``) while dynamo traces, so inductor runs the kernel as it is."""
    if torch.compiler.is_compiling():
        return getattr(getattr(torch.ops, _LIB), name)
    return globals()[_EAGER[name]]


def _register_compile_ops() -> None:
    """Register each kernel wrapper as a ``difflet_flux`` custom op with the shape of its output
    (a fake), so a compiled block traces through the fused forwards and inductor calls the
    kernels as opaque ops (its own fusions would round differently)."""
    lib = _LIB + "::"

    @torch.library.custom_op(lib + "modulate", mutates_args=())
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return modulate(x, shift, scale)

    @_modulate.register_fake
    def _(x, shift, scale):
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "bias_gate_residual", mutates_args=())
    def _residual(
        residual: torch.Tensor,
        update: torch.Tensor,
        bias: torch.Tensor,
        gate: torch.Tensor,
        mlp: torch.Tensor | None,
    ) -> torch.Tensor:
        return bias_gate_residual(residual, update, bias, gate, mlp)

    @_residual.register_fake
    def _(residual, update, bias, gate, mlp):
        return torch.empty_like(residual, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "qk_norm_rope", mutates_args=())
    def _qk(
        qkv: list[torch.Tensor],
        weights: list[torch.Tensor],
        eps: list[float],
        rope: torch.Tensor,
        heads: int,
    ) -> list[torch.Tensor]:
        return [t for t in _qk_norm_rope_flat(qkv, weights, eps, rope, heads) if t is not None]

    @_qk.register_fake
    def _(qkv, weights, eps, rope, heads):
        streams = len(weights) // 2
        per = 3 if len(qkv) == 3 * streams else 2
        batch = qkv[0].shape[0]
        total = sum(qkv[per * i].shape[1] for i in range(streams))
        shape = (batch, total, heads, HEAD_DIM)
        return [qkv[0].new_empty(shape) for _ in range(per)]

    @torch.library.custom_op(lib + "gated_linear", mutates_args=())
    def _gated_linear(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        residual: torch.Tensor,
        gate: torch.Tensor,
        config: list[int],
        x2: torch.Tensor | None,
        weight2: torch.Tensor | None,
    ) -> torch.Tensor:
        return _gated_linear_flat(x, weight, bias, residual, gate, config, x2, weight2)

    @_gated_linear.register_fake
    def _(x, weight, bias, residual, gate, config, x2, weight2):
        return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _register_cublas_linear() -> None:
    @torch.library.custom_op(_LIB + "::cublas_linear", mutates_args=())
    def _cublas_linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gelu: bool
    ) -> torch.Tensor:
        """``x @ weight.T + bias`` on cuBLAS, with ``gelu`` its tanh GELU (``_linear_gelu``)."""
        return _linear_gelu(x, weight, bias) if gelu else F.linear(x, weight, bias)

    @_cublas_linear.register_fake
    def _(x, weight, bias, gelu):
        return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _compile_ops_registered() -> bool:
    try:
        getattr(torch.ops, _LIB).modulate  # noqa: B018 - raises when not registered
    except (AttributeError, RuntimeError):
        return False
    return True


if HAS_TRITON and not _compile_ops_registered():  # a reload keeps the first import's ops
    _register_compile_ops()
    _register_cublas_linear()


__all__ = [
    "bias_gate_residual",
    "fuse_blocks",
    "fused_double_forward",
    "fused_single_forward",
    "modulate",
    "pack_projections",
    "prepare_block",
    "qk_norm_rope",
]
