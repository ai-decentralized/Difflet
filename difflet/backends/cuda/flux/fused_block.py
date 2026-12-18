"""Fused eager CUDA kernels for Flux's double- and single-stream blocks (Triton).

In eager mode each Flux block runs its q/k RMS norms and rotary embedding as chains of separate
kernels over every token and head: a copy of the head-major view before each ``F.rms_norm``, then
the real rotary as a negation, a stack, two casts to fp32, two products, a sum and a cast back. A
double block also concatenates q, k and v into ``[text ‖ image]``, every attention output is
copied out of its head-major layout, and each adaLN modulation (``x * (1 + scale) + shift``) and
each bias + gate + residual after a row-parallel projection is two to four elementwise kernels.
The kernels below do each chain in one pass, and attention reads q, k and v in place.

Each kernel computes what the modeling computes, with its fp32 arithmetic and its bf16 rounding
points, so a block's outputs are bit-identical to the modeling's:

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

``fuse_blocks`` replaces each block's ``forward`` with ``fused_double_forward`` or
``fused_single_forward`` at load. The CUDA transformer does this for a bf16 model in eager mode on
a one-device mesh: under ``--torch-compile`` inductor fuses the chains itself, and tensor,
sequence and context parallelism keep the modeling's forward. A call the fused forward does not
cover (split rotary tables, which only context parallelism passes) is handed back to the
modeling's forward.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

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


def qk_norm_rope(streams, rope: torch.Tensor, heads: int):
    """The joint q, k and v of one attention, each token-major ``(B, S, heads, 128)`` bf16.

    ``streams`` lists, in joint order, each stream's ``(q, k, v, norm_q, norm_k)``: its three
    ``(B, S_i, heads * 128)`` projections (``v`` may be None) and its q/k RMS norms (modules with
    ``weight`` and ``eps``). ``rope`` is the ``(S, 128, 2)`` (cos, sin) table of the joint
    sequence. q and k are RMS-normalised with their stream's weights and rotated; v, when every
    stream has one, is copied into the joint layout (else None is returned for it)."""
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
        q, k = q.contiguous(), k.contiguous()
        v = v.contiguous() if has_v else q
        _qk_norm_rope_kernel[(batch * tokens, (3 if has_v else 2) * groups)](
            q, k, v, norm_q.weight, norm_k.weight, rope, q_out, k_out,
            v_out if has_v else q_out, tokens, heads, q.stride(0), q.stride(1),
            total * heads * HEAD_DIM, row0, row0, float(norm_q.eps), float(norm_k.eps),
            HEAD=HEAD_DIM, BLOCK_H=block_h, HAS_V=has_v, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
        row0 += tokens
    return q_out, k_out, v_out


def _attention(q, k, v):
    """The modeling's attention call (``attention_wrapper_sharded_without_swap``) on
    ``(B, H, S, 128)`` views of token-major q, k and v; returns ``(B, S, H * 128)``."""
    batch, tokens, heads, _ = q.shape
    out = attention_wrapper_sharded_without_swap(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return out.transpose(1, 2).reshape(batch, tokens, heads * HEAD_DIM)


def _row_parallel(layer, x):
    """A tp=1 ``RowParallelLinear`` without its bias: the gemm the layer runs before its
    deferred bias add (the reduce is the identity on one device)."""
    return F.linear(x, layer.weight)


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
    emb = block.norm1.linear(block.norm1.silu(temb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
    c_emb = block.norm1_context.linear(block.norm1_context.silu(temb))
    c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = c_emb.chunk(
        6, dim=1
    )
    img_in = modulate(block.norm1.norm(hidden_states), shift_msa, scale_msa)
    txt_in = modulate(block.norm1_context.norm(encoder_hidden_states), c_shift_msa, c_scale_msa)

    streams = (
        (
            attn.add_q_proj(txt_in), attn.add_k_proj(txt_in), attn.add_v_proj(txt_in),
            attn.norm_added_q, attn.norm_added_k,
        ),
        (attn.to_q(img_in), attn.to_k(img_in), attn.to_v(img_in), attn.norm_q, attn.norm_k),
    )  # fmt: skip
    out = _attention(*qk_norm_rope(streams, image_rotary_emb, attn.heads))
    text_tokens = encoder_hidden_states.shape[1]
    img_attn = _row_parallel(attn.to_out[0], out[:, text_tokens:])
    txt_attn = _row_parallel(attn.to_add_out, out[:, :text_tokens])

    hidden_states = bias_gate_residual(hidden_states, img_attn, attn.to_out[0].bias, gate_msa)
    ff = block.ff.net
    img_ff = ff[0](modulate(block.norm2(hidden_states), shift_mlp, scale_mlp))
    hidden_states = bias_gate_residual(
        hidden_states, _row_parallel(ff[2], img_ff), ff[2].bias, gate_mlp
    )

    encoder_hidden_states = bias_gate_residual(
        encoder_hidden_states, txt_attn, attn.to_add_out.bias, c_gate_msa
    )
    cff = block.ff_context.net
    txt_ff = cff[0](modulate(block.norm2_context(encoder_hidden_states), c_shift_mlp, c_scale_mlp))
    encoder_hidden_states = bias_gate_residual(
        encoder_hidden_states, _row_parallel(cff[2], txt_ff), cff[2].bias, c_gate_mlp
    )
    return encoder_hidden_states, hidden_states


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
    emb = block.norm.linear(block.norm.silu(temb))
    shift, scale, gate = emb.chunk(3, dim=1)
    x = modulate(block.norm.norm(hidden_states), shift, scale)
    mlp = block.act_mlp(block.proj_mlp(x))
    batch, tokens, _ = x.shape
    q, k, _ = qk_norm_rope(
        ((attn.to_q(x), attn.to_k(x), None, attn.norm_q, attn.norm_k),),
        image_rotary_emb,
        attn.heads,
    )
    v = attn.to_v(x).view(batch, tokens, attn.heads, HEAD_DIM)
    out = _attention(q, k, v)
    return bias_gate_residual(
        hidden_states,
        _row_parallel(block.proj_out_attn, out),
        block.proj_out_attn.bias,
        gate,
        mlp=_row_parallel(block.proj_out_mlp, mlp),
    )


def _one_device_linear(layer, *, bias: bool = True) -> bool:
    """A row-parallel layer whose reduce is the identity, with a bias (which the kernels add)
    when ``bias``, else without one."""
    return (
        layer.input_size_per_partition == layer.input_size
        and layer.tensor_parallel_group is None
        and (layer.bias is not None) == bias
    )


def _inert_dropout(module) -> bool:
    return isinstance(module, torch.nn.Dropout) and module.p == 0


def _feed_forward_fits(ff) -> bool:
    """The modeling's dense feed-forward: projection + GELU, a zero dropout, a row-parallel
    projection with its bias (the fused forward skips the dropout and adds the bias)."""
    return (
        not ff.sp_enabled
        and len(ff.net) == 3
        and _inert_dropout(ff.net[1])
        and _one_device_linear(ff.net[2])
    )


def _attention_fits(attn, norms) -> bool:
    """One-device Flux attention of whole 128-wide heads with CUDA ``F.rms_norm`` q/k norms,
    running the modeling's own ``forward`` (the fused block forward does not call it)."""
    return (
        type(attn) is NeuronFluxAttention
        and "forward" not in vars(attn)
        and not attn.context_parallel_enabled
        and not attn.sp_enabled
        # Set only by the const-max experiment; the modeling reads it the same way.
        and getattr(attn, "constmax_sigma", None) is None
        and attn.padded_inner_dim == attn.out_dim == attn.heads * HEAD_DIM
        and attn.to_q.weight.shape[0] == attn.heads * HEAD_DIM
        and all(type(n) is RMSNorm and n.weight.numel() == HEAD_DIM for n in norms)
    )


def _fits(block) -> bool:
    """Whether the fused forward computes this block's forward, checked once at load: a bf16
    block on one device (no tensor, sequence or context parallelism, no const-max sigma), whole
    heads of 128 with ``F.rms_norm`` q/k norms, zero dropouts, and the modeling's split
    single-block projection. A block or attention whose ``forward`` was already replaced
    (``fuse_proj_out``) keeps it."""
    if "forward" in vars(block) or any(p.dtype != torch.bfloat16 for p in block.parameters()):
        return False
    if type(block) is NeuronFluxTransformerBlock:
        attn = block.attn
        norms = (attn.norm_q, attn.norm_k, attn.norm_added_q, attn.norm_added_k)
        return (
            not block.context_parallel_enabled
            and not block.sp_enabled
            and block.norm1.emb is None
            and block.norm1_context.emb is None
            and _attention_fits(attn, norms)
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
            and _attention_fits(attn, (attn.norm_q, attn.norm_k))
        )
    return False


def fuse_blocks(transformer) -> int:
    """Give every block of a loaded bf16 Flux DiT that ``_fits`` the fused forward; other blocks
    keep theirs. Returns the number of blocks changed (0 without Triton, or when the DiT runs
    context, sequence or CFG parallelism)."""
    if not HAS_TRITON or (
        transformer.context_parallel_enabled
        or transformer.sp_enabled
        or transformer.cfg_parallel_enabled
    ):
        return 0
    count = 0
    for block in transformer.transformer_blocks:
        if _fits(block):
            block.forward = types.MethodType(fused_double_forward, block)
            count += 1
    for block in transformer.single_transformer_blocks:
        if _fits(block):
            block.forward = types.MethodType(fused_single_forward, block)
            count += 1
    return count


__all__ = [
    "bias_gate_residual",
    "fuse_blocks",
    "fused_double_forward",
    "fused_single_forward",
    "modulate",
    "qk_norm_rope",
]
