"""Fused dual-stream blocks for HunyuanVideo 1.5 on the CUDA backend.

A HunyuanVideo 1.5 block at 480x848x121 carries 49,290 video tokens of width 2048. Around its
GEMMs and its attention, Diffusers' block runs about a dozen memory-bound passes over that
stream: each adaLN modulation is a LayerNorm, a multiply and an add; each gated residual a
multiply and an add; the FFN's tanh GELU reads and writes its 8192-wide activation; and the
joint attention copies V next to the normalised Q and K. ``fused_block_forward`` runs the same
block with these passes fused:

- ``ln_modulate``: ``LayerNorm(x) * (1 + scale) + shift`` in one pass.
- ``residual_ln_modulate``: ``x + a * gate``, and that sum's ``ln_modulate``, in one pass.
- ``residual``: ``x + gate * f``.
- ``joint_attention``: both streams' Q/K/V projections write one ``[video | context]`` buffer
  (two cuBLAS GEMMs into its row blocks), one Triton kernel normalises and rotates Q and K in
  place (``qk_norm_rope``'s arithmetic), and cuDNN SDPA reads Q, K and V as views of it.
- ``linear_gelu``: the FFN's first projection with bias and tanh GELU in cuBLASLt's epilogue
  (``torch._addmm_activation``), so the pre-activation never goes to memory.

The kernels round to BF16 where Diffusers' chain rounds: ``bf16(x + bf16(a * gate))`` and
``bf16(bf16(n * bf16(1 + scale)) + shift)`` with ``n`` the LayerNorm output rounded to BF16, so
the residual adds and the modulation are the modeling's. The LayerNorm statistics are summed in
FP32 in another order than PyTorch's Welford kernel, and the GELU epilogue applies the
activation to the FP32 accumulator instead of its BF16 rounding, so a block's output is close
to the modeling's but not bit-identical; the model's accuracy gate covers it. Q, K and V are
bit-identical to ``qk_norm_rope``'s.

Every fused step is a ``torch.library`` custom op: opaque to the compiler, so compiled blocks
run the same kernels with one graph for every prompt length (the context length is marked
dynamic, ``modeling.py``). Each op has a PyTorch reference for other devices, which is
Diffusers' chain for the elementwise steps.

``fuse_blocks`` installs the forward on every block of a BF16 model on one device
(CFG-parallel runs one branch per GPU and is unaffected). Under context parallelism the blocks
keep their attention module, which exchanges tokens across the group, and fuse the per-token
steps around it, which work row by row and so give each rank's rows as on one device. Tensor
and sequence parallelism keep the modeling's forward. A call the fused forward does not cover
(a padded batch with prefix lengths) goes to the modeling's forward.
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import _rms_rotate_heads

    @triton.jit
    def _bf16(x):
        """Round FP32 to BF16 (nearest-even) and back, on the bits: the compiler folds a
        ``.to(tl.bfloat16).to(tl.float32)`` pair inside these kernels into nothing."""
        u = x.to(tl.uint32, bitcast=True)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
        return u.to(tl.float32, bitcast=True)

    @triton.jit
    def _ln_modulate_rows(x, shift, scale, eps, C: tl.constexpr):
        """``[ROWS, C]`` FP32 rows: ``bf16(bf16(n * bf16(1 + scale)) + shift)`` before the
        final rounding, ``n = bf16((x - mean) * rsqrt(var + eps))`` (biased variance)."""
        mean = tl.sum(x, axis=1) * (1.0 / C)
        d = x - mean[:, None]
        var = tl.sum(d * d, axis=1) * (1.0 / C)
        n = _bf16(d * tl.rsqrt(var + eps)[:, None])
        n = _bf16(n * _bf16(1.0 + scale)[None, :])
        return n + shift[None, :]

    @triton.jit
    def _ln_modulate_kernel(
        x_ptr, shift_ptr, scale_ptr, out_ptr, rows, eps, C: tl.constexpr, ROWS: tl.constexpr
    ):
        row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
        col = tl.arange(0, C)[None, :]
        mask = row < rows
        offs = row * C + col
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_ptr + tl.arange(0, C)).to(tl.float32)
        scale = tl.load(scale_ptr + tl.arange(0, C)).to(tl.float32)
        y = _ln_modulate_rows(x, shift, scale, eps, C)
        tl.store(out_ptr + offs, y.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)

    @triton.jit
    def _residual_ln_modulate_kernel(
        x_ptr,
        a_ptr,
        gate_ptr,
        shift_ptr,
        scale_ptr,
        sum_ptr,
        out_ptr,
        rows,
        eps,
        C: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
        col = tl.arange(0, C)[None, :]
        mask = row < rows
        offs = row * C + col
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + tl.arange(0, C)).to(tl.float32)
        total = _bf16(x + _bf16(a * gate[None, :]))
        tl.store(sum_ptr + offs, total.to(tl.bfloat16), mask=mask)
        shift = tl.load(shift_ptr + tl.arange(0, C)).to(tl.float32)
        scale = tl.load(scale_ptr + tl.arange(0, C)).to(tl.float32)
        y = _ln_modulate_rows(total, shift, scale, eps, C)
        tl.store(out_ptr + offs, y.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)

    @triton.jit
    def _residual_kernel(x_ptr, f_ptr, gate_ptr, out_ptr, n, C: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + offs % C, mask=mask, other=0.0).to(tl.float32)
        y = x + _bf16(gate * f)
        tl.store(out_ptr + offs, y.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)

    @triton.jit
    def _qk_norm_rope_in_place_kernel(
        buf,
        wq0,
        wk0,
        wq1,
        wk1,
        table,
        s0,
        s1,
        heads,
        stride_b,
        stride_s,
        eps,
        INNER: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Axis 0: joint row over all samples; axis 1: 0 = Q, 1 = K. Each program reads its
        row's heads, then writes them back normalised and rotated (V is left as it is)."""
        row = tl.program_id(0).to(tl.int64)
        tensor = tl.program_id(1)
        sample = row // (s0 + s1)
        token = row % (s0 + s1)
        head = tl.arange(0, BLOCK_H).to(tl.int64)[:, None]
        dim = tl.arange(0, HEAD_DIM)[None, :]
        mask = (head < heads) & (dim < HEAD_DIM)
        ptr = buf + sample * stride_b + token * stride_s + tensor * INNER + head * HEAD_DIM + dim
        table_row = table + row * HEAD_DIM
        if token < s0:
            if tensor == 0:
                _rms_rotate_heads(ptr, wq0, table_row, ptr, mask, eps, HEAD_DIM, BLOCK_H)
            else:
                _rms_rotate_heads(ptr, wk0, table_row, ptr, mask, eps, HEAD_DIM, BLOCK_H)
        else:
            if tensor == 0:
                _rms_rotate_heads(ptr, wq1, table_row, ptr, mask, eps, HEAD_DIM, BLOCK_H)
            else:
                _rms_rotate_heads(ptr, wk1, table_row, ptr, mask, eps, HEAD_DIM, BLOCK_H)


_ROWS = 4
_RESIDUAL_BLOCK = 4096


def _triton_ready(*tensors: torch.Tensor) -> bool:
    return HAS_TRITON and all(t.is_cuda and t.dtype == torch.bfloat16 for t in tensors)


def _vector(modulation: torch.Tensor) -> torch.Tensor:
    """One sample's ``[1, C]`` modulation chunk as a contiguous ``[C]`` vector."""
    return modulation.reshape(-1).contiguous()


def _rows_kernel_fits(x: torch.Tensor, *mods: torch.Tensor) -> bool:
    width = x.shape[-1]
    return (
        _triton_ready(x, *mods)
        and x.is_contiguous()
        and x.shape[0] == 1
        and all(m.shape == (1, width) for m in mods)
        and width & (width - 1) == 0
    )


def _layer_norm_modulate(x, shift, scale, eps):
    """Diffusers' adaLN chain in ``x.dtype``: ``LayerNorm(x) * (1 + scale) + shift``."""
    return F.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale[:, None]) + shift[:, None]


@torch.library.custom_op("difflet_hv15::ln_modulate", mutates_args=())
def ln_modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    """``LayerNorm(x) * (1 + scale) + shift`` for ``x`` ``[B, S, C]`` and ``[B, C]`` modulation."""
    if not _rows_kernel_fits(x, shift, scale):
        return _layer_norm_modulate(x, shift, scale, eps)
    rows, width = x.numel() // x.shape[-1], x.shape[-1]
    out = torch.empty_like(x)
    if rows:
        with torch.cuda.device(x.device):
            _ln_modulate_kernel[(triton.cdiv(rows, _ROWS),)](
                x, _vector(shift), _vector(scale), out, rows, float(eps),
                C=width, ROWS=_ROWS, num_warps=8,
            )  # fmt: skip
    return out


@ln_modulate.register_fake
def _(x, shift, scale, eps):
    return torch.empty_like(x)


@torch.library.custom_op("difflet_hv15::residual_ln_modulate", mutates_args=())
def residual_ln_modulate(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``total = x + a * gate`` and ``LayerNorm(total) * (1 + scale) + shift``."""
    if not (_rows_kernel_fits(x, gate, shift, scale) and _triton_ready(a) and a.is_contiguous()):
        total = x + a * gate[:, None]
        return total, _layer_norm_modulate(total, shift, scale, eps)
    rows, width = x.numel() // x.shape[-1], x.shape[-1]
    total, out = torch.empty_like(x), torch.empty_like(x)
    if rows:
        with torch.cuda.device(x.device):
            _residual_ln_modulate_kernel[(triton.cdiv(rows, _ROWS),)](
                x, a, _vector(gate), _vector(shift), _vector(scale), total, out, rows,
                float(eps), C=width, ROWS=_ROWS, num_warps=8,
            )  # fmt: skip
    return total, out


@residual_ln_modulate.register_fake
def _(x, a, gate, shift, scale, eps):
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("difflet_hv15::residual", mutates_args=())
def residual(x: torch.Tensor, f: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x + gate * f`` for ``x``, ``f`` ``[B, S, C]`` and ``gate`` ``[B, C]``."""
    if not (_rows_kernel_fits(x, gate) and _triton_ready(f) and f.is_contiguous()):
        return x + gate[:, None] * f
    out = torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            _residual_kernel[(triton.cdiv(x.numel(), _RESIDUAL_BLOCK),)](
                x, f, _vector(gate), out, x.numel(), C=x.shape[-1], BLOCK=_RESIDUAL_BLOCK,
                num_warps=8,
            )  # fmt: skip
    return out


@residual.register_fake
def _(x, f, gate):
    return torch.empty_like(x)


@torch.library.custom_op("difflet_hv15::linear_gelu", mutates_args=())
def linear_gelu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``gelu_tanh(x @ weight.T + bias)``; on CUDA the GELU is cuBLASLt's epilogue on the FP32
    accumulator (PyTorch falls back to the GEMM and a separate tanh GELU where cuBLASLt cannot
    take the call)."""
    if not (x.is_cuda and x.is_contiguous()):
        return F.gelu(F.linear(x, weight, bias), approximate="tanh")
    flat = torch._addmm_activation(bias, x.reshape(-1, x.shape[-1]), weight.t(), use_gelu=True)
    return flat.view(*x.shape[:-1], weight.shape[0])


@linear_gelu.register_fake
def _(x, weight, bias):
    return x.new_empty(*x.shape[:-1], weight.shape[0])


def _rms_norm_rope_reference(x, weight, cos, sin, eps):
    """RMSNorm over the head dim in FP32, rounded to ``x.dtype``, then the interleaved-pair
    rotation by the table's ``cos``/``sin`` (one value per pair), rounded to ``x.dtype``."""
    xf = x.float()
    n = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)
    a, b = n.float()[..., 0::2], n.float()[..., 1::2]
    rotated = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)
    return rotated.to(x.dtype)


def _joint_qkv_reference(x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, wq, wk, wcq, wck, table, heads, eps):
    n = x.shape[1]
    qkv = torch.cat((F.linear(x, w_qkv, b_qkv), F.linear(c, w_cqkv, b_cqkv)), dim=1)
    q, k, v = (t.unflatten(-1, (heads, -1)) for t in qkv.chunk(3, dim=-1))
    half = table.shape[-1] // 2
    cos = table[None, :, None, :half].float()
    sin = table[None, :, None, half:].float()
    q = torch.cat(
        (
            _rms_norm_rope_reference(q[:, :n], wq, cos[:, :n], sin[:, :n], eps),
            _rms_norm_rope_reference(q[:, n:], wcq, cos[:, n:], sin[:, n:], eps),
        ),
        dim=1,
    )
    k = torch.cat(
        (
            _rms_norm_rope_reference(k[:, :n], wk, cos[:, :n], sin[:, :n], eps),
            _rms_norm_rope_reference(k[:, n:], wck, cos[:, n:], sin[:, n:], eps),
        ),
        dim=1,
    )
    return q, k, v


def _joint_qkv_cuda(x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, wq, wk, wcq, wck, table, heads, eps):
    """Q, K, V as ``[1, S, H, D]`` views of one ``[1, S, 3 * inner]`` buffer: the two streams'
    projections write its row blocks, then Q and K are normalised and rotated in place."""
    n, t = x.shape[1], c.shape[1]
    inner = w_qkv.shape[0] // 3
    buf = x.new_empty(1, n + t, 3 * inner)
    flat = buf.view(n + t, 3 * inner)
    torch.addmm(b_qkv, x.reshape(n, -1), w_qkv.t(), out=flat[:n])
    if t:
        torch.addmm(b_cqkv, c.reshape(t, -1), w_cqkv.t(), out=flat[n:])
    head_dim = inner // heads
    weights = [w.contiguous() for w in (wq, wk, wcq, wck)]
    with torch.cuda.device(x.device):
        _qk_norm_rope_in_place_kernel[(n + t, 2)](
            buf, *weights, table.contiguous(), n, t, heads, buf.stride(0), buf.stride(1),
            float(eps), INNER=inner, HEAD_DIM=head_dim, BLOCK_H=triton.next_power_of_2(heads),
            num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return tuple(part.unflatten(-1, (heads, head_dim)) for part in buf.split(inner, dim=-1))


def _joint_attention_fits(x, c, table, heads, w_qkv) -> bool:
    inner = w_qkv.shape[0] // 3
    return (
        _triton_ready(x, c, table, w_qkv)
        and x.shape[0] == c.shape[0] == 1
        and inner % heads == 0
        and inner // heads == 128
        and table.shape == (x.shape[1] + c.shape[1], 128)
    )


@torch.library.custom_op("difflet_hv15::joint_attention", mutates_args=())
def joint_attention(
    x: torch.Tensor,
    c: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor,
    w_cqkv: torch.Tensor,
    b_cqkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wcq: torch.Tensor,
    wck: torch.Tensor,
    table: torch.Tensor,
    heads: int,
    eps: float,
) -> torch.Tensor:
    """One sample's joint attention, ``[1, N + T, inner]``, from its modulated video ``x``
    ``[1, N, C]`` and context ``c`` ``[1, T, C]`` (every context token valid): packed Q/K/V
    projections per stream (``w_qkv``/``b_qkv`` video, ``w_cqkv``/``b_cqkv`` context), Q/K
    RMSNorm with the four norm weights, RoPE by the ``pack_rope_table`` rows (identity rows for
    the context) and SDPA over the joint sequence."""
    args = (x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, wq, wk, wcq, wck, table, heads, eps)
    if _joint_attention_fits(x, c, table, heads, w_qkv):
        q, k, v = _joint_qkv_cuda(*args)
        backends = [SDPBackend.CUDNN_ATTENTION]
    else:
        q, k, v = _joint_qkv_reference(*args)
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    scale = 1.0 / math.sqrt(q.shape[-1])
    with sdpa_kernel(backends):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        )
    return out.transpose(1, 2).flatten(2).contiguous()


@joint_attention.register_fake
def _(x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, wq, wk, wcq, wck, table, heads, eps):
    return x.new_empty(1, x.shape[1] + c.shape[1], w_qkv.shape[0] // 3)


def fused_block_forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    freqs_cis: tuple | None = None,
    *args,
    **kwargs,
):
    """``HunyuanVideo15TransformerBlock.forward`` with the fused steps (module docstring) for
    one sample whose context is all valid tokens (``attention_mask`` None and the packed RoPE
    table in ``freqs_cis``, as the model's joint attention path passes them). Any other call
    runs the modeling's forward."""
    attn = self.attn
    if (
        attention_mask is not None
        or freqs_cis is None
        or len(freqs_cis) != 3
        or hidden_states.shape[0] != 1
        or not hasattr(attn, "_packed_qkv_weight")
    ):
        return type(self).forward(
            self, hidden_states, encoder_hidden_states, temb, attention_mask, freqs_cis
        )
    emb = self.norm1.linear(self.norm1.silu(temb))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=1)
    emb = self.norm1_context.linear(self.norm1_context.silu(temb))
    c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = emb.chunk(6, dim=1)
    eps = self.norm1.norm.eps
    x = ln_modulate(hidden_states, shift_msa, scale_msa, eps)
    c = ln_modulate(encoder_hidden_states, c_shift_msa, c_scale_msa, self.norm1_context.norm.eps)
    if self._fused_joint_attention:
        joint = joint_attention(
            x,
            c,
            attn._packed_qkv_weight,
            attn._packed_qkv_bias,
            attn._packed_added_qkv_weight,
            attn._packed_added_qkv_bias,
            attn.norm_q.weight,
            attn.norm_k.weight,
            attn.norm_added_q.weight,
            attn.norm_added_k.weight,
            freqs_cis[2],
            attn.heads,
            attn.norm_q.eps,
        )
        video = hidden_states.shape[1]
        a = attn.to_out[0](joint[:, :video])
        ca = attn.to_add_out(joint[:, video:])
    else:
        # Context parallelism: the block's attention processor exchanges the video tokens
        # over the CP group (``modeling.py``); the per-token steps around it stay fused.
        a, ca = attn(
            hidden_states=x,
            encoder_hidden_states=c,
            attention_mask=None,
            image_rotary_emb=freqs_cis,
        )
    hidden_states, x = residual_ln_modulate(
        hidden_states, a, gate_msa, shift_mlp, scale_mlp, self.norm2.eps
    )
    encoder_hidden_states, c = residual_ln_modulate(
        encoder_hidden_states, ca, c_gate_msa, c_shift_mlp, c_scale_mlp, self.norm2_context.eps
    )
    hidden_states = residual(hidden_states, _feed_forward(self.ff, x), gate_mlp)
    encoder_hidden_states = residual(
        encoder_hidden_states, _feed_forward(self.ff_context, c), c_gate_mlp
    )
    return hidden_states, encoder_hidden_states


def _feed_forward(ff, x):
    """Diffusers' ``FeedForward`` with ``gelu-approximate``: projection with GELU, then the
    output projection (dropout is the identity in eval)."""
    proj = ff.net[0].proj
    return ff.net[2](linear_gelu(x, proj.weight, proj.bias))


def fuse_blocks(model, joint_attention: bool = True) -> int:
    """Install ``fused_block_forward`` on every dual-stream block of ``model`` (packed
    projections required); return how many blocks were fused. ``joint_attention=False`` keeps
    each block's attention module (context parallelism) and fuses the steps around it."""
    count = 0
    for block in model.transformer_blocks:
        if hasattr(block.attn, "_packed_qkv_weight"):
            block._fused_joint_attention = joint_attention
            block.forward = types.MethodType(fused_block_forward, block)
            count += 1
    return count


__all__ = [
    "fuse_blocks",
    "fused_block_forward",
    "joint_attention",
    "linear_gelu",
    "ln_modulate",
    "residual",
    "residual_ln_modulate",
]
