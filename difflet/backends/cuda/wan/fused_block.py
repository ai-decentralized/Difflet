"""Fused eager CUDA kernels for Wan's per-token elementwise work (Triton).

In eager mode each Wan block runs its adaLN modulation, gated residuals and LayerNorms as
chains of fp32 elementwise kernels over the whole ``(tokens, dim)`` sequence (an fp32 copy,
the norm, a multiply, an add and a cast back to bf16 each), and rotates q and k as stride-2
slices of fp32 products. At 480x832x9 on one A100 those chains took about 200 of a DiT
forward's 761 ms. Each kernel below does one chain in a single pass, with the modeling's
fp32 arithmetic and its bf16 rounding points. The LayerNorm and RMS statistics reduce in a
different order, so results agree with the modeling within bf16 rounding, not bit for bit.

``fuse_blocks`` replaces each block's ``forward`` with ``fused_block_forward`` at load. The
CUDA transformer does this for a bf16 model in eager mode only: the kernels round where bf16
does, and under ``--torch-compile`` inductor fuses the same chains itself. The fused forward
is written for the layouts the CUDA backend runs: tensor parallelism (each rank's heads and
FFN columns, the q/k RMS over every head's channels through a sum over the TP group) with or
without Megatron sequence parallelism, context parallelism in the modes the backend
implements (``ulysses``, ``gather_kv``), the interleaved rotary, no const-max attention sigma,
an affine cross-attention norm, and one timestep per sample. The shared modeling supports more
than that, so ``fuse_blocks`` checks each block at load (``_fits``) and leaves any other block
on the modeling's forward, and ``fused_block_forward`` hands a per-token timestep, or one
timestep for a whole batch, back to it.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from difflet.backends.cuda.ops_impl.attention import ulysses_attention
from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region_with_dim,
    reduce_scatter_to_sequence_parallel_region,
    reduce_tp,
    scatter_to_process_group_spmd,
)

#: The context-parallel modes ``_attend`` runs; the modeling also has ring, which the CUDA
#: backend does not implement.
_CP_MODES = ("ulysses", "gather_kv")

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = None

HAS_TRITON = triton is not None

if HAS_TRITON:

    @triton.jit
    def _layer_norm_kernel(
        x_ptr,
        weight_ptr,
        bias_ptr,
        shift_ptr,
        scale_ptr,
        out_ptr,
        rows_per_batch,
        n,
        eps,
        modulation_batch_stride,
        AFFINE: tl.constexpr,
        MODULATE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        x = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / n
        centered = tl.where(mask, x - mean, 0.0)
        y = centered * tl.math.rsqrt(tl.sum(centered * centered, axis=0) / n + eps)
        if AFFINE:
            weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * weight + bias
        if MODULATE:
            batch = row // rows_per_batch
            scale = tl.load(
                scale_ptr + batch * modulation_batch_stride + cols, mask=mask, other=0.0
            )
            shift = tl.load(
                shift_ptr + batch * modulation_batch_stride + cols, mask=mask, other=0.0
            )
            y = y * (1.0 + scale.to(tl.float32)) + shift.to(tl.float32)
        tl.store(out_ptr + row * n + cols, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gated_residual_kernel(
        residual_ptr,
        update_ptr,
        gate_ptr,
        out_ptr,
        rows_per_batch,
        n,
        gate_batch_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        residual = tl.load(residual_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        update = tl.load(update_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        gate_row = gate_ptr + (row // rows_per_batch) * gate_batch_stride
        gate = tl.load(gate_row + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * n + cols, (residual + update * gate).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _rms_norm_rotary_kernel(
        x_ptr,
        weight_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        out_ptr,
        x_row_stride,
        rows_per_batch,
        n,
        eps,
        HEAD_DIM: tl.constexpr,
        BLOCK: tl.constexpr,
        RSTD_GIVEN: tl.constexpr,
        ROTATE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        base = x_ptr + row * x_row_stride
        x = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
        if RSTD_GIVEN:
            # A head shard: the statistic covers every rank's channels (``_global_rstd``).
            rstd = tl.load(rstd_ptr + row)
        else:
            rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / n + eps)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        # The norm stores bf16 before the rotation reads it, as the unfused ops do.
        own = (x * rstd * weight).to(tl.bfloat16).to(tl.float32)
        if ROTATE:
            pair = cols ^ 1
            pair_x = tl.load(base + pair, mask=mask, other=0.0).to(tl.float32)
            pair_weight = tl.load(weight_ptr + pair, mask=mask, other=0.0).to(tl.float32)
            partner = (pair_x * rstd * pair_weight).to(tl.bfloat16).to(tl.float32)
            # Interleaved pairs (2i, 2i+1) of each head: out[2i] = x[2i] cos[2i] - x[2i+1]
            # sin[2i+1], out[2i+1] = x[2i] sin[2i+1] + x[2i+1] cos[2i].
            channel = cols % HEAD_DIM
            even = (cols % 2) == 0
            table = (row % rows_per_batch) * HEAD_DIM
            cos = tl.load(
                cos_ptr + table + tl.where(even, channel, channel - 1), mask=mask, other=0.0
            )
            sin = tl.load(
                sin_ptr + table + tl.where(even, channel + 1, channel), mask=mask, other=0.0
            )
            own = tl.where(even, own * cos - partner * sin, partner * sin + own * cos)
        tl.store(out_ptr + row * n + cols, own.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _sum_squares_kernel(x_ptr, out_ptr, x_row_stride, n, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * x_row_stride + cols, mask=cols < n, other=0.0).to(tl.float32)
        tl.store(out_ptr + row, tl.sum(x * x, axis=0))


def layer_norm(
    x: torch.Tensor,
    eps: float,
    *,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``bf16(layer_norm_fp32(x) [* weight + bias] [* (1 + scale) + shift])`` for a bf16
    ``(B, S, C)`` ``x``. ``shift`` and ``scale`` are ``(B, 1, C)`` fp32 chunks of the block's
    modulation, read in place through their shared batch stride."""
    batch, tokens, channels = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    affine, modulate = weight is not None, shift is not None
    _layer_norm_kernel[(batch * tokens,)](
        x,
        weight if affine else x,
        bias if affine else x,
        shift if modulate else x,
        scale if modulate else x,
        out,
        tokens,
        channels,
        float(eps),
        shift.stride(0) if modulate else 0,
        AFFINE=affine,
        MODULATE=modulate,
        BLOCK=triton.next_power_of_2(channels),
        num_warps=16,
    )
    return out


def gated_residual(residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor):
    """``bf16(residual.float() + update.float() * gate)``; bf16 ``(B, S, C)`` residual and
    update, ``(B, 1, C)`` fp32 gate."""
    batch, tokens, channels = residual.shape
    residual, update = residual.contiguous(), update.contiguous()
    out = torch.empty_like(residual)
    block = 2048
    _gated_residual_kernel[(batch * tokens, triton.cdiv(channels, block))](
        residual,
        update,
        gate,
        out,
        tokens,
        channels,
        gate.stride(0),
        BLOCK=block,
        num_warps=8,
    )
    return out


def rms_norm_rotary(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    head_dim: int,
    *,
    rstd: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMS norm over all of ``x``'s channels (fp32, weighted, bf16 store), then the interleaved
    rotary of every head with the ``(1, S, 1, head_dim)`` fp32 tables: what
    ``rms_norm_fp32`` and ``apply_rotary_emb`` compute in sequence, in one pass. ``x`` is a
    projection's output or a channel slice of one: unit stride across channels, rows
    ``x.stride(1)`` apart and batches ``tokens * x.stride(1)`` apart (row ``b * tokens + t`` is
    read at ``row * x.stride(1)``).

    Without tables (``cos is None``) only the norm runs. ``rstd``, one fp32 value per row, replaces
    the row's own ``1 / RMS``: a tensor-parallel rank's ``x`` holds its heads only, and the norm
    is over every head's channels (``_global_rstd``)."""
    batch, tokens, channels = x.shape
    out = torch.empty((batch, tokens, channels), dtype=torch.bfloat16, device=x.device)
    rotate = cos is not None
    _rms_norm_rotary_kernel[(batch * tokens,)](
        x,
        weight,
        cos.contiguous() if rotate else x,
        sin.contiguous() if rotate else x,
        rstd if rstd is not None else x,
        out,
        x.stride(1),
        tokens,
        channels,
        float(eps),
        HEAD_DIM=head_dim,
        BLOCK=triton.next_power_of_2(channels),
        RSTD_GIVEN=rstd is not None,
        ROTATE=rotate,
        num_warps=16,
    )
    return out


def sum_squares(x: torch.Tensor) -> torch.Tensor:
    """The fp32 sum of squares of each row of a bf16 ``(B, S, C)`` ``x``, flattened to
    ``(B * S,)``; ``x`` is strided as ``rms_norm_rotary``'s is."""
    batch, tokens, channels = x.shape
    out = torch.empty(batch * tokens, dtype=torch.float32, device=x.device)
    _sum_squares_kernel[(batch * tokens,)](
        x, out, x.stride(1), channels, BLOCK=triton.next_power_of_2(channels), num_warps=16
    )
    return out


def _global_rstd(x: torch.Tensor, eps: float, tp_degree: int) -> torch.Tensor:
    """``1 / RMS`` of each row of a ``(B, S, C)`` head shard over all ``C * tp_degree`` channels
    (fp32, one value per row): this rank's sum of squares, summed over the TP group, as
    ``WanAttention._global_rms_norm`` computes it."""
    return torch.rsqrt(reduce_tp(sum_squares(x)) / (x.shape[-1] * tp_degree) + eps)


def _qk_norm(attn, norm, x: torch.Tensor, rotary_emb) -> torch.Tensor:
    """The q or k RMS norm of ``attn`` (over every head's channels), with the self-attention's
    rotary. At tp > 1 ``x`` holds this rank's heads: the statistic is summed over the TP group
    and the weight is this rank's slice of the full one, as in ``WanAttention._global_rms_norm``.
    """
    eps = float(norm.eps)
    if attn.tp_degree == 1:
        if rotary_emb is None:
            return F.rms_norm(x, (x.shape[-1],), weight=norm.weight, eps=eps)
        return rms_norm_rotary(x, norm.weight, eps, *rotary_emb, attn.head_dim)
    weight = scatter_to_process_group_spmd(norm.weight, 0, attn._rank_util.get_rank(), None)
    rstd = _global_rstd(x, eps, attn.tp_degree)
    cos, sin = rotary_emb if rotary_emb is not None else (None, None)
    return rms_norm_rotary(x, weight, eps, cos, sin, attn.head_dim, rstd=rstd)


def _row_parallel(linear, x: torch.Tensor, sequence_parallel: bool) -> torch.Tensor:
    """A row-parallel linear on this rank's input columns. Without SP the layer itself sums the
    partials over the TP group. With SP they are reduce-scattered to this rank's sequence shard
    and the bias is added once, after the sum (the layer's ``reduce_output=False`` forward adds
    it to every rank's partial, which the modeling then takes back out)."""
    if not sequence_parallel:
        return linear(x)
    out = reduce_scatter_to_sequence_parallel_region(F.linear(x, linear.weight), dim=1)
    return out if linear.bias is None else out + linear.bias


def _feed_forward(ffn, x: torch.Tensor) -> torch.Tensor:
    """``WanFeedForward.forward``, with SP's reduce-scatter through ``_row_parallel``."""
    if ffn.sp_enabled:
        x = gather_from_sequence_parallel_region(x, dim=1)
    x = F.gelu(ffn.net_in(x), approximate="tanh")
    return _row_parallel(ffn.net_out, x, ffn.sp_enabled)


def _attend(attn, q, k, v) -> torch.Tensor:
    """SDPA on ``[B, heads, S, head_dim]`` views. A context-parallel self-attention holds one
    sequence shard of q, k and v and attends the whole sequence as the modeling does:
    ``ulysses`` swaps the sequence shard for a head shard and back, ``gather_kv``
    all-gathers K and V over the CP group. Cross-attention keys come from the replicated text,
    so it is never context-parallel."""
    scale = attn.head_dim**-0.5
    if attn.context_parallel_enabled and not attn.is_cross_attention:
        if attn.cp_mode == "ulysses":
            return ulysses_attention(q, k, v, scale=scale)
        k, v = (
            gather_from_tensor_model_parallel_region_with_dim(
                t, gather_dim=2, process_group=attn.cp_group
            )
            for t in (k, v)
        )
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def _attention(attn, hidden_states, encoder_hidden_states, rotary_emb) -> torch.Tensor:
    """``WanAttention.forward``: the q/k RMS norm (with the rotary for self-attention) in one
    kernel each, and attention on the head views so q, k and v are not copied into a
    head-major layout (``_attend``). At tp > 1 the projections hold this rank's heads; with SP
    ``hidden_states`` arrives as this rank's sequence shard, is gathered before the projections,
    and the output is reduce-scattered back to it. Cross-attention keys and values come from
    ``encoder_hidden_states`` (the text, never sharded); self-attention passes ``None``."""
    if attn.sp_enabled:
        hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
    kv_source = hidden_states if encoder_hidden_states is None else encoder_hidden_states
    q = _qk_norm(attn, attn.norm_q, attn.to_q(hidden_states), rotary_emb)
    k = _qk_norm(attn, attn.norm_k, attn.to_k(kv_source), rotary_emb)
    v = attn.to_v(kv_source)
    batch = q.shape[0]
    q, k, v = (
        t.unflatten(-1, (attn.local_heads, attn.head_dim)).transpose(1, 2) for t in (q, k, v)
    )
    out = _attend(attn, q, k, v)
    out = out.transpose(1, 2).reshape(batch, out.shape[2], -1)
    return attn.to_out[1](_row_parallel(attn.to_out[0], out, attn.sp_enabled))


def fused_block_forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb):
    """``WanTransformerBlock.forward`` with each elementwise chain in one kernel. The kernels
    read sample ``b``'s modulation at row ``b``, so a call whose ``temb`` is not one row per
    sample (a per-token 4-D ``temb``, or one timestep broadcast over the batch) takes the
    modeling's forward; only the call knows ``temb``'s shape. With SP every elementwise chain
    runs on this rank's sequence shard."""
    if temb.ndim != 3 or temb.shape[0] != hidden_states.shape[0]:
        return type(block).forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb)
    shift, scale, gate, c_shift, c_scale, c_gate = (block.scale_shift_table + temb.float()).chunk(
        6, dim=1
    )
    norm_h = layer_norm(hidden_states, block.norm1.eps, shift=shift, scale=scale)
    attn_out = _attention(block.attn1, norm_h, None, rotary_emb)
    hidden_states = gated_residual(hidden_states, attn_out, gate)

    norm2 = block.norm2
    norm_h = layer_norm(hidden_states, norm2.eps, weight=norm2.weight, bias=norm2.bias)
    hidden_states = hidden_states + _attention(block.attn2, norm_h, encoder_hidden_states, None)

    norm_h = layer_norm(hidden_states, block.norm3.eps, shift=c_shift, scale=c_scale)
    return gated_residual(hidden_states, _feed_forward(block.ffn, norm_h), c_gate)


def _fits(block) -> bool:
    """Whether ``fused_block_forward`` computes this block's forward: the layout the module
    docstring names, checked once at load."""
    for attn in (block.attn1, block.attn2):
        if (
            (attn.context_parallel_enabled and attn.cp_mode not in _CP_MODES)
            or attn.rope_layout != "interleaved"
            or hasattr(attn, "constmax_sigma")
            # At tp > 1 the q/k norm weights are sliced by the rank the model hands its
            # attentions (``_rank_util``); a block built outside the model has none.
            or (attn.tp_degree > 1 and attn._rank_util is None)
        ):
            return False
    norm2 = block.norm2
    return isinstance(norm2, torch.nn.LayerNorm) and norm2.elementwise_affine


def fuse_blocks(module) -> int:
    """Give every block of a loaded bf16 ``WanTransformer3DModel`` that ``_fits`` the fused
    forward; any other block keeps the modeling's. Returns the number of blocks changed (0
    without Triton)."""
    if not HAS_TRITON:
        return 0
    fused = [block for block in module.blocks if _fits(block)]
    for block in fused:
        block.forward = types.MethodType(fused_block_forward, block)
    return len(fused)


__all__ = ["fuse_blocks"]
