"""Fused eager CUDA kernels for Wan's per-token elementwise work (Triton).

In eager mode each Wan block runs its adaLN modulation, gated residuals and LayerNorms as
chains of fp32 elementwise kernels over the whole ``(tokens, dim)`` sequence (an fp32 copy,
the norm, a multiply, an add and a cast back to bf16 each), and rotates q and k as stride-2
slices of fp32 products. At 480x832x9 on one A100 those chains took about 200 of a DiT
forward's 761 ms. Each kernel below does one chain in a single pass, with the modeling's
fp32 arithmetic and its bf16 rounding points. The LayerNorm and RMS statistics reduce in a
different order, so results agree with the modeling within bf16 rounding, not bit for bit.

``fuse_blocks`` replaces each block's ``forward`` with ``fused_block_forward`` at load. The
CUDA transformer does this for a bf16 model in eager mode, and on one GPU under
``--torch-compile`` too: there the kernels are opaque custom ops in each compiled block
(``_op``), because inductor's own fusion of the same chains ran slower (at 480x832x9 on an RTX
PRO 6000, 54 ms of elementwise kernels per CFG step where these take 44). The fused forward
is written for the layouts the CUDA backend runs: tensor parallelism (each rank's heads and
FFN columns, the q/k RMS over every head's channels through a sum over the TP group) with or
without Megatron sequence parallelism, context parallelism in any ``cp_mode``, the interleaved
rotary, no const-max attention sigma, an affine cross-attention norm, and one timestep per
sample. The shared modeling supports more than that, so ``fuse_blocks`` checks each block at
load (``_fits``) and leaves any other block on the modeling's forward, and
``fused_block_forward`` hands a per-token timestep, or one timestep for a whole batch, back to
it.
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from difflet.backends.cuda.ops_impl.attention import ring_attention, ulysses_attention
from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region_with_dim,
    reduce_scatter_to_sequence_parallel_region,
    reduce_tp,
    scatter_to_process_group_spmd,
)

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
    def _residual_layer_norm_kernel(
        residual_ptr,
        update_ptr,
        gate_ptr,
        weight_ptr,
        bias_ptr,
        shift_ptr,
        scale_ptr,
        sum_ptr,
        out_ptr,
        rows_per_batch,
        n,
        eps,
        gate_batch_stride,
        modulation_batch_stride,
        GATED: tl.constexpr,
        AFFINE: tl.constexpr,
        MODULATE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # The residual sum (gated or plain) stored in bf16, then ``_layer_norm_kernel``'s norm of
        # that bf16 row: the two kernels' arithmetic in one pass over the row.
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        batch = row // rows_per_batch
        residual = tl.load(residual_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        update = tl.load(update_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        if GATED:
            gate = tl.load(gate_ptr + batch * gate_batch_stride + cols, mask=mask, other=0.0)
            # ``_gated_residual_kernel``'s expression, as written there.
            total = (residual + update * gate.to(tl.float32)).to(tl.bfloat16)
        else:
            total = (residual + update).to(tl.bfloat16)
        tl.store(sum_ptr + row * n + cols, total, mask=mask)
        x = total.to(tl.float32)
        mean = tl.sum(x, axis=0) / n
        centered = tl.where(mask, x - mean, 0.0)
        y = centered * tl.math.rsqrt(tl.sum(centered * centered, axis=0) / n + eps)
        if AFFINE:
            weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * weight + bias
        if MODULATE:
            scale = tl.load(
                scale_ptr + batch * modulation_batch_stride + cols, mask=mask, other=0.0
            )
            shift = tl.load(
                shift_ptr + batch * modulation_batch_stride + cols, mask=mask, other=0.0
            )
            y = y * (1.0 + scale.to(tl.float32)) + shift.to(tl.float32)
        tl.store(out_ptr + row * n + cols, y.to(tl.bfloat16), mask=mask)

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

    @triton.jit
    def _short_attention_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        bias_ptr,
        out_ptr,
        tokens,
        heads,
        scale,
        KEYS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        # One head of one sample over BLOCK_M query rows: all KEYS keys fit one tile, so the
        # softmax needs no running maximum. Scores and the softmax in fp32 with the per-key bias,
        # then the bf16 probabilities times V with an fp32 sum, as flash kernels do.
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        sample = tl.program_id(1) // heads
        head = tl.program_id(1) % heads
        channels = heads * HEAD_DIM
        cols = head * HEAD_DIM + tl.arange(0, HEAD_DIM)
        keys = tl.arange(0, KEYS)
        in_range = (rows < tokens)[:, None]
        at = (sample * tokens + rows)[:, None] * channels + cols[None, :]
        q = tl.load(q_ptr + at, mask=in_range, other=0.0)
        kv_at = (sample * KEYS + keys)[:, None] * channels + cols[None, :]
        k = tl.load(k_ptr + kv_at)
        v = tl.load(v_ptr + kv_at)
        scores = tl.dot(q, tl.trans(k)) * scale + tl.load(bias_ptr + keys)[None, :]
        p = tl.exp(scores - tl.max(scores, axis=1)[:, None])
        out = tl.dot(p.to(v.dtype), v) / tl.sum(p, axis=1)[:, None]
        tl.store(out_ptr + at, out.to(out_ptr.dtype.element_ty), mask=in_range)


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


def residual_layer_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    eps: float,
    *,
    gate: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``h = gated_residual(residual, update, gate)`` (``residual + update`` in bf16 without a
    gate) and ``layer_norm(h, eps, ...)``, in one pass: the sum and its norm, as the two calls
    return them, bit for bit. Saves writing the sum and reading it back for the norm."""
    batch, tokens, channels = residual.shape
    residual, update = residual.contiguous(), update.contiguous()
    total = torch.empty_like(residual)
    out = torch.empty_like(residual)
    gated, affine, modulate = gate is not None, weight is not None, shift is not None
    _residual_layer_norm_kernel[(batch * tokens,)](
        residual,
        update,
        gate if gated else residual,
        weight if affine else residual,
        bias if affine else residual,
        shift if modulate else residual,
        scale if modulate else residual,
        total,
        out,
        tokens,
        channels,
        float(eps),
        gate.stride(0) if gated else 0,
        shift.stride(0) if modulate else 0,
        GATED=gated,
        AFFINE=affine,
        MODULATE=modulate,
        BLOCK=triton.next_power_of_2(channels),
        num_warps=16,
    )
    return total, out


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


def short_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, heads: int
) -> torch.Tensor:
    """``softmax(q k^T / sqrt(head_dim) + bias) v`` per head, for a ``(B, S, heads * head_dim)``
    bf16 ``q`` and ``(B, keys, heads * head_dim)`` ``k`` and ``v`` with few keys (16 to 128, a
    power of two): one kernel that reads q and writes the output in the projections' layout.
    ``bias`` is one fp32 value per key, added to its score: ``-inf`` drops a key, ``log(n)``
    makes it count as ``n`` equal keys (``cached_forward``'s padded text)."""
    batch, tokens, channels = q.shape
    keys = k.shape[1]
    q = q.contiguous()
    out = torch.empty_like(q)
    head_dim = channels // heads
    _short_attention_kernel[(triton.cdiv(tokens, 64), batch * heads)](
        q,
        k.contiguous(),
        v.contiguous(),
        bias,
        out,
        tokens,
        heads,
        head_dim**-0.5,
        KEYS=keys,
        HEAD_DIM=head_dim,
        BLOCK_M=64,
        num_warps=4,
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
        return _op("rms_norm_rotary")(x, norm.weight, eps, *rotary_emb, attn.head_dim)
    weight = scatter_to_process_group_spmd(norm.weight, 0, attn._rank_util.get_rank(), None)
    rstd = _global_rstd(x, eps, attn.tp_degree)
    cos, sin = rotary_emb if rotary_emb is not None else (None, None)
    return _op("rms_norm_rotary")(x, weight, eps, cos, sin, attn.head_dim, rstd=rstd)


def _row_parallel(linear, x: torch.Tensor, sequence_parallel: bool) -> torch.Tensor:
    """A row-parallel linear on this rank's input columns. On one rank (no TP group) it is one
    GEMM with the bias in its epilogue, where the layer adds it in a second pass. Without SP the
    layer itself sums the partials over the TP group. With SP they are reduce-scattered to this
    rank's sequence shard and the bias is added once, after the sum (the layer's
    ``reduce_output=False`` forward adds it to every rank's partial, which the modeling then
    takes back out)."""
    if linear.tensor_parallel_group is None and not sequence_parallel:
        return F.linear(x, linear.weight, linear.bias)
    if not sequence_parallel:
        return linear(x)
    out = reduce_scatter_to_sequence_parallel_region(F.linear(x, linear.weight), dim=1)
    return out if linear.bias is None else out + linear.bias


def _linear_gelu(linear, x: torch.Tensor) -> torch.Tensor:
    """``gelu_tanh(linear(x))``: on a CUDA device one GEMM with the bias and the tanh GELU in its
    epilogue (``torch._addmm_activation``: cuBLASLt's GELU_BIAS, in fp32 before the one bf16
    rounding), where the modeling stores the biased GEMM output in bf16 and runs the GELU as a
    second pass over it (the FFN's 13824-wide hidden state). The op's CPU kernel applies the erf
    GELU instead, so elsewhere the two steps stay."""
    if linear.bias is None or x.dim() < 2 or not x.is_cuda:
        return F.gelu(linear(x), approximate="tanh")
    out = torch._addmm_activation(
        linear.bias, x.reshape(-1, x.shape[-1]), linear.weight.t(), use_gelu=True
    )
    return out.view(*x.shape[:-1], out.shape[-1])


def _feed_forward(ffn, x: torch.Tensor) -> torch.Tensor:
    """``WanFeedForward.forward``, with SP's reduce-scatter through ``_row_parallel``. On one rank
    the up projection's GELU runs in the GEMM's epilogue (``_linear_gelu``)."""
    if ffn.sp_enabled:
        x = gather_from_sequence_parallel_region(x, dim=1)
    if ffn.net_out.tensor_parallel_group is None and not ffn.sp_enabled:
        x = _linear_gelu(ffn.net_in, x)
    else:
        x = F.gelu(ffn.net_in(x), approximate="tanh")
    return _row_parallel(ffn.net_out, x, ffn.sp_enabled)


def _attend(attn, q, k, v) -> torch.Tensor:
    """SDPA on ``[B, heads, S, head_dim]`` views. A context-parallel self-attention holds one
    sequence shard of q, k and v and attends the whole sequence as the modeling does:
    ``ulysses`` swaps the sequence shard for a head shard and back, ``ring`` passes the K/V
    shards around the CP group, ``gather_kv`` all-gathers K and V over it. Cross-attention keys
    come from the replicated text, so it is never context-parallel."""
    scale = attn.head_dim**-0.5
    if attn.context_parallel_enabled and not attn.is_cross_attention:
        if attn.cp_mode == "ulysses":
            return ulysses_attention(q, k, v, scale=scale)
        if attn.cp_mode == "ring":
            return ring_attention(q, k, v, scale=scale)
        k, v = (
            gather_from_tensor_model_parallel_region_with_dim(
                t, gather_dim=2, process_group=attn.cp_group
            )
            for t in (k, v)
        )
    return sdpa(q, k, v, scale, getattr(attn, "_difflet_cudnn", False))


def sdpa(q, k, v, scale: float, cudnn: bool) -> torch.Tensor:
    """SDPA on ``[B, heads, S, head_dim]`` views; with ``cudnn`` on cuDNN's kernel only, which
    PyTorch ranks after flash when both are allowed. The one-GPU forward decides ``cudnn`` once
    per model (``cudnn_attention``, ``cached_forward.install_cached_forward``)."""
    if cudnn:
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def cudnn_attention(device: torch.device, dtype: torch.dtype, head_dim: int) -> bool:
    """Whether cuDNN's SDPA runs unmasked ``dtype`` attention with ``head_dim`` on ``device``:
    tried once on a small input, so a build or device without it keeps the default kernel."""
    if device.type != "cuda" or not torch.backends.cudnn.is_available():
        return False
    try:
        q = torch.zeros(1, 1, 128, head_dim, device=device, dtype=dtype)
        sdpa(q, q, q, head_dim**-0.5, True)
    except RuntimeError:
        return False
    return True


def cross_attention_kv(attn, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A cross-attention's keys and values from the projected text: ``to_k`` with the k RMS norm
    (over every head's channels) and ``to_v``, each ``(B, L, heads * head_dim)``. They depend on
    the text alone, so a caller that sees the same text at every step can compute them once and
    pass them as the block's ``encoder_hidden_states`` (``fused_block_forward``)."""
    return _qk_norm(attn, attn.norm_k, attn.to_k(text), None), attn.to_v(text)


def _attention(attn, hidden_states, encoder_hidden_states, rotary_emb) -> torch.Tensor:
    """``WanAttention.forward``: the q/k RMS norm (with the rotary for self-attention) in one
    kernel each, and attention on the head views so q, k and v are not copied into a
    head-major layout (``_attend``). At tp > 1 the projections hold this rank's heads; with SP
    ``hidden_states`` arrives as this rank's sequence shard, is gathered before the projections,
    and the output is reduce-scattered back to it. Cross-attention keys and values come from
    ``encoder_hidden_states`` (the text, never sharded), or are that ``(k, v)`` pair already
    (``cross_attention_kv``), or a short text's ``(k, v, bias)`` (``short_attention``);
    self-attention passes ``None``."""
    if attn.sp_enabled:
        hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
    q = _qk_norm(attn, attn.norm_q, attn.to_q(hidden_states), rotary_emb)
    if isinstance(encoder_hidden_states, tuple) and len(encoder_hidden_states) == 3:
        # A short text's keys and values with their bias (``cached_forward``): one kernel.
        out = _op("short_attention")(q, *encoder_hidden_states, attn.local_heads)
        return attn.to_out[1](_row_parallel(attn.to_out[0], out, attn.sp_enabled))
    if isinstance(encoder_hidden_states, tuple):
        k, v = encoder_hidden_states
    else:
        kv_source = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        k = _qk_norm(attn, attn.norm_k, attn.to_k(kv_source), rotary_emb)
        v = attn.to_v(kv_source)
    batch = q.shape[0]
    q, k, v = (
        t.unflatten(-1, (attn.local_heads, attn.head_dim)).transpose(1, 2) for t in (q, k, v)
    )
    out = _attend(attn, q, k, v)
    out = out.transpose(1, 2).reshape(batch, out.shape[2], -1)
    return attn.to_out[1](_row_parallel(attn.to_out[0], out, attn.sp_enabled))


def fused_block_forward(
    block, hidden_states, encoder_hidden_states, temb, rotary_emb, norm_h=None, following=None
):
    """``WanTransformerBlock.forward`` with each elementwise chain in one kernel. The kernels
    read sample ``b``'s modulation at row ``b``, so a call whose ``temb`` is not one row per
    sample (a per-token 4-D ``temb``, or one timestep broadcast over the batch) takes the
    modeling's forward; only the call knows ``temb``'s shape. With SP every elementwise chain
    runs on this rank's sequence shard. ``encoder_hidden_states`` is the text, or the
    cross-attention's ``(k, v)`` from ``cross_attention_kv``, or ``(k, v, bias)`` for a short
    text (``short_attention``).

    Chained (``fused_blocks_forward``): ``norm_h`` is this block's first norm of
    ``hidden_states``, already computed, and ``following`` the ``(eps, shift, scale)`` of the
    modulated LayerNorm after the block (the next block's first norm, or the output norm). The
    FFN's gated residual and that norm are then one kernel, and the block returns the hidden
    states and the norm's output."""
    if temb.ndim != 3 or temb.shape[0] != hidden_states.shape[0]:
        if isinstance(encoder_hidden_states, tuple) or following is not None:
            raise ValueError("precomputed cross-attention K/V need one timestep per sample")
        return type(block).forward(block, hidden_states, encoder_hidden_states, temb, rotary_emb)
    modulation = _modulation(block, temb)
    if norm_h is None:
        norm_h = _op("layer_norm")(
            hidden_states, block.norm1.eps, shift=modulation[0], scale=modulation[1]
        )
    hidden_states, ffn_out = _block_core(
        block, hidden_states, norm_h, encoder_hidden_states, modulation, rotary_emb
    )
    if following is None:
        return _op("gated_residual")(hidden_states, ffn_out, modulation[5])
    eps, shift, scale = following
    return _op("residual_layer_norm")(
        hidden_states, ffn_out, eps, gate=modulation[5], shift=shift, scale=scale
    )


def _modulation(block, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The block's six ``(B, 1, C)`` fp32 modulation chunks: shift, scale and gate of the
    self-attention, then of the FFN."""
    return (block.scale_shift_table + temb.float()).chunk(6, dim=1)


def _block_core(block, hidden_states, norm_h, encoder_hidden_states, modulation, rotary_emb):
    """A block from its first norm's output to its FFN's output: the self-attention, its gated
    residual and the cross-attention norm, the cross-attention, its residual and the FFN norm,
    then the FFN. Returns the hidden states the FFN's gated residual adds to, and the FFN's
    output. Each residual sum and the norm that reads it are one kernel
    (``residual_layer_norm``)."""
    _, _, gate, c_shift, c_scale, _ = modulation
    attn_out = _attention(block.attn1, norm_h, None, rotary_emb)
    norm2 = block.norm2
    hidden_states, norm_h = _op("residual_layer_norm")(
        hidden_states, attn_out, norm2.eps, gate=gate, weight=norm2.weight, bias=norm2.bias
    )
    attn_out = _attention(block.attn2, norm_h, encoder_hidden_states, None)
    hidden_states, norm_h = _op("residual_layer_norm")(
        hidden_states, attn_out, block.norm3.eps, shift=c_shift, scale=c_scale
    )
    return hidden_states, _feed_forward(block.ffn, norm_h)


def fused_blocks_forward(blocks, hidden_states, kvs, temb, rotary_emb, out_norm):
    """Every block's ``fused_block_forward`` in turn, and then the modulated LayerNorm after the
    last block, with each block's FFN gated residual and the norm that reads it (the next block's
    first norm, or the output norm) in one kernel: what the blocks and the norm return one by one,
    bit for bit, one pass over the hidden states fewer per block. ``blocks`` are the blocks or
    their ``torch.compile`` wrappers (called chained, so each compiled block ends in that
    kernel). ``kvs`` are the blocks' cross-attention ``(k, v)`` (or the text), ``temb`` is
    ``(B, 6, C)``: one timestep per sample. ``out_norm`` is the output norm's
    ``(eps, shift, scale)``. Returns that norm's output."""
    modules = [getattr(block, "_orig_mod", block) for block in blocks]
    first = _modulation(modules[0], temb)
    norm_h = layer_norm(hidden_states, modules[0].norm1.eps, shift=first[0], scale=first[1])
    for index, (block, kv) in enumerate(zip(blocks, kvs, strict=True)):
        if index + 1 < len(blocks):
            following = modules[index + 1]
            shift, scale = _modulation(following, temb)[:2]
            norm = (following.norm1.eps, shift, scale)
        else:
            norm = out_norm
        hidden_states, norm_h = block(hidden_states, kv, temb, rotary_emb, norm_h, norm)
    return norm_h


def _fits(block) -> bool:
    """Whether ``fused_block_forward`` computes this block's forward: the layout the module
    docstring names, checked once at load."""
    for attn in (block.attn1, block.attn2):
        if (
            attn.rope_layout != "interleaved"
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


# --- the kernels as custom ops, for --torch-compile ------------------------------------------

_LIB = "difflet_wan"


def _op(name: str):
    """The kernel wrapper ``name`` (``layer_norm``, ``gated_residual``, ``residual_layer_norm``,
    ``rms_norm_rotary`` or ``short_attention``): the function itself in eager mode, and its opaque
    ``difflet_wan`` custom op while dynamo traces a compiled block (``_register_compile_ops``), so
    inductor launches the kernel as it is."""
    if torch.compiler.is_compiling():
        return getattr(getattr(torch.ops, _LIB), name)
    return globals()[name]


def _register_compile_ops() -> None:
    """Register each kernel wrapper as a ``difflet_wan`` custom op, with a fake that gives its
    output's shape, so a compiled block traces through ``fused_block_forward`` and inductor calls
    the kernels: traced as user Triton kernels instead, they ran several times slower in place."""
    lib = _LIB + "::"

    @torch.library.custom_op(lib + "layer_norm", mutates_args=())
    def _layer_norm(
        x: torch.Tensor,
        eps: float,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return layer_norm(x, eps, weight=weight, bias=bias, shift=shift, scale=scale)

    @_layer_norm.register_fake
    def _(x, eps, weight=None, bias=None, shift=None, scale=None):
        return torch.empty_like(x, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "gated_residual", mutates_args=())
    def _gated_residual(
        residual: torch.Tensor, update: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        return gated_residual(residual, update, gate)

    @_gated_residual.register_fake
    def _(residual, update, gate):
        return torch.empty_like(residual, memory_format=torch.contiguous_format)

    @torch.library.custom_op(lib + "residual_layer_norm", mutates_args=())
    def _residual_layer_norm(
        residual: torch.Tensor,
        update: torch.Tensor,
        eps: float,
        gate: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return residual_layer_norm(
            residual, update, eps, gate=gate, weight=weight, bias=bias, shift=shift, scale=scale
        )

    @_residual_layer_norm.register_fake
    def _(residual, update, eps, gate=None, weight=None, bias=None, shift=None, scale=None):
        return tuple(
            torch.empty_like(residual, memory_format=torch.contiguous_format) for _ in range(2)
        )

    @torch.library.custom_op(lib + "rms_norm_rotary", mutates_args=())
    def _rms_norm_rotary(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        head_dim: int,
        rstd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return rms_norm_rotary(x, weight, eps, cos, sin, head_dim, rstd=rstd)

    @_rms_norm_rotary.register_fake
    def _(x, weight, eps, cos, sin, head_dim, rstd=None):
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    @torch.library.custom_op(lib + "short_attention", mutates_args=())
    def _short_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, heads: int
    ) -> torch.Tensor:
        return short_attention(q, k, v, bias, heads)

    @_short_attention.register_fake
    def _(q, k, v, bias, heads):
        return torch.empty_like(q, memory_format=torch.contiguous_format)


def _compile_ops_registered() -> bool:
    try:
        getattr(torch.ops, _LIB).layer_norm  # noqa: B018 - raises when not registered
    except (AttributeError, RuntimeError):
        return False
    return True


if HAS_TRITON and not _compile_ops_registered():  # a reload keeps the first import's ops
    _register_compile_ops()


__all__ = [
    "cross_attention_kv",
    "cudnn_attention",
    "fuse_blocks",
    "fused_blocks_forward",
    "layer_norm",
    "residual_layer_norm",
    "sdpa",
    "short_attention",
]
