"""Fused eager CUDA kernels for MiniMax-H3's per-row elementwise work (Triton).

Preserves all baseline ``difflet_h3::`` custom ops for bit-exact ``DIFFLET_H3_OPT=0``
fallback, and adds B200-tuned EvoKernel fused ops:
  - 3-chunk in-place QK-Norm + RoPE on packed QKV buffer (``BH=8, nw=2``)
  - Double-fused in-place ``gated_residual + rms_norm_modulate`` (with optional FP8 amax)
  - ``rms_norm_modulate`` with fused FP8 amax
  - Fast 2-pass / cast-only BF16 -> FP8 E4M3 quantization + ``torch._scaled_mm`` custom op
  - Tuned SwiGLU (with optional static out & fused FP8 amax)
  - Fast FP16 VideoDecoder ViT Triton ops (RMSNorm, scale-res-RMSNorm, 3-chunk QK-RoPE, SwiGLU)
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: the CUDA ops below have no kernel
    triton = tl = None

HAS_TRITON = triton is not None

if HAS_TRITON:

    def _block(n: int) -> int:
        return triton.next_power_of_2(n)

    @triton.jit
    def _rms_norm_modulate_kernel(
        x_ptr,
        weight_ptr,
        shift_ptr,
        scale_ptr,
        index_ptr,
        out_ptr,
        x_row_stride,
        table_row_stride,
        n,
        eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / n + eps)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        entry = tl.load(index_ptr + row)
        shift = tl.load(shift_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        scale = tl.load(scale_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        y = (x * rstd) * weight
        y = y * (1.0 + scale) + shift
        tl.store(out_ptr + row * n + cols, y.to(tl.bfloat16), mask=mask)

    def rms_norm_modulate(x, weight, eps, shift, scale, index):
        """``bf16((rms(x) * w) * (1 + scale[index]) + shift[index])`` per row, FP32 inside."""
        rows, n = x.numel() // x.shape[-1], x.shape[-1]
        flat = x.reshape(rows, n)
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
        _rms_norm_modulate_kernel[(rows,)](
            flat,
            weight,
            shift,
            scale,
            index,
            out,
            flat.stride(0),
            shift.stride(0),
            n,
            float(eps),
            BLOCK=_block(n),
            num_warps=16,
        )
        return out.reshape(x.shape)

    @triton.jit
    def _gated_residual_kernel(
        residual_ptr,
        update_ptr,
        gate_ptr,
        index_ptr,
        out_ptr,
        update_row_stride,
        table_row_stride,
        n,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        residual = tl.load(residual_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        entry = tl.load(index_ptr + row)
        gate = tl.load(gate_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(out_ptr + row * n + cols, (residual + gate * update).to(tl.bfloat16), mask=mask)

    def gated_residual(residual, gate, index, update):
        """``bf16(residual + gate[index] * update)`` per row, FP32 inside."""
        rows, n = residual.numel() // residual.shape[-1], residual.shape[-1]
        flat_residual = residual.reshape(rows, n).contiguous()
        flat_update = update.reshape(rows, n)
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=residual.device)
        block = 2048
        _gated_residual_kernel[(rows, triton.cdiv(n, block))](
            flat_residual,
            flat_update,
            gate,
            index,
            out,
            flat_update.stride(0),
            gate.stride(0),
            n,
            BLOCK=block,
            num_warps=8,
        )
        return out.reshape(residual.shape)

    @triton.jit
    def _head_norm_rotary_kernel(
        x_ptr,
        weight_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        x_row_stride,
        table_row_stride,
        heads,
        eps,
        HEAD_DIM: tl.constexpr,
        ROTARY_DIM: tl.constexpr,
        HEADS_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = tl.arange(0, HEADS_BLOCK)[:, None]
        col = tl.arange(0, HEAD_DIM)[None, :]
        mask = (head < heads) & (col < HEAD_DIM)
        base = x_ptr + row * x_row_stride + head * HEAD_DIM
        x = tl.load(base + col, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)[:, None]
        weight = tl.load(weight_ptr + col).to(tl.float32)
        normed = (weight * (x * rstd)).to(tl.bfloat16).to(tl.float32)

        half = ROTARY_DIM // 2
        rotary = col < ROTARY_DIM
        partner = tl.where(col < half, col + half, col - half)
        partner_x = tl.load(base + partner, mask=mask & rotary, other=0.0).to(tl.float32)
        partner_weight = tl.load(weight_ptr + partner, mask=rotary, other=0.0).to(tl.float32)
        partner_normed = (partner_weight * (partner_x * rstd)).to(tl.bfloat16).to(tl.float32)
        rotated = tl.where(col < half, -partner_normed, partner_normed)
        table = cos_ptr + row * table_row_stride + col
        cos = tl.load(table, mask=rotary, other=1.0).to(tl.bfloat16).to(tl.float32)
        sin = tl.load(sin_ptr + row * table_row_stride + col, mask=rotary, other=0.0)
        sin = sin.to(tl.bfloat16).to(tl.float32)
        out = tl.where(rotary, normed * cos + rotated * sin, normed)
        tl.store(
            out_ptr + row * heads * HEAD_DIM + head * HEAD_DIM + col, out.to(tl.bfloat16), mask=mask
        )

    def head_norm_rotary(x, weight, eps, cos, sin):
        batch, rows, heads, head_dim = x.shape
        rotary_dim = cos.shape[-1]
        flat = x.reshape(batch * rows, heads, head_dim)
        if flat.stride(2) != 1 or flat.stride(1) != head_dim:
            flat = flat.contiguous()
        cos, sin = cos.contiguous(), sin.contiguous()
        out = torch.empty((rows, heads, head_dim), dtype=torch.bfloat16, device=x.device)
        _head_norm_rotary_kernel[(rows,)](
            flat,
            weight,
            cos,
            sin,
            out,
            flat.stride(0),
            cos.stride(0),
            heads,
            float(eps),
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            HEADS_BLOCK=_block(heads),
            num_warps=8,
        )
        return out.reshape(x.shape)

    @triton.jit
    def _swiglu_kernel(x_ptr, out_ptr, x_row_stride, n, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        value = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(x_ptr + row * x_row_stride + n + cols, mask=mask, other=0.0).to(tl.float32)
        activated = gate / (1.0 + tl.exp(-gate))
        tl.store(out_ptr + row * n + cols, (value * activated).to(tl.bfloat16), mask=mask)

    def swiglu(x):
        rows, n = x.numel() // x.shape[-1], x.shape[-1] // 2
        flat = x.reshape(rows, 2 * n)
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
        block = 2048
        _swiglu_kernel[(rows, triton.cdiv(n, block))](
            flat, out, flat.stride(0), n, BLOCK=block, num_warps=8
        )
        return out.reshape(*x.shape[:-1], n)

    # =========================================================================
    # EvoKernel B200 Optimized Triton Kernels (MiniMax-H3)
    # =========================================================================

    @triton.jit
    def _qk_norm_rope_3chunk_inplace_kernel(
        qkv_ptr,
        nq_w_ptr,
        nk_w_ptr,
        cos_ptr,
        sin_ptr,
        eps,
        INNER_DIM: tl.constexpr,
        HEADS: tl.constexpr,
        DH: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_ROT_PAD: tl.constexpr,
        PASS_DIM: tl.constexpr,
        PASS_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        h_blk = tl.program_id(1)
        is_k = tl.program_id(2)

        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
        h_mask = h_offs < HEADS
        base_ptr = qkv_ptr + row * (3 * INNER_DIM) + is_k * INNER_DIM + h_offs * DH
        w_ptr = nk_w_ptr if is_k == 1 else nq_w_ptr

        c_half = tl.arange(0, HALF_ROT_PAD)[None, :]
        c_pass = tl.arange(0, PASS_PAD)[None, :]
        m_half = h_mask & (c_half < HALF_ROT)
        m_pass = h_mask & (c_pass < PASS_DIM)
        c_half_m = c_half < HALF_ROT
        c_pass_m = c_pass < PASS_DIM

        x1 = tl.load(base_ptr + c_half, mask=m_half, other=0.0).to(tl.float32)
        x2 = tl.load(base_ptr + HALF_ROT + c_half, mask=m_half, other=0.0).to(tl.float32)
        xp = tl.load(base_ptr + 2 * HALF_ROT + c_pass, mask=m_pass, other=0.0).to(tl.float32)

        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1) + tl.sum(xp * xp, axis=1)
        rstd = tl.math.rsqrt(ss / DH + eps)[:, None]

        w1 = tl.load(w_ptr + c_half, mask=c_half_m, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_ROT + c_half, mask=c_half_m, other=0.0).to(tl.float32)
        wp = tl.load(w_ptr + 2 * HALF_ROT + c_pass, mask=c_pass_m, other=0.0).to(tl.float32)

        n1 = (w1 * (x1 * rstd)).to(tl.bfloat16).to(tl.float32)
        n2 = (w2 * (x2 * rstd)).to(tl.bfloat16).to(tl.float32)
        np = (wp * (xp * rstd)).to(tl.bfloat16)

        cos = tl.load(cos_ptr + row * HALF_ROT + c_half, mask=c_half_m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + row * HALF_ROT + c_half, mask=c_half_m, other=0.0).to(tl.float32)

        o1 = (n1 * cos - n2 * sin).to(tl.bfloat16)
        o2 = (n2 * cos + n1 * sin).to(tl.bfloat16)

        tl.store(base_ptr + c_half, o1, mask=m_half)
        tl.store(base_ptr + HALF_ROT + c_half, o2, mask=m_half)
        tl.store(base_ptr + 2 * HALF_ROT + c_pass, np, mask=m_pass)

    @triton.jit
    def _rms_norm_mod_opt_kernel(
        x_ptr,
        w_ptr,
        shift_ptr,
        scale_ptr,
        idx_ptr,
        out_ptr,
        amax_ptr,
        table_row_stride,
        n,
        eps,
        COMPUTE_AMAX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        entry = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        x = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / n + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        y_bf = (((x * rstd) * w) * (1.0 + sc) + sh).to(tl.bfloat16)
        tl.store(out_ptr + row * n + cols, y_bf, mask=mask)
        if COMPUTE_AMAX:
            row_max = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
            tl.atomic_max(amax_ptr.to(tl.pointer_type(tl.int32)), row_max.to(tl.int32, bitcast=True))

    @triton.jit
    def _fused_res_norm_mod_inplace_kernel(
        res_ptr,
        upd_ptr,
        gate_ptr,
        w_ptr,
        shift_ptr,
        scale_ptr,
        idx_ptr,
        out_ptr,
        amax_ptr,
        gate_stride,
        shift_stride,
        scale_stride,
        n,
        eps,
        COMPUTE_AMAX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        entry = tl.load(idx_ptr + row)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        r = tl.load(res_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(upd_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + entry * gate_stride + cols, mask=mask, other=0.0).to(tl.float32)
        h_bf = (r + g * u).to(tl.bfloat16)
        tl.store(res_ptr + row * n + cols, h_bf, mask=mask)
        hf = h_bf.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / n + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(shift_ptr + entry * shift_stride + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr + entry * scale_stride + cols, mask=mask, other=0.0).to(tl.float32)
        y_bf = (((hf * rstd) * w) * (1.0 + sc) + sh).to(tl.bfloat16)
        tl.store(out_ptr + row * n + cols, y_bf, mask=mask)
        if COMPUTE_AMAX:
            row_max = tl.max(tl.abs(y_bf.to(tl.float32)), axis=0)
            tl.atomic_max(amax_ptr.to(tl.pointer_type(tl.int32)), row_max.to(tl.int32, bitcast=True))

    @triton.jit
    def _gated_residual_inplace_kernel(
        residual_ptr,
        update_ptr,
        gate_ptr,
        index_ptr,
        table_row_stride,
        n,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        residual = tl.load(residual_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        update = tl.load(update_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        entry = tl.load(index_ptr + row)
        gate = tl.load(gate_ptr + entry * table_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(residual_ptr + row * n + cols, (residual + gate * update).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_opt_kernel(
        x_ptr, out_ptr, amax_ptr, n, COMPUTE_AMAX: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        base = row * (2 * n)
        v = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(x_ptr + base + n + cols, mask=mask, other=0.0).to(tl.float32)
        y = (v * (g * tl.sigmoid(g))).to(tl.bfloat16)
        tl.store(out_ptr + row * n + cols, y, mask=mask)
        if COMPUTE_AMAX:
            m = tl.max(tl.abs(y.to(tl.float32)), axis=0)
            tl.atomic_max(amax_ptr.to(tl.pointer_type(tl.int32)), m.to(tl.int32, bitcast=True))

    @triton.jit
    def _amax_atomic_bf16_kernel(x_ptr, amax_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.max(tl.abs(x), axis=0)
        tl.atomic_max(amax_ptr.to(tl.pointer_type(tl.int32)), m.to(tl.int32, bitcast=True))

    @triton.jit
    def _quant_bf16_to_fp8_kernel(
        x_ptr, amax_ptr, out_ptr, scale_out_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        amax = tl.load(amax_ptr)
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        if pid == 0:
            tl.store(scale_out_ptr, scale)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_ptr + offs, q, mask=mask)

    # ---- Fast FP16 VideoDecoder ViT kernels ----

    @triton.jit
    def _fp16_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, n, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        x = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / n + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * n + cols, (x * rstd * w).to(tl.float16), mask=mask)

    @triton.jit
    def _fp16_scale_res_rmsnorm_kernel(
        res_ptr, upd_ptr, scale_ptr, w_ptr, out_ptr, n, eps, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n
        r = tl.load(res_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float16)
        u = tl.load(upd_ptr + row * n + cols, mask=mask, other=0.0).to(tl.float16)
        sc = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float16)
        h = (r + u * sc).to(tl.float16)
        tl.store(res_ptr + row * n + cols, h, mask=mask)
        hf = h.to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / n + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * n + cols, (hf * rstd * w).to(tl.float16), mask=mask)

    @triton.jit
    def _fp16_qk_norm_rope_3chunk_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        S,
        eps,
        INNER_DIM: tl.constexpr,
        HEADS: tl.constexpr,
        DH: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_ROT_PAD: tl.constexpr,
        PASS_DIM: tl.constexpr,
        PASS_PAD: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        bs = tl.program_id(0)
        s_idx = bs % S
        h_blk = tl.program_id(1)
        is_k = tl.program_id(2)

        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
        h_mask = h_offs < HEADS
        base_ptr = qkv_ptr + bs * (3 * INNER_DIM) + is_k * INNER_DIM + h_offs * DH

        c_half = tl.arange(0, HALF_ROT_PAD)[None, :]
        c_pass = tl.arange(0, PASS_PAD)[None, :]
        m_half = h_mask & (c_half < HALF_ROT)
        m_pass = h_mask & (c_pass < PASS_DIM)

        x1 = tl.load(base_ptr + c_half, mask=m_half, other=0.0).to(tl.float32)
        x2 = tl.load(base_ptr + HALF_ROT + c_half, mask=m_half, other=0.0).to(tl.float32)
        xp = tl.load(base_ptr + 2 * HALF_ROT + c_pass, mask=m_pass, other=0.0).to(tl.float32)

        ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1) + tl.sum(xp * xp, axis=1)
        rstd = tl.math.rsqrt(ss / DH + eps)[:, None]

        n1 = (x1 * rstd).to(tl.float16).to(tl.float32)
        n2 = (x2 * rstd).to(tl.float16).to(tl.float32)
        np = (xp * rstd).to(tl.float16)

        cos = tl.load(cos_ptr + s_idx * HALF_ROT + c_half, mask=(c_half < HALF_ROT), other=1.0).to(tl.float16).to(tl.float32)
        sin = tl.load(sin_ptr + s_idx * HALF_ROT + c_half, mask=(c_half < HALF_ROT), other=0.0).to(tl.float16).to(tl.float32)

        o1 = (n1 * cos - n2 * sin).to(tl.float16)
        o2 = (n2 * cos + n1 * sin).to(tl.float16)

        tl.store(base_ptr + c_half, o1, mask=m_half)
        tl.store(base_ptr + HALF_ROT + c_half, o2, mask=m_half)
        tl.store(base_ptr + 2 * HALF_ROT + c_pass, np, mask=m_pass)

    @triton.jit
    def _fp16_swiglu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n
        base = row * (2 * n)
        v = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float16)
        g = tl.load(x_ptr + base + n + cols, mask=mask, other=0.0).to(tl.float32)
        act = (g * tl.sigmoid(g)).to(tl.float16)
        tl.store(out_ptr + row * n + cols, (v * act).to(tl.float16), mask=mask)

    # ---- Python launch wrappers ----

    def qk_norm_rope_3chunk_inplace(qkv_buf, nq_w, nk_w, cos_half, sin_half, heads, head_dim, eps):
        rows = qkv_buf.shape[0]
        half_rot = cos_half.shape[-1]
        pass_dim = head_dim - 2 * half_rot
        inner_dim = heads * head_dim
        _qk_norm_rope_3chunk_inplace_kernel[(rows, triton.cdiv(heads, 8), 2)](
            qkv_buf,
            nq_w,
            nk_w,
            cos_half,
            sin_half,
            float(eps),
            INNER_DIM=inner_dim,
            HEADS=heads,
            DH=head_dim,
            HALF_ROT=half_rot,
            HALF_ROT_PAD=triton.next_power_of_2(half_rot),
            PASS_DIM=pass_dim,
            PASS_PAD=max(1, triton.next_power_of_2(pass_dim)),
            BLOCK_H=8,
            num_warps=2,
        )

    def rms_norm_mod_into(x, w, eps, shift, scale, idx, out, amax_buf=None):
        rows, n = x.shape
        compute_amax = amax_buf is not None
        if compute_amax:
            amax_buf.zero_()
        else:
            amax_buf = out  # dummy unused pointer
        _rms_norm_mod_opt_kernel[(rows,)](
            x, w, shift, scale, idx, out, amax_buf,
            shift.stride(0), n, float(eps),
            COMPUTE_AMAX=compute_amax, BLOCK=_block(n), num_warps=16,
        )

    def fused_res_norm_mod_inplace(res, upd, gate, w, eps, shift, scale, idx, out, amax_buf=None):
        rows, n = res.shape
        compute_amax = amax_buf is not None
        if compute_amax:
            amax_buf.zero_()
        else:
            amax_buf = out
        _fused_res_norm_mod_inplace_kernel[(rows,)](
            res, upd, gate, w, shift, scale, idx, out, amax_buf,
            gate.stride(0), shift.stride(0), scale.stride(0),
            n, float(eps),
            COMPUTE_AMAX=compute_amax, BLOCK=_block(n), num_warps=16,
        )

    def gated_residual_inplace(res, gate, idx, upd):
        rows, n = res.shape
        block = 2048
        _gated_residual_inplace_kernel[(rows, triton.cdiv(n, block))](
            res, upd, gate, idx, gate.stride(0), n, BLOCK=block, num_warps=8
        )

    def swiglu_into(x, out, amax_buf=None):
        rows, n = out.shape
        compute_amax = amax_buf is not None
        if compute_amax:
            amax_buf.zero_()
        else:
            amax_buf = out
        block = 2048
        _swiglu_opt_kernel[(rows, triton.cdiv(n, block))](
            x, out, amax_buf, n, COMPUTE_AMAX=compute_amax, BLOCK=block, num_warps=4
        )

    def quant_bf16_to_fp8_cast_only(x, amax_buf, out_fp8, scale_buf):
        n = x.numel()
        block = 4096
        _quant_bf16_to_fp8_kernel[(triton.cdiv(n, block),)](
            x, amax_buf, out_fp8, scale_buf, n, BLOCK=block, num_warps=8
        )
        return out_fp8, scale_buf

    def quant_bf16_to_fp8_2pass(x, out_fp8, amax_buf, scale_buf):
        n = x.numel()
        amax_buf.zero_()
        block = 4096
        grid = (triton.cdiv(n, block),)
        _amax_atomic_bf16_kernel[grid](x, amax_buf, n, BLOCK=block, num_warps=8)
        _quant_bf16_to_fp8_kernel[grid](x, amax_buf, out_fp8, scale_buf, n, BLOCK=block, num_warps=8)
        return out_fp8, scale_buf


def _rows(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


@torch.library.custom_op("difflet_h3::rms_norm_modulate", mutates_args=(), device_types="cuda")
def rms_norm_modulate_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    shift: torch.Tensor,
    scale: torch.Tensor,
    index: torch.Tensor,
) -> torch.Tensor:
    return rms_norm_modulate(
        _rows(x), weight.contiguous(), eps, _rows(shift), _rows(scale), index.contiguous()
    )


@rms_norm_modulate_op.register_fake
def _(x, weight, eps, shift, scale, index):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("difflet_h3::gated_residual", mutates_args=(), device_types="cuda")
def gated_residual_op(
    residual: torch.Tensor, gate: torch.Tensor, index: torch.Tensor, update: torch.Tensor
) -> torch.Tensor:
    return gated_residual(residual, _rows(gate), index.contiguous(), _rows(update))


@gated_residual_op.register_fake
def _(residual, gate, index, update):
    return torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)


@torch.library.custom_op("difflet_h3::head_norm_rotary", mutates_args=(), device_types="cuda")
def head_norm_rotary_op(
    x: torch.Tensor, weight: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    return head_norm_rotary(x, weight.contiguous(), eps, cos, sin)


@head_norm_rotary_op.register_fake
def _(x, weight, eps, cos, sin):
    return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("difflet_h3::swiglu", mutates_args=(), device_types="cuda")
def swiglu_op(x: torch.Tensor) -> torch.Tensor:
    return swiglu(_rows(x))


@swiglu_op.register_fake
def _(x):
    return torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=torch.bfloat16, device=x.device)


# ---- New opaque custom ops for compiled + eager parity ----

@torch.library.custom_op("difflet_h3::fp8_mm", mutates_args=(), device_types="cuda")
def fp8_mm_op(
    a_fp8: torch.Tensor, w_fp8_t: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    return torch._scaled_mm(
        a_fp8, w_fp8_t, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
    )


@fp8_mm_op.register_fake
def _(a_fp8, w_fp8_t, scale_a, scale_b):
    return torch.empty((a_fp8.shape[0], w_fp8_t.shape[1]), dtype=torch.bfloat16, device=a_fp8.device)


__all__ = [
    "gated_residual_op",
    "head_norm_rotary_op",
    "rms_norm_modulate_op",
    "swiglu_op",
    "fp8_mm_op",
]
