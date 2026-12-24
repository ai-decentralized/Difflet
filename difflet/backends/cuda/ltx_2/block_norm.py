"""One-pass CUDA kernel for LTX-2's unlearned block RMSNorm, bit-identical to diffusers'.

Every LTX-2 block normalizes its video and its audio stream four times each with diffusers'
``RMSNorm`` without a learned weight. Its stock arithmetic is five full-size kernels: an FP32 copy
of the BF16 input, its square, the mean over the last dimension, the product of the BF16 input
with ``rsqrt(mean + eps)`` in FP32, and a cast back to BF16. On guidance's 2 x 6144 x 4096 video
stream that is about 1.7 GB of memory traffic per norm, in eager mode and inside compiled blocks
alike (``compile_policy`` keeps the norm opaque there). ``rms_norm`` reads the input and writes the
output once, with the same FP32 operations in the same order, so its output is bit-identical:

1. Each square is one FP32 product, rounded (``pow(x, 2)`` is ``x * x``).
2. The squares are summed in the order of PyTorch's CUDA mean over a contiguous FP32 row of
   ``N = 128 k`` values when there are at least 16 rows and ``N / 32 < 256``: one warp per row,
   each lane loading four adjacent values at a time. Lane ``l`` keeps four running sums, sum ``i``
   adding the elements ``128 j + 4 l + i`` for ``j = 0, 1, ..., k - 1`` in turn; adds them as
   ``((s0 + s1) + s2) + s3``; then the 32 lanes fold in halves (lane ``l`` plus lane ``l + 16``,
   then ``+ 8``, ``+ 4``, ``+ 2``, ``+ 1``).
3. ``mean = sum * (1 / N)``, exact for a power-of-two ``N``; ``r = rsqrt(mean + eps)``, the
   device's fast rsqrt, as ``torch.rsqrt``.
4. ``bf16(x * r)``: one FP32 product, then rounding to BF16 (nearest even).

The products and sums are scalar PTX with an explicit rounding mode, so no FMA can merge a square
into its sum: ptxas contracts Triton's packed ``f32x2`` multiply and add into FMAs on sm_120 even
with ``enable_fp_fusion=False``.

``rms_norm`` covers what the block norms see (BF16 CUDA activations, ``N`` of 2048 or 4096, at
least 16 rows, no weight or bias: ``supports``); every other call keeps diffusers' own forward.
"""

from __future__ import annotations

from types import MethodType

import torch
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = None

HAS_TRITON = triton is not None
#: The LTX-2 audio and video widths: step 2's order checked against PyTorch on the GPU, and
#: powers of two, so the mean's scaling is exact.
SUPPORTED_DIMS = (2048, 4096)
#: Below 16 rows PyTorch splits a row across warps, which sums in another order.
MIN_ROWS = 16
_ROWS_PER_PROGRAM = 1
_NUM_WARPS = 2

if HAS_TRITON:

    @triton.jit
    def _square(a):
        """``round(a * a)`` as scalar PTX."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $1;", "=r,r", [a], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _mul(a, b):
        """``round(a * b)`` as scalar PTX."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _add(a, b):
        """``round(a + b)`` as scalar PTX."""
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fold(acc, ROWS: tl.constexpr, LANES: tl.constexpr):
        """``acc[:, l] + acc[:, l + LANES // 2]`` for the lower half of the lanes."""
        lo, hi = tl.split(tl.permute(tl.reshape(acc, [ROWS, 2, LANES // 2]), (0, 2, 1)))
        return _add(lo, hi)

    @triton.jit
    def _row_rstd(x, offsets, live, eps, N: tl.constexpr, ROWS: tl.constexpr):
        """``rsqrt(mean(x * x) + eps)`` of each of ``ROWS`` BF16 rows of ``N`` (steps 1-3 of the
        module docstring), broadcast to the ``[ROWS, 128]`` tile ``offsets`` addresses."""
        # Column 4 l + i of the tile is lane l's running sum i (module docstring, step 2).
        acc = tl.zeros([ROWS, 128], dtype=tl.float32)
        for j in tl.static_range(N // 128):
            v = tl.load(x + offsets + j * 128, mask=live, other=0.0).to(tl.float32)
            acc = _add(acc, _square(v))
        s02, s13 = tl.split(tl.reshape(acc, [ROWS, 32, 2, 2]))
        s0, s2 = tl.split(s02)
        s1, s3 = tl.split(s13)
        lane = _add(_add(_add(s0, s1), s2), s3)
        lane = _fold(lane, ROWS, 32)
        lane = _fold(lane, ROWS, 16)
        lane = _fold(lane, ROWS, 8)
        lane = _fold(lane, ROWS, 4)
        lo, hi = tl.split(lane)
        # N is a power of two: the scaling is exact, so the add after it sees PyTorch's mean.
        mean = (_add(lo, hi) * (1.0 / N))[:, None]
        r = tl.rsqrt(_add(mean, tl.zeros([ROWS, 1], dtype=tl.float32) + eps))
        return tl.broadcast_to(r, [ROWS, 128])

    @triton.jit
    def _block_rms_norm_kernel(x, y, n_rows, eps, N: tl.constexpr, ROWS: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        live = (rows < n_rows)[:, None]
        offsets = rows.to(tl.int64)[:, None] * N + tl.arange(0, 128)[None, :]
        r = _row_rstd(x, offsets, live, eps, N, ROWS)
        for j in tl.static_range(N // 128):
            v = tl.load(x + offsets + j * 128, mask=live, other=0.0).to(tl.float32)
            out = _mul(v, r).to(tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(y + offsets + j * 128, out, mask=live)


def supports(hidden_states: torch.Tensor, weight=None, bias=None) -> bool:
    """Whether ``rms_norm`` computes diffusers' result for this call (module docstring)."""
    return (
        HAS_TRITON
        and weight is None
        and bias is None
        and hidden_states.is_cuda
        and hidden_states.dtype is torch.bfloat16
        and hidden_states.dim() >= 2
        and hidden_states.shape[-1] in SUPPORTED_DIMS
        and hidden_states.numel() // hidden_states.shape[-1] >= MIN_ROWS
        and hidden_states.is_contiguous()
    )


def rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Diffusers' unlearned ``RMSNorm`` over the last dimension in one pass; ``supports`` must
    hold."""
    width = hidden_states.shape[-1]
    rows = hidden_states.numel() // width
    out = torch.empty_like(hidden_states, memory_format=torch.contiguous_format)
    grid = (triton.cdiv(rows, _ROWS_PER_PROGRAM),)
    _block_rms_norm_kernel[grid](
        hidden_states,
        out,
        rows,
        float(eps),
        N=width,
        ROWS=_ROWS_PER_PROGRAM,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
    )
    return out


def _forward(self: DiffusersRMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    if supports(hidden_states, self.weight, self.bias):
        return rms_norm(hidden_states, self.eps)
    return DiffusersRMSNorm.forward(self, hidden_states)


def install_block_norms(module: nn.Module) -> int:
    """Route every stock, unlearned, one-dimensional diffusers ``RMSNorm`` under ``module``
    through ``rms_norm``; return how many. Installed once, at load, for eager mode
    (``compile_policy`` routes the compiled blocks' opaque norm through it instead)."""
    count = 0
    for norm in module.modules():
        if (
            type(norm) is DiffusersRMSNorm
            and len(norm.dim) == 1
            and norm.weight is None
            and norm.bias is None
        ):
            norm.forward = MethodType(_forward, norm)
            count += 1
    return count


__all__ = ["install_block_norms", "rms_norm", "supports"]
