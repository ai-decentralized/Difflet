"""Triton GEMMs for Qwen-Image's CUDA blocks, bit-identical to cuBLAS's, with fused epilogues.

A bf16 ``F.linear`` with bias on a CUDA device runs a cuBLASLt kernel that multiplies on the
tensor cores with ``mma.sync.m16n8k16`` and keeps one FP32 accumulator per output element, adding
the 16-wide slices of K to it in order, then adds the bias in FP32 and rounds once to bf16, unless its
heuristics split K over several thread blocks (small row counts: ``CONFIGS``). ``linear`` does
the same arithmetic in the same order: the products and the accumulation run on the same
instruction over the same K slices, so where cuBLAS does not split K its output equals cuBLAS's
bit for bit whatever the tile shape. That leaves the tile shape free and lets the next
elementwise op run on the tile before it is stored:

- ``EPI_BIAS``: ``bf16(acc + bias)``, the plain linear.
- ``EPI_GELU``: ``gelu_tanh(bf16(acc + bias))`` with PyTorch's CUDA formula (``_gelu_tanh``).
- ``EPI_GATED``: ``bf16(residual + bf16(gate * bf16(acc + bias)))``, the block's gated residual.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = libdevice = None

HAS_TRITON = triton is not None
EPI_BIAS, EPI_GELU, EPI_GATED = 0, 1, 2

#: The device ``CONFIGS`` was measured on. cuBLAS's choice of kernel, and so where it splits K,
#: depends on the device; every GEMM on another device stays on cuBLAS.
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
#: The most rows each listed GEMM was checked at.
MAX_ROWS = 8448
#: The Qwen-Image GEMMs that run here, ``(K, N, epilogue) -> (fewest rows, tile config)``; the
#: config is ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``. Each equals cuBLAS
#: and the op after it bit for bit at every row count from its fewest rows to ``MAX_ROWS``, and
#: is the fastest such config at 1024x1024 (4096 image rows). Below the fewest rows cuBLAS splits
#: K for some row counts (the 12288-deep MLP projection from 17 to 768 rows), so those GEMMs,
#: the text stream's among them, stay on cuBLAS, as do the GEMMs not listed: the attention's
#: output projection and the text stream's GEMMs, where this kernel is not faster or not equal.
CONFIGS: dict[tuple[int, int, int], tuple[int, tuple[int, int, int, int, int, int]]] = {
    (3072, 9216, EPI_BIAS): (256, (128, 256, 32, 8, 8, 3)),  # the image stream's packed q/k/v
    (3072, 12288, EPI_GELU): (256, (128, 256, 64, 8, 8, 2)),  # the MLP's input projection
    (12288, 3072, EPI_GATED): (769, (64, 128, 64, 8, 4, 2)),  # the MLP's output projection
}


def configs_for(device: torch.device) -> dict:
    """``CONFIGS`` on ``DEVICE``, else nothing (every GEMM on cuBLAS). Called once at load."""
    device = torch.device(device)
    if not HAS_TRITON or device.type != "cuda" or torch.cuda.get_device_name(device) != DEVICE:
        return {}
    return dict(CONFIGS)


def config_for(rows: int, k: int, n: int, epilogue: int, configs: dict):
    """The tile config for a GEMM of ``rows`` rows in ``configs`` (``configs_for``), or None."""
    entry = configs.get((k, n, epilogue))
    if entry is None or not entry[0] <= rows <= MAX_ROWS:
        return None
    return entry[1]


if HAS_TRITON:

    @triton.jit
    def _fmul(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _fadd(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _ffma(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True,
            pack=1,
        )  # fmt: skip

    @triton.jit
    def _gelu_tanh(x, VARIANT: tl.constexpr):
        """PyTorch's CUDA tanh GELU on an FP32 ``x`` (a bf16 value): ``x3 = (x * x) * x``,
        ``inner = kBeta * (x + kKappa * x3)``, ``0.5 * x * (1 + tanh(inner))``. VARIANT 0 runs
        ``x + kKappa * x3`` as an FMA (nvcc's contraction), VARIANT 1 as a product and a sum."""
        x3 = _fmul(_fmul(x, x), x)
        kappa = tl.full(x.shape, 0.044715, tl.float32)
        if VARIANT == 0:
            t = _ffma(kappa, x3, x)
        else:
            t = _fadd(x, _fmul(kappa, x3))
        inner = _fmul(tl.full(x.shape, 0.7978845608028654, tl.float32), t)
        th = libdevice.tanh(inner)
        half_x = _fmul(tl.full(x.shape, 0.5, tl.float32), x)
        return _fmul(half_x, _fadd(tl.full(x.shape, 1.0, tl.float32), th))

    @triton.jit
    def _linear_kernel(
        x_ptr, w_ptr, b_ptr, out_ptr, res_ptr, gate_ptr,
        M, N, K, stride_xm, stride_wn, stride_om, stride_rm, rows_per_sample, gate_stride,
        EPILOGUE: tl.constexpr, GELU_VARIANT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        per_group = GROUP_M * num_n
        first_m = (pid // per_group) * GROUP_M
        size_m = min(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % per_group) % size_m
        pid_n = (pid % per_group) // size_m
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        # Rows and columns past the edge read row or column 0 and are never stored: no masks in
        # the loop.
        rm_in = tl.where(rm < M, rm, 0).to(tl.int64)
        rn_in = tl.where(rn < N, rn, 0).to(tl.int64)
        xs = x_ptr + rm_in[:, None] * stride_xm + rk[None, :]
        ws = w_ptr + rn_in[None, :] * stride_wn + rk[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            acc = tl.dot(tl.load(xs), tl.load(ws), acc)
            xs += BLOCK_K
            ws += BLOCK_K
        col = rn < N
        row = rm < M
        bias = tl.load(b_ptr + rn, mask=col, other=0.0).to(tl.float32)
        y = (acc + bias[None, :]).to(tl.bfloat16, fp_downcast_rounding="rtne")
        if EPILOGUE == 1:
            y = _gelu_tanh(y.to(tl.float32), GELU_VARIANT).to(
                tl.bfloat16, fp_downcast_rounding="rtne"
            )
        elif EPILOGUE == 2:
            rows = rm.to(tl.int64)
            sample = rows // rows_per_sample
            g = tl.load(
                gate_ptr + sample[:, None] * gate_stride + rn[None, :], mask=col[None, :], other=0.0
            )
            gu = (g.to(tl.float32) * y.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
            r = tl.load(
                res_ptr + rows[:, None] * stride_rm + rn[None, :],
                mask=row[:, None] & col[None, :],
                other=0.0,
            )
            y = (r.to(tl.float32) + gu.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
        out = out_ptr + rm.to(tl.int64)[:, None] * stride_om + rn[None, :]
        tl.store(out, y, mask=row[:, None] & col[None, :])


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    epilogue: int = EPI_BIAS,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    config: tuple[int, int, int, int, int, int] = (128, 128, 64, 8, 8, 3),
    gelu_variant: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight.T + bias`` (bf16, ``(..., K)`` by ``(N, K)``) and the epilogue; ``config`` is
    ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``; ``K`` must divide by
    BLOCK_K. ``residual`` is ``(B, S, N)`` and ``gate`` ``(B, N)`` for ``EPI_GATED``."""
    *lead, k = x.shape
    n = weight.shape[0]
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    bm, bn, bk, group, warps, stages = config
    if k % bk:
        raise ValueError(f"K={k} is not a multiple of BLOCK_K={bk}")
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    res2 = gate2 = out
    rows_per_sample, gate_stride, stride_rm = m, 0, 0
    if epilogue == EPI_GATED:
        res2 = residual.reshape(-1, n)
        if res2.stride(-1) != 1:
            res2 = res2.contiguous()
        stride_rm = res2.stride(0)
        gate2 = gate if gate.stride(-1) == 1 else gate.contiguous()
        rows_per_sample = m // gate2.shape[0]
        gate_stride = gate2.stride(0)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _linear_kernel[grid](
        x2, weight, bias, out, res2, gate2,
        m, n, k, x2.stride(0), weight.stride(0), out.stride(0), stride_rm, rows_per_sample,
        gate_stride,
        EPILOGUE=epilogue, GELU_VARIANT=gelu_variant,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out.view(*lead, n)
