"""A Triton GEMM for Flux's row-parallel projections with their deferred bias, gate and residual
fused in, equal to cuBLAS's and the separate kernel's output.

A bf16 ``F.linear`` on a CUDA device runs a cuBLAS kernel that multiplies on the tensor cores
with ``mma.sync`` and keeps one FP32 accumulator per output element, adding K's 16-wide slices
to it in order, unless its heuristics split K across thread blocks. ``gated_linear`` does the
same arithmetic in the same order, so where cuBLAS does not split K its product equals cuBLAS's
bit for bit whatever the tile shape. That frees the tile shape (cuBLAS's tiles leave much of the
card idle on Flux's 3072-wide outputs) and lets the op after the GEMM run on the tile before it
is stored: ``bf16(residual + bf16(gate * bf16(bf16(acc) + bias)))``, the projection's deferred
bias, its gate and the residual (``fused_block.bias_gate_residual``). With a second input and
weight (``x2``, ``weight2``), ``bf16(acc)`` is first ``bf16(bf16(acc) + bf16(acc2))``: the single
block's split ``proj_out``, two GEMMs over the attention output and the MLP activation, in one
kernel.

A GEMM runs here only where ``CONFIGS`` lists it: measured equal to cuBLAS and the op after it at
every row count of its range, and faster, on ``DEVICES`` with the cuBLAS of CUDA ``CUDA``.
Everything else stays on cuBLAS.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: nothing here runs without a CUDA device
    triton = tl = None

HAS_TRITON = triton is not None

#: The CUDA release (``torch.version.cuda``, hence the cuBLAS) ``CONFIGS`` was measured against:
#: another cuBLAS may split K where this one does not.
CUDA = "12.8"
#: The devices ``CONFIGS`` was measured on (``torch.cuda.get_device_name``).
DEVICES = frozenset({"NVIDIA RTX PRO 6000 Blackwell Server Edition"})
#: ``(K, K2, N) -> ((first row, last row, config), ...)``, with ``K2`` 0 for one GEMM; a config
#: is ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``.
CONFIGS: dict[tuple[int, int, int], tuple[tuple[int, int, tuple], ...]] = {
    # attn.to_out / to_add_out (3072 -> 3072): the text stream's 512 rows (cuBLAS's tile leaves
    # most of the card idle there) and the image stream's rows from 1536.
    (3072, 0, 3072): (
        (385, 1024, (64, 64, 32, 8, 4, 3)),
        (1536, 16896, (128, 128, 32, 8, 8, 3)),
    ),
    # ff.net[2] (12288 -> 3072), the image stream from 512 to 1024 px square.
    (12288, 0, 3072): ((2781, 6912, (128, 128, 32, 8, 8, 3)),),
    # The single block's proj_out (3072 + 12288 -> 3072), from 512 to 1024 px square.
    (3072, 12288, 3072): ((2781, 6912, (128, 128, 64, 8, 8, 3)),),
}


def configs_for(device) -> dict:
    """``CONFIGS`` on a listed device with the measured cuBLAS, else nothing (every GEMM on
    cuBLAS). Called at load."""
    device = torch.device(device)
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or torch.version.cuda != CUDA
        or torch.cuda.get_device_name(device) not in DEVICES
    ):
        return {}
    return dict(CONFIGS)


def config_for(rows: int, k: int, k2: int, n: int, configs: dict):
    """The tile config for this GEMM at ``rows`` rows in ``configs`` (``configs_for``), or None."""
    for first, last, config in configs.get((k, k2, n), ()):
        if first <= rows <= last:
            return config
    return None


if HAS_TRITON:

    @triton.jit
    def _bf16(x):
        """Round fp32 to bf16 (to nearest even) and back."""
        return x.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)

    @triton.jit
    def _accumulate(x_ptr, w_ptr, rm, rn, K, stride_xm, stride_wn, BLOCK_K: tl.constexpr, acc):
        """``acc + x[rm, :] @ w[rn, :].T`` over K in order, one ``BLOCK_K`` slice at a time.
        Rows and columns past the edge (``rm``/``rn`` already clamped) are never stored."""
        rk = tl.arange(0, BLOCK_K)
        xs = x_ptr + rm[:, None] * stride_xm + rk[None, :]
        ws = w_ptr + rn[None, :] * stride_wn + rk[:, None]
        for _ in range(0, K, BLOCK_K):
            acc = tl.dot(tl.load(xs), tl.load(ws), acc)
            xs += BLOCK_K
            ws += BLOCK_K
        return acc

    # fmt: off
    @triton.jit
    def _linear_kernel(
        x_ptr, w_ptr, x2_ptr, w2_ptr, b_ptr, out_ptr, res_ptr, gate_ptr,
        M, N, K, K2, stride_xm, stride_wn, stride_x2m, stride_w2n, stride_om, stride_rm,
        rows_per_sample, gate_stride,
        DUAL: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        # fmt: on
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
        row = rm < M
        col = rn < N
        rm_in = tl.where(row, rm, 0).to(tl.int64)
        rn_in = tl.where(col, rn, 0).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc = _accumulate(x_ptr, w_ptr, rm_in, rn_in, K, stride_xm, stride_wn, BLOCK_K, acc)
        u = _bf16(acc)
        if DUAL:
            acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc2 = _accumulate(
                x2_ptr, w2_ptr, rm_in, rn_in, K2, stride_x2m, stride_w2n, BLOCK_K, acc2
            )
            u = _bf16(u + _bf16(acc2))
        bias = tl.load(b_ptr + rn, mask=col, other=0.0).to(tl.float32)[None, :]
        u = _bf16(u + bias)
        rows = rm.to(tl.int64)
        sample = rm_in // rows_per_sample  # rows past the edge read sample 0's gate
        g = tl.load(
            gate_ptr + sample[:, None] * gate_stride + rn[None, :], mask=col[None, :], other=0.0
        ).to(tl.float32)
        r = tl.load(
            res_ptr + rows[:, None] * stride_rm + rn[None, :],
            mask=row[:, None] & col[None, :],
            other=0.0,
        ).to(tl.float32)
        y = r + _bf16(g * u)
        out = out_ptr + rm.to(tl.int64)[:, None] * stride_om + rn[None, :]
        tl.store(
            out, y.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=row[:, None] & col[None, :]
        )


def _rows(t: torch.Tensor, k: int) -> torch.Tensor:
    """``t`` as ``(rows, k)`` with unit stride across ``k`` (a view where possible)."""
    t2 = t.reshape(-1, k)
    return t2 if t2.stride(-1) == 1 else t2.contiguous()


def gated_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    config: tuple[int, int, int, int, int, int],
    x2: torch.Tensor | None = None,
    weight2: torch.Tensor | None = None,
) -> torch.Tensor:
    """``bf16(residual + bf16(gate * bf16(bf16(x @ weight.T) + bias)))`` (module docstring) for
    a bf16 ``(B, S, K)`` ``x`` and ``(N, K)`` ``weight``, ``(N,)`` bias, ``(B, S, N)`` residual and
    ``(B, N)`` gate; ``x2``/``weight2`` the optional second GEMM over the same rows. ``config`` is
    ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``; both K must divide by
    BLOCK_K."""
    *lead, k = x.shape
    n = weight.shape[0]
    xr = _rows(x, k)
    m = xr.shape[0]
    bm, bn, bk, group, warps, stages = config
    dual = x2 is not None
    k2 = x2.shape[-1] if dual else 0
    if k % bk or k2 % bk:
        raise ValueError(f"K={k}, K2={k2} must be multiples of BLOCK_K={bk}")
    x2r = _rows(x2, k2) if dual else xr
    w2 = weight2 if dual else weight
    res = _rows(residual, n)
    g = gate if gate.stride(-1) == 1 else gate.contiguous()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _linear_kernel[grid](
        xr, weight, x2r, w2, bias, out, res, g,
        m, n, k, k2, xr.stride(0), weight.stride(0), x2r.stride(0), w2.stride(0), out.stride(0),
        res.stride(0), m // g.shape[0], g.stride(0),
        DUAL=dual, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )  # fmt: skip
    return out.view(*lead, n)


__all__ = ["CONFIGS", "CUDA", "DEVICES", "config_for", "configs_for", "gated_linear"]
