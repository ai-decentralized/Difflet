"""Triton GEMMs for Qwen-Image's CUDA blocks, with fused epilogues and a split tail.

A bf16 ``F.linear`` with bias on a CUDA device runs a cuBLASLt kernel that multiplies on the
tensor cores with ``mma.sync.m16n8k16`` and keeps one FP32 accumulator per output element, adding
the 16-wide slices of K to it in order, then adds the bias in FP32 and rounds once to bf16, unless
its heuristics split K over several thread blocks. ``linear`` does the same arithmetic in the
same order, so a config of six fields equals cuBLAS bit for bit wherever cuBLAS does not split K,
whatever the tile shape. That leaves the tile shape free and lets the next elementwise op run on
the tile before it is stored:

- ``EPI_BIAS``: ``bf16(acc + bias)``, the plain linear.
- ``EPI_GELU``: ``gelu_tanh(bf16(acc + bias))`` with PyTorch's CUDA formula (``_gelu_tanh``).
- ``EPI_GATED``: ``bf16(residual + bf16(gate * bf16(acc + bias)))``, the block's gated residual.

A config of eight fields also fills the last, partial wave of output tiles: the tiles left over
after the whole waves split K over the idle SMs, and the last part of each tile to finish adds
the FP32 partials in a fixed order (``split_tail``). That changes the order of the additions, so
those tiles are not cuBLAS's bit for bit; they are as close to the exact product as cuBLAS's
(``tests/unit/backends/test_cuda_qwen_image_linear.py``), and the result is the same on every run.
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
#: A listed config that runs cuBLAS: on the packed weight for q/k/v, else the separate kernel.
CUBLAS: tuple[int, ...] = ()
#: The Qwen-Image GEMMs that run here, ``(K, N, epilogue) -> (fewest rows, config)`` ranges: the
#: config is ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``, then for a split
#: tail ``(slots, max_split)``; ``CUBLAS`` runs cuBLAS, None the modeling's GEMM and op. Each was
#: the fastest at 1024x1024 measured inside the DiT forward on ``DEVICE`` (the card runs at its
#: power limit there, so a GEMM timed alone ranks the configs differently): the text stream's
#: rows (the first range) and the image stream's 4096 (the second).
CONFIGS: dict[tuple[int, int, int], tuple[tuple[int, tuple[int, ...] | None], ...]] = {
    (3072, 9216, EPI_BIAS): ((1, CUBLAS), (256, (128, 256, 32, 8, 8, 3, 188, 4))),  # q/k/v
    (3072, 3072, EPI_GATED): (  # the attention's output projection
        (1, (16, 32, 256, 1, 2, 4)),
        (256, (128, 128, 64, 8, 8, 3, 188, 4)),
    ),
    (3072, 12288, EPI_GELU): ((1, None), (256, (128, 256, 32, 8, 8, 4, 188, 4))),  # MLP in
    (12288, 3072, EPI_GATED): (  # the MLP's output projection
        (1, (16, 32, 64, 1, 2, 3)),
        (256, (128, 128, 64, 8, 4, 3, 188, 8)),
    ),
}


def configs_for(device: torch.device) -> dict:
    """``CONFIGS`` on ``DEVICE``, else nothing (every GEMM on cuBLAS). Called once at load."""
    device = torch.device(device)
    if not HAS_TRITON or device.type != "cuda" or torch.cuda.get_device_name(device) != DEVICE:
        return {}
    return dict(CONFIGS)


def config_for(rows: int, k: int, n: int, epilogue: int, configs: dict):
    """The config for a GEMM of ``rows`` rows in ``configs`` (``configs_for``): each entry lists
    ``(fewest rows, config)`` ranges in rising order and the last range starting at or below
    ``rows`` applies. None when nothing applies: the GEMM runs as the modeling runs it."""
    ranges = configs.get((k, n, epilogue))
    if not ranges or rows > MAX_ROWS:
        return None
    found = None
    for fewest, config in ranges:
        if rows >= fewest:
            found = config
    return found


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
    def _finish(
        acc, rm, rn, b_ptr, out_ptr, res_ptr, gate_ptr, M, N, stride_om, stride_rm,
        rows_per_sample, gate_stride, EPILOGUE: tl.constexpr, GELU_VARIANT: tl.constexpr,
    ):  # fmt: skip
        """Bias, the epilogue and the store of an FP32 tile ``acc`` at rows ``rm``, columns ``rn``."""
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
            # Rows past the edge would read a sample past the gate's last: masked like the store.
            g = tl.load(
                gate_ptr + sample[:, None] * gate_stride + rn[None, :],
                mask=row[:, None] & col[None, :],
                other=0.0,
            )
            # Scalar PTX: on the split tail's tiles ptxas otherwise contracts the product and
            # the residual's sum into an FMA across the rounding between them.
            gu = _fmul(g.to(tl.float32), y.to(tl.float32)).to(
                tl.bfloat16, fp_downcast_rounding="rtne"
            )
            r = tl.load(
                res_ptr + rows[:, None] * stride_rm + rn[None, :],
                mask=row[:, None] & col[None, :],
                other=0.0,
            )
            y = _fadd(r.to(tl.float32), gu.to(tl.float32)).to(
                tl.bfloat16, fp_downcast_rounding="rtne"
            )
        out = out_ptr + rm.to(tl.int64)[:, None] * stride_om + rn[None, :]
        tl.store(out, y, mask=row[:, None] & col[None, :])

    @triton.jit
    def _linear_kernel(
        x_ptr, w_ptr, b_ptr, out_ptr, res_ptr, gate_ptr, part_ptr, count_ptr,
        M, N, K, stride_xm, stride_wn, stride_om, stride_rm, rows_per_sample, gate_stride,
        full_tiles, split, chunk,
        EPILOGUE: tl.constexpr, GELU_VARIANT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
        TAIL: tl.constexpr, SUB_N: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        iters = K // BLOCK_K
        if TAIL:
            # Programs past ``full_tiles`` share the last tiles: ``split`` programs a tile, each
            # over ``chunk`` steps of K.
            in_tail = pid >= full_tiles
            q = tl.maximum(pid - full_tiles, 0)
            tile = tl.where(in_tail, full_tiles + q // split, pid)
            part = q % split
            k_lo = tl.where(in_tail, part * chunk, 0)
            k_hi = tl.where(in_tail, tl.minimum(k_lo + chunk, iters), iters)
        else:
            tile = pid
            k_lo = 0
            k_hi = iters
        num_m = tl.cdiv(M, BLOCK_M)
        num_n = tl.cdiv(N, BLOCK_N)
        per_group = GROUP_M * num_n
        first_m = (tile // per_group) * GROUP_M
        size_m = min(num_m - first_m, GROUP_M)
        pid_m = first_m + (tile % per_group) % size_m
        pid_n = (tile % per_group) // size_m
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        # Rows and columns past the edge read row or column 0 and are never stored: no masks in
        # the loop.
        rm_in = tl.where(rm < M, rm, 0).to(tl.int64)
        rn_in = tl.where(rn < N, rn, 0).to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if TAIL:
            xs = x_ptr + rm_in[:, None] * stride_xm + (k_lo * BLOCK_K + rk)[None, :]
            ws = w_ptr + rn_in[None, :] * stride_wn + (k_lo * BLOCK_K + rk)[:, None]
            for _ in range(k_lo, k_hi):
                acc = tl.dot(tl.load(xs), tl.load(ws), acc)
                xs += BLOCK_K
                ws += BLOCK_K
        else:
            xs = x_ptr + rm_in[:, None] * stride_xm + rk[None, :]
            ws = w_ptr + rn_in[None, :] * stride_wn + rk[:, None]
            for _ in range(0, K, BLOCK_K):
                acc = tl.dot(tl.load(xs), tl.load(ws), acc)
                xs += BLOCK_K
                ws += BLOCK_K
        if TAIL:
            if pid >= full_tiles:
                # Store this part's FP32 sum; the tile's last part to finish adds the parts in
                # order (part 0 first, whichever finished last) and runs the epilogue.
                slot = tile - full_tiles
                local = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
                base = part_ptr + (slot * split).to(tl.int64) * (BLOCK_M * BLOCK_N)
                tl.store(base + part * (BLOCK_M * BLOCK_N) + local, acc, cache_modifier=".cg")
                tl.debug_barrier()
                done = tl.atomic_add(count_ptr + slot, 1, sem="acq_rel", scope="gpu")
                if done == split - 1:
                    tl.debug_barrier()
                    for c in tl.static_range(BLOCK_N // SUB_N):
                        cols = c * SUB_N + tl.arange(0, SUB_N)
                        sub = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + cols[None, :]
                        total = tl.load(base + sub, cache_modifier=".cg")
                        for j in range(1, split):
                            total += tl.load(
                                base + j * (BLOCK_M * BLOCK_N) + sub, cache_modifier=".cg"
                            )
                        _finish(
                            total, rm, pid_n * BLOCK_N + cols, b_ptr, out_ptr, res_ptr, gate_ptr,
                            M, N, stride_om, stride_rm, rows_per_sample, gate_stride, EPILOGUE,
                            GELU_VARIANT,
                        )  # fmt: skip
                    tl.atomic_xchg(count_ptr + slot, 0, sem="relaxed", scope="gpu")
            else:
                _finish(
                    acc, rm, rn, b_ptr, out_ptr, res_ptr, gate_ptr, M, N, stride_om, stride_rm,
                    rows_per_sample, gate_stride, EPILOGUE, GELU_VARIANT,
                )  # fmt: skip
        else:
            _finish(
                acc, rm, rn, b_ptr, out_ptr, res_ptr, gate_ptr, M, N, stride_om, stride_rm,
                rows_per_sample, gate_stride, EPILOGUE, GELU_VARIANT,
            )  # fmt: skip


_COUNTS: dict[tuple[int, int], torch.Tensor] = {}


def _counts(device: torch.device, n: int) -> torch.Tensor:
    """Zeroed per-tile counters for the split tail, kept per device and stream: each tile's last
    part sets its counter back to zero, so they stay zeroed between launches on the stream, and
    launches on two streams at once never share them."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, torch.cuda.current_stream(index).stream_id)
    counts = _COUNTS.get(key)
    if counts is None or counts.numel() < n:
        counts = torch.zeros(max(n, 1024), dtype=torch.int32, device=device)
        _COUNTS[key] = counts
    return counts


def split_tail(tiles: int, iters: int, slots: int, max_split: int) -> tuple[int, int, int]:
    """``(full tiles, parts per tail tile, K steps per part)`` for ``tiles`` output tiles of
    ``iters`` K steps on ``slots`` concurrent programs: the whole waves of tiles run as they are
    and the tiles left over share the next wave, split along K. ``(tiles, 1, iters)`` when nothing
    is left over or splitting would not help."""
    tail = tiles % slots if slots > 0 else 0
    if tail == 0:
        return tiles, 1, iters
    parts = min(max_split, slots // tail, iters)
    if parts < 2:
        return tiles, 1, iters
    chunk = -(-iters // parts)
    return tiles - tail, -(-iters // chunk), chunk


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    epilogue: int = EPI_BIAS,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    config: tuple[int, ...] = (128, 128, 64, 8, 8, 3),
    gelu_variant: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x @ weight.T + bias`` (bf16, ``(..., K)`` by ``(N, K)``) and the epilogue; ``config`` is
    ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)``, optionally followed by
    ``(slots, max_split)`` for the split tail (``split_tail``); ``K`` must divide by BLOCK_K. ``residual`` is ``(B, S, N)`` and
    ``gate`` ``(B, N)`` for ``EPI_GATED``."""
    *lead, k = x.shape
    n = weight.shape[0]
    x2 = x.reshape(-1, k)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    bm, bn, bk, group, warps, stages = config[:6]
    slots, max_split = config[6:8] if len(config) > 6 else (0, 1)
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
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    iters = k // bk
    full, split, chunk = tiles, 1, iters
    if max_split > 1:
        full, split, chunk = split_tail(tiles, iters, slots, max_split)
    parts = counts = out
    if split > 1:
        parts = torch.empty((tiles - full) * split * bm * bn, dtype=torch.float32, device=x.device)
        counts = _counts(x.device, tiles - full)
    grid = (full + (tiles - full) * split,)
    _linear_kernel[grid](
        x2, weight, bias, out, res2, gate2, parts, counts,
        m, n, k, x2.stride(0), weight.stride(0), out.stride(0), stride_rm, rows_per_sample,
        gate_stride, full, split, chunk,
        EPILOGUE=epilogue, GELU_VARIANT=gelu_variant,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group, TAIL=split > 1,
        SUB_N=min(bn, 64),
        num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out.view(*lead, n)
