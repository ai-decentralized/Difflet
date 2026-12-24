"""Qwen-Image's Triton GEMMs against cuBLAS and the ops after it.

The routing and split-tail arithmetic tests run on any host. The kernel tests need
``DIFFLET_BACKEND=cuda``, Triton and a CUDA device (the epilogue's inline PTX does not run in
Triton's interpreter): each epilogue on each whole-tile config, each listed whole-tile GEMM over
its row range on the device it was measured on, and the tanh GELU on every bf16 value, equal
``F.linear`` and PyTorch's ops bit for bit; a split tail leaves every whole tile equal, keeps the
tail tiles as close to the FP32 product as cuBLAS is, and gives the same bits on every run.
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16

on_cuda = pytest.mark.skipif(
    os.environ.get("DIFFLET_BACKEND") != "cuda"
    or importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available(),
    reason="needs DIFFLET_BACKEND=cuda, Triton and a CUDA device",
)


@pytest.fixture
def qlinear():
    from difflet.backends.cuda.qwen_image import linear

    torch.manual_seed(0)
    return linear


def test_a_gemm_runs_here_only_when_listed_at_its_row_count_on_the_device(qlinear, monkeypatch):
    small, big = (16, 128, 64, 1, 4, 3, 188, 8), (128, 128, 64, 8, 8, 3)
    configs = {(64, 32, 0): ((1, small), (257, qlinear.CUBLAS), (769, big))}
    assert qlinear.config_for(1, 64, 32, 0, configs) == small
    assert qlinear.config_for(256, 64, 32, 0, configs) == small
    assert qlinear.config_for(257, 64, 32, 0, configs) == qlinear.CUBLAS
    assert qlinear.config_for(769, 64, 32, 0, configs) == big
    assert qlinear.config_for(qlinear.MAX_ROWS, 64, 32, 0, configs) == big
    assert qlinear.config_for(qlinear.MAX_ROWS + 1, 64, 32, 0, configs) is None
    assert qlinear.config_for(4096, 64, 32, 1, configs) is None
    assert qlinear.config_for(4096, 128, 32, 0, configs) is None
    assert qlinear.config_for(768, 64, 32, 0, {(64, 32, 0): ((769, big),)}) is None
    assert qlinear.configs_for(torch.device("cpu")) == {}
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "another GPU")
    assert qlinear.configs_for(torch.device("cuda")) == {}
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: qlinear.DEVICE)
    want = qlinear.CONFIGS if qlinear.HAS_TRITON else {}
    assert qlinear.configs_for(torch.device("cuda")) == want


@pytest.mark.parametrize(
    ("tiles", "iters", "slots", "max_split", "want"),
    [
        (768, 48, 188, 16, (752, 10, 5)),  # 16 tiles left over share the fifth wave
        (752, 48, 188, 16, (752, 1, 48)),  # whole waves only
        (24, 192, 376, 16, (0, 15, 13)),  # fewer tiles than slots: every tile split
        (370, 48, 188, 16, (370, 1, 48)),  # 182 left over: no room to split
        (768, 48, 0, 16, (768, 1, 48)),  # no slots given
        (25, 3, 188, 16, (0, 3, 1)),  # at most one part per K step
    ],
)
def test_the_split_tail_covers_k_once_and_fills_the_last_wave(
    qlinear, tiles, iters, slots, max_split, want
):
    full, parts, chunk = qlinear.split_tail(tiles, iters, slots, max_split)
    assert (full, parts, chunk) == want
    assert parts * chunk >= iters and (parts - 1) * chunk < iters
    if parts > 1:
        assert (tiles - full) * parts <= max(slots, tiles - full)


def _reference(x, weight, bias, epilogue, residual=None, gate=None):
    return _after(F.linear(x, weight, bias), epilogue, residual, gate)


def _after(y, epilogue, residual=None, gate=None):
    """The op after a GEMM's bf16 output ``y``, as the modeling runs it."""
    if epilogue == 1:
        return F.gelu(y, approximate="tanh")
    if epilogue == 2:
        return residual + gate.unsqueeze(1) * y
    return y


def _listed(qlinear):
    """``(K, N, epilogue, fewest rows, most rows, config)`` for each listed Triton range."""
    out = []
    for (k, n, epilogue), ranges in qlinear.CONFIGS.items():
        for i, (fewest, config) in enumerate(ranges):
            most = ranges[i + 1][0] - 1 if i + 1 < len(ranges) else qlinear.MAX_ROWS
            if config not in (qlinear.CUBLAS, None):
                out.append((k, n, epilogue, fewest, most, config))
    return out


def _configs(qlinear):
    listed = sorted({c[:6] for *_, c in _listed(qlinear)})
    return listed or [(128, 128, 64, 8, 8, 3)]


@on_cuda
@pytest.mark.parametrize("epilogue", [0, 1, 2])
@pytest.mark.parametrize(("batch", "rows"), [(1, 4096), (1, 15), (2, 77), (1, 1000)])
def test_each_epilogue_equals_the_op_after_the_plain_gemm(qlinear, epilogue, batch, rows):
    # The epilogue's rounding points are the ops' after it, bit for bit, whatever order the
    # GEMM adds in (Triton's code for a tile shape can change it from one Triton to the next:
    # the GEMM's sums are bounded by the listed-GEMM test).
    k, n = 3072, 1536
    x = torch.randn(batch, rows, k, dtype=BF16, device="cuda")
    weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
    bias = torch.randn(n, dtype=BF16, device="cuda")
    residual = torch.randn(batch, rows, n, dtype=BF16, device="cuda")
    # A chunk of a wider modulation, as the block's gates are.
    gate = torch.randn(batch, 3 * n, dtype=BF16, device="cuda")[:, n : 2 * n]
    for config in _configs(qlinear) + [(128, 128, 64, 8, 4, 3, 188, 4)]:
        plain = qlinear.linear(x, weight, bias, config=config)
        want = _after(plain, epilogue, residual, gate)
        got = qlinear.linear(
            x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=config
        )
        assert torch.equal(got, want), config


@on_cuda
def test_the_listed_gemms_are_as_close_as_cublas_over_their_rows_on_the_device(qlinear):
    # Where cuBLAS splits K (the text stream's rows on the 12288-deep projection), or the config
    # splits its tail, the sums run in another order than cuBLAS's: no further from the exact
    # product than cuBLAS's, at every range's edges.
    if torch.cuda.get_device_name() != qlinear.DEVICE:
        pytest.skip(f"CONFIGS was measured on {qlinear.DEVICE}")
    for k, n, epilogue, fewest, most, config in _listed(qlinear):
        weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
        bias = torch.randn(n, dtype=BF16, device="cuda")
        gate = torch.randn(1, n, dtype=BF16, device="cuda")
        for m in sorted({fewest, fewest + 1, min(most, 1000), min(most, 4096), most}):
            x = torch.randn(1, m, k, dtype=BF16, device="cuda")
            residual = torch.randn(1, m, n, dtype=BF16, device="cuda")
            want = _reference(x, weight, bias, epilogue, residual, gate)
            got = qlinear.linear(
                x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=config
            )
            exact = _reference(
                x.double(), weight.double(), bias.double(), epilogue, residual.double(),
                gate.double(),
            )  # fmt: skip
            assert _rel(got, exact) <= 1.02 * _rel(want, exact) + 1e-6, (k, n, epilogue, m)


def _rel(got, exact):
    return float((got.double() - exact).norm() / exact.norm())


def _tail_mask(m, n, config, full):
    """Which outputs the split tail computes: the tiles from ``full`` on, in the kernel's order."""
    bm, bn, _, group = config[:4]
    num_m, num_n = -(-m // bm), -(-n // bn)
    mask = torch.zeros(m, n, dtype=torch.bool)
    for tile in range(full, num_m * num_n):
        first = (tile // (group * num_n)) * group
        size = min(num_m - first, group)
        pm = first + (tile % (group * num_n)) % size
        pn = (tile % (group * num_n)) // size
        mask[pm * bm : (pm + 1) * bm, pn * bn : (pn + 1) * bn] = True
    return mask


@on_cuda
@pytest.mark.parametrize("epilogue", [0, 1, 2])
@pytest.mark.parametrize(
    ("rows", "k", "n", "config"),
    [
        (4096, 3072, 3072, (128, 128, 64, 8, 8, 3, 188, 16)),
        (4096, 12288, 3072, (64, 128, 64, 8, 4, 2, 376, 16)),
        (15, 12288, 3072, (16, 128, 64, 1, 4, 3, 188, 16)),
        (4096, 3072, 9216, (128, 256, 32, 8, 8, 3, 188, 16)),
    ],
)
def test_a_split_tail_keeps_whole_tiles_exact_and_its_bits_stable(
    qlinear, epilogue, rows, k, n, config
):
    x = torch.randn(1, rows, k, dtype=BF16, device="cuda")
    weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
    bias = torch.randn(n, dtype=BF16, device="cuda")
    residual = torch.randn(1, rows, n, dtype=BF16, device="cuda")
    gate = torch.randn(1, n, dtype=BF16, device="cuda")
    run = lambda cfg: qlinear.linear(  # noqa: E731
        x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=cfg
    )
    whole, split = run(config[:6]), run(config)
    tiles = -(-rows // config[0]) * -(-n // config[1])
    full, parts, _ = qlinear.split_tail(tiles, k // config[2], *config[6:])
    assert parts > 1
    tail = _tail_mask(rows, n, config, full).cuda()[None]
    assert torch.equal(split[~tail], whole[~tail])
    exact = _reference(
        x.double(), weight.double(), bias.double(), epilogue, residual.double(), gate.double()
    )
    assert _rel(split[tail], exact[tail]) <= 1.02 * _rel(whole[tail], exact[tail]) + 1e-6
    for _ in range(50):
        assert torch.equal(run(config), split)


@on_cuda
def test_the_gelu_epilogue_matches_pytorch_on_every_bf16_value(qlinear):
    # x = I, so each output is bf16(W[j, i] + 0): every finite bf16 value reaches the epilogue.
    values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(BF16).cuda()
    values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
    k = 256
    x = torch.eye(k, dtype=BF16, device="cuda")
    weight = values.view(-1, k)  # (256, 256): N rows of K
    bias = torch.zeros(weight.shape[0], dtype=BF16, device="cuda")
    want = F.gelu(F.linear(x, weight, bias), approximate="tanh")
    got = qlinear.linear(x, weight, bias, epilogue=qlinear.EPI_GELU, config=(64, 64, 64, 8, 4, 3))
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@on_cuda
@pytest.mark.parametrize(("batch", "rows"), [(1, 15), (2, 15), (1, 1), (2, 17)])
def test_the_gated_epilogue_on_a_partial_last_tile_reads_only_its_samples_gates(
    qlinear, batch, rows
):
    # The last 16-row tile's rows past the edge would read the gate of sample `batch`, past the
    # gate's allocation (it faults when the gate ends a mapped block; compute-sanitizer's memcheck
    # reports it): the gate is the last columns of a (batch, 6 * n) modulation, as in the blocks.
    k, n = 3072, 3072
    x = torch.randn(batch, rows, k, dtype=BF16, device="cuda")
    weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
    bias = torch.randn(n, dtype=BF16, device="cuda")
    residual = torch.randn(batch, rows, n, dtype=BF16, device="cuda")
    gate = torch.randn(batch, 6 * n, dtype=BF16, device="cuda")[:, -n:]
    got = qlinear.linear(
        x, weight, bias, epilogue=qlinear.EPI_GATED, residual=residual, gate=gate,
        config=(16, 32, 64, 1, 2, 3),
    )  # fmt: skip
    torch.cuda.synchronize()
    want = _reference(
        x.double(), weight.double(), bias.double(), 2, residual.double(), gate.double()
    )
    assert _rel(got, want) < 1e-2
