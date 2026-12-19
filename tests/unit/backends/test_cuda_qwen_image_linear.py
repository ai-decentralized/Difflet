"""Qwen-Image's Triton GEMMs against cuBLAS and the ops after it, bit for bit.

The routing test runs on any host. The kernel tests need ``DIFFLET_BACKEND=cuda``, Triton and a
CUDA device (the epilogue's inline PTX does not run in Triton's interpreter): each epilogue on
each listed config, and the tanh GELU on every bf16 value, equal ``F.linear`` and PyTorch's
ops.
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


def test_one_row_and_unlisted_gemms_stay_on_cublas(qlinear, monkeypatch):
    config = (128, 128, 64, 8, 8, 3)
    monkeypatch.setattr(
        qlinear, "CONFIGS", {("image", 64, 32, 0): config, ("text", 64, 32, 0): config}
    )
    assert qlinear.config_for(4096, 64, 32, 0) == config
    assert qlinear.config_for(256, 64, 32, 0) == config
    assert qlinear.config_for(255, 64, 32, 0) == config  # the text entry
    assert qlinear.config_for(1, 64, 32, 0) is None
    assert qlinear.config_for(4096, 64, 32, 1) is None
    assert qlinear.config_for(4096, 128, 32, 0) is None


def _reference(x, weight, bias, epilogue, residual=None, gate=None):
    y = F.linear(x, weight, bias)
    if epilogue == 1:
        return F.gelu(y, approximate="tanh")
    if epilogue == 2:
        return residual + gate.unsqueeze(1) * y
    return y


def _configs(qlinear):
    listed = sorted(set(qlinear.CONFIGS.values()))
    return listed or [(128, 128, 64, 8, 8, 3)]


@on_cuda
@pytest.mark.parametrize("epilogue", [0, 1, 2])
@pytest.mark.parametrize(("batch", "rows"), [(1, 4096), (1, 15), (2, 77), (1, 1000)])
def test_each_epilogue_equals_cublas_and_the_op_after_it(qlinear, epilogue, batch, rows):
    k, n = 3072, 1536
    x = torch.randn(batch, rows, k, dtype=BF16, device="cuda")
    weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
    bias = torch.randn(n, dtype=BF16, device="cuda")
    residual = torch.randn(batch, rows, n, dtype=BF16, device="cuda")
    # A chunk of a wider modulation, as the block's gates are.
    gate = torch.randn(batch, 3 * n, dtype=BF16, device="cuda")[:, n : 2 * n]
    want = _reference(x, weight, bias, epilogue, residual, gate)
    for config in _configs(qlinear):
        got = qlinear.linear(
            x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=config
        )
        assert torch.equal(got, want), config


@on_cuda
def test_the_listed_configs_equal_cublas_at_qwen_image_shapes(qlinear):
    for (rows, k, n, epilogue), config in qlinear.CONFIGS.items():
        m = 4096 if rows == "image" else 77
        x = torch.randn(1, m, k, dtype=BF16, device="cuda")
        weight = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5
        bias = torch.randn(n, dtype=BF16, device="cuda")
        residual = torch.randn(1, m, n, dtype=BF16, device="cuda")
        gate = torch.randn(1, n, dtype=BF16, device="cuda")
        want = _reference(x, weight, bias, epilogue, residual, gate)
        got = qlinear.linear(
            x, weight, bias, epilogue=epilogue, residual=residual, gate=gate, config=config
        )
        assert torch.equal(got, want), (rows, k, n, epilogue)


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
