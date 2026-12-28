"""LTX-2's one-pass block RMSNorm against diffusers' stock forward, bit for bit.

The wiring tests run on any host: which norms ``install_block_norms`` routes, which calls the
kernel covers, and that an uncovered call keeps diffusers' forward. The kernel tests need
``DIFFLET_BACKEND=cuda``, Triton and a CUDA device (the kernel's inline PTX does not run in
Triton's interpreter): at LTX-2's video and audio shapes the kernel, and compile_policy's opaque
operator that compiled blocks call, equal the stock forward bit for bit.
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch
from diffusers.models.normalization import RMSNorm

from difflet.backends.cuda.ltx_2 import block_norm

BF16 = torch.bfloat16

on_cuda = pytest.mark.skipif(
    os.environ.get("DIFFLET_BACKEND") != "cuda"
    or importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available(),
    reason="needs DIFFLET_BACKEND=cuda, Triton and a CUDA device",
)


def test_only_stock_unlearned_one_dimensional_norms_are_routed():
    class Custom(RMSNorm):
        def forward(self, x):
            return super().forward(x) + 1

    unlearned = RMSNorm(32, eps=1e-6, elementwise_affine=False)
    learned = RMSNorm(32, eps=1e-6, elementwise_affine=True)
    custom = Custom(32, eps=1e-6, elementwise_affine=False)
    wide = RMSNorm((2, 32), eps=1e-6, elementwise_affine=False)
    native = torch.nn.RMSNorm(32)
    root = torch.nn.ModuleList([unlearned, learned, custom, wide, native])
    assert block_norm.install_block_norms(root) == 1
    assert "forward" in vars(unlearned)
    assert not any("forward" in vars(m) for m in (learned, custom, wide, native))


@pytest.mark.parametrize("dtype", [BF16, torch.float32])
def test_uncovered_calls_keep_the_stock_forward(dtype):
    norm = RMSNorm(32, eps=1e-6, elementwise_affine=False)
    x = torch.randn(4, 20, 32, dtype=dtype)
    expected = norm(x)
    block_norm.install_block_norms(norm)
    assert not block_norm.supports(x)  # CPU tensor, unsupported width
    actual = norm(x)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)


def test_supports_only_what_the_kernel_reproduces(monkeypatch):
    class FakeCuda:
        """Shape, dtype and layout of a tensor, reported as a CUDA tensor."""

        def __init__(self, shape, dtype=BF16, contiguous=True):
            self.shape, self.dtype, self.is_cuda = torch.Size(shape), dtype, True
            self._contiguous = contiguous

        def dim(self):
            return len(self.shape)

        def numel(self):
            return self.shape.numel()

        def is_contiguous(self):
            return self._contiguous

    monkeypatch.setattr(block_norm, "HAS_TRITON", True)
    assert block_norm.supports(FakeCuda((2, 6144, 4096)))
    assert block_norm.supports(FakeCuda((2, 126, 2048)))
    assert block_norm.supports(FakeCuda((16, 4096)))
    assert not block_norm.supports(FakeCuda((15, 4096)))  # fewer rows: another summation order
    assert not block_norm.supports(FakeCuda((64, 8192)))  # a row split across warps
    assert not block_norm.supports(FakeCuda((64, 3072)))  # not a power of two
    assert not block_norm.supports(FakeCuda((64, 1024)))  # no LTX-2 block norm has this width
    assert not block_norm.supports(FakeCuda((64, 4096), dtype=torch.float16))
    assert not block_norm.supports(FakeCuda((64, 4096), contiguous=False))
    assert not block_norm.supports(FakeCuda((64, 4096)), weight=torch.ones(4096))
    monkeypatch.setattr(block_norm, "HAS_TRITON", False)
    assert not block_norm.supports(FakeCuda((2, 6144, 4096)))


@pytest.mark.parametrize("compiled", [False, True])
def test_eager_component_routes_block_norms_on_cuda_only(compiled):
    from difflet.backends.cuda.ltx_2.dit_config import Ltx2DiTConfig
    from difflet.backends.cuda.ltx_2.transformer import CudaLtx2TransformerApplication

    app = CudaLtx2TransformerApplication(
        model_path="unused", config=Ltx2DiTConfig(), device="cpu", torch_compile=compiled
    )
    norm = RMSNorm(4096, eps=1e-6, elementwise_affine=False)
    app.apply_load_time_swaps(norm)
    # On the CPU only the compiled policy's operator is installed (it falls back to stock).
    assert ("forward" in vars(norm)) == compiled
    app.device = torch.device("cuda")
    norm = RMSNorm(4096, eps=1e-6, elementwise_affine=False)
    app.apply_load_time_swaps(torch.nn.ModuleDict({"transformer": norm}))
    assert "forward" in vars(norm)
    if not compiled:
        assert norm.forward.__func__ is block_norm._forward


def _activations(shape, scale, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(shape, device="cuda", generator=generator) * scale
    x[..., :8] *= 40  # a few large channels, as residual streams carry
    x.view(-1, shape[-1])[::97] *= 25  # and a few large rows
    return x.to(BF16)


@on_cuda
@pytest.mark.parametrize("shape", [(2, 6144, 4096), (1, 6144, 4096), (2, 126, 2048), (16, 4096)])
@pytest.mark.parametrize("scale", [0.01, 1.0, 30.0, 1000.0])
def test_kernel_equals_the_stock_forward(shape, scale):
    norm = RMSNorm(shape[-1], eps=1e-6, elementwise_affine=False).cuda()
    x = _activations(shape, scale, seed=len(shape) + int(scale * 100))
    assert block_norm.supports(x)
    expected = RMSNorm.forward(norm, x)
    actual = block_norm.rms_norm(x, norm.eps)
    assert actual.dtype == BF16 and actual.is_contiguous()
    assert torch.equal(actual, expected)
    block_norm.install_block_norms(norm)
    assert torch.equal(norm(x), expected)


@on_cuda
def test_compiled_blocks_operator_equals_the_stock_forward():
    from difflet.backends.cuda.ltx_2.compile_policy import preserve_native_rms_norm

    norm = RMSNorm(4096, eps=1e-6, elementwise_affine=False).cuda()
    x = _activations((2, 6144, 4096), 30.0, seed=7)
    expected = RMSNorm.forward(norm, x)
    preserve_native_rms_norm(norm)
    assert torch.equal(norm(x), expected)
    compiled = torch.compile(norm, options={"emulate_precision_casts": True})
    assert torch.equal(compiled(x), expected)
