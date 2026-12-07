"""NKI CPU simulation of the MAGI-2 router kernel against reference.route (selection, weights)."""

import numpy as np
import pytest
import torch

pytest.importorskip("nki")

import nki  # noqa: E402

from difflet.backends.neuron.magi2.mlp import reference as ref  # noqa: E402
from difflet.backends.neuron.magi2.mlp import router_kernel as rk  # noqa: E402


def _bf16_np(t):
    import ml_dtypes

    return t.float().numpy().astype(ml_dtypes.bfloat16)


def test_pack_router_is_exact():
    g = torch.randn(3 * 256, 256, dtype=torch.float32) * 0.07
    packed = rk.pack_router(g, heads=3)
    parts = packed.float().view(3, 256, 3, 256).sum(2)
    assert torch.equal(parts, g.view(3, 256, 256).transpose(1, 2))


@pytest.mark.parametrize("heads,NR", [(2, 256)])
def test_router_matches_reference(heads, NR):
    dims = ref.MoEDims(hidden=heads * 256, heads=heads, experts=256, ranks=1)
    gen = torch.Generator().manual_seed(11)
    xs = (torch.randn(NR, heads * 256, generator=gen)).to(torch.bfloat16)
    gate = torch.randn(heads * 256, 256, generator=gen) * (256 ** -0.5) * 2.0
    bias = torch.randn(heads * 256, generator=gen) * 0.1
    w_d, i8, w8 = nki.simulate(rk.router_entry)(_bf16_np(xs), _bf16_np(rk.pack_router(gate, heads)).astype(
        _bf16_np(xs).dtype), bias.numpy())
    w_d = torch.from_numpy(np.asarray(w_d).astype(np.float32)).view(NR, heads, 256)
    i8 = torch.from_numpy(np.asarray(i8).astype(np.int64))
    w8 = torch.from_numpy(np.asarray(w8).astype(np.float32))
    probs, idx = ref.route(xs.view(NR, heads, 256), gate, bias, dims)  # [h, T, k]
    dense = torch.zeros(heads, NR, 256).scatter_(-1, idx, probs)
    # same selected set for every (row, head); weights equal to fp32 rounding, bf16 dense equal to bf16 rounding
    assert torch.equal((w_d.transpose(0, 1) != 0), dense != 0)
    assert torch.allclose(w_d.transpose(0, 1), dense.to(torch.bfloat16).float(), rtol=8e-3, atol=0)
    got_sets = torch.zeros(NR, heads, 256).scatter_(-1, i8[..., :6], w8[..., :6])
    assert torch.allclose(got_sets.transpose(0, 1), dense, rtol=1e-5, atol=1e-6)
    assert (w8[..., 6:] == 0).all()
