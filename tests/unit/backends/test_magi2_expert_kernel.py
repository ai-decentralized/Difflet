"""NKI CPU simulation of the MAGI-2 routed-expert FFN kernel against the torch reference (kernel numerics:
bf16 operands, fp32 accumulation and SwiGLU7, bf16 hidden)."""

import numpy as np
import pytest
import torch

pytest.importorskip("nki")

import nki  # noqa: E402

from difflet.backends.neuron.magi2.mlp import expert_kernel as ek  # noqa: E402
from difflet.backends.neuron.magi2.mlp import reference as ref  # noqa: E402


def _bf16_np(t: torch.Tensor):
    import ml_dtypes

    return t.float().numpy().astype(ml_dtypes.bfloat16)


@pytest.mark.parametrize("M,act", [(1, "gelu"), (2, "sigmoid"), (4, "gelu")])
def test_expert_ffn_matches_reference(M, act):
    g = torch.Generator().manual_seed(M)
    NT = 128 * M
    x = (torch.randn(NT, 256, generator=g) * 1.5).to(torch.bfloat16)
    wg = (torch.randn(256, 1280, generator=g) * 0.12).to(torch.bfloat16)  # wide g range: exercises the clamps
    wu = (torch.randn(256, 1280, generator=g) * 0.12).to(torch.bfloat16)
    wd = (torch.randn(1280, 256, generator=g) * 0.03).to(torch.bfloat16)
    scale = torch.rand(NT, generator=g)
    scale[5] = 0.0
    out = nki.simulate(ek.expert_ffn_entry)(_bf16_np(x), _bf16_np(wg), _bf16_np(wu), _bf16_np(wd),
                                            scale.numpy(), act=act)
    w = ref.MoEWeights(*([None] * 3), w_gate=wg[None], w_up=wu[None], w_down=wd[None],
                       **{k: None for k in ("merge", "shared_fc1", "shared_fc2", "msse_fc1", "msse_fc2")})
    expect = ref.expert_f32(x, 0, w) * scale[:, None]
    assert ((x.float() @ wg.float()) > 7).any() and ((x.float() @ wu.float()).abs() > 7).any()  # clamps exercised
    for p in range(np.asarray(out).shape[0]):
        got = torch.from_numpy(np.asarray(out)[p].astype(np.float32))
        rel = ((got - expect).norm() / expect.norm()).item()
        assert rel < 2e-3, (p, rel)
