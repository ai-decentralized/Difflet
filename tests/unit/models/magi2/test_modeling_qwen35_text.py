"""MAGI-2's device formulation of Qwen3.5's Gated DeltaNet vs transformers (CPU)."""

import pytest

torch = pytest.importorskip("torch")

from difflet.models.magi2.modeling_qwen35_text import (  # noqa: E402
    chunk_gated_delta_rule,
    unit_lower_inverse,
)


def _system(keys: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    keys = keys / keys.norm(dim=-1, keepdim=True)
    return ((beta[..., None] * keys) @ keys.transpose(-1, -2)).tril(-1)


@pytest.mark.parametrize("kind", ["random", "near_parallel", "alternating"])
def test_unit_lower_inverse_is_stable(kind):
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(4, 1, 32, generator=gen)
    noise = 0.05 * torch.randn(4, 64, 32, generator=gen)
    if kind == "random":
        keys = torch.randn(4, 64, 32, generator=gen)
    elif kind == "near_parallel":
        keys = base + noise
    else:  # alternating signs: the nilpotent power series cancels catastrophically here
        signs = torch.tensor([(-1.0) ** i for i in range(64)])[None, :, None]
        keys = signs * base + noise
    lower = _system(keys, 0.5 + 0.5 * torch.rand(4, 64, generator=gen))
    eye = torch.eye(64, dtype=torch.float64).expand(4, 64, 64).contiguous()
    exact = torch.linalg.solve_triangular(lower.double() + eye, eye, upper=False, unitriangular=True)
    got = unit_lower_inverse(lower).double()
    assert ((got - exact).abs().max() / exact.abs().max()) < 1e-5


def _inputs(length: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(1, length, 2, 16, generator=gen)
    k = torch.randn(1, length, 2, 16, generator=gen)
    v = torch.randn(1, length, 6, 16, generator=gen)
    beta = torch.rand(1, length, 6, generator=gen)
    g = -torch.rand(1, length, 6, generator=gen)
    return q, k, v, g, beta


def test_delta_rule_matches_transformers_on_padded_prompt():
    ref_rule = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5").torch_chunk_gated_delta_rule
    n, length = 70, 128
    q, k, v, g, beta = _inputs(length)
    # Each q/k head serves v_heads // k_heads consecutive value heads. transformers 5.24's
    # reference repeats them itself, older ones (5.20, the cuda lock) expect the caller to.
    group = v.shape[2] // k.shape[2]
    ref_q, ref_k = (x[:, :n].repeat_interleave(group, dim=2) for x in (q, k))
    ref, _ = ref_rule(ref_q, ref_k, v[:, :n], g=g[:, :n], beta=beta[:, :n],
                      use_qk_l2norm_in_kernel=True)
    # The padding rows repeat one token, the case that made the unmasked chunk system blow up.
    for x in (q, k, v, g, beta):
        x[:, n:] = x[:, n - 1 : n]
    valid = (torch.arange(length) < n).float()[None]
    out = chunk_gated_delta_rule(q, k, v, g, beta, valid)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :n], ref, atol=1e-5, rtol=1e-5)
