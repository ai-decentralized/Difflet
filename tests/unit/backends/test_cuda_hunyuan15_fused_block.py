"""HunyuanVideo 1.5 fused dual-stream blocks (``fused_block.py``).

On the CPU the fused ops run their PyTorch references (Diffusers' chains), so the fused
forward is checked against Diffusers' model and the modeling's forward, and the compiled
blocks' graph count across prompt lengths. The Triton kernels and the cuBLASLt GELU
epilogue are checked against those references on CUDA.
"""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

from tests.unit.backends.test_cuda_hunyuan15_transformer import TINY, _inputs, _pair

fused = modeling = None
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _cpu_ops(monkeypatch):
    global fused, modeling
    monkeypatch.setenv("DIFFLET_BACKEND", os.environ.get("DIFFLET_BACKEND") or "cpu")
    from difflet.ops import init_parallel_mesh
    from difflet.pipeline.parallel_mesh import MeshSpec

    init_parallel_mesh(MeshSpec(tp=1))
    fused = importlib.import_module("difflet.backends.cuda.hunyuan_video_15.fused_block")
    modeling = importlib.import_module("difflet.backends.cuda.hunyuan_video_15.modeling")


def _fused(model):
    model.pack_attention_projections()
    assert fused.fuse_blocks(model) == TINY["num_layers"]
    return model


def _randomise(*models):
    # Diffusers initialises the Q/K norm weights to ones and the adaLN linears like any
    # linear; randomise the norm weights so the test sees their wiring, in both models.
    g = torch.Generator().manual_seed(3)
    for blocks in zip(*(m.transformer_blocks for m in models)):
        for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            w = torch.rand(getattr(blocks[0].attn, name).weight.shape, generator=g) + 0.5
            for block in blocks:
                getattr(block.attn, name).weight.data.copy_(w)


@pytest.mark.parametrize("valid", [(5, 4), (2, 0), (3, 2), (1, 0)])
def test_fused_forward_equals_diffusers_in_fp32(valid):
    reference, candidate = _pair()
    _, plain = _pair()
    _randomise(reference, candidate, plain)
    _fused(candidate)
    inputs = _inputs(text_valid=valid[0], glyph_valid=valid[1])
    with torch.no_grad():
        expected = reference(**inputs, return_dict=False)[0]
        actual = candidate(**inputs, return_dict=False)[0]
        modeling_out = plain(**inputs, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual, modeling_out, rtol=1e-5, atol=1e-5)


def test_fused_forward_hands_other_calls_to_the_modeling(monkeypatch):
    _, candidate = _pair()
    _, plain = _pair()
    _fused(candidate)
    calls = []
    real = fused.joint_attention
    monkeypatch.setattr(fused, "joint_attention", lambda *a: calls.append(1) or real(*a))
    inputs = _inputs(batch=2)  # two samples: prefix lengths, the modeling's forward
    with torch.no_grad():
        actual = candidate(**inputs, return_dict=False)[0]
        expected = plain(**inputs, return_dict=False)[0]
    assert calls == []
    assert torch.equal(actual, expected)


def test_fuse_blocks_needs_packed_projections():
    _, candidate = _pair()
    assert fused.fuse_blocks(candidate) == 0
    assert all("forward" not in vars(b) for b in candidate.transformer_blocks)


def _op_args(dtype=torch.float32, rows=6, width=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, rows, width, generator=g).to(dtype)
    a = torch.randn(1, rows, width, generator=g).to(dtype)
    mods = [torch.randn(1, width, generator=g).to(dtype) for _ in range(3)]
    return x, a, mods


def test_elementwise_ops_are_diffusers_chains_on_the_cpu():
    x, a, (gate, shift, scale) = _op_args(torch.bfloat16)
    norm = F.layer_norm(x, (16,), eps=1e-6)
    expected = norm * (1 + scale[:, None]) + shift[:, None]
    assert torch.equal(fused.ln_modulate(x, shift, scale, 1e-6), expected)
    total, out = fused.residual_ln_modulate(x, a, gate, shift, scale, 1e-6)
    assert torch.equal(total, x + a * gate[:, None])
    norm = F.layer_norm(total, (16,), eps=1e-6)
    assert torch.equal(out, norm * (1 + scale[:, None]) + shift[:, None])
    assert torch.equal(fused.residual(x, a, gate), x + gate[:, None] * a)
    w, b = torch.randn(8, 16).bfloat16(), torch.randn(8).bfloat16()
    assert torch.equal(fused.linear_gelu(x, w, b), F.gelu(F.linear(x, w, b), approximate="tanh"))


def test_ops_are_opaque_with_matching_fakes():
    x, a, (gate, shift, scale) = _op_args()
    table = torch.randn(9, 128)
    heads, inner = 2, 256
    g = torch.Generator().manual_seed(1)
    c = torch.randn(1, 3, 16, generator=g)
    w_qkv, w_cqkv = (torch.randn(3 * inner, 16, generator=g) * 0.1 for _ in range(2))
    b_qkv, b_cqkv = (torch.randn(3 * inner, generator=g) for _ in range(2))
    norms = [torch.rand(128, generator=g) + 0.5 for _ in range(4)]
    for op, args in (
        (fused.ln_modulate, (x, shift, scale, 1e-6)),
        (fused.residual_ln_modulate, (x, a, gate, shift, scale, 1e-6)),
        (fused.residual, (x, a, gate)),
        (fused.linear_gelu, (x, torch.randn(8, 16), torch.randn(8))),
        (fused.joint_attention, (x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, *norms, table, heads, 1e-6)),
    ):
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"))


def _compiled_blocks(model):
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    for i, block in enumerate(model.transformer_blocks):
        # As GpuComponent compiles them: per block, static shapes by default.
        model.transformer_blocks[i] = torch.compile(block, backend=counter, dynamic=False)
    return counter


@pytest.mark.parametrize("dynamic_context", [True, False])
def test_compiled_fused_blocks_take_one_graph_for_every_prompt_length(dynamic_context):
    torch._dynamo.reset()
    _, candidate = _pair()
    _, plain = _pair()
    _fused(candidate)
    candidate.dynamic_context = dynamic_context
    counter = _compiled_blocks(candidate)
    with torch.no_grad():
        for text_valid, glyph_valid in ((3, 2), (5, 4), (2, 1), (4, 0)):
            inputs = _inputs(text_valid=text_valid, glyph_valid=glyph_valid)
            actual = candidate(**inputs, return_dict=False)[0]
            torch.testing.assert_close(
                actual, plain(**inputs, return_dict=False)[0], rtol=1e-5, atol=1e-5
            )
    # Marked dynamic: one graph for all four context lengths, shared by the blocks. Without
    # the mark every new length compiles again.
    if dynamic_context:
        assert counter.frame_count == 1
    else:
        assert counter.frame_count >= 4
    torch._dynamo.reset()


# ------------------------------------------------------------------------------- CUDA


def _assert_one_norm_ulp_apart(actual, norm, scale, shift):
    """Equal to the chain but for rare one-ulp flips of the normalised value: the LayerNorm
    statistics are summed in another order. A flip moves ``n * (1 + scale)`` by at most one BF16
    ulp of it (plus its own rounding) and ``+ shift`` by one more ulp of the result."""
    product = norm.float() * (1 + scale[:, None].float())
    expected = norm * (1 + scale[:, None]) + shift[:, None]
    diff = (actual.float() - expected.float()).abs()
    assert (diff > 0).float().mean() < 1e-4
    assert (diff <= product.abs() * 2**-6 + expected.float().abs() * 2**-7).all()


def _cuda_mods(rows=4099, width=2048, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(1, rows, width, device="cuda", generator=g) * 3).bfloat16()
    a = torch.randn(1, rows, width, device="cuda", generator=g).bfloat16()
    emb = torch.randn(1, 6 * width, device="cuda", generator=g).bfloat16()
    return x, a, emb.chunk(6, dim=1)


@cuda
def test_cuda_residual_is_bit_identical_to_the_chain():
    x, a, (_, _, gate, *_) = _cuda_mods()
    assert torch.equal(fused.residual(x, a, gate), x + gate.unsqueeze(1) * a)


@cuda
def test_cuda_ln_modulate_rounds_where_the_chain_rounds():
    x, a, (shift, scale, gate, *_) = _cuda_mods()
    norm = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
    _assert_one_norm_ulp_apart(fused.ln_modulate(x, shift, scale, 1e-6), norm, scale, shift)
    total, out = fused.residual_ln_modulate(x, a, gate, shift, scale, 1e-6)
    expected_total = x + a * gate.unsqueeze(1)
    assert torch.equal(total, expected_total)
    norm = F.layer_norm(expected_total, (x.shape[-1],), eps=1e-6)
    _assert_one_norm_ulp_apart(out, norm, scale, shift)


@cuda
def test_cuda_linear_gelu_is_the_fp32_gelu_of_the_accumulator():
    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(1, 777, 2048, device="cuda", generator=g).bfloat16()
    w = (torch.randn(8192, 2048, device="cuda", generator=g) * 0.02).bfloat16()
    b = torch.randn(8192, device="cuda", generator=g).bfloat16()
    exact = F.gelu(F.linear(x.double(), w.double(), b.double()), approximate="tanh")
    chain = F.gelu(F.linear(x, w, b), approximate="tanh")
    epilogue = fused.linear_gelu(x, w, b)
    # No BF16 rounding of the pre-activation: at least as close to the exact value.
    err_epilogue = (epilogue.double() - exact).abs().mean()
    err_chain = (chain.double() - exact).abs().mean()
    assert err_epilogue <= err_chain * 1.01


@cuda
def test_cuda_joint_attention_matches_the_modeling_qkv_and_sdpa():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import (
        fused_joint_qk_norm_rope,
        pack_rope_table,
    )

    g = torch.Generator(device="cuda").manual_seed(4)
    n, t, heads, width = 1000, 13, 16, 2048
    x = torch.randn(1, n, width, device="cuda", generator=g).bfloat16()
    c = torch.randn(1, t, width, device="cuda", generator=g).bfloat16()
    w_qkv, w_cqkv = (
        (torch.randn(3 * width, width, device="cuda", generator=g) * 0.02).bfloat16()
        for _ in range(2)
    )
    b_qkv, b_cqkv = (
        torch.randn(3 * width, device="cuda", generator=g).bfloat16() for _ in range(2)
    )
    norms = [(torch.rand(128, device="cuda", generator=g) + 0.5).bfloat16() for _ in range(4)]
    angles = torch.rand(n, 64, device="cuda", generator=g) * 6.28
    cos, sin = (f(angles).repeat_interleave(2, dim=-1) for f in (torch.cos, torch.sin))
    table = pack_rope_table(cos, sin, t, torch.bfloat16)
    # The modeling's joint processor: one GEMM per stream, the out-of-place fused op, cuDNN.
    qkv = F.linear(x, w_qkv, b_qkv).unflatten(-1, (3 * heads, -1)).split(heads, dim=2)
    cqkv = F.linear(c, w_cqkv, b_cqkv).unflatten(-1, (3 * heads, -1)).split(heads, dim=2)
    q, k, v = fused_joint_qk_norm_rope(*qkv, *cqkv, *norms, table, 1e-6)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        expected = (
            F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=128**-0.5
            )
            .transpose(1, 2)
            .flatten(2)
        )
    # The fused op's Q/K/V are the same values in one buffer (checked through its parts).
    buf_q, buf_k, buf_v = fused._joint_qkv_cuda(
        x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, *norms, table, heads, 1e-6
    )
    assert torch.equal(buf_q, q) and torch.equal(buf_k, k) and torch.equal(buf_v, v)
    actual = fused.joint_attention(x, c, w_qkv, b_qkv, w_cqkv, b_cqkv, *norms, table, heads, 1e-6)
    assert actual.shape == expected.shape and actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2)
