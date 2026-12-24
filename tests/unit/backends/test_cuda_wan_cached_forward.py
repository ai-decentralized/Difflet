"""Wan's one-GPU cached forward (``difflet/backends/cuda/wan/cached_forward.py``) on the CPU.

In fp32 the cached forward must compute the modeling's forward to fp32 precision on any host:
the rotary tables and the text's cross-attention K/V are the same values computed once instead
of every call. The cache is keyed on the text tensor's identity and version, and is dropped on
release. The fused eager block's handling of precomputed K/V is checked with its Triton kernels
replaced by their torch formulas, as test_cuda_wan_transformer.py does for the block itself.
"""

from __future__ import annotations

import os

import pytest
import torch
from diffusers import WanTransformer3DModel

_PINNED = "DIFFLET_BACKEND" not in os.environ
os.environ.setdefault("DIFFLET_BACKEND", "cpu")

from difflet.backends.cuda.ops_impl import parallel_mesh as pm  # noqa: E402
from difflet.backends.cuda.wan import cached_forward, fused_block  # noqa: E402
from difflet.backends.cuda.wan.transformer import CudaWanTransformerApplication  # noqa: E402
from difflet.models.wan.dit_config import WanDiTConfig  # noqa: E402
from difflet.models.wan.modeling_wan import WanTransformer3DModel as WanModeling  # noqa: E402

if _PINNED:
    del os.environ["DIFFLET_BACKEND"]

TINY = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=8,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=32,
    ffn_dim=32,
    num_layers=2,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
)


@pytest.fixture(autouse=True)
def _clean_mesh():
    pm.destroy_parallel_mesh()
    yield
    pm.destroy_parallel_mesh()


def _expert(tmp_path):
    """A loaded fp32 one-GPU expert on the CPU with the cached forward installed (the CUDA
    transformer installs it on a CUDA device only)."""
    transformer = tmp_path / "transformer"
    torch.manual_seed(0)
    WanTransformer3DModel(**TINY).eval().save_pretrained(str(transformer))
    cfg = WanDiTConfig.from_pretrained(
        transformer, height=16, width=32, num_frames=5, text_seq_len=6, torch_dtype=torch.float32
    )
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    app.compile(str(tmp_path / "cache"))
    app.load(str(tmp_path / "cache"), skip_warmup=True)
    assert cached_forward.install_cached_forward(app.module) == TINY["num_layers"]
    return app.module


def _inputs(batch=2):
    torch.manual_seed(1)
    return (
        torch.randn(batch, 4, 2, 2, 4),
        torch.tensor([999.0, 999.0][:batch]),
        torch.randn(batch, 6, 16),
    )


def _modeling(module, *args):
    """The modeling's own forward on the same module (its blocks compute K/V from the text)."""
    return WanModeling.forward(module, *args)


def test_the_cached_forward_computes_the_modeling_forward(tmp_path):
    module = _expert(tmp_path)
    hidden, timestep, text = _inputs()
    with torch.no_grad():
        want = _modeling(module, hidden, timestep, text)
        first = module(hidden, timestep, text)
        again = module(hidden, timestep, text)  # rotary tables and text K/V from the cache
        later = module(hidden, torch.tensor([500.0, 500.0]), text)
        want_later = _modeling(module, hidden, torch.tensor([500.0, 500.0]), text)
    torch.testing.assert_close(first, want)
    assert torch.equal(again, first)
    torch.testing.assert_close(later, want_later)


def test_the_text_work_runs_once_per_text_tensor(tmp_path, monkeypatch):
    module = _expert(tmp_path)
    calls = []
    embedder = module.condition_embedder.text_embedder
    real = embedder.forward
    monkeypatch.setattr(embedder, "forward", lambda x: calls.append(x) or real(x))
    hidden, timestep, text = _inputs()
    with torch.no_grad():
        module(hidden, timestep, text)
        module(hidden, timestep + 1, text)
        assert len(calls) == 1
        # A new tensor with the same values is recomputed (the key is identity, not values).
        same_values = text.clone()
        module(hidden, timestep, same_values)
        assert len(calls) == 2
        # An in-place change bumps the version counter: recomputed, and the result follows it.
        same_values.mul_(2)
        changed = module(hidden, timestep, same_values)
        assert len(calls) == 3
        cached_forward.release_text_cache(module)
        module(hidden, timestep, same_values)
        assert len(calls) == 4
        torch.testing.assert_close(changed, _modeling(module, hidden, timestep, same_values))


def test_the_rotary_tables_are_built_once_per_shape(tmp_path, monkeypatch):
    module = _expert(tmp_path)
    calls = []
    real = module.rope.forward
    monkeypatch.setattr(module.rope, "forward", lambda *a: calls.append(a) or real(*a))
    hidden, timestep, text = _inputs()
    with torch.no_grad():
        module(hidden, timestep, text)
        module(hidden, timestep, text)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "timestep",
    [torch.tensor([500.0]), torch.full((2, 3), 500.0)],
    ids=["one-for-the-batch", "one-per-token"],
)
def test_a_call_it_does_not_cover_takes_the_modeling_forward(tmp_path, monkeypatch, timestep):
    module = _expert(tmp_path)
    hidden, _, text = _inputs()
    kv_calls = []
    monkeypatch.setattr(cached_forward, "_text_kv", lambda *a: kv_calls.append(a))
    with torch.no_grad():
        try:
            module(hidden, timestep, text)
        except Exception:  # the modeling's own refusal of a shape, if any, is not under test
            pass
    assert kv_calls == []


@pytest.fixture
def torch_kernels(monkeypatch):
    """The fused block's Triton kernels replaced by their torch formulas
    (test_cuda_wan_transformer.py's recipe)."""
    import torch.nn.functional as F

    from difflet.ops import apply_rotary_emb_slices, rms_norm_fp32

    def layer_norm(x, eps, *, weight=None, bias=None, shift=None, scale=None):
        y = F.layer_norm(x.float(), x.shape[-1:], weight, bias, eps)
        return (y if shift is None else y * (1 + scale) + shift).to(x.dtype)

    def gated_residual(residual, update, gate):
        return (residual.float() + update.float() * gate).to(residual.dtype)

    def rms_norm_rotary(x, weight, eps, cos, sin, head_dim):
        heads = rms_norm_fp32(x, weight, eps).unflatten(-1, (-1, head_dim))
        return apply_rotary_emb_slices(heads, cos, sin).flatten(-2)

    def residual_layer_norm(residual, update, eps, *, gate=None, **norm):
        total = residual + update if gate is None else gated_residual(residual, update, gate)
        return total, layer_norm(total, eps, **norm)

    def short_attention(q, k, v, bias, heads):
        q, k, v = (t.unflatten(-1, (heads, -1)).transpose(1, 2).float() for t in (q, k, v))
        scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5 + bias
        return (scores.softmax(-1) @ v).transpose(1, 2).flatten(2)

    kernels = (layer_norm, gated_residual, residual_layer_norm, rms_norm_rotary, short_attention)
    for kernel in kernels:
        monkeypatch.setattr(fused_block, kernel.__name__, kernel)
    return layer_norm


def _block_inputs():
    from difflet.models.wan.modeling_wan import WanRotaryPosEmbed

    torch.manual_seed(2)
    head_dim = TINY["attention_head_dim"]
    dim = TINY["num_attention_heads"] * head_dim
    rotary = WanRotaryPosEmbed(head_dim, (1, 2, 2), 1024)(torch.zeros(1, 16, 3, 8, 12))
    hidden = torch.randn(2, rotary[0].shape[1], dim)
    text = torch.randn(2, 6, dim)
    temb = 0.1 * torch.randn(2, 6, dim)
    return hidden, text, temb, rotary


def test_the_fused_block_takes_precomputed_cross_attention_kv(tmp_path, torch_kernels):
    # With the text's (k, v) the fused block computes what it computes from the text.
    block = _expert(tmp_path).blocks[0]
    hidden, text, temb, rotary = _block_inputs()
    with torch.no_grad():
        kv = fused_block.cross_attention_kv(block.attn2, text)
        want = fused_block.fused_block_forward(block, hidden, text, temb, rotary)
        got = fused_block.fused_block_forward(block, hidden, kv, temb, rotary)
        modeling = type(block).forward(block, hidden, text, temb, rotary)
        cached = cached_forward.block_forward(block, hidden, kv, temb, rotary)
    torch.testing.assert_close(got, want)
    torch.testing.assert_close(got, modeling)
    torch.testing.assert_close(cached, modeling)
    with pytest.raises(ValueError, match="one timestep per sample"):
        fused_block.fused_block_forward(block, hidden, kv, temb[:1], rotary)


def test_the_block_chain_is_the_blocks_then_the_output_norm(tmp_path, torch_kernels):
    # fused_blocks_forward merges each FFN residual with the norm after it; it must return what
    # the fused blocks one by one and then the modulated output norm return.
    import types

    layer_norm = torch_kernels
    blocks = _expert(tmp_path).blocks
    for block in blocks:  # what fuse_blocks does where Triton is installed
        block.forward = types.MethodType(fused_block.fused_block_forward, block)
    hidden, text, temb, rotary = _block_inputs()
    shift, scale = (0.1 * torch.randn(2, 2, hidden.shape[-1])).chunk(2, dim=1)
    with torch.no_grad():
        kvs = [fused_block.cross_attention_kv(block.attn2, text) for block in blocks]
        want = hidden
        for block, kv in zip(blocks, kvs):
            want = fused_block.fused_block_forward(block, want, kv, temb, rotary)
        want = layer_norm(want, 1e-6, shift=shift, scale=scale)
        got = fused_block.fused_blocks_forward(
            blocks, hidden, kvs, temb, rotary, (1e-6, shift, scale)
        )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_a_short_text_bias_counts_each_padding_row_once():
    import math

    text = torch.randn(2, 512, 4)
    text[0, 3:], text[1, 5:] = 0.0, 0.0
    want = torch.full((cached_forward.SHORT_TEXT_ROWS,), float("-inf"))
    want[:5] = 0.0  # sample 0's rows 3 and 4 are padding counted once each
    want[5] = math.log(512 - 5)
    assert torch.equal(cached_forward._short_text_bias(text), want)
    text[1, 70] = 1.0  # a nonzero row past the short rows
    assert cached_forward._short_text_bias(text) is None
    assert cached_forward._short_text_bias(torch.zeros(2, 64, 4)) is None  # short already


def test_fused_blocks_attend_a_padded_text_through_its_first_rows(tmp_path, torch_kernels):
    # The padded text's first 64 rows and their bias: the modeling's attention over all 80 rows.
    import types

    module = _expert(tmp_path)
    hidden, timestep, _ = _inputs()
    text = torch.randn(2, 80, 16)
    text[0, 3:], text[1, 5:] = 0.0, 0.0
    with torch.no_grad():
        want = _modeling(module, hidden, timestep, text)
        for block in module.blocks:
            block.forward = types.MethodType(fused_block.fused_block_forward, block)
        got = module(hidden, timestep, text)
    k, v, bias = module.__dict__[cached_forward._TEXT_CACHE][2][0]
    assert k.shape[1] == v.shape[1] == bias.shape[0] == cached_forward.SHORT_TEXT_ROWS
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_cudnn_attention_needs_a_cuda_device(tmp_path):
    assert not fused_block.cudnn_attention(torch.device("cpu"), torch.float32, 8)
    module = _expert(tmp_path)
    assert not any(a._difflet_cudnn for b in module.blocks for a in (b.attn1, b.attn2))


def test_on_cudnn_every_attention_runs_in_its_scope_and_the_forward_is_unchanged(
    tmp_path, monkeypatch
):
    # Where cuDNN's SDPA runs, the blocks under --torch-compile take the cached forward's own
    # self-attention (the modeling's routes through difflet.ops). With the kernel scope recorded
    # instead of entered, the forward must still be the modeling's, every attention in the scope.
    import contextlib

    from torch.nn.attention import SDPBackend

    scopes = []

    @contextlib.contextmanager
    def record(backends):
        scopes.append(list(backends))
        yield

    monkeypatch.setattr(fused_block, "sdpa_kernel", record)
    module = _expert(tmp_path)
    for block in module.blocks:
        block.attn1._difflet_cudnn = block.attn2._difflet_cudnn = True
    args = _inputs()
    with torch.no_grad():
        got = module(*args)
    assert scopes == [[SDPBackend.CUDNN_ATTENTION]] * (2 * TINY["num_layers"])
    with torch.no_grad():
        want = _modeling(module, *args)
    torch.testing.assert_close(got, want)
