"""Difflet's LTX-2 transformer forward (``fused_forward``) against diffusers' own.

On any host, a tiny LTX-2.0 transformer with the forward installed (torch ops, the compiled
blocks' path) must equal diffusers' forward bit for bit whenever a text mask has padding, stay
within rounding of it when the all-ones masks are dropped, reuse the prompt's keys and values
only inside ``prompt_cache`` and only while the same prompt tensors come back, and hand every
call it does not cover back to diffusers. The kernel tests need ``DIFFLET_BACKEND=cuda``, Triton
and a CUDA device: there each fused kernel, and a whole block with them, equals diffusers'
arithmetic bit for bit at LTX-2's shapes.
"""

from __future__ import annotations

import copy
import importlib.util
import os

import pytest
import torch
from diffusers.models.transformers.transformer_ltx2 import (
    LTX2VideoTransformer3DModel,
    apply_split_rotary_emb,
)

from difflet.backends.cuda.ltx_2 import fused_forward

BF16 = torch.bfloat16
TINY = dict(
    in_channels=8,
    out_channels=8,
    num_attention_heads=4,
    attention_head_dim=8,
    cross_attention_dim=32,
    audio_in_channels=8,
    audio_out_channels=8,
    audio_num_attention_heads=4,
    audio_attention_head_dim=4,
    audio_cross_attention_dim=16,
    caption_channels=24,
    num_layers=2,
    rope_type="split",
)
TEXT = 6

on_cuda = pytest.mark.skipif(
    os.environ.get("DIFFLET_BACKEND") != "cuda"
    or importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available(),
    reason="needs DIFFLET_BACKEND=cuda, Triton and a CUDA device",
)


def _model(dtype=torch.float32, **overrides):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = LTX2VideoTransformer3DModel(**{**TINY, **overrides}).eval().requires_grad_(False)
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.03 * torch.randn_like(param))
    return model.to(dtype)


def _fused(model, eager_kernels=False):
    fused = copy.deepcopy(model)
    assert fused_forward.install(fused, eager_kernels=eager_kernels)
    return fused


def _inputs(model, batch=2, *, masks="ragged", dtype=torch.float32, seed=456):
    gen = torch.Generator().manual_seed(seed)
    if masks == "ragged":
        mask = torch.tensor([[1, 0, 1, 1, 0, 1], [1, 1, 1, 0, 0, 0]])[:batch]
        audio_mask = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 1, 1, 1, 1, 0]])[:batch]
    else:
        mask = audio_mask = torch.ones(batch, TEXT, dtype=torch.int64)
    return dict(
        hidden_states=torch.randn(batch, 18, 8, generator=gen).to(dtype),
        audio_hidden_states=torch.randn(batch, 18, 8, generator=gen).to(dtype),
        encoder_hidden_states=torch.randn(batch, TEXT, 24, generator=gen).to(dtype),
        audio_encoder_hidden_states=torch.randn(batch, TEXT, 24, generator=gen).to(dtype),
        timestep=torch.full((batch,), 700.125),
        sigma=torch.full((batch,), 0.700125),
        encoder_attention_mask=mask,
        audio_encoder_attention_mask=audio_mask,
        video_coords=model.rope.prepare_video_coords(batch, 3, 2, 3, device="cpu", fps=24.0),
        audio_coords=model.audio_rope.prepare_audio_coords(batch, 18, device="cpu"),
        num_frames=3,
        height=2,
        width=3,
        audio_num_frames=18,
        use_cross_timestep=False,
        return_dict=False,
    )


def _equal(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want), (got - want).abs().max()


@pytest.mark.parametrize("dtype", [torch.float32, BF16])
@pytest.mark.parametrize("batch", [1, 2])
def test_ragged_masks_equal_diffusers_bit_for_bit(dtype, batch):
    model = _model(dtype)
    fused = _fused(model)
    inputs = _inputs(model, batch, dtype=dtype)
    with torch.no_grad():
        _equal(fused(**inputs), model(**inputs))
    # A ragged mask changes the output, so dropping it would be caught.
    with torch.no_grad():
        unmasked = model(**{**inputs, "encoder_attention_mask": None})
    assert not torch.equal(fused(**inputs)[0], unmasked[0])


@pytest.mark.parametrize("dtype", [torch.float32, BF16])
def test_all_ones_masks_are_dropped_within_rounding(dtype, monkeypatch):
    model = _model(dtype)
    fused = _fused(model)
    inputs = _inputs(model, masks="ones", dtype=dtype)
    biases = []
    original = fused_forward._text_bias
    monkeypatch.setattr(
        fused_forward, "_text_bias", lambda *a: biases.append(original(*a)) or biases[-1]
    )
    with torch.no_grad():
        actual, expected = fused(**inputs), model(**inputs)
        unmasked = model(**{**inputs, "encoder_attention_mask": None,
                            "audio_encoder_attention_mask": None})  # fmt: skip
    assert biases == [None, None]
    for got, want, free in zip(actual, expected, unmasked, strict=True):
        # Without the zero bias it is diffusers' own unmasked call...
        assert torch.equal(got, free)
        # ...which differs from the zero-bias call by the attention kernel's rounding only.
        if dtype is torch.float32:
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def _count_key_projections(model):
    calls = []
    for block in model.transformer_blocks:
        for attn in (block.attn2, block.audio_attn2):
            attn.to_k.register_forward_hook(lambda *_: calls.append(1))
    return calls


def test_prompt_keys_and_values_are_reused_only_inside_the_scope():
    model = _model()
    fused = _fused(model)
    calls = _count_key_projections(fused)
    per_call = 2 * TINY["num_layers"]
    inputs = _inputs(model)
    with torch.no_grad():
        expected = model(**inputs)
        _equal(fused(**inputs), expected)
        _equal(fused(**inputs), expected)
        assert len(calls) == 2 * per_call  # outside the scope: every call
        calls.clear()
        with fused_forward.prompt_cache(fused):
            for step in range(3):
                latents = {**inputs, "hidden_states": inputs["hidden_states"] * (1 + step)}
                _equal(fused(**latents), model(**latents))
            assert len(calls) == per_call  # computed once, at the first call
            # A new prompt tensor with the same values: computed again.
            moved = {**inputs, "encoder_hidden_states": inputs["encoder_hidden_states"].clone()}
            _equal(fused(**moved), expected)
            assert len(calls) == 2 * per_call
            # An in-place change of a cached source: computed again, with the new values.
            moved["encoder_hidden_states"].mul_(0.5)
            _equal(fused(**moved), model(**moved))
            assert len(calls) == 3 * per_call
            # Released after the last step: the next call computes them again.
            fused_forward.release_prompt_cache(fused)
            _equal(fused(**moved), model(**moved))
            assert len(calls) == 4 * per_call
        assert fused._difflet_prompt_cache is None


def test_cfg_parallel_views_of_one_prompt_reuse_it():
    model = _model()
    fused = _fused(model)
    calls = _count_key_projections(fused)
    inputs = _inputs(model)
    with torch.no_grad(), fused_forward.prompt_cache(fused):
        for _ in range(2):
            # CFG-parallel narrows guidance's pair to this rank's half: a new view each call.
            half = {
                k: v.narrow(0, 1, 1) if torch.is_tensor(v) and v.dim() and v.shape[0] == 2 else v
                for k, v in inputs.items()
            }
            _equal(fused(**half), model(**half))
    assert len(calls) == 2 * TINY["num_layers"]


@pytest.mark.parametrize(
    "change",
    [
        dict(isolate_modalities=True),
        dict(spatio_temporal_guidance_blocks=[1]),
        dict(attention_kwargs={"scale": 1.0}),
        dict(encoder_attention_mask=torch.zeros(2, 1, TEXT)),
    ],
)
def test_uncovered_calls_take_diffusers_forward(change, monkeypatch):
    model = _model()
    fused = _fused(model)
    monkeypatch.setattr(fused_forward, "_block", lambda *a, **k: pytest.fail("fused block ran"))
    inputs = {**_inputs(model), **change}
    with torch.no_grad():
        _equal(fused(**inputs), model(**inputs))


def test_positional_and_return_dict_calls():
    model = _model()
    fused = _fused(model)
    inputs = _inputs(model)
    order = ("hidden_states", "audio_hidden_states", "encoder_hidden_states",
             "audio_encoder_hidden_states", "timestep")  # fmt: skip
    positional = [inputs.pop(name) for name in order]
    with torch.no_grad():
        expected = model(*positional, **inputs)
        _equal(fused(*positional, **inputs), expected)
        got = fused(*positional, **{**inputs, "return_dict": True})
    _equal((got.sample, got.audio_sample), expected)


@pytest.mark.parametrize("overrides", [dict(gated_attn=True), dict(perturbed_attn=True)])
def test_blocks_it_does_not_fit_keep_diffusers(overrides):
    model = _model(**overrides)
    assert not fused_forward.install(model, eager_kernels=False)
    assert "forward" not in vars(model)
    assert all("forward" not in vars(b) for b in model.transformer_blocks)


def test_compiled_blocks_trace_whole():
    model = _model()
    fused = _fused(model)
    blocks = fused.transformer_blocks
    for i, block in enumerate(blocks):
        blocks[i] = torch.compile(block, backend="aot_eager", fullgraph=True)
    inputs = _inputs(model)
    with torch.no_grad():
        _equal(fused(**inputs), model(**inputs))
        with fused_forward.prompt_cache(fused):
            _equal(fused(**inputs), model(**inputs))
            _equal(fused(**inputs), model(**inputs))


# ------------------------------------------------------------------------- kernels (GPU)


def _activations(shape, scale, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(shape, device="cuda", generator=generator) * scale
    x[..., :8] *= 40
    x.view(-1, shape[-1])[::97] *= 25
    return x.to(BF16)


def _mod_rows(batch, channels, count, seed):
    """``count`` ``(B, 1, C)`` rows as the block's ``get_mod_params`` returns them."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    table = torch.randn(count, channels, device="cuda", generator=generator).to(BF16)
    temb = torch.randn(batch, 1, count * channels, device="cuda", generator=generator).to(BF16)
    values = table[None, None] + temb.reshape(batch, 1, count, -1)
    return values.unbind(dim=2)


@on_cuda
@pytest.mark.parametrize("shape", [(2, 6144, 4096), (1, 6144, 4096), (2, 126, 2048)])
@pytest.mark.parametrize("scale", [0.01, 1.0, 30.0])
def test_norm_modulate_kernels_equal_diffusers(shape, scale):
    from diffusers.models.normalization import RMSNorm

    from difflet.backends.cuda.ltx_2 import kernels

    x = _activations(shape, scale, seed=1)
    norm = RMSNorm(shape[-1], eps=1e-6, elementwise_affine=False)
    s1, b1, s2, b2 = _mod_rows(shape[0], shape[-1], 4, seed=2)
    assert kernels.norm_modulate_supported(x, s1, b1, s2, b2)
    n = RMSNorm.forward(norm, x)
    assert torch.equal(kernels.norm_modulate(x, norm.eps, s1, b1), n * (1 + s1) + b1)
    one, two = kernels.norm_modulate(x, norm.eps, s1, b1, s2, b2)
    assert torch.equal(one, n * (1 + s1) + b1)
    assert torch.equal(two, n * (1 + s2) + b2)


@on_cuda
@pytest.mark.parametrize("shape", [(2, 6144, 4096), (2, 126, 2048)])
def test_gated_residual_kernel_equals_diffusers(shape):
    from difflet.backends.cuda.ltx_2 import kernels

    residual = _activations(shape, 30.0, seed=3)
    update = _activations(shape, 1.0, seed=4)
    (gate,) = _mod_rows(shape[0], shape[-1], 1, seed=5)
    assert kernels.gated_residual_supported(residual, update, gate)
    assert torch.equal(kernels.gated_residual(residual, update, gate), residual + update * gate)


def _rope_tables(module, coords):
    cos, sin = module(coords, device="cuda")
    assert cos.dtype is torch.float32 and cos.dim() == 4
    return cos, sin


@on_cuda
def test_split_rope_kernel_equals_diffusers_on_ltx2_tables():
    from difflet.backends.cuda.ltx_2 import kernels

    full = dict(
        TINY, num_attention_heads=32, attention_head_dim=128, audio_num_attention_heads=32,
        audio_attention_head_dim=64, cross_attention_dim=4096, audio_cross_attention_dim=2048,
        num_layers=1,
    )  # fmt: skip
    with torch.device("meta"):
        model = LTX2VideoTransformer3DModel(**full)
    for name in ("rope", "audio_rope", "cross_attn_rope", "cross_attn_audio_rope"):
        getattr(model, name).to_empty(device="cuda")
    video = model.rope.prepare_video_coords(2, 16, 16, 24, "cuda", fps=24.0)
    audio = model.audio_rope.prepare_audio_coords(2, 126, "cuda")
    cases = [
        (model.rope(video, device="cuda"), 4096),
        (model.audio_rope(audio, device="cuda"), 2048),
        (model.cross_attn_rope(video[:, 0:1], device="cuda"), 2048),
        (model.cross_attn_audio_rope(audio[:, 0:1], device="cuda"), 2048),
    ]
    for seed, (freqs, width) in enumerate(cases):
        batch, _, seq, _ = freqs[0].shape
        x = _activations((batch, seq, width), 3.0, seed=10 + seed)
        assert kernels.split_rope_supported(x, freqs)
        assert torch.equal(kernels.split_rope(x, freqs), apply_split_rotary_emb(x, freqs))


@on_cuda
def test_fused_eager_block_equals_diffusers_block():
    """One block at LTX-2's widths (random weights, short streams), eager kernels against
    diffusers' arithmetic on the same precomputed prompt: bit for bit."""
    full = dict(
        TINY, num_attention_heads=32, attention_head_dim=128, audio_num_attention_heads=32,
        audio_attention_head_dim=64, cross_attention_dim=4096, audio_cross_attention_dim=2048,
        caption_channels=3840, num_layers=1,
    )  # fmt: skip
    model = _model(**full).to("cuda", BF16)
    from difflet.backends.cuda.ltx_2.block_norm import install_block_norms

    eager = copy.deepcopy(model)
    install_block_norms(eager)
    assert fused_forward.install(eager, eager_kernels=True)
    plain = _fused(model)
    batch, frames, height, width = 2, 4, 8, 12
    gen = torch.Generator(device="cuda").manual_seed(7)
    inputs = dict(
        hidden_states=torch.randn(batch, frames * height * width, 8, device="cuda",
                                  generator=gen).to(BF16),
        audio_hidden_states=torch.randn(batch, 126, 8, device="cuda", generator=gen).to(BF16),
        encoder_hidden_states=torch.randn(batch, 64, 3840, device="cuda", generator=gen).to(BF16),
        audio_encoder_hidden_states=torch.randn(batch, 64, 3840, device="cuda",
                                                generator=gen).to(BF16),
        timestep=torch.full((batch,), 700.125, device="cuda"),
        sigma=torch.full((batch,), 0.700125, device="cuda"),
        encoder_attention_mask=torch.ones(batch, 64, dtype=torch.int64, device="cuda"),
        audio_encoder_attention_mask=torch.ones(batch, 64, dtype=torch.int64, device="cuda"),
        num_frames=frames, height=height, width=width, audio_num_frames=126,
        return_dict=False,
    )  # fmt: skip
    with torch.no_grad():
        _equal(eager(**inputs), plain(**inputs))


@pytest.mark.parametrize(
    ("device", "profile", "tp", "installed"),
    [
        ("cuda", "diffusers", 1, True),
        ("cpu", "diffusers", 1, False),
        ("cuda", "ltx_official_bf16", 1, False),
        ("cuda", "diffusers", 2, False),
    ],
)
def test_the_cuda_component_installs_it_for_the_default_profile_on_one_gpu(
    monkeypatch, device, profile, tp, installed
):
    from difflet.backends.cuda.ltx_2 import official_compatibility, transformer
    from difflet.backends.cuda.ltx_2.dit_config import Ltx2DiTConfig

    monkeypatch.setattr(official_compatibility, "configure_official_transformer", lambda m: None)
    monkeypatch.setattr(official_compatibility, "configure_official_forward", lambda m: None)
    app = transformer.CudaLtx2TransformerApplication(
        model_path="unused",
        config=Ltx2DiTConfig(tp_degree=tp),
        device=device,
        torch_compile=True,
        generation_profile=profile,
    )
    wrapper = torch.nn.Module()
    wrapper.transformer = _model()
    app.apply_load_time_swaps(wrapper)
    assert app.difflet_forward is installed
    forward = vars(wrapper.transformer).get("forward")
    assert (forward is not None and forward.__func__ is fused_forward.fused_forward) is installed
