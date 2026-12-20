"""Difflet's LTX-2 transformer forward (``fused_forward``) against diffusers' own.

On any host, a tiny LTX-2.0 transformer with the forward installed (torch ops, the compiled
blocks' path) must equal diffusers' forward bit for bit whenever a text mask has padding, stay
within rounding of it when the all-ones masks are dropped, reuse the prompt's keys and values
only inside ``prompt_cache`` and only while the same prompt tensors come back, and hand every
call it does not cover back to diffusers.
"""

from __future__ import annotations

import copy

import pytest
import torch
from diffusers.models.transformers.transformer_ltx2 import (
    LTX2VideoTransformer3DModel,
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


def _model(dtype=torch.float32, **overrides):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = LTX2VideoTransformer3DModel(**{**TINY, **overrides}).eval().requires_grad_(False)
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.03 * torch.randn_like(param))
    return model.to(dtype)


def _fused(model):
    fused = copy.deepcopy(model)
    assert fused_forward.install(fused)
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
    assert not fused_forward.install(model)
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
