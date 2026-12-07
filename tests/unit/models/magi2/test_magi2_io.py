"""MAGI-2 io pieces (conditioning, decoders' plumbing, mux) without the checkpoint."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest
import torch

from difflet.models.magi2 import audio_decoder, conditioning, turbo_vae


def test_plain_prompt_is_byte_for_byte():
    prompt = "A red fox walks through fresh snow."
    assert conditioning.normalize_prompt(prompt) == prompt
    assert conditioning.normalize_prompt("42") == "42"  # JSON scalar: unchanged


def test_structured_prompt_to_compact_markdown():
    prompt = json.dumps(
        {
            "global_layer": {
                "context": "snowy  forest",
                "description": "A fox walks.",
                "aesthetics": {"style": "documentary", "mood_atmosphere": "calm"},
            },
            "reference_layer": ["The first frame refers to <Figure 1>"],
        }
    )
    assert conditioning.normalize_prompt(prompt) == (
        "context: snowy forest\nA fox walks.\naesthetics: style=documentary; mood=calm\n"
        "The first frame refers to <Figure 1>"
    )


def test_negative_prompt_default_and_override(monkeypatch):
    monkeypatch.delenv("MAGI2_NEGATIVE_PROMPT", raising=False)
    assert conditioning.negative_prompt() == conditioning.DEFAULT_NEGATIVE_PROMPT
    assert len(conditioning.DEFAULT_NEGATIVE_PROMPT) == 1721
    monkeypatch.setenv("MAGI2_NEGATIVE_PROMPT", "blurry")
    assert conditioning.negative_prompt() == "blurry"


def test_figure_token_only_appends():
    assert conditioning.ensure_figure_token("a fox").endswith("\nreference_layer:The first frame refers to <Figure 1>")


def test_pad_text_pair():
    a, b = torch.ones(1, 3, 4), torch.ones(1, 5, 4)
    pa, pb, lengths = conditioning.pad_text_pair(a, b)
    assert pa.shape == pb.shape == (1, 5, 4)
    assert lengths == (3, 5)
    assert pa[:, 3:].abs().sum() == 0


def test_turbo_chunk_plan_540p():
    padding, plan = turbo_vae.turbo_chunk_plan(32)
    assert padding == 3
    assert plan == [
        (0, 8, True, 0, 4),
        (6, 15, False, 4, 4),
        (13, 22, False, 4, 4),
        (20, 29, False, 4, 4),
        (27, 35, False, 4, 0),
    ]
    # Output frames: first chunk 8 -> 29 (two temporal x2 with the first frame dropped), the
    # others 9 -> 36; crops and the padding's 12 frames leave 125.
    frames = sum((4 * (r - l) - (3 if first else 0)) - cl - cr for l, r, first, cl, cr in plan)
    assert frames - 4 * padding == 125


def test_turbo_unpatchify_matches_reference_layout():
    x = torch.arange(2 * 12 * 3 * 4 * 5, dtype=torch.float32).view(2, 12, 3, 4, 5)
    out = turbo_vae.turbo_unpatchify(x, 2)
    # reference: view(b, c, p, q, t, h, w).permute(0, 1, 4, 5, 3, 6, 2)
    ref = x.view(2, 3, 2, 2, 3, 4, 5).permute(0, 1, 4, 5, 3, 6, 2).reshape(2, 3, 3, 8, 10)
    assert torch.equal(out, ref)


def test_temporal_split_matches_einops():
    einops = pytest.importorskip("einops")
    resample = turbo_vae._WanResample(4, "upsample3d").eval()
    x = torch.randn(1, 4, 3, 2, 2)
    with torch.no_grad():
        y = resample.time_conv(x)
        ref = einops.rearrange(y, "b (split c) t h w -> b c (t split) h w", split=2)
        ref = einops.rearrange(ref, "b c t h w -> (b t) c h w")
        ref = einops.rearrange(resample.resample(ref), "(b t) c h w -> b c t h w", b=1)
        out = resample(x, is_first_chunk=False)
    assert torch.equal(out, ref)


def test_video_to_uint8_truncates_like_reference():
    video = torch.tensor([-1.0, -0.999, 0.0, 0.999, 1.0, 1.5]).view(1, 1, 6, 1, 1).repeat(1, 3, 1, 1, 1)
    out = turbo_vae.video_to_uint8(video)
    ref = video[0].float().mul(0.5).add(0.5).clamp(0, 1).permute(1, 2, 3, 0).mul(255).byte()
    assert out.shape == (6, 1, 1, 3) and torch.equal(out, ref)


def test_fourier_resample_matches_scipy():
    signal = pytest.importorskip("scipy.signal")
    x = torch.randn(4096, 2)
    for num in (3528, 4096 * 441 // 512, 5000, 3527):
        ours = audio_decoder.fourier_resample(x, num, dim=0)
        ref = torch.from_numpy(signal.resample(x.numpy(), num))
        assert ours.shape == ref.shape
        torch.testing.assert_close(ours, ref, atol=2e-6, rtol=1e-5)


def test_stable_audio_key_conversion():
    convert = audio_decoder.convert_stable_audio_decoder_key
    assert convert("pretransform.model.encoder.layers.0.weight") is None
    assert convert("pretransform.model.decoder.layers.0.weight_v") == "conv1.weight_v"
    assert convert("pretransform.model.decoder.layers.1.layers.0.alpha") == "block.0.snake1.alpha"
    assert convert("pretransform.model.decoder.layers.3.layers.1.bias") == "block.2.conv_t1.bias"
    assert (
        convert("pretransform.model.decoder.layers.5.layers.4.layers.3.weight_g")
        == "block.4.res_unit3.conv2.weight_g"
    )
    assert convert("pretransform.model.decoder.layers.6.beta") == "snake1.beta"
    assert convert("pretransform.model.decoder.layers.7.weight_v") == "conv2.weight_v"
    with pytest.raises(ValueError):
        convert("pretransform.model.decoder.layers.9.weight")


def test_mux_rational_fps_with_audio(tmp_path):
    pytest.importorskip("av")
    from difflet.models.magi2.media import check_magi2_mp4, write_magi2_mp4

    frames = torch.randint(0, 255, (5, 32, 64, 3), dtype=torch.uint8)
    audio = 0.1 * torch.randn(int(5 / 12.5 * 44100), 2)
    meta = write_magi2_mp4(tmp_path / "clip.mp4", frames, audio, fps=Fraction(25, 2))
    assert meta.num_frames == 5 and meta.fps == 12.5
    info = check_magi2_mp4(tmp_path / "clip.mp4", num_frames=5)
    assert info["video"]["avg_frame_rate"] == "25/2"
    assert (info["audio"]["sample_rate"], info["audio"]["channels"]) == (44100, 2)
