"""HunyuanVideo 1.5's resident neuron application (``difflet serve``): the request path around
the CLI's stage components, with fakes for the denoiser, the VAE and the text encoders. No
device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from difflet.backends.neuron.hunyuan_video15 import application as hv15


class _Denoiser:
    def __init__(self, cfg: int) -> None:
        self.dit = SimpleNamespace(cfg=cfg, phase_seconds={})
        self.guidance_scale = 6.0
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append({**kwargs, "guidance_scale": self.guidance_scale})
        return torch.zeros(1, 32, 2, 4, 4, dtype=torch.bfloat16)


def _app(monkeypatch, *, cfg: int = 1, video=True):
    app = object.__new__(hv15.TorchNeuronHunyuanVideo15Application)
    app.dtype = torch.bfloat16
    app.denoiser = _Denoiser(cfg)
    app.default_guidance_scale = 6.0
    decoded = torch.full((1, 3, 5, 8, 8), 0.5, dtype=torch.bfloat16) if video else None
    app.vae = SimpleNamespace(decode=lambda latents: decoded)
    encoded = []

    def encode(prompt, negative_prompt, *, cfg):
        encoded.append((prompt, negative_prompt, cfg))
        return {"prompt_embeds": "p", **({"negative_prompt_embeds": "n"} if cfg else {})}

    monkeypatch.setattr(app, "encode", encode)
    return app, encoded


def test_a_request_runs_cfg_at_the_guider_scale_and_decodes(monkeypatch):
    app, encoded = _app(monkeypatch)

    out = app(prompt="a fox", num_inference_steps=7, generator="g")

    assert encoded == [("a fox", None, True)]
    (call,) = app.denoiser.calls
    assert call == {"prompt_embeds": "p", "negative_prompt_embeds": "n",
                    "num_inference_steps": 7, "generator": "g", "guidance_scale": 6.0}
    assert out.frames.dtype == torch.float32 and out.frames.shape == (1, 3, 5, 8, 8)


def test_the_request_scale_and_negative_prompt_reach_the_loop(monkeypatch):
    app, encoded = _app(monkeypatch)

    app(prompt="a fox", negative_prompt="blur", guidance_scale=4.5)

    assert encoded == [("a fox", "blur", True)]
    assert app.denoiser.calls[0]["guidance_scale"] == 4.5


def test_guidance_one_runs_one_conditional_pass(monkeypatch):
    app, encoded = _app(monkeypatch)

    app(prompt="a fox", guidance_scale=1.0)

    assert encoded == [("a fox", None, False)]
    assert app.denoiser.calls[0]["guidance_scale"] is None
    app(prompt="a fox")  # the next request is back at the guider's scale
    assert app.denoiser.calls[1]["guidance_scale"] == 6.0


def test_cfg_parallel_refuses_a_request_without_cfg(monkeypatch):
    app, _ = _app(monkeypatch, cfg=2)

    with pytest.raises(ValueError, match="CFG parallel"):
        app(prompt="a fox", guidance_scale=1.0)
    assert app.denoiser.calls == []


def test_latent_output_and_the_other_ranks_carry_no_frames(monkeypatch):
    app, _ = _app(monkeypatch)
    assert app(prompt="a fox", output_type="latent").frames is None
    with pytest.raises(ValueError, match="output_type"):
        app(prompt="a fox", output_type="pil")

    helper, _ = _app(monkeypatch, video=False)  # a rank whose tiles went to rank 0
    out = helper(prompt="a fox")
    assert out.frames is None and out.latents is not None


def test_encode_broadcasts_rank0s_embeddings_under_the_denoisers_names(monkeypatch):
    app = object.__new__(hv15.TorchNeuronHunyuanVideo15Application)
    app.dtype, app.device, app.encoder_threads = torch.bfloat16, torch.device("cpu"), 2
    prompts = []

    def encode_prompt(prompt, device, dtype):
        prompts.append(prompt)
        return tuple(torch.full((1, 2), float(len(prompts)), dtype=torch.float32) for _ in range(4))

    app._encoder = SimpleNamespace(encode_prompt=encode_prompt)
    monkeypatch.setattr(hv15, "rank0_call",
                        lambda fn, *args, device, what, **kwargs: fn(*args, **kwargs))
    sent = []
    monkeypatch.setattr(hv15, "broadcast_from_rank0",
                        lambda tensors, count, device: sent.append(count) or list(tensors))

    embeds = app.encode("a fox", None, cfg=True)

    assert prompts == ["a fox", ""] and sent == [8]
    assert set(embeds) == {f"{p}{n}" for p in ("", "negative_") for n in hv15._EMBED_NAMES}
    assert embeds["prompt_embeds"].dtype == torch.bfloat16
    assert float(embeds["negative_prompt_embeds_mask_2"][0, 0]) == 2.0

    prompts.clear()
    assert set(app.encode("a fox", "blur", cfg=False)) == set(hv15._EMBED_NAMES)
    assert prompts == ["a fox"] and sent[-1] == 4
