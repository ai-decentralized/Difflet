"""CPU coverage for the Wan CUDA application.

No GPU: ``device="cpu"`` runs the load path a GPU host runs. The two experts are tiny diffusers
``WanTransformer3DModel`` twins (the recipe of ``tests/unit/backends/test_cuda_wan_transformer.py``)
saved as ``transformer/`` and ``transformer_2/``; ``model_index.json`` carries
``boundary_ratio: 0.875`` and ``scheduler/`` a UniPC flow config whose four steps are
999, 900, 750, 500 — two on each side of the boundary. UMT5 is never loaded: a fake text
encoder is injected with ``load_text_encoder=False, text_encoder=...`` (the UMT5 callable is
tested on its own against a fake ``UMT5EncoderModel``). The VAE is a tiny real
``AutoencoderKLWan`` where decoding is under test, and absent otherwise.

The spies wrap each expert's ``forward``, so every assertion is about calls that went through
the application's own device-moving DiT callable into the Difflet module.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel

from difflet.backends.cuda.wan.application import DEFAULT_GUIDANCE_SCALE_2
from difflet.backends.gpu.application import create_gpu_application
from difflet.pipeline.parallel_config import CP_MODES, DiffletParallelConfig

# The tiny expert of tests/unit/backends/test_cuda_wan_transformer.py.
TINY = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=8,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=32,
    ffn_dim=32,
    num_layers=1,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
)
# 16x16 pixels, 5 frames -> a 2x2x2 latent (vae 8x spatial, 4x temporal).
SHAPE = {"height": 16, "width": 16, "num_frames": 5}
TEXT_SEQ_LEN = 6
LATENT_SHAPE = (1, 4, 2, 2, 2)
BOUNDARY = 0.875 * 1000
TINY_VAE = dict(
    base_dim=8,
    z_dim=4,
    dim_mult=[1, 1, 1, 1],
    num_res_blocks=1,
    temperal_downsample=[False, True, True],
    latents_mean=[0.1, -0.2, 0.3, 0.0],
    latents_std=[1.5, 0.5, 2.0, 1.0],
)


@pytest.fixture(autouse=True)
def _cpu_backend(monkeypatch):
    monkeypatch.setenv("DIFFLET_BACKEND", "cpu")


# ------------------------------------------------------------------ fixtures


def _write_model(root, *, transformer_2=True, vae=False, boundary_ratio=0.875):
    """A diffusers-shaped Wan 2.2 snapshot: experts, model_index, scheduler, optional VAE.

    ``boundary_ratio=None`` leaves the key out, as a Wan 2.1 ``model_index.json`` does.
    """
    for seed, name in ((0, "transformer"), (1, "transformer_2")):
        if name == "transformer_2" and not transformer_2:
            continue
        torch.manual_seed(seed)
        WanTransformer3DModel(**TINY).eval().save_pretrained(str(root / name))
    index = {"_class_name": "WanPipeline"}
    if boundary_ratio is not None:
        index["boundary_ratio"] = boundary_ratio
    (root / "model_index.json").write_text(json.dumps(index))
    UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0
    ).save_pretrained(str(root / "scheduler"))
    reference_vae = None
    if vae:
        torch.manual_seed(2)
        reference_vae = AutoencoderKLWan(**TINY_VAE).eval()
        reference_vae.save_pretrained(str(root / "vae"))
    return reference_vae


class FakeTextEncoder:
    """Embeddings that depend on the token ids, so cond and uncond differ."""

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, attention_mask):
        self.calls.append((input_ids.clone(), attention_mask.clone()))
        ramp = torch.linspace(-1.0, 1.0, TINY["text_dim"])
        return torch.sin(input_ids.float()[..., None] * ramp)


class StubTokenizer:
    """``""`` is one token; any other prompt is three."""

    def __call__(self, prompts, padding, truncation, max_length, return_tensors):
        ids = torch.zeros(len(prompts), max_length, dtype=torch.int64)
        mask = torch.zeros(len(prompts), max_length, dtype=torch.int64)
        for row, prompt in enumerate(prompts):
            tokens = [1] if prompt == "" else [5, 6, 7]
            ids[row, : len(tokens)] = torch.tensor(tokens)
            mask[row, : len(tokens)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _build(root, *, parallel=None, dtype="bf16", **kwargs):
    return create_gpu_application(
        "wan",
        model_path=str(root),
        parallel=parallel or DiffletParallelConfig(tp_degree=1),
        dtype=dtype,
        shape=dict(SHAPE),
        text_seq_len=TEXT_SEQ_LEN,
        **kwargs,
    )


def _loaded_app(tmp_path, *, vae=False, dtype="fp32", snapshot=None, **kwargs):
    """``snapshot`` goes to ``_write_model`` (``dict(transformer_2=False,
    boundary_ratio=None)`` is a Wan 2.1 snapshot)."""
    root = tmp_path / "wan"
    reference_vae = _write_model(root, vae=vae, **(snapshot or {}))
    text_encoder = FakeTextEncoder()
    app = _build(
        root,
        dtype=dtype,
        device="cpu",
        load_text_encoder=False,
        text_encoder=text_encoder,
        load_vae=vae,
        **kwargs,
    )
    cache = tmp_path / "cache"
    app.compile(str(cache))
    app.load(str(cache), skip_warmup=True)
    app.pipeline._tokenizer = StubTokenizer()
    return app, text_encoder, reference_vae


def _spy_experts(monkeypatch, app):
    calls = []
    for name in ("transformer", "transformer_2"):
        expert = getattr(app, name)
        if expert is None:
            continue
        original = expert.forward

        def spy(hidden_states, timestep, encoder_hidden_states, _name=name, _orig=original):
            out = _orig(hidden_states, timestep, encoder_hidden_states)
            calls.append(
                SimpleNamespace(
                    expert=_name,
                    timestep=float(timestep[0]),
                    timestep_dtype=timestep.dtype,
                    text=encoder_hidden_states.detach().clone(),
                    out=out.detach().clone(),
                )
            )
            return out

        monkeypatch.setattr(expert, "forward", spy)
    return calls


def _spy_scheduler_steps(monkeypatch, pipeline):
    steps = []
    original = pipeline._scheduler_step

    def spy(noise_pred, timestep, latents, num_inference_steps):
        steps.append(SimpleNamespace(timestep=float(timestep), noise_pred=noise_pred.clone()))
        return original(noise_pred, timestep, latents, num_inference_steps)

    monkeypatch.setattr(pipeline, "_scheduler_step", spy)
    return steps


def _expected_timesteps(root, steps=4):
    scheduler = UniPCMultistepScheduler.from_pretrained(str(root / "scheduler"))
    scheduler.set_timesteps(steps)
    return [float(t) for t in scheduler.timesteps]


def _encoded(prompt):
    """What the orchestrator should hand the DiT for ``prompt`` (zero-padded fake embeds)."""
    tokenized = StubTokenizer()([prompt], "max_length", True, TEXT_SEQ_LEN, "pt")
    embeds = FakeTextEncoder()(tokenized["input_ids"], tokenized["attention_mask"])
    return embeds * tokenized["attention_mask"][..., None]


def _branches(call):
    """One guided step's stacked call on one GPU (``batched_cfg``): ``(uncond, cond)`` outputs
    and texts, the order the orchestrator stacks them in."""
    assert call.out.shape[0] == call.text.shape[0] == 2
    return (call.out[0:1], call.out[1:2]), (call.text[0:1], call.text[1:2])


# ------------------------------------------------------------------ residency / lifecycle


def test_both_experts_are_resident_by_default_on_cuda(tmp_path):
    from difflet.backends.cuda.wan.transformer import CudaWanTransformerApplication

    root = tmp_path / "wan"
    _write_model(root)
    app = _build(root, device="cpu")
    assert app.enable_transformer_2 is True
    assert isinstance(app.transformer, CudaWanTransformerApplication)
    assert isinstance(app.transformer_2, CudaWanTransformerApplication)
    # Each expert owns its own diffusers directory.
    assert app.transformer.model_path == str(root / "transformer")
    assert app.transformer_2.model_path == str(root / "transformer_2")
    assert app.transformer_2.dit_config.text_seq_len == TEXT_SEQ_LEN

    assert _build(root, device="cpu", enable_transformer_2=False).transformer_2 is None

    single = tmp_path / "wan21"
    # A Wan 2.1 snapshot has one expert and no boundary ratio: no second expert, no error.
    _write_model(single, transformer_2=False, boundary_ratio=None)
    assert _build(single, device="cpu").transformer_2 is None


def test_a_wan_22_snapshot_without_transformer_2_is_refused(tmp_path):
    # boundary_ratio in model_index.json marks a two-expert model; a missing transformer_2/
    # is a partial download, and running only the high-noise expert would be a silent
    # fallback.
    root = tmp_path / "wan"
    _write_model(root, transformer_2=False)
    with pytest.raises(FileNotFoundError, match="transformer_2") as excinfo:
        _build(root, device="cpu")
    assert str(root / "transformer_2") in str(excinfo.value)
    assert "two-expert" in str(excinfo.value)
    # Explicitly asking for one expert keeps working on the same snapshot.
    assert _build(root, device="cpu", enable_transformer_2=False).transformer_2 is None


def test_compile_and_load_cover_both_experts(tmp_path):
    root = tmp_path / "wan"
    _write_model(root)
    app = _build(root, dtype="fp32", device="cpu", load_text_encoder=False, load_vae=False)
    cache = tmp_path / "cache"
    assert app.has_compiled_artifacts(str(cache)) is False
    app.compile(str(cache))
    # One artifact directory per expert: two shared would overwrite each other.
    assert (cache / "transformer" / "cuda_manifest.json").is_file()
    assert (cache / "transformer_2" / "cuda_manifest.json").is_file()
    assert app.has_compiled_artifacts(str(cache)) is True
    app.load(str(cache))  # with warm-up: each expert runs its example inputs
    assert app.transformer.is_loaded and app.transformer_2.is_loaded
    assert app.pipeline.transformer is not None and app.pipeline.transformer_2 is not None
    assert app.pipeline.boundary_ratio == pytest.approx(0.875)

    (cache / "transformer_2" / "cuda_manifest.json").unlink()
    assert app.has_compiled_artifacts(str(cache)) is False


def test_dit_input_contract_matches_the_expert(tmp_path):
    root = tmp_path / "wan"
    _write_model(root)
    contract = _build(root, device="cpu").dit_input_contract()
    assert contract["hidden_states"] == {"shape": LATENT_SHAPE, "dtype": torch.bfloat16}
    assert contract["timestep"] == {"shape": (1,), "dtype": torch.bfloat16}
    assert contract["encoder_hidden_states"] == {
        "shape": (1, TEXT_SEQ_LEN, TINY["text_dim"]),
        "dtype": torch.bfloat16,
    }


def test_cfg_parallel_experts_take_the_batch_of_two(tmp_path, monkeypatch):
    """Under CFG-parallel each expert is compiled and warmed up at batch 2 — the
    [uncond, cond] stack the orchestrator's cfg branch hands it — on a cfg=2 mesh."""
    from difflet.pipeline.parallel_mesh import MeshSpec

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    root = tmp_path / "wan"
    _write_model(root)
    app = _build(
        root, parallel=DiffletParallelConfig(tp_degree=1, cfg_parallel_enabled=True), device="cpu"
    )
    for expert in (app.transformer, app.transformer_2):
        assert expert.dit_config.cfg_parallel_enabled is True
        assert expert.dit_config.batch_size == 2
        assert expert.config == MeshSpec(cfg=2, tp=1)
    contract = app.dit_input_contract()
    assert contract["hidden_states"]["shape"] == (2,) + LATENT_SHAPE[1:]
    assert contract["timestep"]["shape"] == (2,)
    assert contract["encoder_hidden_states"]["shape"] == (2, TEXT_SEQ_LEN, TINY["text_dim"])


@pytest.mark.parametrize("cp_mode", CP_MODES)
def test_context_parallel_experts_shard_the_sequence_on_a_cp_mesh(tmp_path, monkeypatch, cp_mode):
    """--cp-degree 2: both experts are context-parallel in the requested mode on a cp=2 mesh,
    at the requested batch (every rank runs the orchestrator's calls unchanged)."""
    from difflet.pipeline.parallel_mesh import MeshSpec

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    root = tmp_path / "wan"
    _write_model(root)
    parallel = DiffletParallelConfig(tp_degree=1, cp_degree=2, cp_mode=cp_mode)
    app = _build(root, parallel=parallel, device="cpu")
    for expert in (app.transformer, app.transformer_2):
        assert expert.dit_config.context_parallel_enabled is True
        assert expert.dit_config.cp_mode == cp_mode
        assert expert.dit_config.batch_size == 1
        assert expert.config == MeshSpec(cp=2, tp=1)


def test_cfg_parallel_off_keeps_the_requested_batch(tmp_path):
    root = tmp_path / "wan"
    _write_model(root)
    app = _build(root, device="cpu")
    assert app.transformer.dit_config.cfg_parallel_enabled is False
    assert app.transformer.dit_config.batch_size == 1


def test_one_gpu_batches_cfg_and_warms_up_at_two(tmp_path, monkeypatch):
    """One GPU: the orchestrator stacks a guided step's branches (``batched_cfg``), so each
    expert warms up at batch 2; the input contract keeps the requested batch. Under CFG, context
    or tensor parallelism the experts keep their own batching."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    root = tmp_path / "wan"
    _write_model(root)
    app, _, _ = _loaded_app(tmp_path)
    for expert, dit in (
        (app.transformer, app.pipeline.transformer),
        (app.transformer_2, app.pipeline.transformer_2),
    ):
        assert expert.batched_cfg is True and dit.batched_cfg is True
        assert expert.get_example_inputs()[0].shape[0] == 2
        assert expert.dit_config.batch_size == 1
    assert app.dit_input_contract()["hidden_states"]["shape"] == LATENT_SHAPE
    for parallel in (
        DiffletParallelConfig(tp_degree=1, cfg_parallel_enabled=True),
        DiffletParallelConfig(tp_degree=1, cp_degree=2),
        DiffletParallelConfig(tp_degree=2),
    ):
        built = _build(root, parallel=parallel, device="cpu")
        assert built.transformer.batched_cfg is False


def test_the_dit_callable_moves_a_request_text_once(tmp_path, monkeypatch):
    """The orchestrator hands the same text tensor every step: it crosses to the device once,
    as the same device tensor (cached_forward's key), and is dropped after the request."""
    from difflet.backends.cuda.wan.application import _CudaDiT

    seen = []

    class _Expert:
        module = None  # not loaded: release() has no text K/V to drop

        def __call__(self, h, t, e):
            seen.append(e)
            return h

    dit = _CudaDiT(_Expert(), torch.float32, "cpu")
    text = torch.ones(1, 6, 16, dtype=torch.float64)  # a dtype change makes .to() copy
    latents, timestep = torch.ones(LATENT_SHAPE), torch.tensor([999.0])
    dit(latents, timestep, text)
    dit(latents, timestep, text)
    assert seen[0] is seen[1] and seen[0] is not text
    text.add_(1)  # in place: a new version, a new copy with the new values
    dit(latents, timestep, text)
    assert seen[2] is not seen[1] and torch.equal(seen[2], text.float())
    dit(latents, timestep, text.clone())
    assert seen[3] is not seen[2]
    dit.release()
    assert dit._text is None

    app, _, _ = _loaded_app(tmp_path)
    texts = []
    original = app.transformer.forward

    def spy(hidden_states, timestep, encoder_hidden_states):
        texts.append(encoder_hidden_states)
        return original(hidden_states, timestep, encoder_hidden_states)

    monkeypatch.setattr(app.transformer, "forward", spy)
    app.generate("a cat", num_inference_steps=4, guidance_scale=4.0, seed=0, output_type="latent")
    assert len(texts) == 2 and texts[0] is texts[1]  # the high-noise expert's two steps
    assert app.pipeline.transformer._text is None and app.pipeline.transformer_2._text is None


def test_generate_refuses_a_batch_of_prompts(tmp_path):
    app, _, _ = _loaded_app(tmp_path)
    with pytest.raises(NotImplementedError, match="not supported"):
        app.generate(["a cat", "a dog"], num_inference_steps=1, output_type="latent")


# ------------------------------------------------------------------ the denoise loop


@pytest.mark.parametrize("enable_transformer_2", [True, False])
def test_generate_routes_steps_to_the_boundary_expert(tmp_path, monkeypatch, enable_transformer_2):
    app, _, _ = _loaded_app(tmp_path, enable_transformer_2=enable_transformer_2)
    calls = _spy_experts(monkeypatch, app)
    latents = app.generate(
        "a cat",
        num_inference_steps=4,
        guidance_scale=1.0,
        guidance_scale_2=1.0,
        seed=0,
        output_type="latent",
    )
    assert latents.shape == LATENT_SHAPE and latents.dtype == torch.float32

    timesteps = _expected_timesteps(tmp_path / "wan")
    assert timesteps == [999.0, 900.0, 750.0, 500.0]  # two steps on each side of 875
    assert [c.timestep for c in calls] == timesteps  # guidance 1.0: one pass per step
    if enable_transformer_2:
        expected = ["transformer" if t >= BOUNDARY else "transformer_2" for t in timesteps]
    else:
        expected = ["transformer"] * 4  # the high-noise expert runs every step
    assert [c.expert for c in calls] == expected


# bf16 rounds integers in [512, 1024) to multiples of 4: 999 -> 1000, 750 -> 752 (ties to even).
EXACT_TIMESTEPS = [999.0, 900.0, 750.0, 500.0]
BF16_TIMESTEPS = [1000.0, 900.0, 752.0, 500.0]


def _bf16_timestep_calls(tmp_path, monkeypatch, **kwargs):
    app, _, _ = _loaded_app(tmp_path, dtype="bf16", **kwargs)
    calls = _spy_experts(monkeypatch, app)
    app.generate(
        "a cat",
        num_inference_steps=4,
        guidance_scale=1.0,
        guidance_scale_2=1.0,
        seed=0,
        output_type="latent",
    )
    assert _expected_timesteps(tmp_path / "wan") == EXACT_TIMESTEPS
    assert [c.expert for c in calls] == ["transformer"] * 2 + ["transformer_2"] * 2
    return app, calls


def test_cuda_dit_passes_fp32_timestep_by_default(tmp_path, monkeypatch):
    # diffusers' WanPipeline hands the DiT UniPC's exact integer; so does the CUDA DiT, in a
    # bf16 model, through both experts.
    from difflet.backends.cuda.wan.application import _CudaDiT

    assert _CudaDiT(lambda *a: a[0], torch.bfloat16, "cpu").timestep_dtype is torch.float32
    app, calls = _bf16_timestep_calls(tmp_path, monkeypatch)
    assert app.pipeline.transformer.timestep_dtype is torch.float32
    assert app.pipeline.transformer_2.timestep_dtype is torch.float32
    assert [c.timestep_dtype for c in calls] == [torch.float32] * 4
    assert [c.timestep for c in calls] == EXACT_TIMESTEPS  # 999 stays 999.0


def test_timestep_dtype_model_restores_the_bf16_cast(tmp_path, monkeypatch):
    app, calls = _bf16_timestep_calls(tmp_path, monkeypatch, timestep_dtype="model")
    assert app.pipeline.transformer.timestep_dtype is torch.bfloat16
    assert app.pipeline.transformer_2.timestep_dtype is torch.bfloat16
    assert [c.timestep_dtype for c in calls] == [torch.bfloat16] * 4
    assert [c.timestep for c in calls] == BF16_TIMESTEPS  # 999 becomes 1000.0


@pytest.mark.parametrize("value", ["bfloat16", "fp32", torch.float32, torch.bfloat16, ""])
def test_timestep_dtype_rejects_anything_but_float32_or_model(tmp_path, value):
    with pytest.raises(ValueError, match="timestep_dtype"):
        _build(tmp_path, timestep_dtype=value)


def test_timestep_dtype_none_is_the_default_float32(tmp_path):
    # None = unset, the convention the kwarg refusal reads too.
    app = _build(tmp_path, timestep_dtype=None)
    assert app.timestep_dtype is torch.float32


def test_generate_runs_cond_and_uncond_passes(tmp_path, monkeypatch):
    app, text_encoder, _ = _loaded_app(tmp_path)
    calls = _spy_experts(monkeypatch, app)
    steps = _spy_scheduler_steps(monkeypatch, app.pipeline)
    app.generate(
        "a cat",
        num_inference_steps=4,
        guidance_scale=4.0,
        guidance_scale_2=4.0,
        seed=0,
        output_type="latent",
    )

    # One GPU: each step's cond and uncond passes are one stacked batch-2 call.
    assert len(calls) == 4
    cond_text, uncond_text = _encoded("a cat"), _encoded("")
    assert not torch.equal(cond_text, uncond_text)
    for call, step in zip(calls, steps):
        assert call.timestep == step.timestep and call.timestep_dtype is torch.float32
        (uncond, cond), (uncond_in, cond_in) = _branches(call)
        torch.testing.assert_close(cond_in, cond_text)
        # negative_prompt=None: the orchestrator encodes "" (a real EOS embedding).
        torch.testing.assert_close(uncond_in, uncond_text)
        torch.testing.assert_close(step.noise_pred, uncond + 4.0 * (cond - uncond))
    # The prompt and the empty negative are each encoded once per call to the encoder.
    assert {int(mask.sum()) for _, mask in text_encoder.calls} == {1, 3}


def test_guidance_scale_2_is_used_below_the_boundary(tmp_path, monkeypatch):
    app, _, _ = _loaded_app(tmp_path)
    calls = _spy_experts(monkeypatch, app)
    steps = _spy_scheduler_steps(monkeypatch, app.pipeline)
    app.generate(
        "a cat",
        num_inference_steps=4,
        guidance_scale=4.0,
        guidance_scale_2=2.0,
        seed=0,
        output_type="latent",
    )

    assert [s.timestep for s in steps] == _expected_timesteps(tmp_path / "wan")
    for call, step in zip(calls, steps, strict=True):
        (uncond, cond), _ = _branches(call)
        scale = 4.0 if step.timestep >= BOUNDARY else 2.0
        assert call.expert == ("transformer" if scale == 4.0 else "transformer_2")
        torch.testing.assert_close(step.noise_pred, uncond + scale * (cond - uncond))
    # The low-noise steps really did not use 4.0 (the outputs differ enough to tell).
    (low_uncond, low_cond), _ = _branches(calls[-1])
    assert not torch.allclose(steps[-1].noise_pred, low_uncond + 4.0 * (low_cond - low_uncond))


def test_guidance_scale_2_defaults_to_wan_22s_low_noise_scale(tmp_path, monkeypatch):
    app, _, _ = _loaded_app(tmp_path)
    calls = _spy_experts(monkeypatch, app)
    steps = _spy_scheduler_steps(monkeypatch, app.pipeline)
    app.generate("a cat", num_inference_steps=4, guidance_scale=4.0, seed=0, output_type="latent")

    for call, step in zip(calls, steps, strict=True):
        (uncond, cond), _ = _branches(call)
        scale = 4.0 if step.timestep >= BOUNDARY else DEFAULT_GUIDANCE_SCALE_2
        torch.testing.assert_close(step.noise_pred, uncond + scale * (cond - uncond))


def test_a_snapshot_without_a_boundary_refuses_guidance_scale_2(tmp_path, monkeypatch):
    # Wan 2.1: one transformer, no boundary_ratio. The orchestrator would accept
    # guidance_scale_2 and never read it, so the application refuses it before any step.
    app, _, _ = _loaded_app(tmp_path, snapshot=dict(transformer_2=False, boundary_ratio=None))
    calls = _spy_experts(monkeypatch, app)
    steps = _spy_scheduler_steps(monkeypatch, app.pipeline)
    with pytest.raises(ValueError, match="guidance_scale_2 has no effect") as excinfo:
        app.generate(
            "a cat",
            num_inference_steps=4,
            guidance_scale=5.0,
            guidance_scale_2=5.0,
            seed=0,
            output_type="latent",
        )
    assert "boundary_ratio" in str(excinfo.value)
    assert calls == [] and steps == []

    app.generate("a cat", num_inference_steps=4, guidance_scale=5.0, seed=0, output_type="latent")
    assert {c.expert for c in calls} == {"transformer"}
    assert len(steps) == 4
    for call, step in zip(calls, steps, strict=True):
        (uncond, cond), _ = _branches(call)
        torch.testing.assert_close(step.noise_pred, uncond + 5.0 * (cond - uncond))


def test_generate_is_seeded_on_the_host_and_one_shape(tmp_path):
    app, _, _ = _loaded_app(tmp_path)
    kwargs = dict(num_inference_steps=2, guidance_scale=1.0, guidance_scale_2=1.0)
    first = app.generate("a cat", seed=7, output_type="latent", **kwargs)
    again = app.generate("a cat", seed=7, output_type="latent", **kwargs)
    torch.testing.assert_close(first, again)
    noise = torch.randn(LATENT_SHAPE, generator=torch.Generator().manual_seed(3))
    verbatim = app.generate("a cat", latents=noise, output_type="latent", **kwargs)
    torch.testing.assert_close(
        verbatim, app.generate("a cat", latents=noise.clone(), output_type="latent", **kwargs)
    )
    with pytest.raises(ValueError, match="num_frames"):
        app.generate("a cat", num_frames=9, output_type="latent", **kwargs)
    # The orchestrator's own refusal: no decoder was loaded or injected.
    with pytest.raises(ValueError, match="VAE decoder"):
        app.generate("a cat", seed=0, output_type="pt", **kwargs)


def test_a_device_loop_draws_the_same_noise_and_returns_host_latents(tmp_path, monkeypatch):
    # On one GPU generate draws the seeded noise itself, on the host as the orchestrator would,
    # and moves it to the device for the loop (here the CPU stands in for it).
    app, _, _ = _loaded_app(tmp_path)
    kwargs = dict(num_inference_steps=2, guidance_scale=1.0, guidance_scale_2=1.0)
    host = app.generate("a cat", seed=7, output_type="latent", **kwargs)
    monkeypatch.setattr(app, "_device_loop", lambda: True)
    on_device = app.generate("a cat", seed=7, output_type="latent", **kwargs)
    assert on_device.device.type == "cpu"
    torch.testing.assert_close(on_device, host, rtol=0, atol=0)


def test_the_device_loop_is_one_cuda_gpu(tmp_path):
    app, _, _ = _loaded_app(tmp_path)
    assert not app._device_loop()  # a CPU device keeps the host loop
    app.device = torch.device("cuda")  # read only by the predicate here; no device is touched
    assert app._device_loop()
    app.parallel = DiffletParallelConfig(tp_degree=1, cfg_parallel_enabled=True)
    assert not app._device_loop()


# ------------------------------------------------------------------ the callables


def test_dit_callable_moves_to_the_model_dtype_and_returns_host_tensors():
    from difflet.backends.cuda.wan.application import _CudaDiT

    seen = []

    def expert(hidden_states, timestep, encoder_hidden_states):
        seen.append((hidden_states, timestep, encoder_hidden_states))
        return hidden_states * 2

    expert.dit_config = SimpleNamespace(cfg_parallel_enabled=False)
    # The model-dtype timestep (``timestep_dtype="model"``); the fp32 default has its own test.
    dit = _CudaDiT(expert, torch.bfloat16, torch.device("cpu"), timestep_dtype=torch.bfloat16)
    assert dit.dtype is torch.bfloat16  # the orchestrator casts per step from this
    assert dit.config.cfg_parallel_enabled is False
    out = dit(torch.ones(LATENT_SHAPE), torch.tensor([999.0]), torch.ones(1, 6, 16))
    assert {t.dtype for t in seen[0]} == {torch.bfloat16}
    assert out.device.type == "cpu" and out.dtype == torch.bfloat16
    assert torch.equal(out, torch.full(LATENT_SHAPE, 2.0, dtype=torch.bfloat16))
    # Latents already on the device (the one-GPU loop) get their output back there; the meta
    # device stands in for a GPU.
    meta = _CudaDiT(expert, torch.bfloat16, torch.device("meta"), timestep_dtype=torch.bfloat16)
    out = meta(torch.ones(LATENT_SHAPE, device="meta"), torch.tensor([999.0]), torch.ones(1, 6, 16))
    assert out.device.type == "meta"


def test_text_encoder_callable_pads_to_text_seq_len(tmp_path, monkeypatch):
    import transformers

    from difflet.backends.cuda.wan.application import _CudaTextEncoder

    class FakeUMT5(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, input_ids, attention_mask):
            self.calls.append((input_ids.clone(), attention_mask.clone()))
            hidden = input_ids.float()[..., None] + torch.arange(16.0) / 16  # fp32
            return SimpleNamespace(last_hidden_state=hidden)

    fake = FakeUMT5()
    loads = []

    def from_pretrained(path, **kwargs):
        loads.append((path, kwargs))
        return fake

    monkeypatch.setattr(transformers.UMT5EncoderModel, "from_pretrained", from_pretrained)
    encoder = _CudaTextEncoder(str(tmp_path), 16, 8, torch.bfloat16, torch.device("cpu"))
    ((path, load_kwargs),) = loads
    assert path == str(tmp_path / "text_encoder")
    assert load_kwargs["dtype"] is torch.bfloat16

    input_ids = torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0], [8, 9, 0, 0, 0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]])
    embeds = encoder(input_ids, mask)

    # The model sees only the valid prefix (the longest row's), not the 512-style padding.
    ((seen_ids, seen_mask),) = fake.calls
    assert seen_ids.shape == (2, 3) and torch.equal(seen_mask, mask[:, :3])
    assert embeds.shape == (2, 8, 16)
    assert embeds.dtype is torch.bfloat16 and embeds.device.type == "cpu"
    expected = (input_ids.float()[..., None] + torch.arange(16.0) / 16) * mask[..., None]
    torch.testing.assert_close(embeds, expected.to(torch.bfloat16))
    # Zero past each row's mask, including row 1's position 2 inside the trimmed prefix.
    assert embeds[0, 3:].eq(0).all() and embeds[1, 2:].eq(0).all()


def test_vae_decoder_callable_exposes_config_and_decodes(tmp_path):
    from difflet.backends.cuda.wan.application import _CudaVaeDecoder

    torch.manual_seed(2)
    vae = AutoencoderKLWan(**TINY_VAE).eval()
    decoder = _CudaVaeDecoder(vae)
    # _decode_latents reads these to denormalise exactly as diffusers' WanPipeline does.
    assert list(decoder.config.latents_mean) == TINY_VAE["latents_mean"]
    assert list(decoder.config.latents_std) == TINY_VAE["latents_std"]
    assert decoder.dtype is torch.float32

    latents = torch.randn(LATENT_SHAPE)
    frames = decoder(latents)
    with torch.no_grad():
        expected = vae.decode(latents, return_dict=False)[0]
    assert frames.shape == (1, 3, 5, 16, 16)
    assert frames.dtype is torch.float32 and frames.device.type == "cpu"
    torch.testing.assert_close(frames, expected)  # nothing else: no post-processing
    assert frames.min() >= -1.0 and frames.max() <= 1.0


def test_generate_pt_decodes_through_the_vae(tmp_path, monkeypatch):
    app, _, reference_vae = _loaded_app(tmp_path, vae=True)
    assert app.pipeline.vae_decoder is app.vae_decoder
    kwargs = dict(num_inference_steps=2, guidance_scale=1.0, guidance_scale_2=1.0, seed=0)
    latents = app.generate("a cat", output_type="latent", **kwargs)
    frames = app.generate("a cat", output_type="pt", **kwargs)

    mean = torch.tensor(TINY_VAE["latents_mean"]).view(1, -1, 1, 1, 1)
    std = torch.tensor(TINY_VAE["latents_std"]).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        expected = reference_vae.decode(latents * std + mean, return_dict=False)[0]
    assert frames.shape == (1, 3, 5, 16, 16) and frames.dtype is torch.float32
    torch.testing.assert_close(frames, expected)


# ------------------------------------------------------------------ TeaCache (fixed cadence)

TEACACHE_STEPS = 14  # the controller's window is [5, 9): cadence 2 may skip steps 6 and 8


def _run_steps(calls):
    """The timesteps whose step ran the DiT (a CFG step makes one or two calls)."""
    return list(dict.fromkeys(call if isinstance(call, float) else call.timestep for call in calls))


@pytest.mark.parametrize(
    "snapshot,cadence,skipped",
    [
        ({}, None, []),
        # Wan 2.2: the low-noise expert takes over at step 5, and the switch drops the cached
        # residual, so step 6 has no residual to reuse and runs the DiT.
        ({}, 2, [8]),
        # Wan 2.1: one transformer, no switch.
        (dict(transformer_2=False, boundary_ratio=None), 2, [6, 8]),
    ],
)
def test_teacache_cadence_skips_the_scheduled_steps(
    tmp_path, monkeypatch, snapshot, cadence, skipped
):
    app, _, _ = _loaded_app(tmp_path, snapshot=snapshot, teacache_cadence=cadence)
    assert (app.pipeline._teacache_controller is None) is (cadence is None)
    calls = _spy_experts(monkeypatch, app)
    app.generate("a cat", num_inference_steps=TEACACHE_STEPS, seed=0, output_type="latent")
    timesteps = _expected_timesteps(tmp_path / "wan", TEACACHE_STEPS)
    assert timesteps[4] >= BOUNDARY > timesteps[5]
    assert _run_steps(calls) == [t for i, t in enumerate(timesteps) if i not in skipped]


# Every layout Wan runs on two GPUs: one CFG branch, one sequence shard or one tensor shard per
# rank. 32x32 pixels give each latent frame four patch tokens, which --sp divides.
TWO_RANK_LAYOUTS = {
    "cfg": dict(cfg_parallel_enabled=True),
    **{f"cp-{mode}": dict(cp_degree=2, cp_mode=mode) for mode in CP_MODES},
    "tp": dict(tp_degree=2),
    "tp-sp": dict(tp_degree=2, sp_enabled=True),
}


def _teacache_rank(rank: int, root: str, work_dir: str) -> None:
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm

    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{work_dir}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        results = {}
        for name, layout in TWO_RANK_LAYOUTS.items():
            app = create_gpu_application(
                "wan",
                model_path=root,
                parallel=DiffletParallelConfig(**layout),
                dtype="fp32",
                shape=dict(SHAPE, height=32, width=32),
                text_seq_len=TEXT_SEQ_LEN,
                device="cpu",
                load_text_encoder=False,
                text_encoder=FakeTextEncoder(),
                load_vae=False,
                teacache_cadence=2,
            )
            cache = Path(work_dir) / f"{name}-{rank}"
            app.compile(str(cache))
            app.load(str(cache), skip_warmup=True)
            app.pipeline._tokenizer = StubTokenizer()
            calls = []
            for expert in (app.transformer, app.transformer_2):
                expert.register_forward_pre_hook(lambda _m, args: calls.append(float(args[1][0])))
            latents = app.generate(
                "a cat", num_inference_steps=TEACACHE_STEPS, seed=0, output_type="latent"
            )
            results[name] = (calls, latents)
            pm.destroy_parallel_mesh()
        torch.save(results, Path(work_dir) / f"rank-{rank}.pt")
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
def test_teacache_cadence_skips_the_same_steps_on_every_rank(tmp_path, monkeypatch):
    """Under CFG, context and tensor parallelism each rank runs the whole denoise loop and the
    expert's collectives: both ranks must skip the same steps (else one waits in a collective
    the other never joins) and end on the same latents."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    root = tmp_path / "wan"
    _write_model(root)
    timesteps = _expected_timesteps(root, TEACACHE_STEPS)
    # The ranks bind difflet.ops to the CUDA backend's gloo-capable collectives on their fresh
    # import, and unpickle _teacache_rank by this module's importlib name: put tests/ on their
    # sys.path.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    mp.spawn(_teacache_rank, args=(str(root), str(tmp_path)), nprocs=2, join=True)
    assert not dist.is_initialized()

    ranks = [torch.load(tmp_path / f"rank-{rank}.pt") for rank in range(2)]
    for name in TWO_RANK_LAYOUTS:
        (calls, latents), (calls_1, latents_1) = (result[name] for result in ranks)
        assert calls == calls_1, name
        assert _run_steps(calls) == timesteps[:8] + timesteps[9:], name  # step 8 skipped
        assert torch.equal(latents, latents_1), name
