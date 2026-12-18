"""Furiosa RNGD serving contracts: platform, generic Furiosa flow, TeaCache, and resident."""

from __future__ import annotations

import asyncio
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from difflet.backends.furiosa import serving
from difflet.backends.furiosa.minimax_h3 import teacache
from difflet.backends.furiosa.minimax_h3.resident import (
    EncodedPrompt,
    Resident,
    _latent_stats,
)
from difflet.pipeline.parallel_config import DiffletParallelConfig
from difflet.pipeline.teacache import TeaCacheCalibration
from difflet.platforms import furiosa
from difflet.serving import model_registry
from difflet.serving import types as st
from difflet.serving.errors import DiffletServingError
from difflet.serving.options import ServeOptions

_CAL = TeaCacheCalibration(
    "minimax_h3", "768x1344", 5, (0.0, 1.0), 0.5, 1, 1, accumulate=True, target_speedup=1.5
)


def test_registry_resolution(monkeypatch, capsys):
    """Furiosa resolves MiniMax-H3 via ModelEntry.backends and refuses unsupported models/CLI."""
    monkeypatch.setenv("DIFFLET_BACKEND", "furiosa")
    meta = model_registry.resolve_serving_model(
        ServeOptions(model_id="MiniMaxAI/MiniMax-H3")
    ).metadata
    assert meta.model_type == "minimax_h3" and meta.input_keyframes is False
    assert meta.teacache_modes == frozenset({"adaptive", "cadence", "online"})
    assert meta.artifact_preparer_factory.endswith(":ArtifactPreparer")
    assert meta.request_validator_factory is not None
    assert meta.request_validator_factory.endswith(":RequestValidator")
    assert meta.orchestrator_factory.endswith(":StageAdapter")

    with pytest.raises(DiffletServingError, match="not enabled"):
        model_registry.resolve_serving_model(ServeOptions(model_id="black-forest-labs/FLUX.1-dev"))
    with pytest.raises(DiffletServingError, match="teacache-speedup"):
        model_registry.resolve_serving_model(
            ServeOptions(model_id="MiniMaxAI/MiniMax-H3", teacache_calibration="/tmp/cal.json")
        )

    cli_main = importlib.import_module("difflet.cli.main")
    with pytest.raises(SystemExit) as exc:
        cli_main.main(["run", "--model-id", "MiniMaxAI/MiniMax-H3", "--prompt", "hi"])
    assert exc.value.code == 2 and "difflet serve" in capsys.readouterr().err


def test_platform_replicas(monkeypatch):
    """FuriosaPlatform counts 4-chip groups and refuses DP above visible capacity."""
    platform = furiosa.FuriosaPlatform()
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0,1,2,3,4")
    assert platform.device_count() == 1
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0,1,2,3,4,5,6,7,8")
    assert platform.device_count() == 2

    monkeypatch.setenv("DIFFLET_BACKEND", "furiosa")
    for raw in ("0,1,2", ",", "0,,1,2,3"):
        monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", raw)
        with pytest.raises(DiffletServingError, match="FURIOSA_VISIBLE_CHIPS"):
            model_registry.resolve_serving_model(
                ServeOptions(model_id="MiniMaxAI/MiniMax-H3", replicas=2)
            )


def test_teacache_contract():
    """TeaCache parsing returns TeaCacheCalibration and drives Difflet's TeaCacheController."""
    assert teacache.parse(_stub()) is None
    cadence = teacache.parse(_stub(teacache_cadence=2))
    assert isinstance(cadence, TeaCacheCalibration) and cadence.cadence == 2
    adaptive = teacache.parse(_stub(teacache_speedup=1.2, teacache_calibration_data=_CAL))
    assert adaptive is _CAL

    assert teacache.controller(None, steps=5) is None
    assert teacache.controller(adaptive, steps=5) is None

    for bad in (
        _stub(teacache_cadence=2, teacache_online_delta=0.1),
        _stub(teacache_cadence=True),
        _stub(teacache_cadence=1),
        _stub(teacache_online_delta=0.0),
        _stub(teacache_cadence=2, teacache_calibration_data=_CAL),
        _stub(teacache_speedup=2.0, teacache_calibration_data=_CAL),
    ):
        with pytest.raises(ValueError):
            teacache.parse(bad)

    ctrl = teacache.controller(adaptive, steps=6)
    assert ctrl is not None and ctrl.calibration.num_steps == 5
    signals = [None, (0.2, 1.0), (0.2, 1.0), (float("nan"), 1.0), (0.2, 1.0)]
    decisions = []
    for idx, signal in enumerate(signals):

        class _Prep:
            def forward_cached(self, decide, sig=signal):
                decisions.append(decide(sig))
                return SimpleNamespace(to_host=lambda: (None, None))

        _, ran_full = teacache.step(_Prep(), ctrl, idx)
        pred = torch.full((1, 2, 2), float(idx + 1))
        if ran_full:
            ctrl.record_full_step(pred)
        else:
            ctrl.skip_noise_pred()
            ctrl.prev_noise_pred = pred.detach()
    assert decisions == [True, True, False, True, True] and ctrl.skipped_steps == 1


def test_resident_denoise(monkeypatch, tmp_path):
    """Resident.denoise pre-stages invariants once, drives cached path, and validates shapes."""
    mod = ModuleType("furiosa_opt_engine")
    setattr(mod, "HostTensor", SimpleNamespace(from_dlpack=lambda t: t.clone()))
    monkeypatch.setitem(sys.modules, "furiosa_opt_engine", mod)
    seen: list[dict] = []

    class FakeScheduler:
        timesteps = torch.tensor([0.8, 0.4, 0.2])

        def set_timesteps(self, steps: int, device: str = "cpu") -> None:
            del device
            self.timesteps = torch.linspace(1.0, 0.1, max(steps - 1, 1))

        def step(self, pred, _t, sample, return_dict: bool = False):
            del return_dict
            return (sample - 0.1 * pred,)

    class FakeTransformer:
        def __init__(self, bad_v: bool = False) -> None:
            self.bad_v = bad_v

        def reset_cache(self) -> None:
            pass

        def prepare(self, **kwargs):
            seen.append(kwargs)
            n_v = 1 if self.bad_v else len(kwargs["video_rows"])
            n_a = len(kwargs["audio_rows"])
            out = (np.ones((n_v, 96), np.float32), np.zeros((n_a, 32), np.float32))
            res = SimpleNamespace(to_host=lambda: out)

            class _P:
                def forward(self):
                    return res

                def forward_cached(self, decide):
                    seen.append({"cached": True, "full": decide((0.1, 1.0))})
                    return res

            return _P()

    resident = Resident(
        model_dir=str(tmp_path),
        resolved_source_id="a" * 40,
        height=64,
        width=64,
        num_frames=124,
        max_text_tokens=64,
        log=lambda _m: None,
        cache=teacache.parse(_stub(teacache_cadence=2)),
    )
    resident.pipeline = SimpleNamespace(transformer=FakeTransformer())
    resident.video_scheduler = FakeScheduler()
    resident.audio_scheduler = FakeScheduler()
    prompt = EncodedPrompt(hidden=torch.ones((2, 5120), dtype=torch.bfloat16), num_tokens=2)
    ctrl = teacache.controller(resident.cache, steps=3)

    latents = resident.denoise(prompt, steps=3, seed=0, cache=ctrl)
    assert latents.video_latents.shape == (1, 24, 37, 4, 4)
    assert latents.audio_latents.shape == (2, 32, 207)
    assert seen[0]["prompt"] is seen[2]["prompt"]
    assert seen[1] == {"cached": True, "full": True}

    resident.pipeline = SimpleNamespace(transformer=FakeTransformer(bad_v=True))
    with pytest.raises(RuntimeError, match="expected"):
        resident.denoise(prompt, steps=2, seed=0)


def test_validator_and_cancel(monkeypatch, tmp_path):
    """Validator enforces spec limits; resident resets transformer cache on cancellation."""
    runtime = _runtime(tmp_path)
    validator = serving.RequestValidator(runtime)
    validator._tokenizers["tokenizer"] = lambda text, add_special_tokens=False: {
        "input_ids": text.split()
    }

    validator.validate(_video_request())
    with pytest.raises(DiffletServingError, match="text-to-video"):
        validator.validate(
            _video_request(keyframes=(st.KeyframeInput(anchor="first", png=b"png"),))
        )
    with pytest.raises(DiffletServingError, match="2048"):
        validator.validate(_video_request(prompt=" ".join(["tok"] * 2049)))

    adapter = serving.StageAdapter("MiniMaxAI/MiniMax-H3")
    adapter.active_profile = runtime.profile
    smoke = adapter.smoke_request()
    try:
        assert smoke.video is not None and smoke.video.keyframes == ()
    finally:
        adapter._cleanup_smoke()

    with pytest.raises(ValueError, match="missing"):
        _latent_stats({}, tmp_path / "video_vae/config.json", 24, (1, -1, 1, 1, 1))

    resets, logs = [], []
    resident = Resident(
        model_dir=str(tmp_path),
        resolved_source_id="a" * 40,
        height=768,
        width=1344,
        num_frames=124,
        max_text_tokens=2048,
        log=logs.append,
        cache=_CAL,
    )
    resident.pipeline = SimpleNamespace(
        transformer=SimpleNamespace(reset_cache=lambda: resets.append(1))
    )
    resident.tokenizer = lambda text, add_special_tokens=False, return_tensors="pt": {
        "input_ids": torch.tensor([[1, 2]])
    }
    monkeypatch.setattr(
        resident,
        "encode",
        lambda _p: EncodedPrompt(hidden=torch.zeros((2, 5120)), num_tokens=2),
    )

    def cancel() -> None:
        raise asyncio.CancelledError("cancelled")

    with pytest.raises(asyncio.CancelledError):
        resident.generate("hi", steps=4, seed=0, on_step=cancel)
    assert len(resets) == 2
    assert any("3 DiT calls" in msg and "num_steps=5" in msg for msg in logs)


def _stub(**fields):
    base = dict(
        teacache_cadence=None,
        teacache_online_delta=None,
        teacache_speedup=None,
        teacache_calibration=None,
        teacache_calibration_data=None,
    )
    base.update(fields)
    return SimpleNamespace(**base)


def _runtime(tmp_path: Path, core_ids: tuple[int, ...] = (0,)) -> st.ResolvedRuntimeBundle:
    profile = st.ServingProfile(
        model_id="MiniMaxAI/MiniMax-H3",
        model_type="minimax_h3",
        height=768,
        width=1344,
        num_frames=124,
        parallel=DiffletParallelConfig(tp_degree=4),
        cache_dir=None,
        revision=None,
        dtype="bfloat16",
        output_modality="video",
        output_mime_type="video/mp4",
        output_fps=24,
        host_vae=False,
    )
    pdef = st.PipelineDefinition(
        "minimax_h3",
        (st.StageDefinition("pipeline", "opaque_pipeline", "pipeline", ("output",), True),),
    )
    proc = st.DistributedProcessEnvironment(1, 1, 0, 0)
    plan = st.RuntimePlan(
        mode="resident",
        profile_identity="h3-rngd",
        environment=st.RuntimeEnvironment(core_ids, None, None, None, proc, proc),
        allocations=(st.WorkerAllocationSpec("h3-rngd", 1, 1, 1),),
        stages=(
            st.StageRuntimeSpec(
                "pipeline", "h3-rngd", st.ParallelTopology(4, 1, 4), None, "furiosa"
            ),
        ),
    )
    source = st.ResolvedModelSource(
        "hf_snapshot", "MiniMaxAI/MiniMax-H3", None, str(tmp_path), "a" * 40
    )
    return st.ResolvedRuntimeBundle(profile, source, pdef, plan, (), st.ArtifactSet(()))


def _video_request(
    *, prompt: str = "a dog", keyframes: tuple[st.KeyframeInput, ...] = ()
) -> st.DiffletGenerateRequest:
    video = st.VideoGenerateOptions(
        num_frames=124,
        fps=24,
        output_target=st.FileOutputTarget("/tmp/s.mp4"),
        keyframes=keyframes,
    )
    return st.DiffletGenerateRequest(
        request_id="r",
        model="MiniMaxAI/MiniMax-H3",
        prompt=prompt,
        height=768,
        width=1344,
        num_inference_steps=30,
        guidance_scale=1.0,
        seed=0,
        output_format="mp4",
        video=video,
    )


@pytest.mark.parametrize(
    ("limits", "expected_soft", "expected_set", "logged"),
    [
        ((1024, 1048576), 65536, (65536, 1048576), False),  # raised to the target
        ((1024, -1), 65536, (65536, -1), False),  # unlimited hard limit
        ((1024, 4096), 4096, (4096, 4096), True),  # capped by the hard limit, reported
        ((65536, 1048576), 65536, None, False),  # already enough
        ((-1, -1), -1, None, False),  # unlimited
    ],
)
def test_raise_open_file_limit(monkeypatch, limits, expected_soft, expected_set, logged):
    import resource

    calls: list[tuple[int, int]] = []
    messages: list[str] = []
    monkeypatch.setattr(resource, "RLIM_INFINITY", -1)
    monkeypatch.setattr(resource, "getrlimit", lambda _which: limits)
    monkeypatch.setattr(resource, "setrlimit", lambda _which, value: calls.append(value))

    assert furiosa.raise_open_file_limit(messages.append) == expected_soft
    assert calls == ([expected_set] if expected_set else [])
    assert bool(messages) is logged
    if logged:
        assert "open-file limit is 4096" in messages[0] and "65536" in messages[0]


def test_raise_open_file_limit_survives_a_refused_change(monkeypatch):
    import resource

    def refuse(_which, _value):
        raise ValueError("not allowed")

    messages: list[str] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1024, 1048576))
    monkeypatch.setattr(resource, "setrlimit", refuse)

    assert furiosa.raise_open_file_limit(messages.append) == 1024
    assert len(messages) == 1


def test_bundled_minimax_h3_calibration():
    """The shipped adaptive calibration loads, fits the Furiosa profile, and keeps vLLM-Omni's
    polynomial (stored lowest degree first)."""
    path = Path(teacache.__file__).with_name("teacache_768x1344.json")
    cal = TeaCacheCalibration.from_json(path)

    assert (cal.model, cal.shape_label, cal.num_steps) == ("minimax_h3", "768x1344", 50)
    assert cal.accumulate and cal.threshold == 0.17
    assert (cal.warmup_steps, cal.cooldown_steps) == (1, 0)
    highest_first = [2283.704065852778, -777.5977277886368, 94.0841474135949]
    highest_first += [-4.232669906169421, 0.2173782527946167]
    for x in (0.0, 0.05, 0.2):
        assert cal.predict_delta(x) == pytest.approx(float(np.polyval(highest_first, x)))
