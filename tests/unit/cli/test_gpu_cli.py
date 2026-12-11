"""The GPU CLI orchestrator (``difflet.backends.gpu.cli``), once per model spec.

CPU-only: DiffletPipeline.from_pretrained is replaced by a recorder; no weights, no GPU. What
only one model does is in test_orchestrator_{qwen,wan}_cuda.py, which reuse these helpers.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from difflet.backends.gpu.cli import GpuOrchestrator
from difflet.backends.gpu.policy import guidance_scale_2_refusal
from difflet.cli.orchestrators import wan as trainium_wan
from difflet.models.spec import gpu_model_specs
from difflet.pipeline.parallel_config import CP_MODES
from difflet.platforms.base import PARALLEL_MODE_FLAGS
from difflet.registry import resolve_model

SPECS = gpu_model_specs()


@pytest.fixture(params=SPECS, ids=lambda s: s.model_type)
def spec(request):
    return request.param


def _ext(spec):
    return ".mp4" if spec.output == "video" else ".png"


def _args(spec, **over):
    d = dict(
        model_id=spec.cli_model_ids[0],
        tp_degree=None,
        cp_degree=None,
        cp_mode="gather_kv",
        cfg_parallel=False,
        sp_enabled=False,
        dp=None,
        height=None,
        width=None,
        num_frames=None,
        shapes=None,
        cache_dir=None,
        force=False,
        revision=None,
        prompt="a cat",
        output=f"/tmp/x/out{_ext(spec)}",
        steps=None,
        guidance_scale=None,
        seed=42,
        requests=None,
        requests_dir=None,
        teacache_cadence=None,
        teacache_online_delta=None,
        teacache_speedup=None,
        teacache_calibration=None,
        host_vae=False,
        taef1=False,
        taef1_path=None,
        torch_compile=False,
    )
    d.update(over)
    return argparse.Namespace(**d)


AUDIO_RATE = 32000  # the joint audio/video models' track


def _orch(spec, **over):
    return GpuOrchestrator(_args(spec, **over), spec)


def _refused_degrees(spec) -> dict[str, int]:
    """Parallel degrees ``spec`` refuses on GPUs: TP for a model that runs none, CP for one that
    runs TP and no CP, and the two together for one that runs both."""
    if not spec.tp_degrees:
        return {"tp_degree": 2}
    return {"tp_degree": 2, "cp_degree": 2} if spec.cp_modes else {"cp_degree": 2}


class _App:
    def __init__(self, spec):
        self.calls = []
        if spec.output_has_audio:
            # Joint output: video (B, 3, F, H, W) in [0, 1] and stereo audio in [-1, 1].
            torch.manual_seed(0)
            self.result = SimpleNamespace(
                video=torch.rand(1, 3, 9, 16, 16),
                audio=torch.rand(1, 2, 9 * AUDIO_RATE // 24) * 2 - 1,
                sample_rate=AUDIO_RATE,
            )
        elif spec.output == "video":
            # The application's ``output_type="pt"`` result: (B, 3, F, H, W) in [-1, 1].
            torch.manual_seed(0)
            self.result = torch.rand(1, 3, 9, 16, 16) * 2 - 1
        else:
            self.result = [Image.new("RGB", (8, 8), "white")]

    def generate(self, prompt, **kw):
        self.calls.append((prompt, kw))
        return self.result


class _Pipe:
    def __init__(self, spec):
        self.app = _App(spec)
        self.compiled_path = "/fake/compiled"


@pytest.fixture
def recorder(monkeypatch, spec):
    calls = []

    def fake(model_id, **kw):
        calls.append((model_id, kw))
        return _Pipe(spec)

    monkeypatch.setattr(
        "difflet.pipeline.difflet_pipeline.DiffletPipeline.from_pretrained", staticmethod(fake)
    )
    return calls


@pytest.fixture(autouse=True)
def saved(monkeypatch):
    """Record the MP4 writer's calls; write a marker file so the output exists."""
    calls = []

    def fake(tensor, output_path, *, fps=16):
        calls.append((tensor, output_path))
        Path(output_path).write_bytes(b"mp4")
        return True

    monkeypatch.setattr(trainium_wan, "_save_video", fake)
    return calls


def _exploding_generate(message):
    def generate(self, prompt, **kw):
        self.calls.append((prompt, kw))
        if prompt == "boom":
            raise RuntimeError(message)
        return self.result

    return generate


def test_compile_builds_the_pipeline_from_the_spec_without_loading(spec, recorder):
    _orch(spec).compile()
    ((model_id, kw),) = recorder
    assert model_id == spec.cli_model_ids[0] and kw["backend"] == "cuda" and kw["load"] is False
    assert kw["parallel"].tp_degree == 1 and kw["parallel"].cfg_parallel_enabled is False
    assert kw["dtype"] == "bf16" and kw["local_files_only"] is True
    assert (kw["height"], kw["width"]) == (spec.default_height, spec.default_width)
    assert kw.get("num_frames") == spec.default_num_frames
    assert "application_kwargs" not in kw


def test_generate_without_a_compiled_artifact_compiles_first(spec, recorder, tmp_path):
    # from_pretrained compiles when the manifest is missing; the orchestrator never demands a
    # separate `difflet compile`. The output's directory is created.
    out = tmp_path / "deep" / "er" / f"out{_ext(spec)}"
    _orch(spec, output=str(out)).generate()
    ((_, kw),) = recorder
    assert kw["load"] is True and kw["force_compile"] is False and out.is_file()


def test_generate_defaults_come_from_the_spec(spec, recorder, tmp_path):
    orch = _orch(spec, output=str(tmp_path / f"out{_ext(spec)}"))
    orch.generate()
    ((prompt, kw),) = orch._last_pipe.app.calls
    assert prompt == "a cat" and kw["seed"] == 42
    assert kw["output_type"] == ("pt" if spec.output == "video" else "pil")
    assert kw["num_inference_steps"] == spec.default_steps
    assert kw.get("guidance_scale") == spec.default_guidance_scale
    assert kw.get("num_frames") == spec.default_num_frames
    # No --negative-prompt flag: the application's default applies.
    assert "negative_prompt" not in kw


def test_flags_reach_from_pretrained_and_generate(spec, recorder, tmp_path):
    over = dict(steps=7, seed=3, height=768, width=512, cache_dir="/c", force=True)
    if spec.guidance != "none":
        over["guidance_scale"] = 5.0
    if spec.output == "video":
        over["num_frames"] = 17
    orch = _orch(spec, output=str(tmp_path / f"out{_ext(spec)}"), **over)
    orch.generate()
    ((_, load_kw),) = recorder
    assert load_kw["compile_cache_dir"] == "/c" and load_kw["force_compile"] is True
    assert (load_kw["height"], load_kw["width"]) == (768, 512)
    ((_, kw),) = orch._last_pipe.app.calls
    assert kw["num_inference_steps"] == 7 and kw["seed"] == 3
    assert kw.get("guidance_scale") == over.get("guidance_scale")
    assert kw.get("num_frames") == load_kw.get("num_frames") == over.get("num_frames")


_REFUSED_VALUES = {
    "guidance_scale_2": 7.0,
    "true_cfg_scale": 7.0,
    "dual_expert": True,
    "device_vae": True,
    "vae_in_process": True,
    "vae_dtype": "fp32",
    "vae_exec_mode": "compile",
    "host_text_encoder": True,
    "text_encoder_dtype": "fp32",
    "device_text_encoder": True,
    "exec_mode": "compile",
    "tp_reduce_dtype": "fp32",
    "shapes": "1024x1024,768x768",
    "teacache_cadence": 2,
    "teacache_speedup": 1.5,
    "teacache_online_delta": 0.1,
    "teacache_calibration": "/x.json",
    "taef1": True,
    "taef1_path": "madebyollin/taef1",
    "host_vae": True,
}


def _refusals():
    for spec in SPECS:
        cases = [
            *(({attr: _REFUSED_VALUES[attr]}, label) for attr, label in spec.refused_cli_flags),
        ]
        if spec.tp_degrees:
            unlisted = next(d for d in range(2, 64) if d not in spec.tp_degrees)
            cases.append(({"tp_degree": unlisted}, f"--tp-degree {unlisted} does not split"))
            if spec.accepts_sequence_parallel and spec.sequence_token_pixels:
                # tp + 1 image tokens: the degree does not divide them.
                tp, px = spec.tp_degrees[0], spec.sequence_token_pixels
                over = {"tp_degree": tp, "sp_enabled": True, "height": px * (tp + 1), "width": px}
                cases.append((over, f"{tp + 1} image tokens"))
            # Next to CP, or to CFG-parallel unless the spec runs the pair, TP is refused.
            tp = spec.tp_degrees[0]
            if spec.accepts_cfg_parallel and not spec.tp_beside_cfg_parallel:
                over = {"tp_degree": tp, "cfg_parallel": True}
                cases.append((over, f"--tp-degree {tp} with --cfg-parallel is not supported"))
            if spec.cp_modes:
                over = {"tp_degree": tp, "cp_degree": 2}
                cases.append((over, f"--tp-degree {tp} with --cp-degree > 1 is not supported"))
        else:
            cases.append(({"tp_degree": 2}, PARALLEL_MODE_FLAGS["tp"]))
        if not spec.accepts_sequence_parallel:
            cases.append(({"sp_enabled": True}, PARALLEL_MODE_FLAGS["sp"]))
        # A --cp-mode without --cp-degree > 1 asks for no parallelism.
        cases.append(({"cp_mode": "ulysses"}, "cp_mode='ulysses' requires cp_degree > 1"))
        if spec.cp_modes:
            # A --cp-mode the model does not run on the GPU backends.
            for mode in sorted(set(CP_MODES) - set(spec.cp_modes)):
                cases.append(({"cp_degree": 2, "cp_mode": mode}, f"--cp-mode {mode}"))
        else:
            cases.append(({"cp_degree": 2}, PARALLEL_MODE_FLAGS["cp"]))
        if "ulysses" in spec.cp_modes:
            heads = resolve_model(spec.cli_model_ids[0]).require_capabilities().num_attention_heads
            over = {"cp_degree": heads + 1, "cp_mode": "ulysses"}
            cases.append((over, f"{heads} attention heads over"))
        if not spec.accepts_cfg_parallel:
            # A true-CFG model has the pair to split; the split is what is missing.
            refusal = "not implemented" if spec.guidance == "cfg" else "does not apply"
            cases.append(({"cfg_parallel": True}, refusal))
        if not spec.accepts_negative_prompt:
            cases.append(({"negative_prompt": "blurry"}, "--negative-prompt"))
        if "guidance_scale_2" not in dict(spec.refused_cli_flags):
            # Every checkpoint with one denoising stage (Wan 2.1, the image models).
            for model_id in spec.cli_model_ids:
                if model_id not in spec.guidance_scale_2_checkpoint_ids:
                    over = {"guidance_scale_2": 7.0, "model_id": model_id}
                    cases.append((over, guidance_scale_2_refusal(spec, model_id)))
        for over, expected in cases:
            yield pytest.param(
                spec, over, expected, id=f"{spec.model_type}-{'-'.join(map(str, over.values()))}"
            )


@pytest.mark.parametrize("spec,over,expected", list(_refusals()))
def test_unsupported_flags_are_refused_by_name_before_any_load(spec, over, expected, recorder):
    with pytest.raises(SystemExit) as exc:
        _orch(spec, **over).generate()
    assert f"[{spec.model_type}/cuda]" in str(exc.value) and expected in str(exc.value)
    assert recorder == []


@pytest.mark.parametrize("spec", [s for s in SPECS if s.tp_degrees], ids=lambda s: s.model_type)
def test_tensor_parallel_re_execs_under_torchrun_and_each_rank_builds_the_tp_config(
    spec, recorder, monkeypatch, tmp_path
):
    launches = []
    monkeypatch.setattr(
        "difflet.cli.runner.run_torchrun", lambda world, argv, env=None: launches.append(world)
    )
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    tp = spec.tp_degrees[0]
    over = dict(tp_degree=tp, sp_enabled=spec.accepts_sequence_parallel)
    _orch(spec, **over).generate(argv=["difflet", "run", "--tp-degree", str(tp)])
    assert launches == [tp] and recorder == []  # the parent only launches the ranks

    # Inside a rank: the pipeline gets the TP (and SP) config; only rank 0 writes.
    monkeypatch.setenv("WORLD_SIZE", str(tp))
    monkeypatch.setenv("RANK", "1")
    out = tmp_path / f"out{_ext(spec)}"
    _orch(spec, output=str(out), **over).generate()
    ((_, kw),) = recorder
    assert kw["parallel"].tp_degree == tp and kw["parallel"].world_size == tp
    assert kw["parallel"].sp_enabled is spec.accepts_sequence_parallel
    assert not out.exists()


@pytest.mark.parametrize(
    "spec", [s for s in SPECS if s.guidance_scale_2_checkpoint_ids], ids=lambda s: s.model_type
)
def test_guidance_scale_2_reaches_generate_only_when_given(spec, recorder, tmp_path):
    for model_id in spec.guidance_scale_2_checkpoint_ids:
        orch = _orch(
            spec, model_id=model_id, guidance_scale_2=2.5, output=str(tmp_path / f"a{_ext(spec)}")
        )
        orch.generate()
        assert orch._last_pipe.app.calls[0][1]["guidance_scale_2"] == 2.5
    orch = _orch(spec, output=str(tmp_path / f"b{_ext(spec)}"))
    orch.generate()
    assert "guidance_scale_2" not in orch._last_pipe.app.calls[0][1]


@pytest.mark.parametrize(
    "spec", [s for s in SPECS if s.accepts_negative_prompt], ids=lambda s: s.model_type
)
def test_negative_prompt_flag_reaches_generate_and_a_request_wins(spec, recorder, tmp_path):
    # The other models refuse the flag by name (test_unsupported_flags_are_refused_...).
    orch = _orch(spec, negative_prompt="blurry", output=str(tmp_path / f"o{_ext(spec)}"))
    orch.generate()
    from difflet.cli.dp.requests_io import RequestSpec

    request = RequestSpec(index=0, prompt="a dog", output="o", negative_prompt="distorted")
    assert orch.generate_kwargs()["negative_prompt"] == "blurry"
    assert orch.generate_kwargs(request)["negative_prompt"] == "distorted"
    assert orch._last_pipe.app.calls[0][1]["negative_prompt"] == "blurry"


def test_download_uses_the_spec_files_else_the_registry_subset(spec, monkeypatch):
    from difflet.registry import resolve_model

    seen = {}
    monkeypatch.setattr(
        "difflet.pipeline.path_resolver.resolve_model_path",
        lambda mid, **kw: seen.update(kw) or "/snap",
    )
    _orch(spec).download()
    entry = resolve_model(spec.cli_model_ids[0], model_type=spec.model_type)
    expected = spec.download_patterns
    assert seen["allow_patterns"] == (entry.download_patterns if expected is None else expected)


@pytest.mark.parametrize("command", ["generate", "run"])
def test_batch_dispatch_refuses_before_request_or_model_io(spec, command, monkeypatch):
    # The DP router's workers would otherwise fail every request with the flag.
    import importlib

    cli = importlib.import_module("difflet.cli.main")

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.setattr(
        "difflet.cli.dp.requests_io.load_requests_jsonl",
        lambda *a, **kw: pytest.fail("refuse before reading the requests"),
    )
    monkeypatch.setattr(
        "difflet.pipeline.path_resolver.resolve_model_path",
        lambda *a, **kw: pytest.fail("refuse before resolving the snapshot"),
    )
    degrees = _refused_degrees(spec)
    flags = [("--" + name.replace("_", "-"), str(value)) for name, value in degrees.items()]
    argv = [command, "--model-id", spec.cli_model_ids[0], "--requests", "r.jsonl"]
    with pytest.raises(SystemExit, match=flags[0][0]):
        cli.main(argv + [part for flag in flags for part in flag])


def test_run_refuses_unsupported_flags_before_any_download(spec, recorder, monkeypatch):
    # run() is download → compile → generate: a refusal that lived only in compile/generate
    # would let `difflet run --tp-degree 2` pull the snapshot first.
    monkeypatch.setattr(
        "difflet.pipeline.path_resolver.resolve_model_path",
        lambda *a, **kw: pytest.fail("must refuse before resolving the snapshot"),
    )
    with pytest.raises(SystemExit) as exc:
        _orch(spec, **_refused_degrees(spec)).run()
    assert "not supported" in str(exc.value) and recorder == []


@pytest.mark.parametrize(
    "spec,model_id", [pytest.param(s, m, id=m) for s in SPECS for m in s.cli_model_ids]
)
def test_each_checkpoint_is_downloaded_and_built_from_its_own_repo(
    spec, model_id, recorder, monkeypatch
):
    seen = {}
    monkeypatch.setattr(
        "difflet.pipeline.path_resolver.resolve_model_path",
        lambda mid, **kw: seen.update(mid=mid, **kw) or "/snap",
    )
    orch = _orch(spec, model_id=model_id)
    orch.download()
    orch.compile()
    assert seen["mid"] == model_id and seen["local_files_only"] is False
    assert recorder[0][0] == model_id


def test_run_is_download_compile_generate(spec, monkeypatch):
    order = []
    orch = _orch(spec)
    monkeypatch.setattr(orch, "download", lambda: order.append("download"))
    monkeypatch.setattr(orch, "compile", lambda: order.append("compile"))
    monkeypatch.setattr(orch, "generate", lambda: order.append("generate"))
    orch.run()
    assert order == ["download", "compile", "generate"]


def test_torch_compile_is_opt_in(spec):
    assert "application_kwargs" not in _orch(spec).pipeline_kwargs(load=True)
    kw = _orch(spec, torch_compile=True).pipeline_kwargs(load=True)
    assert kw["application_kwargs"] == {"torch_compile": True}


# ------------------------------------------------- batch mode: a dp worker


def _manifest(spec, tmp_path, requests):
    from difflet.cli.dp.requests_io import RequestSpec, write_manifest

    requests_dir = tmp_path / "requests"
    write_manifest(
        [
            RequestSpec(index=i, output=str(tmp_path / "out" / f"r{i}{_ext(spec)}"), **request)
            for i, request in enumerate(requests)
        ],
        requests_dir,
    )
    return requests_dir


def _batch(requests_dir, **over):
    """The flags the dp router gives a worker."""
    batch = dict(
        prompt=None,
        output=None,
        requests_dir=str(requests_dir),
        worker_index=0,
        dp_schedule="least_loaded",
        work_dir=str(requests_dir.parent / "worker_0"),
    )
    return {**batch, **over}


def test_batch_mode_loads_once_and_writes_every_request(spec, recorder, tmp_path):
    from difflet.cli.dp.claims import summarize

    requests_dir = _manifest(
        spec,
        tmp_path,
        [dict(prompt="p0", seed=0), dict(prompt="p1", seed=1, steps=3), dict(prompt="p2", seed=2)],
    )
    orch = _orch(spec, **_batch(requests_dir, steps=9))
    orch.generate(argv=[])
    assert [kw["load"] for _, kw in recorder] == [True]  # one load for the whole batch
    calls = orch._last_pipe.app.calls
    assert [(p, kw["seed"], kw["num_inference_steps"]) for p, kw in calls] == [
        ("p0", 0, 9),  # --steps is the worker's default
        ("p1", 1, 3),  # the request's own steps win
        ("p2", 2, 9),
    ]
    assert all((tmp_path / "out" / f"r{i}{_ext(spec)}").is_file() for i in range(3))
    s = summarize(requests_dir)
    assert s.done == [0, 1, 2] and not s.failed and not s.unfinished
    # Every request claimed exactly once, by this worker.
    assert [(requests_dir / f"req_{i:04d}.claim").read_text() for i in range(3)] == ["0"] * 3


def test_batch_mode_steps_fall_back_to_the_model_default(spec, recorder, tmp_path):
    requests_dir = _manifest(spec, tmp_path, [dict(prompt="p0")])
    orch = _orch(spec, **_batch(requests_dir))
    orch.generate(argv=[])
    assert orch._last_pipe.app.calls[0][1]["num_inference_steps"] == spec.default_steps


def test_a_failing_request_is_marked_failed_and_the_loop_continues(
    spec, recorder, monkeypatch, tmp_path
):
    from difflet.cli.dp.claims import summarize

    monkeypatch.setattr(_App, "generate", _exploding_generate("generation exploded"))
    requests_dir = _manifest(
        spec, tmp_path, [dict(prompt="p0"), dict(prompt="boom"), dict(prompt="p2")]
    )
    orch = _orch(spec, **_batch(requests_dir))
    orch.generate(argv=[])
    assert [p for p, _ in orch._last_pipe.app.calls] == ["p0", "boom", "p2"]
    s = summarize(requests_dir)
    assert s.done == [0, 2] and list(s.failed) == [1] and not s.unfinished
    assert "generation exploded" in s.failed[1]
    assert not (tmp_path / "out" / f"r1{_ext(spec)}").exists()


def test_round_robin_claims_only_this_worker_s_requests(spec, recorder, tmp_path):
    from difflet.cli.dp.claims import summarize
    from difflet.cli.dp.requests_io import read_manifest, write_manifest

    requests_dir = _manifest(spec, tmp_path, [dict(prompt=f"p{i}") for i in range(4)])
    write_manifest(
        [dataclasses.replace(r, assigned_worker=r.index % 2) for r in read_manifest(requests_dir)],
        requests_dir,
    )
    orch = _orch(spec, **_batch(requests_dir, worker_index=1, dp_schedule="round_robin"))
    orch.generate(argv=[])
    assert [p for p, _ in orch._last_pipe.app.calls] == ["p1", "p3"]
    s = summarize(requests_dir)
    assert s.done == [1, 3] and s.unfinished == [0, 2]


# ------------------------------------------------- keyframes and joint audio/video output

_SILENT = next(s for s in SPECS if s.output == "video" and not s.keyframe_anchors)
_KEYFRAMED = dataclasses.replace(_SILENT, keyframe_anchors=("first",), output_has_audio=True)


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGBA", (40, 30), (10, 20, 30, 255)).save(path)
    return path


def test_a_keyframe_is_refused_by_a_model_that_takes_none(image_file):
    with pytest.raises(SystemExit, match="--first-frame"):
        _orch(_SILENT, first_frame=str(image_file)).refuse_unsupported()


def test_a_keyframe_anchor_the_spec_lacks_is_refused_before_any_load(image_file):
    with pytest.raises(SystemExit, match="--last-frame"):
        _orch(_KEYFRAMED, last_frame=str(image_file)).refuse_unsupported()


@pytest.mark.parametrize("spec", [_KEYFRAMED], ids=["keyframed"])
def test_the_first_frame_reaches_generate_as_rgb(spec, recorder, image_file, tmp_path):
    orch = _orch(spec, first_frame=str(image_file), output=str(tmp_path / "out.mp4"))
    orch.generate()
    ((_, kw),) = orch._last_pipe.app.calls
    assert kw["first_image"].mode == "RGB" and kw["first_image"].size == (40, 30)
    assert "last_image" not in kw


@pytest.mark.parametrize("spec", [_KEYFRAMED], ids=["keyframed"])
def test_joint_output_is_one_mp4_with_its_audio_track(spec, recorder, saved, tmp_path):
    from difflet.serving.video_media import validate_mp4

    out = tmp_path / "out.mp4"
    _orch(spec, output=str(out)).generate()
    metadata = validate_mp4(
        out, expected_num_frames=9, expected_fps=spec.default_fps, audio_sample_rate=AUDIO_RATE
    )
    assert (metadata.width, metadata.height) == (16, 16)
    assert saved == []  # not the silent writer


@pytest.mark.parametrize("spec", [_KEYFRAMED], ids=["keyframed"])
def test_joint_output_falls_back_to_tensors_without_an_mp4_suffix(spec, recorder, tmp_path):
    _orch(spec, output=str(tmp_path / "out.bin")).generate()
    saved = torch.load(tmp_path / "out.pt")
    expected = _App(spec).result
    assert torch.equal(saved["video"], expected.video)
    assert torch.equal(saved["audio"], expected.audio)
    assert saved["sample_rate"] == AUDIO_RATE
