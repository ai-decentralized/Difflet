"""Native neuron serving for FLUX, Qwen-Image, Wan 2.1 and 2.2, HunyuanVideo 1.0 and 1.5 and
LTX-2: routing, the per-model call contract, the runtime plan, and the rank-0-only output.
No device."""

from __future__ import annotations

import dataclasses
import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

from difflet.backends.gpu.policy import guidance_scale_2_refusal
from difflet.backends.neuron import serving as native
from difflet.models.spec import gpu_model_spec
from difflet.serving import model_registry
from difflet.serving.errors import DiffletServingError
from difflet.serving.model_registry import load_request_validator_factory, resolve_serving_model
from difflet.serving.options import ServeOptions
from difflet.serving.types import DiffletGenerateRequest, VideoGenerateOptions

FLUX = "black-forest-labs/FLUX.1-dev"
QWEN = "Qwen/Qwen-Image"
WAN21 = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
WAN22 = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
HV = "hunyuanvideo-community/HunyuanVideo"
HV15 = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
LTX2 = "Lightricks/LTX-2"
NATIVE_IDS = (FLUX, QWEN, WAN21, WAN22, HV, HV15, LTX2)
ADAPTER = "difflet.backends.neuron.serving:NeuronServingStageAdapter"


@pytest.fixture
def on_neuron(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "neuron")
    monkeypatch.setattr("difflet.backends.registry.current_backend", lambda: "neuron")


def _profile(model_id: str):
    return resolve_serving_model(ServeOptions(model_id=model_id, tp_degree=4)).profile


def _request(model_id: str, profile, **video_fields) -> DiffletGenerateRequest:
    video = None
    if profile.num_frames is not None:
        video = VideoGenerateOptions(num_frames=profile.num_frames, fps=profile.output_fps,
                                     **video_fields)
    return DiffletGenerateRequest(
        request_id="r1", model=model_id, prompt="a red fox", height=profile.height,
        width=profile.width, num_inference_steps=7, guidance_scale=3.0, seed=42,
        output_format="mp4" if video else "png", video=video)


# ------------------------------------------------------------------ routing


@pytest.mark.parametrize("model_id", NATIVE_IDS)
def test_native_models_route_to_the_native_adapter_on_neuron(on_neuron, model_id):
    resolved = resolve_serving_model(ServeOptions(model_id=model_id, tp_degree=4))

    assert resolved.metadata.orchestrator_factory == ADAPTER
    assert load_request_validator_factory(resolved.metadata).__name__ == (
        "NeuronServingRequestValidator")
    assert resolved.profile.parallel.tp_degree == 4


def test_minimax_h3_keeps_its_own_adapter_on_neuron(on_neuron):
    resolved = resolve_serving_model(ServeOptions(model_id="MiniMaxAI/MiniMax-H3", tp_degree=4))

    assert resolved.metadata.orchestrator_factory.endswith(":MiniMaxH3ServingStageAdapter")


def test_wan22_is_served_natively_with_both_experts(on_neuron):
    resolved = resolve_serving_model(ServeOptions(model_id=WAN22, tp_degree=4))
    spec = native._spec("wan")

    assert resolved.metadata.orchestrator_factory == ADAPTER
    assert native.native_application_kwargs("wan", spec, WAN22)["enable_transformer_2"] is True
    assert native.native_application_kwargs("wan", spec, WAN22 + "/")["enable_transformer_2"]
    assert native.native_application_kwargs("wan", spec, WAN21)["enable_transformer_2"] is False
    # Wan 2.2's request defaults are the spec's (the WanPipeline defaults for Wan 2.2)
    assert (spec.default_steps, spec.default_guidance_scale) == (40, 4.0)


def test_other_backends_keep_their_adapters(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "trainium")

    resolved = resolve_serving_model(ServeOptions(model_id=FLUX))

    assert resolved.metadata.orchestrator_factory != ADAPTER


def test_native_metadata_keeps_the_spec_contract():
    metadata = native.neuron_serving_metadata("ltx_2")

    assert metadata.output_modality == "video"
    assert metadata.checkpoint_ids == (LTX2,)
    assert metadata.output_has_audio is False  # the audio track is not served
    assert metadata.default_fps == 24


# ------------------------------------------------------------------ per-model contract


def test_application_kwargs_load_the_decoder_in_process():
    kwargs = {m: native.native_application_kwargs(m, native._spec(m))
              for m in native.NATIVE_SERVED_CHECKPOINTS}

    assert kwargs["flux"] == {"decode_vae": True}
    assert kwargs["qwen_image"]["enable_vae_decoder"] is True
    assert kwargs["qwen_image"]["text_seq_len"] == 1024
    assert kwargs["wan"]["enable_vae_decoder"] is True
    assert kwargs["wan"]["enable_transformer_2"] is False
    assert kwargs["wan"]["text_encoder_device"] == "neuron"
    assert kwargs["wan"]["text_seq_len"] == 512
    assert kwargs["hunyuan_video"]["text_encoder_device"] == "host"
    assert kwargs["hunyuan_video"]["enable_vae_decoder"] is True
    assert kwargs["ltx_2"]["enable_decode_components"] is True
    assert kwargs["ltx_2"]["text_encoder_device"] == "neuron"
    # The CLI's stages in one app; no prompt budget to pass (the spec has none).
    assert kwargs["hunyuan_video_15"] == {"encoder_threads": 12}


def test_request_kwargs_per_model(on_neuron):
    flux = _profile(FLUX)
    assert native.native_request_kwargs("flux", _request(FLUX, flux), flux, primary=True) == {
        "prompt": "a red fox", "num_inference_steps": 7, "height": flux.height,
        "width": flux.width, "guidance_scale": 3.0, "output_type": "pil"}

    qwen = _profile(QWEN)
    assert native.native_request_kwargs("qwen_image", _request(QWEN, qwen), qwen,
                                        primary=True) == {
        "prompt": "a red fox", "num_inference_steps": 7, "output_type": "pt"}

    wan = _profile(WAN21)
    got = native.native_request_kwargs("wan", _request(WAN21, wan, negative_prompt="blur"), wan,
                                       primary=False)
    assert got["num_frames"] == wan.num_frames
    assert got["negative_prompt"] == "blur"
    assert got["output_type"] == "pt"
    assert "guidance_scale_2" not in got

    wan22 = _profile(WAN22)
    got = native.native_request_kwargs("wan", _request(WAN22, wan22, guidance_scale_2=3.0), wan22,
                                       primary=True)
    assert got["guidance_scale"] == 3.0 and got["guidance_scale_2"] == 3.0

    hv = _profile(HV)
    got = native.native_request_kwargs("hunyuan_video", _request(HV, hv), hv, primary=True)
    assert set(got) == {"prompt", "num_inference_steps", "guidance_scale", "output_type"}

    hv15 = _profile(HV15)
    assert (hv15.height, hv15.width, hv15.num_frames) == (480, 848, 121)
    got = native.native_request_kwargs("hunyuan_video_15", _request(HV15, hv15, negative_prompt="blur"),
                                       hv15, primary=False)
    assert got == {"prompt": "a red fox", "num_inference_steps": 7, "guidance_scale": 3.0,
                   "output_type": "pt", "negative_prompt": "blur"}
    got = native.native_request_kwargs("hunyuan_video_15", _request(HV15, hv15), hv15, primary=True)
    assert "negative_prompt" not in got  # the app encodes "" for the unconditional branch


def test_ltx2_decodes_on_the_primary_replica_only(on_neuron):
    ltx = _profile(LTX2)
    request = _request(LTX2, ltx, negative_prompt="blur")

    assert native.native_request_kwargs("ltx_2", request, ltx, primary=True)["output_type"] == "pt"
    other = native.native_request_kwargs("ltx_2", request, ltx, primary=False)
    assert other["output_type"] == "latent"
    assert other["negative_prompt"] == "blur"


# ------------------------------------------------------------------ plan and profile


def test_runtime_plan_takes_one_core_per_rank(on_neuron, monkeypatch):
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "8-11")
    profile = _profile(FLUX)

    plan = native.native_runtime_plan(profile, native._spec("flux"), "abc123")

    assert plan.environment.available_core_ids == (8, 9, 10, 11)
    assert plan.allocations[0].world_size == 4
    assert plan.stages[0].placement == "neuron_native"
    assert plan.stages[0].topology.tp_degree == 4
    assert plan.profile_identity


@pytest.mark.parametrize("field,value", [("teacache_speedup", 1.5), ("torch_compile", True),
                                         ("host_vae", True)])
def test_profile_options_native_serving_does_not_run(on_neuron, field, value):
    profile = dataclasses.replace(_profile(WAN21), **{field: value})

    with pytest.raises(DiffletServingError):
        native.refuse_unsupported_profile(profile, native._spec("wan"))


# ------------------------------------------------------------------ probe-free TeaCache


@pytest.mark.parametrize("field,value,expected", [
    ("teacache_cadence", 2, {"teacache_cadence": 2}),
    ("teacache_online_delta", 0.6, {"teacache_online_delta_alpha": 0.6}),
])
def test_probe_free_teacache_is_served_natively(on_neuron, field, value, expected):
    profile = dataclasses.replace(_profile(WAN21), **{field: value})

    native.refuse_unsupported_profile(profile, native._spec("wan"))  # not refused
    assert native.native_teacache_kwargs(profile) == expected


def test_teacache_off_adds_no_application_kwargs(on_neuron):
    assert native.native_teacache_kwargs(_profile(FLUX)) == {}


@pytest.mark.parametrize("model_id", NATIVE_IDS)
def test_serve_resolves_probe_free_teacache_on_neuron(on_neuron, model_id):
    options = ServeOptions(model_id=model_id, tp_degree=4, teacache_cadence=2)

    assert resolve_serving_model(options).profile.teacache_cadence == 2


def test_minimax_h3_serves_teacache(on_neuron):
    from difflet.serving.models.minimax_h3 import _teacache_calibration

    calibration = ("difflet/backends/furiosa/minimax_h3/teacache_768x1344.json")
    options = ServeOptions(model_id="MiniMaxAI/MiniMax-H3", tp_degree=4, teacache_speedup=1.2,
                           teacache_calibration=calibration)
    cal = _teacache_calibration(resolve_serving_model(options).profile)
    assert (cal.threshold, cal.num_steps, cal.accumulate) == (0.17, 50, True)
    cadence = ServeOptions(model_id="MiniMaxAI/MiniMax-H3", tp_degree=4, teacache_cadence=2)
    assert _teacache_calibration(resolve_serving_model(cadence).profile).cadence == 2
    off = ServeOptions(model_id="MiniMaxAI/MiniMax-H3", tp_degree=4)
    assert _teacache_calibration(resolve_serving_model(off).profile) is None


def test_the_loaded_application_gets_the_teacache_kwargs(on_neuron, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import asyncio

    from difflet.backends.neuron.runtime import PG_TIMEOUT_ENV
    from difflet.pipeline import difflet_pipeline

    seen = {}

    class _Pipe:
        def load(self, skip_warmup):
            seen["loaded"] = not skip_warmup

    def fake_from_pretrained(model_id, **kwargs):
        seen.update(kwargs)
        return _Pipe()

    monkeypatch.setattr(difflet_pipeline.DiffletPipeline, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    # _export_rank_environment keeps operator values: preset both, so nothing leaks.
    monkeypatch.setenv("DIFFLET_COMPILE_CACHE", str(tmp_path))
    monkeypatch.setenv(PG_TIMEOUT_ENV, "60")
    profile = dataclasses.replace(_profile(WAN21), teacache_cadence=2)
    runtime = SimpleNamespace(profile=profile,
                              source=SimpleNamespace(resolved_source_id="abc123"))

    asyncio.run(native.NeuronServingStageAdapter(WAN21).create_loaded_runners(runtime))

    assert seen["loaded"]
    assert seen["application_kwargs"]["teacache_cadence"] == 2
    assert seen["application_kwargs"]["enable_vae_decoder"] is True  # the model's own kwargs


# ------------------------------------------------------------------ CFG parallel


def _cfg_profile(model_id: str):
    options = ServeOptions(model_id=model_id, tp_degree=2, cfg_parallel=True)
    return resolve_serving_model(options).profile


@pytest.mark.parametrize("model_id", [WAN21, HV15, LTX2])
def test_cfg_parallel_is_served_natively_for_true_cfg_models(on_neuron, model_id):
    profile = _cfg_profile(model_id)

    assert profile.parallel.cfg_parallel_enabled is True
    assert profile.world_size == 4  # TP2 x CFG2: one device
    native.refuse_unsupported_profile(profile, native._spec(profile.model_type))


@pytest.mark.parametrize("model_id,reason", [
    (FLUX, "guidance-distilled"), (HV, "guidance-distilled"),
    ("MiniMaxAI/MiniMax-H3", "guidance-distilled"), (QWEN, "planned"),
])
def test_cfg_parallel_is_refused_where_there_is_no_cfg_branch(on_neuron, model_id, reason):
    with pytest.raises(DiffletServingError, match=reason):
        _cfg_profile(model_id)


def test_cfg_parallel_stays_refused_off_the_native_backend(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "trainium")
    monkeypatch.setattr("difflet.backends.registry.current_backend", lambda: "trainium")

    with pytest.raises(DiffletServingError, match="true-CFG request path"):
        _cfg_profile(WAN21)


def test_cfg_parallel_takes_one_rank_per_core_and_enters_the_identity(on_neuron, monkeypatch):
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "8-11")
    seen = []
    real = native.CompileArtifactIdentity.from_cache_inputs
    monkeypatch.setattr(native.CompileArtifactIdentity, "from_cache_inputs",
                        staticmethod(lambda inputs: seen.append(dict(inputs)) or real(inputs)))

    cfg_plan = native.native_runtime_plan(_cfg_profile(WAN21), native._spec("wan"), "abc")
    plain = dataclasses.replace(_cfg_profile(WAN21),
                                parallel=dataclasses.replace(_cfg_profile(WAN21).parallel,
                                                             cfg_parallel_enabled=False))
    plain_plan = native.native_runtime_plan(plain, native._spec("wan"), "abc")

    assert cfg_plan.allocations[0].world_size == 4
    assert cfg_plan.environment.available_core_ids == (8, 9, 10, 11)
    assert seen[0]["cfg_parallel"] is True
    assert "cfg_parallel" not in seen[1] and "sp" not in seen[1] and "cp_mode" not in seen[1]
    assert cfg_plan.profile_identity != plain_plan.profile_identity


def _validator(profile, monkeypatch):
    runtime = SimpleNamespace(profile=profile, source=SimpleNamespace(pinned_model_path="/none"))
    validator = native.NeuronServingRequestValidator(runtime)
    monkeypatch.setattr(validator, "_validate_prompts", lambda request, video: None)
    return validator


@pytest.mark.parametrize("model_id,name", [(LTX2, "LTX-2"), (HV15, "HunyuanVideo 1.5")])
def test_cfg_parallel_refuses_a_request_without_cfg(on_neuron, monkeypatch, model_id, name):
    profile = _cfg_profile(model_id)
    validator = _validator(profile, monkeypatch)

    validator.validate(_request(model_id, profile))  # guidance 3.0
    no_cfg = dataclasses.replace(_request(model_id, profile), guidance_scale=1.0)
    with pytest.raises(DiffletServingError, match=f"this {name} server.*guidance_scale must be > 1"):
        validator.validate(no_cfg)


def test_wan_under_cfg_parallel_keeps_guidance_one_valid(on_neuron, monkeypatch):
    profile = _cfg_profile(WAN21)

    _validator(profile, monkeypatch).validate(
        dataclasses.replace(_request(WAN21, profile), guidance_scale=1.0))


# ------------------------------------------------------------------ const-max attention

CONSTMAX_ENV = "DIFFLET_EXP_ATTN_CONSTMAX"


def _attention_profile(model_id: str, attention: str | None):
    return resolve_serving_model(
        ServeOptions(model_id=model_id, tp_degree=4, attention=attention)).profile


@pytest.mark.parametrize("model_id", NATIVE_IDS)
def test_const_max_is_served_for_every_native_model(on_neuron, model_id):
    assert _attention_profile(model_id, "const-max").attention == "const-max"
    assert _attention_profile(model_id, "cte").attention is None  # cte is the default


def test_minimax_h3_serves_const_max_through_its_own_adapter(on_neuron):
    assert _attention_profile("MiniMaxAI/MiniMax-H3", "const-max").attention == "const-max"


def test_const_max_is_refused_without_a_table(on_neuron, monkeypatch):
    from difflet.serving import options

    monkeypatch.setattr(options, "_CONSTMAX_SERVING_MODELS", frozenset({"wan"}))
    with pytest.raises(DiffletServingError, match="const-max table"):
        _attention_profile(FLUX, "const-max")


def test_const_max_is_refused_off_the_native_backend(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "trainium")
    monkeypatch.setattr("difflet.backends.registry.current_backend", lambda: "trainium")

    with pytest.raises(DiffletServingError, match="native neuron backend only"):
        _attention_profile(WAN21, "const-max")


def test_const_max_enters_the_identity_and_cte_keeps_it(on_neuron, monkeypatch):
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-3")
    seen = []
    real = native.CompileArtifactIdentity.from_cache_inputs
    monkeypatch.setattr(native.CompileArtifactIdentity, "from_cache_inputs",
                        staticmethod(lambda inputs: seen.append(dict(inputs)) or real(inputs)))

    native.native_runtime_plan(_attention_profile(FLUX, "const-max"), native._spec("flux"), "a")
    native.native_runtime_plan(_attention_profile(FLUX, None), native._spec("flux"), "a")

    assert seen[0]["attention"] == "const-max"
    assert "attention" not in seen[1]


def test_the_parent_exports_const_max_before_the_ranks_spawn(on_neuron, monkeypatch):
    monkeypatch.setenv(CONSTMAX_ENV, "0")  # monkeypatch restores the variable afterwards

    native.export_attention_environment(_attention_profile(QWEN, "const-max"))

    import os
    assert os.environ[CONSTMAX_ENV] == "1"


def test_an_exported_const_max_without_the_flag_is_refused(on_neuron, monkeypatch):
    monkeypatch.setenv(CONSTMAX_ENV, "1")

    with pytest.raises(DiffletServingError, match="--attention const-max"):
        native.export_attention_environment(_attention_profile(QWEN, None))


@pytest.mark.parametrize("module_constmax,attention,ok", [
    (True, "const-max", True), (False, None, True),
    (False, "const-max", False), (True, None, False),
])
def test_a_rank_refuses_an_attention_kernel_the_profile_does_not_name(
        on_neuron, monkeypatch, module_constmax, attention, ok):
    pytest.importorskip("torch")
    from difflet.backends.neuron.ops_impl import attention as attention_module

    monkeypatch.setattr(attention_module, "_CONSTMAX", module_constmax)
    profile = dataclasses.replace(_profile(WAN21), attention=attention)
    if ok:
        native.check_attention_kernel(profile)
    else:
        with pytest.raises(RuntimeError, match="must be set before the rank imports it"):
            native.check_attention_kernel(profile)


# ------------------------------------------------------------------ --cp-kernel


def _cp_kernel_profile(model_id: str, cp_kernel: str | None, **options):
    options = {"tp_degree": 2, "cp_degree": 2, **options}
    return resolve_serving_model(
        ServeOptions(model_id=model_id, cp_kernel=cp_kernel, **options)).profile


@pytest.fixture
def kernel_env(monkeypatch):
    """The five switches, unset now and restored after the code under test assigns them."""
    from difflet.pipeline.parallel_config import CP_KERNEL_ENVS

    for name in (*CP_KERNEL_ENVS, CONSTMAX_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return CP_KERNEL_ENVS


def test_cp_kernel_enters_the_identity_and_its_absence_keeps_it(on_neuron, monkeypatch):
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-3")
    seen = []
    real = native.CompileArtifactIdentity.from_cache_inputs
    monkeypatch.setattr(native.CompileArtifactIdentity, "from_cache_inputs",
                        staticmethod(lambda inputs: seen.append(dict(inputs)) or real(inputs)))

    for cp_kernel in ("loop", None):
        native.native_runtime_plan(_cp_kernel_profile(WAN21, cp_kernel, cp_mode="ring"),
                                   native._spec("wan"), "a")

    assert seen[0].pop("cp_kernel") == "loop"
    assert seen[0] == seen[1]


@pytest.mark.parametrize("model_id, cp_kernel, options, phrase", [
    (QWEN, "graph", {"cp_degree": 1}, "needs context parallelism"),
    (WAN21, "const-max", {}, "it needs --attention const-max"),
    (FLUX, "const-max", {"attention": "const-max"}, "is not available for flux"),
    ("MiniMaxAI/MiniMax-H3", "loop", {"cp_mode": "ulysses"},
     "Ulysses attention has no CP kernel"),
])
def test_cp_kernel_is_refused_at_profile_resolution_where_it_does_not_apply(
        on_neuron, model_id, cp_kernel, options, phrase):
    with pytest.raises(DiffletServingError, match=phrase):
        _cp_kernel_profile(model_id, cp_kernel, **options)


@pytest.mark.parametrize("platform, model_id, attention, expect", [
    ("trn2", HV, "const-max", "graph"),
    ("trn2", WAN21, "const-max", "const-max"),
    ("trn3", HV, "const-max", "const-max"),
    ("trn2", WAN21, None, None),  # const-max kernel without const-max attention: mode default
    (None, HV, "const-max", None),  # platform unknown: the mode default
])
def test_auto_is_recorded_as_the_kernel_it_resolves_to(on_neuron, monkeypatch, platform,
                                                        model_id, attention, expect):
    monkeypatch.setattr("difflet.serving.options.detected_platform", lambda: platform)
    extra = {"attention": attention} if attention else {}
    profile = _cp_kernel_profile(model_id, "auto", **extra)
    assert profile.cp_kernel == expect


def test_cp_kernel_is_refused_off_the_native_backend(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "trainium")
    monkeypatch.setattr("difflet.backends.registry.current_backend", lambda: "trainium")

    with pytest.raises(DiffletServingError, match="--cp-kernel runs on the native neuron backend"):
        _cp_kernel_profile(WAN21, "graph")


def test_the_parent_exports_the_cp_kernel_switches_and_keeps_ambient_ones_without_the_flag(
        on_neuron, monkeypatch, kernel_env):
    import os

    for name in kernel_env:
        monkeypatch.setenv(name, "0")
    native.export_attention_environment(_cp_kernel_profile(WAN21, None, cp_mode="ring"))
    assert [os.environ[name] for name in kernel_env] == ["0"] * 5

    for profile, want in [
        (_cp_kernel_profile(WAN21, "running-max", cp_mode="ring"), ["1", "1", "0", "1", "1"]),
        (_cp_kernel_profile(HV, "const-max-nosplit", cp_mode="ring"), ["1", "1", "1", "1", "0"]),
        (_cp_kernel_profile(WAN21, "graph"), ["0", "1", "1", "1", "1"]),
        # last: it exports DIFFLET_EXP_ATTN_CONSTMAX=1, which a cte profile after it refuses
        (_cp_kernel_profile(WAN21, "const-max", attention="const-max"), ["1"] * 5),
    ]:
        native.export_attention_environment(profile)
        assert [os.environ[name] for name in kernel_env] == want


def test_a_rank_refuses_cp_kernel_switches_the_profile_does_not_name(on_neuron, monkeypatch):
    pytest.importorskip("torch")
    from difflet.backends.neuron.ops_impl import attention as attention_module

    monkeypatch.setattr(attention_module, "_CONSTMAX", False)
    for name in ("_GATHER_KV_KERNEL", "_RING_KERNEL", "_RING_CONSTMAX", "_JOINT_RING_KERNEL",
                 "_JOINT_RING_TEXT_SPLIT"):
        monkeypatch.setattr(attention_module, name, True)
    native.check_attention_kernel(_cp_kernel_profile(WAN21, "const-max", cp_mode="ring"))
    loop = _cp_kernel_profile(WAN21, "loop", cp_mode="ring")
    with pytest.raises(RuntimeError, match="read DIFFLET_NEURON_RING_KERNEL=1 but .* --cp-kernel "
                                           "loop needs 0: .* before the rank imports it"):
        native.check_attention_kernel(loop)
    monkeypatch.setattr(attention_module, "_RING_KERNEL", False)
    native.check_attention_kernel(loop)
    # Without the flag the profile names no kernel: whatever the rank read is kept.
    native.check_attention_kernel(_cp_kernel_profile(WAN21, None, cp_mode="ring"))


# ------------------------------------------------------------------ MXFP8


def _quant_profile(model_id: str, **options):
    options.setdefault("tp_degree", 4)
    return resolve_serving_model(ServeOptions(model_id=model_id, quant="mxfp8",
                                              **options)).profile


# HunyuanVideo-1.5 has no default MXFP8 target set (the CLI needs DIFFLET_QUANT_TARGETS), so
# serving refuses --quant for it: see test_mxfp8_refusals.
@pytest.mark.parametrize("model_id", [m for m in NATIVE_IDS if m != HV15])
def test_mxfp8_is_served_for_every_native_model(on_neuron, model_id):
    assert _quant_profile(model_id).quant == "mxfp8"
    assert _profile(model_id).quant is None


@pytest.mark.parametrize("options,match", [
    ({"model_id": "MiniMaxAI/MiniMax-H3"}, "MXFP8 target layers"),
    ({"model_id": HV15}, "MXFP8 target layers"),
    ({"model_id": FLUX, "teacache_speedup": 1.5}, "mutually exclusive"),
])
def test_mxfp8_refusals(on_neuron, options, match):
    with pytest.raises(DiffletServingError, match=match):
        _quant_profile(**options)


def test_mxfp8_refuses_unsafe_fp8fncast(on_neuron, monkeypatch):
    monkeypatch.setenv("UNSAFE_FP8FNCAST", "1")

    with pytest.raises(DiffletServingError, match="UNSAFE_FP8FNCAST"):
        _quant_profile(FLUX)


def test_mxfp8_is_refused_off_the_native_backend(monkeypatch):
    monkeypatch.setattr(model_registry, "current_backend", lambda: "trainium")
    monkeypatch.setattr("difflet.backends.registry.current_backend", lambda: "trainium")

    with pytest.raises(DiffletServingError, match="native neuron backend only"):
        _quant_profile(WAN21)


def test_the_spec_is_the_cli_recipe_at_the_profile_tp(on_neuron, monkeypatch):
    from difflet.quant.spec import QuantSpec
    from difflet.quant.targets import default_spec

    monkeypatch.delenv("DIFFLET_QUANT_TARGETS", raising=False)
    tp4 = native.native_quant_spec(_quant_profile(FLUX))
    tp2 = native.native_quant_spec(dataclasses.replace(
        _quant_profile(FLUX), parallel=dataclasses.replace(_profile(FLUX).parallel, tp_degree=2)))

    assert tp4 == default_spec("flux", tp_degree=4) and tp2.tp_degree == 2
    assert native.native_quant_spec(_profile(FLUX)) is None
    kwargs = native.native_quant_kwargs(_quant_profile(FLUX))
    assert QuantSpec.from_dict(kwargs["quant"]) == tp4  # what the rank's resolve_quant reads
    assert native.native_quant_kwargs(_profile(FLUX)) == {}


def test_the_spec_honors_the_targets_override(on_neuron, monkeypatch):
    monkeypatch.setenv("DIFFLET_QUANT_TARGETS", r"blocks\.0\.attn\.to_q;blocks\.0\.ff\.net\.0")

    spec = native.native_quant_spec(_quant_profile(FLUX))

    assert spec.targets == (r"blocks\.0\.attn\.to_q", r"blocks\.0\.ff\.net\.0")


def test_mxfp8_enters_the_identity_and_bf16_keeps_it(on_neuron, monkeypatch):
    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-3")
    monkeypatch.delenv("DIFFLET_QUANT_TARGETS", raising=False)
    seen = []
    real = native.CompileArtifactIdentity.from_cache_inputs
    monkeypatch.setattr(native.CompileArtifactIdentity, "from_cache_inputs",
                        staticmethod(lambda inputs: seen.append(dict(inputs)) or real(inputs)))

    native.native_runtime_plan(_quant_profile(QWEN), native._spec("qwen_image"), "a")
    native.native_runtime_plan(_profile(QWEN), native._spec("qwen_image"), "a")

    assert seen[0]["quant"] == "mxfp8" and "quant_targets" not in seen[0]
    assert "quant" not in seen[1]


@pytest.mark.parametrize("model_id", [FLUX, WAN21])
def test_the_parent_writes_the_quantized_dit_from_the_rank_source(
        on_neuron, monkeypatch, tmp_path, model_id):
    pytest.importorskip("torch")
    import difflet.backends.neuron.core.weights_bf16 as weights_bf16
    import difflet.quant.checkpoint as checkpoint

    calls = []
    monkeypatch.setattr(checkpoint, "prepare_quantized_checkpoint",
                        lambda source, spec, create: calls.append((source, spec, create))
                        or tmp_path / "quantized")
    monkeypatch.setattr(weights_bf16, "resolve_component_dir",
                        lambda component, dtype: f"{component}@bf16-copy")
    profile = _quant_profile(model_id)

    out = native.prepare_native_quant(profile, str(tmp_path / "snap"))

    (source, spec, create), = calls
    expected = str(tmp_path / "snap" / "transformer")
    assert source == (expected + "@bf16-copy" if model_id == WAN21 else expected)
    assert spec == native.native_quant_spec(profile) and create is True
    assert out == {"transformer": str(tmp_path / "quantized")}
    assert native.prepare_native_quant(_profile(model_id), str(tmp_path)) is None


def test_every_expert_and_bf16_copy_source_is_quantized(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    import difflet.backends.neuron.core.weights_bf16 as weights_bf16

    monkeypatch.setattr(weights_bf16, "resolve_component_dir",
                        lambda component, dtype: f"{component}@bf16-copy")
    snap = tmp_path / "snap"
    (snap / "transformer_2").mkdir(parents=True)  # Wan 2.2 A14B: the low-noise expert

    assert native._quant_source_dirs("wan", str(snap)) == {
        "transformer": f"{snap}/transformer@bf16-copy",
        "transformer_2": f"{snap}/transformer_2@bf16-copy"}
    # HunyuanVideo 1.5's DiT loads (and resolves its quantized directory) from the bf16 copy
    assert native._quant_source_dirs("hunyuan_video_15", str(tmp_path)) == {
        "transformer": f"{tmp_path}/transformer@bf16-copy"}
    # a model that loads the snapshot's own directory, with no second expert to quantize
    assert native._quant_source_dirs("ltx_2", str(snap)) == {"transformer": f"{snap}/transformer"}


def test_a_quantization_failure_is_a_clean_startup_refusal(on_neuron, monkeypatch, tmp_path):
    import difflet.quant.checkpoint as checkpoint

    def refuse(source, spec, create):
        raise ValueError("no safetensors in transformer")

    monkeypatch.setattr(checkpoint, "prepare_quantized_checkpoint", refuse)

    with pytest.raises(DiffletServingError, match="--quant mxfp8: transformer: no safetensors"):
        native.prepare_native_quant(_quant_profile(FLUX), str(tmp_path))


@pytest.mark.parametrize("quant", [None, "mxfp8"])
def test_prepare_runtime_quantizes_only_with_quant(on_neuron, monkeypatch, tmp_path, quant):
    from difflet.backends.neuron.runtime import PG_TIMEOUT_ENV

    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "0-3")
    monkeypatch.setenv("DIFFLET_COMPILE_CACHE", str(tmp_path))  # preset: nothing leaks
    monkeypatch.setenv(PG_TIMEOUT_ENV, "60")
    from difflet.serving.types import ResolvedModelSource

    source = ResolvedModelSource(source_kind="hf_snapshot", model_id=FLUX, requested_revision=None,
                                 pinned_model_path=str(tmp_path / "snap"),
                                 resolved_source_id="abc")
    monkeypatch.setattr(native, "resolve_hf_model_source", lambda *a, **k: source)
    written = []
    monkeypatch.setattr(native, "prepare_native_quant",
                        lambda profile, model_dir: written.append(model_dir))
    profile = _quant_profile(FLUX) if quant else _profile(FLUX)

    bundle = native.NeuronServingArtifactPreparer(FLUX).prepare_runtime(
        profile, download_policy=None, compile_policy=None)

    assert written == ([str(tmp_path / "snap")] if quant else [])
    assert bundle.profile is profile


@pytest.mark.parametrize("model_id", NATIVE_IDS)
def test_default_profiles_pass_the_refusals(on_neuron, model_id):
    profile = _profile(model_id)  # HunyuanVideo's defaults CLIP to "host"

    native.refuse_unsupported_profile(profile, native._spec(profile.model_type))


def test_device_clip_placement_is_refused(on_neuron):
    profile = dataclasses.replace(_profile(HV), clip_placement="neuron")

    with pytest.raises(DiffletServingError, match="clip-placement"):
        native.refuse_unsupported_profile(profile, native._spec("hunyuan_video"))


def test_validator_refuses_guidance_scale_2_for_wan21(on_neuron, monkeypatch):
    profile = _profile(WAN21)
    runtime = SimpleNamespace(profile=profile, source=SimpleNamespace(pinned_model_path="/none"))
    validator = native.NeuronServingRequestValidator(runtime)
    monkeypatch.setattr(validator, "_validate_prompts", lambda request, video: None)

    validator.validate(_request(WAN21, profile))
    with pytest.raises(DiffletServingError) as exc:
        validator.validate(_request(WAN21, profile, guidance_scale_2=3.0))
    # The GPU flow's refusal, inherited: one wording for every backend that serves the spec.
    assert exc.value.code == "feature_not_supported"
    assert exc.value.message.endswith(guidance_scale_2_refusal(gpu_model_spec("wan"), WAN21))


# ------------------------------------------------------------------ adapter


def test_every_rank_runs_the_pipeline_and_only_the_primary_writes(on_neuron, monkeypatch):
    profile = _profile(FLUX)
    adapter = native.NeuronServingStageAdapter(FLUX)
    calls = []
    adapter.pipe = lambda **kwargs: calls.append(kwargs) or SimpleNamespace(images=["latent"])
    adapter.active_profile = profile
    monkeypatch.setenv("DIFFLET_REPLICA_RANK", "1")

    out = adapter.generate(_request(FLUX, profile))

    assert out.data == b""
    assert calls[0]["generator"].initial_seed() == 42


def test_qwen_tensor_becomes_the_cli_png(on_neuron):
    torch = pytest.importorskip("torch")
    from PIL import Image

    profile = _profile(QWEN)
    out = native.encode_output("qwen_image", SimpleNamespace(images=torch.zeros(1, 3, 8, 8)),
                               _request(QWEN, profile))

    image = Image.open(io.BytesIO(out.data))
    assert image.size == (8, 8)
    assert image.getpixel((0, 0)) == (128, 128, 128)  # (0 * 0.5 + 0.5) * 255 + 0.5


def test_module_does_not_import_torch():
    code = ("import sys, difflet.backends.neuron.serving, difflet.serving.model_registry; "
            "assert 'torch' not in sys.modules, 'torch imported'")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "DIFFLET_BACKEND": "cpu",
                        "PATH": "/usr/bin:/bin", "PYTHONPATH": ":".join(sys.path)})


def test_validator_takes_guidance_scale_2_for_wan22(on_neuron, monkeypatch):
    profile = _profile(WAN22)

    _validator(profile, monkeypatch).validate(_request(WAN22, profile, guidance_scale_2=3.0))
