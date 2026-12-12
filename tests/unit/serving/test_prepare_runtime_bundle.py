"""prepare_runtime of the five compiled preparers: every step is reached through the preparer's
own module (the names tests patch), in one order, on the compiled path and on TPU."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

from difflet.serving.models import hunyuan_video, ltx_2, wan
from difflet.serving.options import CompilePolicy, DownloadPolicy
from difflet.serving.orchestrators import flux, qwen_image

_OWN = ("_compile_specs", "_compile_artifact", "_validate_artifact", "_runtime_plan")
_COMMON = (
    "build_compile_plan",
    "compile_serving_artifact",
    "validate_compiled_artifact",
    "_runtime_plan",
)
# preparer, module holding its compile functions, (compile specs, compile, validate, runtime plan)
_CASES = [
    (wan.WanServingArtifactPreparer, wan, _OWN),
    (hunyuan_video.HunyuanVideoServingArtifactPreparer, hunyuan_video, _OWN),
    (ltx_2.LTX2ServingArtifactPreparer, ltx_2, (*_COMMON[:3], "build_runtime_plan")),
    (flux.FluxServingArtifactPreparer, flux.flux_common, _COMMON),
    (qwen_image.QwenImageServingArtifactPreparer, qwen_image.qwen_common, _COMMON),
]


@pytest.mark.parametrize("tpu", [False, True], ids=["compiled", "tpu"])
@pytest.mark.parametrize(
    "preparer_cls, owner, names", _CASES, ids=[case[0].model_type for case in _CASES]
)
def test_prepare_runtime_calls_its_own_modules_names_in_order(
    monkeypatch, tmp_path, preparer_cls, owner, names, tpu
):
    module = sys.modules[preparer_cls.__module__]
    specs_name, compile_name, validate_name, plan_name = names
    model = {"model_id": preparer_cls.model_id, "model_type": preparer_cls.model_type}
    profile = SimpleNamespace(**model, revision=None, cache_dir=tmp_path)
    source, pipeline = SimpleNamespace(**model), SimpleNamespace(**model)
    plan = SimpleNamespace(validate_against=lambda pipeline: None, stages=())
    spec = SimpleNamespace(artifact_id="a", identity="identity", required=True)
    prepared = dict(artifact_id="a", identity="identity", policy=CompilePolicy.FORCE)
    calls, fakes = [], {}

    def fake(target, name, result=None):
        # autospec: a call the real function's signature would refuse fails here too
        fakes[name] = create_autospec(
            getattr(target, name), side_effect=lambda *a, **k: calls.append(name) or result
        )
        monkeypatch.setattr(target, name, fakes[name])

    head = [name for name in ("_validate_profile", "resolve_model") if hasattr(module, name)]
    for name in head:
        fake(module, name, SimpleNamespace(download_patterns=("*.json",)))
    fake(module, "resolve_hf_model_source", source)
    fake(module, "_backend_is_tpu", tpu)
    fake(module, "_pipeline_definition", pipeline)
    fake(module, plan_name, plan)
    fake(owner, specs_name, (spec,))
    fake(owner, compile_name)
    fake(owner, validate_name)

    class FakeManager:
        def __init__(self, root):
            calls.append("manager")
            assert root == tmp_path

        def prepare(self, *, compile_artifact, validate_payload, **kwargs):
            calls.append("prepare")
            assert kwargs == dict(prepared, model_type=model["model_type"])
            compile_artifact("target")
            validate_payload("path")
            return spec  # stands in for its binding: same artifact_id and identity

    monkeypatch.setattr(module, "ImmutableArtifactManager", FakeManager)

    runtime = preparer_cls().prepare_runtime(
        profile, download_policy=DownloadPolicy.NEVER, compile_policy=CompilePolicy.FORCE
    )

    specs = () if tpu else (spec,)
    compiled = [] if tpu else [specs_name, "manager", "prepare", compile_name, validate_name]
    tail = ["_pipeline_definition", plan_name]
    assert calls == head + ["resolve_hf_model_source", "_backend_is_tpu"] + compiled + tail
    # Wan and HunyuanVideo build their pipeline definition from the profile; the others take none.
    assert fakes["_pipeline_definition"].call_args.args == ((profile,) if names is _OWN else ())
    assert fakes[plan_name].call_args.args[-1] == specs
    if not tpu:
        assert fakes[specs_name].call_args.args == (source, profile)
        assert fakes[compile_name].call_args.args == (source, profile, spec, "target")
        assert fakes[validate_name].call_args.args[-2:] == (spec, "path")
    assert runtime.source is source and runtime.pipeline_definition is pipeline
    assert runtime.runtime_plan is plan
    assert runtime.compile_specs == runtime.artifacts.bindings == specs
