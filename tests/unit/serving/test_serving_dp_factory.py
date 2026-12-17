"""`--dp-degree N`: refused before any download off a GPU platform or above the GPU count; on
CUDA the factory builds one resident engine per GPU behind a ReplicatedServingEngine."""

from __future__ import annotations

import pytest

from difflet.serving import factory as factory_mod
from difflet.serving.engines.replicated import ReplicatedServingEngine
from difflet.serving.engines.resident_worker import ResidentWorkerServingEngine
from difflet.serving.errors import DiffletServingError
from difflet.serving.options import ServeOptions
from difflet.backends.gpu import serving as gpu_serving
from difflet.models.spec import gpu_model_specs
from difflet.serving.orchestrators.base import NoopServingRequestValidator
from difflet.serving.types import ResolvedModelSource


@pytest.fixture
def no_download(monkeypatch):
    calls = []

    def resolve(model_id, *a, **k):
        calls.append(((model_id, *a), k))
        return ResolvedModelSource("hf_snapshot", model_id, None, "/snap", "a" * 40)

    monkeypatch.setattr(gpu_serving, "resolve_hf_model_source", resolve)
    monkeypatch.setattr(
        factory_mod,
        "load_request_validator_factory",
        lambda metadata: (lambda runtime: NoopServingRequestValidator(runtime)),
    )
    return calls


def _options(**over) -> ServeOptions:
    d = dict(model_id="Qwen/Qwen-Image", cache_dir="/c")
    d.update(over)
    return ServeOptions(**d)


def test_replicas_must_be_positive():
    with pytest.raises(ValueError):
        _options(replicas=0)


def test_dp_degree_is_refused_off_cuda_before_the_download(no_download):
    # conftest pins DIFFLET_BACKEND=cpu
    with pytest.raises(DiffletServingError) as exc:
        factory_mod.build_serving_stack(_options(replicas=2))
    assert exc.value.code == "feature_not_supported" and "GPU and Furiosa backends only" in exc.value.message
    assert no_download == []


def test_dp_degree_above_the_gpu_count_is_refused_before_the_download(monkeypatch, no_download):
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.setattr("difflet.serving.model_registry._visible_gpu_count", lambda platform: 1)
    with pytest.raises(DiffletServingError) as exc:
        factory_mod.build_serving_stack(_options(replicas=2))
    assert exc.value.code == "feature_not_supported"
    assert "--dp-degree 2" in exc.value.message and "1 visible GPU" in exc.value.message
    assert no_download == []


@pytest.mark.parametrize("spec", gpu_model_specs(), ids=lambda spec: spec.model_type)
def test_dp_degree_two_builds_two_replicas_one_gpu_each(monkeypatch, no_download, spec):
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.setattr("difflet.serving.model_registry._visible_gpu_count", lambda platform: 2)
    stack = factory_mod.build_serving_stack(
        _options(model_id=spec.served_checkpoint_ids[0], replicas=2)
    )
    engine = stack.engine
    assert isinstance(engine, ReplicatedServingEngine)
    assert [type(r) for r in engine.replicas] == [ResidentWorkerServingEngine] * 2
    assert [r.runtime.runtime_plan.environment.available_core_ids for r in engine.replicas] == [
        (0,),
        (1,),
    ]
    # Every replica is the same model at the same profile; one snapshot resolution.
    assert len({r.runtime.runtime_plan.profile_identity for r in engine.replicas}) == 1
    assert len(no_download) == 1
    assert stack.runtime is engine.replicas[0].runtime
    # A video model's queue is the video service's FIFO, one job per replica at a time.
    video = stack.resolved_model.metadata.output_modality == "video"
    assert [r.config.max_queued_requests == 0 for r in engine.replicas] == [video] * 2


def test_dp_degree_one_is_the_plain_resident_engine(monkeypatch, no_download):
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    stack = factory_mod.build_serving_stack(_options())
    assert type(stack.engine) is ResidentWorkerServingEngine
