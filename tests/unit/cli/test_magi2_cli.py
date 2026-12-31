"""The MAGI-2 CLI driver (neuron only): what it refuses before torchrun starts, the one stage
launch it plans and the arguments the stage parser receives. Torch-free; no stage runs."""

import argparse

import pytest

from difflet.cli import stage
from difflet.cli.orchestrators import magi2 as cli


def _args(**overrides):
    base = dict(
        model_id="sand-ai/MAGI-2-preview", model_path=None, revision=None, tp_degree=None,
        cp_degree=None, height=None, width=None, num_frames=None, shapes=None, steps=None, seed=42,
        prompt="A red fox walks through fresh snow.", negative_prompt=None, output="fox.mp4",
        cache_dir=None, exec_mode=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_defaults_are_the_benchmark_request():
    assert cli.check_request(_args()) == []
    assert cli.check_request(_args(height=512, width=896, num_frames=125, tp_degree=1, cp_degree=16)) == []


@pytest.mark.parametrize(("overrides", "text"), [
    ({"height": 480}, "fixed at 512x896x125"),
    ({"num_frames": 121}, "fixed at 512x896x125"),
    ({"tp_degree": 4}, "--tp-degree 1"),
    ({"cp_degree": 8}, "--cp-degree is 16"),
    ({"shapes": "512x896x125"}, "--shapes"),
])
def test_refusals(overrides, text):
    assert any(text in p for p in cli.check_request(_args(**overrides)))


def test_generate_launches_one_stage_of_32_ranks(monkeypatch):
    calls = []
    monkeypatch.setattr("difflet.cli.orchestrators.torchrun.torchrun_backend", lambda: "neuron")
    monkeypatch.setattr(cli.runner, "run_stage", lambda *a, **k: calls.append((a, k)))
    cli.Magi2Orchestrator(_args(negative_prompt="blurry", exec_mode="eager")).generate()
    [(pos, kw)] = calls
    assert pos == ("sand-ai/MAGI-2-preview", "generate")
    assert kw["num_cores"] == 32 and kw["virtual_core_size"] is None
    parsed, _ = stage._build_stage_parser().parse_known_args(
        ["--orchestrator", "sand-ai/MAGI-2-preview", "--stage", "generate", *kw["cli_args"]])
    assert (parsed.tp_degree, parsed.cp_degree, parsed.cfg_parallel) == (1, 16, True)
    assert (parsed.height, parsed.width, parsed.num_frames, parsed.steps) == (512, 896, 125, 100)
    assert parsed.prompt == "A red fox walks through fresh snow." and parsed.seed == 42
    assert parsed.negative_prompt == "blurry" and parsed.exec_mode == "eager"
    assert parsed.output.endswith("/fox.mp4") and parsed.output.startswith("/")
    assert parsed.backend == "neuron"


def test_local_checkpoint_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(cli.MODEL_PATH_ENV, str(tmp_path))
    forwarded = cli.Magi2Orchestrator(_args())._stage_args()
    assert forwarded[forwarded.index("--model-path") + 1] == str(tmp_path)


def test_refuses_other_backends(monkeypatch):
    monkeypatch.setattr("difflet.cli.orchestrators.torchrun.torchrun_backend", lambda: None)
    with pytest.raises(SystemExit, match="neuron backend only"):
        cli.Magi2Orchestrator(_args()).generate()


def test_model_maps_agree():
    from difflet.cli.main import _MODEL_TYPE, VALID_MODELS
    from difflet.registry import resolve_model

    assert "sand-ai/MAGI-2-preview" in VALID_MODELS
    assert stage._load_orchestrator_class("sand-ai/MAGI-2-preview") is cli.Magi2Orchestrator
    entry = resolve_model("sand-ai/MAGI-2-preview", model_type=_MODEL_TYPE["sand-ai/MAGI-2-preview"])
    assert entry.name == "magi2" and entry.backends == ("neuron",)
    assert entry.default_parallel.world_size == 32
