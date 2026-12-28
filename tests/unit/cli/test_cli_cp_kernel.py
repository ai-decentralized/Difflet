"""``--cp-kernel`` on compile/generate/run: parsing, the five kernel switches each value writes,
the refusals (before anything is exported), and its way to stages and DP workers, which is the
environment (no stage or worker flag, no stage-key field)."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

import pytest

from difflet.cli.stage import _build_stage_parser
from difflet.pipeline.parallel_config import CP_KERNEL_ENVS, CP_KERNELS

FLUX = "black-forest-labs/FLUX.1-dev"
QWEN = "Qwen/Qwen-Image"
WAN = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
HV = "hunyuanvideo-community/HunyuanVideo"
LTX2 = "Lightricks/LTX-2"
H3 = "MiniMaxAI/MiniMax-H3"

GATHER_KV, RING, RING_CONSTMAX, JOINT_RING, TEXT_SPLIT = CP_KERNEL_ENVS
CONSTMAX_ENV = "DIFFLET_EXP_ATTN_CONSTMAX"


def _main():
    return importlib.import_module("difflet.cli.main")


def _parse(*flags):
    return _main()._build_parser().parse_args(list(flags))


@pytest.fixture
def env(monkeypatch):
    """The variables the code under test reads and writes, unset now and restored afterwards
    even though it assigns os.environ itself (delenv of an absent name records nothing to
    undo; CI's pytest catches the leak)."""
    for name in (*CP_KERNEL_ENVS, "DIFFLET_BACKEND", "DIFFLET_EXEC_MODE", CONSTMAX_ENV,
                 "DIFFLET_ATTN_QUANT"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def _args(model, kernel, *, cp_mode="gather_kv", cp_degree=2, backend="neuron"):
    return argparse.Namespace(model_id=model, backend=backend, cp_kernel=kernel, cp_mode=cp_mode,
                              cp_degree=cp_degree)


def _switches():
    return tuple(os.environ.get(name) for name in CP_KERNEL_ENVS)


@pytest.mark.parametrize("command", ["compile", "generate", "run"])
def test_cp_kernel_parses_on_compile_generate_and_run_and_is_absent_by_default(command):
    assert CP_KERNELS == ("graph", "loop", "running-max", "const-max", "const-max-nosplit", "auto")
    for kernel in CP_KERNELS:
        assert _parse(command, "--model-id", WAN, "--cp-kernel", kernel).cp_kernel == kernel
    assert _parse(command, "--model-id", WAN).cp_kernel is None  # absent: the environment's
    with pytest.raises(SystemExit):
        _parse(command, "--model-id", WAN, "--cp-kernel", "ring")
    parsed, extra = _build_stage_parser().parse_known_args(
        ["--orchestrator", WAN, "--stage", "generate", "--cp-kernel", "loop"])
    assert extra == ["--cp-kernel", "loop"] and not hasattr(parsed, "cp_kernel")


@pytest.mark.parametrize("cp_mode, kernel, model, zeroed", [
    ("gather_kv", "graph", WAN, {GATHER_KV}),
    ("gather_kv", "const-max", WAN, set()),
    ("ring", "loop", HV, {RING}),
    ("ring", "running-max", FLUX, {RING_CONSTMAX}),
    ("ring", "const-max", QWEN, set()),
    ("ring", "const-max-nosplit", HV, {TEXT_SPLIT}),
])
def test_cp_kernel_writes_all_five_switches(env, cp_mode, kernel, model, zeroed):
    """Each value names one path, so it writes every switch: an exported one cannot change it."""
    want = tuple("0" if name in zeroed else "1" for name in CP_KERNEL_ENVS)
    env.setenv(CONSTMAX_ENV, "1")
    _main()._apply_cp_kernel(_args(model, kernel, cp_mode=cp_mode))
    assert _switches() == want
    for name, value in zip(CP_KERNEL_ENVS, want):  # over the opposite ambient values
        env.setenv(name, "1" if value == "0" else "0")
    _main()._apply_cp_kernel(_args(model, kernel, cp_mode=cp_mode))
    assert _switches() == want


def test_without_cp_kernel_the_ambient_switches_are_kept(env):
    for name in CP_KERNEL_ENVS:
        env.setenv(name, "0")
    _main()._apply_cp_kernel(_args(WAN, None, cp_mode="ring"))
    _main()._apply_cp_kernel(argparse.Namespace(model_id=WAN))  # a Namespace without the flag
    assert _switches() == ("0",) * 5


@pytest.mark.parametrize("args, attention, phrase", [
    (_args(WAN, "graph", backend="trainium"), None, "runs on the neuron backend only"),
    # loop is not a gather_kv value either: the CP degree is checked first
    (_args(WAN, "loop", cp_degree=None), None, "needs context parallelism (--cp-degree > 1)"),
    (_args(WAN, "loop", cp_mode="ulysses"), None, "Ulysses attention has no CP kernel"),
    (_args(WAN, "loop"), None,
     "does not apply to --cp-mode gather_kv; with --cp-mode gather_kv choose one of: graph, "
     "const-max."),
    (_args(WAN, "graph", cp_mode="ring"), None,
     "choose one of: loop, running-max, const-max, const-max-nosplit."),
    (_args(FLUX, "const-max"), "const-max",
     "is not available for flux; models with it: hunyuan_video, hunyuan_video_15, qwen_image, "
     "wan."),
    (_args(LTX2, "const-max"), "const-max", "is not available for ltx_2"),
    (_args(QWEN, "running-max", cp_mode="ring"), None,
     "is not available for qwen_image; models with it: flux, wan."),
    (_args(LTX2, "const-max", cp_mode="ring"), None,
     "models with it: flux, hunyuan_video, hunyuan_video_15, qwen_image, wan."),
    (_args(WAN, "const-max-nosplit", cp_mode="ring"), None, "is not available for wan"),
    (_args(WAN, "const-max"), "cte", "it needs --attention const-max"),
    (_args(WAN, "const-max"), "mx_attention", "it needs --attention const-max"),
])
def test_a_cp_kernel_that_does_not_apply_is_refused_before_anything_is_exported(
        env, capsys, args, attention, phrase):
    cli_main = _main()
    if attention is not None:  # as main() does first: --attention's variable is in the environment
        cli_main._apply_backend_flags(argparse.Namespace(
            backend="neuron", exec_mode=None, attention=attention, model_id=args.model_id))
    for name in CP_KERNEL_ENVS:
        env.setenv(name, "0")
    with pytest.raises(SystemExit) as exc:
        cli_main._apply_cp_kernel(args)
    err = capsys.readouterr().err
    assert exc.value.code == 2 and err.startswith("Error: --cp-kernel ") and phrase in err
    assert _switches() == ("0",) * 5


def test_gather_kv_const_max_accepts_an_ambient_const_max_switch(env):
    """The ranks read DIFFLET_EXP_ATTN_CONSTMAX whoever exported it, so the check does too."""
    env.setenv(CONSTMAX_ENV, "1")
    _main()._apply_cp_kernel(_args(WAN, "const-max"))
    assert _switches() == ("1",) * 5


def test_cp_kernel_takes_the_backend_from_the_environment_like_attention(env):
    env.setenv("DIFFLET_BACKEND", "neuron")
    _main()._apply_cp_kernel(_args(WAN, "loop", cp_mode="ring", backend=None))
    assert os.environ[RING] == "0"


@pytest.mark.parametrize("model, cp_mode, kernel", [
    (FLUX, "gather_kv", "graph"), (LTX2, "gather_kv", "graph"), (H3, "gather_kv", "graph"),
    (WAN, "ring", "loop"), (HV, "ring", "loop"),
])
def test_graph_and_loop_are_accepted_on_every_model_of_the_mode(env, model, cp_mode, kernel):
    """The paths without a CP kernel exist for every model, also those with no kernel to leave."""
    _main()._apply_cp_kernel(_args(model, kernel, cp_mode=cp_mode))
    assert os.environ[GATHER_KV if kernel == "graph" else RING] == "0"


def test_cp_kernel_is_checked_against_the_cp_degree_mode_resolves(env, capsys):
    """--mode latency gives a distilled model CP 4 with no --cp-degree on the command line: the
    check runs after that, on the degree that will run."""
    cli_main = _main()
    env.setattr(cli_main, "_validate_capacity", lambda args: None)
    flags = ["compile", "--model-id", HV, "--backend", "neuron", "--cp-mode", "ring",
             "--cp-kernel", "loop"]
    cli_main.check_command_args(_parse(*flags, "--mode", "latency"))
    assert os.environ[RING] == "0"
    with pytest.raises(SystemExit) as exc:
        cli_main.check_command_args(_parse(*flags))
    assert exc.value.code == 2 and "needs context parallelism" in capsys.readouterr().err


def test_cp_kernel_reaches_stages_and_dp_workers_through_the_environment(env):
    """A DP worker's command line carries no --cp-kernel: the worker must keep the switches its
    router exported, so the absent flag neither checks nor clears anything."""
    from difflet.cli.dp.router import worker_cli_args

    cli_main = _main()
    args = _parse("generate", "--model-id", WAN, "--backend", "neuron", "--cp-degree", "2",
                  "--cp-mode", "ring", "--cp-kernel", "loop")
    cli_main._apply_cp_kernel(args)
    exported = _switches()
    args.dp = 2
    worker_line = worker_cli_args(args)
    assert "--cp-kernel" not in worker_line
    worker = _parse("generate", *worker_line)
    assert worker.cp_kernel is None
    cli_main._apply_cp_kernel(worker)
    assert _switches() == exported == ("1", "0", "1", "1", "1")


_ORDER_PROBE = """
import importlib, sys
m = importlib.import_module("difflet.cli.main")
def stop(args):  # the orchestrator: the first code that imports a backend module
    pre = "difflet.backends.neuron.ops_impl.attention" in sys.modules
    from difflet.backends.neuron.ops_impl import attention as a
    print("RESULT", pre, a._GATHER_KV_KERNEL, a._RING_KERNEL, a._RING_CONSTMAX,
          a._JOINT_RING_KERNEL, a._JOINT_RING_TEXT_SPLIT)
    raise SystemExit(0)
m._get_orchestrator = stop
m._validate_capacity = lambda args: None  # a CPU host has no cores for cp 2
m.main(sys.argv[1:])
"""


@pytest.mark.parametrize("model, flags, expect", [
    (WAN, ["--cp-mode", "ring", "--cp-kernel", "loop"], "True False True True True"),
    (WAN, ["--cp-mode", "ring", "--cp-kernel", "running-max"], "True True False True True"),
    (HV, ["--cp-mode", "ring", "--cp-kernel", "const-max-nosplit"], "True True True True False"),
    (WAN, ["--attention", "const-max", "--cp-kernel", "graph"], "False True True True True"),
    (WAN, [], "True True True True True"),
])
def test_cp_kernel_sets_its_switches_before_any_backend_module_is_imported(model, flags, expect):
    """The five switches are resolved once, when ops_impl/attention.py is imported: main()
    exports --cp-kernel before anything imports a backend (the orchestrator, the stages)."""
    import subprocess
    import sys

    environ = {k: v for k, v in os.environ.items()
               if k not in (*CP_KERNEL_ENVS, CONSTMAX_ENV, "DIFFLET_ATTN_QUANT")}
    environ.update(DIFFLET_BACKEND="cpu", PYTHONPATH=str(Path(__file__).parents[3]))
    argv = ["generate", "--model-id", model, "--backend", "neuron", "--tp-degree", "2",
            "--cp-degree", "2", "--prompt", "p", "--output", "/nonexistent/o.mp4", *flags]
    proc = subprocess.run([sys.executable, "-c", _ORDER_PROBE, *argv], env=environ,
                          capture_output=True, text=True)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT")]
    assert lines, proc.stderr[-3000:]
    assert lines[-1] == f"RESULT False {expect}"


def test_the_cp_kernel_help_names_what_each_value_runs_and_what_it_exports():
    generate = next(a for a in _main()._build_parser()._actions
                    if isinstance(a, argparse._SubParsersAction)).choices["generate"]

    def help_of(dest):
        return " ".join(next(a.help for a in generate._actions if a.dest == dest).split())

    for words in ("'graph', K and V all-gathered in the graph", "the gather-KV const-max kernel",
                  "'loop', the permute loop",
                  "'running-max', the running-max ring kernel (Wan, FLUX.1-dev)",
                  "at most 16,384 rows per rank", "Pass it to compile and generate alike",
                  *CP_KERNEL_ENVS):
        assert words in help_of("cp_kernel"), words
    assert "gather-KV const-max kernel (--cp-kernel)" in help_of("attention")
    assert "--cp-kernel picks what gather_kv and ring run" in help_of("cp_mode")


@pytest.mark.parametrize("platform, model, expect", [
    ("trn2", HV, "graph"),       # the kernel measured slower on trn2
    ("trn2", WAN, "const-max"),
    ("trn3", HV, "const-max"),
])
def test_auto_writes_the_switches_of_the_measured_kernel(env, monkeypatch, platform, model, expect):
    env.setenv("DIFFLET_BACKEND", "neuron")
    env.setenv(CONSTMAX_ENV, "1")
    monkeypatch.setattr(_main(), "detected_platform", lambda: platform)
    args = _args(model, "auto", cp_degree=4)
    _main()._apply_cp_kernel(args)
    assert args.cp_kernel == expect
    _main()._apply_cp_kernel(_args(model, expect, cp_degree=4))  # the same switches by name
    by_name = _switches()
    for name in CP_KERNEL_ENVS:
        env.delenv(name)
    _main()._apply_cp_kernel(_args(model, "auto", cp_degree=4))
    assert _switches() == by_name


@pytest.mark.parametrize("platform, model, cp_degree, const_max", [
    (None, WAN, 4, True),        # platform unknown
    ("trn2", FLUX, 4, True),     # no measurement for the model
    ("trn2", WAN, 1, True),      # no CP
    ("trn2", WAN, 4, False),     # the gather-KV kernel needs --attention const-max
])
def test_auto_without_a_measurement_keeps_the_ambient_switches(env, monkeypatch, platform,
                                                                model, cp_degree, const_max):
    env.setenv("DIFFLET_BACKEND", "neuron")
    if const_max:
        env.setenv(CONSTMAX_ENV, "1")
    monkeypatch.setattr(_main(), "detected_platform", lambda: platform)
    _main()._apply_cp_kernel(_args(model, "auto", cp_degree=cp_degree))
    assert _switches() == (None,) * len(CP_KERNEL_ENVS)
