#!/usr/bin/env python
"""The difflet argv of one eval cell on one or several devices, for cellx.sh.
Flags come from suites/<model>.yaml (recipe + variant args), resolved, validated and routed to
compile / generate by the tree's own bench code (difflet.bench.suite / recipe), so they are what
"difflet bench run --dry-run" prints for the cell.
The recipe's "threads" and the bench env are not applied (cellx.sh owns the environment).
The cell's world size (the CLI's own tp x cp x cfg, what the router would give its worker) must
equal the number of cores in NEURON_RT_VISIBLE_CORES, which cellx.sh exports (unset: 0-3, one
device); that is checked in every mode, not only "timed".

usage: argvx.py <model> <variant> <compile|smoke|timed|requests> <cache dir> <work dir> [extra flags]
  compile   compile <compile argv> --cache-dir C                              one token per line
  smoke     generate <generate argv, --steps 10> --output W/smoke.<ext> --work-dir W/smoke_work ...
  timed     generate <generate argv without --prompt> --requests W/requests.jsonl --work-dir W/work
            --keep-work-dir --cache-dir C; refused (exit 3) unless the tree's CLI accepts it and
            every flag reaches the router's worker process (see carried())
  requests  the two identical request lines of "timed" (recipe prompt and seed)
  extra flags go to generate and, where compile knows them, to compile (bench's pass-through)
usage: argvx.py --self-test   every variant of every suite through the timed checks, each on as
                              many cores as it takes (CPU only)
Run with PYTHONPATH=<code tree> (cellx.sh: $SRC).
"""
import contextlib
import copy
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.pop(0)  # this directory (collect.py, report.py ...) must not shadow imports

from difflet.backends.neuron.runtime import parse_core_list  # noqa: E402
from difflet.bench import host as H  # noqa: E402
from difflet.bench import recipe as R  # noqa: E402
from difflet.bench.suite import load_suite  # noqa: E402

# bench's flag check asks the host for its core count: "neuron-ls -j", else an import of
# torch_neuronx. Both open /dev/neuron*; a dry run, and a call still waiting for its device, must
# not. "Not detected" skips that one check (the CLI's _resolve_total_cores is its only caller);
# carried() still holds the cell to the cores cellx.sh pins.
mock.patch("difflet.planner.hardware.detect_hardware",
           return_value=mock.Mock(source="not probed")).start()

# generate flags the router does not put on the worker's command line, and what carries them
VISIBLE = os.environ.get("NEURON_RT_VISIBLE_CORES") or "0-3"  # read before anything scrubs it
ROUTER_OWN = {"requests", "work-dir"}  # the queue; the worker gets <work-dir>/worker_0
ENV = {"backend": lambda v, e: e.get("DIFFLET_BACKEND") == v,
       "attention": lambda v, e: (e.get("DIFFLET_EXP_ATTN_CONSTMAX"), e.get("DIFFLET_ATTN_QUANT"))
       == {"cte": (None, None), "const-max": ("1", None), "mx_attention": (None, "mxfp8")}[v],
       # --cp-kernel (#232) writes all five kernel switches; the list is the tree's own
       "cp-kernel": lambda v, e: all(e.get(n) in ("0", "1") for n in importlib.import_module(
           "difflet.pipeline.parallel_config").CP_KERNEL_ENVS)}


def cell(model, variant):
    runs = [r for r in load_suite(str(HERE / "suites" / f"{model}.yaml")).runs if r.variant == variant]
    assert len(runs) == 1, f"{model}: {len(runs)} runs for variant {variant!r}"
    recipe = runs[0].recipe
    assert not recipe.env_force and not recipe.env_default, f"{recipe.name}: recipe env is not applied here"
    return recipe


def requests(recipe, work):
    ext = "mp4" if "num-frames" in recipe.args else "png"
    return [json.dumps({"prompt": recipe.args["prompt"], "output": f"{work}/warm_{i}.{ext}",
                        "seed": recipe.args["seed"]}, ensure_ascii=False) for i in (1, 2)]


def build(model, variant, mode, cache, work, extra=(), visible=VISIBLE):
    recipe = cell(model, variant)
    if mode == "requests":
        return requests(recipe, work)
    if mode == "smoke":
        recipe = R.merge_args(recipe, {"steps": 10})
    plan = R.plan(recipe, extra)  # the CLI's own parsers and argument checks, both commands
    flags = [t for k, v in R.split_flags(plan.generate_argv) if k != "prompt" for t in (f"--{k}", *v)]
    argv = ["generate", *flags, "--requests", f"{work}/requests.jsonl",
            "--work-dir", f"{work}/work", "--keep-work-dir", "--cache-dir", cache]
    lost = carried(argv, requests(recipe, work), visible)  # every mode: refuses a world != the cores
    if mode == "compile":
        return ["compile", *plan.compile_argv, "--cache-dir", cache]
    if mode == "smoke":
        ext = "mp4" if "num-frames" in recipe.args else "png"
        return ["generate", *plan.generate_argv, "--output", f"{work}/smoke.{ext}",
                "--work-dir", f"{work}/smoke_work", "--keep-work-dir", "--cache-dir", cache]
    assert mode == "timed", mode
    assert not lost, f"{model} {variant}: flags that would not reach the worker: {lost}"
    return argv


def carried(argv, lines, visible=VISIBLE):
    """Run the tree's CLI on ``argv`` up to the router (parser, check_command_args, _dispatch_dp
    with run_router stubbed), then return the flags of ``argv`` the worker process would lose:
    not the same value after parsing router.worker_cli_args() and not exported in the env.
    ``visible`` is the cell's NEURON_RT_VISIBLE_CORES: the replica must take exactly those cores
    (None, the self-test: whatever it takes of the host's 64)."""
    from difflet.cli.dp import router

    M = importlib.import_module("difflet.cli.main")  # difflet.cli.main is also a function

    args = M._build_parser().parse_args(argv)
    want = copy.copy(args)
    with mock.patch.dict(os.environ), tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        for name in [n for n in os.environ if H.scrubbed(n)]:
            del os.environ[name]
        os.environ["NEURON_RT_VISIBLE_CORES"] = visible or "0-63"  # as cellx.sh pins
        f.write("\n".join(lines) + "\n")
        f.flush()
        args.requests = f.name
        M.check_command_args(args)
        with mock.patch.object(router, "run_router", return_value=0) as run:
            try:
                M._dispatch_dp(args)
            except SystemExit as exc:
                assert exc.code == 0, exc.code
        (routed, reqs), cores = run.call_args.args, run.call_args.kwargs["replica_cores"]
        env = dict(os.environ)
    have = len(parse_core_list(visible)) if visible else cores
    assert cores == have, (f"the cell's world (tp x cp x cfg) is {cores} cores, "
                           f"NEURON_RT_VISIBLE_CORES={visible} has {have}")
    assert len(reqs) == 2 and reqs[0].output != reqs[1].output, reqs
    assert all((r.prompt, r.seed) == (reqs[0].prompt, reqs[0].seed) for r in reqs), reqs
    gen = R.engine_parsers()["generate"]
    worker = gen.parse_args([*router.worker_cli_args(routed), "--requests-dir", "x", "--worker-index", "0"])
    lost = []
    for key, values in R.split_flags(argv[1:]):
        dest = gen._option_string_actions[f"--{key}"].dest
        if key in ENV:
            ok = ENV[key](values[0], env)
        else:
            ok = key in ROUTER_OWN or getattr(worker, dest) == getattr(want, dest)
        if not ok:
            lost.append(f"--{key}")
    return lost


def self_test():
    cells = 0
    for path in sorted((HERE / "suites").glob("*.yaml")):
        for run in load_suite(str(path)).runs:
            argv = build(path.stem, run.variant, "timed", "/c", "/w", visible=None)  # asserts nothing is lost
            assert "--prompt" not in argv and "--output" not in argv, argv
            print(f"ok {path.stem} {run.variant}: {len(argv)} tokens, nothing lost", file=sys.stderr)
            cells += 1
    # the detector itself: --total-cores is a generate flag the router does not forward
    argv = build("wan21", "C1", "timed", "/c", "/w", visible="0-3")
    lost = carried([*argv, "--total-cores", "4"], requests(cell("wan21", "C1"), "/w"), "0-3")
    assert lost == ["--total-cores"], lost
    for mode in ("compile", "smoke", "timed"):  # the world size against the cores, in every mode
        for variant, cores in (("C1", "0-7"), ("C1x4", "0-3"), ("C1x4", "0-7"), ("A8", "0-15")):
            try:
                build("wan22", variant, mode, "/c", "/w", visible=cores)
            except (AssertionError, SystemExit) as exc:  # too few cores: the CLI's own exit 1
                assert "world" in str(exc) or exc.code == 1, exc
            else:
                raise AssertionError(f"wan22 {variant} {mode} accepted on cores {cores}")
    for variant, cores in (("C1", "24-27"), ("A8", "24-31"), ("B8_E1", "40-47"), ("C2x4", "0-15"),
                           ("C1x4_E1", "32-47")):
        build("wan22", variant, "compile", "/c", "/w", visible=cores)
        build("hunyuan_video", variant, "timed", "/c", "/w", visible=cores)
    reqs = [json.loads(line) for line in build("wan21", "C1", "requests", "/c", "/w")]
    assert [r["output"] for r in reqs] == ["/w/warm_1.mp4", "/w/warm_2.mp4"] and reqs[0]["seed"] == 42, reqs
    assert json.loads(build("flux", "C2", "requests", "/c", "/w")[0])["output"] == "/w/warm_1.png"
    smoke = build("wan21", "C1", "smoke", "/c", "/w")
    assert smoke[smoke.index("--steps") + 1] == "10" and smoke.count("--steps") == 1, smoke
    print(f"self-test ok: {cells} cells", file=sys.stderr)


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(sys.stderr):  # the CLI's checks print; stdout is the answer
            if sys.argv[1:] == ["--self-test"]:
                out = self_test() or []
            else:
                assert len(sys.argv) >= 6, __doc__
                out = build(*sys.argv[1:6], sys.argv[6:])
                assert not any("\n" in token for token in out), "a token holds a newline"
    except (AssertionError, R.RecipeError) as exc:
        sys.exit(f"argvx.py: {exc}")  # exit 1
    print("\n".join(out), end="\n" if out else "")
