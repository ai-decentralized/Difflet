"""scripts/cp_kernels_eval: every suite loads through ``difflet.bench.suite.load_suite`` and every
variant resolves to the CLI argv its cell runs. ``argvx.py --self-test`` does both (each variant's
timed argv through the CLI's own parsers and checks, up to the request router), on the CPU: no
device, no model. A cell runs for hours, so a suite the tree's CLI no longer accepts should fail
here."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "scripts" / "cp_kernels_eval"


def test_every_suite_loads_and_every_variant_resolves_to_a_cli_argv():
    suites = sorted((EVAL / "suites").glob("*.yaml"))
    assert [p.stem for p in suites] == ["flux", "hunyuan_video", "hunyuan_video_15", "ltx_2",
                                        "qwen_image", "wan21", "wan22"]
    # A process of its own: argvx.py drops its directory from sys.path and stubs the hardware
    # probe at import. It imports this checkout, and counts cores as a shell without a pinned
    # device does (its default, 0-3, one device).
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))}
    env.pop("NEURON_RT_VISIBLE_CORES", None)
    done = subprocess.run([sys.executable, "-B", str(EVAL / "argvx.py"), "--self-test"], cwd=REPO,
                          env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    want = {f"{p.stem} {variant}" for p in suites
            for variant in yaml.safe_load(p.read_text(encoding="utf-8"))["variants"]}
    got = set(re.findall(r"^ok (\S+ \S+): \d+ tokens, nothing lost$", done.stderr, re.M))
    assert got == want, sorted(got ^ want)
