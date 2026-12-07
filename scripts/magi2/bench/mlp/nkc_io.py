"""Offline NKI -> NEFF compile for trn2 (no device opened) and neuron-bench timing on one LNC2 core."""
import glob
import os
import re
import subprocess
import sys
import time
from dataclasses import replace

BENCH = os.path.dirname(os.path.abspath(__file__))


def compile_neff(kernel, *args, out_dir, lnc=2, target="trn2", **kwargs):
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.framework.kernel import _set_active_top_level_kernel

    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    k, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), *args, **kwargs)
    inputs = k._bind_args(args, kwargs)
    os.makedirs(out_dir, exist_ok=True)
    opts = replace(k._compile_opts(), artifacts_dir=out_dir, output_path=os.path.join(out_dir, "kernel.neff"),
                   enable_simulation=False)
    res = {"dir": out_dir}
    with _set_active_top_level_kernel(k):
        t0 = time.time()
        nir = compile_kernel_to_nir(k, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
        res["trace_s"] = round(time.time() - t0, 1)
        res["est_ns"] = getattr(nir, "total_time_ns", None)
        res["est_util"] = getattr(nir, "estimated_utilization", None)
        t1 = time.time()
        _compile_bir_to_neff(nir, opts, {})
        res["neff_s"] = round(time.time() - t1, 1)
    res["neff"] = os.path.join(out_dir, "kernel.neff") if os.path.exists(os.path.join(out_dir, "kernel.neff")) else None
    res["instr"] = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "nc*", "sg*", "instruction_stats.txt"))):
        total = 0
        for line in open(p):
            m = re.match(r"\W*\s*(\S[^│]*?)\s*│\s*(\d+)\s*│", line)
            if m:
                total += int(m.group(2))
        res["instr"][p.split(os.sep)[-3]] = total
    return res


def bench_neff(neff: str, core: int = 32, n: int = 20, warm: int = 3) -> dict:
    """Latency of one NEFF on one LNC2 logical core (inputs zero-filled)."""
    out = os.path.join(os.path.dirname(neff), "bench")
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(core), NEURON_LOGICAL_NC_CONFIG="2")
    p = subprocess.run(["/opt/aws/neuron/bin/neuron-bench", "exec", "-n", str(n), "-w", str(warm),
                        "--enable-only-latency", "--fixed-nc-count", "1", "-f", "zero", "-o", out, neff],
                       env=env, capture_output=True, text=True)
    txt = p.stdout + p.stderr
    open(os.path.join(out, "stdout.txt"), "w").write(txt)
    for line in txt.splitlines():
        f = line.split()
        if len(f) >= 13 and f[0] == "1" and f[1] == "1":
            return {"L50_us": float(f[8]), "NCL1_us": float(f[10]), "NCL50_us": float(f[11]), "NCL99_us": float(f[12])}
    return {"error": txt[-1500:]}
