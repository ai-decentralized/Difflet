"""Torch-free device runs of an NKI kernel: trace + neuronx-cc to a NEFF, then `neuron-explorer capture` with
.npy inputs per rank (collectives workers for multi-rank), outputs saved as .npy, optional profile summary.

bf16 arrays are saved as '<V2' .npy (raw bits), which the
runtime accepts.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"


def compile_neff(kernel, inputs: dict, outdir: Path, lnc: int = 2):
    """inputs: name -> ndarray (tensors) or static value. Returns (neff_path, input_names, output_names, times)."""
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    outdir.mkdir(parents=True, exist_ok=True)
    opts = CompileOptions(target="trn2", lnc=lnc, output_path=str(outdir / "file.neff"),
                          artifacts_dir=str(outdir / "artifacts"))
    t0 = time.monotonic()
    bir = compile_to_bir(kernel_func=kernel, frontend=TracerFrontend(), inputs=inputs, compile_opts=opts)
    t1 = time.monotonic()
    ins = [s.name for s in bir.descriptor.input_specs]
    outs = [s.name for s in bir.descriptor.output_specs]
    c = compile_bir_to_neff(opts, bir, [], ins, outs)
    t2 = time.monotonic()
    meta = {"inputs": ins, "outputs": outs, "trace_s": round(t1 - t0, 1), "ncc_s": round(t2 - t1, 1),
            "neff_bytes": Path(c.neff_path).stat().st_size,
            "out_specs": [[list(s.shape), str(s.dtype)] for s in bir.descriptor.output_specs]}
    json.dump(meta, open(outdir / "neff.json", "w"), indent=1)
    return str(c.neff_path), ins, outs, meta


def _save(arr: np.ndarray, path: Path, cache: dict) -> str:
    """Save once per distinct array object (shared weights are written once)."""
    key = id(arr)
    if key in cache:
        return cache[key]
    np.save(path, np.ascontiguousarray(arr))
    cache[key] = str(path)
    return str(path)


def write_inputs(per_rank: list[dict], names: list[str], indir: Path) -> list[list[str]]:
    """Per-rank ifmap lists [name, path, ...]; arrays shared between ranks are stored once."""
    indir.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    lines = []
    for r, inputs in enumerate(per_rank):
        items = []
        for n in names:
            arr = inputs[n]
            shared = all(p[n] is arr for p in per_rank)
            path = indir / (f"{n}.npy" if shared else f"{n}.r{r}.npy")
            items += [n, _save(arr, path, cache)]
        lines.append(items)
    return lines


def capture(neff: str, ifmaps: list[list[str]], rundir: Path, *, cores: str, num_exec: int = 2,
            profile_nth: int = 0, profile_rank: int = 0, save_outputs: bool = True, timeout: int = 3600,
            extra: list[str] | None = None) -> dict:
    """Run the NEFF on len(ifmaps) workers. profile_nth = 0: no profile. Returns {log, ntff(s), outputs dir}."""
    rundir.mkdir(parents=True, exist_ok=True)
    world = len(ifmaps)
    cmd = [EXPLORER, "capture", "-n", neff, "-s", str(rundir / "profile.ntff"), "--num-exec", str(num_exec),
           "--profile-nth-exec", str(profile_nth)]
    if profile_nth == 0:
        cmd += ["--disable-profile"]
    if save_outputs:
        cmd += ["--save-output-npy", "--save-nth-output", str(num_exec)]
    if world > 1:
        mi = rundir / "multi_input.txt"
        mi.write_text("\n".join(" ".join(items) for items in ifmaps) + "\n")
        cmd += ["--collectives-workers-per-node", str(world), "--collectives-worker-count", str(world),
                "-i", str(profile_rank), "-m", str(mi)]
        if save_outputs:
            for r in range(world):
                cmd += [f"--save-output-rank={r}"]
    else:
        cmd += ifmaps[0]
    cmd += extra or []
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=cores, NEURON_LOGICAL_NC_CONFIG="2")
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=rundir, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0
    (rundir / "capture.log").write_text(" ".join(cmd) + "\n\n" + p.stdout + "\n" + p.stderr)
    return {"rc": p.returncode, "wall_s": round(dt, 3), "rundir": str(rundir),
            "tail": (p.stdout + p.stderr)[-3000:]}


def summary(neff: str, ntff: str) -> dict | None:
    p = subprocess.run([EXPLORER, "view", "-n", neff, "-s", ntff, "--output-format", "summary-json"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return None
    d = json.loads(p.stdout)
    return next(iter(d.values()))


def load_outputs(rundir: Path, meta: dict, rank: int, world: int, exec_idx: int) -> list[np.ndarray]:
    """Saved outputs of one rank (``--save-output-npy``; bf16 comes back as raw .bin)."""
    import ml_dtypes

    rundir = Path(rundir)
    base = rundir / f"output_worker_{rank}" if world > 1 else rundir
    res = []
    for name, (shape, dt) in zip(meta["outputs"], meta["out_specs"]):
        cands = [base / f"{name}.{exec_idx}.npy", base / f"{name}.npy", base / f"{name}.{exec_idx}.bin",
                 base / f"{name}.bin"]
        f = next((c for c in cands if c.exists()), None)
        if f is None:
            raise FileNotFoundError(f"{name} (rank {rank}) not in {base}: {sorted(os.listdir(base))}")
        if f.suffix == ".npy":
            a = np.load(f)
            if a.dtype == np.dtype("V2"):
                a = a.view(ml_dtypes.bfloat16)
        else:
            npdt = {"bfloat16": ml_dtypes.bfloat16, "float32": np.float32, "int32": np.int32}[dt.split(".")[-1]]
            a = np.fromfile(f, dtype=npdt).reshape(shape)
        res.append(a)
    return res


def time_exec(neff: str, ifmaps: list[list[str]], rundir: Path, *, cores: str, n1: int = 2, n2: int = 12) -> dict:
    """Per-execution device time from two unprofiled captures: (wall(n2) - wall(n1)) / (n2 - n1)."""
    a = capture(neff, ifmaps, Path(rundir) / f"t{n1}", cores=cores, num_exec=n1, save_outputs=False)
    b = capture(neff, ifmaps, Path(rundir) / f"t{n2}", cores=cores, num_exec=n2, save_outputs=False)
    if a["rc"] or b["rc"]:
        return {"rc": (a["rc"], b["rc"]), "tail": b["tail"] if b["rc"] else a["tail"]}
    return {"per_exec_s": round((b["wall_s"] - a["wall_s"]) / (n2 - n1), 4), "wall": (a["wall_s"], b["wall_s"])}
