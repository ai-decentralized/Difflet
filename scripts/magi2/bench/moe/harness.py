"""Torch-free multi-rank NEFF runs via `neuron-explorer capture` (moe bench; same pattern as the a2a harness):
compile, write per-rank .npy inputs, run with saved outputs, load outputs, wall-clock timing."""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"
CORES = os.environ.get("MAGI2_CORES", "0-31")
COMM = "localhost:62000"


def compile_neff(kernel, inputs: dict, outdir: Path, lnc: int = 2):
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    opts = CompileOptions(target="trn2", lnc=lnc, output_path=str(outdir / "file.neff"),
                          artifacts_dir=str(outdir / "artifacts"))
    t0 = time.monotonic()
    bir = compile_to_bir(kernel_func=kernel, frontend=TracerFrontend(), inputs=inputs, compile_opts=opts)
    t1 = time.monotonic()
    ins = [s.name for s in bir.descriptor.input_specs]
    outs = [s.name for s in bir.descriptor.output_specs]
    c = compile_bir_to_neff(opts, bir, [], ins, outs)
    meta = {"neff": str(c.neff_path), "inputs": ins, "outputs": outs, "trace_s": round(t1 - t0, 1),
            "ncc_s": round(time.monotonic() - t1, 1),
            "out_specs": [[list(s.shape), str(s.dtype)] for s in bir.descriptor.output_specs]}
    json.dump(meta, open(outdir / "neff.json", "w"), indent=1)
    return meta


def write_inputs(per_rank: list, names: list, indir: Path):
    """per_rank[r][name] -> ndarray; an array object shared by all ranks is written once."""
    indir = Path(indir)
    indir.mkdir(parents=True, exist_ok=True)
    done = {}
    lines = []
    for r, d in enumerate(per_rank):
        items = []
        for n in names:
            a = d[n]
            shared = all(q[n] is a for q in per_rank)
            path = indir / (f"{n}.npy" if shared else f"{n}.r{r}.npy")
            if id(a) not in done:
                np.save(path, np.ascontiguousarray(a))
                done[id(a)] = str(path)
            items += [n, done[id(a)]]
        lines.append(items)
    return lines


def capture(neff, ifmaps, rundir, *, num_exec=2, save=True, timeout=3600):
    rundir = Path(rundir)
    rundir.mkdir(parents=True, exist_ok=True)
    world = len(ifmaps)
    cmd = [EXPLORER, "capture", "-n", neff, "-s", str(rundir / "profile.ntff"), "--num-exec", str(num_exec),
           "--profile-nth-exec", "0", "--disable-profile"]
    if save:
        cmd += ["--save-output-npy", "--save-nth-output", str(num_exec)]
    mi = rundir / "multi_input.txt"
    mi.write_text("\n".join(" ".join(items) for items in ifmaps) + "\n")
    cmd += ["--collectives-workers-per-node", str(world), "--collectives-worker-count", str(world), "-i", "0",
            "-m", str(mi)]
    if save:
        cmd += [f"--save-output-rank={r}" for r in range(world)]
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=CORES, NEURON_LOGICAL_NC_CONFIG="2", NEURON_RT_ROOT_COMM_ID=COMM)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=rundir, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0
    (rundir / "capture.log").write_text(" ".join(cmd) + "\n\n" + p.stdout + "\n" + p.stderr)
    return {"rc": p.returncode, "wall_s": round(dt, 3), "tail": (p.stdout + p.stderr)[-2500:]}


def load_output(rundir, meta, rank, exec_idx, i=0):
    import ml_dtypes

    base = Path(rundir) / f"output_worker_{rank}"
    name = meta["outputs"][i]
    shape, dt = meta["out_specs"][i]
    for c in (f"{name}.{exec_idx}.npy", f"{name}.npy", f"{name}.{exec_idx}.bin", f"{name}.bin"):
        f = base / c
        if f.exists():
            if f.suffix == ".npy":
                a = np.load(f)
                return a.view(ml_dtypes.bfloat16) if a.dtype == np.dtype("V2") else a
            npdt = {"bfloat16": ml_dtypes.bfloat16, "float32": np.float32}[dt.split(".")[-1]]
            return np.fromfile(f, dtype=npdt).reshape(shape)
    raise FileNotFoundError(f"{name} rank {rank}: {sorted(os.listdir(base))}")


def time_exec(neff, ifmaps, rundir, n1=2, n2=12):
    a = capture(neff, ifmaps, Path(rundir) / f"t{n1}", num_exec=n1, save=False)
    b = capture(neff, ifmaps, Path(rundir) / f"t{n2}", num_exec=n2, save=False)
    if a["rc"] or b["rc"]:
        return {"rc": (a["rc"], b["rc"]), "tail": (b if b["rc"] else a)["tail"]}
    return {"per_exec_ms": round(1000 * (b["wall_s"] - a["wall_s"]) / (n2 - n1), 2), "wall": (a["wall_s"], b["wall_s"])}
