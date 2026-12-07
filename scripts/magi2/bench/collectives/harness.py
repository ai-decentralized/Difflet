"""Torch-free multi-rank NEFF runs via `neuron-explorer capture` (pattern of scripts/magi2/neffrun.py,
rewritten here for the moe bench; same runtime tool)."""
import os, subprocess, time
from pathlib import Path

EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"


def capture(neff, ifmaps, rundir, *, cores, num_exec=2, timeout=3600):
    rundir = Path(rundir); rundir.mkdir(parents=True, exist_ok=True)
    world = len(ifmaps)
    cmd = [EXPLORER, "capture", "-n", neff, "-s", str(rundir / "profile.ntff"), "--num-exec", str(num_exec),
           "--profile-nth-exec", "0", "--disable-profile"]
    if world > 1:
        mi = rundir / "multi_input.txt"
        mi.write_text("\n".join(" ".join(items) for items in ifmaps) + "\n")
        cmd += ["--collectives-workers-per-node", str(world), "--collectives-worker-count", str(world), "-i", "0",
                "-m", str(mi)]
    else:
        cmd += ifmaps[0]
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=cores, NEURON_LOGICAL_NC_CONFIG="2",
               NEURON_RT_ROOT_COMM_ID="localhost:62000")
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=rundir, env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.monotonic() - t0
    (rundir / "capture.log").write_text(" ".join(cmd) + "\n\n" + p.stdout + "\n" + p.stderr)
    return {"rc": p.returncode, "wall_s": dt, "tail": (p.stdout + p.stderr)[-2000:]}
