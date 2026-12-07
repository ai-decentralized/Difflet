import os
import json, sys, os
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from harness import capture
WORK = Path(os.environ.get("MAGI2_WORK", "magi2_work")); NEFF = WORK / "a2a" / "neff"; RUN = WORK / "a2a" / "runs"
cores = os.environ.get("CORES", "32-63")
for case in sys.argv[1:]:
    d = NEFF / case
    meta_in = sorted(p.name for p in (d).glob("*.json"))
    C = int(float(case.split("_C")[1].split("MB")[0]) * 2**20 / 2)
    inp = RUN / f"in_{C}.npy"
    RUN.mkdir(parents=True, exist_ok=True)
    if not inp.exists():
        np.save(inp, np.zeros((32, C), dtype=np.dtype("V2")))
    name = json.load(open(d / "meta.json"))["inputs"][0] if (d / "meta.json").exists() else "src"
    ifmaps = [[name, str(inp)] for _ in range(32)]
    res = {}
    for n in (2, 7):
        r = capture(str(d / "kernel.neff"), ifmaps, RUN / case / f"n{n}", cores=cores, num_exec=n)
        res[n] = r
        if r["rc"]:
            print(case, "FAIL", r["tail"][-1500:]); break
    else:
        print(json.dumps({"case": case, "wall2": round(res[2]["wall_s"], 3), "wall7": round(res[7]["wall_s"], 3),
                          "per_exec_ms": round((res[7]["wall_s"] - res[2]["wall_s"]) / 5 * 1e3, 3)}), flush=True)
