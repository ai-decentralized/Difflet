#!/usr/bin/env python3
"""CP-kernel eval 2026-12-05: one cell's timed run into <W>/results.json, by the 11-18 / 11-22
definitions (a port of origin/exp/arm-e-mxfp8-constmax-teacache:scripts/arm_e/collect.py; the log
formats are main 4b9ba92d's, unchanged from that branch).

usage: collect.py <W> <model> [<compile cache dir>]   exits 1 when the cell has problems
       collect.py --self-test                         the parsing, on synthetic text
  model: qwen_image flux wan21 wan22 hunyuan_video hunyuan_video_15

Reads <W>/timed.log (one `difflet generate --requests` process, two identical requests, piped
through stamp.py; request 2 is the warm one), <W>/requests.jsonl (the two outputs; without it
<W>/warm_{1,2}.png|mp4), <W>/timed.env.txt (cellx.sh: the command is in it) or <W>/timed.cmd.txt, and
<W>/step_times.jsonl (Qwen-Image without TeaCache).
  step_ms            (no TeaCache) the mean of the two requests' step medians as the log prints
                     them; Qwen-Image: the median over both requests' steps 2-50 in
                     step_times.jsonl
  full_step_ms       (TeaCache) the same mean: the median is a full step's time while fewer
                     than half the steps are skipped
  effective_step_ms  request 2's (request - first-step segment - after the last step) / n, the
                     n steps the median is over (steps 2..N); HunyuanVideo 1.5: denoise / N,
                     all its steps
  skipped_steps      (TeaCache) from the ranks' ``[teacache] stats`` lines; Wan 2.2, whose
                     stats cover the low-noise expert only: n - round(loop time / full step)
  warm_e2e_s         Qwen-Image, Wan: request 2 + the parent's decode and save of it (the
                     timestamps of the two "saved" lines); FLUX, HunyuanVideo: request 2 (it
                     decodes inside); HunyuanVideo 1.5: request 2's encode + denoise + decode.
                     FLUX below TP4 (cell C2) decodes in a vae stage after the requests, which
                     the 11-18 TP4 runs did not: the decode and save is added there as for
                     Qwen-Image, and warm_e2e_definition says which was used.
  md5                of the two outputs
  problems           what makes the cell invalid: outputs or skipped steps that differ between
                     the requests, stats lines that differ or are not WORLD per request, half
                     the steps or more skipped, a --cp-mode whose const-max kernel the cache
                     never traced (the engine falls back to another attention path silently)
  kernels            the NKI kernels in the cell's compile cache (*/nki_trace/**/entry.json):
                     function, input shapes, entry count; "traced" counts the three CP const-max
                     kernels. The cache is the argument, else the --cache-dir /
                     DIFFLET_COMPILE_CACHE= the cmd, env or log text names.
TeaCache is on when the env or cmd file has a --teacache flag or the log has stats lines.
"""
import collections
import hashlib
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

MODELS = ("qwen_image", "flux", "wan21", "wan22", "hunyuan_video", "hunyuan_video_15")
PARENT_DECODE = ("qwen_image", "wan21", "wan22")  # the driver decodes after the generate stage
WORLD = 4  # ranks printing a stats line per request: TP2 x CP2 (and TP4, TP2 x CFG2)
CP_KERNELS = ("gather_attention_const_max", "ring_attention_const_max_fwd",
              "joint_ring_attention_const_max_fwd")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d) ")
REQ = re.compile(r"request: ([\d.]+) s; to the first step's end ([\d.]+) s .*?step median "
                 r"([\d.]+) ms \(n=(\d+), max ([\d.]+)\); after the last step ([\d.]+) s")
SAVED = re.compile(r"(?:image|video) saved to (\S+)")
STATS = re.compile(r"\[teacache\] stats: (\{[^}]*\})")
CACHE = re.compile(r"(?:--cache-dir |DIFFLET_COMPILE_CACHE=)(\S+)")


def md5(path: Path) -> str | None:
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None


def requests_of(model: str, log: str) -> list[dict]:
    """Each request's timing as its lane printed it, with the denoise loop the effective step
    is taken over: loop_s for n steps."""
    if model == "hunyuan_video_15":  # the driver's lines: the median and the loop hold every step
        found: dict[int, dict] = {}
        for m in re.finditer(r"\[hv15\] encode request (\d+): ([\d.]+) s", log):
            found.setdefault(int(m[1]), {})["encode_s"] = float(m[2])
        for m in re.finditer(r"\[hv15\] request (\d+): denoise ([\d.]+) s, (\d+) steps, "
                             r"median (\d+) ms", log):
            found.setdefault(int(m[1]), {}).update(
                denoise_s=float(m[2]), steps=int(m[3]), step_median_ms=float(m[4]),
                n=int(m[3]), loop_s=float(m[2]))
        for m in re.finditer(r"\[hv15\] request (\d+): decode ([\d.]+) s", log):
            found.setdefault(int(m[1]), {})["decode_s"] = float(m[2])
        reqs = [found[k] for k in sorted(found) if len(found[k]) == 7]
    else:  # the median is over steps 2..N: the loop is the request without both ends
        keys = ("request_s", "first_step_end_s", "step_median_ms", "n", "step_max_ms",
                "after_last_step_s")
        reqs = [dict(zip(keys, map(float, m.groups()))) for m in REQ.finditer(log)]
        for r in reqs:
            r["n"] = int(r["n"])
            r["steps"] = r["n"] + 1
            r["loop_s"] = round(r["request_s"] - r["first_step_end_s"] - r["after_last_step_s"], 2)
    for r in reqs:
        r["effective_step_ms"] = round(r["loop_s"] * 1e3 / r["n"], 1)
    return reqs


def teacache(model: str, log: str, reqs: list[dict]) -> list[str]:
    """Sets each request's skipped steps from the ranks' stats lines (log order: WORLD lines per
    request) and returns what makes the cell invalid."""
    stats = STATS.findall(log)
    problems = []
    if len(stats) != WORLD * len(reqs):
        problems.append(f"{len(stats)} [teacache] stats lines, not {WORLD} ranks x "
                        f"{len(reqs)} requests")
    # The skip decisions must agree; a float like last_delta_estimate may differ in its last digit.
    counts = {re.sub(r"'last_delta_estimate': [^,}]*", "", s) for s in stats}
    if len(counts) > 1:
        problems.append(f"[teacache] stats differ across ranks or requests: {sorted(set(stats))}")
    for i, r in enumerate(reqs):
        mine = stats[i * WORLD:(i + 1) * WORLD]
        r["stats"] = sorted(set(mine))
        if model == "wan22":  # its stats restart at the expert switch: the low-noise stage only
            r["skipped_steps"] = r["n"] - round(r["loop_s"] * 1e3 / r["step_median_ms"])
            r["skipped_steps_from"] = "derived: n - round(loop time / full step)"
        elif mine:
            r["skipped_steps"] = int(re.search(r"'skipped_steps': (\d+)", mine[0])[1])
        if r.get("skipped_steps", 0) * 2 >= r["n"]:
            problems.append(f"request {i + 1}: {r['skipped_steps']} of {r['n']} steps skipped: "
                            "the step median is not a full step")
    return problems


def qwen_pooled_step_ms(path: Path) -> float | None:
    """11-18's Qwen-Image step: the median over both requests' steps 2-50 in step_times.jsonl.
    Every rank appends each step (per step: the median over the ranks); a request starts where
    the step index drops."""
    runs: list[dict] = []
    prev = None
    for r in map(json.loads, filter(str.strip, path.read_text().splitlines())):
        if prev is None or r["step"] < prev:
            runs.append({})
        runs[-1].setdefault(r["step"], []).append(r["step_s"])
        prev = r["step"]
    steps = [[statistics.median(run[k]) for k in sorted(run)] for run in runs if len(run) == 50]
    return statistics.median(s * 1e3 for run in steps for s in run[1:]) if len(steps) == 2 else None


def parent_decode_save_s(log: str, outputs: list[Path]) -> float | None:
    """The stamp.py time between the two outputs' "saved" lines: the parent decodes and saves
    request 1, then request 2, after the workers. None without both stamps after the last request
    line (a stage that decodes inside the request saves output 1 before request 2 ends)."""
    def stamp(line):
        m = STAMP.match(line)
        return datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S.%f").timestamp() if m else None

    lines = log.splitlines()
    names = [p.name for p in outputs]
    saved = {names.index(Path(m[1]).name): stamp(x) for x in lines
             if (m := SAVED.search(x)) and Path(m[1]).name in names}
    last = ([stamp(x) for x in lines if REQ.search(x)] or [None])[-1]
    if None in (saved.get(0), saved.get(1), last) or min(saved.values()) <= last:
        return None
    return round(saved[1] - saved[0], 2)


def kernels(cache: Path | None) -> dict:
    count: collections.Counter = collections.Counter()
    for p in (cache.glob("*/nki_trace/**/entry.json") if cache else ()):
        e = json.loads(p.read_text())
        count[e["function_name"].rsplit(".", 1)[-1],
              json.dumps([s["shape"] for s in e["input_specs"]])] += 1
    return {"cache": str(cache) if cache else None, "entries": sum(count.values()),
            "traced": {k: sum(n for (f, _), n in count.items() if f == k) for k in CP_KERNELS},
            "functions": [{"function": f, "input_shapes": json.loads(s), "entries": n}
                          for (f, s), n in sorted(count.items())]}


def cell(model: str, d: Path, cache: Path | None = None) -> dict:
    def text(name):
        return (d / name).read_text(errors="replace") if (d / name).exists() else ""

    log, cmd, env = text("timed.log"), text("timed.cmd.txt"), text("timed.env.txt")
    reqs = requests_of(model, log)
    ext = "png" if model in ("qwen_image", "flux") else "mp4"
    outputs = [Path(json.loads(x)["output"]) for x in text("requests.jsonl").splitlines() if x.strip()]
    outputs = outputs if len(outputs) == 2 else [d / f"warm_{i}.{ext}" for i in (1, 2)]
    tc = "--teacache" in cmd + env or bool(STATS.search(log))
    named = CACHE.search(cmd + env + log)
    cache = cache or (Path(named[1]) if named else None)
    out = {"model": model, "dir": str(d), "env": env.splitlines()[:4] or None, "teacache": tc,
           "requests": reqs, "outputs": [str(p) for p in outputs],
           "md5": [md5(p) for p in outputs], "problems": [], "kernels": kernels(cache)}
    problems = out["problems"]
    # main's attention.py: gather_kv runs its kernel only with const-max, ring whenever eligible
    # (d = 128, rows per rank <= _RING_KERNEL_MAX_SEQ); otherwise another path runs, unannounced.
    mode = re.search(r"--cp-mode (gather_kv|ring)", cmd + env)
    if mode and (mode[1] == "ring" or "--attention const-max" in cmd + env):
        want = CP_KERNELS[:1] if mode[1] == "gather_kv" else CP_KERNELS[1:]
        if not any(out["kernels"]["traced"][k] for k in want):
            problems.append(f"--cp-mode {mode[1]}: no {' / '.join(want)} among the "
                            f"{out['kernels']['entries']} NKI traces of {cache}: the cell ran "
                            "another attention path, or this is not its cache")
    if len(reqs) != 2:
        problems.append(f"{len(reqs)} complete requests in timed.log, not 2")
        return out
    if out["md5"][0] is None or out["md5"][0] != out["md5"][1]:
        problems.append(f"the two requests' outputs differ or are missing: md5 {out['md5']}")
    step = statistics.mean(r["step_median_ms"] for r in reqs)
    if tc:
        problems += teacache(model, log, reqs)
        if reqs[0].get("skipped_steps") != reqs[1].get("skipped_steps"):
            problems.append("the two requests skipped different steps")
        out["skipped_steps"], out["steps"] = reqs[1].get("skipped_steps"), reqs[1]["steps"]
    elif model == "qwen_image" and (d / "step_times.jsonl").exists():
        step = qwen_pooled_step_ms(d / "step_times.jsonl") or step
    out["full_step_ms" if tc else "step_ms"] = round(step, 2)
    out["effective_step_ms"] = reqs[1]["effective_step_ms"]
    last = reqs[1]
    if model == "hunyuan_video_15":
        out["warm_e2e_s"] = round(last["encode_s"] + last["denoise_s"] + last["decode_s"], 1)
        out["warm_e2e_definition"] = "request 2's encode + denoise + decode"
    else:
        post = out["parent_decode_save_s"] = parent_decode_save_s(log, outputs)
        if post is not None:
            out["warm_e2e_s"] = round(last["request_s"] + post, 2)
            out["warm_e2e_definition"] = "request 2 + the parent's decode and save"
        elif model in PARENT_DECODE:
            problems.append("no timestamped 'saved' lines after the requests: no warm e2e")
        else:
            out["warm_e2e_s"] = last["request_s"]
            out["warm_e2e_definition"] = "request 2 (it decodes inside)"
    return out


def self_test() -> None:
    import tempfile

    stat = ("[teacache] stats: {'full_steps': 30, 'skipped_steps': 20, 'probe_calls': 0, "
            "'last_delta_estimate': 0.01, 'cache_initialized': True}")
    req = ("2026-11-22 10:00:00.0 [flux] request: 6.80 s; to the first step's end 0.50 s (prompt "
           "encode + step 1); step median 200.0 ms (n=49, max 210.0); after the last step 0.30 s")
    log = "\n".join([*[stat] * 4, req, *[stat] * 4, req])
    reqs = requests_of("flux", log)
    assert [(r["n"], r["steps"], r["loop_s"], r["effective_step_ms"]) for r in reqs] == [
        (49, 50, 6.0, 122.4)] * 2, reqs
    assert teacache("flux", log, reqs) == [] and [r["skipped_steps"] for r in reqs] == [20, 20]

    def problems(text, model="flux"):
        return " | ".join(teacache(model, text, requests_of(model, text)))

    skipped = "'skipped_steps': 20"
    assert "differ across ranks" in problems(log.replace(skipped, "'skipped_steps': 19", 1))
    assert "7 [teacache] stats lines" in problems(log.replace(stat + "\n", "", 1))
    assert "0 [teacache] stats lines" in problems(req + "\n" + req)
    assert "not a full step" in problems(log.replace(skipped, "'skipped_steps': 25"))
    # two ranks' lines run together on one log line (seen in real torchrun logs): still 4 + 4
    assert problems(log.replace(stat + "\n" + stat, stat + stat)) == ""
    # Wan 2.2: 39 steps in 250 s at 10 s a full step = 25 full, 14 skipped, whatever the stats say
    wan = "\n".join([*[stat.replace("30", "17").replace("20", "10")] * 4,
                     "[wan] request: 261.00 s; to the first step's end 11.00 s (prompt encode + "
                     "step 1); step median 10000.0 ms (n=39, max 10100.0); after the last step "
                     "0.00 s"] * 2)
    reqs = requests_of("wan22", wan)
    assert teacache("wan22", wan, reqs) == [] and [r["skipped_steps"] for r in reqs] == [14, 14]
    hv15 = "\n".join(f"[hv15] encode request {i}: 10.0 s (prompt + negative)\n"
                     f"[hv15] request {i}: denoise {d} s, 50 steps, median 9900 ms (first 9 ms)\n"
                     f"[hv15] request {i}: decode 60.0 s; [difflet] video saved to /x/warm_1.mp4"
                     for i, d in ((0, "600.0"), (1, "330.0")))
    reqs = requests_of("hunyuan_video_15", hv15 + "\n[hv15] encode request 2: 1.0 s")
    assert [(r["n"], r["effective_step_ms"], r["decode_s"]) for r in reqs] == [
        (50, 12000.0, 60.0), (50, 6600.0, 60.0)], reqs
    outs = [Path("/x/warm_1.png"), Path("/x/warm_2.png")]
    stamped = "\n".join([req, "2026-11-22 10:00:20.5 [vae] image saved to /x/warm_1.png",
                         "2026-11-22 10:00:21.1 [vae] image saved to /x/warm_2.png"])
    assert parent_decode_save_s(stamped, outs) == 0.6 and parent_decode_save_s(req, outs) is None
    # decode inside the request: output 1 is saved before request 2's line, so nothing is added
    inside = "\n".join([req, "2026-11-22 10:00:00.3 [difflet] image saved to /x/warm_1.png",
                        req.replace("10:00:00.0", "10:00:07.1"),
                        "2026-11-22 10:00:07.4 [difflet] image saved to /x/warm_2.png"])
    assert parent_decode_save_s(inside, outs) is None

    with tempfile.TemporaryDirectory() as tmp:  # a whole cell: FLUX C2 (vae stage), then TP4
        w, cache = Path(tmp) / "w", Path(tmp) / "cache"
        w.mkdir()
        for i in (1, 2):
            (w / f"warm_{i}.png").write_bytes(b"same")
        (w / "timed.env.txt").write_text(f"command: generate --cache-dir {cache} --teacache-cadence 2\n")
        tail = stamped.split("\n", 1)[1].replace("/x/", f"{w}/")
        (w / "timed.log").write_text("\n".join([*[stat] * 4, req, *[stat] * 4, req, tail]))
        entry = {"function_name": "a.b.ring_attention_const_max_fwd",
                 "input_specs": [{"shape": [1, 8, 2, 128]}]}
        for h in ("aa", "bb"):
            (cache / "neuron/nki_trace/v/x" / h).mkdir(parents=True)
            (cache / "neuron/nki_trace/v/x" / h / "entry.json").write_text(json.dumps(entry))
        got = cell("flux", w)
        assert got["problems"] == [] and got["teacache"] and got["skipped_steps"] == 20, got
        assert (got["full_step_ms"], got["effective_step_ms"], got["warm_e2e_s"]) == (
            200.0, 122.4, 7.4), got
        k = got["kernels"]
        assert k["traced"]["ring_attention_const_max_fwd"] == 2 and k["functions"] == [
            {"function": "ring_attention_const_max_fwd", "input_shapes": [[1, 8, 2, 128]],
             "entries": 2}] and k["traced"]["gather_attention_const_max"] == 0, k
        (w / "timed.log").write_text("\n".join([*[stat] * 4, *[stat] * 4, inside.replace("/x/", f"{w}/")]))
        got = cell("flux", w)
        assert got["problems"] == [] and got["warm_e2e_s"] == 6.8, got
        assert "no warm e2e" in " ".join(cell("qwen_image", w)["problems"])
        # the CP kernel gate: the cache above holds ring_attention_const_max_fwd only
        env = (w / "timed.env.txt").read_text().rstrip()
        (w / "timed.env.txt").write_text(env + " --attention const-max --cp-mode ring\n")
        assert cell("flux", w)["problems"] == []
        (w / "timed.env.txt").write_text(env + " --attention const-max --cp-mode gather_kv\n")
        assert "no gather_attention_const_max among the 2 NKI" in " ".join(cell("flux", w)["problems"])
        (w / "timed.env.txt").write_text(env + " --cp-mode gather_kv\n")  # no const-max: no kernel
        assert cell("flux", w)["problems"] == []
        (w / "timed.env.txt").write_text(env + "\n")
        (w / "warm_2.png").write_bytes(b"other")
        assert "outputs differ" in " ".join(cell("flux", w)["problems"])
    print("self-test ok")


def main(argv: list[str]) -> int:
    d = Path(argv[0])
    if not (d / "timed.log").exists():
        print(f"no {d}/timed.log", file=sys.stderr)
        return 1
    res = cell(argv[1], d, Path(argv[2]) if len(argv) > 2 else None)
    (d / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k not in ("dir", "env", "requests", "kernels")})
    print("kernels", res["kernels"]["cache"], res["kernels"]["traced"])
    return 1 if res["problems"] else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    if len(sys.argv) not in (3, 4) or sys.argv[2] not in MODELS:
        sys.exit(f"usage: collect.py <W> <{'|'.join(MODELS)}> [<compile cache dir>] | --self-test")
    sys.exit(main(sys.argv[1:]))
