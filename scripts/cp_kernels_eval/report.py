#!/usr/bin/env python3
"""CP-kernel eval 2026-12-05: every cell's results.json + quality.json and doc_ab.json into
<work root>/report/data.json (each number with its source) and report/tables.md. Re-run it as cells
finish. doc_ab.json (the reference doc's arm A / B numbers) is read from this file's directory.

usage: report.py <work root>           the ROOT of cellx.sh / seqx.sh
       report.py --self-test

A cell without results.json is "pending". A cell whose results.json has problems is "excluded" (no
number of it is emitted), except the known collector artifact: Wan 2.2's skipped steps are derived
as n - round(loop time / full step), which can land on either side of a rounding boundary for the
two requests. That cell is used, with the reference doc's skip count, only after this script has
re-hashed both outputs and found every [teacache] stats line of timed.log identical.
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

NAMES = {"qwen_image": "Qwen-Image", "flux": "FLUX.1-dev", "hunyuan_video": "HunyuanVideo 1.0",
         "hunyuan_video_15": "HunyuanVideo 1.5", "wan21": "Wan 2.1", "wan22": "Wan 2.2",
         "ltx_2": "LTX-2"}
ONE = {"qwen_image": ("C1", "C2"), "flux": ("C2",), "hunyuan_video": ("C2",),  # one-device C arms
       "hunyuan_video_15": ("C1", "C2"), "wan21": ("C1", "C2"), "wan22": ("C1", "C2"), "ltx_2": ()}
EXTRA = ("wan22", "hunyuan_video")  # models with multi-device cells
XARMS = (("A8", None), ("B8", "E1"), ("B8", "E2"), ("C1x4", "E1"), ("C1x4", "E2"),
         ("C2x4", "E1"), ("C2x4", "E2"))
RINGMAX = {"hunyuan_video": ("C2", "C2x4"), "hunyuan_video_15": ("C2",)}  # cells of main-ringmax
KERNELS = {"gather_attention_const_max": "gather-KV", "ring_attention_const_max_fwd": "ring",
           "joint_ring_attention_const_max_fwd": "joint ring"}
ARTIFACT = "the two requests skipped different steps"
STATS = re.compile(r"\[teacache\] stats: (\{[^}]*\})")
FIELDS = ("step", "full", "e2e", "req2", "skip", "psnr", "ssim", "cos")


def ms(v): return f"{v:,.1f}"
def sec(v): return f"{v:,.2f}" if round(v, 2) < 100 else f"{v:,.1f}"
def spd(v): return f"{v:.2f}X"
def f2(v): return f"{v:.2f}"
def f3(v): return f"{v:.3f}"
def f4(v): return f"{v:.4f}"
def pct(v): return f"{v:.1f}%"
def signed(p, unit=""): return lambda v: f"{round(v, p) + 0:+.{p}f}{unit}"  # + 0: no "-0.00"


class V:
    """A number, how it prints, and the file (and key) it comes from."""
    def __init__(self, v, fmt, src):
        self.v, self.fmt, self.src = v, fmt, src

    def __str__(self):
        return self.fmt(self.v)


def calc(a, b, f, fmt, op):
    """f(a, b) of two numbers; a dash for a number against itself or a field that has none,
    "pending" / "excluded" when that is why one of them is missing."""
    if (a is b and isinstance(a, V)) or "—" in (a, b):
        return "—"
    if not (isinstance(a, V) and isinstance(b, V)):
        return a if isinstance(a, str) else b
    return V(f(a.v, b.v), fmt, f"{a.src} {op} {b.src}")


def ratio(a, b): return calc(a, b, lambda x, y: x / y, spd, "/")
def diff(a, b, p): return calc(a, b, lambda x, y: x - y, signed(p), "-")
def change(a, b): return calc(a, b, lambda x, y: (x / y - 1) * 100, signed(1, "%"), "vs")


def txt(x):
    return "".join(map(txt, x)) if isinstance(x, list) else str(x)


def count(path, needle):
    return path.read_text(errors="replace").count(needle) if path.exists() else None


def path(m, arm, mode):
    out = "out-hte" if m == "wan22" and arm in ("C1", "C2") else "out"
    tree = "main-vexp" if arm[0] == "A" else "main-ringmax" if arm in RINGMAX.get(m, ()) else "main"
    return f"{out}/{tree}/{m}-{arm}{'_E1' if mode == 'E1' else ''}"


def doc_arm(D, m, arm):
    x, src = D[m][arm], f"doc_ab.json:{m}.{arm}."
    mode = {"A": None, "B_E1": "E1", "B": "E2"}[arm]
    return {"arm": f"B {mode} (doc)" if mode else "A (doc)", "mode": mode, "cores": 4,
            "layout": "TP2xCFG2" if m == "hunyuan_video_15" else "TP4",
            "step": V(x["step"], ms, src + "step"), "e2e": V(x["e2e"], sec, src + "e2e"),
            "psnr": V(x["psnr"], f2, src + "psnr"), "ssim": V(x["ssim"], f3, src + "ssim"),
            "cos": "—", "skip": [V(x["skip"], str, src + "skip"), " / ",
                                 V(D[m]["steps"], str, f"doc_ab.json:{m}.steps")] if mode else "—"}


def artifact(d, r, ranks, want):
    """The known collector artifact, verified here: (skipped steps, note), else (None, why not)."""
    reqs = r["requests"]
    if r["problems"] != [ARTIFACT] or not all(
            q.get("skipped_steps_from", "").startswith("derived") for q in reqs):
        return None, "; ".join(r["problems"])
    files = [d / Path(p).name for p in r["outputs"]]
    md5 = {hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None for p in files}
    stats = STATS.findall((d / "timed.log").read_text(errors="replace"))
    got = [q["skipped_steps"] for q in reqs]
    raw = [q["n"] - q["loop_s"] * 1e3 / q["step_median_ms"] for q in reqs]
    for bad, why in ((None in md5 or len(md5) != 1, f"the outputs' md5 differ or are missing: {md5}"),
                     (len(set(stats)) != 1 or len(stats) != ranks * len(reqs),
                      f"{len(stats)} stats lines ({len(set(stats))} distinct), not {ranks} ranks x "
                      f"{len(reqs)} requests of one line"),
                     (want not in got or max(got) - min(got) != 1,
                      f"derived skips {got} are not the doc's {want} and a neighbour")):
        if bad:
            return None, f"{ARTIFACT}, and not the known artifact: {why}"
    return want, (f"collect.py derived {got[0]} and {got[1]} skipped steps (n - loop / full step = "
                  f"{raw[0]:.2f} and {raw[1]:.2f}: a rounding boundary). Verified here: both "
                  f"outputs md5 {md5.pop()}, all {len(stats)} [teacache] stats lines identical "
                  f"({stats[0]}). Used with {want} skipped steps, the doc's B count; its step and "
                  "e2e are request 2's and do not depend on the count.")


def cell(root, rel, D):
    d = root / rel
    m, variant = d.name.rsplit("-", 1)
    arm = variant.removesuffix("_E1")
    mode = None if arm[0] == "A" else "E1" if variant.endswith("_E1") else "E2"
    layout = ("TP8" if arm.endswith("8") else "TP4xCP4" if arm.endswith("x4")
              else "TP2xCP2" if arm[0] == "C" else "TP4")
    tag = ("host text encoder" if rel.startswith("out-hte/")
           else "ring limit raised" if "/main-ringmax/" in rel else "")
    e = {"rel": rel, "model": m, "mode": mode, "layout": layout, "status": "pending",
         "arm": f"{arm} {mode}" if mode else arm, "base": arm, "why": "no timed run yet",
         "cores": {"TP8": 8, "TP4xCP4": 16}.get(layout, 4)}
    e["arm"] += f" ({tag})" if tag else ""
    e.update(dict.fromkeys(FIELDS, "pending"))
    src = f"{rel}/results.json:"
    log, res = d / "timed.log", d / "results.json"
    try:
        r = json.loads(res.read_text())
    except (OSError, ValueError):  # absent, or being written right now
        r = None
    # a results.json older than its timed.log is a previous run's: the cell is being timed again
    if r is None or (log.exists() and log.stat().st_mtime > res.stat().st_mtime):
        if log.exists():
            e["why"] = "timed run started, results.json " + (
                "is older than timed.log" if r else "not written yet")
        return e
    e["status"], e["why"] = "ok", ""
    env = (d / "timed.env.txt").read_text(errors="replace") if (d / "timed.env.txt").exists() else ""
    if got := re.search(r" cores (\d+)-(\d+) ", env):
        e["cores"] = int(got[2]) - int(got[1]) + 1
    tree = re.search(r"^tree (\S+)", env, re.M)
    sha = Path(tree[1]) / ".src_sha" if tree else None
    e["tree"] = (re.sub(r"\b([0-9a-f]{8})[0-9a-f]{32}\b", r"\1", sha.read_text().strip())
                 if sha and sha.exists() else "unreadable")
    e["tree_source"] = str(sha)
    if got := re.search(r"^DIFFLET_QUANT_TARGETS=(.+)$", env, re.M):  # not the default mxfp8 layers
        e["quant_targets"] = got[1]
        e["arm"] += " (mxfp8 set restricted)"
    e["alloc"] = V(count(log, "Failed to allocate DEVICE"), str, f"{rel}/timed.log")
    skipped = r.get("skipped_steps")
    if r["problems"]:
        want = D.get(m, {}).get({"E1": "B_E1", "E2": "B"}.get(mode), {}).get("skip")
        skipped, note = artifact(d, r, e["cores"], want)
        if skipped is None:
            e["status"], e["why"] = "excluded", note
            e.update(dict.fromkeys(FIELDS, "excluded"))
            return e
        e["artifact"] = note
    e["step"] = V(r["effective_step_ms"], ms, src + "effective_step_ms")
    key = "full_step_ms" if "full_step_ms" in r else "step_ms"
    e["full"] = V(r[key], ms, src + key)
    e["e2e"] = V(r["warm_e2e_s"], sec, src + "warm_e2e_s")
    e["e2e_definition"] = r["warm_e2e_definition"]
    if "request_s" in r["requests"][1]:
        e["req2"] = V(r["requests"][1]["request_s"], sec, src + "requests[1].request_s")
    if "artifact" in e:  # the doc's count, marked: see the notes
        e["skip"] = [V(skipped, str, f"doc_ab.json:{m}.B.skip, the collector artifact verified on "
                       f"{rel}/timed.log and both outputs"), " / ", V(r["steps"], str, src + "steps"), " *"]
    else:
        e["skip"] = "—" if skipped is None else [V(skipped, str, src + "skipped_steps"), " / ",
                                                 V(r["steps"], str, src + "steps")]
    e["kernel"] = " + ".join(v for k, v in KERNELS.items() if r["kernels"]["traced"].get(k)) or "none"
    e["md5"] = r["md5"][1]
    e["spread"] = [V((q["step_max_ms"] / q["step_median_ms"] - 1) * 100, pct,
                     f"{src}requests[{i}].step_max_ms / step_median_ms - 1")
                   for i, q in enumerate(r["requests"]) if q.get("step_max_ms")]  # none: HunyuanVideo 1.5
    e["noisy"] = any(x.v > 3 for x in e["spread"])
    q2 = r["requests"][1]  # its slowest step above the median, in % of its loop: the least it adds
    e["spike"] = (V((q2["step_max_ms"] - q2["step_median_ms"]) / (q2["loop_s"] * 10), pct,
                    f"{src}requests[1]: (step_max_ms - step_median_ms) / loop_s")
                  if q2.get("step_max_ms") else None)
    if e["spike"] and e["spike"].v > 1:
        e["arm"] += " †"
    try:
        q = json.loads((d / "quality.json").read_text())
    except (OSError, ValueError):
        e["quality"] = "pending"
        return e
    e["quality"] = "excluded: " + "; ".join(q["problems"]) if q["problems"] else "ok"
    for k, name, fmt in (("psnr", "psnr", f2), ("ssim", "ssim", f3), ("cos", "latent_cosine", f4)):
        e[k] = "excluded" if q["problems"] else V(q[name], fmt, f"{rel}/quality.json:{name}")
    return e


def build(root):
    D = json.loads(Path(__file__).with_name("doc_ab.json").read_text())
    rels = [path(m, a, md) for m in ONE for a in ONE[m] for md in ("E1", "E2")]
    rels += [path(m, a, md) for m in EXTRA for a, md in XARMS]
    rels += sorted({str(f.parent.relative_to(root)) for o in ("out", "out-hte")
                    for f in (root / o).glob("*/*/results.json")} - set(rels))
    C = {rel: cell(root, rel, D) for rel in rels}
    run = [e for e in C.values() if e["status"] == "ok"]
    pending = [f"{e['rel']}: {e['why']}" for e in C.values() if e["status"] == "pending"]
    pending += [f"{e['rel']}: timing collected, quality.json (score.sh) not written yet" for e in run
                if e["quality"] == "pending"]
    excluded = [f"{e['rel']}: {e['why']}" for e in C.values() if e["status"] == "excluded"]
    excluded += [f"{e['rel']}: quality only, {e['quality']}" for e in run
                 if e["quality"].startswith("excluded")]
    data = {"generated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "root": str(root),
            "doc_ab.json": D, "cells": C, "pending": pending, "excluded": excluded, "tables": {}}
    lines = ["# CP kernels on trn3, 2026-12-05: tables", "",
             f"Generated {data['generated']} by report.py from {root}. Every number and its source "
             "file: data.json.", "",
             "Arms: A = bf16, attention_cte, Vector-engine exp, no TeaCache. B = mxfp8 + const-max + "
             "TeaCache. C1 = B's flags at TP2xCP2 `--cp-mode gather_kv`, C2 = `--cp-mode ring` "
             "(HunyuanVideo 1.5: no mxfp8 in any arm). E1 = `--teacache-online-delta 0.6`, E2 = "
             "`--teacache-cadence 2`. \"(doc)\" rows are the reference doc's single-device numbers "
             f"({D['_source']}); they were NOT re-run today. A ratio above 1 means the row's arm is "
             "faster. DiT step = request 2's loop time over steps 2..N / (N - 1), skipped steps "
             "counted (HunyuanVideo 1.5: all N steps), as in the doc. Warm e2e per model: the notes. "
             "A skipped-step count with * is the collector artifact of the notes. An arm with † had "
             "one step of request 2 take more than 1% of its loop above the step median: its DiT "
             "step and warm e2e are too high by at least that (the noise note).", ""]
    for name, items in (("Pending", pending), ("Excluded", excluded)):
        lines += [f"**{name} ({len(items)})**" + (":" if items else ": none"),
                  *[f"- {x}" for x in items], ""]

    def table(title, cols, rows, intro=""):
        data["tables"][title] = {"columns": cols, "rows": rows}
        lines.extend([f"## {title}", "", *([intro, ""] if intro else []),
                      "| " + " | ".join(cols) + " |", "|" + "-|" * len(cols),
                      *("| " + " | ".join(map(txt, r)) + " |" for r in rows), ""])

    def one(m):  # the one-device rows: doc A, B E1, B E2, then the C cells
        return [doc_arm(D, m, a) for a in ("A", "B_E1", "B")] + [
            C[path(m, a, md)] for a in ONE[m] for md in ("E1", "E2")]

    perf, qual = [], []
    for m in ONE:
        A, B1, B2, *cs = rows = one(m)
        for e in rows:
            B = {"E1": B1, "E2": B2}[e["mode"]] if "rel" in e else e
            # FLUX below TP4 decodes after the requests: request 2 alone (B's definition), then with it
            two = m == "flux" and "rel" in e and isinstance(e["e2e"], V)
            ends = [e["req2"], e["e2e"]] if two else [e["e2e"]]
            def both(f): return [x for end in ends for x in (" / ", f(end))][1:]
            perf.append([NAMES[m], e["arm"], e["layout"], e["step"], ratio(A["step"], e["step"]),
                         ratio(B["step"], e["step"]), both(lambda x: x), both(lambda x: ratio(A["e2e"], x)),
                         both(lambda x: ratio(B["e2e"], x)), e["skip"]])
            qual.append([NAMES[m], e["arm"], e["psnr"], diff(e["psnr"], A["psnr"], 2),
                         diff(e["psnr"], B["psnr"], 2), e["ssim"], diff(e["ssim"], A["ssim"], 3),
                         diff(e["ssim"], B["ssim"], 3), e["cos"]])
    table("1. One device (4 cores): performance",
          ["model", "arm", "layout", "DiT step (ms/step)", "A / arm", "B / arm", "warm e2e (s)",
           "A / arm", "B / arm", "TeaCache skipped steps"], perf,
          "B / arm uses the doc's B of the same TeaCache mode. FLUX C2 cells give warm e2e two ways, "
          "\"request 2 only / request 2 + the separate decode and save\": at TP4 (A, B) FLUX decodes "
          "inside the request, at TP2xCP2 in a stage after it, so the second number is the "
          "like-for-like one (the first has no decode in it). The doc rows were measured on "
          "2026-11-18 / 11-22 on another commit, and the doc gives its own full step as repeating "
          "within 2.1% between those days: a B / arm within a few % of 1.00X is not a measured "
          "difference.")
    table("2. One device: quality vs CPU fp32",
          ["model", "arm", "PSNR (dB)", "vs A", "vs B", "SSIM", "vs A", "vs B", "latent cosine"], qual,
          "vs B: the doc's B of the same TeaCache mode. Single prompt, single seed; the doc reports "
          "about 2 dB run-to-run scatter for the Wan 2.2 and HunyuanVideo videos.")

    rows = []
    for m in EXTRA:
        A8 = C[path(m, "A8", None)]
        B8 = {md: C[path(m, "B8", md)] for md in ("E1", "E2")}
        for e in [*one(m), *(C[path(m, a, md)] for a, md in XARMS)]:
            B = B8.get(e["mode"], e)
            eff = "—"
            if e.get("base", "")[:1] == "C":  # calc: "pending" when the cell or its B8 is
                eff = calc(B["step"], e["step"], lambda b, s: b * 8 / (s * e["cores"]), spd,
                           f"x 8 / {e['cores']} /")
            rows.append([NAMES[m], e["arm"], e["layout"], e["cores"], e["step"],
                         ratio(A8["step"], e["step"]), ratio(B["step"], e["step"]), e["e2e"],
                         ratio(A8["e2e"], e["e2e"]), ratio(B["e2e"], e["e2e"]), e["skip"], e["psnr"],
                         e["ssim"], e["cos"], eff])
    table("3. Extra cells on 2 and 4 devices: models whose TP2xCP2 did not fit one device as-is",
          ["model", "arm", "layout", "cores", "DiT step (ms/step)", "A8 / arm", "B8 / arm",
           "warm e2e (s)", "A8 / arm", "B8 / arm", "TeaCache skipped steps", "PSNR (dB)", "SSIM",
           "latent cosine", "per-core efficiency"], rows,
          "A8 / B8 = arms A / B at TP8 on 2 devices, run today; B8 / arm uses the B8 of the same "
          "TeaCache mode. The rows differ in cores (column): A8 / arm and B8 / arm of a 16-core arm "
          "compare it with half its hardware, of a 4-core row with twice. Wan 2.2 B8 (\"mxfp8 set "
          "restricted\"): mxfp8 without ffn.net.2 (it cannot be quantized at tp8), so it has fewer "
          "quantized layers than Wan 2.2's C arms and the doc's B. "
          "Per-core efficiency (C rows) = (B8 step x 8) / (arm step x cores): 1.00X = the arm uses "
          "its cores as well as B8. The 4-core rows are context: the doc's A and B, and the "
          "TP2xCP2 cells that exist.")

    table("4. Full step (no skipped step) per cell",
          ["model", "arm", "cell", "layout", "cores", "kernel traced", "full step (ms)"],
          [[NAMES[e["model"]], e["arm"], e["rel"], e["layout"], e["cores"],
            e.get("kernel", e["status"]), e["full"]] for e in C.values()],
          "The median step of a request, which is a full step while fewer than half are skipped "
          "(A8: no TeaCache, its step). Kernel = the CP const-max kernel in the cell's compile cache.")
    rows = []
    for m in ONE:
        for a1, a2 in (("C1", "C2"), ("C1x4", "C2x4")):
            for md in ("E1", "E2"):
                c1, c2 = C.get(path(m, a1, md)), C.get(path(m, a2, md))
                if c1 and c2:
                    rows.append([NAMES[m], c1["layout"], c1["arm"], c1.get("kernel", c1["status"]),
                                 c1["full"], c2["arm"], c2.get("kernel", c2["status"]), c2["full"],
                                 ratio(c2["full"], c1["full"])])
    table("4b. C1 vs C2 full step",
          ["model", "layout", "C1 arm", "C1 kernel", "C1 full step (ms)", "C2 arm", "C2 kernel",
           "C2 full step (ms)", "C2 / C1"], rows,
          "C2 / C1 above 1: gather-KV is the faster kernel. The E1 and E2 runs of a cell are two "
          "timings of the same full step.")

    rows = []
    picks = [(m, "one device", one(m)[0], one(m)[1:]) for m in ONE]
    picks += [(m, "multi-device", C[path(m, "A8", None)], [C[path(m, a, md)] for a, md in XARMS])
              for m in EXTRA]
    for m, scope, base, cands in picks:
        for k, label in (("step", "DiT step (ms/step)"), ("e2e", "warm e2e (s)")):
            ok = [e for e in cands if isinstance(e[k], V)]
            out = ", ".join(e["arm"] for e in cands if e not in ok) or "—"
            if not ok:
                rows.append([NAMES[m], scope, label, "pending", "—", "—", "—", "—", "—", "—", out])
                continue
            b = min(ok, key=lambda e: e[k].v)
            rows.append([NAMES[m], scope, label, b["arm"], b["layout"],
                         b["cores"], b[k], ratio(base[k], b[k]), b["psnr"], b["ssim"], out])
    table("5. Best per model",
          ["model", "scope", "fastest by", "arm", "layout", "cores", "value", "A (A8) / arm",
           "PSNR (dB)", "SSIM", "not compared (pending / excluded)"], rows,
          "One device: the fastest of doc B E2, doc B E1 and today's C cells. Multi-device: the "
          "fastest of the cells of table 3 run today, whatever their cores (column), against A8, "
          "which has 8: a 16-core arm's A8 / arm is at twice the hardware. FLUX C2 competes with "
          "request 2 + decode and save. A one-device C arm that wins by a few % wins against a doc "
          "row that was not re-run (table 1's intro).")

    lines += ["## 6. Notes", ""]
    notes = [f"Pending: {'; '.join(pending) or 'none'}.", f"Excluded: {'; '.join(excluded) or 'none'}."]
    notes += [f"Collector artifact, {e['rel']}: {e['artifact']}" for e in run if "artifact" in e]
    smoke = root / "out/main/wan22-C1/smoke.log"
    step = re.search(r"step median ([\d.]+) ms", smoke.read_text(errors="replace")) if smoke.exists() else None
    fails = {k: count(root / k / "smoke.log", "Failed to allocate DEVICE") for k in (
        "out/main/wan22-C1", "out/main/hunyuan_video-C1", "out-hte/main/hunyuan_video-C1")}
    data["did_not_fit"] = {"Failed to allocate DEVICE lines in smoke.log": fails,
                           "out/main/wan22-C1/smoke.log step median ms": step and float(step[1])}
    notes += [
        f"Did not fit: Wan 2.2 C1 and C2 at TP2xCP2 as-is. C1's 10-step smoke logged "
        f"{fails['out/main/wan22-C1']} device allocation failures at "
        f"{ms(float(step[1])) if step else 'n/a'} ms per step (out/main/wan22-C1/smoke.log); C2 was not "
        "run as-is. Both run with --host-text-encoder: the out-hte cells, \"host text encoder\".",
        f"Did not fit: HunyuanVideo 1.0 C1 at TP2xCP2. Its 10 smoke steps ran with allocation retries "
        f"({fails['out/main/hunyuan_video-C1']} failures in out/main, "
        f"{fails['out-hte/main/hunyuan_video-C1']} with --host-text-encoder in out-hte), then the "
        "in-process VAE decode could not allocate; stopped twice, no timed run, no number.",
        "No cell: FLUX has no C1 (its gather_kv path does not use the gather-KV kernel); LTX-2 has no CP cell (no ring mode, and its gather_kv path does not use the kernel either); "
        "MiniMax-H3 is excluded. out/main-vexp/wan22-A is a 10-step smoke check only.",
        "HunyuanVideo 1.0 C2, C2x4 and HunyuanVideo 1.5 C2 ran from main-ringmax (main + "
        "_RING_KERNEL_MAX_SEQ 16384 -> 33792), the A8 cells from main-vexp (main + Vector-engine exp "
        "default), everything else from main."]
    defs = {}
    for e in run:
        defs.setdefault(NAMES[e["model"]], set()).add(e["e2e_definition"])
    notes.append("Warm e2e, as collect.py (a port of the reference eval's collector) took it for "
                 "today's cells: " + "; ".join(f"{m}: {' | '.join(sorted(d))}" for m, d in defs.items())
                 + ". The doc's rows use the same per model, except FLUX at TP4 (request 2, it "
                 "decodes inside: table 1's intro); the doc's LTX-2 e2e excludes the host VAE decode.")
    spiked = [f"{e['rel']} ({e['spike']} of request 2's loop)" for e in run if "†" in e["arm"]]
    notes.append(f"† cells: {', '.join(spiked) or 'none'}.")
    noisy = [f"{e['rel']} ({txt(e['spread'][0])} / {txt(e['spread'][1])})" for e in run if e["noisy"]]
    notes.append("Noise flag, step max more than 3% above the step median (request 1 / request 2): "
                 f"{', '.join(noisy) or 'none'}. The DiT step and warm e2e are request 2's, so a spike "
                 "there is in them; the full step is a median and is not moved. HunyuanVideo 1.5's "
                 "log has no step max.")
    lines += [f"- {n}" for n in notes] + [""]
    data["notes"] = notes

    rows = []
    for f in sorted((root / "out-first").glob("*/*/results.json")):
        old = cell(root, str(f.parent.relative_to(root)), D)
        rel = old["rel"].replace("out-first/", "out/", 1)
        new = C.get(rel) or cell(root, rel, D)
        rows.append([old["rel"].split("/", 1)[1], *[x for k in ("step", "full", "e2e") for x in (
            old[k], new[k], change(new[k], old[k]))],
            "yes" if old.get("md5") and old.get("md5") == new.get("md5") else "no"])
    table("6a. Repeatability of the image cells: first timing (out-first) vs re-time (out)",
          ["cell", "DiT step first", "re-time", "change", "full step first", "re-time", "change",
           "warm e2e first (s)", "re-time", "change", "same output (md5)"], rows,
          "The tables above use the re-time. Steps in ms.")
    table("6b. Cells run today: tree, allocation failures, step spread",
          ["cell", "tree (.src_sha)", "\"Failed to allocate DEVICE\" in timed.log",
           "step max / median - 1, request 1", "request 2", "above 3%"],
          [[e["rel"], e["tree"], e["alloc"], *(e["spread"] or ["n/a", "n/a"]),
            "yes" if e["noisy"] else "no" if e["spread"] else "n/a"] for e in run],
          "Tree: the .src_sha of the source tree named on the \"tree\" line of the cell's timed.env.txt.")
    return data, "\n".join(lines)


def self_test():
    import tempfile
    assert (ms(98.8), ms(18488.0), ms(1000)) == ("98.8", "18,488.0", "1,000.0")
    assert (sec(9.6), sec(99.994), sec(99.996), sec(333.14), sec(1003.4)) == (
        "9.60", "99.99", "100.0", "333.1", "1,003.4")
    assert (spd(2.156), f2(36.4), f3(0.99), f4(0.99806)) == ("2.16X", "36.40", "0.990", "0.9981")
    assert (signed(2)(0.07), signed(2)(-0.514), signed(3)(-0.0004), signed(1, "%")(4.38)) == (
        "+0.07", "-0.51", "+0.000", "+4.4%")
    # by hand, the doc's Wan 2.1 row: A 10,107.5 ms / E2 4,688.4 ms = 2.1558... -> 2.16X
    a, b = V(10107.5, ms, "a"), V(4688.4, ms, "b")
    r = ratio(a, b)
    assert str(r) == "2.16X" and abs(r.v - 2.15585) < 1e-5 and r.src == "a / b", (str(r), r.v)
    assert ratio(a, a) == "—" and ratio(a, "—") == "—" and str(diff(b, a, 1)) == "-5419.1"
    assert ratio(a, "pending") == "pending" and ratio("excluded", b) == "excluded"
    # per-core efficiency by hand: 10,107.5 x 8 / (4,688.4 x 16) = 1.0779... -> 1.08X
    assert str(calc(a, b, lambda x, y: x * 8 / (y * 16), spd, "x 8 / 16 /")) == "1.08X"
    assert txt([a, " / ", b]) == "10,107.5 / 4,688.4"
    assert path("wan22", "C1", "E1") == "out-hte/main/wan22-C1_E1"
    assert path("hunyuan_video", "C2x4", "E2") == "out/main-ringmax/hunyuan_video-C2x4"
    assert path("wan22", "A8", None) == "out/main-vexp/wan22-A8"
    with tempfile.TemporaryDirectory() as tmp:  # the artifact gate
        d = Path(tmp)
        for i in (1, 2):
            (d / f"warm_{i}.mp4").write_bytes(b"same")
        stat = "[teacache] stats: {'full_steps': 17, 'skipped_steps': 10}\n"
        (d / "timed.log").write_text(stat * 8)
        req = {"n": 39, "skipped_steps_from": "derived: n - round(loop time / full step)"}
        r = {"problems": [ARTIFACT], "outputs": ["/x/warm_1.mp4", "/x/warm_2.mp4"], "requests": [
            {**req, "loop_s": 58.04, "step_median_ms": 2278.4, "skipped_steps": 14},
            {**req, "loop_s": 57.78, "step_median_ms": 2261.3, "skipped_steps": 13}]}
        assert artifact(d, r, 4, 14)[0] == 14
        assert artifact(d, r, 4, 20)[0] is None and artifact(d, r, 16, 14)[0] is None
        assert artifact(d, {**r, "problems": [ARTIFACT, "other"]}, 4, 14) == (None, ARTIFACT + "; other")
        (d / "timed.log").write_text(stat * 7 + stat.replace("10", "11"))
        assert "stats lines" in artifact(d, r, 4, 14)[1]
        (d / "timed.log").write_text(stat * 8)
        (d / "warm_2.mp4").write_bytes(b"other")
        assert "md5" in artifact(d, r, 4, 14)[1]
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(self_test())
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    ROOT = Path(sys.argv[1]).resolve()
    DATA, MD = build(ROOT)
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report/data.json").write_text(json.dumps(
        DATA, indent=1, default=lambda o: {"value": o.v, "text": str(o), "source": o.src}) + "\n")
    (ROOT / "report/tables.md").write_text(MD + "\n")
    print(f"{ROOT}/report/tables.md: {len(DATA['pending'])} pending, {len(DATA['excluded'])} excluded")
