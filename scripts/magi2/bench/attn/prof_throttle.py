"""Throttle timeline of a neuron-explorer JSON export: per bin, the time spent under each throttle type and the
time lost (duration x (1 - k/n)). usage: prof_throttle.py profile.json [bin_ms=1] [t0_ms] [t1_ms]"""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
BIN = float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 else 1e6
T0 = float(sys.argv[3]) * 1e6 if len(sys.argv) > 3 else None
T1 = float(sys.argv[4]) * 1e6 if len(sys.argv) > 4 else None


def section(name, maxlen=400_000_000):
    pat = f'"{name}":['
    with open(path) as f:
        pos, carry = 0, ""
        while True:
            s = f.read(64_000_000)
            if not s:
                return None
            buf = carry + s
            i = buf.find(pat)
            if i >= 0:
                start = pos - len(carry) + i + len(pat) - 1
                break
            carry = buf[-len(pat):]
            pos += len(s)
        f.seek(start)
        txt = f.read(maxlen)
    depth = 0
    for j, ch in enumerate(txt):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return json.loads(txt[:j + 1])
    raise RuntimeError("section too long")


ham = section("ham") or []
print(f"{len(ham)} throttle records; keys of the first: {sorted(ham[0]) if ham else None}")
types = sorted({str(h.get("type")) for h in ham})
under = defaultdict(lambda: defaultdict(float))
lost = defaultdict(lambda: defaultdict(float))
lims = defaultdict(set)
tmin = min(h["timestamp"] for h in ham) if ham else 0
for h in ham:
    ts, d, f, t = h["timestamp"], h["duration"], h["k"] / h["n"], str(h.get("type"))
    if T0 is not None and not (T0 <= ts - tmin < T1):
        continue
    lims[t].add(round(f, 4))
    s, e = ts, ts + d
    while s < e:
        b = int((s - tmin) // BIN)
        e_ = min(e, tmin + (b + 1) * BIN)
        if f < 1:
            under[b][t] += e_ - s
            lost[b][t] += (e_ - s) * (1 - f)
        s = e_
print("limits per type:", {t: sorted(v) for t, v in lims.items()})
print(f"t0 = {tmin/1e6:.3f} ms. per {BIN/1e6:g} ms bin: time under throttle (ms) / time lost (ms) per type")
print("   t(ms) " + " ".join(f"{t[:18]:>22s}" for t in types))
for b in sorted(set(under) | set(lost)):
    print(f" {b*BIN/1e6:7.1f} " + " ".join(f"{under[b].get(t, 0)/1e6:10.3f}/{lost[b].get(t, 0)/1e6:9.3f}  "
                                         for t in types))
tot_u = defaultdict(float)
tot_l = defaultdict(float)
for b in under:
    for t in types:
        tot_u[t] += under[b].get(t, 0)
        tot_l[t] += lost[b].get(t, 0)
print("total under / lost (ms):", {t: (round(tot_u[t] / 1e6, 3), round(tot_l[t] / 1e6, 3)) for t in types})
