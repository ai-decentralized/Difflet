"""Digest a neuron-explorer JSON export without loading all of it: cc ops, per-engine activity per time bin,
throttle (ham) windows. usage: prof_digest.py profile.json [bin_us]"""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
BIN = float(sys.argv[2]) * 1000 if len(sys.argv) > 2 else 1_000_000.0  # ns


def section(name, maxlen=200_000_000):
    """Return the parsed list of a top-level '"name":[...]' section (searched by streaming)."""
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
    for j, ch in enumerate(txt):  # find matching bracket
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return json.loads(txt[:j + 1])
    raise RuntimeError("section too long")


cc = section("cc_ops")
print("cc_ops:")
for o in cc:
    print(f"  {o.get('operation'):12s} start {o['timestamp']/1e6:8.3f} ms dur {o['duration']/1e6:7.3f} ms "
          f"out {o.get('output_size', 0)/1e6:8.1f} MB sg {o.get('subgraph')}")
ham = section("ham")
if ham:
    print("throttle windows (k/n < 1):")
    tot = 0
    for h in ham:
        if h["k"] < h["n"]:
            tot += h["duration"]
    lim = [(h["timestamp"], h["duration"], h["k"] / h["n"], h.get("type")) for h in ham]
    print(f"  total throttled time {tot/1e6:.3f} ms over {len(ham)} records")
    by = defaultdict(float)
    for ts, d, f, t in lim:
        by[int(ts // BIN)] += d * (1 - f)
    print("  lost time per bin (ms):", {k * BIN / 1e6: round(v / 1e6, 3) for k, v in sorted(by.items()) if v > 0})
act = section("active_time")
busy = defaultdict(lambda: defaultdict(float))
for a in act:
    if a.get("subgraph") != "sg00":
        continue
    e = a["engine"]
    s, t = a["start_ts"], a["end_ts"]
    while s < t:
        b = int(s // BIN)
        e_ = min(t, (b + 1) * BIN)
        busy[e][b] += e_ - s
        s = e_
engines = sorted(busy)
nb = max(max(v) for v in busy.values()) + 1
print("per-bin busy fraction (sg00 = physical core 0), bin", BIN / 1e6, "ms")
print("  t(ms)  " + " ".join(f"{e[:8]:>8s}" for e in engines))
for b in range(nb):
    print(f"  {b*BIN/1e6:6.2f} " + " ".join(f"{busy[e][b]/BIN:8.2f}" for e in engines))
