import sys
import json, sys, itertools, statistics
G = (sys.argv[1] if len(sys.argv) > 1 else "gate") + "/L40_{}.log"  # dir of parity_gate.py --layers 40 logs
old = ["old", "old_m02", "old_m03", "old_m04", "old_m05", "old_m06", "old_m07"]
cb = ["cb4", "cb6", "cb7", "cb", "cb9", "cb10", "cb12"]
ks = ["X_rel_vs_bf16_golden", "X_rel_vs_fp32_golden", "X_video_kernel_vs_fp32", "X_audio_kernel_vs_fp32",
      "X_text_kernel_vs_fp32", "v_video_kernel_vs_fp32", "v_video_kernel_vs_bf16golden", "v_audio_kernel_vs_fp32",
      "v_audio_kernel_vs_bf16golden"]
D = {}
for v in old + cb:
    line = [l for l in open(G.format(v)) if l.startswith("GOLD32")][-1]
    D[v] = json.loads(line[7:])
print("run      " + " ".join(k.replace("_kernel", "").replace("_golden", "").replace("golden", "")[:14].rjust(14) for k in ks))
for v in old + cb:
    print(v.ljust(8), " ".join(f"{D[v][k]:14.4f}" for k in ks))
print("bf16gold ", " ".join(f"{D['old'].get(k.replace('kernel', 'bf16golden'), float('nan')):14.4f}" if 'kernel_vs_fp32' in k else " " * 14 for k in ks))
print()
for k in ks:
    a = [D[v][k] for v in old]; b = [D[v][k] for v in cb]
    diff = statistics.mean(b) - statistics.mean(a)
    allv = a + b; n = len(a); cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), n):
        s = set(idx)
        aa = [allv[i] for i in idx]; bb = [allv[i] for i in range(len(allv)) if i not in s]
        d = statistics.mean(bb) - statistics.mean(aa)
        tot += 1; cnt += abs(d) >= abs(diff) - 1e-12
    print(f"{k:30s} old {statistics.mean(a):.4f} +- {statistics.stdev(a):.4f}  cb {statistics.mean(b):.4f} +- {statistics.stdev(b):.4f}"
          f"  diff {diff:+.4f}  two-sided permutation p = {cnt / tot:.3f}")
