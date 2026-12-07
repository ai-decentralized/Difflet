"""Simulator check of moe_dense_entry (split_head_T, shared_msse, merge_out) vs torch (moe_block_kernel_emul's
roundings). argv: H heads DS S case... (case: video, mixed, r31-like, tiny; suffix :rt runtime mi, :slow)"""
import sys
import time

import ml_dtypes
import numpy as np
import torch

import nki
from difflet.backends.neuron.magi2.mlp import dense_kernels as dk
from difflet.backends.neuron.magi2.mlp import reference as ref

bf = torch.bfloat16
H, heads, DS, S = (int(a) for a in sys.argv[1:5])
cases = [c for c in sys.argv[5:] if not c.startswith("blocks=")] or ["video", "mixed"]
BLOCKS = next((tuple(int(v) for v in c[7:].split(",")) for c in sys.argv[5:] if c.startswith("blocks=")),
              (256, 128, 128))
NL = 2  # MoE layers in the stack; we test mi = 1
g = torch.Generator().manual_seed(0)


def rnd(*shape, scale):
    return (torch.randn(*shape, generator=g) * scale).to(bf)


layers = []
for _ in range(NL):
    layers.append(dict(split=rnd(H, H, scale=H ** -0.5), merge=rnd(H, H, scale=H ** -0.5),
                       shared_fc1=rnd(2 * DS, H, scale=2 * H ** -0.5), shared_fc2=rnd(H, DS, scale=DS ** -0.5),
                       msse_fc1=rnd(3, 2 * DS, H, scale=2 * H ** -0.5), msse_fc2=rnd(3, H, DS, scale=DS ** -0.5)))
cw = min(512, H)
packed = [dk.pack_moe_dense_layer(**L, heads=heads, cw=cw) for L in layers]
W = {k: torch.stack([p[k] for p in packed]) for k in packed[0]}


def npbf(t):
    return t.float().numpy().astype(ml_dtypes.bfloat16)


SEGS = {"video": (S, S, S), "mixed": (S // 2 - 3, S // 2 + 34, S // 2 + 47), "tiny": (1, 2, 3),
        "odd": (S - 77, S - 20, S - 1), "pad": (0, 0, 0)}
ok = True
for case in cases:
    name, _, mode = case.partition(":")
    seg = SEGS[name]
    x = torch.randn(S, H, generator=g).to(bf)
    x[seg[2]:] = 0
    routed = (torch.randn(S, H, generator=g) * 0.5).to(bf)
    routed[seg[2]:] = 0
    kw = dict(heads=heads, DS=DS, fast=("slow" not in mode), blocks=BLOCKS, mi=1)
    if "rt" in mode:
        kw["mi_tab"] = np.array([[1]], np.int32)
    t0 = time.time()
    yo, xs, ysm = nki.simulate(dk.moe_dense_entry)(npbf(x), npbf(routed), np.array([[*seg, 0]], np.int32),
                                                   *(npbf(W[k]) for k in ("moe_wsplit", "moe_wmerge", "moe_sh_w1",
                                                                          "moe_sh_w2", "moe_msh_w1", "moe_msh_w2")),
                                                   **kw)
    yo = torch.from_numpy(np.asarray(yo).astype(np.float32))
    xs = torch.from_numpy(np.asarray(xs).astype(np.float32))
    ysm = torch.from_numpy(np.asarray(ysm).astype(np.float32))
    L = layers[1]
    mod, valid = ref.row_modality(seg, S)
    xf = x.float()
    xs_ref = (xf @ L["split"].float().T).to(bf).float()

    def hid(fc1):
        return ref.swiglu7_interleaved((xf @ fc1.float().T).to(bf).float(), bf).float()

    ysm_ref = hid(L["shared_fc1"]) @ L["shared_fc2"].float().T
    for m in range(3):
        ysm_ref += (hid(L["msse_fc1"][m]) * ((mod == m) & valid).float().view(-1, 1)) @ L["msse_fc2"][m].float().T
    y_ref = (routed.float() @ L["merge"].float().T + ysm_ref).to(bf).float()
    y_ref[seg[2]:] = 0
    v = valid
    res = {}
    for nm, a, e in (("xs", xs.T, xs_ref), ("ysm", ysm[v], ysm_ref[v]), ("yo", yo, y_ref)):
        if e.norm() == 0:
            res[nm] = (0.0, float((a == e).float().mean()))
            continue
        res[nm] = (((a - e).norm() / e.norm()).item(), float((a == e).float().mean()))
    pad0 = bool((yo[seg[2]:] == 0).all())
    fin = bool(torch.isfinite(yo).all())
    good = fin and pad0 and all(r[0] < 2e-3 for r in res.values())
    ok &= good
    print(f"{case:12s} seg={seg} " + " ".join(f"{k} rel {r[0]:.1e} eq {r[1]:.3f}" for k, r in res.items()) +
          f" pad0 {pad0} finite {fin} sim {time.time() - t0:.1f}s {'OK' if good else 'FAIL'}", flush=True)
print("ALL OK" if ok else "SOME FAILED")
