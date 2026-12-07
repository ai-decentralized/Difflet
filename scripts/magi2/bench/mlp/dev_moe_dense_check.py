"""Device parity of moe_dense_entry (split_head_T, shared_msse, merge_out) with the real layer-L MoE dense weights
vs torch with moe_block_kernel_emul's roundings. argv: layer seg (video | r31)."""
import json
import sys
import time

import ml_dtypes
import numpy as np
import torch

import nki
from difflet.backends.neuron.magi2.mlp import dense_kernels as dk
from difflet.backends.neuron.magi2.mlp import reference as ref

bfn = ml_dtypes.bfloat16
bf = torch.bfloat16
layer = int(sys.argv[1]) if len(sys.argv) > 1 else 2
name = sys.argv[2] if len(sys.argv) > 2 else "r31"
S, H = 3712, 3072
seg = {"video": (S, S, S), "r31": (1664, 1914, 2343)}[name]
torch.set_num_threads(32)
w = ref.load_moe_weights(layer)
L = dict(split=w.split, merge=w.merge, shared_fc1=w.shared_fc1, shared_fc2=w.shared_fc2, msse_fc1=w.msse_fc1,
         msse_fc2=w.msse_fc2)
pk = dk.pack_moe_dense_layer(**{k: v.to(bf) for k, v in L.items()})
names = ("moe_wsplit", "moe_wmerge", "moe_sh_w1", "moe_sh_w2", "moe_msh_w1", "moe_msh_w2")
# a 2-layer stack, the real layer at mi = 1
W = [torch.stack([torch.zeros_like(pk[k]), pk[k]]).float().numpy().astype(bfn) for k in names]
g = torch.Generator().manual_seed(layer)
x = torch.randn(S, H, generator=g).to(bf)
x[seg[2]:] = 0
routed = (torch.randn(S, H, generator=g) * 0.3).to(bf)
routed[seg[2]:] = 0
t0 = time.time()
yo, xs, ysm = nki.execute(dk.moe_dense_entry, x.float().numpy().astype(bfn), routed.float().numpy().astype(bfn),
                          np.array([[*seg, 0]], np.int32), *W, mi_tab=np.array([[1]], np.int32))
dev_s = time.time() - t0
yo = torch.from_numpy(np.asarray(yo).astype(np.float32))
xs = torch.from_numpy(np.asarray(xs).astype(np.float32))
ysm = torch.from_numpy(np.asarray(ysm).astype(np.float32))
mod, valid = ref.row_modality(seg, S)
xf = x.float()
xs_ref = (xf @ w.split.float().T).to(bf).float()


def hid(fc1):
    return ref.swiglu7_interleaved((xf @ fc1.float().T).to(bf).float(), bf).float()


ysm_ref = hid(w.shared_fc1) @ w.shared_fc2.float().T
for m in range(3):
    ysm_ref += (hid(w.msse_fc1[m]) * ((mod == m) & valid).float().view(-1, 1)) @ w.msse_fc2[m].float().T
y_ref = (routed.float() @ w.merge.float().T + ysm_ref).to(bf).float()
y_ref[seg[2]:] = 0
res = {"layer": layer, "seg": seg, "execute_s": round(dev_s, 1), "finite": bool(torch.isfinite(yo).all()),
       "pad_zero": bool((yo[seg[2]:] == 0).all())}
for nm, a, e in (("xs", xs.T[valid], xs_ref[valid]), ("ysm", ysm[valid], ysm_ref[valid]), ("yo", yo[valid], y_ref[valid])):
    res[nm] = {"rel_l2": float((a - e).norm() / e.norm()), "bit_equal": float((a == e).float().mean()),
               "max_abs": float((a - e).abs().max())}
for m, nm in enumerate(("video", "audio", "text")):
    rows = (mod == m) & valid
    if rows.any():
        res["yo_" + nm] = float((yo[rows] - y_ref[rows]).norm() / y_ref[rows].norm())
print("RESULT " + json.dumps(res), flush=True)
