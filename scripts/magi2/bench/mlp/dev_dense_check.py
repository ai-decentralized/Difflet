"""Device parity of dense_mlp_fast_entry at 540p size with the real layer-L weights (modality slot m)
against reference.dense_mlp_ref (the model's rounding) and the fp32-accumulation variant."""
import json
import sys
import time

import ml_dtypes
import numpy as np
import torch

import nki
from difflet.backends.neuron.magi2.mlp import dense_kernels as dk
from difflet.backends.neuron.magi2.mlp import reference as ref

bf = ml_dtypes.bfloat16
layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
m = int(sys.argv[2]) if len(sys.argv) > 2 else 0
act = sys.argv[3] if len(sys.argv) > 3 else "gelu"
S, H, I = 3712, 3072, 8192
torch.set_num_threads(32)
w = ref.load_dense_weights(layer)
wg_t = w.up_gate[m, 0::2, :].T.contiguous()  # [H, I]
wu_t = w.up_gate[m, 1::2, :].T.contiguous()
wd_t = w.down[m].T.contiguous()  # [I, H]
d = dk.DenseDims(H=H, I=I)
wug_p = dk.pack_dense_up(wg_t.float().numpy(), wu_t.float().numpy())[None].astype(bf)
wd_p = dk.pack_dense_down(wd_t.float().numpy(), d.CW)[None].astype(bf)
g = torch.Generator().manual_seed(layer * 10 + m)
x = torch.randn(S, H, generator=g).to(torch.bfloat16)
t0 = time.time()
yo = nki.execute(dk.dense_mlp_fast_entry, x.float().numpy().astype(bf), wug_p, wd_p, slot=0, H=H, I=I,
                 block=464, act=act)
dev_s = time.time() - t0
got = torch.from_numpy(np.asarray(yo).astype(np.float32))
expect = ref.dense_mlp_ref(x, ref.DenseWeights(up_gate=w.up_gate[m:m + 1].expand(3, -1, -1).contiguous(),
                                                down=w.down[m:m + 1].expand(3, -1, -1).contiguous()),
                           (S, S, S)).float()
xf = x.float()
gg = (xf @ wg_t.float()).to(torch.bfloat16).float()
uu = (xf @ wu_t.float()).to(torch.bfloat16).float()
h = ref.swiglu7_pair_f32(gg, uu).to(torch.bfloat16)
expect32 = (h.float() @ wd_t.float()).to(torch.bfloat16).float()
res = {"layer": layer, "modality": m, "act": act, "execute_s": round(dev_s, 1), "finite": bool(torch.isfinite(got).all())}
for name, e in (("dense_mlp_ref", expect), ("fp32acc_ref", expect32)):
    res[name] = {"rel_l2": float((got - e).norm() / e.norm()), "bit_equal": float((got == e).float().mean()),
                 "max_abs": float((got - e).abs().max()), "ref_absmax": float(e.abs().max())}
res["ref_vs_ref32_rel"] = float((expect - expect32).norm() / expect.norm())
print("RESULT " + json.dumps(res), flush=True)
