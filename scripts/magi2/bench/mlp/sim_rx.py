"""Simulator check of routed_experts vs routed_experts_ref. argv: lnc ng_list(comma, groups per expert run) [CG] [GT]"""
import os
import sys
import time

import ml_dtypes
import numpy as np
import torch

lnc = int(sys.argv[1]) if len(sys.argv) > 1 else 1
os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
import nki  # noqa: E402
from difflet.backends.neuron.magi2.mlp import routed_experts as rx  # noqa: E402

bfn = ml_dtypes.bfloat16
runs = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "2,1,3").split(",")]
CG = int(sys.argv[3]) if len(sys.argv) > 3 else 2
GT = int(sys.argv[4]) if len(sys.argv) > 4 else 4
g = torch.Generator().manual_seed(0)
E, NR = 96, 3000
experts = [5, 17, 40, 41, 90, 3, 60][:len(runs)]
experts = sorted(experts)
texp = np.concatenate([np.full(GT * n, e, np.int32) for e, n in zip(experts, runs)])
ntile = len(texp)
TMAX = ntile + 16 * GT
texp = np.concatenate([texp, np.full(TMAX - ntile, 77, np.int32)])  # garbage past ntile
tidx = torch.randint(0, NR, (TMAX * 128,), generator=g).int().numpy()
tidx[np.random.default_rng(1).random(TMAX * 128) < 0.1] = NR  # pads -> zero row
tidx[ntile * 128:] = 123456789  # garbage (OOB) past ntile
xg = (torch.randn(NR + 1, 256, generator=g)).to(torch.bfloat16)
xg[NR] = 0
wg = (torch.randn(E, 256, 1280, generator=g) * 256 ** -0.5).to(torch.bfloat16)
wu = (torch.randn(E, 256, 1280, generator=g) * 256 ** -0.5).to(torch.bfloat16)
wdn = (torch.randn(E, 1280, 256, generator=g) * 1280 ** -0.5).to(torch.bfloat16)
wgu, wd = rx.pack_routed_layer(wg, wu, wdn)
L = 2  # layer 1 holds the weights, layer 0 garbage zeros
WGU = torch.stack([torch.zeros_like(wgu), wgu]).float().numpy().astype(bfn)
WD = torch.stack([torch.zeros_like(wd), wd]).float().numpy().astype(bfn)
t0 = time.time()
ys = nki.simulate(rx.routed_experts_entry)(xg.float().numpy().astype(bfn), tidx, texp.reshape(1, -1),
                                            np.array([[ntile]], np.int32), WGU, WD, layer=1, GT=GT, CG=CG)
ys = torch.from_numpy(np.asarray(ys).astype(np.float32))[:ntile * 128]
ref = rx.routed_experts_ref(xg, tidx, texp, ntile, wg, wu, wdn).float()
d = (ys - ref).abs()
print(f"lnc={lnc} runs={runs} CG={CG} GT={GT} ntile={ntile} sim {time.time() - t0:.0f}s rel_max {float(d.max() / ref.abs().max()):.3e}"
      f" bit_equal {float((d == 0).float().mean()):.4f} finite {bool(torch.isfinite(ys).all())}", flush=True)
