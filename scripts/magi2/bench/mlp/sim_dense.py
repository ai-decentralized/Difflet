"""Simulator check of dense_mlp_fast_entry vs the fp32-accumulation reference at small dims."""
import sys
import time

import ml_dtypes
import numpy as np
import torch

import nki
from difflet.backends.neuron.magi2.mlp import dense_kernels as dk
from difflet.backends.neuron.magi2.mlp import reference as ref

bf = ml_dtypes.bfloat16
H, I, S, slots = (int(a) for a in (sys.argv[1:5] if len(sys.argv) > 4 else (256, 384, 320, 2)))
block = int(sys.argv[5]) if len(sys.argv) > 5 else 512
act = sys.argv[6] if len(sys.argv) > 6 else "gelu"
round_gu = (sys.argv[7] != "0") if len(sys.argv) > 7 else True
g = torch.Generator().manual_seed(0)
x = (torch.randn(S, H, generator=g) * 1.0).to(torch.bfloat16)
wg = (torch.randn(slots, H, I, generator=g) * 2.0 * H ** -0.5).to(torch.bfloat16)  # wide: exercises clamps
wu = (torch.randn(slots, H, I, generator=g) * 2.0 * H ** -0.5).to(torch.bfloat16)
wdn = (torch.randn(slots, I, H, generator=g) * I ** -0.5).to(torch.bfloat16)
d = dk.DenseDims(H=H, I=I, CW=min(512, H))
wug_p = np.stack([dk.pack_dense_up(wg[s].float().numpy(), wu[s].float().numpy()) for s in range(slots)]).astype(bf)
wd_p = np.stack([dk.pack_dense_down(wdn[s].float().numpy(), d.CW) for s in range(slots)]).astype(bf)
slot = slots - 1
t0 = time.time()
yo = nki.simulate(dk.dense_mlp_fast_entry)(x.float().numpy().astype(bf), wug_p, wd_p, slot=slot, H=H, I=I,
                                            block=block, act=act, round_gu=round_gu)
sim_s = time.time() - t0
got = torch.from_numpy(np.asarray(yo).astype(np.float32))
# reference: bf16 operands, fp32 GEMMs, fp32 SwiGLU7, bf16 hidden, fp32 down, one bf16 cast
xf = x.float()
gg, uu = xf @ wg[slot].float(), xf @ wu[slot].float()
if round_gu:
    gg, uu = gg.to(torch.bfloat16).float(), uu.to(torch.bfloat16).float()
h = ref.swiglu7_pair_f32(gg, uu).to(torch.bfloat16)
expect = (h.float() @ wdn[slot].float()).to(torch.bfloat16).float()
# the model's own rounding (bf16 GEMM outputs, as vllm-omni / dense_mlp_ref)
up_gate = torch.stack([wg[slot].T, wu[slot].T], dim=1).reshape(2 * I, H)  # interleaved rows g0 u0 g1 u1
model = ref.dense_mlp_ref(x, ref.DenseWeights(up_gate=up_gate[None].expand(3, -1, -1).contiguous(),
                                              down=wdn[slot].T[None].expand(3, -1, -1).contiguous()),
                          (S, S, S)).float()
rel = ((got - expect).norm() / expect.norm()).item()
rel_model = ((got - model).norm() / model.norm()).item()
eq_model = (got == model).float().mean().item()
ulp_equal = (got == expect).float().mean().item()
print(f"H={H} I={I} S={S} block={block} act={act}: rel vs fp32-acc ref {rel:.2e} (bit-equal {ulp_equal:.3f}), "
      f"rel vs dense_mlp_ref {rel_model:.2e} (bit-equal {eq_model:.3f}), max abs {float((got - expect).abs().max()):.3e}, sim {sim_s:.1f}s")
assert (xf @ wg[slot].float()).max() > 7 and (xf @ wu[slot].float()).abs().max() > 7
