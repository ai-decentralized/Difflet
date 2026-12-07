"""MAGI-2 MoE block v0 (ops_impl/magi2_moe_block.py): multi-rank NKI simulation at small shapes vs a torch
emulation of the kernel's algorithm (same roundings) and vs the reference model block.

The LNC mode comes from NEURON_LOGICAL_NC_CONFIG (1 or 2); the test runs both in subprocesses.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")

from difflet.backends.neuron.magi2.mlp import reference as ref  # noqa: E402
from difflet.backends.neuron.ops_impl import magi2_moe_block as mb  # noqa: E402

K = mb.MoEKCfg(S=384, H=768, E=16, top_k=6, d_exp=256, d_sh=256, ranks=4, n_moe=2)
DIMS = ref.MoEDims(hidden=K.H, heads=K.heads, experts=K.E, top_k=K.top_k, d_expert=K.d_exp, d_shared=K.d_sh,
                   d_msse=K.d_sh, ranks=K.ranks)
# per rank (video_end, audio_end, text_end): full video, a modality mix, text + pad tail, all pad but a few rows
SEGS = [(384, 384, 384), (200, 250, 384), (0, 40, 300), (0, 0, 5)]
LAYER_MI = 1


def _bf16_np(t: torch.Tensor) -> np.ndarray:
    import ml_dtypes

    return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    layers = [ref.random_moe_weights(DIMS, seed=seed + 10 * i) for i in range(K.n_moe)]
    packed = [{n: torch.stack([mb.pack_moe_layer(w, K, r)[n] for w in layers]) for n in mb.MOE_WEIGHTS}
              for r in range(K.ranks)]
    xn, row_mod = [], []
    for r in range(K.ranks):
        ve, ae, te = SEGS[r]
        x = (torch.randn(K.S, K.H, generator=g)).to(torch.bfloat16)
        x[te:] = 0
        xn.append(x)
        mod, _ = ref.row_modality(SEGS[r], K.S)
        mod = mod.clone()
        mod[te:] = 3
        row_mod.append(mod.to(torch.int32).view(K.S, 1))
    return layers, packed, xn, row_mod


def emulate(w: ref.MoEWeights, xn, row_mod):
    return [ref.moe_block_kernel_emul(xn[r], row_mod[r], w, DIMS) for r in range(K.ranks)]


def run_sim(dynamic: bool):
    layers, packed, xn, row_mod = _inputs()
    kern = mb.make_test_kernel(K, dynamic_lref=dynamic, layer=2 + LAYER_MI)
    seg = np.zeros((1, 4), np.int32)
    tab = np.array([[2 + LAYER_MI, LAYER_MI, 0, 0]], np.int32)
    per_rank = []
    for r in range(K.ranks):
        args = [_bf16_np(xn[r]), seg, row_mod[r].numpy()]
        for n in mb.MOE_WEIGHTS:
            t = packed[r][n]
            args.append(_bf16_np(t) if t.dtype == torch.bfloat16 else t.numpy())
        args.append(tab)
        per_rank.append((tuple(args), {}))
    outs = nki.multi_rank_simulate(kern, world_size=K.ranks, per_rank_inputs=per_rank)
    ys = [torch.from_numpy(np.asarray(o).astype(np.float32)) for o in outs]
    emu = emulate(layers[LAYER_MI], xn, row_mod)
    res = {}
    for r in range(K.ranks):
        te = SEGS[r][2]
        e = emu[r].float()
        d = (ys[r] - e).abs()
        res[r] = dict(max_err=float(d[:te].max()) if te else 0.0, scale=float(e.abs().max()),
                      mean_err=float(d[:te].mean()) if te else 0.0, finite=bool(torch.isfinite(ys[r]).all()))
        mref = ref.moe_block_ref(xn[r], layers[LAYER_MI], SEGS[r], DIMS).float()
        if te:
            res[r]["rel_l2_vs_model"] = float((ys[r][:te] - mref[:te]).norm() / mref[:te].norm())
    return res


def _check(res):
    for r, d in res.items():
        assert d["finite"], (r, d)
        assert d["max_err"] <= 0.02 * d["scale"] + 1e-6, (r, d)
        assert d["mean_err"] <= 2e-3 * d["scale"] + 1e-6, (r, d)
        if "rel_l2_vs_model" in d:
            assert d["rel_l2_vs_model"] < 1e-2, (r, d)


@pytest.mark.parametrize("lnc", ["1", "2"])
def test_moe_block_sim(lnc):
    env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=lnc)
    p = subprocess.run([sys.executable, __file__, "dynamic"], env=env, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


if __name__ == "__main__":
    res = run_sim(dynamic=(len(sys.argv) > 1 and sys.argv[1] == "dynamic"))
    for r, d in res.items():
        print(r, d)
    _check(res)
    print("OK")
