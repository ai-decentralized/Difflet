"""MAGI-2 MoE block, design Y (ops_impl/magi2_moe_fast.py): multi-rank NKI simulation at small shapes (8 ranks =
2 chips, 3 heads x 256 experts, 96 experts per rank as io's FFN needs) vs a torch emulation of the design's
algorithm and roundings, and vs the reference model block.

The LNC mode comes from NEURON_LOGICAL_NC_CONFIG (1 or 2); the test runs both in subprocesses.
Script use: python test_magi2_moe_fast.py [dynamic] (prints per-rank errors).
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
from difflet.backends.neuron.ops_impl import magi2_moe_fast as mf  # noqa: E402

FC = mf.FCfg(S=256, H=768, heads=3, E=256, top_k=6, ranks=8, n_moe=2)
DIMS = ref.MoEDims(hidden=FC.H, heads=FC.heads, experts=FC.E, top_k=FC.top_k, d_expert=1280, d_shared=1280,
                   d_msse=1280, ranks=FC.ranks)
# per rank (video_end, audio_end, text_end)
SEGS = [(256, 256, 256), (100, 150, 256), (0, 40, 200), (0, 0, 5), (256, 256, 256), (256, 256, 256),
        (30, 60, 90), (256, 256, 256)]
MI = 1


def _bf16_np(t: torch.Tensor) -> np.ndarray:
    import ml_dtypes

    return t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    layers = [ref.random_moe_weights(DIMS, seed=seed + 10 * i) for i in range(FC.n_moe)]
    packed = [mf.pack_fast(FC, layers, r) for r in range(FC.ranks)]
    xn, row_mod = [], []
    for r in range(FC.ranks):
        te = SEGS[r][2]
        x = torch.randn(FC.S, FC.H, generator=g).to(torch.bfloat16)
        x[te:] = 0
        xn.append(x)
        mod, _ = ref.row_modality(SEGS[r], FC.S)
        mod = mod.clone()
        mod[te:] = 3
        row_mod.append(mod.to(torch.int32).view(FC.S, 1))
    return layers, packed, xn, row_mod


def emulate(w: ref.MoEWeights, xn, row_mod):
    """Design Y over all ranks: (routed [R][S, H] bf16, y [R][S, H] bf16)."""
    bf = torch.bfloat16
    R, S, H, E, d, heads, L = FC.ranks, FC.S, FC.H, FC.E, FC.DH, FC.heads, FC.y.L
    xs, wts = [], []
    for s in range(R):
        mod = row_mod[s].reshape(-1).long()
        valid = (mod < 3).float()
        x = (xn[s].float() @ w.split.float().T).to(bf)
        sc = torch.sigmoid(torch.einsum("thd,hed->the", x.float().view(S, heads, d), w.gate.float().view(heads, E, d)))
        sel = sc + w.bias.float().view(heads, E)
        thr = sel.topk(FC.top_k, dim=-1).values[..., -1:]
        wsel = torch.where(sel >= thr, sc, torch.zeros_like(sc))
        wn = wsel * (1.0 / wsel.sum(-1, keepdim=True).clamp(min=ref.ROUTE_NORM_EPS)) * valid.view(S, 1, 1)
        xs.append(x)
        wts.append((wn * FC.route_scale).to(bf).float().reshape(S, -1))
    xs_all, w_all = torch.stack(xs), torch.stack(wts)          # [R, S, H], [R, S, flat]
    chip = torch.zeros(FC.chips, R, S, H)
    for r in range(R):
        part = torch.zeros(R, S, H)
        for fe in range(L * r, L * (r + 1)):
            src, tok = torch.nonzero(w_all[:, :, fe] != 0, as_tuple=True)
            if src.numel():
                h = fe // E
                ys = ref.expert_f32(xs_all[src, tok, h * d:(h + 1) * d], fe, w).to(bf).float()
                part[src, tok, h * d:(h + 1) * d] += w_all[src, tok, fe].view(-1, 1) * ys
        chip[r // 4] += part.to(bf).float()
    chip = chip.to(bf).float()                                   # the chip's reduce_scatter (bf16 out)
    routed = chip.sum(0).to(bf)                                  # one or two chips per head
    ys_out = []
    for s in range(R):
        mod = row_mod[s].reshape(-1).long()
        x = xn[s].float()

        def hid(fc1):
            return ref.swiglu7_interleaved((x @ fc1.float().T).to(bf).float(), bf)

        acc = routed[s].float() @ w.merge.float().T + hid(w.shared_fc1).float() @ w.shared_fc2.float().T
        for m in range(3):
            acc += (hid(w.msse_fc1[m]).float() * (mod == m).float().view(-1, 1)) @ w.msse_fc2[m].float().T
        ys_out.append(acc.to(bf))
    return list(routed), ys_out


def run_sim(dynamic: bool):
    layers, packed, xn, row_mod = _inputs()
    kern = mf.make_test_kernel(FC, dynamic=dynamic, mi=MI, debug=True)
    tab = np.array([[MI]], np.int32)
    per_rank = []
    for r in range(FC.ranks):
        seg = np.array([[*SEGS[r], 0]], np.int32)
        args = [_bf16_np(xn[r]), seg, row_mod[r].numpy()]
        for n in mf.FAST_WEIGHTS:
            t = packed[r][n]
            args.append(_bf16_np(t) if t.dtype == torch.bfloat16 else t.numpy())
        args.append(tab)
        per_rank.append((tuple(args), {}))
    outs = nki.multi_rank_simulate(kern, world_size=FC.ranks, per_rank_inputs=per_rank)
    yk = [torch.from_numpy(np.asarray(o[0]).astype(np.float32)) for o in outs]
    rk = [torch.from_numpy(np.asarray(o[1]).astype(np.float32)) for o in outs]
    r_emu, y_emu = emulate(layers[MI], xn, row_mod)
    res = {}
    for r in range(FC.ranks):
        te = SEGS[r][2]
        d = dict(finite=bool(torch.isfinite(yk[r]).all()))
        if te:
            for name, a, b in (("routed", rk[r], r_emu[r].float()), ("y", yk[r], y_emu[r].float())):
                e = (a[:te] - b[:te]).abs()
                d[name + "_max"] = float(e.max())
                d[name + "_mean"] = float(e.mean())
                d[name + "_scale"] = float(b[:te].abs().max())
                d[name + "_bitfrac"] = float((e == 0).float().mean())
            mref = ref.moe_block_ref(xn[r], layers[MI], SEGS[r], DIMS).float()
            d["rel_l2_vs_model"] = float((yk[r][:te] - mref[:te]).norm() / mref[:te].norm())
            d["pad_zero"] = bool((yk[r][te:] == 0).all())
        res[r] = d
    return res


def _check(res):
    for r, d in res.items():
        assert d["finite"], (r, d)
        if "y_max" not in d:
            continue
        for name in ("routed", "y"):
            assert d[name + "_max"] <= 0.02 * d[name + "_scale"] + 1e-6, (r, name, d)
            assert d[name + "_mean"] <= 2e-3 * d[name + "_scale"] + 1e-6, (r, name, d)
        assert d["rel_l2_vs_model"] < 1e-2, (r, d)
        assert d["pad_zero"], (r, d)


@pytest.mark.parametrize("lnc", ["1", "2"])
def test_moe_fast_sim(lnc):
    env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=lnc)
    p = subprocess.run([sys.executable, __file__, "dynamic"], env=env, capture_output=True, text=True, timeout=7200)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


if __name__ == "__main__":
    res = run_sim(dynamic=(len(sys.argv) > 1 and sys.argv[1] == "dynamic"))
    for r, d in res.items():
        print(r, d, flush=True)
    _check(res)
    print("OK")
