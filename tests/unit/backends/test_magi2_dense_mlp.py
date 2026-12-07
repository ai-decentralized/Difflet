"""MAGI-2 dense GEMM kernels (backends/neuron/magi2/mlp/dense_kernels.py), NKI simulation at small shapes, both LNC
modes (subprocesses):
- dense SwiGLU7 MLP block vs reference.dense_mlp_ref: static and runtime weight slots, the all-video fast path and
  the per-modality fori path (mixed segs, odd lengths, tiny ranges, all pad);
- MoE layers' dense pieces (split_head_T, shared_msse, merge_out) vs torch with the roundings of
  reference.moe_block_kernel_emul.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

nki = pytest.importorskip("nki")
ml_dtypes = pytest.importorskip("ml_dtypes")

from difflet.backends.neuron.magi2.mlp import dense_kernels as dk  # noqa: E402
from difflet.backends.neuron.magi2.mlp import reference as ref  # noqa: E402

H, I, S = 256, 384, 1300
SEGS = {
    "video": (S, S, S),
    "mixed": (647, 684, 697),
    "odd": (1223, 1280, 1299),
    "noaudio": (433, 433, 1295),
    "tiny": (1, 2, 3),
    "pad": (0, 0, 0),
}
SLOTS = (1, 3, 2)


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    ug = (torch.randn(4, 2 * I, H, generator=g) * 2.0 * H ** -0.5).to(torch.bfloat16)  # wide: exercises clamps
    dn = (torch.randn(4, H, I, generator=g) * I ** -0.5).to(torch.bfloat16)
    return ug, dn


def _bf(t: torch.Tensor) -> np.ndarray:
    return t.float().numpy().astype(ml_dtypes.bfloat16)


def test_pack_dense_layer_layout():
    ug, dn = _weights()
    wug, wd = dk.pack_dense_layer(ug, dn, 256)
    assert wug.shape == (4, I // 128, 128, H // 128, 256) and wd.shape == (4, 1, 128, I // 128, 256)
    m, j, p, k = 2, 1, 5, 1
    assert torch.equal(wug[m, j, p, k, :128], ug[m, 0::2][128 * j:128 * j + 128, 128 * k + p])
    assert torch.equal(wug[m, j, p, k, 128:], ug[m, 1::2][128 * j:128 * j + 128, 128 * k + p])
    assert torch.equal(wd[m, 0, p, j, :], dn[m][:, 128 * j + p])


def _check(case: str, runtime_slots: bool, fast: bool) -> None:
    seg = SEGS[case]
    ug, dn = _weights()
    wug, wd = dk.pack_dense_layer(ug, dn, 256)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(S, H, generator=g).to(torch.bfloat16)
    x[seg[2]:] = 0
    kw = dict(slots=SLOTS, I=I, fast=fast, blocks=(256, 128, 128))
    if runtime_slots:
        kw["slot_tab"] = np.array([SLOTS], np.int32)
    yo = nki.simulate(dk.dense_mlp_entry)(_bf(x), _bf(wug), _bf(wd), np.array([[*seg, 0]], np.int32), **kw)
    got = torch.from_numpy(np.asarray(yo).astype(np.float32))
    w = ref.DenseWeights(up_gate=ug[list(SLOTS)].contiguous(), down=dn[list(SLOTS)].contiguous())
    expect = ref.dense_mlp_ref(x, w, seg).float()
    assert torch.isfinite(got).all()
    assert (got[seg[2]:] == 0).all()
    if seg[2]:
        rel = ((got - expect).norm() / expect.norm()).item()
        assert rel < 1e-3, (case, rel)
        assert (got == expect).float().mean().item() > 0.99


MH, MHEADS, MDS, MS = 512, 2, 256, 700
MSEGS = {"video": (MS, MS, MS), "mixed": (347, 384, 397), "odd": (623, 680, 699), "tiny": (1, 2, 3)}


def _check_moe(case: str, runtime_mi: bool, fast: bool) -> None:
    bf = torch.bfloat16
    g = torch.Generator().manual_seed(2)

    def rnd(*shape, scale):
        return (torch.randn(*shape, generator=g) * scale).to(bf)

    layers = [dict(split=rnd(MH, MH, scale=MH ** -0.5), merge=rnd(MH, MH, scale=MH ** -0.5),
                   shared_fc1=rnd(2 * MDS, MH, scale=2 * MH ** -0.5), shared_fc2=rnd(MH, MDS, scale=MDS ** -0.5),
                   msse_fc1=rnd(3, 2 * MDS, MH, scale=2 * MH ** -0.5), msse_fc2=rnd(3, MH, MDS, scale=MDS ** -0.5))
              for _ in range(2)]
    packed = [dk.pack_moe_dense_layer(**L, heads=MHEADS, cw=512) for L in layers]
    names = ("moe_wsplit", "moe_wmerge", "moe_sh_w1", "moe_sh_w2", "moe_msh_w1", "moe_msh_w2")
    W = [_bf(torch.stack([p[k] for p in packed])) for k in names]
    seg = MSEGS[case]
    x = torch.randn(MS, MH, generator=g).to(bf)
    x[seg[2]:] = 0
    routed = (torch.randn(MS, MH, generator=g) * 0.5).to(bf)
    routed[seg[2]:] = 0
    kw = dict(heads=MHEADS, DS=MDS, fast=fast, blocks=(256, 128, 128), mi=1)
    if runtime_mi:
        kw["mi_tab"] = np.array([[1]], np.int32)
    yo, xs, ysm = nki.simulate(dk.moe_dense_entry)(_bf(x), _bf(routed), np.array([[*seg, 0]], np.int32), *W, **kw)
    yo, xs, ysm = (torch.from_numpy(np.asarray(a).astype(np.float32)) for a in (yo, xs, ysm))
    L = layers[1]
    mod, valid = ref.row_modality(seg, MS)
    xf = x.float()

    def hid(fc1):
        return ref.swiglu7_interleaved((xf @ fc1.float().T).to(bf).float(), bf).float()

    ysm_ref = hid(L["shared_fc1"]) @ L["shared_fc2"].float().T
    for m in range(3):
        ysm_ref += (hid(L["msse_fc1"][m]) * ((mod == m) & valid).float().view(-1, 1)) @ L["msse_fc2"][m].float().T
    y_ref = (routed.float() @ L["merge"].float().T + ysm_ref).to(bf).float()
    y_ref[seg[2]:] = 0
    assert torch.isfinite(yo).all() and (yo[seg[2]:] == 0).all()
    xs_ref = (xf @ L["split"].float().T).to(bf).float()
    for a, e, tol in ((xs.T, xs_ref, 1e-4), (ysm[valid], ysm_ref[valid], 2e-4), (yo, y_ref, 1e-3)):
        rel = ((a - e).norm() / e.norm()).item()
        assert rel < tol, (case, rel)
    assert (yo == y_ref).float().mean().item() > 0.99


def _run_all() -> None:
    for case in SEGS:
        _check(case, runtime_slots=case in ("mixed", "odd"), fast=True)
    _check("video", runtime_slots=True, fast=False)
    for case in MSEGS:
        _check_moe(case, runtime_mi=case in ("mixed", "odd"), fast=True)
    _check_moe("video", runtime_mi=True, fast=False)


@pytest.mark.parametrize("lnc", ["1", "2"])
def test_dense_kernels_simulated(lnc):
    env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=lnc)
    code = "import tests.unit.backends.test_magi2_dense_mlp as t; t._run_all(); print('DENSE_OK')"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    p = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=900)
    assert "DENSE_OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
