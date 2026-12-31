"""MAGI-2 attention block: torch CPU reference semantics, weight packing, and NKI simulator parity
(multi-rank CPU simulation of the giga sub-kernel; no device)."""

import math
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from difflet.backends.cpu.ops_impl.magi2_attention import (  # noqa: E402
    logit_bound,
    magi2_attention_block_reference,
)
from difflet.backends.neuron.ops_impl.magi2_attn_pack import attn_slots, pack_attn  # noqa: E402


def _case(S, HID, CP, mode, seed=0, gscale=0.3, sink_shift=0.0):
    g = torch.Generator().manual_seed(seed)
    H = HID // 128
    N = S * CP
    NS, L = 4, 2
    v_end, a_end, t_end = N // 2 + 37, N // 2 + 187, N - 70
    xn = torch.randn(N, HID, generator=g).to(torch.bfloat16)
    xn[t_end:] = 0
    wqkv = [(torch.randn(3 * HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wg = [(torch.randn(H, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wo = [(torch.randn(HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    qn = [torch.randn(128, generator=g) * gscale for _ in range(NS)]
    kn = [torch.randn(128, generator=g) * gscale for _ in range(NS)]
    sinks = torch.randn(L, H, generator=g) * 2 + sink_shift
    ang = torch.arange(N, dtype=torch.float32)[:, None] * (100.0 ** (-torch.arange(48) / 48))[None, :] * 0.37
    cos, sin = torch.cos(ang), torch.sin(ang)
    layer, slots = (0, (0, 1, 2)) if mode == "mm" else (1, (3, 3, 3))
    sel = list(slots) if mode == "mm" else [slots[0]]
    ref = magi2_attention_block_reference(
        xn, [wqkv[s] for s in sel], [wg[s] for s in sel], [wo[s] for s in sel], [qn[s] for s in sel],
        [kn[s] for s in sel], sinks[layer], cos, sin, (v_end, a_end, t_end))
    return dict(N=N, S=S, HID=HID, CP=CP, xn=xn, wqkv=wqkv, wg=wg, wo=wo, qn=qn, kn=kn, sinks=sinks, cos=cos,
                sin=sin, seg=(v_end, a_end, t_end), layer=layer, slots=slots, ref=ref)


# ---------------------------------------------------------------------------------------------------------------
# reference semantics


def test_reference_matches_naive_dense_attention():
    c = _case(64, 256, 2, "single", sink_shift=3.0)
    out, it = magi2_attention_block_reference(
        c["xn"], [c["wqkv"][3]], [c["wg"][3]], [c["wo"][3]], [c["qn"][3]], [c["kn"][3]], c["sinks"][1], c["cos"],
        c["sin"], c["seg"], return_intermediates=True)
    q, k, v, gt = it["q"].double(), it["k"].double(), it["v"].double(), it["g"].double()
    kv = c["seg"][2]
    s = torch.einsum("qhd,khd->hqk", q, k[:kv]) / math.sqrt(128)
    sink = c["sinks"][1].double()[:, None, None].expand(-1, s.shape[1], 1)
    p = torch.softmax(torch.cat([s, sink], -1), -1)[..., :kv]
    a = torch.einsum("hqk,khd->qhd", p, v[:kv])
    o = (a * torch.sigmoid(gt)[:, :, None]).reshape(c["N"], -1)
    naive = o @ c["wo"][3].double().t()
    torch.testing.assert_close(out.double(), naive, atol=3e-3, rtol=3e-2)


def test_logit_bound_holds():
    c = _case(64, 256, 2, "mm", gscale=1.0)
    _, it = magi2_attention_block_reference(
        c["xn"], [c["wqkv"][m] for m in range(3)], [c["wg"][m] for m in range(3)], [c["wo"][m] for m in range(3)],
        [c["qn"][m] for m in range(3)], [c["kn"][m] for m in range(3)], c["sinks"][0], c["cos"], c["sin"], c["seg"],
        return_intermediates=True)
    s = torch.einsum("qhd,khd->hqk", it["q"].float(), it["k"].float()) / math.sqrt(128)
    bound = logit_bound([c["qn"][m] for m in range(3)], [c["kn"][m] for m in range(3)])
    assert s.abs().max() <= 1.01 * bound


def test_pack_attn_slots_and_layout():
    hid, nh = 3072, 24
    g = torch.Generator().manual_seed(0)
    ck = {}
    for layer in range(40):
        nm = 3 if layer in (0, 1, 38, 39) else 1
        pre = f"block.layers.{layer}.attention."
        # small integer-coded tensors so transposes / blocks are checkable without big memory
        ck[pre + "linear_qkv.weight"] = torch.full((nm * 3 * hid, hid), float(layer), dtype=torch.bfloat16)
        ck[pre + "linear_g.weight"] = torch.randn(nm * nh, hid, generator=g).to(torch.bfloat16)
        ck[pre + "linear_proj.weight"] = torch.full((nm * hid, hid), float(-layer), dtype=torch.bfloat16)
        ck[pre + "q_norm.weight"] = torch.randn(nm * 128, generator=g) * 0.1
        ck[pre + "k_norm.weight"] = torch.randn(nm * 128, generator=g) * 0.1
        ck[pre + "sinks"] = torch.randn(1, nh, generator=g)
    out = pack_attn(ck.__getitem__)
    assert out["attn_wqkv"].shape == (48, hid, 3 * hid) and out["attn_wo"].shape == (48, hid, hid)
    assert out["attn_wg"].shape == (48, hid, nh) and out["attn_shift"].shape == (40, nh)
    assert attn_slots(0) == (0, 1, 2) and attn_slots(39) == (9, 10, 11) and attn_slots(5) == (15, 15, 15)
    assert float(out["attn_wqkv"][15, 0, 0]) == 5.0 and float(out["attn_wo"][11, 7, 3]) == -39.0
    wg38 = ck["block.layers.38.attention.linear_g.weight"]
    torch.testing.assert_close(out["attn_wg"][7], wg38[24:48].t())
    qn = ck["block.layers.38.attention.q_norm.weight"].view(3, 128) + 1
    torch.testing.assert_close(out["attn_qgain"][8], qn[2])
    kn = ck["block.layers.38.attention.k_norm.weight"].view(3, 128) + 1
    exp = 1.01 * math.sqrt(128) * float(qn.abs().max()) * float(kn.abs().max())
    assert abs(float(out["attn_shift"][38, 0]) - exp) < 1e-4


# ---------------------------------------------------------------------------------------------------------------
# NKI simulator parity


nki = pytest.importorskip("nki")


def _run_sim(c, lnc, dynamic):
    import ml_dtypes

    from difflet.backends.neuron.ops_impl import magi2_attn_block as K

    bf = ml_dtypes.bfloat16
    S, HID, CP, N = c["S"], c["HID"], c["CP"], c["N"]
    H = HID // 128
    cfg = K.AttnCfg(S=S, HID=HID, CP=CP, n_layers=2, n_slots=4)
    attn_wqkv = np.stack([w.t().float().numpy() for w in c["wqkv"]]).astype(bf)
    attn_wg = np.stack([w.t().float().numpy() for w in c["wg"]]).astype(bf)
    attn_wo = np.stack([w.t().float().numpy() for w in c["wo"]]).astype(bf)
    qg = np.stack([(w + 1).numpy() for w in c["qn"]]).astype(np.float32)
    kg = np.stack([(w + 1).numpy() for w in c["kn"]]).astype(np.float32)
    shift = np.zeros((2, H), np.float32)
    shift[0] = 1.01 * logit_bound(c["qn"][:3], c["kn"][:3])
    shift[1] = 1.01 * logit_bound([c["qn"][3]], [c["kn"][3]])
    rope = torch.cat([c["sin"], c["cos"]], -1).numpy().astype(np.float32)
    v_end, a_end, t_end = c["seg"]
    row_mod = np.full((N, 1), 3, np.int32)
    row_mod[:v_end], row_mod[v_end:a_end], row_mod[a_end:t_end] = 0, 1, 2
    per_rank = []
    for r in range(CP):
        sl, lo = slice(r * S, (r + 1) * S), r * S
        seg = np.array([[min(max(b - lo, 0), S) for b in c["seg"]] + [t_end]], np.int32)
        args = (c["xn"][sl].float().numpy().astype(bf), rope[sl], seg, row_mod[sl], attn_wqkv, attn_wg, attn_wo,
                qg, kg, c["sinks"].numpy().astype(np.float32), shift, np.array([[c["layer"], *c["slots"]]], np.int32))
        per_rank.append((args, {}))
    kern = K.make_test_kernel(cfg, c["layer"], c["slots"], list(range(CP)), dynamic_lref=dynamic)
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
    old = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    try:
        outs = nki.multi_rank_simulate(kern, world_size=CP, per_rank_inputs=per_rank)
    finally:
        if old is None:
            os.environ.pop("NEURON_LOGICAL_NC_CONFIG")
        else:
            os.environ["NEURON_LOGICAL_NC_CONFIG"] = old
    return np.concatenate([np.asarray(o).astype(np.float32) for o in outs], 0)


@pytest.mark.parametrize("mode,lnc,dynamic,sink_shift", [
    ("single", 1, False, 0.0),
    ("mm", 2, False, 0.0),
    ("single", 2, True, 6.0),  # large sinks: the sink term dominates the denominator
    ("mm", 2, True, 0.0),
])
def test_block_simulator_parity(mode, lnc, dynamic, sink_shift):
    c = _case(384, 1024, 2, mode, sink_shift=sink_shift)
    out = _run_sim(c, lnc, dynamic)
    ref = c["ref"].float().numpy()
    t_end = c["seg"][2]
    err = np.abs(out[:t_end] - ref[:t_end])
    scale = np.abs(ref[:t_end]).mean()
    assert np.isfinite(out).all()
    assert (out[t_end:] == 0).all(), "yo pad rows must be exactly 0"
    assert err.mean() < 0.02 * scale, (err.mean(), scale)
    assert err.max() < 0.1 * np.abs(ref[:t_end]).max(), (err.max(), np.abs(ref[:t_end]).max())
