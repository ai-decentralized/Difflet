"""Simulator parity of the attention block (multi-rank, LNC1/LNC2) against the torch CPU reference.

usage: sim_block.py S HID CP [mm|single] [seed]
"""
import os
import sys
import time

import numpy as np
import torch
import ml_dtypes

import nki

from difflet.backends.cpu.ops_impl.magi2_attention import magi2_attention_block_reference, logit_bound
from difflet.backends.neuron.ops_impl import magi2_attn_block as K

bf = ml_dtypes.bfloat16


def make_case(S, HID, CP, mode, seed=0, gscale=0.3):
    g = torch.Generator().manual_seed(seed)
    H = HID // 128
    N = S * CP
    NS = 4  # slots: 0,1,2 = a multimodal layer, 3 = a single-modality layer
    L = 2
    # segments: video | audio | text | pad over the whole branch (boundaries inside tiles, some at rank edges)
    v_end = N // 2 + 37
    a_end = v_end + 150
    t_end = N - 70
    xn = torch.randn(N, HID, generator=g).to(torch.bfloat16)
    xn[t_end:] = 0
    wqkv = [(torch.randn(3 * HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wg = [(torch.randn(H, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wo = [(torch.randn(HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    qn = [torch.randn(128, generator=g) * gscale for _ in range(NS)]
    kn = [torch.randn(128, generator=g) * gscale for _ in range(NS)]
    sinks = torch.randn(L, H, generator=g) * 2
    pos = torch.arange(N, dtype=torch.float32)[:, None]
    freqs = 1.0 / (100.0 ** (torch.arange(48, dtype=torch.float32) / 48))
    ang = pos * freqs[None, :] * 0.37
    cos, sin = torch.cos(ang), torch.sin(ang)
    if mode == "mm":
        layer, slots = 0, (0, 1, 2)
    else:
        layer, slots = 1, (3, 3, 3)
    sel = [slots[0]] if mode != "mm" else list(slots)
    ref = magi2_attention_block_reference(
        xn, [wqkv[s] for s in sel], [wg[s] for s in sel], [wo[s] for s in sel], [qn[s] for s in sel],
        [kn[s] for s in sel], sinks[layer], cos, sin, (v_end, a_end, t_end))
    # packed weights (K-major), gains w+1, per-layer shift
    attn_wqkv = np.stack([w.t().contiguous().float().numpy() for w in wqkv]).astype(bf)
    attn_wg = np.stack([w.t().contiguous().float().numpy() for w in wg]).astype(bf)
    attn_wo = np.stack([w.t().contiguous().float().numpy() for w in wo]).astype(bf)
    attn_qgain = np.stack([(w + 1).numpy() for w in qn]).astype(np.float32)
    attn_kgain = np.stack([(w + 1).numpy() for w in kn]).astype(np.float32)
    attn_sink = sinks.numpy().astype(np.float32)
    shift = np.zeros((L, H), np.float32)
    shift[0] = 1.01 * logit_bound([qn[s] for s in (0, 1, 2)], [kn[s] for s in (0, 1, 2)])
    shift[1] = 1.01 * logit_bound([qn[3]], [kn[3]])
    rope = torch.cat([sin, cos], -1).numpy().astype(np.float32)
    row_mod = np.full((N, 1), 3, np.int32)
    row_mod[:v_end] = 0
    row_mod[v_end:a_end] = 1
    row_mod[a_end:t_end] = 2
    per_rank = []
    for r in range(CP):
        sl = slice(r * S, (r + 1) * S)
        lo = r * S
        seg = np.array([[min(max(b - lo, 0), S) for b in (v_end, a_end, t_end)] + [t_end]], np.int32)
        lref_tab = np.array([[layer, *slots]], np.int32)
        args = (xn[sl].float().numpy().astype(bf), rope[sl], seg, row_mod[sl], attn_wqkv, attn_wg, attn_wo,
                attn_qgain, attn_kgain, attn_sink, shift, lref_tab)
        per_rank.append((args, {}))
    return per_rank, ref, (layer, slots), t_end


def main():
    S, HID, CP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "single"
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    cfg = K.AttnCfg(S=S, HID=HID, CP=CP, n_layers=2, n_slots=4)
    per_rank, ref, (layer, slots), t_end = make_case(S, HID, CP, mode, seed)
    kern = K.make_test_kernel(cfg, layer, slots, list(range(CP)), dynamic_lref=os.environ.get("DYN", "0") == "1")
    t0 = time.time()
    outs = nki.multi_rank_simulate(kern, world_size=CP, per_rank_inputs=per_rank)
    dt = time.time() - t0
    out = np.concatenate([np.asarray(o).astype(np.float32) for o in outs], 0)
    refn = ref.float().numpy()
    v = slice(0, t_end)
    err = np.abs(out[v] - refn[v])
    print(f"S={S} HID={HID} CP={CP} mode={mode} DYN={os.environ.get('DYN', '0')} LNC={os.environ.get('NEURON_LOGICAL_NC_CONFIG')} sim {dt:.1f}s")
    print("  max abs err", err.max(), "rel to max", err.max() / np.abs(refn[v]).max(), "mean abs err", err.mean(),
          "ref mean abs", np.abs(refn[v]).mean())
    print("  finite pad rows:", np.isfinite(out[t_end:]).all())
    bad = np.argwhere(err > 0.05 * np.abs(refn[v]).max())
    if len(bad):
        print("  worst rows", np.unique(bad[:, 0])[:20])


if __name__ == "__main__":
    main()
