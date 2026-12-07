"""The attention block on 16 ranks (CP-16 group), real shape, random weights. Needs 16 free LNC2 cores
(NEURON_RT_VISIBLE_CORES=0-15).

usage: dev_block.py [compile|run] [single|mm] [check]
  run: device latency of one block call (per rank); check: compare rows of ranks 0 and 15 with the CPU reference
Layout as the benchmark's cond branch: video 57,344 | audio 250 | text 8 | pad (rank 15 seg = 1664, 1914, 1922).
"""
import os
import sys
import time

import numpy as np
import ml_dtypes
import torch

sys.path.insert(0, os.path.dirname(__file__))
from nkitools import compile_only, device_bench  # noqa: E402
from difflet.backends.neuron.ops_impl import magi2_attn_block as K  # noqa: E402
from difflet.backends.cpu.ops_impl.magi2_attention import logit_bound  # noqa: E402

bf = ml_dtypes.bfloat16
S, HID, CP = 3712, 3072, 16
H = HID // 128
N = S * CP
V_END, A_END, T_END = 57344, 57594, 57602
NS, L = 4, 2


def make_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    xn = torch.randn(N, HID, generator=g).to(torch.bfloat16)
    xn[T_END:] = 0
    wqkv = [(torch.randn(3 * HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wg = [(torch.randn(H, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    wo = [(torch.randn(HID, HID, generator=g) * HID ** -0.5).to(torch.bfloat16) for _ in range(NS)]
    qn = [torch.randn(128, generator=g) * 0.3 for _ in range(NS)]
    kn = [torch.randn(128, generator=g) * 0.3 for _ in range(NS)]
    sinks = torch.randn(L, H, generator=g) * 2
    ang = torch.arange(N, dtype=torch.float32)[:, None] * (1000.0 ** (-torch.arange(48) / 48))[None, :]
    cos, sin = torch.cos(ang), torch.sin(ang)
    return dict(xn=xn, wqkv=wqkv, wg=wg, wo=wo, qn=qn, kn=kn, sinks=sinks, cos=cos, sin=sin)


def per_rank_args(c, layer, slots):
    attn_wqkv = np.stack([w.t().float().numpy() for w in c["wqkv"]]).astype(bf)
    attn_wg = np.stack([w.t().float().numpy() for w in c["wg"]]).astype(bf)
    attn_wo = np.stack([w.t().float().numpy() for w in c["wo"]]).astype(bf)
    qg = np.stack([(w + 1).numpy() for w in c["qn"]]).astype(np.float32)
    kg = np.stack([(w + 1).numpy() for w in c["kn"]]).astype(np.float32)
    shift = np.zeros((L, H), np.float32)
    shift[0] = 1.01 * logit_bound(c["qn"][:3], c["kn"][:3])
    shift[1] = 1.01 * logit_bound([c["qn"][3]], [c["kn"][3]])
    rope = torch.cat([c["sin"], c["cos"]], -1).numpy().astype(np.float32)
    row_mod = np.full((N, 1), 3, np.int32)
    row_mod[:V_END], row_mod[V_END:A_END], row_mod[A_END:T_END] = 0, 1, 2
    out = []
    for r in range(CP):
        sl, lo = slice(r * S, (r + 1) * S), r * S
        seg = np.array([[min(max(b - lo, 0), S) for b in (V_END, A_END, T_END)] + [T_END]], np.int32)
        out.append((c["xn"][sl].float().numpy().astype(bf), rope[sl], seg, row_mod[sl], attn_wqkv, attn_wg, attn_wo,
                    qg, kg, c["sinks"].numpy().astype(np.float32), shift,
                    np.array([[layer, *slots]], np.int32)))
    return out


def reference_rows(c, layer, slots, rows):
    """fp32-matmul reference (bf16 rounding like the model) for the given global query rows."""
    torch.set_num_threads(min(96, os.cpu_count()))
    sel = list(slots) if len(set(slots)) > 1 else [slots[0]]
    mod = torch.full((N,), 2, dtype=torch.long)
    mod[:V_END], mod[V_END:A_END] = 0, 1
    xf = c["xn"].float()

    def lin(x, ws, m):
        if len(ws) == 1:
            return (x @ ws[0].float().t()).to(torch.bfloat16)
        out = torch.empty(x.shape[0], ws[0].shape[0], dtype=torch.bfloat16)
        for i, w in enumerate(ws):
            s = m == i
            if s.any():
                out[s] = (x[s] @ w.float().t()).to(torch.bfloat16)
        return out

    qkv = lin(xf, [c["wqkv"][s] for s in sel], mod)
    q, k, v = qkv.split(HID, -1)

    def normrope(x, ws, m):
        x = x.float().reshape(-1, H, 128)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        gtab = torch.stack([w + 1 for w in ws])[m if len(ws) > 1 else torch.zeros_like(m)]
        x = x * gtab[:, None, :]
        cs = torch.cat([c["cos"], c["cos"]], -1)[:, None, :]
        sn = torch.cat([c["sin"], c["sin"]], -1)[:, None, :]
        x1, x2 = x[..., :48], x[..., 48:96]
        rot = torch.cat([-x2, x1], -1)
        return torch.cat([x[..., :96] * cs + rot * sn, x[..., 96:]], -1).to(torch.bfloat16)

    rows_t = torch.tensor(rows)
    qa = normrope(q, [c["qn"][s] for s in sel], mod)[rows_t].float()
    ka = normrope(k, [c["kn"][s] for s in sel], mod)[:T_END].float()
    va = v.reshape(-1, H, 128)[:T_END].float()
    s_ = torch.einsum("qhd,khd->hqk", qa, ka) / 128 ** 0.5
    sk = c["sinks"][layer][:, None, None].expand(-1, len(rows), 1)
    p_ = torch.softmax(torch.cat([s_, sk], -1), -1)[..., :T_END]
    a = torch.einsum("hqk,khd->qhd", p_, va).to(torch.bfloat16)
    gt = lin(xf[rows_t], [c["wg"][s] for s in sel], mod[rows_t])
    o = (a * torch.sigmoid(gt)[:, :, None]).reshape(len(rows), HID).to(torch.bfloat16)
    return lin(o.float(), [c["wo"][s] for s in sel], mod[rows_t]).float()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "compile"
    kind = sys.argv[2] if len(sys.argv) > 2 else "single"
    check = len(sys.argv) > 3 and sys.argv[3] == "check"
    layer, slots = (0, (0, 1, 2)) if kind == "mm" else (1, (3, 3, 3))
    cfg = K.AttnCfg(S=S, HID=HID, CP=CP, n_layers=L, n_slots=NS)
    kern = K.make_test_kernel(cfg, layer, slots, list(range(CP)), dynamic_lref=True)
    t0 = time.time()
    c = make_inputs()
    args = per_rank_args(c, layer, slots)
    print(f"inputs {time.time() - t0:.1f}s", flush=True)
    if mode == "compile":
        r = compile_only(kern, *args[0], lnc=2)
        print({kk: r.get(kk) for kk in ("trace_mlir_s", "neff_s", "neff_error", "neff_bytes")})
        return
    assert os.environ.get("NEURON_RT_VISIBLE_CORES"), "set NEURON_RT_VISIBLE_CORES to 16 free cores"
    r = device_bench(kern, args, lnc=2, warmup=2, iters=5, artifacts_dir=os.environ.get("ART_DIR") or None)
    print(kind, "block latency per rank (ms):", r["lat_ms"], "max", max(r["lat_ms"]), "compile", r["compile_s"],
          flush=True)
    if check:
        for rank, local in ((0, list(range(0, 128)) + list(range(1800, 1920)) + list(range(3600, 3712))),
                            (15, list(range(1600, 1922)))):
            out = np.asarray(list(r["outputs"][rank].values())[0]).astype(np.float32)
            ref = reference_rows(c, layer, slots, [rank * S + i for i in local]).numpy()
            err = np.abs(out[local] - ref)
            print(f"rank {rank} rows: max abs err {err.max():.4g} mean {err.mean():.4g} "
                  f"ref mean abs {np.abs(ref).mean():.4g}", flush=True)


if __name__ == "__main__":
    main()
