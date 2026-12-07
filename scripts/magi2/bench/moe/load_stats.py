"""Per-expert / per-rank routed load of MAGI-2 MoE layers under SYNTHETIC inputs.

Inputs are synthetic (no real activations yet): h ~ N(0,1) tokens (iid, or clustered to mimic
spatial correlation), RMS-normed with the layer's video pre_norm gain, then the layer's real
split_linear. Routing uses the real router (gate, expert_bias_ema): sigmoid, top-6 on
(sigmoid + bias), per (token, head).

Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python load_stats.py [--tokens N] [--mode iid|cluster]
"""
import os
import argparse
import json

import torch
from safetensors import safe_open

CKPT = os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "preview")
H, E, D, K = 12, 256, 256, 6
RANKS = 32
EPR = H * E // RANKS  # 96


def load(keys):
    wm = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
    out = {}
    for k in keys:
        with safe_open(f"{CKPT}/{wm[k]}", "pt") as f:
            out[k] = f.get_tensor(k)
    return out


def route_counts(x, gate, bias):
    """x [N, 3072] fp32 -> counts [3072] flat-expert assignment counts."""
    n = x.shape[0]
    xh = x.view(n, H, D).transpose(0, 1)  # [H, N, D]
    g = gate.view(H, E, D)
    logits = torch.einsum("hnd,hed->hne", xh, g)
    scores = torch.sigmoid(logits)
    sel = scores + bias.view(H, 1, E)
    idx = torch.topk(sel, K, dim=-1).indices  # [H, N, K]
    flat = (idx + torch.arange(H).view(H, 1, 1) * E).reshape(-1)
    return torch.bincount(flat, minlength=H * E)


def synth(n, mode, gen):
    if mode == "iid":
        return torch.randn(n, 3072, generator=gen)
    # clustered: 256 centers, each token = center + 0.5 noise; centers drawn with Zipf-ish weights
    c = torch.randn(256, 3072, generator=gen)
    w = 1.0 / torch.arange(1, 257).float()
    which = torch.multinomial(w / w.sum(), n, replacement=True, generator=gen)
    return c[which] + 0.5 * torch.randn(n, 3072, generator=gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--mode", default="iid")
    ap.add_argument("--layers", default="2-37")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    gen = torch.Generator().manual_seed(0)
    torch.set_num_threads(32)
    rows = []
    allc = {}
    for layer in range(lo, hi + 1):
        p = f"block.layers.{layer}.mlp."
        w = load([p + "moe_mlp.gate", p + "moe_mlp.router.expert_bias_ema", p + "pre_norm.weight",
                  p + "split_linear.weight"])
        gate = w[p + "moe_mlp.gate"].float()
        bias = w[p + "moe_mlp.router.expert_bias_ema"].float()
        gain = w[p + "pre_norm.weight"].float().view(3, 3072)[0] + 1.0  # video modality
        wsplit = w[p + "split_linear.weight"].float()
        h = synth(a.tokens, a.mode, gen)
        hn = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6) * gain
        x = (hn.bfloat16().float() @ wsplit.T).bfloat16().float()
        c = route_counts(x, gate, bias).double()
        allc[layer] = c
        mean_e = a.tokens * K / E
        per_rank = c.view(RANKS, EPR).sum(1)
        mean_r = per_rank.mean()
        tiles = torch.ceil(c / 128).view(RANKS, EPR).sum(1)
        ideal_tiles = per_rank / 128
        rows.append(dict(
            layer=layer, exp_max=float(c.max() / mean_e), exp_p99=float(c.quantile(0.99) / mean_e),
            exp_zero=int((c == 0).sum()), rank_max=float(per_rank.max() / mean_r),
            rank_min=float(per_rank.min() / mean_r), tile_pad=float(tiles.sum() / ideal_tiles.sum()),
            bias_std=float(bias.std()), xrms=float(x.square().mean().sqrt())))
        r = rows[-1]
        print(f"L{layer:2d} expert max/mean {r['exp_max']:.2f} p99 {r['exp_p99']:.2f} zero {r['exp_zero']:4d} | "
              f"rank max/mean {r['rank_max']:.3f} min {r['rank_min']:.3f} | tilepad {r['tile_pad']:.3f} | "
              f"bias std {r['bias_std']:.3g} x rms {r['xrms']:.3f}", flush=True)
    rm = [r["rank_max"] for r in rows]
    print(f"rank max/mean over layers: mean {sum(rm)/len(rm):.3f} worst {max(rm):.3f}")
    if a.out:
        torch.save(dict(rows=rows, counts=allc, tokens=a.tokens, mode=a.mode), a.out)


if __name__ == "__main__":
    main()
