"""Weight packing of the MAGI-2 attention block (giga_contract.md section 6). Torch only (no NKI import).

pack_attn(get, cfg, rank) -> {name: tensor}, `get(name)` returns a checkpoint tensor:
  attn_wqkv  [48, 3072, 9216] bf16  linear_qkv.weight [M*9216, 3072], block m, transposed (K-major)
  attn_wg    [48, 3072, 24]   bf16  linear_g.weight [M*24, 3072]
  attn_wo    [48, 3072, 3072] bf16  linear_proj.weight [M*3072, 3072]
  attn_qgain, attn_kgain [48, 128] fp32  q_norm / k_norm weight [M*128] + 1 (fp32)
  attn_sink  [40, 24] fp32    sinks [1, 24]
  attn_shift [40, 24] fp32    logit bound M_l = 1.01 * sqrt(128) * max|qgain| * max|kgain| over the layer's slots
                              (the kernel uses the global EXP_BIAS = 8; packing asserts M_l <= SHIFT_BOUND_MAX)
Slots: dense layers (0, 1, 38, 39) = d 0..3 -> slot 3d + m (m: 0 video, 1 audio, 2 text); MoE layer l -> 12 + (l - 2).
"""

from __future__ import annotations

import math

import torch

DENSE_LAYERS = (0, 1, 38, 39)
N_LAYERS = 40
N_SLOTS = 48
HEAD_DIM = 128
SHIFT_MARGIN = 1.01
# magi2_attn_block exponentiates scale*s - 8 with |scale*s| <= M_l: M_l <= 79 keeps every P in [e^-87, e^71]
SHIFT_BOUND_MAX = 79.0


def attn_slots(layer: int) -> tuple[int, int, int]:
    if layer in DENSE_LAYERS:
        d = DENSE_LAYERS.index(layer)
        return (3 * d, 3 * d + 1, 3 * d + 2)
    s = 12 + (layer - 2)
    return (s, s, s)


def pack_attn(get, cfg=None, rank: int = 0) -> dict[str, torch.Tensor]:
    hid = 3072
    heads = hid // HEAD_DIM
    wqkv = torch.empty(N_SLOTS, hid, 3 * hid, dtype=torch.bfloat16)
    wg = torch.empty(N_SLOTS, hid, heads, dtype=torch.bfloat16)
    wo = torch.empty(N_SLOTS, hid, hid, dtype=torch.bfloat16)
    qgain = torch.empty(N_SLOTS, HEAD_DIM, dtype=torch.float32)
    kgain = torch.empty(N_SLOTS, HEAD_DIM, dtype=torch.float32)
    sink = torch.empty(N_LAYERS, heads, dtype=torch.float32)
    shift = torch.empty(N_LAYERS, heads, dtype=torch.float32)
    for layer in range(N_LAYERS):
        pre = f"block.layers.{layer}.attention."
        slots = attn_slots(layer)
        nmod = 3 if layer in DENSE_LAYERS else 1
        w_qkv = get(pre + "linear_qkv.weight").to(torch.bfloat16)
        w_g = get(pre + "linear_g.weight").to(torch.bfloat16)
        w_o = get(pre + "linear_proj.weight").to(torch.bfloat16)
        qn = get(pre + "q_norm.weight").float().view(nmod, HEAD_DIM) + 1.0
        kn = get(pre + "k_norm.weight").float().view(nmod, HEAD_DIM) + 1.0
        for m in range(nmod):
            s = slots[m]
            wqkv[s] = w_qkv[m * 3 * hid:(m + 1) * 3 * hid].t()
            wg[s] = w_g[m * heads:(m + 1) * heads].t()
            wo[s] = w_o[m * hid:(m + 1) * hid].t()
            qgain[s] = qn[m]
            kgain[s] = kn[m]
        sink[layer] = get(pre + "sinks").float().view(heads)
        bound = math.sqrt(HEAD_DIM) * float(qn.abs().max()) * float(kn.abs().max())
        shift[layer] = SHIFT_MARGIN * bound
        assert SHIFT_MARGIN * bound <= SHIFT_BOUND_MAX, (
            f"layer {layer}: logit bound {SHIFT_MARGIN * bound:.1f} > {SHIFT_BOUND_MAX}: EXP_BIAS of the attention "
            "block would under/overflow")
    return dict(attn_wqkv=wqkv, attn_wg=wg, attn_wo=wo, attn_qgain=qgain, attn_kgain=kgain, attn_sink=sink,
                attn_shift=shift)
