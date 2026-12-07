"""MAGI-2 MoE router on one rank's rows (NKI 0.8, trn2): fp32-exact logits, sigmoid scores, top-6 selection on
scores + expert_bias_ema, L1-normalised unbiased scores x 4.9 (``reference.route``).

Logits: the fp32 router weight of head h, G_h [256 experts, 256 d], is packed as W^T = G_h^T [d, e] split into
three bf16 parts hi + mid + lo == G_h^T exactly (8 + 8 + 8 mantissa bits). x (split_linear output) is bf16, so
each product x * part is exact in fp32 and the logits come out of one fp32 PSUM chain of 6 bf16 matmuls
(2 d-halves x 3 parts) at fp32 accuracy (summation order differs from torch's einsum by ~1 ulp).

Per 128-row tile and head:
  s    = sigmoid(logits)                                (ACT, PSUM -> SBUF fp32)
  sel  = s + bias                                       (DVE)
  top8 = max8(sel); thr = top8[:, 5]                    (DVE)
  wsel = (sel >= thr) * s, wsum = sum(wsel)             (DVE, one scalar_tensor_tensor with reduce)
  w    = wsel * (1 / max(wsum, 1e-12)) * 4.9            (DVE) -> dense bf16 [128, 256] (the reference rounds
                                                          the routing weight to bf16 before its multiply)
  idx8 / w8: the selected (expert, weight) pairs, duplicate-safe (max8 + nc_match_replace8 on w), weight
  descending; slots 6, 7 hold weight 0.
Exact ties of sel at the 6th value select more than 6 experts (torch.topk picks 6); with the release's
EMA biases this needs two experts of one row with bit-equal score + bias.

Layouts: xsT [128, 2, NR] bf16 (x^T of one head: partition = d within half), g [128, 2, 768] bf16 (the head's
packed router, partition = d within half), bias_b [128, 256] fp32 (the head's bias on every partition).
"""

from __future__ import annotations

import torch

import nki
import nki.isa as nisa
import nki.language as nl

E = 256  # experts per head
TOP_K = 6
ROUTE_SCALE = 4.9
EPS = 1e-12


def pack_router(gate: torch.Tensor, heads: int = 12) -> torch.Tensor:
    """gate [heads * 256, 256] fp32 (checkpoint moe_mlp.gate) -> [heads, 256 (d), 3 * 256] bf16 = hi | mid | lo of
    each head's W^T; hi + mid + lo == W^T exactly in fp32."""
    g = gate.float().view(heads, gate.shape[0] // heads, -1).transpose(1, 2).contiguous()  # [h, d, e]
    hi = g.to(torch.bfloat16)
    r1 = g - hi.float()
    mid = r1.to(torch.bfloat16)
    lo = (r1 - mid.float()).to(torch.bfloat16)
    assert torch.equal(hi.float() + mid.float() + lo.float(), g)
    return torch.cat([hi, mid, lo], dim=-1)


def route_tile(xsT, g, bias_b, r0: int, w_dense, idx8, w8):
    """Inline NKI: route rows [r0, r0 + 128) of xsT. Outputs (SBUF): w_dense [128, 256] bf16, idx8 [128, 8] uint32,
    w8 [128, 8] fp32."""
    ps = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.psum)
    n = 0
    for k in range(2):
        for part in range(3):
            nisa.nc_matmul(dst=ps, stationary=xsT[:, k, r0:r0 + 128], moving=g[:, k, part * E:(part + 1) * E],
                           accumulate=(n > 0))
            n += 1
    s = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=s, op=nl.sigmoid, data=ps)
    sel = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sel, data1=s, data2=bias_b, op=nl.add)
    top8 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=sel)
    wsel = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
    wsum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=wsel, data=sel, op0=nl.greater_equal, operand0=top8[:, TOP_K - 1:TOP_K],
                              op1=nl.multiply, operand1=s, reduce_op=nl.add, reduce_res=wsum)
    nisa.tensor_scalar(dst=wsum, data=wsum, op0=nl.maximum, operand0=EPS)
    rsum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rsum, data=wsum)  # tensor_scalar has no divide; s * (1 / sum) is within 1 ulp of s / sum
    w = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=w, data=wsel, op0=nl.multiply, operand0=rsum, op1=nl.multiply, operand1=ROUTE_SCALE)
    nisa.tensor_copy(dst=w_dense, src=w)
    nisa.max8(dst=w8, src=w)
    scratch = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.nc_match_replace8(dst=scratch, data=w, vals=w8, imm=-1.0, dst_idx=idx8)


@nki.jit
def router_entry(xs, g_packed, bias):
    """Standalone test entry. xs [NR, heads * 256] bf16 (NR multiple of 128), g_packed [heads, 256, 768] bf16,
    bias [heads * 256] fp32 -> (w_dense [NR, heads * 256] bf16, idx8 [NR, heads, 8] uint32, w8 [NR, heads, 8] fp32).
    Program p routes row tiles p, p + 2, ..."""
    NR, HD = xs.shape
    heads = HD // E
    T = NR // 128
    p, n_prog = nl.program_id(0), nl.num_programs()
    w_out = nl.ndarray((NR, HD), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    i_out = nl.ndarray((NR, heads, 8), dtype=nl.uint32, buffer=nl.shared_hbm)
    v_out = nl.ndarray((NR, heads, 8), dtype=nl.float32, buffer=nl.shared_hbm)
    for h in range(heads):
        g = nl.ndarray((128, 2, 3 * E), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=g, src=g_packed[h].reshape((2, 128, 3 * E)).ap(
            pattern=[[3 * E, 128], [128 * 3 * E, 2], [1, 3 * E]]))
        bias_b = nl.ndarray((128, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=bias_b, src=bias.ap(pattern=[[0, 128], [1, E]], offset=h * E))
        for t in range(p, T, n_prog):
            xr = nl.ndarray((128, E), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=xr, src=xs[t * 128:(t + 1) * 128, h * E:(h + 1) * E])
            xsT = nl.ndarray((128, 2, 128), dtype=nl.bfloat16, buffer=nl.sbuf)
            for k in range(2):
                pt = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=xr[:, k * 128:(k + 1) * 128])
                nisa.tensor_copy(dst=xsT[:, k, :], src=pt)
            wd = nl.ndarray((128, E), dtype=nl.bfloat16, buffer=nl.sbuf)
            i8 = nl.ndarray((128, 8), dtype=nl.uint32, buffer=nl.sbuf)
            w8 = nl.ndarray((128, 8), dtype=nl.float32, buffer=nl.sbuf)
            route_tile(xsT, g, bias_b, 0, wd, i8, w8)
            nisa.dma_copy(dst=w_out[t * 128:(t + 1) * 128, h * E:(h + 1) * E], src=wd)
            nisa.dma_copy(dst=i_out[t * 128:(t + 1) * 128, h, :], src=i8)
            nisa.dma_copy(dst=v_out[t * 128:(t + 1) * 128, h, :], src=w8)
    return w_out, i_out, v_out
