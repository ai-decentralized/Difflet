"""MAGI-2 routed expert FFN on TensorE (NKI 0.8, trn2), the inner piece of the MoE block's expert stage.

One expert e of a head (d_head = 256 -> 1280 gate / 1280 up -> SwiGLU7 -> 256) on NT = 128 * M rows that all
routed to e. Layouts (SBUF, partition = first axis):

  xT  [128, 2, NT]    bf16  x^T: partition = d within half k (d = 128 k + p), free = rows
  wgu [128, 2, 2560]  bf16  W_gate | W_up (checkpoint [256, 1280] each, K-major): partition = d within half k
  wd  [128, 10, 256]  bf16  W_down (checkpoint [1280, 256], K-major): partition = hidden within chunk j
  scl [128, M]        fp32  routing weight of row 128 m + p (0 for an empty slot)
  y   [128, M, 256]   fp32  out: y[p, m] = scl[p, m] * expert(x[row 128 m + p])

Pipeline: gate/up with the weights stationary and x^T moving (out h^T [hidden, NT] in PSUM); SwiGLU7 on the
fp32 PSUM values (ACT + DVE, below); h^T stored bf16; down with h^T stationary and W_down moving (out
[128 rows, 256] per row tile, rows on partitions, ready for a row scatter); the routing weight applied
in the PSUM eviction (per-partition scale on ACT).

SwiGLU7 (reference: g' = min(g, 7); g' * sigmoid(1.702 g') * (clamp(u, -7, 7) + 1), fp32):
  f(g) = g * sigmoid(1.702 g) is increasing on [-0.75, inf) and negative below, so
  f(min(g, 7)) = min(f(g), f(7)) for every g. And clamp(u, -7, 7) + 1 = clamp(u + 1, -6, 8)
  (exact: the same fp32 rounding of u + 1 inside the range, the bounds are exact).
  ACT:  fg = gelu_apprx_sigmoid(g)          (= g * sigmoid(1.702 g), from PSUM)
  ACT:  u1 = u + 1                          (from PSUM)
  DVE:  u1 = max(u1, -6) then min(., 8)     (one tensor_scalar)
  DVE:  h  = min(fg, F7) * u1 -> bf16       (one scalar_tensor_tensor)
  Variant "sigmoid" (if gelu_apprx_sigmoid is not accurate enough on device): ACT s = sigmoid(1.702 g),
  DVE fg = g * s, then as above (one more DVE op).
"""

from __future__ import annotations

import numpy as np

import nki
import nki.isa as nisa
import nki.language as nl

D_HEAD = 256
D_EXP = 1280
N_HID = D_EXP // 128  # 10 hidden chunks
# f(7) in fp32 the way the reference computes it: 7 * sigmoid(1.702 * 7) in fp32.
_g7 = np.float32(7.0)
F7 = float(np.float32(_g7 * np.float32(1.0 / (1.0 + np.exp(-np.float64(np.float32(1.702) * _g7))))))


def expert_ffn(xT, wgu, wd, scl, y, M: int, act: str = "gelu"):
    """Inline NKI: y[:, m, :] = scl[:, m] * expert(x rows of tile m), m < M (NT = 128 M <= 512).
    The hidden size comes from the operands: wgu [128, 2, 2 d_exp], wd [128, d_exp / 128, 256]."""
    NT = 128 * M
    assert NT <= 512
    n_hid = wd.shape[1]
    d_exp = 128 * n_hid
    hT = nl.ndarray((128, n_hid, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(n_hid):
        pg = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.psum)
        pu = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.psum)
        for k in range(2):
            nisa.nc_matmul(dst=pg, stationary=wgu[:, k, j * 128:(j + 1) * 128], moving=xT[:, k, :],
                           accumulate=(k > 0))
        for k in range(2):
            nisa.nc_matmul(dst=pu, stationary=wgu[:, k, d_exp + j * 128:d_exp + (j + 1) * 128], moving=xT[:, k, :],
                           accumulate=(k > 0))
        fg = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
        if act == "gelu":
            nisa.activation(dst=fg, op=nl.gelu_apprx_sigmoid, data=pg)
        else:
            s = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=s, op=nl.sigmoid, data=pg, scale=1.702)
            nisa.tensor_tensor(dst=fg, data1=pg, data2=s, op=nl.multiply)
        u1 = nl.ndarray((128, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=u1, op=nl.copy, data=pu, bias=1.0)
        nisa.tensor_scalar(dst=u1, data=u1, op0=nl.maximum, operand0=-6.0, op1=nl.minimum, operand1=8.0)
        nisa.scalar_tensor_tensor(dst=hT[:, j, :], data=fg, op0=nl.minimum, operand0=F7, op1=nl.multiply,
                                  operand1=u1)
    for m in range(M):
        py = nl.ndarray((128, D_HEAD), dtype=nl.float32, buffer=nl.psum)
        for j in range(n_hid):
            nisa.nc_matmul(dst=py, stationary=hT[:, j, m * 128:(m + 1) * 128], moving=wd[:, j, :],
                           accumulate=(j > 0))
        nisa.activation(dst=y[:, m, :], op=nl.copy, data=py, scale=scl[:, m:m + 1])


@nki.jit
def expert_ffn_entry(x, w_gate, w_up, w_down, scale, act: str = "gelu", reps: int = 1):
    """Standalone test / benchmark entry. x [NT, 256] bf16, w_gate / w_up [256, 1280] bf16, w_down [1280, 256]
    bf16, scale [NT] fp32 -> y [NT, 256] fp32 (each program computes the same; program p writes out[p]).
    reps > 1 repeats the FFN on resident data (microbenchmark)."""
    NT = x.shape[0]
    M = NT // 128
    p, n_prog = nl.program_id(0), nl.num_programs()
    out = nl.ndarray((n_prog, NT, D_HEAD), dtype=nl.float32, buffer=nl.shared_hbm)
    # x^T via PE transposes of the row tiles (identity matmul; exact for bf16)
    xr = nl.ndarray((128, M, D_HEAD), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xr, src=x.reshape((M, 128, D_HEAD)).ap(pattern=[[D_HEAD, 128], [128 * D_HEAD, M], [1, D_HEAD]]))
    xT = nl.ndarray((128, 2, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
    for m in range(M):
        for k in range(2):
            pt = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xr[:, m, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=xT[:, k, m * 128:(m + 1) * 128], src=pt)
    wgu = nl.ndarray((128, 2, 2 * D_EXP), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wgu[:, :, 0:D_EXP], src=w_gate.reshape((2, 128, D_EXP)).ap(
        pattern=[[D_EXP, 128], [128 * D_EXP, 2], [1, D_EXP]]))
    nisa.dma_copy(dst=wgu[:, :, D_EXP:], src=w_up.reshape((2, 128, D_EXP)).ap(
        pattern=[[D_EXP, 128], [128 * D_EXP, 2], [1, D_EXP]]))
    wd = nl.ndarray((128, N_HID, D_HEAD), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wd, src=w_down.reshape((N_HID, 128, D_HEAD)).ap(
        pattern=[[D_HEAD, 128], [128 * D_HEAD, N_HID], [1, D_HEAD]]))
    scl = nl.ndarray((128, M), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=scl, src=scale.reshape((M, 128)).ap(pattern=[[1, 128], [128, M]]))
    y = nl.ndarray((128, M, D_HEAD), dtype=nl.float32, buffer=nl.sbuf)
    for _ in range(reps):
        expert_ffn(xT, wgu, wd, scl, y, M, act)
    nisa.dma_copy(dst=out[p].reshape((M, 128, D_HEAD)).ap(pattern=[[D_HEAD, 128], [128 * D_HEAD, M], [1, D_HEAD]]),
                  src=y)
    return out
