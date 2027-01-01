"""Torch reference for the routed experts of a mixture-of-experts layer (LLaDA2 / Ling style).

The numerical oracle (CPU backend), and what a backend's own kernel is compared with. Static shapes: every local expert runs on every
token and its output is weighted by the (mostly zero) routing weight, so one compiled graph serves
any routing. At small token counts (block diffusion decodes 32 tokens per request per step) this
reads about the same expert weights as a sparse gather, because most experts are hit anyway.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def moe_prepare(w_gate, w_up, w_down, *, expert_offset: int):
    """Backend-specific expert weights for moe_experts(prepared=...); the reference needs none."""
    del w_gate, w_up, w_down, expert_offset
    return None


def moe_experts(
    x,
    idx,
    weights,
    w_gate,
    w_up,
    w_down,
    *,
    expert_offset: int,
    num_experts: int,
    chunk: int = 128,
    prepared=None,
):
    """Rank-local routed-expert output.

    x: (T, H) activations; idx: (T, K) global expert ids; weights: (T, K) fp32 routing weights.
    w_gate, w_up: (E_l, I, H) and w_down: (E_l, H, I) are this rank's experts, the global ids
    [expert_offset, expert_offset + E_l). Each expert computes down(silu(gate(x)) * up(x)) in the
    activation dtype; the outputs are scaled by the routing weights and summed in fp32 (chunks of
    `chunk` tokens bound the (E_l, chunk, I) intermediates).

    Returns the (T, H) fp32 partial sum over this rank's experts; the caller all-reduces it.
    `prepared` (from moe_prepare) is ignored here; kernel backends use it.
    """
    del prepared
    t = x.shape[0]
    e_local = w_gate.shape[0]
    dense_w = torch.zeros(t, num_experts, dtype=torch.float32, device=x.device)
    dense_w.scatter_(1, idx, weights.float())
    dense_w = dense_w[:, expert_offset : expert_offset + e_local]
    outs = []
    for s in range(0, t, chunk):
        xc = x[s : s + chunk].unsqueeze(0)  # (1, Tc, H)
        g = torch.matmul(xc, w_gate.transpose(1, 2))  # (E_l, Tc, I)
        u = torch.matmul(xc, w_up.transpose(1, 2))
        y = torch.matmul(F.silu(g) * u, w_down.transpose(1, 2))  # (E_l, Tc, H)
        outs.append(torch.einsum("te,eth->th", dense_w[s : s + chunk], y.float()))
    return torch.cat(outs, dim=0)


__all__ = ["moe_experts", "moe_prepare"]
