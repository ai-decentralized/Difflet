"""MAGI-2 MoE router weights for the fp32-exact router logits of the MoE block (``magi2_moe_fast._route``).

The fp32 router weight of head h, G_h [256 experts, 256 d], is packed as W^T = G_h^T [d, e] split into three bf16
parts hi + mid + lo == G_h^T exactly (8 + 8 + 8 mantissa bits). x (split_linear output) is bf16, so each product
x * part is exact in fp32 and the logits come out of one fp32 PSUM chain of 6 bf16 matmuls (2 d-halves x 3 parts)
at fp32 accuracy (summation order differs from torch's einsum by ~1 ulp). Selection is top-6 on sigmoid + bias by
max8: exact ties of score + bias at the 6th value select more than 6 experts (torch.topk picks 6); with the
release's EMA biases this needs two experts of one row with bit-equal score + bias.
"""

from __future__ import annotations

import torch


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
