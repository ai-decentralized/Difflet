"""Install a const-max table's rows on a model's attention modules.

``layers`` is a table's "layers" mapping (``attn_constmax.json``, written by
scripts/attn_constmax/table.py): "<stack>.<block index>.<attn>" to that layer's row.
"""

from __future__ import annotations

import torch


def _rows(model, layers, stacks, attn):
    for stack in stacks:
        for i, block in enumerate(getattr(model, stack)):
            yield i, getattr(block, attn), layers[f"{stack}.{i}.{attn}"]


def install_constmax_sigma(model, layers, stacks=("transformer_blocks",), attn="attn") -> list[int]:
    """Experiment E1 (``DIFFLET_EXP_ATTN_CONSTMAX=1``, evidence at 713d53d9): each attention whose
    layer passes the table's gap rule carries its score sigma as a non-persistent [128, 1] buffer
    (a graph input, so the routed blocks share one graph) for the neuron backend's const-max
    route; the layers that fail it stay on attention_cte. Returns each routed block's index in its
    stack."""
    routed = []
    for i, module, row in _rows(model, layers, stacks, attn):
        if row["ok"]:
            module.register_buffer(
                "constmax_sigma", torch.full((128, 1), row["sigma"]), persistent=False
            )
            routed.append(i)
    return routed


def install_ring_constmax_ok(model, layers, stacks=("transformer_blocks",), attn="attn") -> int:
    """Ring CP: the const-max ring kernels' Cauchy-Schwarz shift can overshoot the true row maximum
    by the table's gap (hard_bound - softmax_max) and underflow; each attention carries its layer's
    ``ok`` as ``ring_constmax_ok``, and layers past the gap limit keep the running-max ring.
    Returns the number of layers kept off the const-max ring."""
    kept_off = 0
    for _, module, row in _rows(model, layers, stacks, attn):
        module.ring_constmax_ok = bool(row["ok"])
        kept_off += not module.ring_constmax_ok
    return kept_off
