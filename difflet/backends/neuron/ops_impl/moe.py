"""Routed experts on the native Neuron backend.

Two paths, same math (every local expert on every token, outputs scaled by the routing weights
after the expert and summed):

* nkilib's moe_tkg all-expert kernel, used whenever moe_prepare built its weight layout: gate_up
  (E_l, H, 2, I), down (E_l, I, H) and the rank id. It sums the experts in bf16 (the reference
  sums in fp32).
* the shared torch reference, for eager numerical checks. Do not compile it for generation: at
  several LLaDA2.0-mini shapes the compiler-lowered version returned wrong tokens without an error
  (neuronx-cc 2.28), and where it was right it was slower than the kernel.
"""

from __future__ import annotations

import torch

from difflet.backends._torch_megatron.moe import moe_experts as _reference


def _have_nkilib() -> bool:
    try:
        import nkilib.core.moe.moe_tkg.moe_tkg  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def moe_prepare(w_gate, w_up, w_down, *, expert_offset: int):
    """Kernel-layout expert weights (on the weights' device), or None when nkilib is missing."""
    if not _have_nkilib():
        return None
    e_local = w_gate.shape[0]
    with torch.no_grad():
        gate_up = torch.stack([w_gate.transpose(1, 2), w_up.transpose(1, 2)], dim=2).contiguous()
        down = w_down.transpose(1, 2).contiguous()
    rank = torch.full((1, 1), expert_offset // e_local, dtype=torch.int32, device=w_gate.device)
    return {"gate_up": gate_up, "down": down, "rank": rank}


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
    if prepared is None:
        return _reference(
            x,
            idx,
            weights,
            w_gate,
            w_up,
            w_down,
            expert_offset=expert_offset,
            num_experts=num_experts,
            chunk=chunk,
        )
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    aff = torch.zeros(x.shape[0], num_experts, dtype=torch.float32, device=x.device)
    aff.scatter_(1, idx, weights.float())  # the kernel takes this rank's slice by rank id
    out = moe_tkg(
        x.contiguous(),
        prepared["gate_up"],
        prepared["down"],
        aff,
        idx.to(torch.int32),
        is_all_expert=True,
        rank_id=prepared["rank"],
        activation_fn=ActFnType.SiLU,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
    )
    return out.float()


__all__ = ["moe_experts", "moe_prepare"]
