"""Parity of difflet.models.magi2.unipc (CFG + FlowUniPC) against vLLM-Omni's scheduler on CPU.

Runs 100 steps (shift 7) with random cond/uncond velocities for a video-shaped and an
audio-shaped latent through both implementations and compares every step's sample.

usage: PYTHONPATH=<worktree>:<shim> python scripts/magi2/unipc_parity.py
       (<shim> provides vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep,
        vllm-omni's model code importable without vllm, not part of this repo)
"""

import torch

from difflet.models.magi2.unipc import FlowUniPCTable, cfg_unipc_step, init_state


def main() -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    steps = 100
    table = FlowUniPCTable.build(steps, shift=7.0)
    ref_v, ref_a = FlowUniPCMultistepScheduler(), FlowUniPCMultistepScheduler()
    ref_v.set_timesteps(steps, device="cpu", shift=7.0)
    ref_a.set_timesteps(steps, device="cpu", shift=7.0)
    assert torch.equal(ref_v.timesteps, table.timesteps), "timesteps differ"
    assert torch.equal(ref_v.sigmas, table.sigmas), "sigmas differ"

    g = torch.Generator().manual_seed(0)
    xv = torch.randn(1, 48, 4, 8, 8, generator=g)
    xa = torch.randn(1, 250, 64, generator=g)
    ref_xv, ref_xa = xv.clone(), xa.clone()
    sv, sa = init_state(xv.clone()), init_state(xa.clone())
    scale_v = torch.tensor([5.0])
    scale_a = torch.tensor(7.0)
    worst = 0.0
    for i, t in enumerate(table.timesteps):
        cv, uv = torch.randn_like(xv, generator=g), torch.randn_like(xv, generator=g)
        ca, ua = torch.randn_like(xa, generator=g), torch.randn_like(xa, generator=g)
        # reference: Magi2PreviewSampler.cfg_velocity + scheduler.step
        ref_xv = ref_v.step(uv + scale_v * (cv - uv), t, ref_xv, return_dict=False)[0]
        ref_xa = ref_a.step(ua + 7.0 * (ca - ua), t, ref_xa, return_dict=False)[0]
        k = table.coeffs[i]
        sv["x"], sv["last"], sv["m1"], sv["m2"] = cfg_unipc_step(sv["x"], sv["last"], sv["m1"], sv["m2"], cv, uv, scale_v, k)
        sa["x"], sa["last"], sa["m1"], sa["m2"] = cfg_unipc_step(sa["x"], sa["last"], sa["m1"], sa["m2"], ca, ua, scale_a, k)
        dv = (sv["x"] - ref_xv).abs().max().item()
        da = (sa["x"] - ref_xa).abs().max().item()
        worst = max(worst, dv / ref_xv.abs().max().item(), da / ref_xa.abs().max().item())
        if i in (0, 1, 2, 50, 98, 99) or dv or da:
            print(f"step {i:3d} t={int(t):4d} order={table.orders[i]} video max|d|={dv:.3e} audio max|d|={da:.3e} "
                  f"bit-equal={torch.equal(sv['x'], ref_xv) and torch.equal(sa['x'], ref_xa)}")
    print(f"worst relative max diff over 100 steps: {worst:.3e}")


if __name__ == "__main__":
    main()
