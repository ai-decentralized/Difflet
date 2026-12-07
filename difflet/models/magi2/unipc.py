"""MAGI-2's per-step sampler math: true CFG + FlowUniPC (order 2, bh2, x0-prediction, shift 7).

Backend-neutral. Reproduces vLLM-Omni's ``Magi2PreviewSampler.step`` with two
``FlowUniPCMultistepScheduler`` instances (``vllm_omni/diffusion/models/schedulers/
scheduling_flow_unipc_multistep.py``: solver_order 2, predict_x0, bh2, lower_order_final, no
disabled corrector, final sigma 0) as a fixed sequence of elementwise ops whose scalars come from
a host table, so one small graph (no Python branching, no host sync) serves every step:

    v     = u + s * (c - u)                        CFG, s = 5.0 video / 7.0 audio (fp32)
    m     = x - sigma_i * v                        x0 prediction
    x_c   = UniC corrector of the previous predictor step (identity at step 0)
    x_new = UniP predictor from x_c (order 1 at the first and the last step, else 2)

Every scalar (``sigma``, ``sigma_t / sigma_s0``, ``alpha_t * h_phi_1``, ``alpha_t * B_h``,
``rk``, ``rho``) is computed exactly as the reference computes it, in fp32 torch on the host
(``FlowUniPCTable``), and the elementwise ops follow the reference's order, so on CPU the update
is bit-equal to the reference scheduler (``scripts/magi2_unipc_parity.py``). The state per
modality is ``(x, last_sample, m_prev, m_prev2)``; on the neuron backend it lives on the device in
the DiT's token layout (each rank its own rows; cond rank r and uncond rank r + 16 hold the same
rows and compute the same update).

Timesteps for the DiT: ``table.timesteps`` (int64, the reference's ``scheduler.timesteps``); the
DiT is called with ``t / 1000`` in fp32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

#: Columns of ``FlowUniPCTable.coeffs`` (one row per step).
COLUMNS = (
    "sigma",  # convert: m = x - sigma * v
    "c_on",  # 1.0 if the corrector runs this step, else 0.0
    "c_ratio",  # corrector: sigma_t / sigma_s0
    "c_ahp",  # corrector: alpha_t * h_phi_1
    "c_ab",  # corrector: alpha_t * B_h
    "c_rk",  # corrector: rk (order 2; 1.0 otherwise)
    "c_rho0",  # corrector: rhos_c[0] (order 2; 0.0 otherwise)
    "c_rho_last",  # corrector: rhos_c[-1]
    "p_ratio",  # predictor: sigma_t / sigma_s0
    "p_ahp",  # predictor: alpha_t * h_phi_1
    "p_ab",  # predictor: alpha_t * B_h
    "p_rk",  # predictor: rk (order 2; 1.0 otherwise)
    "p_rho",  # predictor: rhos_p[0] = 0.5 for order 2, 0.0 for order 1
)
COL = {name: i for i, name in enumerate(COLUMNS)}


def _lambda(sigma: torch.Tensor) -> torch.Tensor:
    alpha, sigma = 1 - sigma, sigma
    return torch.log(alpha) - torch.log(sigma)


def _bh2_terms(h: torch.Tensor, order: int, rks: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(h_phi_1, B_h, R, b)`` as the reference builds them (predict_x0, bh2)."""
    rks_t = torch.tensor(rks + [1.0])
    hh = -h
    h_phi_1 = torch.expm1(hh)
    h_phi_k = h_phi_1 / hh - 1
    factorial_i = 1
    b_h = torch.expm1(hh)
    rows, b = [], []
    for i in range(1, order + 1):
        rows.append(torch.pow(rks_t, i - 1))
        b.append(h_phi_k * factorial_i / b_h)
        factorial_i *= i + 1
        h_phi_k = h_phi_k / hh - 1 / factorial_i
    return h_phi_1, b_h, torch.stack(rows), torch.tensor(b)


@dataclass
class FlowUniPCTable:
    timesteps: torch.Tensor  # [N] int64
    sigmas: torch.Tensor  # [N + 1] fp32
    coeffs: torch.Tensor  # [N, len(COLUMNS)] fp32
    orders: list  # predictor order per step

    @classmethod
    def build(cls, num_steps: int = 100, shift: float = 7.0, num_train_timesteps: int = 1000) -> FlowUniPCTable:
        # __init__ (shift=1.0 there) then set_timesteps(num_steps, shift=shift), as the reference.
        alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        base = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
        base = 1.0 * base / (1 + (1.0 - 1) * base)
        sigma_max, sigma_min = base[0].item(), base[-1].item()
        sig = np.linspace(sigma_max, sigma_min, num_steps + 1).copy()[:-1]
        sig = shift * sig / (1 + (shift - 1) * sig)
        timesteps = torch.from_numpy(sig * num_train_timesteps).to(dtype=torch.int64)
        sigmas = torch.from_numpy(np.concatenate([sig, [0.0]]).astype(np.float32))

        n = len(timesteps)
        coeffs = torch.zeros(n, len(COLUMNS), dtype=torch.float32)
        coeffs[:, COL["c_rk"]] = 1.0
        coeffs[:, COL["p_rk"]] = 1.0
        orders = []
        lower_order_nums, prev_order = 0, None
        for i in range(n):
            row = coeffs[i]
            row[COL["sigma"]] = sigmas[i]
            if i > 0:  # UniC with the previous step's order
                order = prev_order
                sigma_t, sigma_s0 = sigmas[i], sigmas[i - 1]
                lam_t, lam_s0 = _lambda(sigma_t), _lambda(sigma_s0)
                h = lam_t - lam_s0
                rks = []
                if order == 2:
                    rks.append((_lambda(sigmas[i - 2]) - lam_s0) / h)
                h_phi_1, b_h, r_mat, b_vec = _bh2_terms(h, order, rks)
                rhos = torch.tensor([0.5]) if order == 1 else torch.linalg.solve(r_mat, b_vec)
                row[COL["c_on"]] = 1.0
                row[COL["c_ratio"]] = sigma_t / sigma_s0
                row[COL["c_ahp"]] = (1 - sigma_t) * h_phi_1
                row[COL["c_ab"]] = (1 - sigma_t) * b_h
                if order == 2:
                    row[COL["c_rk"]] = rks[0]
                    row[COL["c_rho0"]] = rhos[0]
                row[COL["c_rho_last"]] = rhos[-1]
            this_order = min(2, n - i)
            this_order = min(this_order, lower_order_nums + 1)
            sigma_t, sigma_s0 = sigmas[i + 1], sigmas[i]
            lam_t, lam_s0 = _lambda(sigma_t), _lambda(sigma_s0)
            h = lam_t - lam_s0
            rks = []
            if this_order == 2:
                rks.append((_lambda(sigmas[i - 1]) - lam_s0) / h)
            h_phi_1, b_h, _, _ = _bh2_terms(h, this_order, rks)
            row[COL["p_ratio"]] = sigma_t / sigma_s0
            row[COL["p_ahp"]] = (1 - sigma_t) * h_phi_1
            row[COL["p_ab"]] = (1 - sigma_t) * b_h
            if this_order == 2:
                row[COL["p_rk"]] = rks[0]
                row[COL["p_rho"]] = 0.5
            orders.append(this_order)
            prev_order = this_order
            if lower_order_nums < 2:
                lower_order_nums += 1
        return cls(timesteps=timesteps, sigmas=sigmas, coeffs=coeffs, orders=orders)


def init_state(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-modality sampler state for the initial noise ``x`` (fp32)."""
    zeros = torch.zeros_like(x)
    return {"x": x, "last": zeros, "m1": zeros.clone(), "m2": zeros.clone()}


def cfg_unipc_step(
    x: torch.Tensor,
    last: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    v_cond: torch.Tensor,
    v_uncond: torch.Tensor,
    scale: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One reference step for one modality; all tensors fp32.

    ``x``: the sample the DiT saw; ``last``: the previous predictor's base (corrected sample);
    ``m1``/``m2``: x0 predictions of the previous two steps; ``scale``: the CFG scale (0-d or
    broadcastable); ``k``: this step's ``FlowUniPCTable.coeffs`` row. Returns
    ``(x_next, last_next, m1_next, m2_next)``. Step 0 has ``c_on = 0`` and ``p_rho = 0``, so the
    zero-initialised history never contributes (multiplied by 0.0, so it must be finite).
    """
    v = v_uncond + scale * (v_cond - v_uncond)
    m = x - k[COL["sigma"]] * v
    # UniC: x_t_ = ratio * last - ahp * m1;  x_c = x_t_ - ab * (rho0 * D1 + rho_last * (m - m1))
    d1 = (m2 - m1) / k[COL["c_rk"]]
    corr = k[COL["c_rho0"]] * d1 + k[COL["c_rho_last"]] * (m - m1)
    x_c = k[COL["c_ratio"]] * last - k[COL["c_ahp"]] * m1 - k[COL["c_ab"]] * corr
    c_on = k[COL["c_on"]]
    x_c = c_on * x_c + (1 - c_on) * x
    # UniP: x_t_ = ratio * x_c - ahp * m;  x_new = x_t_ - ab * (rho * D1),  D1 = (m1 - m) / rk
    d1p = (m1 - m) / k[COL["p_rk"]]
    x_new = k[COL["p_ratio"]] * x_c - k[COL["p_ahp"]] * m - k[COL["p_ab"]] * (k[COL["p_rho"]] * d1p)
    return x_new, x_c, m, m1


__all__ = ["COLUMNS", "FlowUniPCTable", "cfg_unipc_step", "init_state"]
