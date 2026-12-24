"""Adaptive TeaCache for MiniMax-H3 on the neuron backend.

The decision is Difflet's ``TeaCacheController`` with the committed H3 calibration (vLLM-Omni's
``MiniMaxH3DiTModel`` coefficients, threshold 0.17, accumulate mode), as on RNGD. Per DiT call t,
from block 0's modulated input

    m_t = RMSNorm_1(h_t) · (1 + scale_msa[i]) + shift_msa[i]        (h_t: the packed block input)

the signal is ``mean|m_t − m_{t−1}| / (mean|m_{t−1}| + 1e-8)`` (over every rank's rows under
CP: the sums are all-reduced over the CP group, so every rank takes the same decision). A full
call stores the block stack's residual ``r = h_out − h_t``; a skipped call returns ``h_t + r``
without running the 50 blocks, and the output norm and heads still run with the call's own
timestep (vLLM-Omni's MiniMax-H3 TeaCache: residual from the packed decoder input to the block
output, ``final_layer`` on the result). ``m_{t−1}`` is updated every call.
"""

from __future__ import annotations

import math

import torch

_EPS = 1e-8


class H3TeaCacheState:
    """One resident's TeaCache: the calibration, and per request the controller and the
    device-side state the wrapped blocks share."""

    def __init__(self, calibration, cp_group=None, cp: int = 1) -> None:
        self.calibration = calibration
        self.cp_group = cp_group if int(cp) > 1 else None
        self.cp = int(cp)
        self.ctrl = None
        self.index = 0
        self.prev = None       # m_{t-1}, device
        self.input = None      # h_t of the current call, device
        self.residual = None   # h_out - h_t of the last full call, device
        self.ran_full = True
        self.reused = 0

    def start_request(self, steps: int) -> bool:
        """Arm the controller for a ``steps``-step request; False (TeaCache off for it) when the
        calibration's step count does not match, as on RNGD."""
        from difflet.backends.furiosa.minimax_h3.teacache import controller

        self.ctrl = controller(self.calibration, steps=int(steps))
        self.index, self.prev, self.input, self.residual = 0, None, None, None
        self.ran_full, self.reused = True, 0
        return self.ctrl is not None

    def end_request(self) -> None:
        self.ctrl, self.prev, self.input, self.residual = None, None, None, None

    def decide(self, hidden, adaln_indices, block_modulation, norm1) -> None:
        """Block 0, before it runs: the signal, the controller's decision, ``m_{t-1}``."""
        shift, scale = block_modulation[0], block_modulation[1]
        m = norm1(hidden)
        scale = scale.to(m.dtype).index_select(0, adaln_indices)
        m = m * (1.0 + scale) + shift.to(m.dtype).index_select(0, adaln_indices)
        ran_full = True
        if self.prev is not None:
            sums = torch.stack([(m.float() - self.prev.float()).abs().sum(),
                                self.prev.float().abs().sum()])
            if self.cp_group is not None:
                torch.distributed.all_reduce(sums, group=self.cp_group)
            count = float(m.numel() * self.cp)
            dist_sum, norm_sum = (float(x) for x in sums.cpu().tolist())
            rel = (dist_sum / count) / (norm_sum / count + _EPS)
            if self.ctrl.needs_signal():
                ran_full = (True if not math.isfinite(rel)
                            else not self.ctrl.should_skip(self.index, None, diff_norm=rel))
            else:
                ran_full = not self.ctrl.should_skip(self.index, None, diff_norm=None)
        self.prev = m.detach()
        self.ran_full = ran_full or self.residual is None

    def after_call(self, video_prediction) -> None:
        """The controller's bookkeeping on the call's host video prediction (RNGD's order)."""
        if self.ran_full:
            self.ctrl.record_full_step(video_prediction)
        else:
            self.ctrl.skip_noise_pred()
            self.ctrl.prev_noise_pred = video_prediction.detach()
            self.reused += 1
        self.index += 1


class _CachedBlock(torch.nn.Module):
    """One of the 50 blocks under TeaCache: block 0 decides; on a reused call every block
    passes its input through and the last returns ``h_t + r``; on a full call the last block
    stores ``r``. Inactive (no request armed) it is the block itself."""

    def __init__(self, inner: torch.nn.Module, state: H3TeaCacheState, index: int,
                 last: int) -> None:
        super().__init__()
        self.inner, self.state, self.index, self.last = inner, state, index, last

    def forward(self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask,
                block_modulation=None):
        state = self.state
        if state.ctrl is None:
            return self.inner(hidden_states, temb, adaln_indices, rotary_emb, attention_mask,
                              block_modulation)
        if self.index == 0:
            core = getattr(self.inner, "_orig_mod", self.inner)
            state.decide(hidden_states, adaln_indices, block_modulation, core.norm1)
            state.input = hidden_states
        if not state.ran_full:
            return state.input + state.residual if self.index == self.last else hidden_states
        out = self.inner(hidden_states, temb, adaln_indices, rotary_emb, attention_mask,
                         block_modulation)
        if self.index == self.last:
            state.residual = (out - state.input).detach()
            state.input = None
        return out


def install(transformer: torch.nn.Module, state: H3TeaCacheState) -> None:
    """Wrap the DiT's 50 blocks (after load and compile) so ``state`` drives them."""
    blocks = transformer.transformer_blocks
    last = len(blocks) - 1
    for i in range(len(blocks)):
        if not isinstance(blocks[i], _CachedBlock):
            blocks[i] = _CachedBlock(blocks[i], state, i, last)


__all__ = ["H3TeaCacheState", "install"]
