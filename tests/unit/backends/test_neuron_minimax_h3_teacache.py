"""MiniMax-H3 neuron TeaCache: the block wrapper and the controller bookkeeping (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from difflet.backends.neuron.minimax_h3.teacache import (  # noqa: E402
    H3TeaCacheState,
    _CachedBlock,
    install,
)
from difflet.pipeline.teacache import TeaCacheCalibration  # noqa: E402

_CAL = (Path(__file__).resolve().parents[3]
        / "difflet/backends/furiosa/minimax_h3/teacache_768x1344.json")


class _Block(torch.nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(8, elementwise_affine=False)
        self.scale = scale
        self.calls = 0

    def forward(self, h, temb, idx, rope, mask, mod):
        self.calls += 1
        return h * self.scale + 0.1


class _Dit(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(_Block(1.0 + 0.01 * i) for i in range(4))

    def forward(self, h, mod):
        idx = torch.zeros(h.shape[0], dtype=torch.int64)
        for i, block in enumerate(self.transformer_blocks):
            h = block(h, None, idx, None, None, mod[i])
        return h


def _calibration(threshold: float = 0.17) -> TeaCacheCalibration:
    raw = json.loads(_CAL.read_text())
    return TeaCacheCalibration(raw["model"], raw["shape_label"], raw["num_steps"],
                               tuple(raw["poly_coef"]), threshold,
                               warmup_steps=raw["warmup_steps"],
                               cooldown_steps=raw["cooldown_steps"], accumulate=raw["accumulate"])


def _mod() -> torch.Tensor:
    return torch.full((4, 6, 1, 8), 0.1)


def test_inactive_wrapper_is_the_block():
    dit, ref = _Dit(), _Dit()
    install(dit, H3TeaCacheState(_calibration()))
    assert all(isinstance(b, _CachedBlock) for b in dit.transformer_blocks)
    h = torch.randn(5, 8)
    torch.testing.assert_close(dit(h, _mod()), ref(h, _mod()))


def test_step_count_mismatch_turns_teacache_off():
    state = H3TeaCacheState(_calibration())
    assert state.start_request(steps=30) is False and state.ctrl is None
    assert state.start_request(steps=51) is True


def test_reused_call_returns_input_plus_cached_residual_and_skips_the_blocks():
    dit = _Dit()
    state = H3TeaCacheState(_calibration(threshold=1e9))  # every eligible call is reused
    install(dit, state)
    assert state.start_request(steps=51)
    inputs = [torch.randn(5, 8) for _ in range(3)]
    outs = []
    for h in inputs:
        out = dit(h, _mod())
        state.after_call(out)
        outs.append(out)
    # Call 0 (no previous signal) and call 1 (controller needs two full steps) run; call 2 is
    # reused with call 1's residual.
    assert state.reused == 1 and state.index == 3
    torch.testing.assert_close(outs[2], inputs[2] + (outs[1] - inputs[1]))
    assert [b.inner.calls for b in dit.transformer_blocks] == [2, 2, 2, 2]
    state.end_request()
    assert state.ctrl is None and state.residual is None


def test_zero_threshold_never_reuses():
    dit = _Dit()
    state = H3TeaCacheState(_calibration(threshold=0.0))
    install(dit, state)
    assert state.start_request(steps=51)
    for _ in range(6):
        state.after_call(dit(torch.randn(5, 8), _mod()))
    assert state.reused == 0
    assert [b.inner.calls for b in dit.transformer_blocks] == [6, 6, 6, 6]
