"""CadenceTeaCache: the fixed TeaCache cadence around a DiT that a stock loop calls.

Model-independent: a fake DiT returns a different tensor per step and branch, and a plain loop
stands in for the diffusers pipeline (``cache_context(name)`` around each call, each branch once
per step). The reference is ``difflet.pipeline.teacache``'s controller driven directly, as the
Trainium and TPU loops drive it.
"""

from __future__ import annotations

import pytest
import torch

from difflet.backends.gpu.teacache import CadenceTeaCache
from difflet.pipeline.teacache import build_probe_free_controller, sync_probe_free_num_steps

WARMUP = COOLDOWN = 5  # the probe-free controller's window: [5, steps - 5)


def _prediction(step: int, branch: str = "cond") -> torch.Tensor:
    # Nonlinear in the step, so an extrapolation never equals the real prediction.
    offset = {"cond": 0.0, "uncond": 0.5}[branch]
    return torch.tensor([float(step) ** 2 + offset, -float(step) + offset], dtype=torch.float64)


def _run(cache: CadenceTeaCache, steps: int, branches=("cond",)):
    """A denoising loop: per step, each branch once. Returns the outputs and the DiT calls."""
    calls, outputs = [], []
    with cache.request(steps):
        for step in range(steps):
            row = {}
            for name in branches:
                with cache.branch(name):

                    def dit(step=step, name=name):
                        calls.append((step, name))
                        return _prediction(step, name)

                    row[name] = cache(dit)
            outputs.append(row)
    return outputs, calls


def _controller_run(predictions, cadence: int):
    """The controller over one prediction stream, driven as the Trainium loops drive it."""
    controller = build_probe_free_controller(model="m", shape_label="s", cadence=cadence)
    sync_probe_free_num_steps(controller, len(predictions))
    controller.reset()
    outputs = []
    for step, prediction in enumerate(predictions):
        if controller.should_skip(step, None):
            outputs.append(controller.skip_noise_pred())
        else:
            controller.record_full_step(prediction)
            outputs.append(prediction)
    return outputs


@pytest.mark.parametrize("steps,cadence", [(14, 2), (28, 2), (28, 3), (8, 2)])
def test_one_branch_skips_and_extrapolates_as_the_controller(steps, cadence, capsys):
    skipped = [s for s in range(WARMUP, steps - COOLDOWN) if (s - WARMUP) % cadence == cadence - 1]
    outputs, calls = _run(CadenceTeaCache(cadence, model="m", shape_label="s"), steps)
    assert [step for step, _ in calls] == [s for s in range(steps) if s not in skipped]
    expected = _controller_run([_prediction(s) for s in range(steps)], cadence)
    for step, (row, reference) in enumerate(zip(outputs, expected, strict=True)):
        assert torch.equal(row["cond"], reference), step
    stats = {"full_steps": steps - len(skipped), "skipped_steps": len(skipped)}
    assert f"[teacache] stats: {stats}" in capsys.readouterr().out
    if (steps, cadence) == (28, 2):
        assert stats == {"full_steps": 19, "skipped_steps": 9}  # Flux's default 28 steps


def test_every_branch_skips_the_same_steps_and_guidance_commutes_with_the_cache():
    cache = CadenceTeaCache(2, model="m", shape_label="s")
    outputs, calls = _run(cache, 14, branches=("cond", "uncond"))
    for name in ("cond", "uncond"):
        assert [s for s, b in calls if b == name] == [s for s in range(14) if s not in (6, 8)]
    assert cache.stats() == {"full_steps": 12, "skipped_steps": 2}  # steps, not calls

    # Classifier-free guidance with a fixed scale is linear, so combining the two branches'
    # extrapolations equals extrapolating the combined prediction (what the Trainium loops cache).
    scale = 4.5

    def guide(cond, uncond):
        return uncond + scale * (cond - uncond)

    combined = _controller_run(
        [guide(_prediction(s, "cond"), _prediction(s, "uncond")) for s in range(14)], cadence=2
    )
    for step, row in enumerate(outputs):
        torch.testing.assert_close(guide(row["cond"], row["uncond"]), combined[step])


def test_a_tuple_output_gets_one_cache_per_tensor():
    cache = CadenceTeaCache(2, model="m", shape_label="s")
    outputs = []
    with cache.request(14):
        for step in range(14):
            with cache.branch("cond"):
                outputs.append(cache(lambda step=step: (_prediction(step), 3 * _prediction(step))))
    assert all(isinstance(out, tuple) and len(out) == 2 for out in outputs)
    first = _controller_run([_prediction(s) for s in range(14)], cadence=2)
    second = _controller_run([3 * _prediction(s) for s in range(14)], cadence=2)
    for step, (a, b) in enumerate(outputs):
        assert torch.equal(a, first[step]) and torch.equal(b, second[step]), step


def test_each_request_starts_with_empty_caches():
    cache = CadenceTeaCache(2, model="m", shape_label="s")
    _run(cache, 20)
    again, calls = _run(cache, 14)
    fresh, _ = _run(CadenceTeaCache(2, model="m", shape_label="s"), 14)
    assert [s for s, _ in calls] == [s for s in range(14) if s not in (6, 8)]
    assert all(torch.equal(a["cond"], b["cond"]) for a, b in zip(again, fresh, strict=True))


def test_a_branch_called_off_the_step_count_fails_the_request():
    cache = CadenceTeaCache(2, model="m", shape_label="s")
    with pytest.raises(RuntimeError, match="3 DiT calls on branch 'cond' in a 4-step request"):
        with cache.request(4):
            for step in range(3):
                with cache.branch("cond"):
                    cache(lambda step=step: _prediction(step))
    # Two calls per step on one branch would count each step twice.
    with pytest.raises(RuntimeError, match="8 DiT calls on branch 'cond' in a 4-step request"):
        with cache.request(4):
            for step in range(8):
                with cache.branch("cond"):
                    cache(lambda step=step: _prediction(step))


def test_the_dit_outside_a_request_is_refused():
    cache = CadenceTeaCache(2, model="m", shape_label="s")
    with pytest.raises(RuntimeError, match="outside CadenceTeaCache.request"):
        cache(lambda: _prediction(0))
    _run(cache, 6)
    with pytest.raises(RuntimeError, match="outside CadenceTeaCache.request"):
        cache(lambda: _prediction(0))
