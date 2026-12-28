"""Fixed-cadence TeaCache for a DiT that a stock denoising loop calls through an adapter.

On the GPU flow a model's application may hand its DiT to an unmodified diffusers pipeline, or
to the model's own loop, through an adapter module, so there is no Difflet loop to put the skip
in. The adapter puts it around its own forward instead: ``CadenceTeaCache`` decides, call by
call, whether to run the DiT or to return the extrapolated prediction, and
``difflet.pipeline.teacache``'s probe-free controller does the deciding and the extrapolating,
as in the Trainium and TPU loops: inside ``[warmup, steps - cooldown)`` every N-th step returns
the last full step's prediction plus its last residual.

* **Steps.** The loop enters ``transformer.cache_context(name)`` around every DiT call, one name
  per branch (``"cond"``; ``"pred_cond"`` and ``"pred_uncond"`` under classifier-free guidance
  run as two calls), and calls each branch once per step. A branch's ``k``-th call of a request
  is then step ``k``, without reading the timestep back from the device. ``request`` checks the
  count when the loop ends: a branch called on fewer or more steps than ``num_steps`` was
  skipped on the wrong steps, and that is an error.
* **Branches.** Each branch has its own cache, so a skipped step returns each branch's
  extrapolation and the loop combines them as on a full step. The extrapolation is linear in
  the predictions, so with a fixed guidance scale this equals extrapolating the combined
  prediction, which is what the Trainium loops cache.
* **Outputs.** A DiT that returns a tuple of tensors (one per output stream) gets one cache per
  tensor; they all skip on the same steps.
* **Parallel ranks.** The decision depends on the step index alone, so under tensor, sequence,
  context or CFG parallelism every rank runs the DiT, and its collectives, on the same steps.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

from difflet.pipeline.teacache import TeaCacheController, build_probe_free_controller


@dataclasses.dataclass
class _Branch:
    calls: int = 0
    caches: list[TeaCacheController] = dataclasses.field(default_factory=list)
    tuple_output: bool = False


class CadenceTeaCache:
    """Skips every ``cadence``-th DiT step of a request inside the controller's window."""

    def __init__(self, cadence: int, *, model: str, shape_label: str) -> None:
        # Checks the cadence and logs the controller once, when the application is built.
        controller = build_probe_free_controller(
            model=model, shape_label=shape_label, cadence=cadence
        )
        self._calibration = controller.calibration
        self._num_steps: int | None = None
        self._branch: str | None = None
        self._branches: dict[str | None, _Branch] = {}
        self._full_steps: set[int] = set()
        self._skipped_steps: set[int] = set()

    @contextlib.contextmanager
    def request(self, num_steps: int) -> Iterator[None]:
        """One denoising loop of ``num_steps`` steps: every cache starts empty, and on a normal
        exit each branch must have been called once per step. Prints the step counts."""
        self._num_steps = int(num_steps)
        self._branches = {}
        self._full_steps, self._skipped_steps = set(), set()
        try:
            yield
            for name, branch in self._branches.items():
                if branch.calls != self._num_steps:
                    raise RuntimeError(
                        f"TeaCache counted {branch.calls} DiT calls on branch {name!r} in a "
                        f"{self._num_steps}-step request; the fixed cadence needs every branch "
                        "called once per step"
                    )
            print(f"[teacache] stats: {self.stats()}", flush=True)
        finally:
            self._num_steps = None

    @contextlib.contextmanager
    def branch(self, name: str) -> Iterator[None]:
        """The DiT calls inside use (and fill) the cache of branch ``name``."""
        previous, self._branch = self._branch, name
        try:
            yield
        finally:
            self._branch = previous

    def __call__(self, forward: Callable[[], Any]) -> Any:
        """``forward()``'s output, a tensor or a tuple of tensors, on a full step; the cached
        extrapolation of it, without calling ``forward``, on a skipped step."""
        if self._num_steps is None:
            raise RuntimeError("the DiT ran outside CadenceTeaCache.request(num_steps)")
        branch = self._branches.setdefault(self._branch, _Branch())
        step = branch.calls
        branch.calls += 1
        if branch.caches and branch.caches[0].should_skip(step, None):
            self._skipped_steps.add(step)
            reused = tuple(cache.skip_noise_pred() for cache in branch.caches)
            return reused if branch.tuple_output else reused[0]
        output = forward()
        self._full_steps.add(step)
        outputs = output if isinstance(output, tuple) else (output,)
        if not branch.caches:
            calibration = dataclasses.replace(self._calibration, num_steps=self._num_steps)
            branch.caches = [TeaCacheController(calibration) for _ in outputs]
            branch.tuple_output = isinstance(output, tuple)
        for cache, tensor in zip(branch.caches, outputs, strict=True):
            cache.record_full_step(tensor)
        return output

    def stats(self) -> dict[str, int]:
        """The steps of the current (or last) request that ran the DiT, and those that did not."""
        return {
            "full_steps": len(self._full_steps),
            "skipped_steps": len(self._skipped_steps - self._full_steps),
        }


__all__ = ["CadenceTeaCache"]
