"""TeaCache integration over ``furiosa-opt-engine`` via ``difflet.pipeline.teacache``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

from difflet.pipeline.teacache import (
    TeaCacheCalibration,
    TeaCacheController,
    build_probe_free_controller,
    sync_probe_free_num_steps,
)

if TYPE_CHECKING:
    from difflet.serving.types import ServingProfile

_MODEL = "minimax_h3"
_SHAPE = "768x1344"


def parse(profile: ServingProfile) -> TeaCacheCalibration | None:
    """Parse profile TeaCache flags into ``TeaCacheCalibration``, or ``None`` when disabled."""
    cadence = profile.teacache_cadence
    online = profile.teacache_online_delta
    speedup = profile.teacache_speedup
    cal = profile.teacache_calibration_data
    cal_path = getattr(profile, "teacache_calibration", None)
    if sum(x is not None for x in (cadence, online, speedup)) > 1:
        raise ValueError("TeaCache modes (cadence, online_delta, speedup) are mutually exclusive")
    if cadence is not None:
        if cal is not None or cal_path is not None:
            raise ValueError("--teacache-cadence cannot be combined with --teacache-calibration")
        if type(cadence) is not int or cadence < 2:
            raise ValueError("--teacache-cadence must be an integer >= 2")
        return TeaCacheCalibration(_MODEL, _SHAPE, 0, (0.0,), 0.0, cadence=cadence)
    if online is not None:
        if cal is not None or cal_path is not None:
            raise ValueError(
                "--teacache-online-delta cannot be combined with --teacache-calibration"
            )
        if (
            type(online) not in (int, float)
            or not math.isfinite(float(online))
            or float(online) <= 0
        ):
            raise ValueError("--teacache-online-delta must be a positive finite number")
        return TeaCacheCalibration(_MODEL, _SHAPE, 0, (0.0,), 0.0, online_delta_alpha=float(online))
    if speedup is None and cal is None and cal_path is None:
        return None
    if speedup is None:
        raise ValueError("--teacache-calibration requires --teacache-speedup for adaptive TeaCache")
    if cal is None:
        raise ValueError("--teacache-speedup requires --teacache-calibration for adaptive TeaCache")
    if (
        type(speedup) not in (int, float)
        or not math.isfinite(float(speedup))
        or float(speedup) <= 0
    ):
        raise ValueError("--teacache-speedup must be a positive finite number")
    if cal.model != _MODEL or cal.shape_label != _SHAPE:
        raise ValueError(f"calibration must match {_MODEL}/{_SHAPE}")
    if not cal.accumulate:
        raise ValueError("RNGD MiniMax-H3 calibration must use accumulate mode")
    if cal.cadence != 0 or cal.online_delta_alpha != 0.0:
        raise ValueError("adaptive TeaCache calibration cannot carry cadence or online_delta_alpha")
    if cal.target_speedup is not None and float(speedup) > float(cal.target_speedup):
        raise ValueError(
            f"--teacache-speedup {float(speedup):g} exceeds calibration {cal.target_speedup:g}"
        )
    return cal


def controller(cal: TeaCacheCalibration | None, *, steps: int) -> TeaCacheController | None:
    """Create Difflet's ``TeaCacheController`` for one request, or ``None`` when inactive."""
    if cal is None:
        return None
    calls = max(int(steps) - 1, 0)
    if cal.cadence > 0 or cal.online_delta_alpha > 0.0:
        ctrl = build_probe_free_controller(
            model=cal.model,
            shape_label=cal.shape_label,
            cadence=cal.cadence or None,
            online_delta_alpha=cal.online_delta_alpha or None,
        )
        sync_probe_free_num_steps(ctrl, calls)
        return ctrl
    if calls != int(cal.num_steps):
        return None
    return TeaCacheController(cal)


def step(prepared: Any, ctrl: TeaCacheController, index: int) -> tuple[Any, bool]:
    """Run one cached transformer step, delegating skip decisions to ``TeaCacheController``."""
    ran_full = True

    def decide(means: tuple[float, float] | None) -> bool:
        nonlocal ran_full
        if means is None:
            ran_full = True
            return True
        if ctrl.needs_signal():
            dist, norm = float(means[0]), float(means[1])
            rel = dist / (norm + 1e-8) if math.isfinite(dist) and math.isfinite(norm) else math.nan
            ran_full = (
                True
                if not math.isfinite(rel)
                else not ctrl.should_skip(index, cast(Any, None), diff_norm=rel)
            )
            return ran_full
        ran_full = not ctrl.should_skip(index, cast(Any, None), diff_norm=None)
        return ran_full

    return prepared.forward_cached(decide).to_host(), ran_full


def label(cal: TeaCacheCalibration | None) -> str:
    if cal is None:
        return "off"
    if cal.cadence > 0:
        return f"cadence={cal.cadence}"
    if cal.online_delta_alpha > 0.0:
        return f"online_delta={cal.online_delta_alpha:g}"
    return f"adaptive threshold={cal.threshold:g}"


__all__ = ["controller", "label", "parse", "step"]
