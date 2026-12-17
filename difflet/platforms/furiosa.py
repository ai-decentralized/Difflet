"""Furiosa RNGD serving platform."""

from __future__ import annotations

import os
from typing import Any, Callable

from difflet.platforms.base import Platform, PlatformCapabilities

RNGD_CHIP_COUNT = 4
RNGD_PE_COUNT = 8
#: Open files a model load needs: furiosa-opt-engine holds one per 20 MB piece of page-locked
#: host memory.
OPEN_FILE_LIMIT = 65_536
_VISIBLE_CHIPS_ENV = "FURIOSA_VISIBLE_CHIPS"


def raise_open_file_limit(log: Callable[[str], None] | None = None) -> int:
    """Raise this process's soft open-file limit to ``OPEN_FILE_LIMIT`` where the hard limit allows.

    Under a lower limit (1024 is a common default) the engine's load stops with "the system cannot
    page-lock another 20971520 bytes". Returns the soft limit in effect; a limit left below
    ``OPEN_FILE_LIMIT`` is reported through ``log``.
    """
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    unlimited = resource.RLIM_INFINITY
    if soft == unlimited or soft >= OPEN_FILE_LIMIT:
        return soft
    target = OPEN_FILE_LIMIT if hard == unlimited else min(OPEN_FILE_LIMIT, hard)
    if target > soft:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        except (OSError, ValueError):
            pass
    if soft < OPEN_FILE_LIMIT and log is not None:
        log(
            f"open-file limit is {soft} (hard limit {hard}), below the {OPEN_FILE_LIMIT} a model "
            "load needs; the load may stop with 'cannot page-lock'. Raise the hard limit "
            f"(`ulimit -n {OPEN_FILE_LIMIT}` as an administrator) and restart."
        )
    return soft


class FuriosaPlatform(Platform):
    name = "furiosa"
    display_name = "Furiosa RNGD"
    visible_devices_var = _VISIBLE_CHIPS_ENV
    capabilities = PlatformCapabilities(
        requires_aot=False,
        single_process_multi_core=True,
        supports_torchrun_mpmd=False,
        flow="furiosa",
        parallel_modes=frozenset({"tp", "dp"}),
        device_unit="4-chip RNGD groups",
    )

    def device_count(self) -> int:
        raw = os.environ.get(_VISIBLE_CHIPS_ENV, "").strip()
        if raw:
            parts = [part.strip() for part in raw.split(",")]
            if any(not part for part in parts):
                raise ValueError(f"{_VISIBLE_CHIPS_ENV} must be a comma-separated list of chip IDs")
            return len(parts) // RNGD_CHIP_COUNT
        # Without FURIOSA_VISIBLE_CHIPS, Placement.visible reads installed chips at worker load;
        # count installed /dev/rngd/npu*pe0 devices when present, else 0.
        try:
            devices = [n for n in os.listdir("/dev/rngd") if n.endswith("pe0")]
        except OSError:
            return 0
        return len(devices) // RNGD_CHIP_COUNT

    def serving_metadata(self, entry_name: str, model_id: str) -> Any | None:
        del model_id
        from difflet.backends.furiosa import serving

        return serving.metadata(entry_name, self)


def create_platform() -> FuriosaPlatform:
    return FuriosaPlatform()


__all__ = [
    "OPEN_FILE_LIMIT",
    "FuriosaPlatform",
    "RNGD_CHIP_COUNT",
    "RNGD_PE_COUNT",
    "create_platform",
    "raise_open_file_limit",
]
