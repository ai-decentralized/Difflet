"""Furiosa RNGD serving platform."""

from __future__ import annotations

import os
from typing import Any

from difflet.platforms.base import Platform, PlatformCapabilities

RNGD_CHIP_COUNT = 4
RNGD_PE_COUNT = 8
_VISIBLE_CHIPS_ENV = "FURIOSA_VISIBLE_CHIPS"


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


__all__ = ["FuriosaPlatform", "RNGD_CHIP_COUNT", "RNGD_PE_COUNT", "create_platform"]
