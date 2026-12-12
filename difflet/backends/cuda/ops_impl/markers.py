"""Layer-boundary markers: the identity on the CUDA backend, as on the CPU backend, whose
modules these are.

The Trainium (AoT) compiler reads them as layer-boundary hints in its traced graph; model code
that calls ``difflet.ops.ModuleMarker*Wrapper`` (Flux's) runs on GPUs through these.
"""

from difflet.backends.cpu.ops_impl.markers import (
    ModuleMarkerEndWrapper,
    ModuleMarkerStartWrapper,
)

__all__ = ["ModuleMarkerEndWrapper", "ModuleMarkerStartWrapper"]
