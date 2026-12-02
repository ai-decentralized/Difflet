"""Layer-boundary markers: a no-op on the CUDA backend.

The Trainium (AoT) compiler reads them as layer-boundary hints in its traced graph. Here they
return their inputs unchanged (one tensor in, that tensor out; several in, the tuple out), so
model code that calls ``difflet.ops.ModuleMarker*Wrapper`` (Flux's) runs on GPUs too.
"""

from torch import nn


class _Passthrough(nn.Module):
    def forward(self, *tensors):
        return tensors[0] if len(tensors) == 1 else tensors


class ModuleMarkerStartWrapper(_Passthrough):
    pass


class ModuleMarkerEndWrapper(_Passthrough):
    pass


__all__ = ["ModuleMarkerEndWrapper", "ModuleMarkerStartWrapper"]
