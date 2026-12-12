"""CUDA implementations of the ``difflet.ops`` surface.

One process per device. Collectives are the identity at world size 1; at world size > 1
(under ``torchrun``) the cfg, cp and tensor-parallel collectives run on NCCL over the mesh's
groups. Layers come from ``difflet.backends._torch_megatron`` bound to this package's
collectives.
"""
