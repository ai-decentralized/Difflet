"""Tensor-parallel linear/embedding layers for the CUDA backend.

The bodies live in ``difflet.backends._torch_megatron.linear`` and are
built here against the CUDA collectives, so the same sharding code serves TPU and
CUDA. At world size 1 those collectives are the identity; at tp > 1 they run over the
mesh's TP process group.
"""

from difflet.backends._torch_megatron.linear import build_parallel_layers
from difflet.backends.cuda.ops_impl import collectives as _collectives

_layers = build_parallel_layers(_collectives)
ColumnParallelLinear = _layers.ColumnParallelLinear
RowParallelLinear = _layers.RowParallelLinear
ParallelEmbedding = _layers.ParallelEmbedding

__all__ = ["ColumnParallelLinear", "ParallelEmbedding", "RowParallelLinear"]
