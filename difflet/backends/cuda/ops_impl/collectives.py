"""Collectives for the CUDA backend.

At world size 1 every collective returns its input or takes this rank's
local slice (scatters, which were always local narrows on Trainium and TPU too).
At world size > 1 each collective is one functional collective
(``torch.distributed._functional_collectives``) over a group ``parallel_mesh``
built: the TP group (``get_tp_group()``) for the tensor- and sequence-parallel
operators and for the ``*_region`` helpers called without a group, else the group
the caller passes (``get_cfg_group()`` / ``get_cp_group()``). Functional collectives
run eagerly and trace under ``torch.compile``, so compiled blocks take the same path.
Semantics match the native-Trainium backend's
(``difflet/backends/neuron/ops_impl/collectives.py``) and, at tp=1,
``difflet/backends/cpu/ops_impl/collectives.py``.
"""

from __future__ import annotations

import torch
import torch.distributed._functional_collectives as fc

from difflet.backends.cuda.ops_impl.parallel_mesh import (  # noqa: F401  (re-exported)
    axis_replica_groups,
    destroy_parallel_mesh,
    get_axis_rank,
    get_cfg_group,
    get_cp_group,
    get_cp_mesh,
    get_mesh_spec,
    get_tp_group,
    get_tp_groups,
    get_tp_rank,
    get_tp_size,
    init_parallel_mesh,
)


def _global_rank() -> int:
    from difflet.backends.cuda.ops_impl.parallel_mesh import _runtime_ordinal

    return _runtime_ordinal()


def _is_replica_lists(group) -> bool:
    return isinstance(group, (list, tuple))


def _group_size(group) -> int:
    """Size of a replica-list partition or of a ``torch.distributed`` group."""
    if _is_replica_lists(group):
        return len(group[0])
    return torch.distributed.get_world_size(group)


def _process_group(group):
    """The ``torch.distributed`` group a collective over ``group`` (size > 1) runs on.

    Replica lists of size > 1 are the TP axis's: a ``RowParallelLinear`` keeps
    ``get_tp_groups()`` as its ``tensor_parallel_group``, which Flux's single block
    reduces over. They run on this rank's TP group. A mesh initialised before
    ``torch.distributed`` has replica lists only, and nothing to run a collective on.
    """
    if _is_replica_lists(group) and group == get_tp_groups():
        group = get_tp_group()
    if _is_replica_lists(group):
        raise RuntimeError(
            f"no torch.distributed group for replica groups {group} on the CUDA parallel mesh "
            f"{get_mesh_spec()}: initialise torch.distributed before init_parallel_mesh()"
        )
    return group


def _tp_group():
    return _process_group(get_tp_group())


def _wait(tensor):
    # Eager functional collectives return an AsyncCollectiveTensor; under tracing
    # they already end in wait_tensor and return a plain tensor.
    return tensor.wait() if isinstance(tensor, fc.AsyncCollectiveTensor) else tensor


def _gather_dim(tensor, dim: int, group):
    """All-gather over ``group``, concatenated in group-rank order along ``dim``."""
    return _wait(fc.all_gather_tensor(tensor.contiguous(), dim % tensor.dim(), group))


def _all_reduce(tensor, group):
    """Sum over ``group`` into a new tensor (the input is untouched)."""
    return _wait(fc.all_reduce(tensor, "sum", group))


def gather_tp_dim(tensor, *, dim: int):
    if get_tp_size() == 1:
        return tensor
    return _gather_dim(tensor, dim, _tp_group())


def reduce_tp(tensor):
    if get_tp_size() == 1:
        return tensor
    return _all_reduce(tensor, _tp_group())


def scatter_tp_dim(tensor, *, dim: int):
    # Pure slicing — no collective. Matches Trainium and TPU, which narrow locally.
    tp_size = get_tp_size()
    if tp_size == 1:
        return tensor
    dim = dim % tensor.dim()
    dim_size = tensor.shape[dim]
    if dim_size % tp_size != 0:
        raise ValueError(f"cannot scatter dimension {dim} of size {dim_size} across tp={tp_size}")
    rank = get_tp_rank()
    shard_size = dim_size // tp_size
    return tensor.narrow(dim, rank * shard_size, shard_size).contiguous()


def scatter_to_sequence_parallel_region(tensor, *, dim: int):
    """Megatron-SP forward entry: chunk the full sequence across the TP group."""
    return scatter_tp_dim(tensor, dim=dim)


def gather_from_sequence_parallel_region(tensor, *, dim: int):
    """Megatron-SP ``g`` operator: all-gather the sequence shard back to full."""
    return gather_tp_dim(tensor, dim=dim)


def reduce_scatter_to_sequence_parallel_region(tensor, *, dim: int):
    """Megatron-SP ``ḡ`` operator: sum the row-parallel partials over the TP group and
    keep this rank's chunk along ``dim``."""
    if get_tp_size() == 1:
        return tensor
    axis = dim % tensor.dim()
    return _wait(fc.reduce_scatter_tensor(tensor.contiguous(), "sum", axis, _tp_group()))


# --------------------------------------------------------------------------
# NxD-compat surface (names model code imports from difflet.ops)
# --------------------------------------------------------------------------


class SPMDRank(torch.nn.Module):
    """NxD-compatible rank holder; a constant on a single-process backend."""

    def __init__(self, world_size: int = 1):
        super().__init__()
        self.world_size = int(world_size)

    def get_rank(self) -> int:
        return get_axis_rank("tp") if get_mesh_spec().world_size == 1 else _global_rank()


class _WorldGroup:
    """Minimal stand-in for NxD's world process group (``.size()``/``.rank()``)."""

    def size(self) -> int:
        return get_mesh_spec().world_size

    def rank(self) -> int:
        return 0 if get_mesh_spec().world_size == 1 else _global_rank()


def get_world_group() -> _WorldGroup:
    return _WorldGroup()


def get_tensor_model_parallel_size() -> int:
    return get_tp_size()


def get_tensor_model_parallel_rank() -> int:
    return get_tp_rank()


def get_cp_rank_spmd(global_rank):
    """cp coordinate of a global rank: ``(rank // tp) % cp``; int or tensor."""
    spec = get_mesh_spec()
    if isinstance(global_rank, torch.Tensor):
        return torch.remainder(torch.div(global_rank, spec.tp, rounding_mode="floor"), spec.cp).to(
            torch.int32
        )
    return (int(global_rank) // spec.tp) % spec.cp


def gather_from_tensor_model_parallel_region_with_dim(tensor, gather_dim: int, process_group=None):
    """All-gather over ``process_group`` (default the TP group), concatenated in
    group-rank order along ``gather_dim``."""
    if process_group is None:
        return gather_tp_dim(tensor, dim=gather_dim)
    if _group_size(process_group) == 1:
        return tensor
    return _gather_dim(tensor, gather_dim, _process_group(process_group))


def scatter_to_process_group_spmd(tensor, partition_dim: int, rank, process_group=None):
    """Take this rank's slice along ``partition_dim`` — local narrow, no collective.

    ``rank`` is a Python int: one process runs one rank, and ``SPMDRank.get_rank()`` returns
    one. With ``process_group=None`` (the TP group) it may be the global rank, mapped to its TP
    coordinate; with an explicit group it is the caller's coordinate in that group."""
    group = get_tp_groups() if process_group is None else process_group
    group_size = _group_size(group)
    if group_size == 1:
        return tensor
    if isinstance(rank, torch.Tensor):
        # As on the neuron and TPU backends: a tensor rank would need a host sync here, and a
        # graph break under torch.compile.
        raise TypeError(
            "the CUDA backend runs one process per rank, so the scatter rank must be a Python "
            "int (SPMDRank.get_rank() returns one); got a tensor"
        )
    if process_group is None:
        # Model code passes the global rank (SPMDRank.get_rank()); the TP shard is its
        # TP coordinate, which a TP-local rank already is (tp is the innermost axis).
        rank = get_mesh_spec().axis_rank(int(rank), "tp")
    dim = partition_dim % tensor.dim()
    dim_size = tensor.shape[dim]
    if dim_size % group_size != 0:
        raise ValueError(f"cannot scatter dim {dim} of size {dim_size} across {group_size} ranks")
    shard = dim_size // group_size
    return tensor.narrow(dim, int(rank) * shard, shard).contiguous()


def reduce_from_tensor_model_parallel_region(tensor, process_group=None):
    """Sum-all-reduce over ``process_group`` (default the TP group), on a copy.

    ``process_group`` is replica lists or a ``torch.distributed`` group; it is what
    a ``RowParallelLinear`` exposes as ``tensor_parallel_group`` (Flux's single
    block merges two reduces into this one).
    """
    if process_group is None:
        return reduce_tp(tensor)
    if _group_size(process_group) == 1:
        return tensor
    return _all_reduce(tensor, _process_group(process_group))


def scatter_to_tensor_model_parallel_region(tensor, dim: int = -1):
    return scatter_tp_dim(tensor, dim=dim)


def get_cfg_rank_spmd(global_rank):
    """cfg coordinate of a global rank: ``(rank // (tp*cp)) % cfg``."""
    spec = get_mesh_spec()
    if isinstance(global_rank, torch.Tensor):
        return torch.remainder(
            torch.div(global_rank, spec.tp * spec.cp, rounding_mode="floor"), spec.cfg
        ).to(torch.int32)
    return (int(global_rank) // (spec.tp * spec.cp)) % spec.cfg


__all__ = [
    "SPMDRank",
    "axis_replica_groups",
    "destroy_parallel_mesh",
    "gather_from_sequence_parallel_region",
    "gather_from_tensor_model_parallel_region_with_dim",
    "gather_tp_dim",
    "get_axis_rank",
    "get_cfg_group",
    "get_cfg_rank_spmd",
    "get_cp_group",
    "get_cp_mesh",
    "get_cp_rank_spmd",
    "get_mesh_spec",
    "get_tensor_model_parallel_rank",
    "get_tensor_model_parallel_size",
    "get_tp_group",
    "get_tp_groups",
    "get_tp_rank",
    "get_tp_size",
    "get_world_group",
    "init_parallel_mesh",
    "reduce_from_tensor_model_parallel_region",
    "reduce_scatter_to_sequence_parallel_region",
    "reduce_tp",
    "scatter_to_process_group_spmd",
    "scatter_to_sequence_parallel_region",
    "scatter_to_tensor_model_parallel_region",
    "scatter_tp_dim",
]
