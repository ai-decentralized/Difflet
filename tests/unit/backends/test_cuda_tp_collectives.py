"""Real ranks under gloo: the CUDA mesh at tp > 1 and its TP / SP collectives.

As in test_cuda_multirank.py, spawned CPU processes with a file rendezvous run the
``torch.distributed`` path a ``torchrun`` launch takes on NCCL: the mesh's groups and
the functional collectives over them.
"""

import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from difflet.backends._torch_megatron.weights import load_sharded_state_dict
from difflet.backends.cuda.ops_impl import collectives as C
from difflet.backends.cuda.ops_impl import linear as L
from difflet.backends.cuda.ops_impl import parallel_mesh as pm
from difflet.pipeline.parallel_mesh import MeshSpec


def _worker(rank: int, world: int, init_file: str, body) -> None:
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        body(rank)
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


def _spawn(body, world: int, tmp_path, monkeypatch) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    # Spawned children unpickle ``_worker`` and ``body`` by this module's importlib name
    # (``unit.backends.test_cuda_tp_collectives``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_worker, args=(world, str(tmp_path / "rendezvous"), body), nprocs=world, join=True)
    assert not dist.is_initialized()  # the parent process never joined a group


def _ranks(group) -> list[int]:
    return dist.get_process_group_ranks(group)


# ---------------------------------------------------------------- tp=2 collectives


def _tp2_collectives(rank: int) -> None:
    pm.init_parallel_mesh(MeshSpec(tp=2))
    assert _ranks(pm.get_tp_group()) == [0, 1]
    assert C.get_tp_rank() == C.get_tensor_model_parallel_rank() == rank

    # Gathers: the shards concatenated in TP-rank order. Batch 1 on dim 1 is the
    # gather torch returns as a view; dim 0 and dim -1 copy.
    local = torch.arange(6.0).reshape(1, 2, 3) + 100.0 * rank
    shards = [torch.arange(6.0).reshape(1, 2, 3) + 100.0 * r for r in range(2)]
    for dim in (0, 1, -1):
        gathered = C.gather_tp_dim(local, dim=dim)
        assert torch.equal(gathered, torch.cat(shards, dim)), (dim, gathered)
        assert gathered.is_contiguous()
    assert torch.equal(C.gather_from_sequence_parallel_region(local, dim=1), torch.cat(shards, 1))
    assert torch.equal(
        C.gather_from_tensor_model_parallel_region_with_dim(local, 2), torch.cat(shards, 2)
    )

    # Reductions: the sum over the TP group, on a copy; by default and over the TP replica
    # lists a RowParallelLinear keeps as its tensor_parallel_group.
    mine = torch.full((2, 2), float(rank + 1))
    for reduced in (
        C.reduce_tp(mine),
        C.reduce_from_tensor_model_parallel_region(mine),
        C.reduce_from_tensor_model_parallel_region(mine, process_group=pm.get_tp_groups()),
    ):
        assert torch.equal(reduced, torch.full((2, 2), 3.0)), reduced
    assert torch.equal(mine, torch.full((2, 2), float(rank + 1)))

    # Reduce-scatter: the sum, and this rank's chunk of it along the scatter dim.
    partial = torch.arange(16.0).reshape(2, 4, 2) * (rank + 1)
    total = torch.arange(16.0).reshape(2, 4, 2) * 3
    out = C.reduce_scatter_to_sequence_parallel_region(partial, dim=1)
    assert torch.equal(out, total[:, 2 * rank : 2 * rank + 2]), out
    out = C.reduce_scatter_to_sequence_parallel_region(partial, dim=-1)
    assert torch.equal(out, total[..., rank : rank + 1]), out

    # The SP entry scatter and the gather round-trip.
    full = torch.arange(24.0).reshape(2, 4, 3)
    shard = C.scatter_to_sequence_parallel_region(full, dim=1)
    assert torch.equal(shard, full[:, 2 * rank : 2 * rank + 2])
    assert torch.equal(C.gather_from_sequence_parallel_region(shard, dim=1), full)
    spmd = C.scatter_to_process_group_spmd(full, 1, C.SPMDRank(2).get_rank())
    assert torch.equal(spmd, shard)


@pytest.mark.multirank
def test_tp2_collectives_gather_reduce_and_reduce_scatter(tmp_path, monkeypatch):
    _spawn(_tp2_collectives, 2, tmp_path, monkeypatch)


# ---------------------------------------------------------- tp with cfg / dp axes


def _tp2_with_cfg_and_dp(rank: int) -> None:
    tp_rank, outer = rank % 2, rank // 2
    tp_members = [2 * outer, 2 * outer + 1]
    tp_sum = float(sum(r + 1 for r in tp_members))  # of every TP member's (rank + 1)

    pm.init_parallel_mesh(MeshSpec(cfg=2, tp=2))
    assert pm.get_tp_groups() == [[0, 1], [2, 3]]
    assert _ranks(pm.get_tp_group()) == tp_members
    assert _ranks(pm.get_cfg_group()) == [tp_rank, tp_rank + 2]
    assert pm.get_cp_group() == [[0], [1], [2], [3]]  # trivial axis: replica lists
    assert C.get_tp_rank() == tp_rank and pm.get_axis_rank("cfg") == outer

    # TP collectives stay inside this rank's TP group.
    mine = torch.full((2,), float(rank + 1))
    assert torch.equal(C.reduce_tp(mine), torch.full((2,), tp_sum))
    local = torch.tensor([[float(rank)]])
    assert torch.equal(C.gather_tp_dim(local, dim=-1), torch.tensor([tp_members]).float())
    partial = torch.arange(4.0).reshape(1, 4) * (rank + 1)
    total = torch.arange(4.0).reshape(1, 4) * tp_sum
    out = C.reduce_scatter_to_sequence_parallel_region(partial, dim=1)
    assert torch.equal(out, total[:, 2 * tp_rank : 2 * tp_rank + 2])

    # The CFG gather runs over the CFG group, next to the TP groups.
    cfg_gathered = C.gather_from_tensor_model_parallel_region_with_dim(
        local, 0, process_group=pm.get_cfg_group()
    )
    assert torch.equal(cfg_gathered, torch.tensor([[float(tp_rank)], [float(tp_rank + 2)]]))

    # The TP scatter of a global rank (SPMDRank.get_rank()) takes its TP coordinate's slice.
    full = torch.arange(8.0).reshape(2, 4)
    shard = C.scatter_to_process_group_spmd(full, 1, C.SPMDRank(2).get_rank())
    assert torch.equal(shard, full[:, 2 * tp_rank : 2 * tp_rank + 2])

    # DP replicas, each holding a TP world: the same TP groups, and DP groups across them.
    pm.destroy_parallel_mesh()
    pm.init_parallel_mesh(MeshSpec(dp=2, tp=2))
    assert _ranks(pm.get_tp_group()) == tp_members
    assert _ranks(pm._AXIS_GROUPS["dp"]) == [tp_rank, tp_rank + 2]
    assert torch.equal(C.reduce_tp(mine), torch.full((2,), tp_sum))


@pytest.mark.multirank
def test_tp2_mesh_with_cfg2_and_dp2_on_four_ranks(tmp_path, monkeypatch):
    _spawn(_tp2_with_cfg_and_dp, 4, tmp_path, monkeypatch)


# ------------------------------------------------------------------ an MLP layer


def _mlp(**row_kwargs) -> torch.nn.ModuleDict:
    """Column-parallel up-projection and row-parallel down-projection, as a DiT's FFN."""
    return torch.nn.ModuleDict(
        {
            "up": L.ColumnParallelLinear(8, 16, gather_output=False),
            "down": L.RowParallelLinear(16, 8, input_is_parallel=True, **row_kwargs),
        }
    )


def _mlp_layers(rank: int) -> None:
    # Integer-valued FP32 weights and inputs keep every partial sum exact, so tp=2 must
    # equal tp=1 bit for bit: any wiring mistake changes the result.
    gen = torch.Generator().manual_seed(0)

    def ints(*shape):
        return torch.randint(-3, 4, shape, generator=gen).float()

    weights = {
        "up.weight": ints(16, 8),
        "up.bias": ints(16),
        "down.weight": ints(8, 16),
        "down.bias": ints(8),
    }
    x = ints(2, 6, 8)  # [batch, sequence, hidden]

    def built(tp: int, **row_kwargs):
        mlp = _mlp(**row_kwargs)
        load_sharded_state_dict(mlp, weights, tp_size=tp, tp_rank=pm.get_tp_rank())
        # Frozen, as GpuComponent loads every model: on torch 2.9 an eager functional
        # all-gather along a dim other than 0 cannot take a tensor that requires grad.
        return mlp.requires_grad_(False)

    pm.init_parallel_mesh(MeshSpec())  # tp=1 in each process: the reference
    dense = built(1)
    expected = dense["down"](F.relu(dense["up"](x)))
    pm.destroy_parallel_mesh()

    pm.init_parallel_mesh(MeshSpec(tp=2))

    # Tensor parallel: the row-parallel projection all-reduces its partials.
    mlp = built(2)
    assert mlp["up"].weight.shape == (8, 8) and mlp["down"].weight.shape == (8, 8)
    assert torch.equal(mlp["down"](F.relu(mlp["up"](x))), expected)

    # Flux's merged reduce: partials kept, reduced over the layer's tensor_parallel_group.
    mlp = built(2, reduce_output=False, skip_bias_add=True)
    partial, bias = mlp["down"](F.relu(mlp["up"](x)))
    reduced = C.reduce_from_tensor_model_parallel_region(
        partial, process_group=mlp["down"].tensor_parallel_group
    )
    assert torch.equal(reduced + bias, expected)

    # Sequence parallel: the sequence shard is gathered before the column-parallel
    # projection and the row-parallel partials are reduce-scattered back to a shard.
    shard = C.scatter_to_sequence_parallel_region(x, dim=1)
    hidden = F.relu(mlp["up"](C.gather_from_sequence_parallel_region(shard, dim=1)))
    partial, bias = mlp["down"](hidden)
    out = C.reduce_scatter_to_sequence_parallel_region(partial, dim=1) + bias
    assert torch.equal(out, expected[:, 3 * rank : 3 * rank + 3])
    assert torch.equal(C.gather_from_sequence_parallel_region(out, dim=1), expected)


@pytest.mark.multirank
def test_column_row_parallel_mlp_at_tp2_and_with_sp_equals_tp1(tmp_path, monkeypatch):
    _spawn(_mlp_layers, 2, tmp_path, monkeypatch)
