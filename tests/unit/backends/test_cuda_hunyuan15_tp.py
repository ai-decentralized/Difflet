"""HunyuanVideo 1.5 DiT at tp=2, and with SP, across two gloo ranks: the CUDA component equals
tp=1.

As in test_cuda_flux_tp.py, spawned CPU processes run the ``torch.distributed`` path a
``torchrun`` launch takes on NCCL. Each rank builds ``CudaHunyuanVideo15TransformerApplication``
from one diffusers checkpoint at tp=1 (the reference, no collective), then at tp=2 and at tp=2
with ``sp_enabled``: the load keeps this rank's shards (the AdaLN modulation linears included),
the Megatron layers reduce and gather over the TP group, and SP shards the video stream of the
dual-stream blocks. Both attention paths run: the prefix path the compiled blocks take, and the
joint path of eager blocks (packed projections and the fused Q/K op, whose PyTorch reference
stands in for the CUDA kernel on the CPU). Two of the five text tokens and two of the four glyph
tokens are padding. The ranks bind ``difflet.ops`` to the CUDA backend's ops
(``DIFFLET_BACKEND=cuda``) on the CPU device.

FP32 throughout. TP changes the order of each row-parallel sum, so tp=2 agrees with tp=1 to
rounding, not bit for bit; a wrong shard, a missing reduce or a bias added twice moves it by far
more. SP adds its row-parallel bias once after the reduce-scatter, as TP adds it after the
all-reduce, so at two ranks SP equals TP exactly.
"""

import contextlib
import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2
HEADS, INNER = 2, 16  # test_cuda_hunyuan15_transformer's TINY: one head per rank at tp=2


def _forward(transformer_dir: str, cache: Path, *, tp: int, sp: bool, joint: bool):
    from difflet.backends.cuda.hunyuan_video_15 import modeling
    from difflet.backends.cuda.hunyuan_video_15.transformer import (
        CudaHunyuanVideo15TransformerApplication,
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from tests.unit.backends.test_cuda_hunyuan15_transformer import TINY, _config, _inputs

    config = _config(tp_degree=tp, sp_enabled=sp)
    app = CudaHunyuanVideo15TransformerApplication(
        model_path=transformer_dir, config=config, device="cpu"
    )
    app.compile(str(cache))
    app.load(str(cache), skip_warmup=True)
    try:
        model = app.module
        block = model.transformer_blocks[0]
        assert block.attn.heads == HEADS // tp
        assert model.sequence_parallel is (sp and tp > 1)
        # This rank's rows of the modulation linears; tp=1 keeps them whole.
        assert block.norm1.linear.weight.shape[0] == 6 * INNER // tp
        assert block.norm1_context.linear.weight.shape[0] == 6 * INNER // tp
        assert block.attn.to_out[0].weight.shape[1] == INNER // tp
        assert type(block.ff).__name__ == ("_SequenceParallelFeedForward" if sp else "FeedForward")
        if joint:
            # The load-time swap packs only on a CUDA device; pack here, on the CPU.
            model.pack_attention_projections()
            assert model.transformer_blocks[0].attn._packed_qkv_weight.shape[0] == 3 * INNER // tp
        calls = []
        real = modeling.fused_joint_qk_norm_rope
        modeling.fused_joint_qk_norm_rope = lambda *a: calls.append(1) or real(*a)
        try:
            with torch.no_grad():
                output = app(**_inputs(), return_dict=False)[0]
        finally:
            modeling.fused_joint_qk_norm_rope = real
        assert len(calls) == (TINY["num_layers"] if joint else 0)
        return output
    finally:
        pm.destroy_parallel_mesh()


def _worker(rank: int, init_file: str, transformer_dir: str, cache_root: str) -> None:
    os.environ.update(WORLD_SIZE=str(WORLD), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD,
        timeout=datetime.timedelta(seconds=120),
    )
    from difflet.backends.cuda.hunyuan_video_15 import modeling, qk_norm_rope
    from tests.unit.backends.test_cuda_hunyuan15_joint_attention import _reference

    # The fused op's PyTorch reference as its CPU kernel; the joint path pins cuDNN SDPA,
    # which CPU tensors cannot use.
    qk_norm_rope.fused_joint_qk_norm_rope.register_kernel("cpu")(_reference)
    modeling.sdpa_kernel = lambda backends: contextlib.nullcontext()
    try:
        cache = Path(cache_root) / f"rank{rank}"
        dense = _forward(transformer_dir, cache / "tp1", tp=1, sp=False, joint=False)
        assert dense.shape == (1, 4, 3, 2, 2)
        assert dense.abs().max() > 0.1  # a real signal, not a zero output on every path
        for joint in (False, True):
            path = "joint" if joint else "prefix"
            tp2 = _forward(transformer_dir, cache / f"tp2-{path}", tp=2, sp=False, joint=joint)
            sp2 = _forward(transformer_dir, cache / f"tp2sp-{path}", tp=2, sp=True, joint=joint)
            torch.testing.assert_close(tp2, dense, rtol=1e-5, atol=1e-5)
            assert torch.equal(sp2, tp2), path
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_hv15_dit_at_tp2_and_with_sp_equals_tp1_on_two_ranks(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import HunyuanVideo15Transformer3DModel

    from tests.unit.backends.test_cuda_hunyuan15_transformer import TINY

    torch.manual_seed(21)
    reference = HunyuanVideo15Transformer3DModel(**TINY).eval()
    # Random Q/K norm weights, so a norm bound to the wrong stream or head shard shows.
    g = torch.Generator().manual_seed(23)
    for block in reference.transformer_blocks:
        for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            weight = getattr(block.attn, name).weight
            weight.data.copy_(torch.rand(weight.shape, generator=g) + 0.5)
    transformer = tmp_path / "transformer"
    reference.save_pretrained(transformer)

    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_hunyuan15_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(str(tmp_path / "rendezvous"), str(transformer), str(tmp_path / "cache")),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group
