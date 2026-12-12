"""HunyuanVideo DiT at tp=2, and with SP, across two gloo ranks: the CUDA component equals tp=1.

As in test_cuda_flux_tp.py, spawned CPU processes run the ``torch.distributed`` path a
``torchrun`` launch takes on NCCL. Each rank builds ``CudaHunyuanVideoTransformerApplication``
from one diffusers checkpoint at tp=1 (the reference, with its reference-rounding swaps and no
collective), then at tp=2 and at tp=2 with ``sp_enabled``: the load keeps this rank's shards
(the AdaLN modulation linears included), the Megatron layers reduce and gather over the TP
group, and SP shards the video stream of the dual-stream blocks. Two of the five text tokens are
padding, so the compact joint mask is exercised too. The ranks bind ``difflet.ops`` to the CUDA
backend's ops (``DIFFLET_BACKEND=cuda``) on the CPU device.

FP32 throughout; TP changes the order of each row-parallel sum, so the outputs agree to rounding,
not bit for bit. A wrong shard, a missing reduce or an SP bias counted twice moves them by far
more.
"""

import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2
# Four heads split two ways; rope axes are even and sum to attention_head_dim (8).
TINY = dict(
    in_channels=2,
    out_channels=2,
    num_attention_heads=4,
    attention_head_dim=8,
    num_layers=2,
    num_single_layers=2,
    num_refiner_layers=1,
    mlp_ratio=2.0,
    text_embed_dim=12,
    pooled_projection_dim=8,
    rope_axes_dim=(2, 2, 4),
)
# 32x32 pixels and 9 frames -> a 3x4x4 latent -> 3x2x2 = 12 video tokens; 5 text tokens.
SHAPE = dict(height=32, width=32, num_frames=9)
TEXT_TOKENS, VALID_TEXT_TOKENS = 5, 3


def _inputs():
    g = torch.Generator().manual_seed(2)
    return (
        torch.randn(1, 2, 3, 4, 4, generator=g),
        torch.tensor([973.125], dtype=torch.float32),
        torch.randn(1, TEXT_TOKENS, 12, generator=g),
        torch.arange(TEXT_TOKENS)[None] < VALID_TEXT_TOKENS,
        torch.randn(1, 8, generator=g),
        torch.tensor([6000.0]),
    )


def _forward(transformer_dir: str, cache: Path, *, tp: int, sp: bool) -> torch.Tensor:
    from difflet.backends.cuda.hunyuan_video.dit_config import HunyuanVideoDiTConfig
    from difflet.backends.cuda.hunyuan_video.transformer import (
        CudaHunyuanVideoTransformerApplication,
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm

    config = HunyuanVideoDiTConfig(
        **TINY,
        **SHAPE,
        text_seq_len=TEXT_TOKENS,
        tp_degree=tp,
        sp_enabled=sp,
        torch_dtype=torch.float32,
    )
    app = CudaHunyuanVideoTransformerApplication(
        model_path=transformer_dir, config=config, device="cpu"
    )
    app.compile(str(cache))
    app.load(str(cache), skip_warmup=True)
    try:
        dual, single = app.module.transformer_blocks[0], app.module.single_transformer_blocks[0]
        assert dual.attn.heads == TINY["num_attention_heads"] // tp
        assert dual.attn.sp_enabled is sp
        # The modulation linears hold this rank's rows; tp=1 keeps the reference layers.
        assert dual.norm1.linear.weight.shape[0] == 6 * 32 // tp
        assert single.norm.linear.weight.shape[0] == 3 * 32 // tp
        expected_swaps = (
            {"projections": 2, "biased_rows": 10}
            if tp == 1
            else {
                "projections": 0,
                "biased_rows": 0,
            }
        )
        assert app.numerics_swaps == expected_swaps
        with torch.no_grad():
            return app(*_inputs(), return_dict=False)[0]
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
    try:
        cache = Path(cache_root) / f"rank{rank}"
        dense = _forward(transformer_dir, cache / "tp1", tp=1, sp=False)
        tp2 = _forward(transformer_dir, cache / "tp2", tp=2, sp=False)
        sp2 = _forward(transformer_dir, cache / "tp2-sp", tp=2, sp=True)
        assert dense.shape == tp2.shape == sp2.shape == (1, 2, 3, 4, 4)
        assert dense.abs().max() > 0.1  # a real signal, not a zero output on every path
        torch.testing.assert_close(tp2, dense, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sp2, dense, rtol=1e-5, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_hunyuan_dit_at_tp2_and_with_sp_equals_tp1_on_two_ranks(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import HunyuanVideoTransformer3DModel

    torch.manual_seed(21)
    transformer = tmp_path / "transformer"
    HunyuanVideoTransformer3DModel(**TINY).eval().save_pretrained(transformer)

    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_hunyuan_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(str(tmp_path / "rendezvous"), str(transformer), str(tmp_path / "cache")),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group
