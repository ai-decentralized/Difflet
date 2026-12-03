"""Flux DiT at tp=2, and with SP, across two gloo ranks: the CUDA component equals tp=1.

As in test_cuda_tp_collectives.py, spawned CPU processes run the ``torch.distributed`` path a
``torchrun`` launch takes on NCCL. Each rank builds ``CudaFluxTransformerApplication`` from one
diffusers safetensors file at tp=1 (the reference, no collective), then at tp=2 and at tp=2 with
``sp_enabled``: the load keeps this rank's shards, the Megatron layers reduce and gather over the
TP group, and SP shards the image stream of the double-stream blocks. The ranks bind
``difflet.ops`` to the CUDA backend's ops (``DIFFLET_BACKEND=cuda``) on the CPU device.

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
# Rope axes must be even (cos/sin pairs) and sum to attention_head_dim (8).
TINY = dict(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=4,
    joint_attention_dim=16,
    pooled_projection_dim=8,
    axes_dims_rope=(2, 2, 4),
)
# 64x64 pixels -> 8x8 VAE latent -> 4x4 packed tokens = 16 image tokens; 6 text tokens.
IMAGE_TOKENS, TEXT_TOKENS = 16, 6


def _inputs():
    from diffusers import FluxPipeline

    gen = torch.Generator().manual_seed(1)
    return dict(
        hidden_states=torch.randn(1, IMAGE_TOKENS, 4, generator=gen),
        encoder_hidden_states=torch.randn(1, TEXT_TOKENS, 16, generator=gen),
        pooled_projections=torch.randn(1, 8, generator=gen),
        timestep=torch.tensor([0.5]),
        img_ids=FluxPipeline._prepare_latent_image_ids(1, 4, 4, "cpu", torch.float32),
        txt_ids=torch.zeros(TEXT_TOKENS, 3),
        guidance=torch.tensor([3.5]),
    )


def _forward(transformer_dir: str, cache: Path, *, tp: int, sp: bool) -> torch.Tensor:
    from difflet.backends.cuda.flux.transformer import (
        CudaFluxTransformerApplication,
        FluxDiTAdapter,
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.models.flux.dit_config import FluxDiTConfig

    config = FluxDiTConfig(
        **TINY,
        out_channels=None,
        guidance_embeds=True,
        height=64,
        width=64,
        tp_degree=tp,
        sp_enabled=sp,
        torch_dtype=torch.float32,
    )
    app = CudaFluxTransformerApplication(model_path=transformer_dir, config=config, device="cpu")
    app.compile(str(cache))
    app.load(str(cache), skip_warmup=True)
    try:
        attn = app.module.transformer_blocks[0].attn
        assert attn.heads == TINY["num_attention_heads"] // tp and attn.sp_enabled is sp
        with torch.no_grad():
            return FluxDiTAdapter(app)(**_inputs(), return_dict=False)[0]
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
        assert dense.shape == tp2.shape == sp2.shape == (1, IMAGE_TOKENS, 4)
        assert dense.abs().max() > 0.1  # a real signal, not a zero output on every path
        torch.testing.assert_close(tp2, dense, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sp2, dense, rtol=1e-5, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_flux_dit_at_tp2_and_with_sp_equals_tp1_on_two_ranks(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import FluxTransformer2DModel
    from safetensors.torch import save_file

    torch.manual_seed(0)
    reference = FluxTransformer2DModel(**TINY, guidance_embeds=True).eval()
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    state = {k: v.detach().clone().contiguous() for k, v in reference.state_dict().items()}
    save_file(state, str(transformer / "diffusion_pytorch_model.safetensors"))

    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_flux_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(str(tmp_path / "rendezvous"), str(transformer), str(tmp_path / "cache")),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group
