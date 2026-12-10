"""Qwen-Image DiT at tp=2, and with SP, across two gloo ranks: the CUDA component equals tp=1.

As in test_cuda_flux_tp.py, spawned CPU processes run the ``torch.distributed`` path a
``torchrun`` launch takes on NCCL. Each rank builds ``CudaQwenImageTransformerApplication`` from
one diffusers safetensors file at tp=1 (the reference, no collective), then at tp=2 and at tp=2
with ``sp_enabled``: the load keeps this rank's shards, the Megatron layers reduce and gather over
the TP group, and SP splits both streams' tokens across it. Each runs a right-padded prompt whose
valid length is odd (under SP the trim keeps one masked row so the text splits evenly) and one
whose valid length is even (no mask left). The ranks bind ``difflet.ops`` to the CUDA backend's
ops (``DIFFLET_BACKEND=cuda``) on the CPU device.

FP32 throughout; TP changes the order of each row-parallel sum, so the outputs agree to rounding,
not bit for bit. A wrong shard, a missing reduce, an SP bias counted twice or a padding row left
unmasked moves them by far more.
"""

import datetime
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2
# Rope axes must be even (cos/sin pairs) and sum to attention_head_dim (8).
TINY = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=2,
    attention_head_dim=8,
    num_attention_heads=4,
    joint_attention_dim=24,
    guidance_embeds=False,
    axes_dims_rope=(2, 2, 4),
)
# 64x64 pixels -> 8x8 VAE latent -> 4x4 packed tokens = 16 image tokens; 8 text rows, padded.
IMAGE_TOKENS, TEXT_ROWS = 16, 8


def _inputs(valid: int) -> tuple:
    gen = torch.Generator().manual_seed(1)
    mask = torch.zeros(1, TEXT_ROWS, dtype=torch.bool)
    mask[:, :valid] = True
    return (
        torch.randn(1, IMAGE_TOKENS, 16, generator=gen),
        torch.tensor([0.5]),
        torch.randn(1, TEXT_ROWS, 24, generator=gen),
        mask,
        None,
    )


def _forward(transformer_dir: str, cache: Path, *, tp: int, sp: bool) -> list[torch.Tensor]:
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.backends.cuda.qwen_image.transformer import CudaQwenImageTransformerApplication
    from difflet.models.qwen_image.dit_config import QwenImageDiTConfig

    config = QwenImageDiTConfig.from_pretrained(
        transformer_dir,
        height=64,
        width=64,
        text_seq_len=TEXT_ROWS,
        tp_degree=tp,
        sp_enabled=sp,
        torch_dtype=torch.float32,
    )
    app = CudaQwenImageTransformerApplication(
        model_path=transformer_dir, config=config, device="cpu"
    )
    app.compile(str(cache))
    app.load(str(cache))
    try:
        transformer = app.module.transformer
        assert transformer.transformer_blocks[0].attn.heads == TINY["num_attention_heads"] // tp
        assert getattr(transformer, "sp_enabled", False) is sp
        with torch.no_grad():
            return [app(*_inputs(valid)) for valid in (5, 6)]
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
        for want, got_tp, got_sp in zip(dense, tp2, sp2):
            assert want.shape == got_tp.shape == got_sp.shape == (1, IMAGE_TOKENS, 16)
            assert want.abs().max() > 0.1  # a real signal, not a zero output on every path
            torch.testing.assert_close(got_tp, want, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(got_sp, want, rtol=1e-5, atol=1e-5)
        # The two prompts differ, so the padding mask reached the attention on every path.
        assert not torch.allclose(dense[0], dense[1], rtol=1e-3, atol=1e-3)
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_qwen_dit_at_tp2_and_with_sp_equals_tp1_on_two_ranks(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import QwenImageTransformer2DModel
    from safetensors.torch import save_file

    torch.manual_seed(0)
    reference = QwenImageTransformer2DModel(**TINY).eval()
    transformer = tmp_path / "transformer"
    transformer.mkdir()
    (transformer / "config.json").write_text(json.dumps({**TINY, "axes_dims_rope": [2, 2, 4]}))
    state = {k: v.detach().clone().contiguous() for k, v in reference.state_dict().items()}
    save_file(state, str(transformer / "diffusion_pytorch_model.safetensors"))

    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_qwen_image_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(str(tmp_path / "rendezvous"), str(transformer), str(tmp_path / "cache")),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group
