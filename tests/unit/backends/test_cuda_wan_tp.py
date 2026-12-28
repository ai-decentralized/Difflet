"""A Wan DiT expert at tp=2, and with SP, across two gloo ranks: the CUDA expert equals tp=1.

As in test_cuda_flux_tp.py, spawned CPU processes run the path a ``torchrun`` launch takes on
NCCL, with ``difflet.ops`` bound to the CUDA backend's ops. Each sharded layout runs through the
modeling's block forward (CPU, ``--torch-compile``) and through ``fused_block_forward`` (a bf16
expert in eager mode on a GPU), whose Triton kernels are replaced here by the torch arithmetic they
fuse, so its tensor-parallel wiring runs as written; test_cuda_wan_fused_block.py checks the
kernels on a GPU. FP32 throughout: TP reorders each row-parallel sum, so outputs agree to rounding;
a wrong shard, a missing reduce, a q/k norm over one rank's heads or an SP bias counted twice moves
them by far more.
"""

import datetime
import os
import types
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

WORLD = 2
TINY = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=4,
    attention_head_dim=8,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=32,
    ffn_dim=32,
    num_layers=2,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
)
# 32x32 pixels, 5 frames -> a 2x4x4 latent, 8 patch tokens: 4 per rank under SP.
GEOMETRY = dict(height=32, width=32, num_frames=5, text_seq_len=6)
LAYOUTS = (
    ("tp2", 2, False, False),
    ("tp2-sp", 2, True, False),
    ("tp2-fused", 2, False, True),
    ("tp2-sp-fused", 2, True, True),
)


def _inputs():
    gen = torch.Generator().manual_seed(1)
    return (
        torch.randn(1, 4, 2, 4, 4, generator=gen),
        torch.tensor([500.0]),
        torch.randn(1, 6, 16, generator=gen),
    )


def _use_torch_kernels() -> None:
    """Replace the fused forward's Triton kernels with the torch arithmetic they fuse."""
    from difflet.backends.cuda.wan import fused_block
    from difflet.ops import apply_rotary_emb_slices

    def layer_norm(x, eps, *, weight=None, bias=None, shift=None, scale=None):
        y = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
        if weight is not None:
            y = y * weight.float() + bias.float()
        if shift is not None:
            y = y * (1 + scale) + shift
        return y.to(x.dtype)

    def gated_residual(residual, update, gate):
        return (residual.float() + update.float() * gate).to(residual.dtype)

    def rms_norm_rotary(x, weight, eps, cos, sin, head_dim, *, rstd=None):
        xf = x.float()
        if rstd is None:
            rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        else:
            rstd = rstd.view(*x.shape[:2], 1)
        y = (xf * rstd * weight.float()).to(x.dtype)
        if cos is None:
            return y
        return apply_rotary_emb_slices(y.unflatten(-1, (-1, head_dim)), cos, sin).flatten(-2)

    def residual_layer_norm(residual, update, eps, *, gate=None, **norm):
        total = residual + update if gate is None else gated_residual(residual, update, gate)
        return total, layer_norm(total, eps, **norm)

    fused_block.layer_norm = layer_norm
    fused_block.gated_residual = gated_residual
    fused_block.residual_layer_norm = residual_layer_norm
    fused_block.rms_norm_rotary = rms_norm_rotary
    fused_block.sum_squares = lambda x: x.float().pow(2).sum(-1).flatten()


def _forward(transformer_dir: str, cache: Path, *, tp: int, sp: bool, fused: bool) -> dict:
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.backends.cuda.wan import fused_block
    from difflet.backends.cuda.wan.transformer import CudaWanTransformerApplication
    from difflet.models.wan.dit_config import WanDiTConfig
    from difflet.pipeline.parallel_mesh import MeshSpec

    config = WanDiTConfig.from_pretrained(
        transformer_dir, **GEOMETRY, torch_dtype=torch.float32, tp_degree=tp, sp_enabled=sp
    )
    app = CudaWanTransformerApplication(model_path=transformer_dir, config=config, device="cpu")
    assert app.config == MeshSpec(tp=tp)
    app.compile(str(cache))
    app.load(str(cache), skip_warmup=True)
    try:
        module = app.module
        heads, inner = TINY["num_attention_heads"], TINY["num_attention_heads"] * 8
        for block in module.blocks:
            assert block.attn1.local_heads == heads // tp and block.attn1.sp_enabled is sp
            # This rank's rows of every column-parallel weight, its columns of every row one.
            assert tuple(block.attn1.to_q.weight.shape) == (inner // tp, inner)
            assert tuple(block.attn2.to_out[0].weight.shape) == (inner, inner // tp)
            assert tuple(block.ffn.net_in.weight.shape) == (TINY["ffn_dim"] // tp, inner)
            # The q/k norms load whole; the forward slices them to this rank's heads.
            assert tuple(block.attn1.norm_q.weight.shape) == (inner,)
            if fused:
                assert fused_block._fits(block)
                block.forward = types.MethodType(fused_block.fused_block_forward, block)
        seen = []
        module.blocks[0].register_forward_pre_hook(
            lambda _m, args: seen.append(
                (
                    int(args[0].shape[1]),
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                )
            )
        )
        with torch.no_grad():
            out = app(*_inputs())
        return {"out": out, "block_tokens": seen[0][0], "bf16_reductions": seen[0][1]}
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
        _use_torch_kernels()
        cache = Path(cache_root) / f"rank{rank}"
        dense = _forward(transformer_dir, cache / "tp1", tp=1, sp=False, fused=False)
        assert dense["out"].shape == (1, 4, 2, 4, 4)
        assert dense["out"].abs().max() > 0.1  # a real signal, not a zero output on every path
        assert dense["block_tokens"] == 8
        for name, tp, sp, fused in LAYOUTS:
            result = _forward(transformer_dir, cache / name, tp=tp, sp=sp, fused=fused)
            torch.testing.assert_close(result["out"], dense["out"], rtol=1e-5, atol=1e-5)
            # SP carries this rank's half of the patch tokens through the blocks.
            assert result["block_tokens"] == (4 if sp else 8), name
            # A sharded forward keeps its GEMMs' split-K partial sums in FP32.
            assert result["bf16_reductions"] is False, name
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_wan_expert_at_tp2_and_with_sp_equals_tp1_on_two_ranks(tmp_path, monkeypatch):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    reference = WanTransformer3DModel(**TINY).eval()
    # diffusers initialises the q/k norm weights to one; random ones make a norm sliced to the
    # wrong heads, or not sliced, visible.
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if ".norm_q." in name or ".norm_k." in name:
                param.copy_(1 + 0.5 * torch.randn_like(param))
    reference.save_pretrained(str(tmp_path / "transformer"))

    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_wan_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(
            str(tmp_path / "rendezvous"),
            str(tmp_path / "transformer"),
            str(tmp_path / "cache"),
        ),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group
