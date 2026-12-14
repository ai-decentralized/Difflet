"""MiniMax-H3 on CUDA at tp=2, on the CPU: the transformer component equals tp=1, the text
encoder equals it bit for bit, and a rank loads exactly its rows of the checkpoint.

As in test_cuda_flux_tp.py, spawned CPU processes run the ``torch.distributed`` path a
``torchrun`` launch takes on NCCL; the Megatron layers reduce and gather over the TP group. FP32
throughout: TP changes the order of each row-parallel sum, so the transformer's outputs agree to
rounding, not bit for bit. A wrong shard, a missing reduce or SwiGLU rows taken as one contiguous
slice move them by far more. The text encoder's ranks each run whole layers, so its output must
not change at all.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from difflet.backends.cuda.ops_impl import parallel_mesh
from difflet.pipeline.parallel_mesh import MeshSpec

WORLD = 2
# Four heads: two per rank at tp=2. Every sharded width (FFN 64, AdaLN 6 x 64 x 3, the text
# embedder's 64 and the output modulation's 128 columns) divides by two. The rotary tables
# cover 3 x 2 x 4 = 24 of each head's 32 dims.
TINY = dict(
    num_attention_heads=4,
    attention_head_dim=32,
    hidden_size=64,
    num_layers=2,
    num_refiner_layers=1,
    ffn_dim=64,
    in_channels=2,
    audio_in_channels=3,
    patch_size=(1, 1, 1),
    text_dim=4,
    freq_dim=4,
    time_embed_hidden_dim=16,
    time_embed_dim=8,
    rope_freq_dim=4,
)


def _transformer_checkpoint(path: Path) -> None:
    """The reference port's random FP32 weights, in several safetensors files."""
    from difflet.models.minimax_h3.modeling_minimax_h3 import MiniMaxH3Transformer3DModel

    torch.manual_seed(0)
    model = MiniMaxH3Transformer3DModel(**TINY).eval()
    for norm in (m for m in model.modules() if isinstance(m, nn.RMSNorm)):
        nn.init.normal_(norm.weight, 1.0, 0.2)
    model.save_pretrained(path, max_shard_size="40KB")


def _dit_inputs():
    torch.manual_seed(1)
    return (
        torch.randn(1, 2, 2),  # video rows
        torch.randn(1, 2, 3),  # audio rows
        torch.randn(1, 2, 4),  # text
        torch.tensor([0.3, 0.7]),  # the step's unique timesteps
        torch.tensor([1, 0, 0, 1, 1, 1]),  # each row's entry
        torch.tensor([1, 2, 2, 0, 0, 1]),  # token tags
        torch.arange(6).unsqueeze(1).expand(-1, 3).float(),
        torch.tensor([3, 4]),
        torch.tensor([1, 2]),
        torch.tensor([0, 5]),
    )


def _transformer(path: Path, cache: Path, *, tp: int, dtype=torch.float32):
    from difflet.backends.cuda.minimax_h3.transformer import CudaMiniMaxH3TransformerApplication

    component = CudaMiniMaxH3TransformerApplication(
        model_path=str(path), device="cpu", tp_degree=tp
    )
    component.dtype = dtype  # the product's BF16, or FP32 for a comparison at rounding level
    component.compile(str(cache))
    component.load(str(cache))
    return component


def _dit_forward(path: Path, cache: Path, *, tp: int):
    component = _transformer(path, cache, tp=tp)
    try:
        module = component.module
        assert module.transformer_blocks[0].attn.heads == TINY["num_attention_heads"] // tp
        assert (
            module.token_refiner.refiner_blocks[0].attn.heads == TINY["num_attention_heads"] // tp
        )
        with torch.no_grad():
            return component(*_dit_inputs())
    finally:
        parallel_mesh.destroy_parallel_mesh()


def _text_checkpoint(directory: Path) -> None:
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 51,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "pad_token_id": 0,
            "max_position_embeddings": 64,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
        image_token_id=29,
        video_token_id=30,
        vision_start_token_id=28,
        vision_end_token_id=31,
    )
    with torch.random.fork_rng(), torch.device("cpu"):
        torch.manual_seed(5)
        full = Qwen3VLForConditionalGeneration(config)
    full.save_pretrained(directory, max_shard_size="100KB")


def _text_forward(directory: Path, *, tp: int, rank: int):
    from difflet.backends.cuda.minimax_h3.text_encoder import load_text_encoder

    parallel_mesh.init_parallel_mesh(MeshSpec(tp=tp))
    try:
        encoder = load_text_encoder(
            directory,
            dtype=torch.float32,
            device="cpu",
            tp_degree=tp,
            tp_rank=rank if tp > 1 else 0,
        )
        layers = encoder.language_model.layers
        held = [i for i, layer in enumerate(layers) if any(True for _ in layer.parameters())]
        # 50 layers in two blocks of 25: rank 0 holds the first block, rank 1 the second.
        expected = range(50) if tp == 1 else range(25 * rank, 25 * rank + 25)
        assert held == list(expected)
        torch.manual_seed(0)
        # A 4x4 image in 2x2 patches: four image tokens between the vision start and end tokens.
        ids = torch.tensor([[1, 2, 28, 29, 29, 29, 29, 31, 3, 4]])
        with torch.inference_mode():
            text = encoder.language_model(input_ids=ids, use_cache=False).last_hidden_state
            image = encoder(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                pixel_values=torch.randn(4, 3 * 2 * 2),
                image_grid_thw=torch.tensor([[1, 2, 2]]),
                mm_token_type_ids=(ids == 29).to(torch.int32),
                use_cache=False,
            ).last_hidden_state
        return text, image
    finally:
        parallel_mesh.destroy_parallel_mesh()


def _worker(rank: int, init_file: str, root: str, with_text: bool) -> None:
    from tests.unit.backends import minimax_h3_reference_ops as reference

    os.environ.update(WORLD_SIZE=str(WORLD), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD,
        timeout=datetime.timedelta(seconds=120),
    )
    reference.register_cpu_kernels()
    root = Path(root)
    try:
        cache = root / "cache" / f"rank{rank}"
        dense = _dit_forward(root / "transformer", cache / "tp1", tp=1)
        sharded = _dit_forward(root / "transformer", cache / "tp2", tp=2)
        for full, split in zip(dense, sharded):
            assert full.abs().max() > 0.1  # a real signal on every path
            torch.testing.assert_close(split, full, rtol=1e-5, atol=1e-5)
        if with_text:
            for full, split in zip(
                _text_forward(root / "text_encoder", tp=1, rank=rank),
                _text_forward(root / "text_encoder", tp=2, rank=rank),
            ):
                assert full.abs().max() > 0.1
                assert torch.equal(split, full)
    finally:
        dist.destroy_process_group()


@pytest.mark.multirank
def test_the_transformer_and_text_encoder_at_tp2_equal_tp1_on_two_ranks(tmp_path, monkeypatch):
    import transformers

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    _transformer_checkpoint(tmp_path / "transformer")
    # H3's text encoder is transformers 5's Qwen3-VL (the CUDA profile pins it).
    with_text = int(transformers.__version__.split(".")[0]) >= 5
    if with_text:
        _text_checkpoint(tmp_path / "text_encoder")
    # The ranks import the modeling fresh, bound to the CUDA backend's ops.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle ``_worker`` by this module's importlib name
    # (``unit.backends.test_cuda_minimax_h3_tp``), so put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path), with_text),
        nprocs=WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent process never joined a group


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_loads_its_rows_of_each_sharded_tensor(tmp_path, monkeypatch, rank):
    """At tp=2 without a process group (the load runs no collective): every sharded tensor of
    the BF16 component is this rank's slice of the checkpoint's, and a SwiGLU projection holds
    its rank's rows of the value half followed by its rows of the gate half."""
    from safetensors.torch import load_file

    from difflet.backends.cuda.minimax_h3.modeling import SwiGLUProjection

    _transformer_checkpoint(tmp_path)
    full = {}
    for shard in tmp_path.glob("*.safetensors"):
        full.update(load_file(shard))
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("RANK", str(rank))
    parallel_mesh.destroy_parallel_mesh()
    try:
        module = _transformer(tmp_path, tmp_path / "cache", tp=2, dtype=torch.bfloat16).module
    finally:
        parallel_mesh.destroy_parallel_mesh()

    def rows(tensor, dim):
        return tensor.chunk(2, dim=dim)[rank]

    ffn = TINY["ffn_dim"]
    checked = 0
    for name, tensor in module.state_dict().items():
        want = full[name]
        owner = module.get_submodule(name.rpartition(".")[0])
        if isinstance(owner, SwiGLUProjection):
            value, gate = want[:ffn], want[ffn:]
            want = torch.cat([rows(value, 0), rows(gate, 0)])
        elif getattr(owner, "_difflet_shard", {}).get(name.rpartition(".")[2]) is not None:
            want = rows(want, owner._difflet_shard[name.rpartition(".")[2]])
            checked += 1
        assert torch.equal(tensor, want.to(tensor.dtype)), name
    blocks = TINY["num_layers"] + TINY["num_refiner_layers"]
    # Q, K, V, out and the FFN output per block; AdaLN per main block; the text embedder and
    # the output modulation (weight and bias of the column-parallel layers).
    assert checked == blocks * 5 + TINY["num_layers"] * 2 + 2 * 2
    assert module.proj_in.weight.dtype == torch.float32  # the FP32 modules stay whole and FP32


def test_without_a_tensor_parallel_degree_the_module_is_unsharded(tmp_path):
    from difflet.backends.cuda.minimax_h3.modeling import SwiGLUProjection

    _transformer_checkpoint(tmp_path)
    parallel_mesh.destroy_parallel_mesh()
    try:
        module = _transformer(tmp_path, tmp_path / "cache", tp=1, dtype=torch.bfloat16).module
    finally:
        parallel_mesh.destroy_parallel_mesh()
    assert not any(isinstance(m, SwiGLUProjection) for m in module.modules())
    assert type(module.transformer_blocks[0].attn.to_q) is nn.Linear


@pytest.mark.parametrize("tp", [2, 3, 4, 8])
def test_the_text_encoder_s_layers_split_into_contiguous_blocks(tp):
    from difflet.backends.cuda.minimax_h3.text_encoder import layer_owner

    owners = [layer_owner(i, 50, tp) for i in range(50)]
    assert owners == sorted(owners) and set(owners) == set(range(tp))
    sizes = [owners.count(r) for r in range(tp)]
    assert max(sizes) - min(sizes) <= 1
