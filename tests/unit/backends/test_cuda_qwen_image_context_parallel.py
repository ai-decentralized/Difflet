"""Qwen-Image context parallelism on the CUDA backend, on CPU ranks under gloo.

Two spawned ranks with ``DIFFLET_BACKEND=cuda`` run a tiny DiT with ``cp_degree=2``: each
carries half of the image tokens through the blocks, attends across the CP group (Ulysses, ring
or gather-KV) in one GPU's ``[text ‖ image]`` order and all-gathers the image rows before
``norm_out``, which must equal one process running the whole sequence (FP32). The component
runs a prompt whose padding the trim removes; the model directly runs a batch of two prompts of
different lengths, whose padding stays masked.
"""

import datetime
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from difflet.pipeline.parallel_mesh import MeshSpec

CP = 2
TINY = dict(
    patch_size=2,
    in_channels=16,
    out_channels=4,
    num_layers=2,
    attention_head_dim=32,
    # Four heads: Ulysses at cp=2 exchanges them in two head blocks.
    num_attention_heads=4,
    joint_attention_dim=64,
    guidance_embeds=False,
    axes_dims_rope=[8, 12, 12],
)
# 64x64: an 8x8 latent in 2x2 patches, 16 image tokens, 8 per rank.
SHAPE = dict(height=64, width=64, text_seq_len=8)
IMAGE_TOKENS = 16


@pytest.fixture(autouse=True)
def _cpu_ops_unless_set(monkeypatch):
    # With no backend set, bind difflet.ops to the CPU ops (a Neuron host would bind Neuron's).
    monkeypatch.setenv("DIFFLET_BACKEND", os.environ.get("DIFFLET_BACKEND") or "cpu")


@pytest.fixture(autouse=True)
def _clean_mesh():
    # The CUDA mesh is process-global and idempotent only for an equal spec: the cp=2
    # component built here must not outlive its test.
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm

    pm.destroy_parallel_mesh()
    yield
    pm.destroy_parallel_mesh()


def _config(directory: Path, **overrides):
    from difflet.models.qwen_image.dit_config import QwenImageDiTConfig

    return QwenImageDiTConfig.from_pretrained(
        directory, **SHAPE, torch_dtype=torch.float32, **overrides
    )


def _checkpoint(directory: Path) -> None:
    from safetensors.torch import save_file

    from difflet.models.qwen_image.modeling_qwen_image import _QwenImageTransformerTraceModule

    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(TINY))
    torch.manual_seed(42)
    module = _QwenImageTransformerTraceModule(_config(directory))
    # The q/k RMSNorm weights start at one; random ones make the norms' wiring (and so the
    # rotary rows each rank applies) visible in the output.
    g = torch.Generator().manual_seed(23)
    for name, param in module.named_parameters():
        if ".attn.norm_" in name:
            param.data.copy_(torch.rand(param.shape, generator=g) + 0.5)
    state = {k[len("transformer.") :]: v.contiguous() for k, v in module.state_dict().items()}
    save_file(state, directory / "model.safetensors")


def _model(directory: Path, **overrides):
    from difflet.backends._torch_megatron.checkpoint import load_checkpoint_into
    from difflet.backends.cuda.qwen_image.modeling import CudaQwenImageTransformer

    model = CudaQwenImageTransformer(_config(directory, **overrides)).eval()
    load_checkpoint_into(
        model, str(directory), tp_size=1, tp_rank=0, prefix="transformer.", strict=True
    )
    return model


def _inputs(valid=(5,)):
    """Right-padded prompts of ``valid`` tokens each, as the text encoder pads them."""
    g = torch.Generator().manual_seed(0)
    batch = len(valid)
    mask = torch.arange(SHAPE["text_seq_len"]) < torch.tensor(valid).view(-1, 1)
    text = torch.randn(batch, SHAPE["text_seq_len"], TINY["joint_attention_dim"], generator=g)
    return (
        torch.randn(batch, IMAGE_TOKENS, TINY["in_channels"], generator=g),
        torch.full((batch,), 0.6),
        text * mask[..., None],
        mask,
        None,
    )


def _cp_worker(rank: int, directory: str, work_dir: str, cp_mode: str) -> None:
    os.environ.update(WORLD_SIZE=str(CP), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{work_dir}/rendezvous",
        rank=rank,
        world_size=CP,
        timeout=datetime.timedelta(seconds=60),
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm

    try:
        from difflet.backends.cuda.qwen_image import modeling
        from difflet.backends.cuda.qwen_image.transformer import (
            CudaQwenImageTransformerApplication,
        )

        directory, work_dir = Path(directory), Path(work_dir)
        overrides = dict(context_parallel_enabled=True, cp_mode=cp_mode)
        calls = []

        def recorder(real, mask):
            def record(*args, **kwargs):
                calls.append((kwargs["text_first"], kwargs[mask] is not None))
                return real(*args, **kwargs)

            return record

        modeling.joint_ulysses_attention = recorder(
            modeling.joint_ulysses_attention, "key_valid_len"
        )
        modeling.joint_ring_attention = recorder(modeling.joint_ring_attention, "text_valid_len")

        # The component: a cp mesh, a CP warm-up, and a forward whose blocks carry this rank's
        # image rows with one GPU's GEMM reduction setting (the process default, unchanged),
        # and whose norm_out sees every row.
        cache = work_dir / f"cache-{rank}"
        component = CudaQwenImageTransformerApplication(
            model_path=str(directory),
            config=_config(directory, **overrides),
            device="cpu",
            cp_degree=CP,
        )
        component.compile(str(cache))
        component.load(str(cache))
        assert component.config == MeshSpec(cp=CP, tp=1)
        seen = []
        transformer = component.module.transformer

        def rows(name):
            def hook(_module, args, kwargs):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                seen.append((name, int(hidden.shape[1]), reduced))

            return hook

        transformer.transformer_blocks[0].register_forward_pre_hook(
            rows("block0"), with_kwargs=True
        )
        transformer.norm_out.register_forward_pre_hook(rows("norm_out"), with_kwargs=True)
        calls.clear()  # the warm-up's
        with torch.no_grad():
            component_out = component(*_inputs())
            component_calls = list(calls)
            # The model directly: two prompts of different lengths, the padding masked.
            ragged_out = _model(directory, **overrides)(*_inputs(valid=(5, 3)))
        torch.save(
            {
                "component": component_out,
                "seen": seen,
                "ragged": ragged_out,
                "calls": component_calls,
                "ragged_calls": calls[len(component_calls) :],
                "processor": type(transformer.transformer_blocks[0].attn.processor).__name__,
            },
            work_dir / f"rank-{rank}.pt",
        )
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("cp_mode", ["ulysses", "ring", "gather_kv"])
def test_context_parallel_forward_matches_one_process(tmp_path, monkeypatch, cp_mode):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from difflet.ops import init_parallel_mesh

    directory = tmp_path / "transformer"
    _checkpoint(directory)
    init_parallel_mesh(MeshSpec(tp=1))
    one = _model(directory)
    with torch.no_grad():
        expected = one(*_inputs())
        expected_ragged = one(*_inputs(valid=(5, 3)))

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle ``_cp_worker`` by its --import-mode=importlib module name, which
    # resolves under tests/ (see test_cuda_multirank.py).
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_cp_worker, args=(str(directory), str(tmp_path), cp_mode), nprocs=CP, join=True)
    assert not dist.is_initialized()

    layers = TINY["num_layers"]
    for rank in range(CP):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert result["processor"] == "_ContextParallelAttnProcessor"
        # Half of the image rows through the blocks; all of them into norm_out.
        assert result["seen"] == [("block0", IMAGE_TOKENS // CP, True), ("norm_out", 16, True)]
        if cp_mode in ("ulysses", "ring"):
            # One GPU's [text ‖ image] order; the trimmed prompt needs no mask, the ragged
            # batch does.
            assert result["calls"] == [(True, False)] * layers
            assert result["ragged_calls"] == [(True, True)] * layers
        else:
            assert result["calls"] == result["ragged_calls"] == []
        torch.testing.assert_close(result["component"], expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["ragged"], expected_ragged, rtol=1e-5, atol=1e-5)


def test_the_cp_component_records_its_mesh_and_refuses_a_load_without_its_world(
    tmp_path, monkeypatch
):
    """The CLI parent writes a cp=2 manifest before torchrun starts the ranks; a direct API
    caller loading it in a plain process is told to run under torchrun before the weights are
    read, not at the warm-up's first collective."""
    from difflet.backends.cuda.qwen_image.transformer import CudaQwenImageTransformerApplication

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    component = CudaQwenImageTransformerApplication(
        model_path=str(directory),
        config=_config(directory, context_parallel_enabled=True, cp_mode="ulysses"),
        device="cpu",
        cp_degree=CP,
    )
    component.compile(str(tmp_path / "cache"))
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": CP, "tp": 1}

    def no_weights(*args, **kwargs):
        raise AssertionError("weights were read before the world was checked")

    monkeypatch.setattr(CudaQwenImageTransformerApplication, "load_weights", no_weights)
    assert not dist.is_initialized()
    with pytest.raises(RuntimeError, match=r"torchrun --nproc_per_node=2.*--cp-degree"):
        component.load(str(tmp_path / "cache"))


@pytest.mark.parametrize("cp_mode", ["ulysses", "ring", "gather_kv"])
def test_the_component_refuses_an_uneven_token_split(tmp_path, cp_mode):
    """Before any load. An uneven Ulysses head split is the shared GPU policy's to refuse."""
    from difflet.backends.cuda.qwen_image.transformer import CudaQwenImageTransformerApplication
    from difflet.models.qwen_image.dit_config import QwenImageDiTConfig

    def component(**shape):
        config = QwenImageDiTConfig(**TINY, **shape, context_parallel_enabled=True, cp_mode=cp_mode)
        return CudaQwenImageTransformerApplication(
            model_path=str(tmp_path), config=config, device="cpu", cp_degree=CP
        )

    # 48x48: a 6x6 latent, 3x3 = 9 image tokens, which two ranks cannot split.
    with pytest.raises(ValueError, match=r"has 9 \(3 x 3"):
        component(height=48, width=48)
    assert component(**SHAPE).config == MeshSpec(cp=CP, tp=1)
