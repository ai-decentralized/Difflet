"""HunyuanVideo (original) context parallelism on the CUDA backend, on CPU ranks under gloo.

Two spawned ranks with ``DIFFLET_BACKEND=cuda`` run the tiny DiT with ``cp_degree=2``: each
carries half of the video tokens through the dual- and single-stream blocks, attends across the
CP group (Ulysses, gather-KV or ring) and all-gathers the blocks' output, which must equal one
process running the whole sequence (FP32). The text is right-padded, so every attention masks
keys.
"""

import datetime
import importlib
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from difflet.pipeline.parallel_mesh import MeshSpec
from tests.unit.backends.test_cuda_hunyuan_transformer import _checkpoint, _config, _inputs

CP = 2
# _inputs' 3x4x4 latent in 2x2 patches: 12 video tokens, 6 per rank.
VIDEO_TOKENS = 12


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


def _batch_inputs():
    """Two samples whose texts keep 3 and 1 of their 5 tokens: per-sample key counts."""
    g = torch.Generator().manual_seed(5)
    return (
        torch.randn(2, 2, 3, 4, 4, generator=g),
        torch.tensor([973.125, 412.5], dtype=torch.float32),
        torch.randn(2, 5, 12, generator=g),
        torch.arange(5)[None] < torch.tensor([[3], [1]]),
        torch.randn(2, 8, generator=g),
        torch.tensor([6000.0, 6000.0]),
    )


def _model(directory: Path, **overrides):
    from safetensors.torch import load_file

    from difflet.backends.cuda.hunyuan_video.checkpoint import split_single_block_projections

    modeling = importlib.import_module("difflet.backends.cuda.hunyuan_video.modeling")
    config = _config(joint_attention_mask_mode="compact", **overrides)
    model = modeling.CudaHunyuanVideoTransformer3DModel(config).eval()
    state = load_file(directory / "diffusion_pytorch_model.safetensors")
    model.load_state_dict(
        split_single_block_projections(
            state, num_single_layers=config.num_single_layers, inner_dim=config.inner_dim
        )
    )
    return model


def _component(directory: Path, cache: Path, **overrides):
    from difflet.backends.cuda.hunyuan_video.transformer import (
        CudaHunyuanVideoTransformerApplication,
    )

    component = CudaHunyuanVideoTransformerApplication(
        model_path=str(directory),
        config=_config(joint_attention_mask_mode="compact", **overrides),
        device="cpu",
    )
    component.compile(str(cache))
    return component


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
        directory, work_dir = Path(directory), Path(work_dir)
        overrides = dict(cp_degree=CP, cp_mode=cp_mode)
        modeling = importlib.import_module("difflet.backends.cuda.hunyuan_video.modeling")

        # The component: a cp mesh, a CP warm-up, and a forward whose blocks carry this rank's
        # tokens with one GPU's GEMM reduction setting (the process default, unchanged).
        component = _component(directory, work_dir / f"cache-{rank}", **overrides)
        component.load(str(work_dir / f"cache-{rank}"))
        assert component.config == MeshSpec(cp=CP, tp=1)
        seen = []

        def record(_module, args):
            reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            seen.append((tuple(args[0].shape), tuple(args[1].shape), reduced))

        for blocks in (
            component.module.transformer_blocks,
            component.module.single_transformer_blocks,
        ):
            blocks[0].register_forward_pre_hook(record)
        model = _model(directory, **overrides)
        with torch.no_grad():
            outputs = {f"valid{n}": component(*_inputs(n), return_dict=False)[0] for n in (1, 3, 5)}
            # The model directly, on two samples with different valid text lengths.
            outputs["batch"] = model(*_batch_inputs(), return_dict=False)[0]
        torch.save(
            {
                **outputs,
                "seen": seen,
                "attention_module": modeling.joint_ulysses_attention.__module__,
            },
            work_dir / f"rank-{rank}.pt",
        )
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("cp_mode", ["ulysses", "gather_kv", "ring"])
def test_context_parallel_forward_matches_one_process(tmp_path, monkeypatch, cp_mode):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from difflet.ops import init_parallel_mesh

    _, directory = _checkpoint(tmp_path)
    init_parallel_mesh(MeshSpec(tp=1))
    one = _model(directory)
    with torch.no_grad():
        expected = {f"valid{n}": one(*_inputs(n), return_dict=False)[0] for n in (1, 3, 5)}
        expected["batch"] = one(*_batch_inputs(), return_dict=False)[0]

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle ``_cp_worker`` by its --import-mode=importlib module name, which
    # resolves under tests/ (see test_cuda_multirank.py).
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_cp_worker, args=(str(directory), str(tmp_path), cp_mode), nprocs=CP, join=True)
    assert not dist.is_initialized()

    hidden = _config().inner_dim
    for rank in range(CP):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert result["attention_module"] == "difflet.backends.cuda.ops_impl.attention"
        # Each block stack sees this rank's 6 video rows and the whole 5-token text, under the
        # process's reduction setting, in each of the component's three forwards.
        rows = ((1, VIDEO_TOKENS // CP, hidden), (1, 5, hidden), True)
        assert result["seen"] == [rows] * 6
        for name, want in expected.items():
            torch.testing.assert_close(result[name], want, rtol=1e-5, atol=1e-5, msg=name)


def test_the_cp_component_records_its_mesh_and_refuses_a_load_without_its_world(
    tmp_path, monkeypatch
):
    """The CLI parent writes a cp=2 manifest before torchrun starts the ranks; a direct API
    caller loading it in a plain process is told to run under torchrun before the weights are
    read, not at the warm-up's first collective."""
    from difflet.backends.cuda.hunyuan_video.transformer import (
        CudaHunyuanVideoTransformerApplication,
    )

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    _, directory = _checkpoint(tmp_path)
    component = _component(directory, tmp_path / "cache", cp_degree=CP, cp_mode="ulysses")
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": CP, "tp": 1}
    assert manifest["world_size"] == CP

    def no_module(*args, **kwargs):
        raise AssertionError("the module was built before the world was checked")

    monkeypatch.setattr(CudaHunyuanVideoTransformerApplication, "build_module", no_module)
    assert not dist.is_initialized()
    with pytest.raises(RuntimeError, match=r"torchrun --nproc_per_node=2.*--cp-degree"):
        component.load(str(tmp_path / "cache"))


def test_the_config_refuses_what_its_context_parallelism_does_not_run(tmp_path):
    from difflet.backends.cuda.hunyuan_video.dit_config import HunyuanVideoDiTConfig

    directory = tmp_path / "transformer"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({}))
    # 2 latent frames x 3 x 3 patches = 18 video tokens: even, but not a multiple of 4.
    shape = dict(height=48, width=48, num_frames=5)
    config = HunyuanVideoDiTConfig.from_pretrained(directory, **shape, cp_degree=2)
    assert (config.cp_degree, config.cp_mode) == (2, "gather_kv")
    with pytest.raises(ValueError, match="has 18 "):
        HunyuanVideoDiTConfig.from_pretrained(directory, **shape, cp_degree=4)
    with pytest.raises(NotImplementedError, match="as cp_degree"):
        HunyuanVideoDiTConfig.from_pretrained(directory, **shape, context_parallel_enabled=True)


def test_the_application_builds_the_transformer_on_the_parallel_configs_cp_mesh(tmp_path):
    from diffusers import HunyuanVideoTransformer3DModel

    from difflet.backends.cuda.hunyuan_video.application import CudaHunyuanVideoApplication
    from difflet.pipeline.parallel_config import DiffletParallelConfig
    from tests.unit.backends.test_cuda_hunyuan_transformer import TINY

    HunyuanVideoTransformer3DModel(**TINY).save_pretrained(tmp_path / "transformer")
    app = CudaHunyuanVideoApplication(
        model_path=str(tmp_path),
        parallel=DiffletParallelConfig(tp_degree=1, cp_degree=CP, cp_mode="ulysses"),
        dtype="fp32",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
    )
    assert (app.config.cp_degree, app.config.cp_mode) == (CP, "ulysses")
    assert app.transformer.config == MeshSpec(cp=CP, tp=1)
