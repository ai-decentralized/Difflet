"""HunyuanVideo 1.5 context parallelism on the CUDA backend, on CPU ranks under gloo.

Two spawned ranks with ``DIFFLET_BACKEND=cuda`` run the tiny DiT with ``cp_degree=2``: each
carries half of the video tokens through the blocks, attends across the CP group (Ulysses, ring
or gather-KV) and all-gathers the blocks' output, which must equal one process running the whole
sequence (FP32). Both attention paths run: the prefix path (compiled blocks, and every block on
the CPU) and the joint path of eager GPU blocks, here with the fused op's PyTorch reference as
its CPU kernel, as in test_cuda_hunyuan15_joint_attention.py.
"""

import contextlib
import datetime
import importlib
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import HunyuanVideo15Transformer3DModel as Reference

from difflet.pipeline.parallel_mesh import MeshSpec
from tests.unit.backends.test_cuda_hunyuan15_transformer import TINY, _config, _inputs

CP = 2
# _inputs' 3x2x2 latent: 12 video tokens, 6 per rank.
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


def _checkpoint(directory: Path) -> None:
    torch.manual_seed(42)
    reference = Reference(**TINY).eval()
    # Diffusers initialises the RMSNorm weights to ones; random ones make the norms' wiring
    # (and so the rotary rows each rank applies) visible in the output.
    g = torch.Generator().manual_seed(23)
    for name, param in reference.named_parameters():
        if name.startswith("transformer_blocks.") and ".attn.norm_" in name:
            param.data.copy_(torch.rand(param.shape, generator=g) + 0.5)
    reference.save_pretrained(directory)


def _model(directory: Path, **overrides):
    from safetensors.torch import load_file

    modeling = importlib.import_module("difflet.backends.cuda.hunyuan_video_15.modeling")
    model = modeling.HunyuanVideo15Transformer3DModel(_config(**overrides)).eval()
    model.load_state_dict(load_file(directory / "diffusion_pytorch_model.safetensors"))
    return model


def _batch_inputs():
    """Two samples with different valid lengths: the prefix path attends each one's own."""
    inputs = _inputs(batch=2)
    inputs["encoder_attention_mask"][1] = torch.tensor([1, 0, 1, 0, 0])
    inputs["encoder_attention_mask_2"][1] = torch.tensor([0, 1, 0, 0])
    return inputs


def _component(directory: Path, cache: Path, **overrides):
    from difflet.backends.cuda.hunyuan_video_15.transformer import (
        CudaHunyuanVideo15TransformerApplication,
    )

    component = CudaHunyuanVideo15TransformerApplication(
        model_path=str(directory), config=_config(**overrides), device="cpu"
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
        from tests.unit.backends.test_cuda_hunyuan15_joint_attention import _reference

        modeling = importlib.import_module("difflet.backends.cuda.hunyuan_video_15.modeling")
        joint_op = importlib.import_module("difflet.backends.cuda.hunyuan_video_15.qk_norm_rope")
        joint_op.fused_joint_qk_norm_rope.register_kernel("cpu")(_reference)
        # The joint path pins cuDNN SDPA, which CPU tensors cannot use.
        modeling.sdpa_kernel = lambda backends: contextlib.nullcontext()
        directory, work_dir = Path(directory), Path(work_dir)
        overrides = dict(cp_degree=CP, cp_mode=cp_mode)

        # The component: a cp mesh, a CP warm-up, and a forward whose blocks carry this rank's
        # tokens with one GPU's GEMM reduction setting (the process default, unchanged).
        component = _component(directory, work_dir / f"cache-{rank}", **overrides)
        component.load(str(work_dir / f"cache-{rank}"))
        assert component.config == MeshSpec(cp=CP, tp=1)
        attention_module = modeling.joint_ulysses_attention.__module__
        calls = []
        for name in ("joint_ulysses_attention", "joint_ring_attention"):
            real_op = getattr(modeling, name)

            def record_op(*args, _name=name, _real=real_op, **kwargs):
                calls.append(_name)
                return _real(*args, **kwargs)

            setattr(modeling, name, record_op)
        seen = []

        def record(_module, args):
            reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            seen.append((int(args[0].shape[1]), args[3].tolist(), reduced))

        component.module.transformer_blocks[0].register_forward_pre_hook(record)
        with torch.no_grad():
            component_out = component(**_inputs(), return_dict=False)[0]

        # The model directly: the prefix path over two samples of different valid lengths,
        # then the joint path (packed projections) for one sample.
        model = _model(directory, **overrides)
        joint_rows = []
        real = modeling.fused_joint_qk_norm_rope
        modeling.fused_joint_qk_norm_rope = lambda *a: joint_rows.append(a[0].shape[1]) or real(*a)
        with torch.no_grad():
            prefix_out = model(**_batch_inputs(), return_dict=False)[0]
            model.pack_attention_projections()
            joint_out = model(**_inputs(), return_dict=False)[0]
        torch.save(
            {
                "component": component_out,
                "seen": seen,
                "prefix": prefix_out,
                "joint": joint_out,
                "joint_rows": joint_rows,
                "attention_module": attention_module,
                "calls": calls,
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
        expected_one = one(**_inputs(), return_dict=False)[0]
        expected_batch = one(**_batch_inputs(), return_dict=False)[0]

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle ``_cp_worker`` by its --import-mode=importlib module name, which
    # resolves under tests/ (see test_cuda_multirank.py).
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_cp_worker, args=(str(directory), str(tmp_path), cp_mode), nprocs=CP, join=True)
    assert not dist.is_initialized()

    for rank in range(CP):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert result["attention_module"] == "difflet.backends.cuda.ops_impl.attention"
        # Half of the video tokens per rank; 12 video + 2 glyph + 3 text valid rows in all,
        # so this rank's 6 video rows + 5 context rows.
        assert result["seen"] == [(VIDEO_TOKENS // CP, [VIDEO_TOKENS // CP + 5], True)]
        assert result["joint_rows"] == [VIDEO_TOKENS // CP] * TINY["num_layers"]
        # Per layer: the component's sample, the two samples of the prefix path one at a time,
        # the joint path's sample. Gather-KV attends with no joint op.
        calls = 4 * TINY["num_layers"]
        assert result["calls"] == (
            [] if cp_mode == "gather_kv" else [f"joint_{cp_mode}_attention"] * calls
        )
        for name, expected in (
            ("component", expected_one),
            ("prefix", expected_batch),
            ("joint", expected_one),
        ):
            torch.testing.assert_close(result[name], expected, rtol=1e-5, atol=1e-5, msg=name)


def test_the_cp_component_records_its_mesh_and_refuses_a_load_without_its_world(
    tmp_path, monkeypatch
):
    """The CLI parent writes a cp=2 manifest before torchrun starts the ranks; a direct API
    caller loading it in a plain process is told to run under torchrun before the weights are
    read, not at the warm-up's first collective."""
    from difflet.backends.cuda.hunyuan_video_15.transformer import (
        CudaHunyuanVideo15TransformerApplication,
    )

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    component = _component(directory, tmp_path / "cache", cp_degree=CP, cp_mode="ulysses")
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": CP, "tp": 1}
    assert manifest["world_size"] == CP

    def no_weights(*args, **kwargs):
        raise AssertionError("weights were read before the world was checked")

    monkeypatch.setattr(CudaHunyuanVideo15TransformerApplication, "load_weights", no_weights)
    assert not dist.is_initialized()
    with pytest.raises(RuntimeError, match=r"torchrun --nproc_per_node=2.*--cp-degree"):
        component.load(str(tmp_path / "cache"))


def test_the_config_refuses_a_token_count_the_cp_degree_does_not_divide(tmp_path):
    from difflet.backends.cuda.hunyuan_video_15.dit_config import HunyuanVideo15DiTConfig

    directory = tmp_path / "transformer"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({}))
    shape = dict(height=480, width=848, num_frames=121)
    # 31 x 30 x 53 = 49290 video tokens: even, but not a multiple of 4.
    assert HunyuanVideo15DiTConfig.from_pretrained(directory, **shape, cp_degree=2).cp_degree == 2
    with pytest.raises(ValueError, match="49290"):
        HunyuanVideo15DiTConfig.from_pretrained(directory, **shape, cp_degree=4)


def test_the_application_builds_the_transformer_on_the_parallel_configs_cp_mesh(tmp_path):
    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    Reference(**TINY).save_pretrained(tmp_path / "transformer")
    app = CudaHunyuanVideo15Application(
        model_path=str(tmp_path),
        parallel=DiffletParallelConfig(tp_degree=1, cp_degree=CP, cp_mode="gather_kv"),
        dtype="fp32",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
    )
    assert (app.config.cp_degree, app.config.cp_mode) == (CP, "gather_kv")
    assert app.transformer.config == MeshSpec(cp=CP, tp=1)
