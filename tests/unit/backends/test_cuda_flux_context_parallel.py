"""Flux context parallelism on the CUDA backend, on CPU ranks under gloo.

Two spawned ranks with ``DIFFLET_BACKEND=cuda`` run a tiny DiT with ``cp_degree=2``: each
carries half of the image tokens beside the whole prompt through the double-stream blocks, half
of the joint ``[text ‖ image]`` sequence through the single-stream blocks, attends across the
CP group (Ulysses, ring or gather-KV) in one GPU's key order and all-gathers the rows before
``norm_out``, which must equal one process running the whole sequence (FP32), for one prompt
and for a batch of two.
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
# Rope axes are cos/sin pairs that sum to attention_head_dim.
TINY = dict(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    # Four heads: Ulysses at cp=2 exchanges them in two head blocks.
    num_attention_heads=4,
    joint_attention_dim=16,
    pooled_projection_dim=8,
    guidance_embeds=True,
    axes_dims_rope=[2, 2, 4],
)
# 64x64: an 8x8 latent in 2x2 patches, 16 image tokens, 8 per rank; with 6 prompt tokens the
# joint sequence is 22, 11 per rank.
SHAPE = dict(height=64, width=64)
IMAGE_TOKENS, TEXT_TOKENS = 16, 6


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


def _config(**overrides):
    from difflet.models.flux.dit_config import FluxDiTConfig

    return FluxDiTConfig(
        **TINY, out_channels=None, torch_dtype=torch.float32, **{**SHAPE, **overrides}
    )


def _checkpoint(directory: Path) -> None:
    """diffusers' weights for the tiny DiT, as the CUDA component loads them."""
    from diffusers import FluxTransformer2DModel
    from safetensors.torch import save_file

    directory.mkdir(parents=True)
    torch.manual_seed(42)
    reference = FluxTransformer2DModel(**TINY)
    # The q/k RMSNorm weights start at one; random ones make the norms' wiring (and so the
    # rotary rows each rank applies) visible in the output.
    g = torch.Generator().manual_seed(23)
    for name, param in reference.named_parameters():
        if ".attn.norm_" in name:
            param.data.copy_(torch.rand(param.shape, generator=g) + 0.5)
    state = {k: v.detach().clone().contiguous() for k, v in reference.state_dict().items()}
    save_file(state, str(directory / "diffusion_pytorch_model.safetensors"))
    (directory / "config.json").write_text(json.dumps(TINY))


def _component(directory: Path, cache: Path, **overrides):
    from difflet.backends.cuda.flux.transformer import CudaFluxTransformerApplication

    cp_degree = CP if overrides.get("context_parallel_enabled") else 1
    component = CudaFluxTransformerApplication(
        model_path=str(directory), config=_config(**overrides), device="cpu", cp_degree=cp_degree
    )
    component.compile(str(cache))
    component.load(str(cache))
    return component


def _inputs(batch=1):
    from diffusers import FluxPipeline

    from difflet.layers.embeddings import FluxPosEmbed

    g = torch.Generator().manual_seed(batch)
    img_ids = FluxPipeline._prepare_latent_image_ids(1, 4, 4, "cpu", torch.float32)
    ids = torch.cat([torch.zeros(TEXT_TOKENS, 3), img_ids])
    rope = torch.stack(FluxPosEmbed(theta=10000, axes_dim=TINY["axes_dims_rope"])(ids), dim=2)
    return (
        torch.randn(batch, IMAGE_TOKENS, TINY["in_channels"], generator=g),
        torch.randn(batch, TEXT_TOKENS, TINY["joint_attention_dim"], generator=g),
        torch.randn(batch, TINY["pooled_projection_dim"], generator=g),
        torch.full((batch,), 0.6),
        torch.full((batch,), 3.5),
        rope,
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
        from difflet.backends.cuda.flux import modeling

        directory, work_dir = Path(directory), Path(work_dir)
        calls = []
        for name in (
            "joint_ulysses_attention",
            "ulysses_attention",
            "joint_ring_attention",
            "ring_attention",
        ):
            real = getattr(modeling, name)

            def record(*args, _name=name, _real=real, **kwargs):
                calls.append((_name, kwargs.get("text_first")))
                return _real(*args, **kwargs)

            setattr(modeling, name, record)

        # The component: a cp mesh, a CP warm-up, and forwards whose blocks carry this rank's
        # rows with one GPU's GEMM reduction setting (the process default, unchanged), and
        # whose norm_out sees every image row.
        component = _component(
            directory,
            work_dir / f"cache-{rank}",
            context_parallel_enabled=True,
            cp_mode=cp_mode,
        )
        assert component.config == MeshSpec(cp=CP, tp=1)
        module = component.module
        seen = []

        def rows(name, *keys):
            def hook(_module, args, kwargs):
                reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                tensors = [kwargs[key] for key in keys] if keys else [args[0]]
                seen.append((name, [int(t.shape[1]) for t in tensors], reduced))

            return hook

        module.transformer_blocks[0].register_forward_pre_hook(
            rows("double", "hidden_states", "encoder_hidden_states"), with_kwargs=True
        )
        module.single_transformer_blocks[0].register_forward_pre_hook(
            rows("single", "hidden_states"), with_kwargs=True
        )
        module.norm_out.register_forward_pre_hook(rows("norm_out"), with_kwargs=True)
        calls.clear()  # the warm-up's
        with torch.no_grad():
            one = component(*_inputs())
            one_calls = list(calls)
            two = component(*_inputs(batch=2))
        torch.save(
            {
                "one": one,
                "two": two,
                "seen": seen,
                "calls": one_calls,
                "bound": [
                    block.attn.forward.__func__.__name__
                    for block in (*module.transformer_blocks, *module.single_transformer_blocks)
                ],
                # The projections that run on this rank's share of the rows, and the text
                # stream's, which runs on every row.
                "split_rows": [
                    vars(m).get("forward") is not None
                    for m in [b.ff.net[2] for b in module.transformer_blocks]
                    + [b.proj_out_mlp for b in module.single_transformer_blocks]
                ],
                "text_ff": [
                    "forward" in vars(b.ff_context.net[2]) for b in module.transformer_blocks
                ],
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
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    one_process = _component(directory, tmp_path / "cache")
    with torch.no_grad():
        expected_one = one_process(*_inputs())
        expected_two = one_process(*_inputs(batch=2))

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle ``_cp_worker`` by its --import-mode=importlib module name, which
    # resolves under tests/ (see test_cuda_multirank.py).
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_cp_worker, args=(str(directory), str(tmp_path), cp_mode), nprocs=CP, join=True)
    assert not dist.is_initialized()

    layers, single = TINY["num_layers"], TINY["num_single_layers"]
    for rank in range(CP):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert set(result["bound"]) == {"_context_parallel_attention_forward"}
        assert all(result["split_rows"]) and not any(result["text_ff"])
        # Half of the image rows beside the whole prompt in the double blocks, half of the
        # joint sequence in the single ones, every image row into norm_out; the reduction
        # setting is the process default throughout.
        assert result["seen"] == 2 * [
            ("double", [IMAGE_TOKENS // CP, TEXT_TOKENS], True),
            ("single", [(IMAGE_TOKENS + TEXT_TOKENS) // CP], True),
            ("norm_out", [IMAGE_TOKENS], True),
        ]
        if cp_mode in ("ulysses", "ring"):
            # The double blocks in one GPU's [text ‖ image] order, the single blocks over the
            # joint sequence.
            assert (
                result["calls"]
                == [(f"joint_{cp_mode}_attention", True)] * layers
                + [(f"{cp_mode}_attention", None)] * single
            )
        else:
            assert result["calls"] == []
        torch.testing.assert_close(result["one"], expected_one, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(result["two"], expected_two, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cp_degree,tp_degree", [(CP, 1), (1, 2)])
def test_the_component_records_its_mesh_and_refuses_a_load_without_its_world(
    tmp_path, monkeypatch, cp_degree, tp_degree
):
    """The CLI parent writes a cp=2 (or tp=2) manifest before torchrun starts the ranks; a
    direct API caller loading it in a plain process is told to run under torchrun before the
    weights are read, not at the warm-up's first collective."""
    from difflet.backends.cuda.flux.transformer import CudaFluxTransformerApplication

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    component = CudaFluxTransformerApplication(
        model_path=str(tmp_path),
        config=_config(
            context_parallel_enabled=cp_degree > 1, cp_mode="ulysses", tp_degree=tp_degree
        ),
        device="cpu",
        cp_degree=cp_degree,
    )
    component.compile(str(tmp_path / "cache"))
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": cp_degree, "tp": tp_degree}

    def no_weights(*args, **kwargs):
        raise AssertionError("weights were read before the world was checked")

    monkeypatch.setattr(CudaFluxTransformerApplication, "get_state_dict", no_weights)
    assert not dist.is_initialized()
    with pytest.raises(RuntimeError, match=r"torchrun --nproc_per_node=2.*--tp-degree"):
        component.load(str(tmp_path / "cache"))


@pytest.mark.parametrize("cp_mode", ["ulysses", "ring", "gather_kv"])
def test_the_component_refuses_an_uneven_token_split(tmp_path, cp_mode):
    """Before any load. An uneven Ulysses head split is the shared GPU policy's to refuse."""
    from difflet.backends.cuda.flux.transformer import CudaFluxTransformerApplication

    def component(cp_degree=CP, **shape):
        config = _config(context_parallel_enabled=True, cp_mode=cp_mode, **shape)
        return CudaFluxTransformerApplication(
            model_path=str(tmp_path), config=config, device="cpu", cp_degree=cp_degree
        )

    # 48x48: a 6x6 latent, 3x3 = 9 image tokens, which two ranks cannot split.
    with pytest.raises(ValueError, match=r"has 9 image tokens \(3 x 3"):
        component(height=48, width=48)
    # 64x64 at cp=3: 16 image tokens and 528 joint ones, neither of which splits in three.
    with pytest.raises(ValueError, match=r"--cp-degree 3, but 64x64 has 16 image tokens"):
        component(cp_degree=3)
    assert component().config == MeshSpec(cp=CP, tp=1)


def test_one_gpu_keeps_the_shared_attention():
    """Without context parallelism the CUDA module is the shared one, attention included."""
    from difflet.backends.cuda.flux.modeling import CudaFluxTransformer
    from difflet.models.flux.modeling_flux import NeuronFluxAttention

    module = CudaFluxTransformer(_config())
    for block in (*module.transformer_blocks, *module.single_transformer_blocks):
        assert "forward" not in vars(block.attn)
        assert type(block.attn).forward is NeuronFluxAttention.forward
    for block in module.transformer_blocks:
        assert "forward" not in vars(block.ff.net[2])
    for block in module.single_transformer_blocks:
        assert "forward" not in vars(block.proj_out_mlp)
