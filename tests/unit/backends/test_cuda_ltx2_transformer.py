"""CPU oracle coverage for the LTX-2 GPU transformer component."""

from __future__ import annotations

import datetime
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from difflet.pipeline.parallel_mesh import MeshSpec

GEOMETRY = dict(height=64, width=96, num_frames=17, text_seq_len=6)
TINY = dict(
    in_channels=8,
    out_channels=8,
    num_attention_heads=4,
    attention_head_dim=8,
    cross_attention_dim=32,
    audio_in_channels=8,
    audio_out_channels=8,
    audio_num_attention_heads=4,
    audio_attention_head_dim=4,
    audio_cross_attention_dim=16,
    caption_channels=24,
    num_layers=2,
    rope_type="split",
)


@pytest.fixture(autouse=True)
def _clean_gpu_mesh():
    from difflet.backends.cuda.ops_impl import parallel_mesh

    parallel_mesh.destroy_parallel_mesh()
    yield
    parallel_mesh.destroy_parallel_mesh()


def _api():
    assert importlib.util.find_spec("difflet.backends.cuda.ltx_2.dit_config") is not None
    from difflet.backends.cuda.ltx_2.dit_config import Ltx2DiTConfig
    from difflet.backends.cuda.ltx_2.transformer import (
        CudaLtx2TransformerApplication,
        Ltx2DiTAdapter,
    )

    return Ltx2DiTConfig, CudaLtx2TransformerApplication, Ltx2DiTAdapter


def _checkpoint(root):
    from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        source = LTX2VideoTransformer3DModel(**TINY).eval().requires_grad_(False)
        with torch.no_grad():
            for param in source.parameters():
                param.add_(0.03 * torch.randn_like(param))
    source.save_pretrained(root, max_shard_size="60KB")
    assert (root / "diffusion_pytorch_model.safetensors.index.json").is_file()
    # Independently reload through upstream, never through Difflet's loader/model builder.
    return LTX2VideoTransformer3DModel.from_pretrained(root).eval().requires_grad_(False)


def _bundle(reference, *, scale=1.0):
    from difflet.models.ltx_2.contract import LTX2DiTInputBundle

    gen = torch.Generator().manual_seed(456)
    video_coords = reference.rope.prepare_video_coords(1, 3, 2, 3, device="cpu", fps=24.0)
    audio_coords = reference.audio_rope.prepare_audio_coords(1, 18, device="cpu")
    return LTX2DiTInputBundle(
        torch.randn(1, 18, 8, generator=gen) * scale,
        torch.randn(1, 18, 8, generator=gen) * scale,
        torch.randn(1, 6, 24, generator=gen) * scale,
        torch.randn(1, 6, 24, generator=gen) * scale,
        torch.tensor([700.125 * scale]),
        torch.tensor([0.700125 * scale]),
        torch.tensor([[True, False, True, True, False, True]]),
        torch.tensor([[False, True, True, False, True, False]]),
        video_coords,
        audio_coords,
    )


def _kwargs(bundle):
    return dict(
        hidden_states=bundle.hidden_states,
        audio_hidden_states=bundle.audio_hidden_states,
        encoder_hidden_states=bundle.encoder_hidden_states,
        audio_encoder_hidden_states=bundle.audio_encoder_hidden_states,
        timestep=bundle.timestep,
        audio_timestep=bundle.timestep,
        sigma=bundle.sigma,
        audio_sigma=bundle.sigma,
        encoder_attention_mask=bundle.encoder_attention_mask,
        audio_encoder_attention_mask=bundle.audio_encoder_attention_mask,
        video_coords=bundle.video_coords,
        audio_coords=bundle.audio_coords,
        num_frames=3,
        height=2,
        width=3,
        audio_num_frames=18,
        fps=24.0,
        isolate_modalities=False,
        use_cross_timestep=False,
        spatio_temporal_guidance_blocks=None,
        perturbation_mask=None,
        attention_kwargs=None,
        return_dict=False,
    )


def _loaded(tmp_path, *, compile_blocks=False, dtype=torch.float32):
    Config, Component, Adapter = _api()
    directory = tmp_path / "transformer"
    reference = _checkpoint(directory).to(dtype=dtype)
    cfg = Config.from_pretrained(directory, torch_dtype=dtype, **GEOMETRY)
    app = Component(
        model_path=str(directory), config=cfg, device="cpu", torch_compile=compile_blocks
    )
    cache = tmp_path / "cache"
    app.compile(cache)
    app.load(cache, skip_warmup=compile_blocks)
    return reference, app, Adapter(app)


def test_feature_available():
    _api()


def test_strict_sharded_load_and_masked_dual_stream_oracle(tmp_path):
    import diffusers.models.transformers.transformer_ltx2 as upstream

    original_rope = upstream.apply_split_rotary_emb
    reference, app, _ = _loaded(tmp_path)
    assert upstream.apply_split_rotary_emb is original_rope
    assert app.load_report == {"missing": [], "unexpected": []}
    assert app.has_compiled_artifacts(tmp_path / "cache")
    assert not app.module.training
    assert all(not p.requires_grad and not p.is_meta for p in app.module.parameters())
    prior = None
    for scale in (1.0, 0.37):
        bundle = _bundle(reference, scale=scale)
        with torch.no_grad():
            expected = reference(**_kwargs(bundle))
            actual = app(*bundle.as_model_inputs())
        for got, want in zip(actual, expected, strict=True):
            assert got.shape == (1, 18, 8)
            torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
        if prior is not None:
            assert all(not torch.allclose(a, b) for a, b in zip(prior, actual, strict=True))
        prior = actual
    # Ragged masks must affect the outputs, so silently dropping masks is caught.
    kwargs = _kwargs(bundle)
    kwargs.update(encoder_attention_mask=None, audio_encoder_attention_mask=None)
    with torch.no_grad():
        unmasked = reference(**kwargs)
    assert all(not torch.allclose(a, b) for a, b in zip(actual, unmasked, strict=True))


def test_adapter_preserves_upstream_kwargs_outputs_and_float_timestep(tmp_path):
    reference, app, adapter = _loaded(tmp_path)
    assert adapter.config.in_channels == 8
    assert adapter.dtype == torch.float32 and adapter.device == torch.device("cpu")
    coords = adapter.rope.prepare_video_coords(1, 3, 2, 3, device="cpu", fps=19.0)
    assert coords.shape == (1, 3, 18, 2)
    assert adapter.audio_rope.prepare_audio_coords(1, 18, device="cpu").shape == (1, 1, 18, 2)
    bundle = _bundle(reference)
    kwargs = _kwargs(bundle)
    kwargs.update(
        audio_timestep=torch.tensor([123.375]),
        audio_sigma=torch.tensor([0.123375]),
        isolate_modalities=True,
        use_cross_timestep=True,
        video_coords=coords,
        fps=19.0,
    )
    with torch.no_grad(), adapter.cache_context("cond"):
        actual = adapter(**kwargs)
        expected = reference(**kwargs)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    kwargs["return_dict"] = True
    with torch.no_grad():
        got, want = adapter(**kwargs), reference(**kwargs)
    torch.testing.assert_close(got.sample, want.sample)
    torch.testing.assert_close(got.audio_sample, want.audio_sample)
    # Switching just the video timestep moves both coupled outputs; no dtype rounding.
    kwargs["return_dict"] = False
    kwargs["isolate_modalities"] = False
    kwargs["timestep"] = torch.tensor([700.499])
    with torch.no_grad():
        changed = adapter(**kwargs)
        wanted = reference(**kwargs)
    for got, want in zip(changed, wanted, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("broken", ["missing", "shape", "unexpected"])
def test_malformed_checkpoint_is_refused(tmp_path, broken):
    from safetensors.torch import load_file, save_file

    Config, Component, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    index_path = directory / "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    key = "proj_in.weight"
    shard_path = directory / index["weight_map"][key]
    shard = load_file(shard_path)
    if broken == "missing":
        del index["weight_map"][key]
        del shard[key]
    elif broken == "shape":
        shard[key] = shard[key][:1].clone()
    else:
        shard["unrecognized.weight"] = torch.ones(1)
        index["weight_map"]["unrecognized.weight"] = shard_path.name
    save_file(shard, shard_path)
    index_path.write_text(json.dumps(index))
    app = Component(
        model_path=str(directory),
        config=Config.from_pretrained(directory, torch_dtype=torch.float32, **GEOMETRY),
        device="cpu",
    )
    app.compile(tmp_path / "cache")
    with pytest.raises(ValueError, match="checkpoint|parameter"):
        app.load(tmp_path / "cache")
    assert not app.is_loaded


@pytest.mark.parametrize(
    "change",
    [
        {"height": 65},
        {"width": 0},
        {"num_frames": 16},
        {"num_frames": 0},
    ],
)
def test_runtime_config_refusals(tmp_path, change):
    Config, _, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    with pytest.raises((ValueError, NotImplementedError)):
        Config.from_pretrained(directory, **{**GEOMETRY, **change})


@pytest.mark.parametrize(
    "change",
    [
        {"_class_name": "OtherTransformer"},
        {"gated_attn": True},
        {"audio_cross_attn_mod": True},
        {"use_prompt_embeddings": False},
        {"patch_size": 2},
        {"vae_scale_factors": [8, 16, 16]},
    ],
)
def test_checkpoint_config_refusals(tmp_path, change):
    Config, _, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    path = directory / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises((ValueError, NotImplementedError)):
        Config.from_pretrained(directory, **GEOMETRY)


def test_lifecycle_and_ten_tensor_examples(tmp_path):
    Config, Component, Adapter = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    cfg = Config.from_pretrained(directory, **GEOMETRY)
    assert (cfg.latent_num_frames, cfg.latent_height, cfg.latent_width) == (3, 2, 3)
    assert (cfg.video_seq_len, cfg.audio_seq_len) == (18, 18)
    app = Component(model_path=str(directory), config=cfg, device="cpu")
    with pytest.raises(RuntimeError, match="load"):
        app(*app.get_example_inputs())
    with pytest.raises(RuntimeError, match="load"):
        Adapter(app)
    tensors = app.get_example_inputs()
    assert [tuple(t.shape) for t in tensors] == [
        (1, 18, 8),
        (1, 18, 8),
        (1, 6, 24),
        (1, 6, 24),
        (1,),
        (1,),
        (1, 6),
        (1, 6),
        (1, 3, 18, 2),
        (1, 1, 18, 2),
    ]
    assert [t.dtype for t in tensors] == [
        *([torch.bfloat16] * 4),
        torch.float32,
        torch.float32,
        torch.bool,
        torch.bool,
        torch.float32,
        torch.float32,
    ]
    with pytest.raises(FileNotFoundError):
        app.load(tmp_path / "cache")


def test_compiled_blocks_execute_and_match_oracle(tmp_path, monkeypatch):
    # Exercise the actual Dynamo wrapper and resulting graphs on CPU without Inductor.
    real_compile = torch.compile
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    def cpu_compile(module, **kwargs):
        kwargs.pop("mode", None)
        kwargs.pop("options", None)
        return real_compile(module, backend=backend, **kwargs)

    monkeypatch.setattr(torch, "compile", cpu_compile)
    reference, app, _ = _loaded(tmp_path, compile_blocks=True)
    from torch._dynamo.eval_frame import OptimizedModule

    blocks = app.module.transformer.transformer_blocks
    assert len(blocks) == 2 and all(isinstance(b, OptimizedModule) for b in blocks)
    bundle = _bundle(reference)
    with torch.no_grad():
        actual, expected = app(*bundle.as_model_inputs()), reference(**_kwargs(bundle))
    assert graphs
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(
    # As for HunyuanVideo (test_cuda_hunyuan_compile.py): Inductor's CPU backend drops
    # emulate_precision_casts before torch 2.13, so this CPU stand-in for the GPU cannot hold
    # there. The LTX-2 profile's runtime (requirements-ltx2-cuda.lock) is torch 2.13.
    torch.__version__ < (2, 13),
    reason="Inductor's CPU backend elides emulate_precision_casts before torch 2.13",
)
def test_inductor_bfloat16_blocks_preserve_eager_rounding(tmp_path):
    # Removing LTX-2's per-compile precision policy must fail this regression.
    # Use real Inductor: a graph.forward backend cannot expose fused bf16 casts.
    from dataclasses import replace

    from torch._inductor import metrics

    torch._dynamo.reset()
    kernels_before = metrics.generated_kernel_count
    with torch._inductor.config.patch(emulate_precision_casts=False, compile_threads=1):
        reference, app, _ = _loaded(tmp_path, compile_blocks=True, dtype=torch.bfloat16)
        bundle = _bundle(reference)
        bundle = replace(
            bundle,
            **{
                name: getattr(bundle, name).to(torch.bfloat16)
                for name in (
                    "hidden_states",
                    "audio_hidden_states",
                    "encoder_hidden_states",
                    "audio_encoder_hidden_states",
                )
            },
        )
        with torch.no_grad():
            expected = reference(**_kwargs(bundle))
            actual = app(*bundle.as_model_inputs())
            repeated = app(*bundle.as_model_inputs())
        assert metrics.generated_kernel_count > kernels_before
        assert not torch._inductor.config.emulate_precision_casts
        for got, want, again in zip(actual, expected, repeated, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            torch.testing.assert_close(again, want, rtol=0, atol=0)


def _cuda_binding_check(tmp_path):
    import diffusers.models.transformers.transformer_ltx2 as upstream

    from difflet.models.ltx_2 import modeling_ltx_2

    assert upstream.apply_split_rotary_emb.__module__ == upstream.__name__
    reference, app, _ = _loaded(tmp_path)
    assert modeling_ltx_2.get_tensor_model_parallel_size.__module__.startswith(
        "difflet.backends.cuda"
    )
    bundle = _bundle(reference)
    with torch.no_grad():
        actual, expected = app(*bundle.as_model_inputs()), reference(**_kwargs(bundle))
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    assert not any(
        name.startswith(
            (
                "neuronx_distributed",
                "torch_neuronx",
                "difflet.backends.neuron.",
                "difflet.backends.trainium.",
            )
        )
        for name in sys.modules
    )


def test_cuda_dispatch_with_cpu_tensors_isolated(tmp_path):
    _api()
    script = (
        "import runpy; from pathlib import Path; ns=runpy.run_path("
        + repr(__file__)
        + "); ns['_cuda_binding_check'](Path("
        + repr(str(tmp_path))
        + "))"
    )
    env = {
        **os.environ,
        "DIFFLET_BACKEND": "cuda",
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        # Where torch_neuronx is installed, `import torch` autoloads it; check Difflet's imports.
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_bfloat16_adapter_keeps_fractional_fp32_timesteps(tmp_path):
    from dataclasses import replace

    reference, app, adapter = _loaded(tmp_path, dtype=torch.bfloat16)
    bundle = _bundle(reference)
    bundle = replace(
        bundle,
        **{
            name: getattr(bundle, name).to(torch.bfloat16)
            for name in (
                "hidden_states",
                "audio_hidden_states",
                "encoder_hidden_states",
                "audio_encoder_hidden_states",
            )
        },
    )
    kwargs = _kwargs(bundle)
    with torch.no_grad():
        actual = adapter(**kwargs)
        expected = reference(**kwargs)
        rounded = reference(
            **{
                **kwargs,
                "timestep": bundle.timestep.to(torch.bfloat16),
                "audio_timestep": bundle.timestep.to(torch.bfloat16),
            }
        )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert any(
        not torch.equal(want, altered) for want, altered in zip(expected, rounded, strict=True)
    )


def test_unknown_checkpoint_keys_are_ignored(tmp_path):
    # A field a newer diffusers adds must not break loading; strict weight loading still
    # refuses a checkpoint whose layers differ.
    Config, _, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    before = Config.from_pretrained(directory, **GEOMETRY)
    path = directory / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "future_field": 1}))
    assert Config.from_pretrained(directory, **GEOMETRY) == before


def test_adapter_reports_loaded_tensor_dtype_and_device_after_to(tmp_path):
    _, app, adapter = _loaded(tmp_path)
    adapter.to(dtype=torch.bfloat16)
    assert next(app.module.transformer.parameters()).dtype == torch.bfloat16
    assert adapter.dtype == torch.bfloat16
    # Meta is sufficient to exercise device reporting without requiring a GPU.
    adapter.to(device="meta")
    assert next(app.module.transformer.parameters()).device == torch.device("meta")
    assert adapter.device == torch.device("meta")


def test_official_gate_policy_covers_component_warmup_and_adapter_without_sigma_rescaling(
    tmp_path, monkeypatch
):
    from difflet.backends.cuda.ltx_2 import official_compatibility as policy

    Config, Component, Adapter = _api()
    directory = tmp_path / "transformer"
    reference = _checkpoint(directory).bfloat16()
    cfg = Config.from_pretrained(directory, torch_dtype=torch.bfloat16, **GEOMETRY)
    seen = []
    configure = policy.configure_official_forward

    def instrument(model):
        result = configure(model)
        for name in ["av_cross_attn_video_a2v_gate", "av_cross_attn_audio_v2a_gate"]:
            getattr(model, name).register_forward_hook(
                lambda module, args, result, name=name: seen.append(
                    (name, args[0].detach().clone())
                )
            )
        return result

    monkeypatch.setattr(policy, "configure_official_forward", instrument)
    app = Component(
        model_path=str(directory), config=cfg, device="cpu", generation_profile="ltx_official_bf16"
    )
    cache = tmp_path / "cache"
    app.compile(cache)
    app.load(cache)
    assert seen  # The actual component warmup reached both gates.
    factor = cfg.cross_attn_timestep_scale_multiplier / cfg.timestep_scale_multiplier
    expected = app.get_example_inputs()[5].flatten() * factor
    assert all(torch.equal(timestep, expected) for _, timestep in seen)
    seen.clear()
    bundle = _bundle(reference)
    inputs = tuple(
        value.bfloat16() if index < 4 else value
        for index, value in enumerate(bundle.as_model_inputs())
    )
    with torch.no_grad():
        app(*inputs)
    assert len(seen) == 2 and all(
        torch.equal(timestep, inputs[5].flatten() * factor) for _, timestep in seen
    )
    seen.clear()
    kwargs = _kwargs(bundle)
    for key in [
        "hidden_states",
        "audio_hidden_states",
        "encoder_hidden_states",
        "audio_encoder_hidden_states",
    ]:
        kwargs[key] = kwargs[key].bfloat16()
    kwargs["sigma"] = torch.tensor([0.123])
    kwargs["audio_sigma"] = torch.tensor([0.456])
    with torch.no_grad():
        Adapter(app)(**kwargs)
    assert len(seen) == 2
    assert torch.equal(seen[0][1], kwargs["audio_sigma"] * factor)
    assert torch.equal(seen[1][1], kwargs["sigma"] * factor)


# ------------------------------------------------ CFG-parallel on two gloo ranks

CFG_WORLD = 2


def test_cfg_parallel_component_has_a_cfg_two_mesh_and_batch_two_examples(tmp_path, monkeypatch):
    # The CLI parent compiles before torchrun starts the ranks (WORLD_SIZE unset, no
    # process group): the manifest it writes records the cfg=2 mesh the ranks load.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    Config, Component, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    cfg = Config.from_pretrained(directory, cfg_parallel_enabled=True, **GEOMETRY)
    app = Component(model_path=str(directory), config=cfg, device="cpu")
    assert app.config == MeshSpec(cfg=2, tp=1)
    assert [tuple(t.shape) for t in app.get_example_inputs()] == [
        (2, 18, 8),
        (2, 18, 8),
        (2, 6, 24),
        (2, 6, 24),
        (2,),
        (2,),
        (2, 6),
        (2, 6),
        (2, 3, 18, 2),
        (2, 1, 18, 2),
    ]
    app.compile(tmp_path / "cache")
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 2, "cp": 1, "tp": 1}


@pytest.mark.parametrize(
    "parallel, world",
    [
        (dict(cfg_parallel_enabled=True), 2),
        (dict(tp_degree=2), 2),
        (dict(cfg_parallel_enabled=True, tp_degree=2), 4),
    ],
)
def test_parallel_load_without_its_world_is_refused_before_the_weights(
    tmp_path, monkeypatch, parallel, world
):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    from difflet.backends.cuda.ltx_2 import transformer

    def no_load(*args, **kwargs):
        pytest.fail("weights were read before the process group was checked")

    monkeypatch.setattr(transformer, "load_checkpoint_into", no_load)
    Config, Component, _ = _api()
    directory = tmp_path / "transformer"
    _checkpoint(directory)
    cfg = Config.from_pretrained(directory, **parallel, **GEOMETRY)
    app = Component(model_path=str(directory), config=cfg, device="cpu")
    app.compile(tmp_path / "cache")
    assert not dist.is_initialized()
    with pytest.raises(RuntimeError, match=rf"torchrun --nproc_per_node={world}"):
        app.load(tmp_path / "cache")
    assert app.module is None and not app.is_loaded


def _pair(reference, *, official=False):
    """Guidance's batch of 2 as a profile passes it: two different rows, so a missed split
    or a gather in the wrong order cannot pass. The official profile passes per-token
    timesteps and no masks."""
    rows = [_kwargs(_bundle(reference, scale=scale)) for scale in (1.0, 0.37)]
    rows[1]["encoder_attention_mask"] = ~rows[1]["encoder_attention_mask"]
    kwargs = {
        name: torch.cat([value, rows[1][name]]) if isinstance(value, torch.Tensor) else value
        for name, value in rows[0].items()
    }
    if official:
        kwargs.update(
            timestep=kwargs["timestep"].reshape(-1, 1).expand(-1, 18),
            audio_timestep=kwargs["audio_timestep"].reshape(-1, 1).expand(-1, 18),
            encoder_attention_mask=None,
            audio_encoder_attention_mask=None,
        )
    return kwargs


def _cfg_worker(rank: int, root: str) -> None:
    os.environ.update(WORLD_SIZE=str(CFG_WORLD), RANK=str(rank), LOCAL_RANK=str(rank))
    # A file rendezvous, not a port: a port probed free in the parent can be taken by
    # another pytest-xdist worker's gloo ranks before rank 0 binds it (EADDRINUSE).
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=CFG_WORLD,
        timeout=datetime.timedelta(seconds=60),
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh

    try:
        Config, Component, Adapter = _api()
        directory = Path(root) / "transformer"
        cfg = Config.from_pretrained(
            directory, torch_dtype=torch.float32, cfg_parallel_enabled=True, **GEOMETRY
        )
        app = Component(model_path=str(directory), config=cfg, device="cpu")
        cache = Path(root) / f"cache-{rank}"
        app.compile(cache)
        app.load(cache)  # the batch-2 warm-up runs the split and the gather too
        # This rank must run one branch: record the batch each stream enters with.
        batches = []
        transformer = app.module.transformer
        for stream in (transformer.proj_in, transformer.audio_proj_in):
            stream.register_forward_pre_hook(lambda _m, args: batches.append(args[0].shape[0]))
        inputs = torch.load(Path(root) / "inputs.pt")
        adapter = Adapter(app)
        with torch.no_grad():
            results = {name: adapter(**kwargs) for name, kwargs in inputs["calls"].items()}
            results["ten_tensor"] = app(*inputs["ten_tensor"])
        torch.save({"results": results, "batches": batches}, Path(root) / f"rank-{rank}.pt")
    finally:
        parallel_mesh.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
def test_cfg_parallel_equals_one_process_on_the_same_batch(tmp_path, monkeypatch):
    """Two ranks, one CFG branch each, gathered back: every rank returns both streams' full
    batch, equal to one process running the batch of 2. A batch of 1 (no guidance) runs whole
    on each rank."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    reference, app, adapter = _loaded(tmp_path)  # one process, FP32; saves the checkpoint
    calls = {
        "diffusers": _pair(reference),
        "official": _pair(reference, official=True),
        "unguided": _kwargs(_bundle(reference)),
    }
    ten_tensor = tuple(
        torch.cat([a, b])
        for a, b in zip(
            _bundle(reference).as_model_inputs(),
            _bundle(reference, scale=0.37).as_model_inputs(),
            strict=True,
        )
    )
    with torch.no_grad():
        expected = {name: adapter(**kwargs) for name, kwargs in calls.items()}
        expected["ten_tensor"] = app(*ten_tensor)
    for name in ("diffusers", "official", "ten_tensor"):
        assert all(
            out.shape == (2, 18, 8) and not torch.allclose(out[0], out[1]) for out in expected[name]
        )
    torch.save({"calls": calls, "ten_tensor": ten_tensor}, tmp_path / "inputs.pt")

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle _cfg_worker by this module's importlib name
    # (``unit.backends.test_cuda_ltx2_transformer``): put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_cfg_worker, args=(str(tmp_path),), nprocs=CFG_WORLD, join=True)
    assert not dist.is_initialized()  # the parent never joined a group

    for rank in range(CFG_WORLD):
        got = torch.load(tmp_path / f"rank-{rank}.pt")
        # Four calls, two streams each, every one at batch 1 on this rank.
        assert got["batches"] == [1] * 8, got["batches"]
        for name, want in expected.items():
            for actual, wanted in zip(got["results"][name], want, strict=True):
                assert actual.shape == wanted.shape
                torch.testing.assert_close(actual, wanted, rtol=1e-6, atol=1e-6)


# ------------------------------------------- tensor parallelism on gloo ranks


def test_tp_component_splits_every_block_by_heads_and_feed_forward_columns(tmp_path, monkeypatch):
    # The CLI parent compiles before torchrun starts the ranks: the manifest records the tp mesh,
    # and the module this rank builds holds half of every attention and feed-forward.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    Config, Component, _ = _api()
    directory = tmp_path / "transformer"
    reference = _checkpoint(directory)
    cfg = Config.from_pretrained(directory, tp_degree=2, **GEOMETRY)
    app = Component(model_path=str(directory), config=cfg, device="cpu")
    assert app.config == MeshSpec(tp=2)
    app.compile(tmp_path / "cache")
    manifest = json.loads((tmp_path / "cache" / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": 1, "tp": 2}
    module = app.build_module().transformer
    names = (
        "attn1",
        "audio_attn1",
        "attn2",
        "audio_attn2",
        "audio_to_video_attn",
        "video_to_audio_attn",
    )
    for block, whole in zip(module.transformer_blocks, reference.transformer_blocks, strict=True):
        for name in names:
            attn, full = getattr(block, name), getattr(whole, name)
            assert attn.heads * 2 == full.heads and attn.inner_dim * 2 == full.inner_dim
            assert attn.to_q.weight.shape == (attn.inner_dim, full.to_q.in_features)
            assert (
                attn.to_k.weight.shape
                == attn.to_v.weight.shape
                == (
                    attn.inner_kv_dim,
                    full.to_k.in_features,
                )
            )
            assert attn.norm_q.weight.shape == attn.norm_k.weight.shape == (attn.inner_dim,)
            assert attn.to_out[0].weight.shape == (full.out_dim, attn.inner_dim)
        for ff, full in ((block.ff, whole.ff), (block.audio_ff, whole.audio_ff)):
            up, down = full.net[0].proj, full.net[2]
            assert ff.net[0].proj.weight.shape == (up.out_features // 2, up.in_features)
            assert ff.net[2].weight.shape == (down.out_features, down.in_features // 2)


#: The layouts each world size runs, all against one process: tp=2 on two ranks; tp=4 and
#: CFG-parallel beside tp=2 (one TP group per guidance branch) on four.
TP_LAYOUTS = {
    2: (dict(tp_degree=2),),
    4: (dict(tp_degree=4), dict(tp_degree=2, cfg_parallel_enabled=True)),
}


def _tp_worker(rank: int, world: int, root: str) -> None:
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh

    try:
        Config, Component, Adapter = _api()
        directory = Path(root) / "transformer"
        inputs = torch.load(Path(root) / "inputs.pt")
        results = []
        for index, parallel in enumerate(TP_LAYOUTS[world]):
            cfg = Config.from_pretrained(
                directory, torch_dtype=torch.float32, **parallel, **GEOMETRY
            )
            app = Component(model_path=str(directory), config=cfg, device="cpu")
            cache = Path(root) / f"cache-{index}-{rank}"
            app.compile(cache)
            app.load(cache)  # the warm-up runs every reduce (and the CFG split and gather)
            assert app.module.transformer.transformer_blocks[0].attn1.heads == (
                TINY["num_attention_heads"] // parallel["tp_degree"]
            )
            adapter = Adapter(app)
            with torch.no_grad():
                got = {name: adapter(**kwargs) for name, kwargs in inputs["calls"].items()}
                got["ten_tensor"] = app(*inputs["ten_tensor"])
            results.append(got)
            parallel_mesh.destroy_parallel_mesh()
        torch.save(results, Path(root) / f"rank-{rank}.pt")
    finally:
        parallel_mesh.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("world", sorted(TP_LAYOUTS))
def test_tensor_parallel_equals_one_process(tmp_path, monkeypatch, world):
    """Every rank of every layout returns both streams equal to one process, for guidance's
    masked pair, an unguided batch of 1 and the ten-tensor call. FP32: TP reorders each
    row-parallel sum and the q/k statistics, so they agree to rounding; a wrong head slice of
    the weights, norms or rotary tables, or a missed reduce, moves them by far more."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    reference, app, adapter = _loaded(tmp_path)  # one process, FP32; saves the checkpoint
    calls = {"diffusers": _pair(reference), "unguided": _kwargs(_bundle(reference))}
    ten_tensor = tuple(
        torch.cat([a, b])
        for a, b in zip(
            _bundle(reference).as_model_inputs(),
            _bundle(reference, scale=0.37).as_model_inputs(),
            strict=True,
        )
    )
    with torch.no_grad():
        expected = {name: adapter(**kwargs) for name, kwargs in calls.items()}
        expected["ten_tensor"] = app(*ten_tensor)
    assert all(out.abs().max() > 0.1 for outs in expected.values() for out in outs)
    torch.save({"calls": calls, "ten_tensor": ten_tensor}, tmp_path / "inputs.pt")

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_tp_worker, args=(world, str(tmp_path)), nprocs=world, join=True)
    assert not dist.is_initialized()

    for rank in range(world):
        layouts = torch.load(tmp_path / f"rank-{rank}.pt")
        assert len(layouts) == len(TP_LAYOUTS[world])
        for got in layouts:
            for name, want in expected.items():
                for actual, wanted in zip(got[name], want, strict=True):
                    assert actual.shape == wanted.shape
                    torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-5)
