"""HunyuanVideo 1.5 GPU spec, public factory, and the application on the real Diffusers driver."""

import datetime
import os
import subprocess
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import (
    AutoencoderKLHunyuanVideo15,
    ClassifierFreeGuidance,
    FlowMatchEulerDiscreteScheduler,
    HunyuanVideo15Pipeline,
)
from diffusers.models.modeling_utils import ModelMixin

from tests.unit.backends.test_cuda_hunyuan15_transformer import TINY, _component, _inputs

MODEL = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"


@pytest.fixture(autouse=True)
def _cpu_ops_unless_set(monkeypatch):
    # With no backend set, bind difflet.ops to the CPU ops (a Neuron host would bind Neuron's).
    monkeypatch.setenv("DIFFLET_BACKEND", os.environ.get("DIFFLET_BACKEND") or "cpu")


def _application(tmp_path):
    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    return CudaHunyuanVideo15Application(
        model_path=str(tmp_path),
        parallel=DiffletParallelConfig(tp_degree=1),
        dtype="fp32",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
    )


class TinyVAE(ModelMixin):
    temporal_compression_ratio = 4
    spatial_compression_ratio = 16

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(latent_channels=4)


def _pipeline(transformer):
    pipe = HunyuanVideo15Pipeline(
        transformer=transformer,
        vae=TinyVAE(),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=5),
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        guider=ClassifierFreeGuidance(guidance_scale=6.0),
    )
    pipe.vision_num_semantic_tokens = 3

    def encode(self, prompt=None, **kwargs):
        inputs = _inputs()
        # Deterministic conditioning distinguishes prompt, glyph and negative branches.
        offset = sum(ord(c) for c in (prompt or "")) % 17 / 17
        glyph = '"' in (prompt or "")
        return (
            (inputs["encoder_hidden_states"] + offset).to(kwargs["dtype"]),
            inputs["encoder_attention_mask"],
            (inputs["encoder_hidden_states_2"] - offset).to(kwargs["dtype"]),
            (
                inputs["encoder_attention_mask_2"]
                if glyph
                else torch.zeros_like(inputs["encoder_attention_mask_2"])
            ),
        )

    pipe.encode_prompt = MethodType(encode, pipe)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _assert_driver_close(actual, expected, dtype, *, bf16_fraction):
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    else:
        bound = bf16_fraction * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, atol=bound, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hv15_real_driver_cfg_aba_and_negative_prompts(tmp_path, monkeypatch, dtype):
    from difflet.backends.cuda.hunyuan_video_15.application import HunyuanVideo15DiTAdapter

    reference, component = _component(tmp_path, dtype=dtype)
    reference.to(dtype)
    if dtype == torch.bfloat16:
        import difflet.backends.cuda.hunyuan_video_15.modeling as modeling
        from difflet.backends.cuda.ops_impl.attention import attention

        monkeypatch.setattr(modeling, "attention", attention)
    app = _application(tmp_path)
    app.config = component.dit_config
    app.transformer = component
    app.adapter = HunyuanVideo15DiTAdapter(component)
    app.pipe = _pipeline(app.adapter)
    app.load_text_encoders = True
    # Encoding is substituted only at the text-encoder boundary above.
    app.pipe.tokenizer = object()
    app._guider_config = dict(app.pipe.guider.config)
    noise = torch.randn(1, 4, 3, 2, 2, generator=torch.Generator().manual_seed(8))
    outputs = []
    for prompt, negative, scale in [
        ("a cat", "", 6.0),
        ('a sign "你好"', "blur", 1.0),
        ("a cat", "", 6.0),
        ("a cat", "motion", 6.0),
    ]:
        stock = _pipeline(reference)
        stock.guider = ClassifierFreeGuidance(guidance_scale=scale)
        # Capture each actual denoiser input/output, hence every scheduler transition.
        stock_calls = []
        candidate_calls = []
        ref_hook = reference.register_forward_hook(
            lambda m, a, k, y: stock_calls.append(y[0].clone()), with_kwargs=True
        )
        candidate_hook = component.module.register_forward_hook(
            lambda m, a, k, y: candidate_calls.append(y[0].clone()), with_kwargs=True
        )
        try:
            with torch.no_grad():
                expected = stock(
                    prompt=prompt,
                    negative_prompt=negative,
                    latents=noise.clone(),
                    height=32,
                    width=32,
                    num_frames=9,
                    num_inference_steps=3,
                    output_type="latent",
                ).frames
                actual = app.generate(
                    prompt,
                    negative_prompt=negative,
                    guidance_scale=scale,
                    latents=noise.clone(),
                    num_inference_steps=3,
                    output_type="latent",
                )
        finally:
            ref_hook.remove()
            candidate_hook.remove()
        assert len(stock_calls) == len(candidate_calls) == (3 if scale == 1 else 6)
        # FP32 checks the driver, its CFG scale and negative prompts included, to FP32
        # rounding. In BF16 the valid-prefix attention rounds differently from stock's masked
        # attention, by an amount that depends on the CPU's BF16 kernels and scales with the
        # largest values rather than each element; on this tiny model that can exceed what a
        # wrong scale or prompt changes, so BF16 checks only that the path stays within BF16
        # resolution of stock: each denoiser call to 2^-6 of its peak magnitude, and the
        # final latents, where CFG at scale s can multiply a per-call difference by up to
        # 2s - 1, to 2^-4.
        for a, b in zip(candidate_calls, stock_calls):
            _assert_driver_close(a, b, dtype, bf16_fraction=2**-6)
        _assert_driver_close(actual, expected, dtype, bf16_fraction=2**-4)
        outputs.append(actual)
    torch.testing.assert_close(outputs[0], outputs[2], atol=0, rtol=0)
    assert not torch.equal(outputs[0], outputs[3])


class Pipe:
    tokenizer = object()

    def __init__(self):
        self.guider = ClassifierFreeGuidance(guidance_scale=6)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append((kwargs, self.guider))
        return SimpleNamespace(frames=torch.full((1, 9, 3, 32, 32), 0.5))


def test_hv15_generation_contract_and_guider_reset(tmp_path):
    app = _application(tmp_path)
    app.config = SimpleNamespace(out_channels=4, latent_frames=3, latent_height=2, latent_width=2)
    app.pipe = Pipe()
    app._guider_config = dict(app.pipe.guider.config)
    output = app.generate('a sign "你好"', negative_prompt="blur", seed=7, num_inference_steps=3)
    assert output.shape == (1, 3, 9, 32, 32) and output.dtype == torch.float32
    assert torch.count_nonzero(output) == 0
    first = app.pipe.calls[0][1]
    app.generate("a cat", guidance_scale=1)
    assert app.pipe.calls[1][1] is not first
    assert app.pipe.calls[1][1].config.guidance_scale == 1
    assert app.pipe.calls[0][0]["negative_prompt"] == "blur"
    assert app.pipe.calls[0][0]["prompt"] == 'a sign "你好"'


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(num_inference_steps=0),
        dict(width=48),
        dict(num_frames=8),
        dict(output_type="pil"),
        dict(latents=torch.zeros(1, 4, 3, 2, 3)),
    ],
)
def test_hv15_generation_refusals_precede_driver(tmp_path, kwargs):
    app = _application(tmp_path)
    app.pipe = Pipe()
    app.config = SimpleNamespace(out_channels=4, latent_frames=3, latent_height=2, latent_width=2)
    with pytest.raises(ValueError):
        app.generate("a cat", **kwargs)
    with pytest.raises(ValueError, match="one prompt"):
        app.generate(["a cat", "a dog"])
    assert not app.pipe.calls


def test_hv15_load_companions_preserves_reference_text_contract(tmp_path, monkeypatch):
    from difflet.backends.cuda.hunyuan_video_15 import application

    _, component = _component(tmp_path)
    app = _application(tmp_path)
    app.config = component.dit_config
    app.transformer = component
    app.adapter = application.HunyuanVideo15DiTAdapter(component)
    monkeypatch.setattr(application, "configure_conditioning", lambda pipe: None)

    def load(*args, **kwargs):
        assert kwargs["transformer"] is None
        # The real constructor, so the reference's text contract is what is checked.
        return HunyuanVideo15Pipeline(
            transformer=None,
            vae=AutoencoderKLHunyuanVideo15(
                latent_channels=4, block_out_channels=(8,) * 5, layers_per_block=1
            ),
            text_encoder=torch.nn.Identity(),
            tokenizer=None,
            text_encoder_2=torch.nn.Identity(),
            tokenizer_2=None,
            scheduler=FlowMatchEulerDiscreteScheduler(shift=5),
            guider=ClassifierFreeGuidance(guidance_scale=6),
        )

    monkeypatch.setattr(HunyuanVideo15Pipeline, "from_pretrained", load)
    app.load_companions()
    assert app.pipe.prompt_template_encode_start_idx == 108
    assert app.pipe.tokenizer_max_length == 1000 and app.pipe.tokenizer_2_max_length == 256
    assert app.pipe.vision_num_semantic_tokens == 729
    assert app.pipe.vae.use_tiling


def test_hv15_gpu_spec_preserves_legacy_backend_contract():
    from difflet.models.spec import gpu_model_spec, gpu_spec_for_cli_model_id
    from difflet.registry import resolve_model

    spec = gpu_model_spec("hunyuan_video_15")
    assert spec is not None and gpu_spec_for_cli_model_id(MODEL) is spec
    assert (spec.guidance, spec.accepts_negative_prompt, spec.accepts_cfg_parallel) == (
        "cfg",
        True,
        True,
    )
    assert (
        spec.default_height,
        spec.default_width,
        spec.default_num_frames,
        spec.default_steps,
        spec.default_guidance_scale,
        spec.default_fps,
    ) == (480, 848, 121, 50, 6, 24)
    entry = resolve_model(MODEL)
    assert entry.backends == ("trainium", "neuron", "cuda")
    # The registry keeps the Trainium layout (#139: TP2 x CFG2, standard CFG); the GPU
    # spec above does not change it.
    assert entry.default_parallel.tp_degree == 2 and entry.default_parallel.cfg_parallel_enabled
    assert not entry.require_capabilities().is_distilled
    assert spec.served_checkpoint_ids == (MODEL,) and not spec.prompt_budgets


@pytest.mark.parametrize("load_in_factory", [True, False])
def test_hv15_public_factory_loads_real_transformer(tmp_path, monkeypatch, load_in_factory):
    from diffusers import HunyuanVideo15Transformer3DModel
    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline import difflet_pipeline as factory
    from difflet.pipeline.parallel_config import DiffletParallelConfig
    from difflet.platforms.cuda import CudaPlatform

    ref = HunyuanVideo15Transformer3DModel(**TINY).eval()
    ref.save_pretrained(tmp_path / "transformer")
    monkeypatch.setattr(CudaPlatform, "prepare_runtime", lambda *a: None)
    monkeypatch.setattr(factory, "resolve_model_path", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr(CudaHunyuanVideo15Application, "load_companions", lambda *a: None)
    pipe = factory.DiffletPipeline.from_pretrained(
        MODEL,
        backend="cuda",
        # The registry's default layout is Trainium's (TP2 x CFG2); GPU callers pass TP=1.
        parallel=DiffletParallelConfig(tp_degree=1),
        dtype=torch.float32,
        height=32,
        width=32,
        num_frames=9,
        load=load_in_factory,
        skip_compile=not load_in_factory,
        skip_warmup=True,
        compile_cache_dir=str(tmp_path / "cache"),
        application_kwargs={"device": "cpu"},
    )
    if not load_in_factory:
        pipe.compile()
        pipe.load(skip_warmup=True)
    assert pipe.parallel.tp_degree == 1 and pipe.app.transformer.is_loaded
    with torch.no_grad():
        torch.testing.assert_close(
            pipe.app.transformer(**_inputs(), return_dict=False)[0],
            ref(**_inputs(), return_dict=False)[0],
            atol=1e-4,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "over, flags, world",
    [
        ({"cfg_parallel": True}, ["--cfg-parallel"], 2),
        ({"tp_degree": 2, "sp_enabled": True}, ["--tp-degree", "2", "--sp"], 2),
        ({"tp_degree": 2, "cfg_parallel": True}, ["--tp-degree", "2", "--cfg-parallel"], 4),
    ],
)
def test_hv15_cli_relaunches_cfg_and_tp_ranks_under_torchrun(monkeypatch, over, flags, world):
    from difflet.models.spec import gpu_model_spec
    from tests.unit.cli.test_gpu_cli import _orch

    launches = []
    monkeypatch.setattr(
        "difflet.cli.runner.run_torchrun", lambda n, argv: launches.append((n, argv)) or 0
    )
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    orch = _orch(gpu_model_spec("hunyuan_video_15"), **over)
    orch.refuse_unsupported()
    parallel = orch.pipeline_kwargs(load=True)["parallel"]
    assert parallel.cfg_parallel_enabled is bool(over.get("cfg_parallel"))
    assert (parallel.tp_degree, parallel.sp_enabled) == (
        over.get("tp_degree", 1),
        bool(over.get("sp_enabled")),
    )
    # The parent re-execs `generate` as cfg x tp ranks; each loads its part and runs the
    # full request.
    flags = ["--model-id", MODEL, *flags, "--prompt", "a cat"]
    orch.generate(argv=["difflet", "run", *flags])
    assert launches == [(world, ["-m", "difflet.cli.main", "generate", *flags])]


def test_hv15_parallel_config_reaches_the_dit_config_and_mesh(tmp_path):
    import json

    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(TINY))
    app = CudaHunyuanVideo15Application(
        model_path=str(tmp_path),
        parallel=DiffletParallelConfig(tp_degree=2, sp_enabled=True, cfg_parallel_enabled=True),
        dtype="bf16",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
    )
    assert (app.config.tp_degree, app.config.sp_enabled) == (2, True)
    assert (app.transformer.config.cfg, app.transformer.config.tp) == (2, 2)  # the mesh


# ------------------------------------- CFG-parallel (with TP) on two or four gloo ranks

CFG_REQUESTS = [("a cat", "", 6.0), ("a cat", "motion", 6.0), ('a sign "你好"', "blur", 1.0)]


def _cfg_generate(root, cache, *, cfg_parallel, tp=1):
    """Each request's final latents through the real driver, and the text embedding of every
    transformer call this process ran."""
    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    app = CudaHunyuanVideo15Application(
        model_path=str(root),
        parallel=DiffletParallelConfig(tp_degree=tp, cfg_parallel_enabled=cfg_parallel),
        dtype="fp32",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
    )
    app.transformer.compile(cache)
    app.transformer.load(cache, skip_warmup=True)
    app.pipe = _pipeline(app.adapter)
    app._guider_config = dict(app.pipe.guider.config)
    calls = []
    app.transformer.module.register_forward_pre_hook(
        lambda _m, args: calls.append(args[2].sum().item())
    )
    noise = torch.randn(1, 4, 3, 2, 2, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        outputs = [
            app.generate(
                prompt,
                negative_prompt=negative,
                guidance_scale=scale,
                latents=noise.clone(),
                num_inference_steps=3,
                output_type="latent",
            )
            for prompt, negative, scale in CFG_REQUESTS
        ]
    return outputs, calls


def _cfg_worker(rank, root, tp):
    world = 2 * tp
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))
    # A file rendezvous, not a port another pytest-xdist worker's ranks could take first.
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=60),
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh

    try:
        result = _cfg_generate(Path(root), Path(root) / f"cache-{rank}", cfg_parallel=True, tp=tp)
        torch.save(result, Path(root) / f"rank-{rank}.pt")
    finally:
        parallel_mesh.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("tp", [1, 2])
def test_hv15_cfg_parallel_equals_one_process(tmp_path, monkeypatch, tp):
    """Two CFG ranks, one guidance branch each, gathered back: every rank's latents equal one
    process running both branches. At guidance 1 there is one branch, which each rank runs.
    At tp=2 each branch runs on its own two-rank TP group (mesh cfg=2 x tp=2, four ranks)."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import HunyuanVideo15Transformer3DModel
    from difflet.backends.cuda.ops_impl import parallel_mesh

    torch.manual_seed(42)
    HunyuanVideo15Transformer3DModel(**TINY).save_pretrained(tmp_path / "transformer")
    parallel_mesh.destroy_parallel_mesh()  # process-global; this process runs at cfg=1
    expected, calls = _cfg_generate(tmp_path, tmp_path / "cache", cfg_parallel=False)
    assert len(calls) == 6 + 6 + 3 and not torch.equal(expected[0], expected[1])

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    if tp > 1:
        # The ranks' TP layers reduce over the mesh's TP group: bind difflet.ops to the CUDA
        # backend's ops (on the CPU device) in the spawned ranks.
        monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    # Spawned children unpickle _cfg_worker by this module's importlib name
    # (``unit.models.hunyuan_video_15.test_cuda_application``): put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    mp.spawn(_cfg_worker, args=(str(tmp_path), tp), nprocs=2 * tp, join=True)
    ranks = [torch.load(tmp_path / f"rank-{rank}.pt") for rank in range(2 * tp)]
    # TP changes the order of each row-parallel sum: equal to rounding, not bit for bit.
    tolerance = 1e-6 if tp == 1 else 1e-5
    for outputs, _ in ranks:
        for actual, wanted in zip(outputs, expected, strict=True):
            torch.testing.assert_close(actual, wanted, rtol=tolerance, atol=tolerance)
    # One transformer call per step on each rank: on guided steps the ranks of CFG rank 0 (the
    # first tp ranks) ran the conditional branch and those of CFG rank 1 the unconditional
    # one; at guidance 1 every rank ran the conditional one.
    for rank, (_, rank_calls) in enumerate(ranks):
        branch = rank // tp
        assert rank_calls == calls[branch:12:2] + calls[12:]


def test_hv15_spec_and_cli_import_without_torch():
    code = """
import sys
from difflet.models.spec import gpu_model_spec
from difflet.backends.gpu.cli import GpuOrchestrator
spec=gpu_model_spec("hunyuan_video_15")
assert spec.guidance=="cfg"
assert "torch" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DIFFLET_BACKEND": "cpu"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ------------------------------------------------------------ TeaCache (fixed cadence)

TEACACHE_STEPS = 14  # the controller's window is [5, 9): cadence 2 skips steps 6 and 8
SKIPPED = (6, 8)


def _teacache_generate(root, cache, *, cadence, guidance_scale=6.0, **parallel):
    """One request through the real driver: the application, the final latents, the timestep
    of every transformer call this process ran, the scheduler's timesteps and the guided
    prediction of every step."""
    from difflet.backends.cuda.hunyuan_video_15.application import CudaHunyuanVideo15Application
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    app = CudaHunyuanVideo15Application(
        model_path=str(root),
        parallel=DiffletParallelConfig(**{"tp_degree": 1, **parallel}),
        dtype="fp32",
        shape=dict(height=32, width=32, num_frames=9),
        device="cpu",
        teacache_cadence=cadence,
    )
    app.transformer.compile(cache)
    app.transformer.load(cache, skip_warmup=True)
    app.pipe = _pipeline(app.adapter)
    app._guider_config = dict(app.pipe.guider.config)
    calls, guided = [], []
    app.transformer.module.register_forward_pre_hook(lambda _m, args: calls.append(args[1].item()))
    step = app.pipe.scheduler.step
    app.pipe.scheduler.step = lambda pred, *a, **k: (
        guided.append(pred.clone()) or step(pred, *a, **k)
    )
    noise = torch.randn(1, 4, 3, 2, 2, generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        latents = app.generate(
            "a cat",
            guidance_scale=guidance_scale,
            latents=noise,
            num_inference_steps=TEACACHE_STEPS,
            output_type="latent",
        )
    return app, latents, calls, app.pipe.scheduler.timesteps.tolist(), guided


def _scheduled_calls(timesteps, *, skipped, branches):
    return [t for i, t in enumerate(timesteps) if i not in skipped for _ in range(branches)]


@pytest.mark.parametrize("cadence, scale", [(None, 6.0), (2, 6.0), (2, 1.0)])
def test_hv15_teacache_cadence_skips_the_scheduled_steps_of_every_branch(
    tmp_path, capsys, cadence, scale
):
    from diffusers import HunyuanVideo15Transformer3DModel
    from difflet.backends.cuda.ops_impl import parallel_mesh

    torch.manual_seed(42)
    HunyuanVideo15Transformer3DModel(**TINY).save_pretrained(tmp_path / "transformer")
    parallel_mesh.destroy_parallel_mesh()  # process-global; this process runs at cfg=1
    app, latents, calls, timesteps, guided = _teacache_generate(
        tmp_path, tmp_path / "cache", cadence=cadence, guidance_scale=scale
    )
    assert (app.adapter.teacache is None) is (cadence is None)
    assert len(timesteps) == len(guided) == TEACACHE_STEPS
    # The guider runs the conditional and then the unconditional branch on every full step
    # (the conditional one alone at guidance 1), and neither on a skipped step.
    skipped = SKIPPED if cadence else ()
    assert calls == _scheduled_calls(timesteps, skipped=skipped, branches=1 if scale == 1 else 2)
    assert torch.isfinite(latents).all()
    stats = "[teacache] stats: {'full_steps': 12, 'skipped_steps': 2}"
    assert (stats in capsys.readouterr().out) is (cadence is not None)
    if cadence:
        # Each branch extrapolates its own prediction and the guider combines them linearly,
        # so a skipped step's guided prediction is the extrapolation of the guided ones: the
        # prediction the Trainium loop caches.
        torch.testing.assert_close(guided[6], 2 * guided[5] - guided[4])
        torch.testing.assert_close(guided[8], 2 * guided[7] - guided[6])


def test_hv15_teacache_cadence_reaches_the_application():
    from difflet.models.spec import gpu_model_spec
    from tests.unit.cli.test_gpu_cli import _orch

    orch = _orch(gpu_model_spec("hunyuan_video_15"), teacache_cadence=2)
    orch.refuse_unsupported()
    assert orch.pipeline_kwargs(load=True)["application_kwargs"] == {"teacache_cadence": 2}


# The layouts HunyuanVideo 1.5 runs on several GPUs, by process count.
TEACACHE_LAYOUTS = {
    2: {
        "cfg": dict(cfg_parallel_enabled=True),
        "tp": dict(tp_degree=2),
        "tp-sp": dict(tp_degree=2, sp_enabled=True),
        "ulysses": dict(cp_degree=2, cp_mode="ulysses"),
        "gather_kv": dict(cp_degree=2, cp_mode="gather_kv"),
    },
    4: {"tp-cfg": dict(tp_degree=2, cfg_parallel_enabled=True)},
}


def _teacache_worker(rank, root, world):
    os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=120),
    )
    from difflet.backends.cuda.hunyuan_video_15 import guidance
    from difflet.backends.cuda.ops_impl import parallel_mesh

    gathers = []
    gather = guidance.gather_from_tensor_model_parallel_region_with_dim
    guidance.gather_from_tensor_model_parallel_region_with_dim = lambda *a, **k: (
        gathers.append(1) or gather(*a, **k)
    )
    try:
        results = {}
        for name, layout in TEACACHE_LAYOUTS[world].items():
            app, latents, calls, timesteps, _ = _teacache_generate(
                Path(root), Path(root) / f"{name}-{rank}", cadence=2, **layout
            )
            # The layout really splits the request over every rank.
            tp = layout.get("tp_degree", 1)
            module = app.transformer.module
            assert app.transformer.config.world_size == world, name
            assert module.transformer_blocks[0].attn.heads == TINY["num_attention_heads"] // tp
            assert module.sequence_parallel is layout.get("sp_enabled", False), name
            assert app.config.cp_degree == layout.get("cp_degree", 1), name
            results[name] = (calls, timesteps, latents, len(gathers))
            gathers.clear()
            parallel_mesh.destroy_parallel_mesh()
        torch.save(results, Path(root) / f"rank-{rank}.pt")
    finally:
        parallel_mesh.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("world", sorted(TEACACHE_LAYOUTS))
def test_hv15_teacache_cadence_skips_the_same_steps_on_every_rank(tmp_path, monkeypatch, world):
    """Under CFG-parallel, tensor, sequence and context parallelism every rank runs the whole
    HunyuanVideo15Pipeline loop and the DiT's collectives: the ranks must skip the same steps
    (else one waits in a collective the other never joins), CFG-parallel must still gather the
    two branches' predictions on every step, and every rank must end on one process's
    latents."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    from diffusers import HunyuanVideo15Transformer3DModel
    from difflet.backends.cuda.ops_impl import parallel_mesh

    torch.manual_seed(42)
    HunyuanVideo15Transformer3DModel(**TINY).save_pretrained(tmp_path / "transformer")
    parallel_mesh.destroy_parallel_mesh()  # process-global; this process runs at cfg=1
    _, expected, _, _, _ = _teacache_generate(tmp_path, tmp_path / "cache", cadence=2)

    # The ranks bind difflet.ops to the CUDA backend's gloo-capable collectives on their fresh
    # import, and unpickle _teacache_worker by this module's importlib name
    # (``unit.models.hunyuan_video_15.test_cuda_application``): put tests/ on their sys.path.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    mp.spawn(_teacache_worker, args=(str(tmp_path), world), nprocs=world, join=True)
    assert not dist.is_initialized()

    ranks = [torch.load(tmp_path / f"rank-{rank}.pt") for rank in range(world)]
    for name, layout in TEACACHE_LAYOUTS[world].items():
        cfg_parallel = layout.get("cfg_parallel_enabled", False)
        calls, timesteps, latents, gathers = ranks[0][name]
        # Under CFG-parallel each rank runs one branch per step; otherwise both.
        branches = 1 if cfg_parallel else 2
        assert calls == _scheduled_calls(timesteps, skipped=SKIPPED, branches=branches), name
        for rank_calls, _, rank_latents, rank_gathers in (r[name] for r in ranks[1:]):
            assert rank_calls == calls, name
            assert torch.equal(rank_latents, latents), name
            assert rank_gathers == gathers, name
        assert gathers == (TEACACHE_STEPS if cfg_parallel else 0), name
        # TP and CP change the order of some sums: equal to rounding, not bit for bit.
        torch.testing.assert_close(latents, expected, rtol=1e-5, atol=1e-5, msg=name)
