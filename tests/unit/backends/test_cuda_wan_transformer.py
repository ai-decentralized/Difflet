"""One Wan DiT expert as a GPU component.

Runs on the CPU (``device="cpu"``): the application's load path — meta build,
materialize, diffusers safetensors → ``load_checkpoint_into`` with the FFN rename,
strict — is device-independent. The diffusers ``WanTransformer3DModel`` is the
oracle; the Difflet config is read from the twin's saved ``config.json`` so the two
cannot describe different models.
"""

import datetime
import json
import os

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import WanTransformer3DModel

# With no backend set, bind difflet.ops to the CPU ops for the modules imported below (a
# Trainium host would bind the Neuron ops).
_PINNED = "DIFFLET_BACKEND" not in os.environ
os.environ.setdefault("DIFFLET_BACKEND", "cpu")

from difflet.backends.cuda.ops_impl import parallel_mesh as pm  # noqa: E402
from difflet.backends.cuda.wan.transformer import CudaWanTransformerApplication  # noqa: E402
from difflet.models.wan.dit_config import WanDiTConfig  # noqa: E402
from difflet.pipeline.parallel_config import CP_MODES  # noqa: E402
from difflet.pipeline.parallel_mesh import MeshSpec  # noqa: E402

if _PINNED:
    del os.environ["DIFFLET_BACKEND"]

TINY = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=8,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=32,
    ffn_dim=32,
    num_layers=1,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
)
# 16x16 pixels, 5 frames -> a 2x2x2 latent (vae 8x spatial, 4x temporal).
GEOMETRY = dict(height=16, width=16, num_frames=5, text_seq_len=6)


@pytest.fixture(autouse=True)
def _clean_mesh():
    # The mesh is process-global and idempotent only for an equal spec: a cfg=2 test
    # after a tp=1 one (or before) must start from nothing.
    pm.destroy_parallel_mesh()
    yield
    pm.destroy_parallel_mesh()


def _reference(transformer_dir) -> WanTransformer3DModel:
    torch.manual_seed(0)
    reference = WanTransformer3DModel(**TINY).eval()
    reference.save_pretrained(str(transformer_dir))
    return reference


def _config(transformer_dir, **overrides) -> WanDiTConfig:
    return WanDiTConfig.from_pretrained(transformer_dir, **{**GEOMETRY, **overrides})


def _inputs(cfg: WanDiTConfig):
    torch.manual_seed(1)
    return (
        torch.randn(1, 4, cfg.latent_frames, cfg.latent_height, cfg.latent_width),
        torch.tensor([500.0]),
        torch.randn(1, 6, 16),
    )


def test_cuda_wan_expert_loads_diffusers_weights_and_matches(tmp_path):
    transformer = tmp_path / "transformer"
    reference = _reference(transformer)
    cfg = _config(transformer, torch_dtype=torch.float32)
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    cache = tmp_path / "cache"
    app.compile(str(cache))
    app.load(str(cache))  # warm-up runs the module on get_example_inputs()

    hidden_states, timestep, text = _inputs(cfg)
    with torch.no_grad():
        expected = reference(hidden_states, timestep, text, return_dict=False)[0]
        actual = app(hidden_states, timestep, text)
    assert actual.shape == expected.shape == (1, 4, 2, 2, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    assert all(not p.requires_grad for p in app.module.parameters())


def test_example_inputs_match_the_contract(tmp_path):
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, batch_size=2)
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    hidden_states, timestep, text = app.get_example_inputs()
    assert hidden_states.shape == (2, 4, 2, 2, 2)
    assert timestep.shape == (2,)
    assert text.shape == (2, 6, 16)
    # bf16 by default: the example inputs are in the model dtype.
    assert {t.dtype for t in (hidden_states, timestep, text)} == {torch.bfloat16}


def test_cfg_parallel_builds_on_a_cfg_two_mesh(tmp_path, monkeypatch):
    """CFG-parallel is accepted; the expert's mesh is cfg=2, tp=1.

    The CLI parent compiles before torchrun starts the ranks (WORLD_SIZE unset, no
    process group): the manifest it writes records the cfg=2 mesh the ranks load.
    """
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, cfg_parallel_enabled=True, batch_size=2)
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    assert app.config == MeshSpec(cfg=2, tp=1)
    hidden_states, timestep, text = app.get_example_inputs()
    assert hidden_states.shape[0] == timestep.shape[0] == text.shape[0] == 2
    cache = tmp_path / "cache"
    app.compile(str(cache))
    manifest = json.loads((cache / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 2, "cp": 1, "tp": 1}
    assert manifest["world_size"] == 2


def test_context_parallel_builds_on_a_cp_mesh(tmp_path, monkeypatch):
    """--cp-degree 2: the expert's mesh is cp=2, and the manifest the CLI parent writes before
    torchrun starts the ranks records it."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, context_parallel_enabled=True, cp_mode="ulysses")
    app = CudaWanTransformerApplication(
        model_path=str(transformer), config=cfg, device="cpu", cp_degree=2
    )
    assert app.config == MeshSpec(cp=2, tp=1)
    cache = tmp_path / "cache"
    app.compile(str(cache))
    manifest = json.loads((cache / "cuda_manifest.json").read_text())
    assert manifest["mesh"] == {"dp": 1, "cfg": 1, "cp": 2, "tp": 1}
    assert manifest["world_size"] == 2


@pytest.mark.parametrize(
    "overrides,cp_degree",
    [
        (dict(cfg_parallel_enabled=True, batch_size=2), 1),
        (dict(context_parallel_enabled=True, cp_mode="ulysses"), 2),
    ],
    ids=["cfg", "cp"],
)
def test_a_multi_process_load_without_its_world_is_refused_before_the_weights(
    tmp_path, monkeypatch, overrides, cp_degree
):
    """A direct API caller loading a cfg=2 or cp=2 expert in a plain process must be told to
    run under torchrun before ~70 GB of weights are read, not fail at the warm-up's first
    collective."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    import difflet.backends.cuda.wan.transformer as wan_transformer

    def _no_load(*a, **kw):
        raise AssertionError("weights were read before the world was checked")

    monkeypatch.setattr(wan_transformer, "load_checkpoint_into", _no_load)
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, **overrides)
    app = CudaWanTransformerApplication(
        model_path=str(transformer), config=cfg, device="cpu", cp_degree=cp_degree
    )
    cache = tmp_path / "cache"
    app.compile(str(cache))  # the CLI parent's compile needs no process group
    assert not torch.distributed.is_initialized()
    with pytest.raises(RuntimeError, match=r"torchrun --nproc_per_node=2"):
        app.load(str(cache))
    assert app.module is None and not app.is_loaded


# ------------------------------------------------ CFG-parallel on two gloo ranks

CFG_WORLD = 2


def _batch_two_inputs(cfg: WanDiTConfig):
    """[uncond, cond]: two different branches at one timestep, as the orchestrator stacks."""
    torch.manual_seed(2)
    return (
        torch.randn(2, 4, cfg.latent_frames, cfg.latent_height, cfg.latent_width),
        torch.tensor([500.0, 500.0]),
        torch.randn(2, 6, 16),
    )


def _cfg_worker(rank: int, transformer_dir: str, work_dir: str) -> None:
    os.environ.update(WORLD_SIZE=str(CFG_WORLD), RANK=str(rank), LOCAL_RANK=str(rank))
    # A file rendezvous, not a port: a port probed free in the parent can be taken by
    # another pytest-xdist worker's gloo ranks before rank 0 binds it (EADDRINUSE).
    dist.init_process_group(
        "gloo",
        init_method=f"file://{work_dir}/rendezvous",
        rank=rank,
        world_size=CFG_WORLD,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        from difflet.models.wan import modeling_wan

        cfg = _config(
            transformer_dir, torch_dtype=torch.float32, cfg_parallel_enabled=True, batch_size=2
        )
        app = CudaWanTransformerApplication(model_path=transformer_dir, config=cfg, device="cpu")
        cache = Path(work_dir) / f"cache-{rank}"
        app.compile(str(cache))
        app.load(str(cache), skip_warmup=False)  # the batch-2 warm-up runs the collective too

        # The rank must run its own branch only: record the batch the first block sees.
        block_batches = []
        app.module.blocks[0].register_forward_pre_hook(
            lambda _m, args: block_batches.append(int(args[0].shape[0]))
        )
        inputs = torch.load(Path(work_dir) / "inputs.pt")
        with torch.no_grad():
            out = app(*inputs)
        torch.save(
            {
                "out": out,
                "block_batches": block_batches,
                "gather_impl": modeling_wan.gather_from_tensor_model_parallel_region_with_dim.__module__,
                "cfg_group_is_process_group": isinstance(app.module.cfg_group, dist.ProcessGroup),
            },
            Path(work_dir) / f"rank-{rank}.pt",
        )
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
def test_cfg_parallel_forward_matches_the_serial_batch(tmp_path, monkeypatch):
    """Two ranks, one CFG branch each, gathered back to the full batch.

    Each rank denoises its slice of [uncond, cond] at batch 1 and the all-gather hands
    both ranks the whole batch-2 output, equal to one process running batch 2.
    """
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    transformer = tmp_path / "transformer"
    _reference(transformer)  # saved before spawning: both ranks load the same weights

    serial_cfg = _config(transformer, torch_dtype=torch.float32, batch_size=2)
    serial = CudaWanTransformerApplication(
        model_path=str(transformer), config=serial_cfg, device="cpu"
    )
    serial.compile(str(tmp_path / "serial-cache"))
    serial.load(str(tmp_path / "serial-cache"))
    inputs = _batch_two_inputs(serial_cfg)
    with torch.no_grad():
        expected = serial(*inputs)
    assert expected.shape == (2, 4, 2, 2, 2)
    # The two branches differ, so a gather in the wrong order (or one branch twice) fails.
    assert not torch.allclose(expected[0], expected[1])
    torch.save(inputs, tmp_path / "inputs.pt")

    # The ranks bind difflet.ops to the CUDA backend (its gloo-capable collectives) on
    # their fresh import of the modeling; the CPU backend's ops are single-process.
    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    # Spawned children unpickle _cfg_worker by this module's importlib name
    # (``unit.backends.test_cuda_wan_transformer``): put tests/ on their sys.path.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _cfg_worker,
        args=(str(transformer), str(tmp_path)),
        nprocs=CFG_WORLD,
        join=True,
    )
    assert not dist.is_initialized()  # the parent never joined a group

    for rank in range(CFG_WORLD):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert result["gather_impl"] == "difflet.backends.cuda.ops_impl.collectives"
        assert result["cfg_group_is_process_group"]
        assert result["block_batches"] == [1], result["block_batches"]
        assert result["out"].shape == (2, 4, 2, 2, 2)
        torch.testing.assert_close(result["out"], expected, rtol=1e-5, atol=1e-5)


# ------------------------------------------------ context parallel on two gloo ranks

CP_WORLD = 2
# 32x32 pixels, 5 frames -> a 2x4x4 latent, 8 patch tokens: 4 per rank.
CP_GEOMETRY = dict(GEOMETRY, height=32, width=32)


def _cp_worker(rank: int, transformer_dir: str, work_dir: str, cp_mode: str) -> None:
    os.environ.update(WORLD_SIZE=str(CP_WORLD), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{work_dir}/rendezvous",
        rank=rank,
        world_size=CP_WORLD,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        from types import SimpleNamespace

        import torch.nn.functional as F

        from difflet.backends.cuda.wan.fused_block import _attend
        from difflet.models.wan import modeling_wan

        cfg = WanDiTConfig.from_pretrained(
            transformer_dir,
            **CP_GEOMETRY,
            torch_dtype=torch.float32,
            context_parallel_enabled=True,
            cp_mode=cp_mode,
        )
        app = CudaWanTransformerApplication(
            model_path=transformer_dir, config=cfg, device="cpu", cp_degree=CP_WORLD
        )
        cache = Path(work_dir) / f"cache-{rank}"
        app.compile(str(cache))
        app.load(str(cache))  # the warm-up runs the CP attention and the gather too

        # Each rank must carry only its sequence shard through the blocks, with its GEMMs
        # reducing in FP32 (the rank's shorter GEMMs then keep one GPU's kernels).
        block_tokens, reduced_precision = [], []

        def _record(_module, args):
            block_tokens.append(int(args[0].shape[1]))
            reduced_precision.append(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            )

        app.module.blocks[0].register_forward_pre_hook(_record)
        inputs = torch.load(Path(work_dir) / "inputs.pt")
        with torch.no_grad():
            out = app(*inputs)

        # The fused eager blocks' attention on this rank's shard, against SDPA over the whole
        # sequence: the CUDA path a bf16 expert takes on a GPU, with the same exchange.
        g = torch.Generator().manual_seed(3)
        q, k, v = (torch.randn(1, 2, 8, 8, generator=g) for _ in range(3))
        attn = SimpleNamespace(
            head_dim=8,
            context_parallel_enabled=True,
            is_cross_attention=False,
            cp_mode=cp_mode,
            cp_group=pm.get_cp_group(),
        )
        shard = lambda t: t.chunk(CP_WORLD, dim=2)[rank]  # noqa: E731
        fused = _attend(attn, *(shard(t) for t in (q, k, v)))
        fused_expected = shard(F.scaled_dot_product_attention(q, k, v, scale=8**-0.5))
        torch.save(
            {
                "out": out,
                "block_tokens": block_tokens,
                "reduced_precision": reduced_precision,
                "attention_module": modeling_wan.ulysses_attention.__module__,
                "fused_error": float((fused - fused_expected).abs().max()),
            },
            Path(work_dir) / f"rank-{rank}.pt",
        )
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("cp_mode", CP_MODES)
def test_context_parallel_forward_matches_one_process(tmp_path, monkeypatch, cp_mode):
    """Two ranks, one sequence shard each, gathered back to the whole prediction.

    Each rank runs the blocks on half of the patch tokens, attends the whole sequence through
    its cp_mode's exchange, and the all-gather hands both ranks the full output, equal to one
    process running the whole sequence (FP32).
    """
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    transformer = tmp_path / "transformer"
    _reference(transformer)

    one_cfg = WanDiTConfig.from_pretrained(transformer, **CP_GEOMETRY, torch_dtype=torch.float32)
    one = CudaWanTransformerApplication(model_path=str(transformer), config=one_cfg, device="cpu")
    one.compile(str(tmp_path / "one-cache"))
    one.load(str(tmp_path / "one-cache"))
    inputs = _inputs(one_cfg)
    with torch.no_grad():
        expected = one(*inputs)
    assert expected.shape == (1, 4, 2, 4, 4)
    torch.save(inputs, tmp_path / "inputs.pt")

    monkeypatch.setenv("DIFFLET_BACKEND", "cuda")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(
        _cp_worker,
        args=(str(transformer), str(tmp_path), cp_mode),
        nprocs=CP_WORLD,
        join=True,
    )
    assert not dist.is_initialized()

    for rank in range(CP_WORLD):
        result = torch.load(tmp_path / f"rank-{rank}.pt")
        assert result["attention_module"] == "difflet.backends.cuda.ops_impl.attention"
        assert result["block_tokens"] == [4], result["block_tokens"]
        assert result["reduced_precision"] == [False]
        torch.testing.assert_close(result["out"], expected, rtol=1e-5, atol=1e-5)
        assert result["fused_error"] < 1e-5


# --- --torch-compile for the Wan experts ------------------------------------------------------


def test_torch_compile_wraps_each_wan_block(tmp_path):
    from torch._dynamo.eval_frame import OptimizedModule

    transformer = tmp_path / "transformer"
    _reference(transformer)
    app = CudaWanTransformerApplication(
        model_path=str(transformer), config=_config(transformer), device="cpu", torch_compile=True
    )
    app.compile(str(tmp_path / "cache"))
    app.load(str(tmp_path / "cache"), skip_warmup=True)
    assert len(app.module.blocks) == TINY["num_layers"]
    assert all(isinstance(b, OptimizedModule) for b in app.module.blocks)


def test_a_cpu_load_keeps_the_modeling_blocks(tmp_path):
    # The fused eager blocks (fused_block.py) are Triton kernels: CUDA devices only.
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, torch_dtype=torch.float32)
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    app.compile(str(tmp_path / "cache"))
    app.load(str(tmp_path / "cache"), skip_warmup=True)
    assert all("forward" not in vars(block) for block in app.module.blocks)


@pytest.mark.parametrize(
    "dtype,torch_compile,world_size,fused,cached",
    [
        (torch.bfloat16, False, 1, 1, 1),
        (torch.float32, False, 1, 0, 1),
        (torch.bfloat16, True, 1, 1, 1),
        (torch.bfloat16, False, 2, 1, 0),
        (torch.bfloat16, True, 2, 0, 0),
    ],
    ids=["bf16-eager", "fp32-eager", "bf16-compiled", "bf16-eager-2gpu", "bf16-compiled-2gpu"],
)
def test_a_bf16_cuda_expert_takes_the_fused_blocks_unless_compiled_on_a_parallel_mesh(
    tmp_path, monkeypatch, dtype, torch_compile, world_size, fused, cached
):
    # The kernels round to bf16. Under compile one GPU keeps them, as custom ops in its compiled
    # blocks; a parallel mesh leaves the chains to inductor. One GPU takes the cached forward in
    # every mode and dtype. Constructing the expert on "cuda" touches no device.
    import types

    from difflet.backends.cuda.wan import cached_forward, fused_block

    calls, installed = [], []
    monkeypatch.setattr(fused_block, "fuse_blocks", lambda module: calls.append(module) or 0)
    monkeypatch.setattr(
        cached_forward, "install_cached_forward", lambda module: installed.append(module) or 0
    )
    transformer = tmp_path / "transformer"
    _reference(transformer)
    app = CudaWanTransformerApplication(
        model_path=str(transformer),
        config=_config(transformer, torch_dtype=dtype),
        device="cuda",
        torch_compile=torch_compile,
    )
    app._init_runtime()
    if world_size > 1:
        monkeypatch.setattr(
            app, "_mesh", lambda: types.SimpleNamespace(world_size=world_size, tp=1)
        )
    app.apply_load_time_swaps(object())
    assert len(calls) == fused
    assert len(installed) == cached


def _block_module(tmp_path, num_layers=1):
    transformer = tmp_path / "transformer"
    torch.manual_seed(0)
    WanTransformer3DModel(**{**TINY, "num_layers": num_layers}).save_pretrained(str(transformer))
    app = CudaWanTransformerApplication(
        model_path=str(transformer), config=_config(transformer), device="cpu"
    )
    return app.build_module()


@pytest.mark.parametrize(
    "change",
    [
        # A block sharded outside a model has no rank to slice its q/k norm weights by.
        lambda b: setattr(b.attn1, "tp_degree", 2),
        lambda b: setattr(b.attn1, "rope_layout", "half_split"),
        lambda b: b.attn1.register_buffer("constmax_sigma", torch.ones(128, 1), persistent=False),
        lambda b: setattr(b, "norm2", torch.nn.Identity()),
        lambda b: setattr(b, "norm2", torch.nn.LayerNorm(16, elementwise_affine=False)),
    ],
    ids=["tp-without-rank", "half-split-rope", "constmax", "no-norm2", "plain-norm2"],
)
def test_the_fused_forward_fits_only_the_layout_it_computes(tmp_path, change):
    from difflet.backends.cuda.wan.fused_block import _fits

    block = _block_module(tmp_path).blocks[0]
    assert _fits(block)
    change(block)
    assert not _fits(block)


def test_the_fused_forward_fits_sequence_parallel(tmp_path):
    """SP flags every attention and the FFN; the fused forward runs their gathers and
    reduce-scatters (test_cuda_wan_tp.py runs it at tp=2)."""
    from difflet.backends.cuda.wan.fused_block import _fits

    block = _block_module(tmp_path).blocks[0]
    for module in (block.attn1, block.attn2, block.ffn):
        module.sp_enabled = True
    assert _fits(block)


@pytest.mark.parametrize("cp_mode", CP_MODES)
def test_the_fused_forward_fits_context_parallel_in_every_cp_mode(tmp_path, cp_mode):
    from difflet.backends.cuda.wan.fused_block import _fits

    block = _block_module(tmp_path).blocks[0]
    for attn in (block.attn1, block.attn2):  # the modeling flags both; only attn1 shards
        attn.context_parallel_enabled, attn.cp_mode = True, cp_mode
    assert _fits(block)


def test_a_block_that_does_not_fit_keeps_the_modeling_forward(tmp_path, monkeypatch):
    from difflet.backends.cuda.wan import fused_block

    monkeypatch.setattr(fused_block, "HAS_TRITON", True)  # fuse_blocks only binds methods
    module = _block_module(tmp_path, num_layers=2)
    module.blocks[1].attn1.rope_layout = "half_split"
    assert fused_block.fuse_blocks(module) == 1
    assert module.blocks[0].forward.__func__ is fused_block.fused_block_forward
    assert "forward" not in vars(module.blocks[1])


def test_the_fused_forward_composes_the_modeling_block(tmp_path, monkeypatch):
    # The kernels are Triton (test_cuda_wan_fused_block.py checks them and their bf16
    # rounding on a CUDA device). With their torch formulas in their place, in fp32,
    # fused_block_forward must compute the modeling block to fp32 precision on any host, so a
    # change to WanTransformerBlock.forward or WanAttention.forward fails here.
    import torch.nn.functional as F

    from difflet.backends.cuda.wan import fused_block
    from difflet.models.wan.modeling_wan import WanRotaryPosEmbed
    from difflet.ops import apply_rotary_emb_slices, rms_norm_fp32

    def layer_norm(x, eps, *, weight=None, bias=None, shift=None, scale=None):
        y = F.layer_norm(x.float(), x.shape[-1:], weight, bias, eps)
        return (y if shift is None else y * (1 + scale) + shift).to(x.dtype)

    def gated_residual(residual, update, gate):
        return (residual.float() + update.float() * gate).to(residual.dtype)

    def rms_norm_rotary(x, weight, eps, cos, sin, head_dim):
        heads = rms_norm_fp32(x, weight, eps).unflatten(-1, (-1, head_dim))
        return apply_rotary_emb_slices(heads, cos, sin).flatten(-2)

    def residual_layer_norm(residual, update, eps, *, gate=None, **norm):
        total = residual + update if gate is None else gated_residual(residual, update, gate)
        return total, layer_norm(total, eps, **norm)

    for kernel in (layer_norm, gated_residual, residual_layer_norm, rms_norm_rotary):
        monkeypatch.setattr(fused_block, kernel.__name__, kernel)
    transformer = tmp_path / "transformer"
    _reference(transformer)
    cfg = _config(transformer, torch_dtype=torch.float32)
    app = CudaWanTransformerApplication(model_path=str(transformer), config=cfg, device="cpu")
    app.compile(str(tmp_path / "cache"))
    app.load(str(tmp_path / "cache"), skip_warmup=True)
    block = app.module.blocks[0]
    assert fused_block._fits(block)

    torch.manual_seed(2)
    head_dim = TINY["attention_head_dim"]
    dim = TINY["num_attention_heads"] * head_dim
    rotary = WanRotaryPosEmbed(head_dim, (1, 2, 2), 1024)(torch.zeros(1, 16, 3, 8, 12))
    hidden = torch.randn(2, rotary[0].shape[1], dim)
    text = torch.randn(2, 6, dim)
    temb = 0.1 * torch.randn(2, 6, dim)
    with torch.no_grad():
        want = block(hidden, text, temb, rotary)
        got = fused_block.fused_block_forward(block, hidden, text, temb, rotary)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "temb",
    [torch.zeros(2, 4, 6, 16), torch.zeros(1, 6, 16)],
    ids=["one-per-token", "one-for-the-batch"],
)
def test_a_timestep_the_kernels_cannot_index_takes_the_modeling_forward(
    tmp_path, monkeypatch, temb
):
    # The kernels read sample b's modulation at row b of a (B, 6, dim) temb; the modeling also
    # takes (B, S, 6, dim) and broadcasts (1, 6, dim) over the batch.
    from difflet.backends.cuda.wan.fused_block import fused_block_forward
    from difflet.models.wan.modeling_wan import WanTransformerBlock

    calls = []
    monkeypatch.setattr(
        WanTransformerBlock, "forward", lambda self, *args: calls.append(args) or "modeling"
    )
    block = _block_module(tmp_path).blocks[0]
    hidden = torch.zeros(2, 4, 16)
    assert fused_block_forward(block, hidden, "e", temb, "r") == "modeling"
    assert len(calls) == 1 and calls[0][2] is temb
