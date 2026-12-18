"""Flux's fused eager Triton kernels against the modeling's ops, bit for bit.

The wiring tests run on any host: they put the modeling's own ops in place of the three kernels
and check that ``fused_double_forward`` and ``fused_single_forward`` build each block from them
as the modeling does (the same outputs, bit for bit), that a call with context parallelism's
split rotary tables takes the modeling's forward, and which blocks ``_fits`` takes. The kernel
tests need ``DIFFLET_BACKEND=cuda``, Triton and a CUDA device (the kernels' inline PTX does not
run in Triton's interpreter): each kernel and both blocks at Flux's width equal the modeling's
ops bit for bit, and the CUDA component runs the fused path in eager bf16 on one device only,
with the modeling's output.
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

# With no backend set, bind difflet.ops to the CPU ops for the modules imported below (a
# Trainium host would bind the Neuron ops).
_PINNED = "DIFFLET_BACKEND" not in os.environ
os.environ.setdefault("DIFFLET_BACKEND", "cpu")

from difflet.backends.cuda.flux import fused_block as fused  # noqa: E402
from difflet.backends.cuda.ops_impl.linear import RowParallelLinear as CudaRowLinear  # noqa: E402
from difflet.backends.cuda.ops_impl.norm import RMSNorm as CudaRMSNorm  # noqa: E402
from difflet.models.flux import modeling_flux  # noqa: E402

if _PINNED:
    del os.environ["DIFFLET_BACKEND"]

BF16 = torch.bfloat16
HEAD_DIM = 128

on_cuda = pytest.mark.skipif(
    os.environ.get("DIFFLET_BACKEND") != "cuda"
    or importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available(),
    reason="needs DIFFLET_BACKEND=cuda, Triton and a CUDA device",
)


def _qk_reference(streams, rope, heads):
    """The modeling's chain: each stream's q/k norms on head-major views, ``[text ‖ image]``,
    the rotary over the joint sequence; returned token-major, as the kernel returns them."""
    qs, ks, vs = [], [], []
    for q, k, v, norm_q, norm_k in streams:
        batch, tokens, _ = q.shape

        def head_major(t):
            return t.view(batch, tokens, heads, HEAD_DIM).transpose(1, 2)

        qs.append(norm_q(head_major(q)))
        ks.append(norm_k(head_major(k)))
        if v is not None:
            vs.append(head_major(v))
    q = modeling_flux.apply_rotary_emb(torch.cat(qs, dim=2), rope)
    k = modeling_flux.apply_rotary_emb(torch.cat(ks, dim=2), rope)
    v = torch.cat(vs, dim=2).transpose(1, 2) if len(vs) == len(streams) else None
    return q.transpose(1, 2), k.transpose(1, 2), v


def _modulate_reference(x, shift, scale):  # NeuronAdaLayerNormZero's modulation
    return x * (1 + scale[:, None]) + shift[:, None]


def _residual_reference(residual, update, bias, gate, mlp=None):
    if mlp is not None:  # the single block's split proj_out
        update = update + mlp
    return residual + gate.unsqueeze(1) * (update + bias)


def _use_references(monkeypatch):
    monkeypatch.setattr(fused, "qk_norm_rope", _qk_reference)
    monkeypatch.setattr(fused, "modulate", _modulate_reference)
    monkeypatch.setattr(fused, "bias_gate_residual", _residual_reference)


def _rope(tokens, device):
    """A ``(S, 128, 2)`` bf16 (cos, sin) table with Flux's repeated pairs."""
    angles = torch.rand(tokens, HEAD_DIM // 2, device=device) * 50
    pairs = (torch.cos(angles), torch.sin(angles))
    return torch.stack([t.repeat_interleave(2, -1) for t in pairs], dim=-1).to(BF16)


@pytest.fixture(autouse=True)
def current_modeling_classes(monkeypatch):
    """Another test module reloads ``modeling_flux`` at import, which gives its classes new
    identities while ``fused_block`` keeps the ones it imported. Point ``fused_block``'s class
    checks at the module's current classes, which the blocks below are built from (call time),
    so ``_fits`` compares like with like in any test order."""
    for name in (
        "NeuronFluxAttention",
        "NeuronFluxTransformerBlock",
        "NeuronFluxSingleTransformerBlock",
    ):
        monkeypatch.setattr(fused, name, getattr(modeling_flux, name))


@pytest.fixture(autouse=True)
def one_device_mesh():
    """The CUDA layers read the tensor-parallel size from the mesh: one device."""
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.pipeline.parallel_mesh import MeshSpec

    pm.destroy_parallel_mesh()
    pm.init_parallel_mesh(MeshSpec())
    yield
    pm.destroy_parallel_mesh()


def _as_cuda(block, *, norms=True):
    """The block as the CUDA backend builds it, whichever backend the modeling is bound to:
    the CUDA row-parallel layers (a deferred bias add) and, with ``norms``, ``F.rms_norm``
    q/k norms. A no-op for the parts that already are."""
    for parent in block.modules():
        for name, child in list(parent.named_children()):
            if type(child).__name__ == "RowParallelLinear" and type(child) is not CudaRowLinear:
                layer = CudaRowLinear(
                    child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None,
                    input_is_parallel=True, skip_bias_add=child.skip_bias_add,
                    reduce_output=getattr(child, "reduce_output", True),
                )  # fmt: skip
                setattr(parent, name, layer)
            elif norms and name.startswith("norm") and type(child).__name__ == "RMSNorm":
                setattr(parent, name, CudaRMSNorm(HEAD_DIM, eps=child.eps))
    return block


def _randomize(block, device, dtype):
    block = block.to(device, dtype).eval()
    for p in block.parameters():
        p.data = (torch.randn_like(p, dtype=torch.float32) * (0.05 if p.ndim > 1 else 0.1)).to(
            p.dtype
        )
    return block.requires_grad_(False)


def _double(dim, heads, device, dtype=BF16, *, cuda_norms=True):
    block = _as_cuda(
        modeling_flux.NeuronFluxTransformerBlock(dim, heads, HEAD_DIM), norms=cuda_norms
    )
    return _randomize(block, device, dtype)


def _single(dim, heads, device, dtype=BF16, *, cuda_norms=True):
    block = _as_cuda(
        modeling_flux.NeuronFluxSingleTransformerBlock(dim, heads, HEAD_DIM), norms=cuda_norms
    )
    return _randomize(block, device, dtype)


def _inputs(dim, batch, image, text, device):
    torch.manual_seed(1)
    return dict(
        hidden=torch.randn(batch, image, dim, device=device, dtype=BF16),
        text=torch.randn(batch, text, dim, device=device, dtype=BF16),
        temb=torch.randn(batch, dim, device=device, dtype=BF16),
        rope=_rope(text + image, device),
    )


def _run_double(block, i, forward=None, **kwargs):
    with torch.no_grad():
        if forward is None:
            return block(i["hidden"], i["text"], i["temb"], image_rotary_emb=i["rope"], **kwargs)
        return forward(block, i["hidden"], i["text"], i["temb"], i["rope"], **kwargs)


def _run_single(block, i, forward=None, **kwargs):
    joint = torch.cat([i["text"], i["hidden"]], dim=1)
    with torch.no_grad():
        if forward is None:
            return block(joint, i["temb"], image_rotary_emb=i["rope"], **kwargs)
        return forward(block, joint, i["temb"], i["rope"], **kwargs)


def _equal(got, want):
    got = got if isinstance(got, tuple) else (got,)
    want = want if isinstance(want, tuple) else (want,)
    return len(got) == len(want) and all(torch.equal(g, w) for g, w in zip(got, want))


@pytest.mark.parametrize("batch", [1, 2])
def test_the_fused_forwards_build_the_blocks_like_the_modeling(monkeypatch, batch):
    _use_references(monkeypatch)
    torch.manual_seed(0)
    double, single = _double(256, 2, "cpu"), _single(256, 2, "cpu")
    inputs = _inputs(256, batch, 24, 7, "cpu")
    want = _run_double(double, inputs)
    assert want[1].abs().max() > 0.1
    assert _equal(_run_double(double, inputs, forward=fused.fused_double_forward), want)
    want = _run_single(single, inputs)
    assert want.abs().max() > 0.1
    assert _equal(_run_single(single, inputs, forward=fused.fused_single_forward), want)


def test_split_rotary_tables_take_the_modeling_forward(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the fused kernels ran on a call with split rotary tables")

    monkeypatch.setattr(fused, "qk_norm_rope", refuse)
    torch.manual_seed(0)
    double, single = _double(256, 2, "cpu"), _single(256, 2, "cpu")
    inputs = _inputs(256, 1, 24, 7, "cpu")
    split = dict(rotary_emb_text=inputs["rope"][:7], rotary_emb_image=inputs["rope"][7:])
    assert _equal(
        _run_double(double, inputs, forward=fused.fused_double_forward, **split),
        _run_double(double, inputs, **split),
    )
    assert _equal(
        _run_single(single, inputs, forward=fused.fused_single_forward, **split),
        _run_single(single, inputs, **split),
    )


def test_fits_takes_one_device_bf16_blocks_of_whole_128_wide_heads():
    from difflet.backends.cuda.flux.proj_out import fuse_proj_out

    torch.manual_seed(0)
    assert fused._fits(_double(256, 2, "cpu"))
    assert fused._fits(_single(256, 2, "cpu"))

    fp32 = _double(256, 2, "cpu", torch.float32)
    narrow = _as_cuda(modeling_flux.NeuronFluxTransformerBlock(128, 2, 64)).to(BF16)
    cp = _double(256, 2, "cpu")
    cp.attn.context_parallel_enabled = True
    sp = _double(256, 2, "cpu")
    sp.sp_enabled = True
    constmax = _single(256, 2, "cpu")
    constmax.attn.constmax_sigma = torch.ones(128, 1)
    projected = _single(256, 2, "cpu")
    assert fuse_proj_out(projected)
    rebound = _double(256, 2, "cpu")
    rebound.attn.forward = rebound.attn.forward  # an instance-level attention forward
    rejected = [fp32, narrow, cp, sp, constmax, projected, rebound, torch.nn.Linear(2, 2)]
    if os.environ.get("DIFFLET_BACKEND") != "cuda":  # another backend's RMSNorm: other numerics
        rejected.append(_double(256, 2, "cpu", cuda_norms=False))
    assert not any(fused._fits(b) for b in rejected)


# --- on a CUDA device ------------------------------------------------------------------------


def _streams(batch, sizes, dim, heads, with_v=True):
    norms = []
    for _ in range(2 * len(sizes)):
        norm = CudaRMSNorm(HEAD_DIM, eps=1e-6).to("cuda", BF16)
        norm.weight.data = (1 + 0.1 * torch.randn(HEAD_DIM, device="cuda")).to(BF16)
        norms.append(norm)
    out = []
    for i, tokens in enumerate(sizes):
        qkv = [torch.randn(batch, tokens, dim, device="cuda", dtype=BF16) for _ in range(3)]
        out.append((qkv[0], qkv[1], qkv[2] if with_v else None, norms[2 * i], norms[2 * i + 1]))
    return tuple(out)


@on_cuda
@pytest.mark.parametrize(("batch", "sizes"), [(1, (512, 1024)), (2, (77, 256)), (1, (1, 64))])
def test_the_kernels_equal_the_modeling_ops(batch, sizes):
    torch.manual_seed(0)
    dim, heads = 3072, 24
    rope = _rope(sum(sizes), "cuda")
    for streams in (
        _streams(batch, sizes, dim, heads),
        _streams(batch, sizes[1:], dim, heads, False),
    ):
        rows = sum(s[0].shape[1] for s in streams)
        got = fused.qk_norm_rope(streams, rope[-rows:], heads)
        want = _qk_reference(streams, rope[-rows:], heads)
        assert got[0].is_contiguous() and _equal(tuple(t for t in got if t is not None),
                                                 tuple(t for t in want if t is not None))  # fmt: skip
        assert (got[2] is None) == (want[2] is None)

    x = torch.randn(batch, sizes[-1], dim, device="cuda", dtype=BF16)
    emb = torch.randn(batch, 6 * dim, device="cuda", dtype=BF16)
    shift, scale, gate = emb.chunk(6, dim=1)[:3]
    assert torch.equal(fused.modulate(x, shift, scale), _modulate_reference(x, shift, scale))
    update, mlp = torch.randn_like(x), torch.randn_like(x)
    bias = torch.randn(dim, device="cuda", dtype=BF16)
    assert torch.equal(
        fused.bias_gate_residual(x, update, bias, gate),
        _residual_reference(x, update, bias, gate),
    )
    assert torch.equal(
        fused.bias_gate_residual(x, update, bias, gate, mlp=mlp),
        _residual_reference(x, update, bias, gate, mlp=mlp),
    )


@on_cuda
@pytest.mark.parametrize("batch", [1, 2])
def test_blocks_at_flux_width_equal_the_modeling(batch):
    torch.manual_seed(0)
    inputs = _inputs(3072, batch, 1024, 512, "cuda")
    double = _double(3072, 24, "cuda")
    assert fused._fits(double)
    want = _run_double(double, inputs)
    assert _equal(_run_double(double, inputs, forward=fused.fused_double_forward), want)
    single = _single(3072, 24, "cuda")
    assert fused._fits(single)
    want = _run_single(single, inputs)
    assert _equal(_run_single(single, inputs, forward=fused.fused_single_forward), want)


@on_cuda
def test_the_cuda_dit_runs_the_fused_blocks_in_eager_bf16_only(tmp_path, monkeypatch):
    from diffusers import FluxPipeline, FluxTransformer2DModel
    from safetensors.torch import save_file

    from difflet.backends.cuda.flux.transformer import (
        CudaFluxTransformerApplication,
        FluxDiTAdapter,
    )
    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.models.flux.dit_config import FluxDiTConfig
    from difflet.pipeline.parallel_mesh import MeshSpec

    tiny = dict(
        patch_size=1, in_channels=4, num_layers=2, num_single_layers=2,
        attention_head_dim=HEAD_DIM, num_attention_heads=2, joint_attention_dim=16,
        pooled_projection_dim=8, guidance_embeds=True, axes_dims_rope=(16, 56, 56),
    )  # fmt: skip
    torch.manual_seed(0)
    reference = FluxTransformer2DModel(**tiny)
    (tmp_path / "transformer").mkdir()
    save_file(
        {k: (v * 4).contiguous() for k, v in reference.state_dict().items()},
        str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    config = FluxDiTConfig(**tiny, out_channels=None, height=64, width=64, torch_dtype=BF16)
    app = CudaFluxTransformerApplication(
        model_path=str(tmp_path / "transformer"), config=config, device="cuda"
    )
    pm.destroy_parallel_mesh()  # the app records its own mesh
    try:
        app.compile(str(tmp_path / "cache"))
        app.load(str(tmp_path / "cache"), skip_warmup=True)
        module = app.module
        double, single = module.transformer_blocks, module.single_transformer_blocks
        assert [b.forward.__func__ for b in double] == [fused.fused_double_forward] * 2
        assert [b.forward.__func__ for b in single] == [fused.fused_single_forward] * 2

        calls = []
        real = fused.qk_norm_rope
        monkeypatch.setattr(fused, "qk_norm_rope", lambda *a: calls.append(1) or real(*a))
        gen = torch.Generator().manual_seed(1)
        adapter = FluxDiTAdapter(app)
        inputs = dict(
            hidden_states=torch.randn(1, 16, 4, generator=gen).to("cuda", BF16),
            encoder_hidden_states=torch.randn(1, 6, 16, generator=gen).to("cuda", BF16),
            pooled_projections=torch.randn(1, 8, generator=gen).to("cuda", BF16),
            timestep=torch.tensor([0.5], device="cuda"),
            img_ids=FluxPipeline._prepare_latent_image_ids(1, 4, 4, "cuda", torch.float32),
            txt_ids=torch.zeros(6, 3, device="cuda"),
            guidance=torch.tensor([3.5], device="cuda"),
            return_dict=False,
        )
        with torch.no_grad():
            (got,) = adapter(**inputs)
            assert len(calls) == len(double) + len(single)
            for b in list(double) + list(single):
                del b.forward  # back to the modeling's forward
            (want,) = adapter(**inputs)
        assert want.abs().max() > 0.1
        assert torch.equal(got, want)

        # Compile, TP, CP and CFG parallelism keep the modeling's forward.
        for change in (
            dict(torch_compile=True),
            dict(config=MeshSpec(tp=2)),
            dict(config=MeshSpec(cp=2)),
            dict(config=MeshSpec(cfg=2)),
        ):  # fmt: skip
            saved = {k: getattr(app, k) for k in change}
            for k, v in change.items():
                setattr(app, k, v)
            app.apply_load_time_swaps(module)
            for k, v in saved.items():
                setattr(app, k, v)
            assert all("forward" not in vars(b) for b in list(double) + list(single))
    finally:
        pm.destroy_parallel_mesh()
