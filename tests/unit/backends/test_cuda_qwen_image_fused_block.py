"""Qwen-Image's fused eager Triton kernels against the modeling's ops, bit for bit.

The wiring tests run on any host: they put PyTorch ops with the modeling's rounding points in
place of the three kernels and check that ``fused_block_forward`` builds the block from them as
the modeling does (the same outputs, bit for bit), that a masked call takes the modeling's
forward, and which blocks ``_fits`` takes. The kernel tests need ``DIFFLET_BACKEND=cuda``,
Triton and a CUDA device (the kernels' inline PTX does not run in Triton's interpreter): each
kernel and a block at Qwen-Image's width equal the modeling's ops bit for bit, and the CUDA
component runs the fused path in bf16 on one device only, with the modeling's output.
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

BF16 = torch.bfloat16
HEAD_DIM = 128

on_cuda = pytest.mark.skipif(
    os.environ.get("DIFFLET_BACKEND") != "cuda"
    or importlib.util.find_spec("triton") is None
    or not torch.cuda.is_available(),
    reason="needs DIFFLET_BACKEND=cuda, Triton and a CUDA device",
)


@pytest.fixture
def fused():
    from difflet.backends.cuda.qwen_image import fused_block

    torch.manual_seed(0)
    return fused_block


def _rms_norm(x, weight, eps):
    from diffusers.models.normalization import RMSNorm

    norm = RMSNorm(x.shape[-1], eps=eps).to(x.device, x.dtype)
    norm.weight.data = weight
    return norm(x)


def _joint_reference(txt_qkv, img_qkv, norms, txt_rope, img_rope, eps, heads):
    """The modeling's chain: Diffusers' RMSNorm, the real rotary, ``[text ‖ image]``."""
    from difflet.models.qwen_image.modeling_qwen_image import _apply_qwen_rope_real

    out = []
    for which in range(3):
        parts = []
        for stream, (qkv, rope) in enumerate(((txt_qkv, txt_rope), (img_qkv, img_rope))):
            x = qkv[which].unflatten(-1, (heads, -1))
            if which < 2:
                x = _apply_qwen_rope_real(_rms_norm(x, norms[2 * stream + which], eps), rope)
            parts.append(x)
        out.append(torch.cat(parts, dim=1))
    return tuple(out)


def _modulate_reference(x, shift, scale):  # Diffusers' QwenImageTransformerBlock._modulate
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _gated_reference(residual, update, gate):
    return residual + gate.unsqueeze(1) * update


def _rope(tokens, device):
    angles = torch.rand(tokens, HEAD_DIM // 2, device=device) * 50
    return torch.cos(angles).repeat_interleave(2, -1), torch.sin(angles).repeat_interleave(2, -1)


def _block(dim, heads, device):
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock

    from difflet.models.qwen_image.modeling_qwen_image import _QwenImageTrainiumAttnProcessor

    block = QwenImageTransformerBlock(dim, heads, HEAD_DIM).to(device, BF16).eval()
    for p in block.parameters():
        p.data = (torch.randn_like(p, dtype=torch.float32) * (0.05 if p.ndim > 1 else 0.1)).to(BF16)
    block.attn.processor = _QwenImageTrainiumAttnProcessor()
    return block.requires_grad_(False)


def _block_inputs(dim, batch, image, text, device):
    rope = (_rope(image, device), _rope(text, device))  # (image, text), as the DiT passes it
    return (
        torch.randn(batch, image, dim, device=device, dtype=BF16),
        torch.randn(batch, text, dim, device=device, dtype=BF16),
        torch.randn(batch, dim, device=device, dtype=BF16),
        rope,
    )


def _run(block, hidden, text, temb, rope, forward=None, **kwargs):
    with torch.no_grad():
        if forward is None:
            return block(
                hidden_states=hidden, encoder_hidden_states=text, encoder_hidden_states_mask=None,
                temb=temb, image_rotary_emb=rope, joint_attention_kwargs=kwargs,
            )  # fmt: skip
        return forward(block, hidden, text, None, temb, rope, kwargs)


@pytest.mark.parametrize("batch", [1, 2])
def test_the_fused_forward_builds_the_block_like_the_modeling(fused, monkeypatch, batch):
    monkeypatch.setattr(fused, "joint_qk_norm_rope", _joint_reference)
    monkeypatch.setattr(fused, "modulate", _modulate_reference)
    monkeypatch.setattr(fused, "gated_residual", _gated_reference)
    block = _block(256, 2, "cpu")
    inputs = _block_inputs(256, batch, 24, 7, "cpu")
    want = _run(block, *inputs)
    got = _run(block, *inputs, forward=fused.fused_block_forward)
    assert want[1].abs().max() > 0.1
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def test_a_masked_call_takes_the_modeling_forward(fused, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the fused kernels ran on a masked call")

    monkeypatch.setattr(fused, "joint_qk_norm_rope", refuse)
    block = _block(256, 2, "cpu")
    hidden, text, temb, rope = _block_inputs(256, 1, 24, 7, "cpu")
    mask = torch.ones(1, 1, 1, 31, dtype=torch.bool)
    mask[..., 5:7] = False  # two padded text rows
    want = _run(block, hidden, text, temb, rope, attention_mask=mask)
    got = _run(
        block, hidden, text, temb, rope, forward=fused.fused_block_forward, attention_mask=mask
    )
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def test_fits_takes_one_device_blocks_of_whole_128_wide_heads(fused):
    from difflet.models.qwen_image.modeling_qwen_image import _QwenImageTrainiumAttnProcessor

    assert fused._fits(_block(256, 2, "cpu"))
    cp = _block(256, 2, "cpu")
    cp.attn.processor = _QwenImageTrainiumAttnProcessor(context_parallel_enabled=True)
    constmax = _block(256, 2, "cpu")
    constmax.attn.constmax_sigma = 1.0
    zeroed = _block(256, 2, "cpu")
    del zeroed.attn  # the zero-attention diagnostic's stand-in has no processor
    zeroed.attn = torch.nn.Identity()
    assert not any(fused._fits(b) for b in (cp, constmax, zeroed))


def test_pack_qkv_leaves_the_image_projections_as_views_of_one_weight(fused):
    block = _block(256, 2, "cpu")
    attn = block.attn
    image = (attn.to_q, attn.to_k, attn.to_v)
    text = (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
    before = [(p.weight.clone(), p.bias.clone()) for p in image + text]
    text_weights = [p.weight for p in text]
    inputs = _block_inputs(256, 1, 24, 7, "cpu")
    want = _run(block, *inputs)
    assert fused.pack_qkv(attn)
    weight, bias = attn._difflet_packed_qkv
    assert weight.shape == (3 * 256, 256) and bias.shape == (3 * 256,)
    for i, proj in enumerate(image):
        assert proj.weight.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        assert torch.equal(proj.weight, weight[i * 256 : (i + 1) * 256])
        assert torch.equal(proj.bias, bias[i * 256 : (i + 1) * 256])
    assert all(p.weight is w for p, w in zip(text, text_weights))  # the text stream is not packed
    after = [(p.weight, p.bias) for p in image + text]
    assert all(torch.equal(a, b) for pair in zip(before, after) for a, b in zip(*pair))
    # The modeling's forward (a masked call takes it) reads the same weights through the views.
    assert all(torch.equal(g, w) for g, w in zip(_run(block, *inputs), want))
    no_bias = _block(256, 2, "cpu")
    no_bias.attn.to_k.bias = None
    assert not fused.pack_qkv(no_bias.attn)
    assert not hasattr(no_bias.attn, "_difflet_packed_qkv")


def test_the_modulation_cache_reuses_a_timestep_and_drops_the_oldest(fused):
    block = _block(256, 2, "cpu")
    cache = fused.ModulationCache(max_steps=2)
    cache.install(block.img_mod, (0, "img"))
    temb = torch.randn(1, 256, dtype=BF16)
    want = torch.nn.Sequential.forward(block.img_mod, temb)
    first = block.img_mod(temb)
    assert torch.equal(first, want)
    assert block.img_mod(temb) is not first  # no key: nothing kept

    def keyed(t):
        with cache.step(torch.tensor([t]), BF16):
            return block.img_mod(temb)

    a = keyed(0.5)
    assert torch.equal(a, want) and keyed(0.5) is a
    assert keyed(0.5001) is a  # the same bf16 timestep
    b = keyed(0.25)
    assert b is not a
    keyed(0.125)  # a third timestep: 0.5, the least recently used, goes
    assert keyed(0.25) is b
    assert keyed(0.5) is not a
    assert cache.key is None


def test_the_modulation_cache_needs_a_timestep_only_embedding(fused):
    from diffusers import QwenImageTransformer2DModel

    def dit(**kw):
        return QwenImageTransformer2DModel(
            patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=32,
            num_attention_heads=2, joint_attention_dim=24, axes_dims_rope=(8, 12, 12), **kw,
        )  # fmt: skip

    plain = dit()
    cache = fused.install_modulation_cache(plain)
    assert cache is plain._difflet_modulation
    assert all("forward" in vars(b.img_mod) and "forward" in vars(b.txt_mod)
               for b in plain.transformer_blocks)  # fmt: skip
    assert fused.install_modulation_cache(dit(), max_steps=0) is None
    guided = dit(guidance_embeds=True)
    assert fused.install_modulation_cache(guided) is None
    assert not hasattr(guided, "_difflet_modulation")


@on_cuda
@pytest.mark.parametrize(("batch", "text"), [(1, 1), (1, 15), (2, 77)])
def test_the_kernels_equal_the_modeling_ops(fused, batch, text):
    dim, heads, image = 3072, 24, 512
    txt = [torch.randn(batch, text, dim, device="cuda", dtype=BF16) for _ in range(3)]
    img = [torch.randn(batch, image, dim, device="cuda", dtype=BF16) for _ in range(3)]
    norms = [(1 + 0.1 * torch.randn(HEAD_DIM, device="cuda")).to(BF16) for _ in range(4)]
    args = (txt, img, norms, _rope(text, "cuda"), _rope(image, "cuda"), 1e-6, heads)
    got, want = fused.joint_qk_norm_rope(*args), _joint_reference(*args)
    assert all(g.is_contiguous() and torch.equal(g, w) for g, w in zip(got, want))

    x = torch.randn(batch, image, dim, device="cuda", dtype=BF16)
    shift, scale, gate = torch.randn(batch, 6 * dim, device="cuda", dtype=BF16)[:, : 3 * dim].chunk(
        3, -1
    )
    assert torch.equal(fused.modulate(x, shift, scale), _modulate_reference(x, shift, scale))
    update = torch.randn_like(x)
    assert torch.equal(fused.gated_residual(x, update, gate), _gated_reference(x, update, gate))


@on_cuda
def test_a_compiled_fused_block_calls_the_kernels_in_one_graph(fused, monkeypatch):
    import types

    from difflet.backends.cuda.qwen_image import linear as qlinear

    block = _block(3072, 24, "cuda")
    inputs = _block_inputs(3072, 1, 1024, 15, "cuda")
    assert fused.pack_qkv(block.attn)
    block._difflet_gemms = qlinear.configs_for(torch.device("cuda"))
    block.forward = types.MethodType(fused.fused_block_forward, block)
    want = _run(block, *inputs)
    calls = []
    for name in ("modulate", "joint_qk_norm_rope"):
        real = getattr(fused, name)
        monkeypatch.setattr(fused, name, lambda *a, r=real, n=name: calls.append(n) or r(*a))
    real_linear = qlinear.linear
    monkeypatch.setattr(
        qlinear, "linear", lambda *a, **k: calls.append("linear") or real_linear(*a, **k)
    )
    torch._dynamo.reset()
    # fullgraph: the fused forward traces whole, its kernels as the custom ops.
    got = _run(torch.compile(block, dynamic=True, fullgraph=True), *inputs)
    assert calls.count("modulate") == 4 and calls.count("joint_qk_norm_rope") == 1
    # The image q/k/v and MLP GEMMs, on the device their configs were measured on.
    assert calls.count("linear") == (3 if block._difflet_gemms else 0)
    # Inductor compiles the LayerNorms between the kernels in its own order: close, not equal.
    for g, w in zip(got, want):
        assert (g.float() - w.float()).norm() <= 1e-2 * w.float().norm()


@on_cuda
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("gemms", [False, True])
def test_a_block_at_qwen_image_width_equals_the_modeling(fused, batch, gemms):
    from difflet.backends.cuda.qwen_image import linear as qlinear

    block = _block(3072, 24, "cuda")
    inputs = _block_inputs(3072, batch, 1024, 15, "cuda")
    want = _run(block, *inputs)
    if gemms:  # packed image q/k/v, and the Triton GEMMs where the device has configs
        assert fused.pack_qkv(block.attn)
        block._difflet_gemms = qlinear.configs_for(torch.device("cuda"))
    got = _run(block, *inputs, forward=fused.fused_block_forward)
    assert all(torch.equal(g, w) for g, w in zip(got, want))


@on_cuda
def test_the_cuda_dit_runs_the_fused_blocks_on_one_device_only(fused, tmp_path, monkeypatch):
    from diffusers import QwenImageTransformer2DModel

    from difflet.backends.cuda.ops_impl import parallel_mesh as pm
    from difflet.backends.cuda.qwen_image.transformer import CudaQwenImageTransformerApplication
    from difflet.models.qwen_image.dit_config import QwenImageDiTConfig
    from difflet.pipeline.parallel_mesh import MeshSpec

    QwenImageTransformer2DModel(
        patch_size=2, in_channels=16, out_channels=4, num_layers=2, attention_head_dim=HEAD_DIM,
        num_attention_heads=2, joint_attention_dim=24, guidance_embeds=False,
        axes_dims_rope=(16, 56, 56),
    ).save_pretrained(str(tmp_path / "transformer"))  # fmt: skip
    config = QwenImageDiTConfig.from_pretrained(
        tmp_path / "transformer", height=64, width=64, text_seq_len=8, torch_dtype=BF16
    )
    app = CudaQwenImageTransformerApplication(
        model_path=str(tmp_path / "transformer"), config=config, device="cuda"
    )
    try:
        app.compile(str(tmp_path / "cache"))
        app.load(str(tmp_path / "cache"))
        blocks = app.module.transformer.transformer_blocks
        assert [getattr(b.forward, "__func__", None) for b in blocks] == [
            fused.fused_block_forward
        ] * 2

        calls = []
        real = fused.joint_qk_norm_rope
        monkeypatch.setattr(fused, "joint_qk_norm_rope", lambda *a: calls.append(1) or real(*a))
        gen = torch.Generator().manual_seed(1)
        mask = torch.zeros(1, 8, dtype=torch.bool)
        mask[:, :5] = True  # a right-padded prompt: the trim leaves no mask, the fused path runs
        inputs = (
            torch.randn(1, 16, 16, generator=gen).to("cuda", BF16),
            torch.tensor([0.5], device="cuda"),
            torch.randn(1, 8, 24, generator=gen).to("cuda", BF16),
            mask.to("cuda"),
            None,
        )
        with torch.no_grad():
            got = app(*inputs)
            assert len(calls) == len(blocks)
            assert all(hasattr(b.attn, "_difflet_packed_qkv") for b in blocks)
            cache = app.module.transformer._difflet_modulation
            assert len(cache._steps) == 1 and cache.key is None
            mods = dict(next(iter(cache._steps.values())))
            assert len(mods) == 2 * len(blocks)
            assert torch.equal(app(*inputs), got)  # the second call reads the cached modulation
            again = next(iter(cache._steps.values()))
            assert len(cache._steps) == 1 and all(again[k] is v for k, v in mods.items())
            for b in blocks:
                del b.forward  # back to the modeling's forward
            want = app(*inputs)
        assert want.abs().max() > 0.1
        assert torch.equal(got, want)

        # TP and CP keep the modeling's forward.
        module = app.module
        for change in (
            dict(config=MeshSpec(tp=2)),
            dict(config=MeshSpec(cp=2)),
        ):  # fmt: skip
            saved = {k: getattr(app, k) for k in change}
            for k, v in change.items():
                setattr(app, k, v)
            app.apply_load_time_swaps(module)
            for k, v in saved.items():
                setattr(app, k, v)
            assert all("forward" not in vars(b) for b in blocks)
    finally:
        pm.destroy_parallel_mesh()
