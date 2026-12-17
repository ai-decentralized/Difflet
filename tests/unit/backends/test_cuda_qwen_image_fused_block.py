"""Qwen-Image's fused eager Triton kernels against the modeling's ops, bit for bit.

The wiring tests run on any host: they put PyTorch ops with the modeling's rounding points in
place of the three kernels and check that ``fused_block_forward`` builds the block from them as
the modeling does (the same outputs, bit for bit), that a masked call takes the modeling's
forward, and which blocks ``_fits`` takes. The kernel tests need ``DIFFLET_BACKEND=cuda``,
Triton and a CUDA device (the kernels' inline PTX does not run in Triton's interpreter): each
kernel and a block at Qwen-Image's width equal the modeling's ops bit for bit, and the CUDA
component runs the fused path in eager bf16 only, with the modeling's output.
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
@pytest.mark.parametrize("batch", [1, 2])
def test_a_block_at_qwen_image_width_equals_the_modeling(fused, batch):
    block = _block(3072, 24, "cuda")
    inputs = _block_inputs(3072, batch, 1024, 15, "cuda")
    want = _run(block, *inputs)
    got = _run(block, *inputs, forward=fused.fused_block_forward)
    assert all(torch.equal(g, w) for g, w in zip(got, want))


@on_cuda
def test_the_cuda_dit_runs_the_fused_blocks_in_eager_bf16_only(fused, tmp_path, monkeypatch):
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
            for b in blocks:
                del b.forward  # back to the modeling's forward
            want = app(*inputs)
        assert want.abs().max() > 0.1
        assert torch.equal(got, want)

        # Compile, TP and CP keep the modeling's forward.
        module = app.module
        for change in (
            dict(torch_compile=True),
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
