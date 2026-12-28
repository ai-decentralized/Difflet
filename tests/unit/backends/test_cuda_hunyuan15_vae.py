"""HunyuanVideo 1.5's decoder with fused channel RMS norms (``vae.py``) against Diffusers'."""

import pytest
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLHunyuanVideo15
from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import (
    HunyuanVideo15AttnBlock,
    HunyuanVideo15ResnetBlock,
)

from difflet.backends.cuda.hunyuan_video_15 import vae as fused_vae

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _tiny_vae(seed=0):
    torch.manual_seed(seed)
    model = AutoencoderKLHunyuanVideo15(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(16, 32, 32, 32, 32),
        layers_per_block=1,
    ).eval()
    with torch.no_grad():  # gammas away from 1, so a skipped scale or gamma shows
        for name, p in model.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1 + 0.5 * torch.randn_like(p))
    return model


@pytest.mark.parametrize("batch_size", [None, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_causal_mask_is_diffusers_mask(batch_size, dtype):
    expected = HunyuanVideo15AttnBlock.prepare_causal_attention_mask(3, 4, dtype, "cpu", batch_size)
    actual = fused_vae.causal_attention_mask(3, 4, dtype, "cpu", batch_size)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_fused_decoder_decodes_as_diffusers():
    reference, candidate = _tiny_vae(), _tiny_vae()
    modules = list(candidate.decoder.modules())
    resnets = sum(isinstance(m, HunyuanVideo15ResnetBlock) for m in modules)
    attentions = sum(isinstance(m, HunyuanVideo15AttnBlock) for m in modules)
    # Two norms per resnet block, one per attention block, and norm_out.
    assert fused_vae.fuse_decoder(candidate) == 2 * resnets + attentions + 1
    assert not any(isinstance(m, torch.nn.SiLU) for m in candidate.decoder.modules())
    z = torch.randn(1, 4, 3, 4, 6)
    with torch.no_grad():
        expected = reference.decode(z, return_dict=False)[0]
        actual = candidate.decode(z, return_dict=False)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_channel_rms_norm_op_schema():
    x = torch.randn(2, 8, 3, 4, 5)
    gamma = torch.rand(8, 1, 1, 1) + 0.5
    for silu in (False, True):
        torch.library.opcheck(fused_vae.channel_rms_norm, (x, gamma, 8**0.5, silu))


# ------------------------------------------------------------------------------- CUDA


def _diffusers_chain(x, gamma, silu):
    y = F.normalize(x.float(), dim=1).to(x.dtype) * x.shape[1] ** 0.5 * gamma + 0.0
    return F.silu(y) if silu else y


@cuda
@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("channels", [128, 1024, 48])
def test_cuda_channel_rms_norm_rounds_where_diffusers_rounds(silu, channels):
    g = torch.Generator(device="cuda").manual_seed(channels)
    x = (torch.randn(1, channels, 5, 33, 17, device="cuda", generator=g) * 3).bfloat16()
    gamma = (1 + 0.5 * torch.randn(channels, 1, 1, 1, device="cuda", generator=g)).bfloat16()
    actual = fused_vae.channel_rms_norm(x, gamma, channels**0.5, silu)
    expected = _diffusers_chain(x, gamma, silu)
    # Only the norm is summed in another order: a rare one-ulp flip of the normalised value,
    # carried by the scale, gamma and SiLU (each at most doubling an ulp of its input).
    diff = (actual.float() - expected.float()).abs()
    assert (diff > 0).float().mean() < 1e-3
    bound = (x.float() / x.float().norm(dim=1, keepdim=True)).abs() * channels**0.5
    assert (diff <= bound * gamma.float().abs() * 2**-6 + expected.float().abs() * 2**-7).all()


@cuda
def test_cuda_causal_mask_is_diffusers_mask():
    args = (5, 12, torch.bfloat16, "cuda", 1)
    expected = HunyuanVideo15AttnBlock.prepare_causal_attention_mask(*args)
    assert torch.equal(fused_vae.causal_attention_mask(*args), expected)
