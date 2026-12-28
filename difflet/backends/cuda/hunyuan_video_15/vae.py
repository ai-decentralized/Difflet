"""Faster decode for HunyuanVideo 1.5's VAE on the CUDA backend, same arithmetic.

The decoder normalises its channel-first activations about fifty times per tile with Diffusers'
``HunyuanVideo15RMS_norm``: an FP32 copy of the input, ``F.normalize`` over the channels (a
norm reduction and a division), a copy back to BF16, a multiply by ``sqrt(C)``, a multiply by
``gamma`` and an add of a ``0.0`` bias, and in every resnet block and at the output a SiLU
after it. At 121 frames these passes over full-resolution activations take about a third of
the decode. ``fuse_decoder`` swaps each of the decoder's norms for ``ChannelRmsNorm``, one
Triton pass that rounds to BF16 where Diffusers rounds:

    n = bf16(x / max(||x||_2, 1e-12)),  n = bf16(n * sqrt(C)),  n = bf16(n * gamma)
    out = bf16(n / (1 + exp(-n)))       (with the SiLU)

with the norm summed in FP32 (another order than PyTorch's reduction, so a rare one-ulp flip
of ``n``), IEEE division and square root, and the SiLU's ``expf``. The SiLU module after such
a norm becomes an identity.

The mid block's causal attention mask is built row by row in Diffusers (one fill kernel per
token, about 80,000 launches per decode at 480x848); ``fuse_decoder`` gives that block a
vectorised build of the same mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_hunyuanvideo15 import (
    HunyuanVideo15AttnBlock,
    HunyuanVideo15ResnetBlock,
)
from torch import nn

from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _round_bf16(x):
        """FP32 to BF16 (nearest-even) and back, on the bits (a ``.to`` pair can be folded)."""
        u = x.to(tl.uint32, bitcast=True)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
        return u.to(tl.float32, bitcast=True)

    @triton.jit
    def _channel_rms_norm_kernel(
        x_ptr,
        gamma_ptr,
        out_ptr,
        channels,
        positions,
        scale,
        SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """One sample's ``[C, N]`` activations, ``BLOCK_N`` positions per program: the sum of
        squares over the channels, then the normalised, scaled (and activated) values."""
        sample = tl.program_id(1).to(tl.int64)
        pos = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        pos_ok = pos < positions
        base = sample * channels * positions
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for c0 in range(0, channels, BLOCK_C):
            ch = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            mask = (ch < channels)[:, None] & pos_ok[None, :]
            offs = base + ch[:, None] * positions + pos[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=0)
        norm = tl.maximum(tl.sqrt_rn(acc), 1e-12)
        for c0 in range(0, channels, BLOCK_C):
            ch = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            ch_ok = ch < channels
            mask = ch_ok[:, None] & pos_ok[None, :]
            offs = base + ch[:, None] * positions + pos[None, :]
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            gamma = tl.load(gamma_ptr + ch, mask=ch_ok, other=0.0).to(tl.float32)
            n = _round_bf16(tl.div_rn(x, norm[None, :]))
            n = _round_bf16(n * scale)
            n = n * gamma[:, None]
            if SILU:
                n = tl.div_rn(_round_bf16(n), 1.0 + libdevice.exp(-_round_bf16(n)))
            tl.store(out_ptr + offs, n.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


@torch.library.custom_op("difflet_hv15::channel_rms_norm", mutates_args=())
def channel_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, scale: float, silu: bool
) -> torch.Tensor:
    """Diffusers' ``HunyuanVideo15RMS_norm`` (channel first, no bias) on ``x`` ``[B, C, ...]``,
    followed by SiLU when ``silu``."""
    if not (
        HAS_TRITON
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and gamma.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.dim() >= 3
    ):
        y = F.normalize(x.float(), dim=1).to(x.dtype) * scale * gamma.view(-1, *[1] * (x.dim() - 2))
        return F.silu(y) if silu else y
    batch, channels = x.shape[:2]
    positions = x[0, 0].numel()
    out = torch.empty_like(x)
    if x.numel():
        block_n = 128
        with torch.cuda.device(x.device):
            _channel_rms_norm_kernel[(triton.cdiv(positions, block_n), batch)](
                x, gamma.reshape(-1).contiguous(), out, channels, positions, float(scale),
                SILU=silu, BLOCK_C=16, BLOCK_N=block_n, num_warps=4,
            )  # fmt: skip
    return out


@channel_rms_norm.register_fake
def _(x, gamma, scale, silu):
    return torch.empty_like(x)


class ChannelRmsNorm(nn.Module):
    """A ``HunyuanVideo15RMS_norm`` (channel first, no bias) with an optional SiLU after it,
    sharing the original's ``gamma``."""

    def __init__(self, norm: nn.Module, silu: bool):
        super().__init__()
        self.gamma = norm.gamma
        self.scale = float(norm.scale)
        self.silu = silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return channel_rms_norm(x, self.gamma, self.scale, self.silu)


def causal_attention_mask(n_frame: int, n_hw: int, dtype, device, batch_size: int | None = None):
    """``HunyuanVideo15AttnBlock.prepare_causal_attention_mask`` built in one pass: token ``i``
    sees every token of its own and earlier frames."""
    seq_len = n_frame * n_hw
    index = torch.arange(seq_len, device=device)
    visible = index[None, :] < (index[:, None] // n_hw + 1) * n_hw
    mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    mask.masked_fill_(~visible, float("-inf"))
    if batch_size is not None:
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
    return mask


def fuse_decoder(vae: nn.Module) -> int:
    """Swap the decoder's channel RMS norms (with the SiLU after them) for ``ChannelRmsNorm``
    and give its attention blocks the vectorised causal mask; return how many norms it swapped.
    Diffusers builds every one of these norms channel-first with a ``0.0`` bias, and puts a SiLU
    after each resnet block's norms and after ``norm_out``."""
    decoder = vae.decoder
    swapped = 0
    for module in list(decoder.modules()):
        if isinstance(module, HunyuanVideo15ResnetBlock):
            module.norm1 = ChannelRmsNorm(module.norm1, silu=True)
            module.norm2 = ChannelRmsNorm(module.norm2, silu=True)
            module.nonlinearity = nn.Identity()
            swapped += 2
        elif isinstance(module, HunyuanVideo15AttnBlock):
            module.norm = ChannelRmsNorm(module.norm, silu=False)
            module.prepare_causal_attention_mask = causal_attention_mask
            swapped += 1
    decoder.norm_out = ChannelRmsNorm(decoder.norm_out, silu=True)
    decoder.conv_act = nn.Identity()
    return swapped + 1
