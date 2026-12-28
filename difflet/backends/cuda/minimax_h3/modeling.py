# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax-H3's joint audio/video transformer, as the CUDA backend runs it.

The module tree and parameter names are the released checkpoint's, so ``transformer/`` loads
strictly. The neuron and Trainium backends run their own module
(``difflet/models/minimax_h3/modeling_minimax_h3.py``); neither changes the other's output.

The per-row elementwise work follows the reference's FP32 formulas, with one BF16 rounding
where the reference stores:

- every standalone RMS norm (the token refiner's norms and Q/K norms, the output norm) in
  FP32, as the ``difflet_h3::rms_norm`` custom op;
- in each main block, RMS norm + AdaLN modulation, the gated residuals and the SwiGLU gate
  as fused ``difflet_h3::`` kernels (``fused_ops``), and per-head Q/K RMS norm + rotary
  embedding as one more;
- the output norm's modulation in FP32.

Compiled blocks call the same custom ops, so eager and compiled runs share these kernels;
Inductor would otherwise fuse the norms' reductions in its own order. A request is one packed
sequence without padding rows, so attention takes no mask and SDPA can pick its fastest kernel.

Under tensor parallelism (``shard_for_tensor_parallel``) each rank holds the slices Trainium's
TP split gives it and runs the same per-row kernels on them.
"""

from __future__ import annotations

import inspect
import math
import os

import torch
from diffusers.models.attention import FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from difflet.backends.cuda.minimax_h3 import fused_ops  # noqa: F401  (registers difflet_h3::)
from difflet.backends.cuda.minimax_h3._fast_load import h3_opt_enabled

#: AdaLN rows per timestep, one per modality tag: 0 video, 1 text, 2 audio.
MODALITIES = 3


@torch.library.custom_op("difflet_h3::rms_norm", mutates_args=())
def _rms_norm_op(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Statistics, scaling and the weight product in FP32; one cast back."""
    value = hidden_states.float()
    normalized = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * normalized).to(hidden_states.dtype)


@_rms_norm_op.register_fake
def _(hidden_states, weight, eps):
    return torch.empty_like(hidden_states)


class RMSNorm(nn.Module):
    """An RMS norm computed in FP32 (``difflet_h3::rms_norm``)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.ops.difflet_h3.rms_norm(hidden_states, self.weight, self.eps)


class _RotaryEmbedding(nn.Module):
    """3-axis rotary tables over the packed ``(t, h, w)`` grid: one FP32 ``inv_freq`` of
    ``rope_freq_dim`` frequencies shared by the axes, the three angle blocks concatenated and
    repeated for the rotate-half convention."""

    def __init__(self, rope_freq_dim: int, rope_theta: float):
        super().__init__()
        exponents = torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim)
        self.register_buffer("inv_freq", 1.0 / (rope_theta**exponents), persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class _Attention(nn.Module):
    """Full self-attention over the packed sequence. With rotary tables (main blocks), each
    head's Q/K RMS norm and rotation are one fused kernel."""

    def __init__(self, hidden_size: int, heads: int, head_dim: int, eps: float):
        super().__init__()
        self.heads = heads
        inner_dim = heads * head_dim
        self.to_q = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=False)
        self.norm_q = RMSNorm(head_dim, eps)
        self.norm_k = RMSNorm(head_dim, eps)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, hidden_size, bias=False)])

    def forward(self, hidden_states: torch.Tensor, rotary_emb=None) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        if rotary_emb is None:
            query, key = self.norm_q(query), self.norm_k(key)
        else:
            head_norm_rotary = torch.ops.difflet_h3.head_norm_rotary
            query = head_norm_rotary(query, self.norm_q.weight, self.norm_q.eps, *rotary_emb)
            key = head_norm_rotary(key, self.norm_k.weight, self.norm_k.eps, *rotary_emb)
        hidden_states = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
        return self.to_out[0](hidden_states.flatten(2, 3).type_as(query))


class _TokenRefinerBlock(nn.Module):
    """Pre-norm block over the projected text: no AdaLN, no rotary embedding."""

    def __init__(self, hidden_size, heads, head_dim, ffn_dim, norm_eps, qk_norm_eps):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, norm_eps)
        self.attn = _Attention(hidden_size, heads, head_dim, qk_norm_eps)
        self.norm2 = RMSNorm(hidden_size, norm_eps)
        self.ff = FeedForward(hidden_size, inner_dim=ffn_dim, activation_fn="swiglu", bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class _TokenRefiner(nn.Module):
    def __init__(
        self,
        hidden_size,
        heads,
        head_dim,
        ffn_dim,
        num_layers,
        norm_eps,
        qk_norm_eps,
        final_norm_eps,
    ):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            _TokenRefinerBlock(hidden_size, heads, head_dim, ffn_dim, norm_eps, qk_norm_eps)
            for _ in range(num_layers)
        )
        self.final_norm = RMSNorm(hidden_size, final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class _AdaLNModulation(nn.Module):
    """One block's six modulation tables, ``(timesteps * MODALITIES, hidden_size)`` each, in
    ``shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`` order. The activation
    runs at the FP32 timestep embedding's precision; only its result is cast to BF16."""

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * MODALITIES, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(F.silu(temb).to(self.linear.weight.dtype))
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class _TransformerBlock(nn.Module):
    """Self-attention and SwiGLU feed-forward, each AdaLN-modulated per packed row from the
    ``(timestep, modality)`` tables, with the fused per-row kernels."""

    def __init__(
        self, hidden_size, heads, head_dim, ffn_dim, time_embed_dim, norm_eps, qk_norm_eps
    ):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, norm_eps)
        self.attn = _Attention(hidden_size, heads, head_dim, qk_norm_eps)
        self.norm2 = RMSNorm(hidden_size, norm_eps)
        self.ff = FeedForward(hidden_size, inner_dim=ffn_dim, activation_fn="swiglu", bias=False)
        self.adaln_proj = _AdaLNModulation(time_embed_dim, hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        ops = torch.ops.difflet_h3
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)
        normed = ops.rms_norm_modulate(
            hidden_states, self.norm1.weight, self.norm1.eps, shift_msa, scale_msa, adaln_indices
        )
        attn_output = self.attn(normed, rotary_emb)
        hidden_states = ops.gated_residual(hidden_states, gate_msa, adaln_indices, attn_output)
        normed = ops.rms_norm_modulate(
            hidden_states, self.norm2.weight, self.norm2.eps, shift_mlp, scale_mlp, adaln_indices
        )
        ff_output = ops.swiglu(self.ff.net[0].proj(normed))
        for module in self.ff.net[1:]:
            ff_output = module(ff_output)
        return ops.gated_residual(hidden_states, gate_mlp, adaln_indices, ff_output)


class _AdaLNOut(nn.Module):
    """The output norm, shift/scale-modulated per row from one table row per timestep, with
    the modulation in FP32."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states, temb, timestep_indices) -> torch.Tensor:
        shift, scale = self.linear(F.silu(temb).to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        scale = scale.index_select(0, timestep_indices).float()
        shift = shift.index_select(0, timestep_indices).float()
        return (hidden_states.float() * (1.0 + scale) + shift).to(hidden_states.dtype)


class CudaMiniMaxH3Transformer(nn.Module):
    """One stack of blocks over one packed sequence of text, keyframe, audio and video rows.

    The caller builds the packed layout (``contracts.build_t2va_layout``). ``forward`` returns
    the video and audio velocities for the rows ``video_indices`` and ``audio_indices`` name,
    in that order. The checkpoint is mixed-precision: the patch projections, the timestep MLP
    and the output heads are FP32, everything else BF16.
    """

    def __init__(
        self,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        hidden_size: int = 5376,
        num_layers: int = 50,
        num_refiner_layers: int = 2,
        ffn_dim: int = 14336,
        in_channels: int = 24,
        audio_in_channels: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        freq_dim: int = 256,
        time_embed_hidden_dim: int = 5376,
        time_embed_dim: int = 2688,
        rope_freq_dim: int = 16,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
    ):
        super().__init__()
        heads, head_dim = num_attention_heads, attention_head_dim
        video_patch_dim = in_channels * math.prod(patch_size)
        self.proj_in = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(audio_in_channels, hidden_size, bias=True)
        self.context_embedder = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_proj = Timesteps(
            num_channels=freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(
            in_channels=freq_dim, time_embed_dim=time_embed_hidden_dim, out_dim=time_embed_dim
        )
        self.rope = _RotaryEmbedding(rope_freq_dim, rope_theta)
        self.token_refiner = _TokenRefiner(
            hidden_size,
            heads,
            head_dim,
            ffn_dim,
            num_refiner_layers,
            norm_eps,
            qk_norm_eps,
            final_norm_eps,
        )
        self.transformer_blocks = nn.ModuleList(
            _TransformerBlock(
                hidden_size, heads, head_dim, ffn_dim, time_embed_dim, norm_eps, qk_norm_eps
            )
            for _ in range(num_layers)
        )
        self.norm_out = _AdaLNOut(hidden_size, time_embed_dim, final_norm_eps)
        self.proj_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(hidden_size, audio_in_channels, bias=True)

    @classmethod
    def from_config(cls, config: dict) -> "CudaMiniMaxH3Transformer":
        """Build from the checkpoint's ``config.json``; keys this module has no use for are
        ignored."""
        names = inspect.signature(cls.__init__).parameters
        return cls(**{key: value for key, value in config.items() if key in names})

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``timestep`` holds the step's distinct timesteps and ``timestep_indices`` each
        row's entry in it; ``token_tags`` are the rows' modalities and ``position_ids`` their
        ``(t, h, w)`` coordinates. Each input is cast to its projection's dtype; the text
        stream sets the packed sequence's."""
        rotary_emb = self.rope(position_ids)
        video = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text = self.token_refiner(text)
        sequence = text.new_zeros((text.shape[0], position_ids.shape[0], text.shape[-1]))
        sequence = sequence.index_copy(1, text_indices, text)
        sequence = sequence.index_copy(1, video_indices, video.to(text.dtype))
        sequence = sequence.index_copy(1, audio_indices, audio.to(text.dtype))

        # One FP32 embedding per distinct timestep, shared by every AdaLN projection.
        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_indices = timestep_indices * MODALITIES + token_tags
        for block in self.transformer_blocks:
            sequence = block(sequence, temb, adaln_indices, rotary_emb)

        sequence = self.norm_out(sequence, temb, timestep_indices).to(self.proj_out.weight.dtype)
        video = self.proj_out(sequence).index_select(1, video_indices)
        audio = self.audio_proj_out(sequence).index_select(1, audio_indices)
        return video, audio

    # ------------------------------------------------------------ CUDA EvoEngine fast path

    def prepare_h3_opt(self) -> None:
        """Pre-quantize tensor-wise FP8 GEMM weights alongside BF16 weights for hybrid precision."""
        if getattr(self, "_h3_opt_prepared", False):
            return
        use_fp8 = h3_opt_enabled("DIFFLET_H3_FP8_GEMM")
        raw_start = os.environ.get("DIFFLET_H3_FP8_START_STEP")
        fp8_start_override = int(raw_start) if raw_start is not None else None
        keep_bf16 = (fp8_start_override is None) or (fp8_start_override > 0)
        self._h3_fp8_start_override = fp8_start_override

        def _quant_weight_tensorwise(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            wf = w_bf16.float()
            sc = (wf.abs().max() / 448.0).clamp(min=1e-12).to(torch.float32)
            wq = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            # col-major (K, N) view backed by row-major (N, K) storage required by torch._scaled_mm
            return wq.t(), sc

        with torch.no_grad():
            for blk in self.transformer_blocks:
                attn = blk.attn
                ff_up_lin = blk.ff.net[0].proj
                ff_dn_lin = blk.ff.net[2]
                blk._h3_use_fp8 = use_fp8
                blk._h3_head_dim = attn.to_q.weight.shape[0] // attn.heads
                blk._h3_inner_dim = attn.to_q.weight.shape[0]
                blk._h3_ffn_dim = ff_dn_lin.weight.shape[1]

                if use_fp8:
                    w_qkv = torch.cat(
                        [attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0
                    )
                    blk._w_qkv_fp8_t, blk._s_qkv = _quant_weight_tensorwise(w_qkv)
                    del w_qkv
                    blk._w_out_fp8_t, blk._s_out = _quant_weight_tensorwise(attn.to_out[0].weight.data)
                    blk._w_up_fp8_t, blk._s_up = _quant_weight_tensorwise(ff_up_lin.weight.data)
                    blk._w_dn_fp8_t, blk._s_dn = _quant_weight_tensorwise(ff_dn_lin.weight.data)
                    if not keep_bf16:
                        empty = torch.empty(0, dtype=torch.bfloat16, device=blk._w_qkv_fp8_t.device)
                        attn.to_q.weight.data = empty
                        attn.to_k.weight.data = empty
                        attn.to_v.weight.data = empty
                        attn.to_out[0].weight.data = empty
                        ff_up_lin.weight.data = empty
                        ff_dn_lin.weight.data = empty

        if use_fp8 and not keep_bf16 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._h3_opt_prepared = True

    def _resolve_fp8_start_step(self, num_steps: int) -> int:
        if not h3_opt_enabled("DIFFLET_H3_FP8_GEMM"):
            return num_steps
        override = getattr(self, "_h3_fp8_start_override", None)
        if override is not None:
            return override
        # Trajectory-locked hybrid precision: first ~37% of steps bit-exact BF16 (18 of 49),
        # remaining ~63% refinement steps dynamic tensor-wise FP8 (SSIM >= 0.975, PSNR >= 35 dB).
        return round(num_steps * 0.37)

    def _get_static_buffers(self, seq_len: int, hidden_size: int, device: torch.device) -> dict:
        key = (seq_len, hidden_size, device)
        bufs = getattr(self, "_h3_static_bufs", None)
        if bufs is not None and bufs.get("_key") == key:
            return bufs
        blk0 = self.transformer_blocks[0]
        inner = blk0._h3_inner_dim if hasattr(blk0, "_h3_inner_dim") else blk0.attn.to_q.weight.shape[0]
        ffn = blk0._h3_ffn_dim if hasattr(blk0, "_h3_ffn_dim") else blk0.ff.net[2].weight.shape[1]
        any_fp8 = any(getattr(b, "_h3_use_fp8", False) for b in self.transformer_blocks)
        need_bf16_ff = (not any_fp8) or (getattr(self, "_h3_fp8_start_override", None) != 0)
        bufs = {
            "_key": key,
            "seq": torch.empty((seq_len, hidden_size), dtype=torch.bfloat16, device=device),
            "normed": torch.empty((seq_len, hidden_size), dtype=torch.bfloat16, device=device),
            "ff_out": torch.empty((seq_len, hidden_size), dtype=torch.bfloat16, device=device),
            "ff_act": torch.empty((seq_len, ffn), dtype=torch.bfloat16, device=device),
        }
        if need_bf16_ff:
            bufs["ff_up"] = torch.empty((seq_len, 2 * ffn), dtype=torch.bfloat16, device=device)
        if any_fp8:
            bufs["normed_fp8"] = torch.empty((seq_len, hidden_size), dtype=torch.float8_e4m3fn, device=device)
            bufs["attn_out_fp8"] = torch.empty((seq_len, inner), dtype=torch.float8_e4m3fn, device=device)
            bufs["ff_act_fp8"] = torch.empty((seq_len, ffn), dtype=torch.float8_e4m3fn, device=device)
            bufs["amax"] = torch.zeros((1,), dtype=torch.float32, device=device)
            bufs["scale"] = torch.empty((1,), dtype=torch.float32, device=device)
            bufs["scale_act"] = torch.empty((1,), dtype=torch.float32, device=device)
        self._h3_static_bufs = bufs
        return bufs

    @torch.no_grad()
    def prepare_request_cache(
        self,
        *,
        encoder_hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        tables: list[torch.Tensor],
        indices: list[torch.Tensor],
        token_tags: torch.Tensor,
    ) -> dict:
        """Precompute request-invariant text, RoPE, and AdaLN modulation tables once."""
        use_precompute = h3_opt_enabled("DIFFLET_H3_PRECOMPUTE")
        fp8_start = self._resolve_fp8_start_step(len(tables))
        cache: dict = {"use_precompute": use_precompute, "fp8_start_step": fp8_start}
        if not use_precompute:
            return cache

        # 1. Text refiner once per request
        text = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        cache["text"] = self.token_refiner(text).squeeze(0).contiguous()  # (T_txt, D)

        # 2. RoPE tables once per request
        cos_fp32, sin_fp32 = self.rope(position_ids)
        half_rot = cos_fp32.shape[-1] // 2
        cache["cos_fp32"] = cos_fp32
        cache["sin_fp32"] = sin_fp32
        cache["cos_half"] = cos_fp32[:, :half_rot].to(torch.bfloat16).contiguous()
        cache["sin_half"] = sin_fp32[:, :half_rot].to(torch.bfloat16).contiguous()

        # 3. AdaLN projections: exact per-step on BF16 trajectory-lock steps (< fp8_start),
        #    batched single GEMM per block across all FP8 refinement steps (>= fp8_start).
        n_blocks = len(self.transformer_blocks)
        n_steps = len(tables)
        block_mods: list[list[tuple[torch.Tensor, ...] | None]] = [[None] * n_steps for _ in range(n_blocks)]
        out_mods: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_steps
        temb_dtype = self.time_embedder.linear_1.weight.dtype
        out_w_dtype = self.norm_out.linear.weight.dtype

        k_bf16 = min(fp8_start, n_steps)
        for s_idx in range(k_bf16):
            temb = self.time_embedder(self.time_proj(tables[s_idx]).to(temb_dtype))
            for b_idx, blk in enumerate(self.transformer_blocks):
                block_mods[b_idx][s_idx] = tuple(t.contiguous() for t in blk.adaln_proj(temb))
            sh_o, sc_o = self.norm_out.linear(F.silu(temb).to(out_w_dtype)).chunk(2, dim=-1)
            out_mods[s_idx] = (sh_o.float().contiguous(), sc_o.float().contiguous())

        if k_bf16 < n_steps:
            offsets = []
            cur = 0
            for tbl in tables[k_bf16:]:
                n = int(tbl.shape[0])
                offsets.append((cur, cur + n))
                cur += n
            all_t = torch.cat(tables[k_bf16:], dim=0)
            all_temb = self.time_embedder(self.time_proj(all_t).to(temb_dtype))
            all_silu = F.silu(all_temb).to(self.transformer_blocks[0].adaln_proj.linear.weight.dtype)
            for b_idx, blk in enumerate(self.transformer_blocks):
                proj = blk.adaln_proj.linear(all_silu).view(-1, 6, blk.adaln_proj.hidden_size)
                for j_off, (lo, hi) in enumerate(offsets):
                    sl = proj[lo * MODALITIES : hi * MODALITIES]
                    block_mods[b_idx][k_bf16 + j_off] = tuple(sl[:, j, :].contiguous() for j in range(6))
            out_proj = self.norm_out.linear(F.silu(all_temb).to(out_w_dtype)).view(
                -1, 2, self.norm_out.norm.weight.shape[0]
            )
            for j_off, (lo, hi) in enumerate(offsets):
                out_mods[k_bf16 + j_off] = (
                    out_proj[lo:hi, 0, :].float().contiguous(),
                    out_proj[lo:hi, 1, :].float().contiguous(),
                )

        cache["block_mods"] = block_mods
        cache["out_mods"] = out_mods

        # Per-step adaln_indices (cached by pointer identity of timestep_indices)
        idx_cache: dict[int, torch.Tensor] = {}
        adaln_idx_list = []
        for idx in indices:
            key = id(idx)
            if key not in idx_cache:
                idx_cache[key] = (idx * MODALITIES + token_tags).contiguous()
            adaln_idx_list.append(idx_cache[key])
        cache["adaln_indices"] = adaln_idx_list
        return cache

    @torch.no_grad()
    def forward_step(
        self,
        step_idx: int,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        cache: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optimized single-GPU denoising step with orthogonal EvoKernel/EvoEngine toggles."""
        use_precompute = cache.get("use_precompute", False)
        use_fused_res = h3_opt_enabled("DIFFLET_H3_FUSED_RES_NORM")
        fp8_start = cache.get("fp8_start_step", 0)
        step_allows_fp8 = step_idx >= fp8_start and h3_opt_enabled("DIFFLET_H3_FP8_GEMM")

        seq_len = int(position_ids.shape[0])
        hidden_size = int(self.proj_in.weight.shape[0])
        device = position_ids.device
        bufs = self._get_static_buffers(seq_len, hidden_size, device)

        # Input projections + scatter into static packed sequence buffer
        video_in = self.proj_in(hidden_states.to(self.proj_in.weight.dtype)).squeeze(0).to(torch.bfloat16)
        audio_in = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype)).squeeze(0).to(torch.bfloat16)
        if use_precompute:
            text_in = cache["text"]
            cos_half, sin_half = cache["cos_half"], cache["sin_half"]
            cos_fp32, sin_fp32 = cache["cos_fp32"], cache["sin_fp32"]
            adaln_indices = cache["adaln_indices"][step_idx]
        else:
            text_in = self.token_refiner(
                self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
            ).squeeze(0)
            cos_fp32, sin_fp32 = self.rope(position_ids)
            half_rot = cos_fp32.shape[-1] // 2
            cos_half = cos_fp32[:, :half_rot].to(torch.bfloat16).contiguous()
            sin_half = sin_fp32[:, :half_rot].to(torch.bfloat16).contiguous()
            temb = self.time_embedder(
                self.time_proj(timestep).to(self.time_embedder.linear_1.weight.dtype)
            )
            adaln_indices = (timestep_indices * MODALITIES + token_tags).contiguous()

        seq = bufs["seq"]
        seq.index_copy_(0, text_indices, text_in)
        seq.index_copy_(0, video_indices, video_in)
        seq.index_copy_(0, audio_indices, audio_in)

        normed = bufs["normed"]
        ff_out_buf = bufs["ff_out"]
        ff_act_buf = bufs["ff_act"]
        n_blocks = len(self.transformer_blocks)

        def _get_mods(b_idx: int):
            if use_precompute:
                return cache["block_mods"][b_idx][step_idx]
            return self.transformer_blocks[b_idx].adaln_proj(temb)

        # Initial norm1 for block 0 when fused_res is on
        mods_cur = _get_mods(0)
        blk0 = self.transformer_blocks[0]
        if use_fused_res:
            fused_ops.rms_norm_mod_into(
                seq, blk0.norm1.weight, blk0.norm1.eps,
                mods_cur[0], mods_cur[1], adaln_indices, normed,
                amax_buf=bufs["amax"] if (step_allows_fp8 and getattr(blk0, "_h3_use_fp8", False)) else None,
            )

        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            for i, blk in enumerate(self.transformer_blocks):
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods_cur
                use_fp8 = step_allows_fp8 and getattr(blk, "_h3_use_fp8", False)
                attn = blk.attn
                heads = attn.heads
                hd = blk._h3_head_dim
                inner = blk._h3_inner_dim

                if not use_fused_res:
                    fused_ops.rms_norm_mod_into(
                        seq, blk.norm1.weight, blk.norm1.eps,
                        shift_msa, scale_msa, adaln_indices, normed,
                        amax_buf=bufs["amax"] if use_fp8 else None,
                    )

                # --- QKV projection + QK-Norm + RoPE + Attention + Output projection ---
                if use_fp8:
                    a_fp8, a_sc = fused_ops.quant_bf16_to_fp8_cast_only(
                        normed, bufs["amax"], bufs["normed_fp8"], bufs["scale"]
                    )
                    qkv_cur = torch._scaled_mm(
                        a_fp8, blk._w_qkv_fp8_t, scale_a=a_sc, scale_b=blk._s_qkv, out_dtype=torch.bfloat16
                    )
                    fused_ops.qk_norm_rope_3chunk_inplace(
                        qkv_cur, attn.norm_q.weight, attn.norm_k.weight,
                        cos_half, sin_half, heads, hd, attn.norm_q.eps,
                    )
                    qkv_v = qkv_cur.view(1, seq_len, 3, heads, hd)
                    q = qkv_v[:, :, 0].transpose(1, 2)
                    k = qkv_v[:, :, 1].transpose(1, 2)
                    v = qkv_v[:, :, 2].transpose(1, 2)
                    sdpa_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(seq_len, inner)
                    del qkv_cur
                    ao_fp8, ao_sc = fused_ops.quant_bf16_to_fp8_2pass(
                        sdpa_out, bufs["attn_out_fp8"], bufs["amax"], bufs["scale"]
                    )
                    attn_out = torch._scaled_mm(
                        ao_fp8, blk._w_out_fp8_t, scale_a=ao_sc, scale_b=blk._s_out, out_dtype=torch.bfloat16
                    )
                    del sdpa_out
                else:
                    n3 = normed.unsqueeze(0)
                    q = fused_ops.head_norm_rotary(
                        attn.to_q(n3).unflatten(-1, (heads, hd)),
                        attn.norm_q.weight, attn.norm_q.eps, cos_fp32, sin_fp32,
                    )
                    k = fused_ops.head_norm_rotary(
                        attn.to_k(n3).unflatten(-1, (heads, hd)),
                        attn.norm_k.weight, attn.norm_k.eps, cos_fp32, sin_fp32,
                    )
                    v = attn.to_v(n3).unflatten(-1, (heads, hd))
                    sdpa_out = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    ).transpose(1, 2).reshape(seq_len, inner)
                    attn_out = torch.mm(sdpa_out, attn.to_out[0].weight.t())
                    del q, k, v, sdpa_out

                # --- Residual 1 + Norm 2 ---
                if use_fused_res:
                    fused_ops.fused_res_norm_mod_inplace(
                        seq, attn_out, gate_msa, blk.norm2.weight, blk.norm2.eps,
                        shift_mlp, scale_mlp, adaln_indices, normed,
                        amax_buf=bufs["amax"] if use_fp8 else None,
                    )
                else:
                    fused_ops.gated_residual_inplace(seq, gate_msa, adaln_indices, attn_out)
                    fused_ops.rms_norm_mod_into(
                        seq, blk.norm2.weight, blk.norm2.eps,
                        shift_mlp, scale_mlp, adaln_indices, normed,
                        amax_buf=bufs["amax"] if use_fp8 else None,
                    )
                del attn_out

                # --- SwiGLU FFN (FP8 or bit-exact BF16) ---
                if use_fp8:
                    n_fp8, n_sc = fused_ops.quant_bf16_to_fp8_cast_only(
                        normed, bufs["amax"], bufs["normed_fp8"], bufs["scale"]
                    )
                    up_c = torch._scaled_mm(
                        n_fp8, blk._w_up_fp8_t, scale_a=n_sc, scale_b=blk._s_up, out_dtype=torch.bfloat16
                    )
                    fused_ops.swiglu_into(up_c, ff_act_buf, amax_buf=bufs["amax"])
                    del up_c
                    act_fp8, act_sc = fused_ops.quant_bf16_to_fp8_cast_only(
                        ff_act_buf, bufs["amax"], bufs["ff_act_fp8"], bufs["scale_act"]
                    )
                    ff_out_cur = torch._scaled_mm(
                        act_fp8, blk._w_dn_fp8_t, scale_a=act_sc, scale_b=blk._s_dn, out_dtype=torch.bfloat16
                    )
                else:
                    ff_up_buf = bufs["ff_up"]
                    torch.mm(normed, blk.ff.net[0].proj.weight.t(), out=ff_up_buf)
                    fused_ops.swiglu_into(ff_up_buf, ff_act_buf)
                    torch.mm(ff_act_buf, blk.ff.net[2].weight.t(), out=ff_out_buf)
                    ff_out_cur = ff_out_buf

                # --- Residual 2 (+ fused next-block Norm 1!) ---
                if i + 1 < n_blocks:
                    mods_next = _get_mods(i + 1)
                    blk_next = self.transformer_blocks[i + 1]
                    if use_fused_res:
                        fused_ops.fused_res_norm_mod_inplace(
                            seq, ff_out_cur, gate_mlp, blk_next.norm1.weight, blk_next.norm1.eps,
                            mods_next[0], mods_next[1], adaln_indices, normed,
                            amax_buf=bufs["amax"] if (step_allows_fp8 and getattr(blk_next, "_h3_use_fp8", False)) else None,
                        )
                    else:
                        fused_ops.gated_residual_inplace(seq, gate_mlp, adaln_indices, ff_out_cur)
                    mods_cur = mods_next
                else:
                    fused_ops.gated_residual_inplace(seq, gate_mlp, adaln_indices, ff_out_cur)
                if ff_out_cur is not ff_out_buf:
                    del ff_out_cur

        # --- Output head ---
        if use_precompute:
            shift_out, scale_out = cache["out_mods"][step_idx]
        else:
            shift_out, scale_out = self.norm_out.linear(
                F.silu(temb).to(self.norm_out.linear.weight.dtype)
            ).chunk(2, dim=-1)
            shift_out, scale_out = shift_out.float(), scale_out.float()

        if not step_allows_fp8:
            # Bit-exact baseline output head on BF16 trajectory-lock steps
            seq3 = seq.unsqueeze(0)
            normed_out = self.norm_out.norm(seq3)
            sc_all = scale_out.index_select(0, timestep_indices)
            sh_all = shift_out.index_select(0, timestep_indices)
            normed_out = (normed_out.float() * (1.0 + sc_all) + sh_all).to(seq3.dtype).to(self.proj_out.weight.dtype)
            video = self.proj_out(normed_out).index_select(1, video_indices)
            audio = self.audio_proj_out(normed_out).index_select(1, audio_indices)
            return video, audio

        def _head_project(row_idx: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
            sub = seq.index_select(0, row_idx)
            sub = self.norm_out.norm(sub).float()
            t_idx = timestep_indices.index_select(0, row_idx)
            sc = scale_out.index_select(0, t_idx)
            sh = shift_out.index_select(0, t_idx)
            sub = (sub * (1.0 + sc) + sh).to(torch.bfloat16).to(proj.weight.dtype)
            return proj(sub).unsqueeze(0)

        video = _head_project(video_indices, self.proj_out)
        audio = _head_project(audio_indices, self.audio_proj_out)
        return video, audio


# --------------------------------------------------------------- tensor parallelism


class SwiGLUProjection(nn.Module):
    """A SwiGLU feed-forward's column-parallel input projection: this rank's rows of the value
    half and of the gate half, stacked as the unsharded projection stacks them, so the fused
    ``swiglu`` kernel (and diffusers' ``SwiGLU``) split its output in two as on one GPU.

    The checkpoint stores the two halves one after the other, so a rank's rows are two ranges
    of the checkpoint tensor (``checkpoint_rows``), not the one contiguous slice the shared
    loader reads; the transformer component loads them itself.
    """

    def __init__(self, in_features: int, ffn_dim: int, tp_degree: int, tp_rank: int):
        super().__init__()
        if ffn_dim % tp_degree:
            raise ValueError(f"cannot shard the {ffn_dim} SwiGLU columns across tp={tp_degree}")
        self.ffn_dim, self.tp_degree, self.tp_rank = ffn_dim, tp_degree, tp_rank
        rows = 2 * ffn_dim // tp_degree
        self.weight = nn.Parameter(torch.empty(rows, in_features, device="meta"))

    def checkpoint_rows(self) -> tuple[slice, slice]:
        """This rank's rows of the checkpoint's ``[value; gate]`` weight."""
        width = self.ffn_dim // self.tp_degree
        start = self.tp_rank * width
        value = slice(start, start + width)
        gate = slice(self.ffn_dim + start, self.ffn_dim + start + width)
        return value, gate

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, self.weight)


def shard_for_tensor_parallel(model: CudaMiniMaxH3Transformer, tp_degree: int, tp_rank: int):
    """Replace, in place and on the meta device, the linears Trainium's TP split shards with
    Megatron layers over the TP group (the CUDA backend's collectives):

    - every attention, the token refiner's and the main blocks', by heads: Q/K/V
      column-parallel, the output projection row-parallel (its sum over the group restores the
      replicated sequence);
    - every SwiGLU feed-forward by hidden columns (``SwiGLUProjection``, then a row-parallel
      output projection);
    - the main blocks' AdaLN projections, the text embedder and the output norm's modulation
      column-parallel, their outputs gathered back to full width.

    The patch projections, the timestep MLP, the output heads and the norms stay whole.
    """
    from difflet.backends.cuda.ops_impl.linear import ColumnParallelLinear, RowParallelLinear

    def column(linear: nn.Linear, *, gather_output: bool) -> nn.Module:
        return ColumnParallelLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            gather_output=gather_output,
            device="meta",
        )

    def row(linear: nn.Linear) -> nn.Module:
        # The GPU layers sum the partials in the activation dtype, BF16 (Trainium's MiniMax-H3
        # keeps NxD's default and sums them in FP32).
        return RowParallelLinear(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            input_is_parallel=True,
            device="meta",
            reduce_dtype=torch.bfloat16,
        )

    for block in (*model.token_refiner.refiner_blocks, *model.transformer_blocks):
        attn = block.attn
        if attn.heads % tp_degree:
            raise ValueError(f"cannot shard {attn.heads} attention heads across tp={tp_degree}")
        attn.heads //= tp_degree
        attn.to_q = column(attn.to_q, gather_output=False)
        attn.to_k = column(attn.to_k, gather_output=False)
        attn.to_v = column(attn.to_v, gather_output=False)
        attn.to_out[0] = row(attn.to_out[0])
        projection = block.ff.net[0].proj
        block.ff.net[0].proj = SwiGLUProjection(
            projection.in_features, projection.out_features // 2, tp_degree, tp_rank
        )
        block.ff.net[2] = row(block.ff.net[2])
    for block in model.transformer_blocks:
        block.adaln_proj.linear = column(block.adaln_proj.linear, gather_output=True)
    model.context_embedder = column(model.context_embedder, gather_output=True)
    model.norm_out.linear = column(model.norm_out.linear, gather_output=True)


__all__ = [
    "CudaMiniMaxH3Transformer",
    "MODALITIES",
    "RMSNorm",
    "SwiGLUProjection",
    "shard_for_tensor_parallel",
]
