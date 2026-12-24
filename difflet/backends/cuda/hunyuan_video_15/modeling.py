# Copyright 2025 The Hunyuan Team and The HuggingFace Team. All rights reserved.
# Copyright 2026 Difflet contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The HunyuanVideo 1.5 text-to-video DiT for the CUDA backend.

Diffusers' building blocks keep the checkpoint layout, normalization and cast boundaries;
Difflet's projections and attention replace theirs. Eager single-sample blocks run the
joint attention with packed QKV, Difflet's fused Q/K RMSNorm + RoPE op (``qk_norm_rope``)
and cuDNN SDPA; compiled blocks attend each sample's valid token prefix.

Context parallelism (``config.cp_degree > 1``): each process carries one contiguous block of
the video tokens, with its rotary rows, through the blocks; the text context stays whole on
every process. The joint attention attends the whole sequence across the CP group, by Ulysses
(``joint_ulysses_attention``) or by all-gathering the video keys and values (``gather_kv``),
with the same kernel choice as one GPU. The blocks' output is all-gathered before the output
norm, so ``norm_out`` and ``proj_out`` see every token, as on one GPU.

At ``tp_degree`` > 1 the 54 dual-stream blocks are sharded over the tensor-parallel group as
Trainium's HunyuanVideo 1.5 shards them: Q/K/V column-parallel (each rank keeps whole heads),
the output projections and the FFNs' second linears row-parallel, and the AdaLN modulation
linears column-parallel with gathered output. The token refiner, embedders and output layer
stay whole on every rank. With ``sp_enabled`` (Megatron sequence parallelism) the video stream
is sharded along the sequence through the blocks: its attention and FFN gather it first and
reduce-scatter their row-parallel partials, adding the bias once after the reduce-scatter as
the all-reduce path does. Tensor and context parallelism do not run together.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.normalization import AdaLayerNormContinuous
from diffusers.models.transformers.transformer_hunyuan_video15 import (
    HunyuanVideo15ByT5TextProjection,
    HunyuanVideo15ImageProjection,
    HunyuanVideo15PatchEmbed,
    HunyuanVideo15RotaryPosEmbed,
    HunyuanVideo15TimeEmbedding,
    HunyuanVideo15TokenRefiner,
    HunyuanVideo15TransformerBlock,
)

from difflet.backends.cuda.hunyuan_video_15.qk_norm_rope import (
    HAS_TRITON,
    fused_joint_qk_norm_rope,
    pack_rope_table,
)
from difflet.ops import (
    ColumnParallelLinear,
    RowParallelLinear,
    attention,
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region_with_dim,
    get_cp_group,
    joint_ulysses_attention,
    reduce_scatter_to_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)


def _bind_projections(module):
    """Keep original state keys and fused linear bias arithmetic at TP=1."""
    for name, child in list(module.named_children()):
        if type(child) is nn.Linear:
            replacement = ColumnParallelLinear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                gather_output=True,
            )
            replacement.weight = child.weight
            replacement.bias = child.bias
            setattr(module, name, replacement)
        else:
            _bind_projections(child)


def _column(linear: nn.Linear, *, gather_output: bool) -> nn.Module:
    return ColumnParallelLinear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        gather_output=gather_output,
    )


def _row(linear: nn.Linear, *, sequence_sharded: bool) -> nn.Module:
    # A sequence-sharded output returns its partial and the bias: the caller reduce-scatters
    # the partial and adds the bias once, as the all-reduce path adds it after its reduce.
    # The GPU layers sum the partials in the activation dtype, BF16 (Trainium's HunyuanVideo
    # 1.5 sums them in FP32).
    return RowParallelLinear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        input_is_parallel=True,
        reduce_output=not sequence_sharded,
        skip_bias_add=sequence_sharded,
        reduce_dtype=torch.bfloat16,
    )


def _reduce_scatter_out(layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """A sequence-sharded row-parallel output: the partials summed into this rank's sequence
    shard, then the bias once."""
    partial, bias = layer(hidden_states)
    return reduce_scatter_to_sequence_parallel_region(partial, dim=1) + bias


class _SequenceParallelFeedForward(nn.Module):
    """The video stream's FFN under sequence parallelism: gather the sequence shards, run
    Diffusers' ``net`` (column-parallel GELU projection, then row-parallel output), and
    reduce-scatter the partials. Holds ``net`` itself, so state keys stay ``ff.net.*``."""

    def __init__(self, net: nn.ModuleList) -> None:
        super().__init__()
        self.net = net

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
        hidden_states = self.net[1](self.net[0](hidden_states))
        return _reduce_scatter_out(self.net[2], hidden_states)


def _install_tensor_parallel(model: nn.Module, *, tp: int, sp: bool) -> None:
    """Shard every dual-stream block's linears over the TP group, in place (built on the meta
    device; each rank loads its shards). State keys are unchanged."""
    for block in model.transformer_blocks:
        attn = block.attn
        for name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj"):
            setattr(attn, name, _column(getattr(attn, name), gather_output=False))
        attn.to_out[0] = _row(attn.to_out[0], sequence_sharded=sp)
        attn.to_add_out = _row(attn.to_add_out, sequence_sharded=False)
        attn.heads //= tp
        for ff, sequence_sharded in ((block.ff, sp), (block.ff_context, False)):
            ff.net[0].proj = _column(ff.net[0].proj, gather_output=False)
            ff.net[2] = _row(ff.net[2], sequence_sharded=sequence_sharded)
        if sp:
            block.ff = _SequenceParallelFeedForward(block.ff.net)
        # 2 x 25.2M parameters per block: about a third of the DiT.
        block.norm1.linear = _column(block.norm1.linear, gather_output=True)
        block.norm1_context.linear = _column(block.norm1_context.linear, gather_output=True)


def _prepare_compact_attention_bias(valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The token refiner's additive key bias, ``[B, 1, 1, S]``: zero for valid keys and
    -inf for padding, one value per key rather than an S-by-S mask."""
    bias = torch.zeros_like(valid, dtype=dtype).masked_fill(~valid, float("-inf"))
    return bias[:, None, None, :]


@torch.library.custom_op("difflet_hv15::prefix_attention", mutates_args=())
def prefix_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attend each sample over its valid joint-token prefix; padded query rows are zero.

    Equals valid-query AND valid-key masking when valid tokens lead the sequence, as the
    DiT's packed [video | glyph | text | padding] layout guarantees. The prefix is
    attended unmasked, so SDPA can pick its fastest kernel (cuDNN on recent GPUs, against a
    slower kernel for the padded, biased call). Opaque to the compiler, so blocks keep one
    static-shape graph for every prompt length. ``lengths`` is a CPU int64 vector.
    """
    output = torch.zeros_like(query)
    for index, length in enumerate(lengths.tolist()):
        window = (slice(index, index + 1), slice(None), slice(0, length))
        output[window] = attention(query[window], key[window], value[window], scale=scale)
    return output


@prefix_attention.register_fake
def _(query, key, value, lengths, scale):
    return torch.empty_like(query)


def _context_parallel_attention(query, key, value, *, video: int, scale: float, mode: str):
    """Joint attention on a context-parallel rank, ``[B, video + T, H, D]`` in and out.

    The first ``video`` rows are this rank's block of the video tokens and the other ``T`` the
    context, the same on every rank. ``ulysses`` hands the two streams to
    ``joint_ulysses_attention``; ``gather_kv`` all-gathers the video keys and values over the
    CP group and attends this rank's queries to ``[every video token | context]``. Either way
    each query sees the keys one GPU's ``[video | context]`` attention sees, in the same order.
    """
    if mode == "ulysses":
        streams = [
            (t[:, :video].transpose(1, 2), t[:, video:].transpose(1, 2))
            for t in (query, key, value)
        ]
        (q_img, q_txt), (k_img, k_txt), (v_img, v_txt) = streams
        img, txt = joint_ulysses_attention(q_img, q_txt, k_img, v_img, k_txt, v_txt, scale=scale)
        return torch.cat((img, txt), dim=2).transpose(1, 2)
    video_kv = gather_from_tensor_model_parallel_region_with_dim(
        torch.stack((key[:, :video], value[:, :video])), 2, process_group=get_cp_group()
    )
    key, value = (torch.cat((v, t[:, video:]), dim=1) for v, t in zip(video_kv, (key, value)))
    return attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=scale
    ).transpose(1, 2)


@torch.library.custom_op("difflet_hv15::context_parallel_prefix_attention", mutates_args=())
def context_parallel_prefix_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: torch.Tensor,
    video: int,
    scale: float,
    mode: str,
) -> torch.Tensor:
    """``prefix_attention`` on a context-parallel rank: ``[B, S, H, D]`` in and out, this rank's
    ``video`` rows then the context, and ``lengths`` (CPU int64) each sample's valid rows of
    that. Each sample's valid prefix attends across the CP group; padded rows are zero. Opaque
    to the compiler, like ``prefix_attention``, so the collectives run outside the graph."""
    output = torch.zeros_like(query)
    for index, length in enumerate(lengths.tolist()):
        window = (slice(index, index + 1), slice(0, length))
        output[window] = _context_parallel_attention(
            query[window], key[window], value[window], video=video, scale=scale, mode=mode
        )
    return output


@context_parallel_prefix_attention.register_fake
def _(query, key, value, lengths, video, scale, mode):
    return torch.empty_like(query)


class _AttentionProcessor:
    """``sequence_parallel``: the video stream arrives sharded along the sequence over the TP
    group; it is gathered before the projections and its output reduce-scattered back."""

    def __init__(self, sequence_parallel: bool = False):
        self.sequence_parallel = sequence_parallel

    def _video_out(self, attn, result):
        if self.sequence_parallel:
            return _reduce_scatter_out(attn.to_out[0], result)
        return attn.to_out[0](result)

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
        query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        if encoder_hidden_states is not None:
            cq = attn.add_q_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
            ck = attn.add_k_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
            cv = attn.add_v_proj(encoder_hidden_states).unflatten(2, (attn.heads, -1))
            cq = attn.norm_added_q(cq)
            ck = attn.norm_added_k(ck)
            query, key, value = (
                torch.cat(pair, dim=1) for pair in ((query, cq), (key, ck), (value, cv))
            )
        result = self._attend(query, key, value, attn.scale, attention_mask, hidden_states.shape[1])
        result = result.flatten(2, 3).to(query.dtype)
        if encoder_hidden_states is None:
            return attn.to_out[1](attn.to_out[0](result))
        result, context = result.split(
            (hidden_states.shape[1], encoder_hidden_states.shape[1]), dim=1
        )
        return attn.to_out[1](self._video_out(attn, result)), attn.to_add_out(context)

    @staticmethod
    def _attend(query, key, value, scale, attention_mask, video):
        """[B, S, H, D] in and out; masked key bias, then zeroed invalid query rows."""
        result = attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            scale=scale,
            attention_mask=attention_mask,
        ).transpose(1, 2)
        # Stock uses valid-query AND valid-key masking. Zero invalid query results
        # before projections, reproducing it without ever building an S-by-S mask.
        if attention_mask is not None:
            keep = attention_mask == 0
            result = result.masked_fill(~keep[:, 0, 0, :, None, None], 0)
        return result


class _PrefixAttentionProcessor(_AttentionProcessor):
    """Joint DiT attention over each sample's valid prefix; ``attention_mask`` is lengths.

    With a ``cp_mode`` the blocks run context-parallel: ``video`` is this rank's block of the
    video tokens and ``lengths`` count this rank's rows."""

    def __init__(self, cp_mode: str | None = None, sequence_parallel: bool = False):
        super().__init__(sequence_parallel)
        self.cp_mode = cp_mode

    def _attend(self, query, key, value, scale, lengths, video):
        if self.cp_mode is not None:
            return context_parallel_prefix_attention(
                query, key, value, lengths, video, scale, self.cp_mode
            )
        return prefix_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), lengths, scale
        ).transpose(1, 2)


def _cudnn_attention_available(device: torch.device) -> bool:
    """cuDNN SDPA needs NVIDIA cuDNN 9 and sm_80+."""
    return bool(
        torch.version.hip is None
        and torch.backends.cudnn.is_available()
        and (torch.backends.cudnn.version() or 0) >= 90000
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


def joint_attention_supported(weight: torch.Tensor, head_dim: int) -> bool:
    """Whether a block whose projection weight is ``weight`` can take the joint path: CUDA
    with Triton for the fused op (BF16, head_dim 128) and cuDNN SDPA. Decided once, at load;
    otherwise the blocks keep the prefix path."""
    return (
        weight.is_cuda
        and HAS_TRITON
        and weight.dtype == torch.bfloat16
        and head_dim == 128
        and _cudnn_attention_available(weight.device)
    )


class _JointAttentionProcessor(_PrefixAttentionProcessor):
    """Joint DiT attention for one sample whose context is trimmed to its valid tokens.

    The same arithmetic as vLLM-Omni's HunyuanVideo 1.5 attention: packed QKV projections,
    a fused Q/K RMSNorm + RoPE op and cuDNN SDPA.

    ``image_rotary_emb`` is ``(cos, sin, table)`` with the packed table from
    ``pack_rope_table`` and ``attention_mask`` is ``None`` (every context token kept is
    valid). Any other call takes the prefix path. Sequence: one QKV GEMM per stream,
    the fused joint RMSNorm/RoPE/cat op, cuDNN-only SDPA on ``[B, H, S, D]`` views,
    flatten, cast, split, output projections. Under context parallelism the SDPA call is
    ``_context_parallel_attention``'s, still cuDNN-only.
    """

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        if attention_mask is not None:  # prefix lengths: the prefix path
            return super().__call__(
                attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb
            )
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
        heads, head_dim = attn.heads, attn.norm_q.weight.shape[0]
        inner = heads * head_dim
        qkv = F.linear(hidden_states, attn._packed_qkv_weight, attn._packed_qkv_bias)
        query, key, value = (t.unflatten(-1, (heads, -1)) for t in qkv.split([inner] * 3, dim=-1))
        added = F.linear(
            encoder_hidden_states, attn._packed_added_qkv_weight, attn._packed_added_qkv_bias
        )
        cq, ck, cv = (t.unflatten(-1, (heads, -1)) for t in added.split([inner] * 3, dim=-1))
        query, key, value = fused_joint_qk_norm_rope(
            query,
            key,
            value,
            cq,
            ck,
            cv,
            attn.norm_q.weight,
            attn.norm_k.weight,
            attn.norm_added_q.weight,
            attn.norm_added_k.weight,
            image_rotary_emb[2],
            attn.norm_q.eps,
        )
        scale = 1.0 / (head_dim**0.5)
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            if self.cp_mode is not None:
                result = _context_parallel_attention(
                    query, key, value, video=hidden_states.shape[1], scale=scale, mode=self.cp_mode
                )
            else:
                result = F.scaled_dot_product_attention(
                    query.permute(0, 2, 1, 3),
                    key.permute(0, 2, 1, 3),
                    value.permute(0, 2, 1, 3),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=scale,
                    enable_gqa=False,
                ).permute(0, 2, 1, 3)
        result = result.flatten(2, 3).to(query.dtype)
        context_len = encoder_hidden_states.shape[1]
        result, context = result.split_with_sizes(
            [result.shape[1] - context_len, context_len], dim=1
        )
        return self._video_out(attn, result), attn.to_add_out(context)


class _CompactRefiner(nn.Module):
    def __init__(self, refiner):
        super().__init__()
        self.refiner_blocks = refiner.refiner_blocks
        for block in self.refiner_blocks:
            block.attn.set_processor(_AttentionProcessor())

    def forward(self, hidden_states, temb, attention_mask=None):
        mask = (
            None
            if attention_mask is None
            else _prepare_compact_attention_bias(attention_mask.bool(), hidden_states.dtype)
        )
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states, temb, mask)
        return hidden_states


class HunyuanVideo15Transformer3DModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        inner = config.num_attention_heads * config.attention_head_dim
        self.x_embedder = HunyuanVideo15PatchEmbed((1, 1, 1), config.in_channels, inner)
        self.image_embedder = HunyuanVideo15ImageProjection(config.image_embed_dim, inner)
        self.context_embedder = HunyuanVideo15TokenRefiner(
            config.text_embed_dim,
            config.num_attention_heads,
            config.attention_head_dim,
            num_layers=config.num_refiner_layers,
        )
        self.context_embedder.token_refiner = _CompactRefiner(self.context_embedder.token_refiner)
        self.context_embedder_2 = HunyuanVideo15ByT5TextProjection(
            config.text_embed_2_dim, 2048, inner
        )
        self.time_embed = HunyuanVideo15TimeEmbedding(inner)
        self.cond_type_embed = nn.Embedding(3, inner)
        self.rope = HunyuanVideo15RotaryPosEmbed(1, 1, config.rope_axes_dim, config.rope_theta)
        self.transformer_blocks = nn.ModuleList(
            [
                HunyuanVideo15TransformerBlock(
                    config.num_attention_heads,
                    config.attention_head_dim,
                    config.mlp_ratio,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.num_layers)
            ]
        )
        cp_mode = config.cp_mode if config.cp_degree > 1 else None
        tp = int(config.tp_degree)
        # Sequence parallelism shards the video stream over the TP group: nothing to shard
        # at tp=1.
        self.sequence_parallel = bool(config.sp_enabled) and tp > 1
        for block in self.transformer_blocks:
            block.attn.set_processor(_JointAttentionProcessor(cp_mode, self.sequence_parallel))
        self.norm_out = AdaLayerNormContinuous(inner, inner, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(inner, config.out_channels)
        # Set at load when compiled blocks take the joint path (``fused_block.py``): the
        # trimmed context's length is then marked dynamic, one graph for every prompt length.
        self.dynamic_context = False
        if tp > 1:
            # The layers outside the blocks stay nn.Linear, whole on every rank.
            _install_tensor_parallel(self, tp=tp, sp=self.sequence_parallel)
        else:
            _bind_projections(self)

    @torch.no_grad()
    def pack_attention_projections(self):
        """One Q/K/V weight per stream, so each stream's projection is one GEMM.

        Run once the weights are on their device: each block's ``to_q/to_k/to_v`` (and
        ``add_*_proj``) weights and biases are concatenated into one contiguous tensor
        and rebound as views of it, so the checkpoint keys and memory are unchanged and
        the joint processor runs one GEMM per stream.
        """
        for block in self.transformer_blocks:
            attn = block.attn
            for names, prefix in (
                (("to_q", "to_k", "to_v"), "_packed_qkv"),
                (("add_q_proj", "add_k_proj", "add_v_proj"), "_packed_added_qkv"),
            ):
                modules = [getattr(attn, name) for name in names]
                weight = torch.cat([m.weight for m in modules]).contiguous()
                bias = torch.cat([m.bias for m in modules]).contiguous()
                rows = [m.weight.shape[0] for m in modules]
                for module, w, b in zip(modules, weight.split(rows), bias.split(rows)):
                    module.weight = nn.Parameter(w, requires_grad=False)
                    module.bias = nn.Parameter(b, requires_grad=False)
                attn.register_buffer(prefix + "_weight", weight, persistent=False)
                attn.register_buffer(prefix + "_bias", bias, persistent=False)

    def _shard_video(self, hidden_states, rope, lengths):
        """This context-parallel rank's block of the video tokens, its rotary rows and its
        rows' valid lengths (one GPU's minus the other ranks' video tokens)."""
        cp = self.config.cp_degree
        if cp == 1:
            return hidden_states, rope, lengths
        video = hidden_states.shape[1]
        local = video // cp  # the config refuses a token count cp does not divide
        start = dist.get_rank(get_cp_group()) * local
        return (
            hidden_states.narrow(1, start, local).contiguous(),
            tuple(t.narrow(0, start, local) for t in rope),
            lengths - (video - local),
        )

    def _gather_video(self, hidden_states):
        if self.config.cp_degree == 1:
            return hidden_states
        return gather_from_tensor_model_parallel_region_with_dim(
            hidden_states, 1, process_group=get_cp_group()
        )

    def _joint_attention_ready(self, hidden_states):
        """Projections packed at load (on a supported device, eager or on one device) and one
        sample."""
        return (
            hasattr(self.transformer_blocks[0].attn, "_packed_qkv_weight")
            and hidden_states.shape[0] == 1
        )

    def forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask,
        encoder_hidden_states_2,
        encoder_attention_mask_2,
        image_embeds,
        *,
        return_dict=True,
    ):
        batch, _, frames, height, width = hidden_states.shape
        rope = self.rope(hidden_states)
        temb = self.time_embed(timestep)
        hidden_states = self.x_embedder(hidden_states)
        text = self.context_embedder(encoder_hidden_states, timestep, encoder_attention_mask)
        text = text + self.cond_type_embed(torch.zeros_like(text[:, :, 0], dtype=torch.long))
        glyph = self.context_embedder_2(encoder_hidden_states_2)
        glyph = glyph + self.cond_type_embed(torch.ones_like(glyph[:, :, 0], dtype=torch.long))
        image = self.image_embedder(image_embeds) * 0.0
        image = image + self.cond_type_embed(torch.full_like(image[:, :, 0], 2, dtype=torch.long))
        text_mask, glyph_mask = encoder_attention_mask.bool(), encoder_attention_mask_2.bool()
        image_mask = torch.zeros(image.shape[:2], device=image.device, dtype=torch.bool)
        contexts, masks = [], []
        for txt, tm, gl, gm, im, imask in zip(
            text, text_mask, glyph, glyph_mask, image, image_mask
        ):
            contexts.append(
                torch.cat(
                    (
                        im[imask],
                        gl[gm],
                        txt[tm],
                        im[~imask],
                        torch.zeros_like(gl[~gm]),
                        torch.zeros_like(txt[~tm]),
                    )
                )
            )
            masks.append(torch.cat((imask[imask], gm[gm], tm[tm], imask[~imask], gm[~gm], tm[~tm])))
        context = torch.stack(contexts)
        valid = torch.cat(
            (
                torch.ones(hidden_states.shape[:2], device=hidden_states.device, dtype=torch.bool),
                torch.stack(masks),
            ),
            dim=1,
        )
        # Valid tokens lead every sample by construction, so per-sample prefix lengths (one
        # host sync per DiT call) replace an S-sized key bias.
        lengths = valid.sum(dim=1).cpu()
        hidden_states, rope, lengths = self._shard_video(hidden_states, rope, lengths)
        if self._joint_attention_ready(hidden_states):
            # Keep only the sample's valid context tokens (then all valid, so no mask) and
            # pack one RoPE table per forward.
            context = context[:, : int(lengths[0]) - hidden_states.shape[1]]
            # The patch embedding returns a transposed view and every elementwise op after it
            # keeps that layout (each LayerNorm copies it back): one copy here puts all blocks
            # on rows, the layout the fused blocks' kernels take, with one compiled graph.
            hidden_states = hidden_states.contiguous()
            table = pack_rope_table(rope[0], rope[1], context.shape[1], hidden_states.dtype)
            if self.dynamic_context:
                torch._dynamo.maybe_mark_dynamic(context, 1)
                torch._dynamo.maybe_mark_dynamic(table, 0)
            rope, lengths = (rope[0], rope[1], table), None
        # Sequence parallelism: the blocks hold this rank's shard of the video stream; the
        # context, lengths and rope stay whole, since each attention gathers the stream first.
        if self.sequence_parallel:
            hidden_states = scatter_to_sequence_parallel_region(hidden_states, dim=1)
        for block in self.transformer_blocks:
            hidden_states, context = block(hidden_states, context, temb, lengths, rope)
        if self.sequence_parallel:
            hidden_states = gather_from_sequence_parallel_region(hidden_states, dim=1)
        hidden_states = self._gather_video(hidden_states)
        output = self.proj_out(self.norm_out(hidden_states, temb))
        output = output.reshape(batch, frames, height, width, -1).permute(0, 4, 1, 2, 3)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
