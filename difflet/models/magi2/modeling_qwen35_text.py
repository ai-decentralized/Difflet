"""Qwen3.5's text model (MAGI-2's conditioner) in device-friendly torch. Hardware-agnostic.

MAGI-2 conditions on ``hidden_states[-3]`` of Qwen3.5-27B's language model: the output of decoder
layer 61 (of 64), no final norm (``difflet/models/magi2/conditioning.py``). This module is written
for the neuron backend's ``torch.compile`` (static shapes, no LAPACK, no grouped conv) and computes
the same math as transformers' ``Qwen3_5TextModel`` (5.24) on the path a text prompt takes:

* layer = zero-centred RMSNorm -> token mixer -> residual -> RMSNorm -> SiLU-gated MLP -> residual,
  in the checkpoint dtype (bf16), RMSNorms in fp32;
* token mixer, three of every four layers: Gated DeltaNet (``linear_attention``):
  ``in_proj_qkv`` -> causal depthwise conv (kernel 4, as four shifted products) + SiLU ->
  q/k (16 heads x 128) and v (48 heads x 128); ``beta = sigmoid(b)``;
  ``g = -exp(A_log) * softplus(a + dt_bias)``; the chunked gated delta rule in fp32 (chunk 64,
  q/k L2-normalised, q scaled by 128^-0.5), gated RMSNorm with ``silu(z)``, ``out_proj``.
  transformers solves the chunk's unit-lower-triangular system with ``solve_triangular``; here
  the inverse is built by recursive doubling of 2 x 2 block-triangular inverses (six levels of
  two batched 64 x 64 matmuls, ``unit_lower_inverse``), then applied by matmul;
* every fourth layer: gated GQA attention (24 query heads, 4 key/value heads, head_dim 256,
  ``q_proj`` gives query and gate interleaved per head), zero-centred RMSNorm on q and k, RoPE on
  the first 64 of 256 dims (theta 1e7; text positions make Qwen3.5's interleaved M-RoPE the
  ordinary 1-D RoPE), causal softmax attention in fp32, ``* sigmoid(gate)``, ``o_proj``.

Prompts are right-padded to a static length that is a multiple of 64. Everything is causal, so
the valid rows never see the padding; their outputs are the unpadded prompt's. The padding rows
must still stay finite (a masked-out ``inf`` times an exact zero is NaN), so the layers take a
``valid`` row mask that zeroes the padding inside the delta rule, as transformers' zero padding
of the chunk does.

The module names match the checkpoint's ``model.language_model.*`` keys (``layers.{i}.*``,
``embed_tokens.weight``), so a layer range loads by renaming ``layers.{j}`` to
``layers.{first + j}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 64


@dataclass(frozen=True)
class Qwen35TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    layer_types: tuple[str, ...] = field(default_factory=tuple)
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> Qwen35TextConfig:
        raw = json.loads((Path(model_path) / "config.json").read_text())
        text = raw.get("text_config", raw)
        rope = text.get("rope_parameters") or {}
        if text.get("hidden_act", "silu") != "silu" or text.get("attention_bias", False):
            raise NotImplementedError("Qwen3.5 text encoder: silu and bias-free projections only")
        if not text.get("attn_output_gate", True):
            raise NotImplementedError("Qwen3.5 text encoder: gated attention output only")
        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            layer_types=tuple(text["layer_types"]),
            rms_norm_eps=float(text["rms_norm_eps"]),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 1e7))),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", 0.25)),
            linear_num_key_heads=int(text["linear_num_key_heads"]),
            linear_num_value_heads=int(text["linear_num_value_heads"]),
            linear_key_head_dim=int(text["linear_key_head_dim"]),
            linear_value_head_dim=int(text["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(text["linear_conv_kernel_dim"]),
        )

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)


class ZeroCenteredRMSNorm(nn.Module):
    """``x / rms(x) * (1 + w)`` in fp32, cast back (Qwen3.5's RMSNorm)."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * (1.0 + self.weight.float())).type_as(x)


class GatedRMSNorm(nn.Module):
    """Gated DeltaNet's output norm: ``(w * norm(x).to(dtype)) * silu(gate)`` (fp32 gate)."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        h = self.weight * h.to(dtype)
        h = h * F.silu(gate.float())
        return h.to(dtype)


class _Conv1dWeight(nn.Module):
    """Holds ``conv1d.weight`` ``[C, 1, K]`` under the checkpoint's name."""

    def __init__(self, channels: int, kernel: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, 1, kernel))


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def unit_lower_inverse(lower: torch.Tensor) -> torch.Tensor:
    """``(I + L)^-1`` for ``L`` strictly lower triangular ``[..., n, n]``, ``n`` a power of two.

    Recursive doubling of the block-triangular inverse: with the diagonal blocks of size ``s``
    already inverted, each ``2s`` superblock ``[[A, 0], [C, D]]`` gets its lower-left block
    ``-D^-1 C A^-1``; in dense form ``inv -= inv @ (L * mask_s) @ inv``, where ``mask_s`` keeps
    the ``C`` blocks. ``log2(n)`` levels of two ``n x n`` matmuls, starting from ``inv = I``
    (blocks of one). Every intermediate is a block of the true inverse, so this is as stable as
    forward substitution (transformers' ``solve_triangular``). The nilpotent series
    ``(I - L)(I + L^2)(I + L^4)...`` is not: for nearly parallel keys its terms grow like
    binomial coefficients with alternating signs and cancel in fp32 (seen on the negative
    prompt: entries of 2e8 where the inverse is O(1), then NaN).
    """
    n = lower.shape[-1]
    if n & (n - 1):
        raise ValueError(f"unit_lower_inverse needs a power-of-two size, got {n}")
    idx = torch.arange(n, device=lower.device)
    inverse = torch.eye(n, dtype=lower.dtype, device=lower.device).expand_as(lower)
    size = 1
    while size < n:
        row_block, col_block = idx[:, None] // size, idx[None, :] // size
        mask = (row_block % 2 == 1) & (col_block == row_block - 1)
        inverse = inverse - inverse @ (lower * mask) @ inverse
        size *= 2
    return inverse


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    valid: torch.Tensor | None = None,
    chunk: int = CHUNK,
) -> torch.Tensor:
    """transformers' ``torch_chunk_gated_delta_rule`` (zero initial state, qk L2 norm in the
    kernel) without ``solve_triangular``. ``query``/``key`` ``[B, L, Hk, Dk]``, ``value``
    ``[B, L, Hv, Dv]``, ``decay`` (log space) and ``beta`` ``[B, L, Hv]``; ``L`` a multiple of
    ``chunk``. Returns ``[B, L, Hv, Dv]`` in ``query``'s dtype.

    ``valid`` ``[B, L]`` (1 for prompt rows, 0 for padding) zeroes the padding rows' query, key,
    beta and decay after the L2 norm, as transformers zero-pads the sequence to the chunk: the
    padding then leaves the recurrence alone. Without it, a run of identical padding tokens makes
    the chunk's triangular system ill-conditioned; its inverse overflows in the padding rows, and
    the overflow reaches the prompt rows through the exact zeros of the causal masks
    (``0 * inf``). The prompt rows never depend on the padding either way."""
    dtype = query.dtype
    batch, length, hk, dk = key.shape
    hv, dv = value.shape[-2:]
    if length % chunk:
        raise ValueError(f"sequence length {length} is not a multiple of the chunk {chunk}")
    if hv != hk:
        rep = hv // hk
        query = query[:, :, :, None].expand(batch, length, hk, rep, dk).reshape(batch, length, hv, dk)
        key = key[:, :, :, None].expand(batch, length, hk, rep, dk).reshape(batch, length, hv, dk)
    query, key, value, beta, decay = (
        x.transpose(1, 2).to(torch.float32).contiguous() for x in (query, key, value, beta, decay)
    )
    query = _l2norm(query)
    key = _l2norm(key)
    if valid is not None:
        keep = valid.to(torch.float32)[:, None, :]  # [B, 1, L]
        query = query * keep.unsqueeze(-1)
        key = key * keep.unsqueeze(-1)
        beta = beta * keep
        decay = decay * keep
    query = query * (dk**-0.5)

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    n = length // chunk
    query, key, k_beta, v_beta = (x.reshape(batch, hv, n, chunk, x.shape[-1]) for x in (query, key, k_beta, v_beta))
    decay = decay.reshape(batch, hv, n, chunk)

    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=query.device).triu(1)
    cum = decay.cumsum(dim=-1)
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)

    strict_lower = torch.ones(chunk, chunk, dtype=torch.bool, device=query.device).tril(-1)
    inverse = unit_lower_inverse(ut_system * strict_lower)
    new_values = inverse @ v_beta
    k_cumdecay = inverse @ decayed_k_beta

    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]

    state = torch.zeros(batch, hv, dk, dv, dtype=torch.float32, device=query.device)
    outputs = []
    for i in range(n):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        outputs.append(query[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
    out = torch.stack(outputs, dim=2).reshape(batch, hv, length, dv)
    return out.transpose(1, 2).contiguous().to(dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__()
        self.hk, self.hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.dk, self.dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.key_dim, self.value_dim = self.hk * self.dk, self.hv * self.dv
        self.kernel = cfg.linear_conv_kernel_dim
        conv_dim = 2 * self.key_dim + self.value_dim
        h = cfg.hidden_size
        self.in_proj_qkv = nn.Linear(h, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(h, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(h, self.hv, bias=False)
        self.in_proj_a = nn.Linear(h, self.hv, bias=False)
        self.conv1d = _Conv1dWeight(conv_dim, self.kernel)
        self.dt_bias = nn.Parameter(torch.ones(self.hv))
        self.A_log = nn.Parameter(torch.zeros(self.hv))
        self.norm = GatedRMSNorm(self.dv, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, h, bias=False)

    def causal_conv_silu(self, x: torch.Tensor) -> torch.Tensor:
        """Depthwise causal conv over the sequence (``x [B, L, C]``), rounded to ``x``'s dtype as
        ``F.conv1d`` returns it, then SiLU; the taps accumulate in fp32."""
        length = x.shape[1]
        w = self.conv1d.weight[:, 0, :].float()  # [C, K]
        padded = F.pad(x.float(), (0, 0, self.kernel - 1, 0))
        acc = padded[:, 0:length] * w[:, 0]
        for j in range(1, self.kernel):
            acc = acc + padded[:, j : j + length] * w[:, j]
        return F.silu(acc.to(x.dtype))

    def forward(self, hidden: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, _ = hidden.shape
        qkv = self.causal_conv_silu(self.in_proj_qkv(hidden))
        z = self.in_proj_z(hidden).reshape(batch, length, self.hv, self.dv)
        b = self.in_proj_b(hidden)
        a = self.in_proj_a(hidden)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(batch, length, self.hk, self.dk)
        k = k.reshape(batch, length, self.hk, self.dk)
        v = v.reshape(batch, length, self.hv, self.dv)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core = chunk_gated_delta_rule(q, k, v, g, beta, valid)
        core = self.norm(core.reshape(-1, self.dv), z.reshape(-1, self.dv))
        return self.out_proj(core.reshape(batch, length, self.value_dim))


def rope_tables(cfg: Qwen35TextConfig, length: int, dtype: torch.dtype, device=None):
    """``(cos, sin)`` ``[length, rotary_dim]`` for text positions ``0..length-1``, computed as
    transformers does (fp32 freqs, ``cat(freqs, freqs)``, cast to the activation dtype)."""
    dim = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = torch.arange(length, dtype=torch.float)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dtype, device=device), emb.sin().to(dtype=dtype, device=device)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dim = cos.shape[-1]
    x_rot, x_pass = x[..., :dim], x[..., dim:]
    return torch.cat((x_rot * cos + _rotate_half(x_rot) * sin, x_pass), dim=-1)


class GatedAttention(nn.Module):
    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(h, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, h, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden.shape
        qg = self.q_proj(hidden).view(batch, length, self.heads, 2 * self.head_dim)
        query, gate = qg[..., : self.head_dim], qg[..., self.head_dim :]
        gate = gate.reshape(batch, length, -1)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden).view(batch, length, self.kv_heads, self.head_dim)).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        query = _apply_rope(query, cos, sin)
        key = _apply_rope(key, cos, sin)
        rep = self.heads // self.kv_heads
        key = key[:, :, None].expand(batch, self.kv_heads, rep, length, self.head_dim).reshape(
            batch, self.heads, length, self.head_dim)
        value = value[:, :, None].expand(batch, self.kv_heads, rep, length, self.head_dim).reshape(
            batch, self.heads, length, self.head_dim)
        scores = (query.float() @ key.float().transpose(-1, -2)) * (self.head_dim**-0.5)
        causal = torch.ones(length, length, dtype=torch.bool, device=hidden.device).triu(1)
        probs = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
        out = (probs @ value.float()).to(hidden.dtype)
        out = out.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(out * torch.sigmoid(gate))


class MLP(nn.Module):
    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DecoderLayer(nn.Module):
    """Pre-norm residual layer: ``h += mixer(norm(h)); h += mlp(norm(h))``. The two token
    mixers are two classes, each with its own ``forward``: a compiled block's graphs are cached
    per ``forward`` code object (and limited in number per code object), so linear and full
    attention layers must not share one."""

    layer_type = ""

    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__()
        self.mlp = MLP(cfg)
        self.input_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = ZeroCenteredRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class LinearAttentionLayer(_DecoderLayer):
    layer_type = "linear_attention"

    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__(cfg)
        self.linear_attn = GatedDeltaNet(cfg)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        del cos, sin
        hidden = hidden + self.linear_attn(self.input_layernorm(hidden), valid)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class FullAttentionLayer(_DecoderLayer):
    layer_type = "full_attention"

    def __init__(self, cfg: Qwen35TextConfig) -> None:
        super().__init__(cfg)
        self.self_attn = GatedAttention(cfg)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        del valid
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), cos, sin)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


def decoder_layer(cfg: Qwen35TextConfig, layer_type: str) -> _DecoderLayer:
    if layer_type == "linear_attention":
        return LinearAttentionLayer(cfg)
    if layer_type == "full_attention":
        return FullAttentionLayer(cfg)
    raise ValueError(f"unknown Qwen3.5 layer type {layer_type!r}")


class Qwen35TextLayers(nn.Module):
    """Decoder layers ``[first, first + count)``: ``forward(hidden [B, L, D], cos, sin)``.
    Parameter names are ``layers.{j}.*`` for layer ``first + j``."""

    def __init__(self, cfg: Qwen35TextConfig, first: int, count: int) -> None:
        super().__init__()
        self.first = int(first)
        self.layers = nn.ModuleList(
            [decoder_layer(cfg, cfg.layer_types[i]) for i in range(first, first + count)]
        )

    def checkpoint_key(self, name: str, prefix: str = "model.language_model.") -> str:
        """Module name -> checkpoint key (``layers.{j}.x`` -> ``...layers.{first + j}.x``)."""
        if name.startswith("layers."):
            _, j, rest = name.split(".", 2)
            return f"{prefix}layers.{self.first + int(j)}.{rest}"
        return prefix + name

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, valid)
        return hidden


def pad_to_chunk(length: int, chunk: int = CHUNK) -> int:
    return max(chunk, -(-int(length) // chunk) * chunk)


__all__ = [
    "CHUNK",
    "FullAttentionLayer",
    "LinearAttentionLayer",
    "GatedAttention",
    "GatedDeltaNet",
    "Qwen35TextConfig",
    "Qwen35TextLayers",
    "chunk_gated_delta_rule",
    "decoder_layer",
    "pad_to_chunk",
    "rope_tables",
    "unit_lower_inverse",
]
