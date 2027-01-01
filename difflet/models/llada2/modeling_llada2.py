"""LLaDA2.0 MoE (inclusionAI/LLaDA2.0-mini) for block-diffusion decoding with static shapes.

Numerics follow the checkpoint's own modeling_llada2_moe.py: bf16 linears, RMSNorm statistics in
fp32, RoPE tables in fp32 cast to the model dtype, router in fp32, routed expert outputs combined in
fp32, residual adds in the model dtype.

Every forward has the same shapes: R request rows x T tokens (T = the block size) against a
per-row KV cache of S_max slots. A row covers absolute positions start_r + [0, T): a block of its
prompt (prefill), a denoising step of its current block, or the commit pass of a finished block.
Its K/V are written with a one-hot selector (cache = cache * keep + W @ k, no indexed store), and
it attends to keys [0, start_r + T) of its own cache row, passed to difflet.ops.attention as a key
mask (default) or as per-query bounds. So one compiled graph per (R, T, S_max) serves every request
mix.

Tensor/expert parallelism over the TP group: attention split by heads (TP must divide the KV
heads), routed experts split into contiguous groups, dense MLPs and the shared expert split by
intermediate size; partial outputs are summed across ranks in fp32. Embeddings, norms, router and
LM head are replicated. The LM head reduces on the device to (logsumexp, top-k logits, top-k ids).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from difflet import ops

from .config import LLaDA2Config


def _reduce_fp32(t: torch.Tensor) -> torch.Tensor:
    """Sum a rank-local partial output over the TP group in fp32; returned in t's dtype."""
    if ops.get_tp_size() == 1:
        return t
    return ops.reduce_tp(t.float()).to(t.dtype)


class RMSNorm(nn.Module):
    """HF LLaDA2 RMSNorm: fp32 statistics, the affine applied in the input dtype."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


def rope_tables(pos, inv_freq, dtype):
    """pos: (R, T) int64 absolute positions. Returns cos, sin of shape (R, T, rotary_dim)."""
    freqs = pos.float().unsqueeze(-1) * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: (R, H, T, D); rotates the first rotary_dim channels (rotate-half, as HF LLaDA2)."""
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    x1, x2 = xr[..., : rd // 2], xr[..., rd // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    return torch.cat([xr * cos + rot * sin, xp], dim=-1)


def key_bounds(bound_max, r: int, h: int, t: int):
    """bound_max (R,) one key bound per row, or (R, T) one per query -> int (R * h, T, 1)."""
    bmax = bound_max.view(r, 1, -1, 1) if bound_max.dim() == 2 else bound_max.view(r, 1, 1, 1)
    return bmax.expand(r, h, t, 1).reshape(r * h, t, 1)


def key_mask(bound_max, r: int, h: int, t: int, s: int):
    """The same key range as key_bounds, as a bool mask (R * h, T, S): query i of row r sees keys
    j < bound. Passing this instead of the bounds keeps ops.attention on its masked-SDPA path."""
    return torch.arange(s, device=bound_max.device).view(1, 1, s) < key_bounds(bound_max, r, h, t)


class Attention(nn.Module):
    def __init__(self, cfg: LLaDA2Config, tp: int):
        super().__init__()
        if cfg.num_key_value_heads % tp:
            raise ValueError(f"TP degree {tp} must divide {cfg.num_key_value_heads} KV heads")
        self.hq = cfg.num_attention_heads // tp
        self.hkv = cfg.num_key_value_heads // tp
        self.d = cfg.head_dim
        h = cfg.hidden_size
        self.qkv = nn.Linear(h, (self.hq + 2 * self.hkv) * self.d, bias=False)
        self.dense = nn.Linear(self.hq * self.d, h, bias=False)
        self.q_norm = RMSNorm(self.d, cfg.rms_norm_eps) if cfg.use_qk_norm else None
        self.k_norm = RMSNorm(self.d, cfg.rms_norm_eps) if cfg.use_qk_norm else None
        self.scale = self.d**-0.5

    def forward(self, x, cos, sin, cache_k, cache_v, wsel, keep, bound_max, key_mask=None):
        r, t = x.shape[0], x.shape[1]
        # transpose first, then split the heads (split-then-transpose miscompiled on Trn1 XLA)
        qkv = self.qkv(x).view(r, t, self.hq + 2 * self.hkv, self.d).transpose(1, 2)
        q, k, v = qkv.split([self.hq, self.hkv, self.hkv], dim=1)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        # (R, 1, S, T) @ (R, Hkv, T, D) -> (R, Hkv, S, D): exactly one 1.0 * k term per written slot
        cache_k.copy_(cache_k * keep + torch.matmul(wsel, k))
        cache_v.copy_(cache_v * keep + torch.matmul(wsel, v))
        rep = self.hq // self.hkv
        kk = cache_k.repeat_interleave(rep, dim=1) if rep > 1 else cache_k
        vv = cache_v.repeat_interleave(rep, dim=1) if rep > 1 else cache_v
        s = kk.shape[2]
        qq, kk, vv = (
            q.reshape(r * self.hq, t, self.d),
            kk.reshape(r * self.hq, s, self.d),
            vv.reshape(r * self.hq, s, self.d),
        )
        if (
            key_mask is not None
        ):  # (R * Hq, T, S) bool, built once per forward (LLaDA2Model.key_mask)
            o = ops.attention(
                qq,
                kk,
                vv,
                scale=self.scale,
                attention_mask=key_mask,
                tp_q=True,
                tp_k=True,
                tp_out=False,
            )
        else:
            bmax = key_bounds(bound_max, r, self.hq, t)
            o = ops.attention(
                qq,
                kk,
                vv,
                scale=self.scale,
                bound_min=torch.zeros_like(bmax),
                bound_max=bmax,
                tp_q=True,
                tp_k=True,
                tp_out=False,
            )
        o = o.view(r, self.hq, t, self.d).transpose(1, 2).reshape(r, t, self.hq * self.d)
        return _reduce_fp32(self.dense(o))


class DenseMLP(nn.Module):
    def __init__(self, hidden: int, inter_local: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter_local, bias=False)
        self.up_proj = nn.Linear(hidden, inter_local, bias=False)
        self.down_proj = nn.Linear(inter_local, hidden, bias=False)

    def forward(self, x):
        """Rank-local partial output; the caller reduces it."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, cfg: LLaDA2Config, rank: int, tp: int):
        super().__init__()
        e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        if e % tp:
            raise ValueError("TP degree must divide the number of experts")
        self.cfg = cfg
        self.e_local = e // tp
        self.e0 = rank * self.e_local
        self.gate_weight = nn.Parameter(torch.empty(e, h))
        self.expert_bias = nn.Parameter(torch.empty(e))
        self.w_gate = nn.Parameter(torch.empty(self.e_local, i, h))
        self.w_up = nn.Parameter(torch.empty(self.e_local, i, h))
        self.w_down = nn.Parameter(torch.empty(self.e_local, h, i))
        shared = i * cfg.num_shared_experts
        if shared % tp:
            raise ValueError("TP degree must divide the shared-expert intermediate size")
        self.shared = DenseMLP(h, shared // tp) if cfg.num_shared_experts else None
        self.prepared = None  # backend kernel layout of the experts (ops.moe_prepare), if any

    def prepare_kernel(self) -> bool:
        """Build the backend's kernel layout of this rank's experts (neuron: nkilib moe_tkg)."""
        self.prepared = ops.moe_prepare(self.w_gate, self.w_up, self.w_down, expert_offset=self.e0)
        return self.prepared is not None

    def route(self, x):
        """x: (N, H). Top-k expert ids (N, K) and fp32 weights (N, K), as LLaDA2MoeGate."""
        c = self.cfg
        logits = F.linear(x.float(), self.gate_weight.float())
        n = logits.shape[0]
        scores = torch.sigmoid(logits)
        s = scores + self.expert_bias.float()
        group_scores = s.view(n, c.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=c.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1).expand(n, c.n_group, c.num_experts // c.n_group).reshape(n, -1)
        )
        masked = s.masked_fill(~score_mask.bool(), torch.finfo(s.dtype).min)
        _, idx = torch.topk(masked, k=c.num_experts_per_tok, dim=-1)
        w = torch.gather(scores, 1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        return idx, w * c.routed_scaling_factor

    def forward(self, x):
        h = x.reshape(-1, x.shape[-1])  # all R * T tokens
        idx, w = self.route(h)
        part = ops.moe_experts(
            h,
            idx,
            w,
            self.w_gate,
            self.w_up,
            self.w_down,
            expert_offset=self.e0,
            num_experts=self.cfg.num_experts,
            prepared=self.prepared,
        )
        if ops.get_tp_size() > 1:
            part = ops.reduce_tp(part)
        y = part.to(x.dtype)
        if self.shared is not None:
            y = y + _reduce_fp32(self.shared(h))
        return y.view(x.shape)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: LLaDA2Config, layer_idx: int, rank: int, tp: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attention = Attention(cfg, tp)
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        if self.is_moe:
            self.mlp = MoE(cfg, rank, tp)
        else:
            if cfg.intermediate_size % tp:
                raise ValueError("TP degree must divide intermediate_size")
            self.mlp = DenseMLP(cfg.hidden_size, cfg.intermediate_size // tp)

    def forward(self, x, cos, sin, ck, cv, wsel, keep, bound_max, key_mask=None):
        x = x + self.attention(
            self.input_layernorm(x), cos, sin, ck, cv, wsel, keep, bound_max, key_mask
        )
        h = self.post_attention_layernorm(x)
        y = self.mlp(h) if self.is_moe else _reduce_fp32(self.mlp(h))
        return x + y


class KVCache:
    """Per layer (R, Hkv_local, S_max, D) K and V, one cache row per request slot."""

    def __init__(self, n_layers, n_kv_local, s_max, head_dim, dtype, device, rows):
        shape = (rows, n_kv_local, s_max, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.s_max, self.rows = s_max, rows


class LLaDA2Model(nn.Module):
    def __init__(self, cfg: LLaDA2Config, rank: int = 0, tp: int = 1, n_layers: int | None = None):
        super().__init__()
        self.cfg, self.rank, self.tp = cfg, rank, tp
        # "mask": a bool key mask built once per forward -> ops.attention's masked SDPA.
        # "bounds": per-query key bounds -> on neuron the bounded attention_cte kernel.
        # Per forward on Trn2, TP 4, block 32: 12 rows x cache 2048 113.4 ms (mask), 121.5 ms
        # (bounds); 8 x 1024 76.8 ms and 76.1 ms.
        self.attention_mode = "mask"
        self.n_layers = n_layers or cfg.num_hidden_layers
        self.embed = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size))
        self.layers = nn.ModuleList([DecoderLayer(cfg, i, rank, tp) for i in range(self.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size))
        rd = cfg.rotary_dim
        # same formula and dtype path as transformers' default RoPE init (on the CPU, in fp32)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.int64).float() / rd))
        self.register_buffer("inv_freq", inv, persistent=False)

    def prepare_moe_kernels(self) -> bool:
        """ops.moe_prepare on every MoE layer; True if the backend has a kernel for it."""
        got = [layer.mlp.prepare_kernel() for layer in self.layers if layer.is_moe]
        return bool(got) and all(got)

    def new_cache(self, s_max: int, rows: int) -> KVCache:
        a = self.layers[0].attention
        return KVCache(self.n_layers, a.hkv, s_max, a.d, self.embed.dtype, self.embed.device, rows)

    @torch.no_grad()
    def forward(self, ids, pos, cache: KVCache, wsel, keep, bound_max, topk: int = 8):
        """ids, pos: (R, T) int64; wsel (R, 1, S_max, T) and keep (R, 1, S_max, 1) in the model
        dtype (one-hot K/V write); bound_max int32: (R,) = start_r + T (every query of a row
        attends to keys [0, start_r + T)) or (R, T) per query. Returns fp32 logsumexp (R, T),
        top-k logits (R, T, k) and int64 top-k ids (R, T, k)."""
        r, t = ids.shape
        x = F.embedding(ids, self.embed)
        cos, sin = rope_tables(pos, self.inv_freq, x.dtype)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # broadcast over heads
        km = None
        if self.attention_mode == "mask":
            hq = self.cfg.num_attention_heads // self.tp
            km = key_mask(bound_max, r, hq, t, cache.k[0].shape[2])
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache.k[i], cache.v[i], wsel, keep, bound_max, km)
        x = self.norm(x)
        logits = F.linear(x.reshape(-1, x.shape[-1]), self.lm_head).float()
        top_l, top_i = torch.topk(logits, topk, dim=-1)
        lse = torch.logsumexp(logits, dim=-1)
        return lse.view(r, t), top_l.view(r, t, -1), top_i.view(r, t, -1)
