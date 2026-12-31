"""MAGI-2 attention block, torch CPU reference (the numerical oracle of the NKI attention block).

One CFG branch, whole sequence (all CP ranks concatenated), the reference model's math and dtypes:

    qkv = xn @ W_qkv^T, g = xn @ W_g^T              (bf16 linears; per-modality weights on multimodal layers)
    q, k = RMSNorm_fp32(q|k) * (1 + w_q|k)            (eps 1e-6, per head over head_dim)
    q, k = RoPE(q|k) (rotate-half over the first 2 * cos.shape[-1] dims, fp32), then bf16
    a    = softmax([q k^T * d^-1/2 over keys < kv_valid_len, sink_h]) @ v   (fp32 math, bf16 out)
    out  = (a * sigmoid(g)) @ W_o^T                   (bf16)

Token layout is MAGI-2's own: [video | audio | text | pad] with tail padding. ``seg_bounds`` =
(video_end, audio_end, text_end) in rows of the full sequence; rows >= text_end are padding (their
outputs are unspecified and are not compared); keys >= kv_valid_len (= text_end) are masked.
Weights of a single-modality layer are given as 1-element lists.
"""

from __future__ import annotations

import torch

EPS = 1e-6


def _modality_rows(n: int, seg_bounds) -> torch.Tensor:
    """Per-row modality index 0 video / 1 audio / 2 text (pad rows count as text)."""
    v_end, a_end, _ = (int(x) for x in seg_bounds)
    idx = torch.full((n,), 2, dtype=torch.long)
    idx[:v_end] = 0
    idx[v_end:a_end] = 1
    return idx


def _grouped_linear(x: torch.Tensor, weights: list[torch.Tensor], mod: torch.Tensor) -> torch.Tensor:
    if len(weights) == 1:
        return x @ weights[0].t()
    out = torch.empty(x.shape[0], weights[0].shape[0], dtype=x.dtype)
    for m, w in enumerate(weights):
        sel = mod == m
        if sel.any():
            out[sel] = x[sel] @ w.t()
    return out


def _rms_norm(x: torch.Tensor, weights: list[torch.Tensor], mod: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)
    w = torch.stack([wi.float() + 1.0 for wi in weights])  # [M, d]
    wrow = w[mod if len(weights) > 1 else torch.zeros_like(mod)]  # [N, d]
    return xf * wrow[:, None, :]


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1]
    c = torch.cat((cos, cos), -1)[:, None, :]
    s = torch.cat((sin, sin), -1)[:, None, :]
    x1, x2 = x[..., :r], x[..., r:2 * r]
    rot = torch.cat((-x2, x1), -1)
    return torch.cat((x[..., :2 * r] * c + rot * s, x[..., 2 * r:]), -1)


def magi2_attention_block_reference(
    xn: torch.Tensor,  # [N, Dm] bf16
    w_qkv: list[torch.Tensor],  # each [3*Dm, Dm] bf16 (q | k | v rows)
    w_g: list[torch.Tensor],  # each [H, Dm] bf16
    w_o: list[torch.Tensor],  # each [Dm, Dm] bf16
    q_norm: list[torch.Tensor],  # each [d] fp32 (raw checkpoint weight, +1 applied here)
    k_norm: list[torch.Tensor],
    sinks: torch.Tensor,  # [H] fp32
    cos: torch.Tensor,  # [N, r] fp32
    sin: torch.Tensor,  # [N, r] fp32
    seg_bounds,  # (video_end, audio_end, text_end) global rows; kv_valid_len = text_end
    *,
    head_dim: int = 128,
    return_intermediates: bool = False,
):
    n, dm = xn.shape
    h = dm // head_dim
    mod = _modality_rows(n, seg_bounds)
    kv_valid = int(seg_bounds[2])
    qkv = _grouped_linear(xn, w_qkv, mod)
    g = _grouped_linear(xn, w_g, mod)  # [N, H] bf16
    q, k, v = qkv.split(dm, -1)
    q = q.reshape(n, h, head_dim)
    k = k.reshape(n, h, head_dim)
    v = v.reshape(n, h, head_dim)
    q = _rope(_rms_norm(q, q_norm, mod), cos.float(), sin.float()).to(torch.bfloat16)
    k = _rope(_rms_norm(k, k_norm, mod), cos.float(), sin.float()).to(torch.bfloat16)
    scale = head_dim ** -0.5
    qf, kf, vf = q.float()[:, :, :], k[:kv_valid].float(), v[:kv_valid].float()
    a = torch.empty(n, h, head_dim, dtype=torch.bfloat16)
    for q0 in range(0, n, 512):
        s = torch.einsum("qhd,khd->hqk", qf[q0:q0 + 512], kf) * scale
        sk = sinks.float()[:, None, None].expand(-1, s.shape[1], 1)
        p = torch.softmax(torch.cat((s, sk), -1), -1)[..., :kv_valid]
        a[q0:q0 + 512] = torch.einsum("hqk,khd->qhd", p, vf).to(torch.bfloat16)
    o = (a * torch.sigmoid(g)[:, :, None]).reshape(n, dm).to(torch.bfloat16)
    out = _grouped_linear(o, w_o, mod)
    if return_intermediates:
        return out, dict(q=q, k=k, v=v, g=g, a=a, o=o)
    return out


def logit_bound(q_norm: list[torch.Tensor], k_norm: list[torch.Tensor], head_dim: int = 128) -> float:
    """Static bound H_L >= |q.k| * d^-1/2 for RMS-normed q, k (RoPE preserves the norm):
    sqrt(d) * max|1 + w_q| * max|1 + w_k| over all modalities (a query meets keys of every modality)."""
    mq = max(float((w.float() + 1).abs().max()) for w in q_norm)
    mk = max(float((w.float() + 1).abs().max()) for w in k_norm)
    return head_dim ** 0.5 * mq * mk
