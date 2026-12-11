"""Torch CPU reference of MAGI-2 Preview's MLP block: the numerical oracle of the NKI MLP sub-kernels.

``moe_block_ref`` / ``dense_mlp_ref`` compute one rank's rows with the model's math, in the reference
implementation's op order and roundings (vllm-omni ``Magi2MultiHeadMoELayer`` / ``Magi2MLP``): bf16 GEMM outputs,
fp32 routing, the routed experts accumulated in bf16 in flat (head, expert) order. ``expert_f32`` is one routed
expert with the kernel's roundings (the MoE block test's emulation builds on it).

Token layout (giga_contract.md section 1): a rank's rows are contiguous ``[video | audio | text | pad]`` slices of
its branch. ``seg_bounds = (video_end, audio_end, text_end)`` in local row coordinates; rows at or after
``text_end`` are tail pad: they are not routed (no expert work, routed output 0) and the per-modality
weights treat them as text. Modality ids: 0 video, 1 audio, 2 text.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
ROUTE_NORM_EPS = 1e-12


@dataclass(frozen=True)
class MoEDims:
    """Shapes of one MoE layer (defaults: the released checkpoint)."""

    hidden: int = 3072
    heads: int = 12
    experts: int = 256  # per head
    top_k: int = 6
    d_expert: int = 1280
    d_shared: int = 1280
    d_msse: int = 1280
    route_scale: float = 4.9

    @property
    def d_head(self) -> int:
        return self.hidden // self.heads

    @property
    def flat_experts(self) -> int:
        return self.heads * self.experts


@dataclass
class MoEWeights:
    """One MoE layer in checkpoint layouts (``block.layers.<l>.mlp.*``; grouped linears unstacked)."""

    split: torch.Tensor  # [H, H] bf16 (out, in)
    gate: torch.Tensor  # [F, d_head] fp32, F = heads * experts in flat (head, expert) order
    bias: torch.Tensor  # [F] fp32, router.expert_bias_ema (selection only)
    w_gate: torch.Tensor  # [F, d_head, d_expert] bf16
    w_up: torch.Tensor  # [F, d_head, d_expert] bf16
    w_down: torch.Tensor  # [F, d_expert, d_head] bf16
    merge: torch.Tensor  # [H, H] bf16
    shared_fc1: torch.Tensor  # [2 * d_shared, H] bf16, rows interleaved (gate_0, up_0, gate_1, ...)
    shared_fc2: torch.Tensor  # [H, d_shared] bf16
    msse_fc1: torch.Tensor  # [3, 2 * d_msse, H] bf16, interleaved rows, per modality
    msse_fc2: torch.Tensor  # [3, H, d_msse] bf16


@dataclass
class DenseWeights:
    """One dense (multimodal) layer's MLP: ``up_gate_proj`` [3, 2I, H] interleaved, ``down_proj`` [3, H, I]."""

    up_gate: torch.Tensor
    down: torch.Tensor


# ----------------------------------------------------------------------------------------------- pieces


def swiglu7_interleaved(x: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """SwiGLU7 on ``[..., g0, u0, g1, u1, ...]`` (vllm-omni ``SwiGLU7.forward_native``): fp32 math, one cast."""
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.float()
    return swiglu7_pair_f32(x[..., ::2], x[..., 1::2]).to(out_dtype)


def swiglu7_pair_f32(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """min(g, 7) * sigmoid(1.702 min(g, 7)) * (clamp(u, -7, 7) + 1), fp32 in and out."""
    gate = gate.float().clamp(max=SWIGLU_LIMIT)
    up = up.float().clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return gate * torch.sigmoid(SWIGLU_ALPHA * gate) * (up + 1.0)


def row_modality(seg_bounds, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(modality [n] int64 with pad rows as text, valid [n] bool) from (video_end, audio_end, text_end)."""
    video_end, audio_end, text_end = (int(v) for v in seg_bounds)
    assert 0 <= video_end <= audio_end <= text_end <= n_rows, seg_bounds
    rows = torch.arange(n_rows)
    modality = (rows >= video_end).long() + (rows >= audio_end).long()
    return modality, rows < text_end


def grouped_linear(x: torch.Tensor, w: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
    """Per-row-modality ``F.linear`` (``Magi2GroupedLinear`` with a ModalityDispatcher): rows of modality m
    use ``w[m]``; each modality group is one GEMM with a bf16 output, as in the reference."""
    out = x.new_empty(x.shape[0], w.shape[1])
    for m in range(w.shape[0]):
        rows = torch.nonzero(modality == m).flatten()
        if rows.numel():
            out[rows] = F.linear(x[rows], w[m])
    return out


def route(xs: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, dims: MoEDims):
    """Router of ``Magi2MultiHeadMoE._route``: fp32 logits per head, sigmoid scores, top-k on scores + bias
    (sorted, torch.topk tie order), unbiased scores of the chosen experts, L1-normalised, times route_scale.

    xs: [T, heads, d_head] (split_linear output, bf16). Returns probs [heads, T, k] fp32, idx [heads, T, k]
    int64 (expert id within the head).
    """
    h, e, d = dims.heads, dims.experts, dims.d_head
    x_route = xs.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
    logits = torch.einsum("hsd,hed->hse", x_route, gate.view(h, e, d).float())
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores + bias.view(h, 1, e).float(), dims.top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, idx), p=1, dim=-1, eps=ROUTE_NORM_EPS)
    return probs * dims.route_scale, idx


def routed_experts_ref(xs, probs, idx, w: MoEWeights, dims: MoEDims, valid=None) -> torch.Tensor:
    """Routed experts of one rank's rows, the reference way (``global_sort_routes`` + ``torch_mh_moe_forward``):
    flat-expert order, stable token order within an expert, bf16 GEMM outputs, bf16 weight multiply, bf16
    index_add. Rows with ``valid`` False are not routed. xs [T, heads, d_head] bf16 -> [T, heads, d_head]."""
    T = xs.shape[0]
    rows = torch.arange(T) if valid is None else torch.nonzero(valid).flatten()
    probs, idx = probs[:, rows], idx[:, rows]
    flat = (idx + torch.arange(dims.heads).view(-1, 1, 1) * dims.experts).reshape(-1)
    tokens = rows.view(1, -1, 1).expand(dims.heads, -1, dims.top_k).reshape(-1)
    order = flat.argsort(stable=True)
    flat_sorted, tok_sorted, p_sorted = flat[order], tokens[order], probs.reshape(-1)[order].float()
    out = torch.zeros_like(xs)
    bounds = torch.searchsorted(flat_sorted, torch.arange(dims.flat_experts + 1))
    for fe in range(dims.flat_experts):
        b, e = int(bounds[fe]), int(bounds[fe + 1])
        if b == e:
            continue
        head = fe // dims.experts
        tok = tok_sorted[b:e]
        x = xs.index_select(0, tok)[:, head]
        hid = swiglu7_pair_f32(x @ w.w_gate[fe], x @ w.w_up[fe]).to(xs.dtype)
        y = (hid @ w.w_down[fe]) * p_sorted[b:e, None].to(xs.dtype)
        out[:, head].index_add_(0, tok, y)
    return out


# ------------------------------------------------------------------------------------- reference level


def moe_block_ref(xn: torch.Tensor, w: MoEWeights, seg_bounds, dims: MoEDims) -> torch.Tensor:
    """One rank's MoE MLP block (layers 2-37) the reference way: xn [T, H] bf16 (normed) -> y [T, H] bf16 =
    merge_linear(routed) + (shared_fc2(.) + msse_fc2(.)), bf16 adds in that order."""
    T = xn.shape[0]
    modality, valid = row_modality(seg_bounds, T)
    xs = F.linear(xn, w.split).view(T, dims.heads, dims.d_head)
    probs, idx = route(xs, w.gate, w.bias, dims)
    routed = routed_experts_ref(xs, probs, idx, w, dims, valid).reshape(T, dims.hidden)
    shared = F.linear(swiglu7_interleaved(F.linear(xn, w.shared_fc1)), w.shared_fc2)
    msse = grouped_linear(swiglu7_interleaved(grouped_linear(xn, w.msse_fc1, modality)), w.msse_fc2, modality)
    return F.linear(routed, w.merge) + (shared + msse)


def dense_mlp_ref(xn: torch.Tensor, w: DenseWeights, seg_bounds) -> torch.Tensor:
    """Dense multimodal MLP (layers 0, 1, 38, 39) without its pre_norm: per-row-modality SwiGLU7."""
    modality, _ = row_modality(seg_bounds, xn.shape[0])
    return grouped_linear(swiglu7_interleaved(grouped_linear(xn, w.up_gate, modality)), w.down, modality)


# ------------------------------------------------------------------------------------------- kernel level


def expert_f32(x: torch.Tensor, fe: int, w: MoEWeights) -> torch.Tensor:
    """One routed expert the kernel's way: bf16 operands, fp32 accumulation, SwiGLU7 on the fp32 GEMM
    outputs, bf16 hidden, fp32 down-projection output. x [n, d_head] bf16 -> [n, d_head] fp32."""
    xf = x.float()
    hid = swiglu7_pair_f32(xf @ w.w_gate[fe].float(), xf @ w.w_up[fe].float()).to(torch.bfloat16)
    return hid.float() @ w.w_down[fe].float()


# ------------------------------------------------------------------------------------------- weights


def random_moe_weights(dims: MoEDims, seed: int = 0, bias_std: float = 0.1) -> MoEWeights:
    """Synthetic weights at checkpoint-like scales (unit tests)."""
    g = torch.Generator().manual_seed(seed)
    H, F_, d, I = dims.hidden, dims.flat_experts, dims.d_head, dims.d_expert

    def rnd(*shape, scale, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    return MoEWeights(
        split=rnd(H, H, scale=H ** -0.5),
        gate=rnd(F_, d, scale=d ** -0.5 * 2.0, dtype=torch.float32),
        bias=rnd(F_, scale=bias_std, dtype=torch.float32),
        w_gate=rnd(F_, d, I, scale=d ** -0.5),
        w_up=rnd(F_, d, I, scale=d ** -0.5),
        w_down=rnd(F_, I, d, scale=I ** -0.5),
        merge=rnd(H, H, scale=H ** -0.5),
        shared_fc1=rnd(2 * dims.d_shared, H, scale=H ** -0.5),
        shared_fc2=rnd(H, dims.d_shared, scale=dims.d_shared ** -0.5),
        msse_fc1=rnd(3, 2 * dims.d_msse, H, scale=H ** -0.5),
        msse_fc2=rnd(3, H, dims.d_msse, scale=dims.d_msse ** -0.5),
    )
