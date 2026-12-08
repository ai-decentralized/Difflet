"""Torch CPU reference of MAGI-2 Preview's MLP block: the numerical oracle of the NKI MLP sub-kernels.

Two levels, both on CPU tensors:

* ``moe_block_ref`` / ``dense_mlp_ref`` compute one rank's rows with the model's math, in the reference
  implementation's op order and roundings (vllm-omni ``Magi2MultiHeadMoELayer`` / ``Magi2MLP``): bf16 GEMM
  outputs, fp32 routing, the routed experts accumulated in bf16 in flat (head, expert) order.
* ``moe_block_ep_sim`` runs the kernel's algorithm over all EP ranks: routing at the sender, head-slice
  dispatch to the ranks that own the head's experts, fp32 accumulation of a row's local experts on the
  owner, bf16 partials sent back, partials summed in fp32 at the sender, then merge + shared + modality
  shared expert in one fp32 chain. It is the parity target of the kernels (same roundings as the kernel
  up to fp32 summation order) and is itself checked against ``moe_block_ref``.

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
    """Shapes of one MoE layer and its EP layout (defaults: the released checkpoint on 32 ranks)."""

    hidden: int = 3072
    heads: int = 12
    experts: int = 256  # per head
    top_k: int = 6
    d_expert: int = 1280
    d_shared: int = 1280
    d_msse: int = 1280
    ranks: int = 32
    route_scale: float = 4.9

    @property
    def d_head(self) -> int:
        return self.hidden // self.heads

    @property
    def flat_experts(self) -> int:
        return self.heads * self.experts

    @property
    def local_experts(self) -> int:
        assert self.flat_experts % self.ranks == 0
        return self.flat_experts // self.ranks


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


# ------------------------------------------------------------------------------------ EP / kernel level


@dataclass(frozen=True)
class Placement:
    """Which flat experts each EP rank owns: ``experts[r]`` = the rank's local experts (flat ids, local slot
    order). Every rank receives the full head slices of the heads it owns experts of (dense head-slice
    dispatch), so the comm volume depends only on ``heads_of(r)``."""

    experts: torch.Tensor  # [R, L] int64

    @staticmethod
    def contiguous(dims: MoEDims) -> "Placement":
        return Placement(torch.arange(dims.flat_experts).view(dims.ranks, dims.local_experts))

    def heads_of(self, r: int, dims: MoEDims) -> list[int]:
        return sorted(set((self.experts[r] // dims.experts).tolist()))

    def owners_of(self, head: int, dims: MoEDims) -> list[int]:
        return [r for r in range(self.experts.shape[0]) if head in self.heads_of(r, dims)]


def expert_f32(x: torch.Tensor, fe: int, w: MoEWeights) -> torch.Tensor:
    """One routed expert the kernel's way: bf16 operands, fp32 accumulation, SwiGLU7 on the fp32 GEMM
    outputs, bf16 hidden, fp32 down-projection output. x [n, d_head] bf16 -> [n, d_head] fp32."""
    xf = x.float()
    hid = swiglu7_pair_f32(xf @ w.w_gate[fe].float(), xf @ w.w_up[fe].float()).to(torch.bfloat16)
    return hid.float() @ w.w_down[fe].float()


def moe_block_ep_sim(xn: torch.Tensor, seg_bounds: torch.Tensor, w: MoEWeights, dims: MoEDims,
                     placement: Placement | None = None, return_routing: bool = False):
    """The MoE block over all EP ranks with the kernel's algorithm. xn [R, S, H] bf16 (rank r's rows),
    seg_bounds [R, 3] -> y [R, S, H] bf16.

    1. sender s: xs = split_linear(xn_s) (bf16), routing of its valid rows (fp32, as ``route``);
    2. dispatch: s sends xs_s[:, h] and the (expert, weight) picks of head h to every owner rank of h;
    3. owner r: for each of its experts, the rows that picked it; out_r[s, t, h] = sum over r's picks of
       weight * expert(x) in fp32; partial_r = bf16(out_r) goes back to the sender;
    4. sender s: routed[t, h] = bf16(sum over owners of h of the partials, fp32);
    5. y = bf16(routed @ merge^T + h_sh @ shared_fc2^T + h_ms @ msse_fc2[m]^T) in one fp32 chain, where
       h_sh / h_ms are SwiGLU7 of the fp32 fc1 outputs, rounded to bf16.
    """
    placement = placement or Placement.contiguous(dims)
    R, S, H = xn.shape
    assert R == dims.ranks and H == dims.hidden
    k, heads, d = dims.top_k, dims.heads, dims.d_head
    xs_all, picks = [], []
    for s in range(R):
        _, valid = row_modality(seg_bounds[s], S)
        xs = F.linear(xn[s], w.split).view(S, heads, d)
        probs, idx = route(xs, w.gate, w.bias, dims)
        probs = torch.where(valid.view(1, S, 1), probs, torch.zeros_like(probs))
        idx = torch.where(valid.view(1, S, 1), idx, torch.full_like(idx, -1))  # -1: not routed
        xs_all.append(xs)
        picks.append((probs, idx))
    xs_all = torch.stack(xs_all)  # [R, S, heads, d]
    probs_all = torch.stack([p for p, _ in picks])  # [R, heads, S, k]
    idx_all = torch.stack([i for _, i in picks])
    routed = torch.zeros(R, S, heads, d, dtype=torch.float32)
    for r in range(R):
        part = torch.zeros(R, S, heads, d, dtype=torch.float32)
        for fe in placement.experts[r].tolist():
            h, e = divmod(fe, dims.experts)
            hit = idx_all[:, h] == e  # [R, S, k]; at most one pick per (row, head) is e
            src, tok, slot = torch.nonzero(hit, as_tuple=True)
            if src.numel() == 0:
                continue
            y = expert_f32(xs_all[src, tok, h], fe, w)
            part[src, tok, h] += probs_all[src, h, tok, slot].unsqueeze(-1) * y
        routed += part.to(torch.bfloat16).float()  # owner r's bf16 partials, summed in fp32 at the sender
    routed = routed.to(torch.bfloat16).view(R, S, H)
    out = torch.empty_like(xn)
    for s in range(R):
        modality, _ = row_modality(seg_bounds[s], S)
        x = xn[s].float()
        h_sh = swiglu7_interleaved(x @ w.shared_fc1.float().T, torch.bfloat16)
        acc = routed[s].float() @ w.merge.float().T + h_sh.float() @ w.shared_fc2.float().T
        for m in range(3):
            rows = torch.nonzero(modality == m).flatten()
            if rows.numel():
                h_ms = swiglu7_interleaved(x[rows] @ w.msse_fc1[m].float().T, torch.bfloat16)
                acc[rows] += h_ms.float() @ w.msse_fc2[m].float().T
        out[s] = acc.to(torch.bfloat16)
    if return_routing:
        return out, (probs_all, idx_all)
    return out


def moe_block_kernel_emul(xn: torch.Tensor, row_mod: torch.Tensor, w: MoEWeights, dims: MoEDims,
                          experts_of=None) -> torch.Tensor:
    """One sender rank's rows through the NKI block's algorithm and roundings (ops_impl/magi2_moe_block.py):
    xs = bf16(xn split^T); fp32 routing, bf16 routing weights (0 on pad rows, row_mod 3); per owner rank: fp32 sum
    over its experts of w * expert_f32(x) -> bf16 partial; routed = bf16(fp32 sum of the partials); fc1 outputs
    rounded to bf16, SwiGLU7 in fp32 -> bf16, modality hidden masked per row; y = bf16(one fp32 chain of merge +
    shared fc2 + modality fc2). experts_of(r) -> flat ids of owner r (default contiguous). xn [S, H] bf16,
    row_mod [S] or [S, 1] int (0 video, 1 audio, 2 text, 3 pad) -> y [S, H] bf16."""
    bf = torch.bfloat16
    S, H, E, d = xn.shape[0], dims.hidden, dims.experts, dims.d_head
    mod = row_mod.reshape(-1).long()
    valid = (mod < 3).float()
    xs = (xn.float() @ w.split.float().T).to(bf)
    sc = torch.sigmoid(torch.einsum("thd,hed->the", xs.float().view(S, dims.heads, d),
                                    w.gate.float().view(dims.heads, E, d)))
    sel = sc + w.bias.float().view(dims.heads, E)
    thr = sel.topk(dims.top_k, dim=-1).values[..., -1:]
    wsel = torch.where(sel >= thr, sc, torch.zeros_like(sc))
    wn = wsel * (1.0 / wsel.sum(-1, keepdim=True).clamp(min=ROUTE_NORM_EPS)) * valid.view(S, 1, 1)
    wts = (wn * dims.route_scale).to(bf).float().reshape(S, -1)
    if experts_of is None:
        experts_of = lambda r: range(dims.local_experts * r, dims.local_experts * (r + 1))  # noqa: E731
    routed = torch.zeros(S, H)
    for r in range(dims.ranks):
        part = torch.zeros(S, H)
        for fe in experts_of(r):
            rows = torch.nonzero(wts[:, fe] != 0).flatten()
            if rows.numel():
                h = fe // E
                y = expert_f32(xs[rows, h * d:(h + 1) * d], fe, w)
                part[rows, h * d:(h + 1) * d] += wts[rows, fe].view(-1, 1) * y
        routed += part.to(bf).float()
    routed = routed.to(bf)
    x = xn.float()

    def hid(fc1):
        return swiglu7_interleaved((x @ fc1.float().T).to(bf).float(), bf)

    acc = routed.float() @ w.merge.float().T + hid(w.shared_fc1).float() @ w.shared_fc2.float().T
    for m in range(3):
        acc += (hid(w.msse_fc1[m]).float() * (mod == m).float().view(-1, 1)) @ w.msse_fc2[m].float().T
    return acc.to(bf)


def route_kernel_emul(xn: torch.Tensor, row_mod: torch.Tensor, w: MoEWeights, dims: MoEDims):
    """The NKI router's math: (xs [S, H] bf16, wts [S, flat] fp32 holding bf16 values, 0 for unselected experts and
    pad rows)."""
    bf = torch.bfloat16
    S, E, d = xn.shape[0], dims.experts, dims.d_head
    valid = (row_mod.reshape(-1).long() < 3).float()
    xs = (xn.float() @ w.split.float().T).to(bf)
    sc = torch.sigmoid(torch.einsum("thd,hed->the", xs.float().view(S, dims.heads, d),
                                    w.gate.float().view(dims.heads, E, d)))
    sel = sc + w.bias.float().view(dims.heads, E)
    thr = sel.topk(dims.top_k, dim=-1).values[..., -1:]
    wsel = torch.where(sel >= thr, sc, torch.zeros_like(sc))
    wn = wsel * (1.0 / wsel.sum(-1, keepdim=True).clamp(min=ROUTE_NORM_EPS)) * valid.view(S, 1, 1)
    return xs, (wn * dims.route_scale).to(bf).float().reshape(S, -1)


def dense_tail_emul(xn: torch.Tensor, row_mod: torch.Tensor, routed: torch.Tensor, w: MoEWeights) -> torch.Tensor:
    """y = bf16(routed merge^T + shared(xn) + msse_m(xn)) the kernels' way (fc1 outputs bf16, SwiGLU7 fp32 -> bf16,
    one fp32 chain)."""
    bf = torch.bfloat16
    mod = row_mod.reshape(-1).long()
    x = xn.float()

    def hid(fc1):
        return swiglu7_interleaved((x @ fc1.float().T).to(bf).float(), bf)

    acc = routed.float() @ w.merge.float().T + hid(w.shared_fc1).float() @ w.shared_fc2.float().T
    for m in range(3):
        acc += (hid(w.msse_fc1[m]).float() * (mod == m).float().view(-1, 1)) @ w.msse_fc2[m].float().T
    return acc.to(bf)


def moe_block_y_emul(xn: torch.Tensor, row_mod: torch.Tensor, w: MoEWeights, dims: MoEDims,
                     return_routed: bool = False):
    """One sender rank's rows through the design-Y block's algorithm and roundings (ops_impl/magi2_moe_fast.py):
    routing as the NKI router; owner rank r (contiguous placement): bf16(fp32 sum over r's experts of
    w * bf16(expert_f32(x))); chip c (ranks 4c..4c+3): bf16(fp32 sum of its owners' partials) (the reduce_scatter);
    routed = bf16(fp32 sum of the chips' partials of each head); dense tail as the kernels."""
    bf = torch.bfloat16
    S, H, E, d, L = xn.shape[0], dims.hidden, dims.experts, dims.d_head, dims.local_experts
    xs, wts = route_kernel_emul(xn, row_mod, w, dims)
    chips = torch.zeros(dims.ranks // 4, S, H)
    for r in range(dims.ranks):
        part = torch.zeros(S, H)
        for fe in range(L * r, L * (r + 1)):
            rows = torch.nonzero(wts[:, fe] != 0).flatten()
            if rows.numel():
                h = fe // E
                ys = expert_f32(xs[rows, h * d:(h + 1) * d], fe, w).to(bf).float()
                part[rows, h * d:(h + 1) * d] += wts[rows, fe].view(-1, 1) * ys
        chips[r // 4] += part.to(bf).float()
    routed = chips.to(bf).float().sum(0).to(bf)
    y = dense_tail_emul(xn, row_mod, routed, w)
    return (y, routed) if return_routed else y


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


def load_moe_weights(layer: int, ckpt_dir: str | None = None) -> MoEWeights:
    """The real layer's MoE weights from the safetensors checkpoint (CPU, ~6.5 GB a layer)."""
    import json
    import os

    from safetensors import safe_open

    ckpt_dir = ckpt_dir or os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "preview")
    index = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    p = f"block.layers.{layer}.mlp."

    def get(name):
        with safe_open(os.path.join(ckpt_dir, index[p + name]), "pt") as f:
            return f.get_tensor(p + name)

    H = 3072
    return MoEWeights(
        split=get("split_linear.weight"),
        gate=get("moe_mlp.gate").float(),
        bias=get("moe_mlp.router.expert_bias_ema").float(),
        w_gate=get("moe_mlp.W_gate"),
        w_up=get("moe_mlp.W_up"),
        w_down=get("moe_mlp.W_down"),
        merge=get("merge_linear.weight"),
        shared_fc1=get("shared_expert_fc1.weight"),
        shared_fc2=get("shared_expert_fc2.weight"),
        msse_fc1=get("modality_specific_shared_expert_fc1.weight").view(3, -1, H),
        msse_fc2=get("modality_specific_shared_expert_fc2.weight").view(3, H, -1),
    )


def load_dense_weights(layer: int, ckpt_dir: str | None = None) -> DenseWeights:
    import json
    import os

    from safetensors import safe_open

    ckpt_dir = ckpt_dir or os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "preview")
    index = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    p = f"block.layers.{layer}.mlp."

    def get(name):
        with safe_open(os.path.join(ckpt_dir, index[p + name]), "pt") as f:
            return f.get_tensor(p + name)

    H = 3072
    return DenseWeights(up_gate=get("up_gate_proj.weight").view(3, -1, H), down=get("down_proj.weight").view(3, H, -1))
