"""Bit-exact fast path for the LTX-2.0 DiT, under either generation profile.

Attention and feed-forward calls are the ones the stock module issues, on the same shapes. What
changes is the work between them, and work repeated across denoising steps:

- ``DIFFLET_LTX2_MOD_BROADCAST``: a request's tokens share one timestep, so the AdaLN values are
  kept once per batch row instead of once per token.
- ``DIFFLET_LTX2_TEXT_CACHE``: text keys and values depend only on the prompt; compute them once
  per request.
- ``DIFFLET_LTX2_FUSED_ROPE``: rotary tables are built once per request, in BF16, and applied by
  one Triton kernel.
- ``DIFFLET_LTX2_FUSED_MOD``: modulation and gated residuals are one Triton kernel each. Needs
  ``MOD_BROADCAST``.
- ``DIFFLET_LTX2_FUSED_NORM``: a residual, the RMSNorm after it and that norm's modulations are one
  kernel; so are the query/key norm and rotary. Needs ``FUSED_MOD`` and ``FUSED_ROPE``.
- ``DIFFLET_LTX2_PACKED_QKV``: projections that share an input are one GEMM.
- ``DIFFLET_LTX2_CUDAGRAPH``: replay the transformer body as a CUDA graph. Needs
  ``MOD_BROADCAST``, ``TEXT_CACHE`` and ``FUSED_ROPE``, which make its inputs static.

The Triton kernels round to BF16 at every point the separate PyTorch kernels do. Intermediate
rounding is integer arithmetic (``_round_bf16``): Triton can fold a BF16 round trip written as
two casts, which skips the rounding. A product of two BF16 values is exact in FP32, so
contraction into an FMA cannot change a result.

``DIFFLET_LTX2_OPT=0`` turns everything off and leaves the stock path untouched.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

_OFF = {"0", "false", "no", "off"}


def opt_enabled() -> bool:
    return os.environ.get("DIFFLET_LTX2_OPT", "1").strip().lower() not in _OFF


def sub_enabled(name: str) -> bool:
    return opt_enabled() and os.environ.get(name, "1").strip().lower() not in _OFF


if HAS_TRITON:

    @triton.jit
    def _round_bf16(x):
        """FP32 ``x`` rounded to the nearest BF16 value, ties to even, still in FP32."""
        bits = x.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _load_residual(h_ptr, u_ptr, gate_ptr, at, mod, RES: tl.constexpr):
        """FP32 view of ``h``, ``h + u`` or ``h + u * gate`` with the stock BF16 roundings."""
        h = tl.load(h_ptr + at).to(tl.float32)
        if RES > 0:
            u = tl.load(u_ptr + at).to(tl.float32)
            if RES == 2:
                u = _round_bf16(u * tl.load(gate_ptr + mod).to(tl.float32))
            h = _round_bf16(h + u)
        return h

    @triton.jit
    def _rms_rstd(
        h_ptr, u_ptr, gate_ptr, row, mod_row, eps,
        D: tl.constexpr, RES: tl.constexpr, MEAN: tl.constexpr,
    ):
        """``rsqrt(mean(h * h) + eps)`` in the summation order of the stock norm's CUDA kernel.

        ``MEAN`` selects ``h.float().pow(2).mean(-1)``, as Diffusers' RMSNorm computes it: 32
        lanes, each with four accumulators over every 128 elements, joined left to right and
        folded over lanes 16..1. Otherwise it is ``F.rms_norm``:
        ``vectorized_layer_norm_kernel`` runs 128 threads (4 warps). Each takes four neighbouring
        elements of every 512 and adds their squares in order; lanes then fold 16..1 and warps
        2..1, which is also how ``tl.sum`` folds a (128,) tensor when ``num_warps=4``. FP32
        addition is not associative, so another order changes some BF16 results.
        """
        if MEAN:
            sums = tl.zeros((128,), tl.float32)
            for chunk in tl.static_range(D // 128):
                at = chunk * 128 + tl.arange(0, 128)
                h = _load_residual(h_ptr, u_ptr, gate_ptr, row * D + at, mod_row * D + at, RES)
                sums = sums + h * h
            even, odd = tl.split(tl.reshape(sums, (32, 2, 2)))
            e0, e2 = tl.split(even)
            e1, e3 = tl.split(odd)
            return tl.rsqrt(tl.sum(((e0 + e1) + e2) + e3, axis=0) / D + eps)
        quad = tl.arange(0, 128)[:, None] * 4 + tl.arange(0, 4)[None, :]
        total = tl.zeros((128,), tl.float32)
        for chunk in tl.static_range(D // 512):
            at = chunk * 512 + quad
            h = _load_residual(h_ptr, u_ptr, gate_ptr, row * D + at, mod_row * D + at, RES)
            even, odd = tl.split(tl.reshape(h * h, (128, 2, 2)))
            e0, e2 = tl.split(even)
            e1, e3 = tl.split(odd)
            total = total + e0
            total = total + e1
            total = total + e2
            total = total + e3
        return tl.rsqrt(tl.sum(total, axis=0) / D + eps)

    @triton.jit
    def _res_norm_mod_kernel(
        h_ptr, u_ptr, gate_ptr, out_h_ptr,
        scale_a_ptr, shift_a_ptr, out_a_ptr,
        scale_b_ptr, shift_b_ptr, out_b_ptr,
        T, eps, D: tl.constexpr, RES: tl.constexpr, MODS: tl.constexpr, MEAN: tl.constexpr,
    ):
        """``h' = h + u [* gate]``, then RMSNorm of ``h'``, then zero to two modulations of it.

        ``RES``: 0 no residual, 1 plain, 2 gated. ``MODS``: 0 stores the norm itself in ``out_a``.
        """
        row = tl.program_id(0)
        rstd = _rms_rstd(h_ptr, u_ptr, gate_ptr, row, row // T, eps, D, RES, MEAN)
        cols = tl.arange(0, D)
        at = row * D + cols
        mod = (row // T) * D + cols
        h = _load_residual(h_ptr, u_ptr, gate_ptr, at, mod, RES)
        if RES > 0:
            tl.store(out_h_ptr + at, h.to(tl.bfloat16))
        normed = _round_bf16(rstd * h)
        if MODS == 0:
            tl.store(out_a_ptr + at, normed.to(tl.bfloat16))
        if MODS > 0:
            y = _round_bf16(normed * tl.load(scale_a_ptr + mod).to(tl.float32))
            y = y + tl.load(shift_a_ptr + mod).to(tl.float32)
            tl.store(out_a_ptr + at, y.to(tl.bfloat16))
        if MODS > 1:
            y = _round_bf16(normed * tl.load(scale_b_ptr + mod).to(tl.float32))
            y = y + tl.load(shift_b_ptr + mod).to(tl.float32)
            tl.store(out_b_ptr + at, y.to(tl.bfloat16))

    @triton.jit
    def _norm_rope_kernel(
        x_ptr, w_ptr, cos_ptr, sin_ptr, out_ptr, eps, STRIDE: tl.constexpr,
        D: tl.constexpr, H: tl.constexpr, HALF: tl.constexpr, FP32: tl.constexpr,
    ):
        """Learned RMSNorm over all heads, then the split rotary of ``_split_rope_kernel``.

        ``FP32`` keeps the rotary in FP32 with one final rounding, as Diffusers does.

        ``STRIDE`` is the distance between input rows: a slice of a packed projection has gaps.
        """
        row = tl.program_id(0)
        x_ptr = x_ptr + row * STRIDE
        out_ptr = out_ptr + row * D
        rstd = _rms_rstd(x_ptr, x_ptr, x_ptr, 0, 0, eps, D, 0, False)
        # Address the two halves of each head directly; permuting a full row would shuffle it
        # between threads.
        first_at = tl.arange(0, H)[:, None] * (2 * HALF) + tl.arange(0, HALF)[None, :]
        second_at = first_at + HALF
        table_at = row * (D // 2) + tl.arange(0, H)[:, None] * HALF + tl.arange(0, HALF)[None, :]
        first = tl.load(x_ptr + first_at).to(tl.float32)
        second = tl.load(x_ptr + second_at).to(tl.float32)
        first = _round_bf16(tl.load(w_ptr + first_at).to(tl.float32) * (rstd * first))
        second = _round_bf16(tl.load(w_ptr + second_at).to(tl.float32) * (rstd * second))
        cos = tl.load(cos_ptr + table_at).to(tl.float32)
        sin = tl.load(sin_ptr + table_at).to(tl.float32)
        if FP32:
            # addcmul_ contracts, and a BF16 x FP32 product is inexact: spell the FMA out.
            out_first = tl.math.fma(-sin, second, first * cos)
            out_second = tl.math.fma(sin, first, second * cos)
        else:
            out_first = _round_bf16(first * cos) - sin * second
            out_second = _round_bf16(second * cos) + sin * first
        tl.store(out_ptr + first_at, out_first.to(tl.bfloat16))
        tl.store(out_ptr + second_at, out_second.to(tl.bfloat16))

    @triton.jit
    def _modulate_kernel(x_ptr, scale1_ptr, shift_ptr, out_ptr, T, D: tl.constexpr, BLOCK: tl.constexpr):
        """``x * scale1 + shift``, the product and the sum each rounded to BF16."""
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        batch = row // T
        x = tl.load(x_ptr + row * D + cols).to(tl.float32)
        scale1 = tl.load(scale1_ptr + batch * D + cols).to(tl.float32)
        shift = tl.load(shift_ptr + batch * D + cols).to(tl.float32)
        product = _round_bf16(x * scale1)
        tl.store(out_ptr + row * D + cols, (product + shift).to(tl.bfloat16))

    @triton.jit
    def _gated_residual_kernel(h_ptr, u_ptr, gate_ptr, out_ptr, T, D: tl.constexpr, BLOCK: tl.constexpr):
        """``h + u * gate``, the product and the sum each rounded to BF16."""
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        h = tl.load(h_ptr + row * D + cols).to(tl.float32)
        u = tl.load(u_ptr + row * D + cols).to(tl.float32)
        gate = tl.load(gate_ptr + (row // T) * D + cols).to(tl.float32)
        product = _round_bf16(u * gate)
        tl.store(out_ptr + row * D + cols, (h + product).to(tl.bfloat16))

    @triton.jit
    def _split_rope_kernel(
        x_ptr, cos_ptr, sin_ptr, out_ptr, D: tl.constexpr, HALF: tl.constexpr, HB: tl.constexpr
    ):
        """``rotary._rotate_split`` on ``(B * T, D)`` rows with ``(B * T, D / 2)`` tables."""
        row = tl.program_id(0)
        heads = tl.program_id(1) * HB + tl.arange(0, HB)
        half = tl.arange(0, HALF)
        first_at = row * D + heads[:, None] * (2 * HALF) + half[None, :]
        table_at = row * (D // 2) + heads[:, None] * HALF + half[None, :]
        first = tl.load(x_ptr + first_at).to(tl.float32)
        second = tl.load(x_ptr + first_at + HALF).to(tl.float32)
        cos = tl.load(cos_ptr + table_at).to(tl.float32)
        sin = tl.load(sin_ptr + table_at).to(tl.float32)
        out_first = _round_bf16(first * cos) - sin * second
        out_second = _round_bf16(second * cos) + sin * first
        tl.store(out_ptr + first_at, out_first.to(tl.bfloat16))
        tl.store(out_ptr + first_at + HALF, out_second.to(tl.bfloat16))


_BLOCK = 1024


def _require_contiguous(*tensors: torch.Tensor) -> None:
    # The kernels index raw pointers; a strided view would silently read the wrong rows.
    if not all(t.is_contiguous() and t.dtype is torch.bfloat16 for t in tensors):
        raise ValueError("LTX-2 fused kernels need contiguous BF16 tensors")


def modulate(x: torch.Tensor, scale1: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    _require_contiguous(x, scale1, shift)
    batch, tokens, dim = x.shape
    out = torch.empty_like(x)
    _modulate_kernel[(batch * tokens, dim // _BLOCK)](
        x, scale1, shift, out, tokens, D=dim, BLOCK=_BLOCK, num_warps=4
    )
    return out


def gated_residual(h: torch.Tensor, u: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    _require_contiguous(h, u, gate)
    batch, tokens, dim = h.shape
    out = torch.empty_like(h)
    _gated_residual_kernel[(batch * tokens, dim // _BLOCK)](
        h, u, gate, out, tokens, D=dim, BLOCK=_BLOCK, num_warps=4
    )
    return out


def res_norm_mod(h, eps, *, u=None, gate=None, mods=(), mean_order=False):
    """``(h', outputs)``: residual, RMSNorm and each ``(scale1, shift)`` in one pass over ``h``."""
    _require_contiguous(h, *(t for t in (u, gate) if t is not None), *(t for m in mods for t in m))
    batch, tokens, dim = h.shape
    new_h = h if u is None else torch.empty_like(h)
    outs = [torch.empty_like(h) for _ in range(max(1, len(mods)))]
    (scale_a, shift_a), (scale_b, shift_b) = (*mods, (h, h), (h, h))[:2]
    _res_norm_mod_kernel[(batch * tokens,)](
        h, h if u is None else u, h if gate is None else gate, new_h,
        scale_a, shift_a, outs[0], scale_b, shift_b, outs[-1],
        tokens, float(eps), D=dim, RES=0 if u is None else 1 if gate is None else 2, MODS=len(mods),
        MEAN=mean_order, num_warps=4,
    )
    return new_h, outs


def norm_rope(x, weight, eps, table, head_dim: int):
    _require_contiguous(weight)
    if not all(t.is_contiguous() and t.dtype is table[0].dtype for t in table):
        raise ValueError("norm_rope needs contiguous tables of one dtype")
    batch, tokens, dim = x.shape
    stride = x.stride(1)
    if x.dtype is not torch.bfloat16 or x.stride(2) != 1 or x.stride(0) != tokens * stride:
        raise ValueError("norm_rope needs BF16 rows at one constant stride")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _norm_rope_kernel[(batch * tokens,)](
        x, weight, table[0], table[1], out, float(eps), STRIDE=stride,
        D=dim, H=dim // head_dim, HALF=head_dim // 2,
        FP32=table[0].dtype is torch.float32, num_warps=4,
    )
    return out


def split_rope(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor], head_dim: int):
    _require_contiguous(x, *table)
    batch, tokens, dim = x.shape
    out = torch.empty_like(x)
    head_block = 8
    _split_rope_kernel[(batch * tokens, dim // head_dim // head_block)](
        x, table[0], table[1], out, D=dim, HALF=head_dim // 2, HB=head_block, num_warps=4
    )
    return out


def _uniform_over_tokens(t: torch.Tensor) -> bool:
    """True when an expanded ``(B, T)`` timestep provably repeats one value per row.

    The stride says so without reading the device.
    """
    return t.ndim == 2 and (t.shape[1] == 1 or t.stride(1) == 0)


class _Graph:
    def __init__(self, graph, inputs, outputs):
        self.graph, self.inputs, self.outputs = graph, inputs, outputs


class FastLtx2Runner:
    """The transformer's forward for a guided or unguided joint audio/video call."""

    def __init__(self, transformer, official: bool):
        self.t = transformer
        # Which profile's arithmetic to reproduce: ltx_official_bf16, or stock Diffusers.
        self.official = official
        self.mod_broadcast = sub_enabled("DIFFLET_LTX2_MOD_BROADCAST")
        self.text_cache = sub_enabled("DIFFLET_LTX2_TEXT_CACHE")
        self.fused_rope = sub_enabled("DIFFLET_LTX2_FUSED_ROPE") and HAS_TRITON
        self.fused_mod = sub_enabled("DIFFLET_LTX2_FUSED_MOD") and HAS_TRITON and self.mod_broadcast
        self.cudagraph = (
            sub_enabled("DIFFLET_LTX2_CUDAGRAPH")
            and self.mod_broadcast
            and self.text_cache
            and self.fused_rope
        )
        self.fused_norm = (
            sub_enabled("DIFFLET_LTX2_FUSED_NORM")
            and self.fused_mod
            and self.fused_rope
            and self._plain_norms(transformer)
        )
        if not official and not self.fused_norm:
            # The BF16 rotary kernel is the official profile's; the FP32 one needs FUSED_NORM.
            self.fused_rope = False
        self.packed_qkv = sub_enabled("DIFFLET_LTX2_PACKED_QKV")
        self._packed = self._pack_projections() if self.packed_qkv else {}
        self._text_key = self._text = None
        self._rope_key = self._rope = None
        self._graphs: OrderedDict[tuple, _Graph] = OrderedDict()
        self._announced = False
        blocks = transformer.transformer_blocks
        with torch.no_grad():
            self._tables = {
                name: torch.stack([getattr(b, name).data for b in blocks])
                for name in (
                    "scale_shift_table",
                    "audio_scale_shift_table",
                    "video_a2v_cross_attn_scale_shift_table",
                    "audio_a2v_cross_attn_scale_shift_table",
                )
            }

    def describe(self) -> str:
        names = ("mod_broadcast", "text_cache", "fused_rope", "fused_mod", "fused_norm", "packed_qkv", "cudagraph")
        return " ".join(f"{name}={getattr(self, name)}" for name in names)

    def _plain_norms(self, t) -> bool:
        """Whether every block norm is the unlearned/learned RMSNorm the fused kernels reproduce."""
        from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm

        block_norm = torch.nn.RMSNorm if self.official else DiffusersRMSNorm
        plain, learned = [], []
        for b in t.transformer_blocks:
            plain += [b.norm1, b.norm2, b.norm3, b.audio_norm1, b.audio_norm2, b.audio_norm3]
            plain += [b.audio_to_video_norm, b.video_to_audio_norm]
            for attn in (b.attn1, b.audio_attn1, b.audio_to_video_attn, b.video_to_audio_attn):
                learned += [attn.norm_q, attn.norm_k]
        return all(
            type(n) is block_norm and n.eps is not None and n.weight is None
            and getattr(n, "bias", None) is None for n in plain
        ) and all(
            type(n) is torch.nn.RMSNorm and n.eps is not None and n.weight is not None
            and n.normalized_shape[0] % 512 == 0 for n in learned
        )

    def _pack_projections(self) -> dict:
        """``{(attn, names): (weight, bias)}``; the modules' own parameters become views of it."""
        packed = {}
        for b in self.t.transformer_blocks:
            for attn, names in (
                (b.attn1, "qkv"), (b.audio_attn1, "qkv"),
                (b.audio_to_video_attn, "kv"), (b.video_to_audio_attn, "kv"),
            ):
                layers = [getattr(attn, f"to_{n}") for n in names]
                weight = torch.cat([layer.weight.data for layer in layers])
                bias = None if layers[0].bias is None else torch.cat([x.bias.data for x in layers])
                for i, layer in enumerate(layers):
                    rows = slice(i * layer.out_features, (i + 1) * layer.out_features)
                    layer.weight.data = weight[rows]
                    if bias is not None:
                        layer.bias.data = bias[rows]
                packed[attn] = (weight, bias)
        return packed

    def _accepts_conditioning(self, kw: dict) -> bool:
        masks = kw.get("encoder_attention_mask"), kw.get("audio_encoder_attention_mask")
        timestep, audio_timestep = kw["timestep"], kw.get("audio_timestep")
        if self.official:
            return (
                masks == (None, None)
                and _uniform_over_tokens(timestep)
                and audio_timestep is not None
                and _uniform_over_tokens(audio_timestep)
            )
        return timestep.ndim == 1 and audio_timestep is None

    def accepts(self, kw: dict) -> bool:
        """Whether this call is the one the fast path reproduces; anything else runs stock."""
        return (
            self._accepts_conditioning(kw)
            and kw.get("perturbation_mask") is None
            and not kw.get("spatio_temporal_guidance_blocks")
            and not kw.get("isolate_modalities")
            and not kw.get("use_cross_timestep")
            and not kw.get("attention_kwargs")
            and kw.get("return_dict") is False
            and kw.get("video_coords") is not None
            and kw.get("audio_coords") is not None
            and kw["hidden_states"].dtype is torch.bfloat16
        )

    # -- request-constant inputs ---------------------------------------------------------------

    def _rope_tables(self, video_coords, audio_coords):
        key = (video_coords, audio_coords)
        if self._rope_key is not None and all(a is b for a, b in zip(key, self._rope_key)):
            return self._rope
        t = self.t
        tables = (
            t.rope(video_coords, device=video_coords.device),
            t.audio_rope(audio_coords, device=audio_coords.device),
            t.cross_attn_rope(video_coords[:, 0:1, :], device=video_coords.device),
            t.cross_attn_audio_rope(audio_coords[:, 0:1, :], device=audio_coords.device),
        )
        if self.fused_rope:
            # (B, H, T, r) to rows of (B, T, H * r). The official profile rounds the tables once.
            dtype = torch.bfloat16 if self.official else torch.float32
            tables = tuple(
                tuple(x.to(dtype).transpose(1, 2).flatten(2).contiguous() for x in pair)
                for pair in tables
            )
            if self._rope is not None and all(
                a.shape == b.shape for new, old in zip(tables, self._rope) for a, b in zip(new, old)
            ):
                # Keep the addresses a captured graph reads.
                for new, old in zip(tables, self._rope):
                    for a, b in zip(new, old):
                        b.copy_(a)
                tables = self._rope
        self._rope_key, self._rope = key, tables
        return tables

    @staticmethod
    def _text_mask(mask, attn, query):
        """The additive mask the stock forward and attention processor build, or ``None``."""
        if mask is None:
            return None
        if mask.ndim == 2:
            mask = ((1 - mask.to(query.dtype)) * -10000.0).unsqueeze(1)
        batch = query.shape[0]
        mask = attn.prepare_attention_mask(mask, query.shape[1], batch)
        return mask.view(batch, attn.heads, -1, mask.shape[-1])

    def _text_inputs(self, video_text, audio_text, video_mask, audio_mask):
        """Per block ``((k, v[, mask]), (k, v[, mask]))`` for the video and audio text attentions."""
        key = (video_text, audio_text, video_mask, audio_mask)
        if (
            self.text_cache
            and self._text_key is not None
            and all(a is b for a, b in zip(key, self._text_key))
        ):
            return self._text
        t = self.t
        batch = video_text.shape[0]
        if t.config.use_prompt_embeddings:
            video = t.caption_projection(video_text).view(batch, -1, t.proj_in.out_features)
            audio = t.audio_caption_projection(audio_text).view(
                batch, -1, t.audio_proj_in.out_features
            )
        else:
            video, audio = video_text, audio_text
        first = t.transformer_blocks[0]
        masks = (
            self._text_mask(video_mask, first.attn2, video),
            self._text_mask(audio_mask, first.audio_attn2, audio),
        )
        text = [
            tuple(
                self._keys_values(attn, context) + (() if mask is None else (mask,))
                for attn, context, mask in zip((b.attn2, b.audio_attn2), (video, audio), masks)
            )
            for b in t.transformer_blocks
        ]
        if self.text_cache:
            old = self._text
            if old is not None and [x.shape for m in old[0] for x in m] == [x.shape for m in text[0] for x in m]:
                for new_block, old_block in zip(text, old):
                    for new, kept in zip(new_block, old_block):
                        for a, b in zip(new, kept):
                            b.copy_(a)
                text = old
            self._text_key, self._text = key, text
        return text

    @staticmethod
    def _keys_values(attn, context):
        return attn.norm_k(attn.to_k(context)), attn.to_v(context)

    # -- modulation ----------------------------------------------------------------------------

    def _modulation(self, kw):
        """All AdaLN values of one step, as ``(blocks, params, B, T or 1, D)`` tensors."""
        t = self.t
        batch = kw["hidden_states"].shape[0]
        dtype = kw["hidden_states"].dtype
        factor = (
            t.config.cross_attn_timestep_scale_multiplier / t.config.timestep_scale_multiplier
        )
        video_t = kw["timestep"].flatten()
        audio_t = kw["audio_timestep"].flatten() if self.official else video_t
        # The official profile gates each direction with the other modality's global sigma.
        a2v_t, v2a_t = (kw["audio_sigma"], kw["sigma"]) if self.official else (video_t, audio_t)

        def embed(module, timestep, params):
            # Embed at the stock row count: a smaller GEMM may round differently.
            values, embedded = module(timestep, batch_size=batch, hidden_dtype=dtype)
            values = values.view(batch, -1, params, values.shape[-1] // params)
            embedded = embedded.view(batch, -1, embedded.shape[-1])
            if self.mod_broadcast:
                values, embedded = values[:, :1], embedded[:, :1]
            return values, embedded

        video, video_embedded = embed(t.time_embed, video_t, 6)
        audio, audio_embedded = embed(t.audio_time_embed, audio_t, 6)
        video_ca, _ = embed(t.av_cross_attn_video_scale_shift, video_t, 4)
        audio_ca, _ = embed(t.av_cross_attn_audio_scale_shift, audio_t, 4)
        a2v_gate, _ = embed(t.av_cross_attn_video_a2v_gate, a2v_t.flatten() * factor, 1)
        v2a_gate, _ = embed(t.av_cross_attn_audio_v2a_gate, v2a_t.flatten() * factor, 1)

        def combine(table, values):
            # (blocks, 1, 1, P, D) + (1, B, T, P, D), then P first so each parameter is contiguous.
            return (table[:, None, None] + values[None]).permute(0, 3, 1, 2, 4).contiguous()

        tables = self._tables
        video_cross = tables["video_a2v_cross_attn_scale_shift_table"]
        audio_cross = tables["audio_a2v_cross_attn_scale_shift_table"]
        mods = [
            combine(tables["scale_shift_table"], video),
            combine(tables["audio_scale_shift_table"], audio),
            combine(video_cross[:, :4], video_ca),
            combine(audio_cross[:, :4], audio_ca),
            combine(video_cross[:, 4:], a2v_gate),
            combine(audio_cross[:, 4:], v2a_gate),
            combine(t.scale_shift_table[None], video_embedded[:, :, None]),
            combine(t.audio_scale_shift_table[None], audio_embedded[:, :, None]),
        ]
        # Scales are only ever used as (1 + scale), which the stock code rounds to BF16.
        for index, scales in ((0, (1, 4)), (1, (1, 4)), (2, (0, 2)), (3, (0, 2)), (6, (1,)), (7, (1,))):
            for p in scales:
                mods[index][:, p] = 1 + mods[index][:, p]
        return mods

    def _mod(self, x, scale1, shift):
        return modulate(x, scale1, shift) if self.fused_mod else x * scale1 + shift

    def _res(self, h, u, gate):
        return gated_residual(h, u, gate) if self.fused_mod else h + u * gate

    # -- body ----------------------------------------------------------------------------------

    def _rotate(self, x, table, attn):
        if self.fused_rope:
            return split_rope(x, table, attn.head_dim)
        if not self.official:
            from diffusers.models.transformers.transformer_ltx2 import apply_split_rotary_emb

            return apply_split_rotary_emb(x, table)
        from .rotary import apply_official_rotary

        return apply_official_rotary(x, table, rope_type=attn.rope_type, head_dim=attn.head_dim)

    def _attend(self, attn, x, context=None, q_table=None, k_table=None, kv=None):
        packed, mask = self._packed.get(attn), None
        if kv is not None:
            query, (key, value, *rest) = attn.norm_q(attn.to_q(x)), kv
            mask = rest[0] if rest else None
        else:
            if packed is None:
                source = x if context is None else context
                query, key, value = attn.to_q(x), attn.to_k(source), attn.to_v(source)
            elif context is None:
                query, key, value = F.linear(x, *packed).chunk(3, -1)
            else:
                query = attn.to_q(x)
                key, value = F.linear(context, *packed).chunk(2, -1)
            k_table = q_table if k_table is None else k_table
            if self.fused_norm:
                query = norm_rope(query, attn.norm_q.weight, attn.norm_q.eps, q_table, attn.head_dim)
                key = norm_rope(key, attn.norm_k.weight, attn.norm_k.eps, k_table, attn.head_dim)
            else:
                query = self._rotate(attn.norm_q(query), q_table, attn)
                key = self._rotate(attn.norm_k(key), k_table, attn)
        query, key, value = (
            z.unflatten(2, (attn.heads, -1)).permute(0, 2, 1, 3) for z in (query, key, value)
        )
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return attn.to_out[0](out.permute(0, 2, 1, 3).flatten(2, 3))

    def _norm(self, norm, h, u=None, gate=None, mods=()):
        """``h`` plus an optional (gated) update, and the norm of the sum under each modulation."""
        if self.fused_norm:
            return res_norm_mod(
                h, norm.eps, u=u, gate=gate, mods=mods, mean_order=not self.official
            )
        if u is not None:
            h = h + u if gate is None else self._res(h, u, gate)
        normed = norm(h)
        return h, [self._mod(normed, *m) for m in mods] if mods else [normed]

    def _body(self, video, audio, mods, text, ropes):
        t = self.t
        v_rope, a_rope, v_cross_rope, a_cross_rope = ropes
        v = t.proj_in(video)
        a = t.audio_proj_in(audio)
        # The update a block's feed-forward leaves for the next norm to add: (update, gate).
        v_ff = a_ff = (None, None)
        for i, block in enumerate(t.transformer_blocks):
            vm, am = mods[0][i].unbind(0), mods[1][i].unbind(0)
            vc, ac = mods[2][i].unbind(0), mods[3][i].unbind(0)
            a2v_gate, v2a_gate = mods[4][i][0], mods[5][i][0]
            v_text, a_text = text[i]

            v, (x,) = self._norm(block.norm1, v, *v_ff, mods=((vm[1], vm[0]),))
            a, (y,) = self._norm(block.audio_norm1, a, *a_ff, mods=((am[1], am[0]),))
            x = self._attend(block.attn1, x, q_table=v_rope)
            y = self._attend(block.audio_attn1, y, q_table=a_rope)

            v, (x,) = self._norm(block.norm2, v, x, vm[2])
            a, (y,) = self._norm(block.audio_norm2, a, y, am[2])
            x = self._attend(block.attn2, x, kv=v_text)
            y = self._attend(block.audio_attn2, y, kv=a_text)

            v, (v_query, v_context) = self._norm(
                block.audio_to_video_norm, v, x, mods=((vc[0], vc[1]), (vc[2], vc[3]))
            )
            a, (a_context, a_query) = self._norm(
                block.video_to_audio_norm, a, y, mods=((ac[0], ac[1]), (ac[2], ac[3]))
            )
            x = self._attend(
                block.audio_to_video_attn, v_query, a_context, v_cross_rope, a_cross_rope
            )
            y = self._attend(
                block.video_to_audio_attn, a_query, v_context, a_cross_rope, v_cross_rope
            )

            v, (x,) = self._norm(block.norm3, v, x, a2v_gate, mods=((vm[4], vm[3]),))
            a, (y,) = self._norm(block.audio_norm3, a, y, v2a_gate, mods=((am[4], am[3]),))
            v_ff, a_ff = (block.ff(x), vm[5]), (block.audio_ff(y), am[5])

        v_out, a_out = mods[6][0].unbind(0), mods[7][0].unbind(0)
        # The output norms are LayerNorms, so they stay on PyTorch's kernel.
        v, a = self._res(v, *v_ff), self._res(a, *a_ff)
        return (
            t.proj_out(self._mod(t.norm_out(v), v_out[1], v_out[0])),
            t.audio_proj_out(self._mod(t.audio_norm_out(a), a_out[1], a_out[0])),
        )

    def _replay(self, video, audio, mods, text, ropes):
        # A graph reads the text and rotary caches at fixed addresses, so those are in the key.
        key = (tuple(video.shape), tuple(audio.shape), id(text), id(ropes))
        entry = self._graphs.get(key)
        inputs = (video, audio, *mods)
        if entry is None:
            static = tuple(x.contiguous().clone() for x in inputs)
            self._body(static[0], static[1], static[2:], text, ropes)  # allocate and JIT first
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = self._body(static[0], static[1], static[2:], text, ropes)
            entry = self._graphs[key] = _Graph(graph, static, outputs)
            while len(self._graphs) > 2:
                self._graphs.popitem(last=False)
        for static, value in zip(entry.inputs, inputs):
            static.copy_(value)
        entry.graph.replay()
        return tuple(x.clone() for x in entry.outputs)

    @torch.no_grad()
    def __call__(self, kw: dict) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._announced:
            self._announced = True
            print(f"[difflet ltx2 candidate] fast path active {self.describe()}", flush=True)
        ropes = self._rope_tables(kw["video_coords"], kw["audio_coords"])
        text = self._text_inputs(
            kw["encoder_hidden_states"], kw["audio_encoder_hidden_states"],
            kw.get("encoder_attention_mask"), kw.get("audio_encoder_attention_mask"),
        )
        mods = self._modulation(kw)
        run = self._replay if self.cudagraph else self._body
        return run(kw["hidden_states"], kw["audio_hidden_states"], mods, text, ropes)


def install_fast_runner(transformer, official: bool) -> FastLtx2Runner | None:
    """Return a runner for a dense LTX-2.0 transformer on CUDA, or ``None`` to stay stock."""
    parameter = next(transformer.parameters())
    config = transformer.config
    if (
        not opt_enabled()
        or parameter.device.type != "cuda"
        or parameter.dtype is not torch.bfloat16
        or config.rope_type != "split"
        or transformer.prompt_modulation
        or config.gated_attn
        or config.audio_gated_attn
        or config.cross_attn_mod
        or config.audio_cross_attn_mod
        or config.perturbed_attn
    ):
        return None
    return FastLtx2Runner(transformer, official)


__all__ = ["FastLtx2Runner", "gated_residual", "install_fast_runner", "modulate", "opt_enabled", "split_rope"]
