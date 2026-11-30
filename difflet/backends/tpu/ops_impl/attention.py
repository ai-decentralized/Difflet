"""Attention for TPU.

Under tensor parallelism the heads are already split across ranks by the
surrounding column/row-parallel projections, so attention itself is purely
local — no collective belongs in here. That is why ``tp_q``/``tp_k``/
``tp_out`` are accepted and ignored, exactly as the CPU backend does; they are
kernel hints for Trainium's ``attention_cte``, not semantics.

Context-parallel modes (ring / ulysses / gather_kv) are deliberately NOT
implemented — they are Phase 5 work, and a wrong-but-silent CP implementation
is far worse than an explicit failure. They raise instead.

Phase 2c of docs/plans/2026-08-16-tpu-backend-support.md.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

#: Query/key lengths must be padded to a multiple of this before the Pallas
#: flash kernel will accept them. 512 is the smallest value that worked at
#: Wan's 4680: 4736 (a multiple of 128, but not of 512) raises
#: ``broadcast_in_dim operand dimension sizes must either be 1, or ...``.
FLASH_BLOCK = 512

#: Below this many score elements, SDPA is *faster* than the fused kernel and
#: the kernel's fixed overhead dominates. Measured at q=4680, head_dim=128,
#: 10 heads, sweeping the key length (SDPA / flash, per call):
#:
#:      24 M  0.51 ms / 0.89 ms   0.58x   <- SDPA wins
#:      48 M  1.90 ms / 0.89 ms   2.14x
#:      96 M  3.49 ms / 0.91 ms   3.82x
#:     144 M  5.12 ms / 0.94 ms   5.42x
#:     219 M  7.99 ms / 1.19 ms   6.70x
#:
#: SDPA grows linearly with the score matrix because it materializes it; the
#: fused kernel is near-flat because it does not. The crossover sits between
#: 24 M and 48 M, so the threshold is set in the middle.
FLASH_MIN_SCORE_ELEMENTS = 32 * 1024 * 1024

#: Resolved lazily and cached: the Pallas flash kernel wrapper, or False.
_FLASH_KERNEL: object | None = None

#: Above this many score elements per attention call, compute the attention in
#: query blocks instead of one shot.
#:
#: SDPA on XLA materializes the full score matrix. At Qwen-Image 1024x1024 that
#: is 6 heads x 5120 x 5120 x 4 bytes = 600 MiB *per layer* in fp32 — measured,
#: as the exact size of the allocation that failed with "Attempting to allocate
#: 600.00M. There are 201.40M free." after the weight shard left ~6 GiB.
#:
#: The threshold is deliberately loose. The 600 MiB matrix above only failed
#: to fit because a missing torch.no_grad() was keeping every block's
#: intermediates alive; with that fixed, one-shot attention measures
#: 0.254 s/step against 0.313 s/step chunked at 1024 — chunking costs 24% and
#: is not needed at this size. It stays as the guard for genuinely larger
#: shapes, not as the normal path.
#:
#: The Pallas flash kernel (``DIFFLET_TPU_PALLAS=1``) removes the matrix
#: rather than bounding it; it is opt-in while it is slower in the model.
DEFAULT_MAX_SCORE_ELEMENTS = 512 * 1024 * 1024

#: Query rows per block once chunking kicks in. Peak score memory becomes
#: heads x QUERY_CHUNK x keys instead of heads x queries x keys.
QUERY_CHUNK = 1024

_CP_DEFERRED = (
    "context-parallel attention is not implemented on the TPU backend yet "
    "(Phase 5 of docs/plans/2026-08-16-tpu-backend-support.md); run with "
    "cp_degree=1"
)


def _bounds_to_mask(k, bound_min, bound_max, attention_mask):
    """attention_cte contract: per query row, keys in [bound_min, bound_max)."""
    if bound_min is None and bound_max is None:
        return attention_mask
    if bound_min is None or bound_max is None:
        raise ValueError("bound_min and bound_max must both be provided")
    if attention_mask is not None:
        raise ValueError("attention_mask and bounds are mutually exclusive")
    key_idx = torch.arange(k.shape[-2], device=k.device).view(1, 1, -1)
    return (key_idx >= bound_min.to(key_idx.device)) & (
        key_idx < bound_max.to(key_idx.device)
    )


def _leading_size(tensor) -> int:
    """Product of everything before (queries, dim).

    Callers are not consistent about rank: difflet's model code folds heads
    into the batch axis and passes (B*heads, S, D), while a plain SDPA caller
    passes (B, heads, S, D). Assuming 4-D silently under-counted the score
    matrix by the head factor — 26 M elements instead of 157 M — so the
    threshold never fired on exactly the shape it was written for.
    """
    total = 1
    for dim in tensor.shape[:-2]:
        total *= int(dim)
    return total


def _should_chunk(q, k) -> bool:
    score_elements = _leading_size(q) * int(q.shape[-2]) * int(k.shape[-2])
    return score_elements > DEFAULT_MAX_SCORE_ELEMENTS


def _chunked_attention(q, k, v, *, scale: float, causal: bool):
    """Attention in query blocks, so the score matrix is never materialized whole.

    Each block is a complete, independent softmax over all keys, so this is
    exactly equal to the one-shot result — no online-softmax rescaling and no
    numerical difference, just a smaller peak allocation.

    It does not reduce compute. The same FLOPs run as more, smaller matmuls
    plus one concatenation, so expect it to be no faster and possibly slightly
    slower than a single call that fits. The point is that it fits.

    Causal masking still works because block ``i`` covers absolute query rows
    ``[start, start + rows)``, and the mask is built against those absolute
    positions rather than block-local ones.
    """
    queries = int(q.shape[-2])
    keys = int(k.shape[-2])
    outputs = []
    for start in range(0, queries, QUERY_CHUNK):
        stop = min(start + QUERY_CHUNK, queries)
        block = q[..., start:stop, :]
        if causal:
            rows = torch.arange(start, stop, device=q.device).unsqueeze(-1)
            cols = torch.arange(keys, device=q.device).unsqueeze(0)
            outputs.append(
                F.scaled_dot_product_attention(
                    block, k, v, attn_mask=(cols <= rows), scale=scale
                )
            )
        else:
            outputs.append(
                F.scaled_dot_product_attention(block, k, v, scale=scale)
            )
    return torch.cat(outputs, dim=-2)


#: Opt-in, while it is being measured: the JAX Pallas flash kernel (the one
#: the old torch_xla backend used), run through ``torch.tpu.pallas.jax_op``.
PALLAS_ENV = "DIFFLET_TPU_PALLAS"


class _TorchTpuPallasFlash:
    """The JAX Pallas flash kernel on TorchTPU, behind the call shape the
    torch_xla backend used.

    ``jax.experimental.pallas.ops.tpu.flash_attention`` runs through
    ``jax_op``. It keeps the ``flash_attention(q, k, v, *, causal, sm_scale,
    q_segment_ids, kv_segment_ids)`` method of torch_xla's ``custom_kernel``,
    so ``_flash_attention`` and ``_flash_attention_key_bounds`` call it
    unchanged, padding masks included.

    **Block sizes are torch_xla's, not JAX's.** ``BlockSizes.get_default()`` is
    128 everywhere (its source carries a TODO to choose better); torch_xla
    passes 512 / 512 / 512 with ``block_b`` 2. Measured at Qwen-Image's joint
    shape (6, 5120, 128): 4.53 ms at 128, 0.639 ms at 512 against SDPA's 0.631.

    The scale is folded into q — softmax(s·qKᵀ) = softmax((s·q)Kᵀ) — so the kernel
    runs at ``sm_scale=1.0`` and no Python float crosses ``jax_op``, which would
    otherwise retrace per distinct value.

    **Correct, and slower in the model under DeferAndFuse — leave it off.**
    Qwen-Image at tp=4 (per-step):

                        SDPA      this kernel
        Strict eager    1.004 s   0.971 s
        DeferAndFuse    0.333 s   0.566 s

    In isolation and under Strict it matches or beats SDPA. Under DeferAndFuse
    it costs 70%, because a ``jax_op`` is opaque to TorchTPU's fusion: every
    call forces a materialisation on either side and the surrounding ops stop
    fusing. splash_sdpa pays the same toll (0.567 s) for the same reason. It is
    kept because it is numerically right — padding masks and key windows
    included — and because the cost should vanish under ``torch.compile``,
    where the kernel becomes one call inside a single compiled graph.

    **Under ``torch.compile`` the op Dynamo sees is ours, not ``jax_op``'s.**
    Dynamo cannot trace a ``jax_op`` op: on Qwen-Image it graph-broke at every
    attention call (24 breaks), and on Wan's padded shape it failed outright —
    the fake-tensor check found ``difflet::tpu_pallas_flash_segmented`` declared
    as ``(Tensor q, Tensor k, Tensor v)`` against the five tensors passed
    (2026-10-27, root cause inside ``jax_op`` unconfirmed). So ``jax_op`` is only
    the bridge, registered once with a fixed five-tensor signature (no mask is
    all-zero segment ids, which costs nothing measurable: 1.18 ms either way),
    and Dynamo sees a ``torch.library.custom_op`` with an explicit schema and a
    fake that returns ``q``'s shape.
    """

    def __init__(self):
        import jax
        import torch_tpu  # noqa: F401 — registers torch.tpu.pallas
        from jax.experimental.pallas.ops.tpu import flash_attention as fa

        def blocks(batch, q_len, k_len):
            return fa.BlockSizes(block_q=min(512, q_len), block_k_major=min(512, k_len),
                                 block_k=min(512, k_len), block_b=min(2, batch))

        def segmented(q, k, v, q_seg, kv_seg):
            return fa.flash_attention(q, k, v, segment_ids=fa.SegmentIds(q=q_seg, kv=kv_seg),
                                      causal=False, sm_scale=1.0,
                                      block_sizes=blocks(q.shape[0], q.shape[2], k.shape[2]))

        # jax_op insists on annotations and resolves them by name in the
        # function's module. This module has `from __future__ import
        # annotations`, which turns `jax.Array` into a string, and jax is a
        # local here (it must stay out of module scope: CPU hosts import this
        # file without jax installed). Setting the real types directly skips
        # the lookup. The first in-model run fell back to SDPA on exactly this
        # NameError — caught only because the path logs whether it was used.
        segmented.__annotations__ = {"q": jax.Array, "k": jax.Array, "v": jax.Array,
                                     "q_seg": jax.Array, "kv_seg": jax.Array,
                                     "return": jax.Array}
        bridge = torch.tpu.pallas.jax_op("difflet::tpu_pallas_flash_bridge", segmented)
        try:
            schema = torch.ops.difflet.tpu_pallas_flash_bridge.default._schema
        except Exception as exc:  # noqa: BLE001 -- diagnostic only
            schema = "unavailable (%r)" % exc
        print("[difflet tpu] jax_op bridge schema: %s" % schema, flush=True)

        @torch.library.custom_op(
            "difflet::tpu_pallas_flash", mutates_args=(),
            schema="(Tensor q, Tensor k, Tensor v, Tensor q_seg, Tensor kv_seg) -> Tensor",
        )
        def flash(q, k, v, q_seg, kv_seg):
            return bridge(q, k, v, q_seg, kv_seg)

        @flash.register_fake
        def _(q, k, v, q_seg, kv_seg):
            return torch.empty_like(q)

        self._flash = flash
        self._reported = set()

    def flash_attention(self, q, k, v, *, causal=False, sm_scale=1.0,
                        q_segment_ids=None, kv_segment_ids=None):
        if causal:
            raise ValueError("the torch_tpu Pallas path is non-causal only")
        shape = tuple(q.shape)
        # A print under Dynamo is a graph break; while compiling, the evidence
        # that the kernel ran is the op in the trace instead.
        if shape not in self._reported and not torch.compiler.is_compiling():
            self._reported.add(shape)
            print("[difflet tpu] pallas flash via jax_op USED q=%s segmented=%s"
                  % (shape, q_segment_ids is not None or kv_segment_ids is not None), flush=True)
        q = q * sm_scale
        batch = int(q.shape[0])
        if q_segment_ids is None:
            q_segment_ids = torch.zeros(batch, int(q.shape[2]), dtype=torch.int32, device=q.device)
        if kv_segment_ids is None:
            kv_segment_ids = torch.zeros(batch, int(k.shape[2]), dtype=torch.int32, device=q.device)
        return self._flash(q, k, v, q_segment_ids.to(torch.int32), kv_segment_ids.to(torch.int32))


def _flash_kernel():
    """The Pallas flash kernel when ``DIFFLET_TPU_PALLAS=1``, else None (SDPA).

    Opt-in until it is faster in the model; see :class:`_TorchTpuPallasFlash`.
    """
    global _FLASH_KERNEL
    if _FLASH_KERNEL is None:
        _FLASH_KERNEL = False
        if os.environ.get(PALLAS_ENV, "0").strip().lower() in ("1", "true", "yes"):
            try:
                _FLASH_KERNEL = _TorchTpuPallasFlash()
            except Exception as exc:  # noqa: BLE001
                print("[difflet tpu] pallas flash unavailable (%s); using SDPA" % exc,
                      flush=True)
    return _FLASH_KERNEL or None


def _align(length: int) -> int:
    return ((int(length) + FLASH_BLOCK - 1) // FLASH_BLOCK) * FLASH_BLOCK


def _should_flash(q, k, causal: bool) -> bool:
    if causal:
        # Not a limitation of the kernel, of this wrapper: padding puts the
        # pad rows *after* the real ones, and reasoning about a causal
        # triangle over padded absolute positions is a correctness risk for
        # no gain — no diffusion DiT in this repo uses causal attention.
        return False
    head_dim = int(q.shape[-1])
    if head_dim != int(k.shape[-1]) or head_dim % 128:
        return False
    score_elements = _leading_size(q) * int(q.shape[-2]) * int(k.shape[-2])
    if score_elements < FLASH_MIN_SCORE_ELEMENTS:
        return False
    return _flash_kernel() is not None


#: Opt-in, while it is being measured: TorchTPU's splash kernel in place of SDPA.
SPLASH_ENV = "DIFFLET_TPU_SPLASH"

#: Shapes already reported, so the eligibility line prints once per shape.
_SPLASH_REPORTED: set = set()


def _should_splash(q, k, causal: bool) -> bool:
    """Whether to route this call through ``torch.tpu.ops.splash_sdpa``.

    **Measured, and leave it off.** Inside Qwen-Image at tp=4 — splash applied
    to every joint-attention call, q = k = (6, 5120, 128) — per-step was 0.567 s
    against 0.333 s on SDPA, 70% slower, and against 0.276 s for torch_xla's
    Pallas kernel. That matches the isolated measurement (0.68x SDPA at 4096
    tokens). torch_tpu's own SDPA is the fastest attention it has today; this
    path exists so the next TorchTPU release can be re-measured with one
    environment variable rather than new code.

    The constraints are correctness, not speed:

    - **Never causal**, and the call below passes ``is_causal=False`` itself.
      splash_sdpa *defaults* to causal while describing itself as a drop-in for
      ``F.scaled_dot_product_attention``, whose default is not; left alone it
      returns cosine 0.40 against SDPA without a word.
    - **The key length must already be a block multiple.** splash has no
      segment ids, so padded keys could not be masked out of the softmax — the
      exact error ``_flash_attention`` documents at Wan's 4680 (5.4e-2 relative
      error). Padded *queries* are harmless and are padded below.
    """
    if os.environ.get(SPLASH_ENV, "0").strip().lower() not in ("1", "true", "yes"):
        return False

    head_dim = int(q.shape[-1])
    keys = int(k.shape[-2])
    reason = None
    if causal:
        reason = "causal"
    elif head_dim != int(k.shape[-1]) or head_dim % 128:
        reason = "head_dim %d" % head_dim
    elif keys % FLASH_BLOCK:
        reason = "key length %d is not a multiple of %d and splash cannot mask padding" % (
            keys, FLASH_BLOCK)
    elif _leading_size(q) * int(q.shape[-2]) * keys < FLASH_MIN_SCORE_ELEMENTS:
        reason = "below the fused-kernel threshold"

    shape = (tuple(q.shape), tuple(k.shape))
    if shape not in _SPLASH_REPORTED:
        _SPLASH_REPORTED.add(shape)
        # print, not logger: the serving worker is a spawned process with no
        # logging handler.
        print("[difflet tpu] splash %s q=%s k=%s"
              % ("USED" if reason is None else "skipped (%s)" % reason, shape[0], shape[1]),
              flush=True)
    return reason is None


def _splash_attention(q, k, v, *, scale: float):
    """Fused attention through TorchTPU's splash kernel."""
    import torch_tpu  # noqa: F401 — registers torch.tpu.ops

    leading = _leading_size(q)
    seq_q = int(q.shape[-2])
    pad_q = _align(seq_q)
    q4 = q.reshape(1, leading, seq_q, q.shape[-1])
    k4 = k.reshape(1, leading, int(k.shape[-2]), k.shape[-1])
    v4 = v.reshape(1, leading, int(v.shape[-2]), v.shape[-1])
    if pad_q != seq_q:
        # Extra query rows cost compute and are discarded; they never enter
        # another row's softmax, so no mask is needed for them.
        q4 = F.pad(q4, (0, 0, 0, pad_q - seq_q))
    out = torch.tpu.ops.splash_sdpa(q4, k4, v4, scale=float(scale), is_causal=False)
    return out[:, :, :seq_q, :].reshape(q.shape[:-1] + (v.shape[-1],))


def _flash_attention(q, k, v, *, scale: float):
    """Fused attention, padding the sequence to the kernel's block size.

    **The padding must be masked.** The kernel accepts an unaligned length
    without complaint and pads internally with zeros, which then take part in
    the softmax: at Wan's 4680 that silently returns a result with 5.4e-2
    relative error against an fp32 reference instead of 2.8e-3. Marking the pad
    rows as a separate segment is what makes it correct — and, measured, it
    costs nothing (1.18 ms padded-and-masked against 1.18 ms unmasked-wrong).
    """
    kernel = _flash_kernel()
    leading = _leading_size(q)
    seq_q, seq_k = int(q.shape[-2]), int(k.shape[-2])
    pad_q, pad_k = _align(seq_q), _align(seq_k)

    shape = q.shape
    q4 = q.reshape(1, leading, seq_q, q.shape[-1])
    k4 = k.reshape(1, leading, seq_k, k.shape[-1])
    v4 = v.reshape(1, leading, seq_k, v.shape[-1])

    q_ids = kv_ids = None
    if pad_q != seq_q or pad_k != seq_k:
        q4 = F.pad(q4, (0, 0, 0, pad_q - seq_q))
        k4 = F.pad(k4, (0, 0, 0, pad_k - seq_k))
        v4 = F.pad(v4, (0, 0, 0, pad_k - seq_k))
        q_ids = torch.zeros(1, pad_q, dtype=torch.int32, device=q.device)
        q_ids[:, seq_q:] = 1
        kv_ids = torch.zeros(1, pad_k, dtype=torch.int32, device=q.device)
        kv_ids[:, seq_k:] = 1

    out = kernel.flash_attention(
        q4, k4, v4, causal=False, sm_scale=float(scale),
        q_segment_ids=q_ids, kv_segment_ids=kv_ids,
    )
    return out[:, :, :seq_q, :].reshape(shape[:-1] + (v.shape[-1],))


def _flash_attention_key_bounds(q, k, v, *, scale: float, bound_min, bound_max):
    """Fused attention with a per-row key window ``[bound_min, bound_max)``.

    The masked SDPA path materializes the score matrix, which at HunyuanVideo's
    joint sequence (10 496 tokens, 6 heads per rank) is 1.3 GB in bf16 plus
    the fp32 softmax — on a v5e that sits on top of an 11.6 GB weight shard.
    The kernel never builds it: the window becomes kv segment ids, exactly
    like the block padding in ``_flash_attention``.

    Bounds are laid out per (row, query, 1) by the attention_cte contract;
    the kernel's segment ids are per (batch, key), so each row is treated as
    its own batch element and its window is taken as the union over the
    row's queries (``amin``/``amax`` — device ops, no host sync). That is
    exact whenever the window does not vary across queries within a row,
    which is what every producer in the repo emits (HunyuanVideo's
    ``_keypad_bounds_from_mask``: ``[0, #valid keys)``, uniform). Query-
    varying windows are attention_cte's generality, not a difflet need.
    """
    kernel = _flash_kernel()
    leading = _leading_size(q)
    seq_q, seq_k = int(q.shape[-2]), int(k.shape[-2])
    pad_q, pad_k = _align(seq_q), _align(seq_k)

    shape = q.shape
    # batch=rows, heads=1: segment ids are per batch element, so this is what
    # lets every row carry its own window.
    q4 = q.reshape(leading, 1, seq_q, q.shape[-1])
    k4 = k.reshape(leading, 1, seq_k, k.shape[-1])
    v4 = v.reshape(leading, 1, seq_k, v.shape[-1])
    if pad_q != seq_q or pad_k != seq_k:
        q4 = F.pad(q4, (0, 0, 0, pad_q - seq_q))
        k4 = F.pad(k4, (0, 0, 0, pad_k - seq_k))
        v4 = F.pad(v4, (0, 0, 0, pad_k - seq_k))

    lo = bound_min.reshape(leading, -1).amin(dim=-1, keepdim=True).to(torch.int32)
    hi = bound_max.reshape(leading, -1).amax(dim=-1, keepdim=True).to(torch.int32)
    key_idx = torch.arange(pad_k, device=k.device, dtype=torch.int32).view(1, -1)
    # Segment 0 = attend, 1 = never: real queries carry 0; keys outside the
    # window (and the block padding, which is >= seq_k >= hi) carry 1.
    kv_ids = ((key_idx < lo) | (key_idx >= hi)).to(torch.int32)
    q_ids = torch.zeros(leading, pad_q, dtype=torch.int32, device=q.device)
    if pad_q != seq_q:
        q_ids[:, seq_q:] = 1

    out = kernel.flash_attention(
        q4, k4, v4, causal=False, sm_scale=float(scale),
        q_segment_ids=q_ids, kv_segment_ids=kv_ids,
    )
    return out[:, :, :seq_q, :].reshape(shape[:-1] + (v.shape[-1],))


def attention(
    q,
    k,
    v,
    *,
    scale: float | None = None,
    causal: bool = False,
    attention_mask=None,
    bound_min=None,
    bound_max=None,
    tp_q: bool = False,
    tp_k: bool = False,
    tp_out: bool = False,
    **kwargs,
):
    del tp_q, tp_k, tp_out, kwargs
    # NOTE: the op contract treats scale=None as 1.0, NOT as SDPA's default
    # 1/sqrt(head_dim). Passing None through to SDPA would silently rescale
    # every score.
    scale = 1.0 if scale is None else scale

    if (
        bound_min is not None
        and bound_max is not None
        and attention_mask is None
        and _should_flash(q, k, causal)
    ):
        return _flash_attention_key_bounds(
            q, k, v, scale=scale, bound_min=bound_min, bound_max=bound_max
        )
    attention_mask = _bounds_to_mask(k, bound_min, bound_max, attention_mask)

    if attention_mask is None:
        # The fused kernel removes the score matrix rather than merely
        # bounding it, so it comes first and makes chunking moot when it
        # applies. Measured on a v5e at Wan's self-attention shape (10 heads,
        # 4680): SDPA 7.99 ms at 7.1% MFU against 1.19 ms at 47.9%, and the
        # fused result is *closer* to an fp32 reference (2.8e-3 vs 3.3e-3)
        # because it keeps the softmax statistics in fp32 without ever
        # materializing the matrix. It declines small shapes and any causal or
        # masked call; see _should_flash.
        if _should_flash(q, k, causal):
            return _flash_attention(q, k, v, scale=scale)
        if _should_splash(q, k, causal):
            return _splash_attention(q, k, v, scale=scale)
        if _should_chunk(q, k):
            return _chunked_attention(q, k, v, scale=scale, causal=causal)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

    # SDPA rejects is_causal together with an explicit mask, so fold the causal
    # triangle into the mask when both are present.
    if attention_mask.dtype == torch.bool:
        mask = attention_mask
        if causal:
            q_len, k_len = q.shape[-2], k.shape[-2]
            tri = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril()
            mask = mask & tri
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    additive = attention_mask.to(device=q.device, dtype=q.dtype)
    if causal:
        q_len, k_len = q.shape[-2], k.shape[-2]
        tri = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril()
        additive = additive.masked_fill(~tri, torch.finfo(q.dtype).min)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=additive, scale=scale)


def cross_attention(q, k, v, *, scale: float | None = None, attention_mask=None, **kwargs):
    return attention(
        q, k, v, scale=scale, causal=False, attention_mask=attention_mask, **kwargs
    )


def joint_gather_kv_attention(q, image_k, image_v, text_k, text_v, *, scale: float,
                              constmax_sigma=None, text_valid_len=None):
    """No gather-KV kernel on this backend: the caller all-gathers K/V and calls ``attention``."""
    del q, image_k, image_v, text_k, text_v, scale, constmax_sigma, text_valid_len
    return None


def gather_kv_attention(q, k, v, *, scale: float, constmax_sigma=None):
    """No gather-KV kernel on this backend: the caller all-gathers K/V and calls ``attention``."""
    del q, k, v, scale, constmax_sigma
    return None


def ring_attention(*args, **kwargs):
    raise NotImplementedError(f"ring_attention: {_CP_DEFERRED}")


def joint_ring_attention(*args, **kwargs):
    raise NotImplementedError(f"joint_ring_attention: {_CP_DEFERRED}")


def ulysses_attention(*args, **kwargs):
    raise NotImplementedError(f"ulysses_attention: {_CP_DEFERRED}")


def joint_ulysses_attention(*args, **kwargs):
    raise NotImplementedError(f"joint_ulysses_attention: {_CP_DEFERRED}")


__all__ = [
    "attention",
    "cross_attention",
    "joint_ring_attention",
    "joint_ulysses_attention",
    "gather_kv_attention",
    "joint_gather_kv_attention",
    "ring_attention",
    "ulysses_attention",
]
