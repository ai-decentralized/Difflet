"""Attention for the CUDA backend: ``torch.nn.functional.scaled_dot_product_attention``.

Contract (shared with the CPU oracle and the TPU backend, ``difflet/ops/attention.py``):

* ``scale=None`` means **1.0**, not SDPA's default ``1/sqrt(head_dim)`` — passing
  None through would silently rescale every score.
* ``attention_mask`` is bool (True = attend) or additive; ``bound_min``/``bound_max``
  (both or neither, exclusive with a mask) select a per-query key window, the
  ``attention_cte`` contract from Trainium.
* ``causal`` with an explicit mask folds the triangle into the mask, because SDPA
  rejects ``is_causal`` together with ``attn_mask``; additive masks use
  ``finfo.min`` rather than ``-inf`` so a fully masked row stays finite.
* ``tp_q``/``tp_k``/``tp_out`` are Trainium kernel hints: accepted and ignored.
* Inputs may be ``(B, H, S, D)`` or ``(B*H, S, D)``; SDPA accepts either batch shape.

Kernel selection (flash / cuDNN / efficient / math) is torch's. No ``flash-attn`` dependency.

Context parallelism: ``ulysses_attention`` trades the sequence shard for a head shard with one
``torch.distributed`` all-to-all over the CP group each way, and runs ``attention`` on the local
heads over the whole sequence; ``joint_ulysses_attention`` does the same for a sharded image
stream beside a replicated text stream. ``ring_attention`` keeps the query shard and passes the
K/V shards around the CP group point to point, merging the partial results by their
log-sum-exp; ``joint_ring_attention`` rings the image K/V the same way and folds in the
replicated text K/V as one more partial. Gather-KV needs no op here: the gather-KV hooks return
``None``, so the modeling all-gathers K and V and calls ``attention``.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from difflet.backends.cuda.ops_impl.collectives import (
    gather_from_tensor_model_parallel_region_with_dim,
)
from difflet.backends.cuda.ops_impl.parallel_mesh import get_cp_group, get_mesh_spec


def _bounds_to_mask(k, bound_min, bound_max, attention_mask):
    """attention_cte contract: per query row, keys in [bound_min, bound_max)."""
    if bound_min is None and bound_max is None:
        return attention_mask
    if bound_min is None or bound_max is None:
        raise ValueError("bound_min and bound_max must both be provided")
    if attention_mask is not None:
        raise ValueError("attention_mask and bounds are mutually exclusive")
    key_idx = torch.arange(k.shape[-2], device=k.device).view(1, 1, -1)
    return (key_idx >= bound_min.to(key_idx.device)) & (key_idx < bound_max.to(key_idx.device))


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
    attention_mask = _bounds_to_mask(k, bound_min, bound_max, attention_mask)
    scale = 1.0 if scale is None else scale

    # SDPA's fused kernels (flash / cuDNN / efficient) require 4-D (B, H, S, D); a 3-D
    # (B*H, S, D) call silently takes the math path, which materialises the S×S score
    # matrix per head. Model code folds heads into the batch axis, so lift it here.
    folded = q.dim() == 3
    if folded:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    out = _sdpa(q, k, v, scale=scale, causal=causal, attention_mask=attention_mask)
    return out.squeeze(0) if folded else out


def _sdpa(q, k, v, *, scale: float, causal: bool, attention_mask):
    if attention_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

    q_len, k_len = q.shape[-2], k.shape[-2]
    if attention_mask.dtype == torch.bool:
        mask = attention_mask.to(q.device)
        if causal:
            tri = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril()
            mask = mask & tri
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    additive = attention_mask.to(device=q.device, dtype=q.dtype)
    if causal:
        tri = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril()
        additive = additive.masked_fill(~tri, torch.finfo(q.dtype).min)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=additive, scale=scale)


def cross_attention(q, k, v, *, scale: float | None = None, attention_mask=None, **kwargs):
    kwargs.pop("tp_q", None)
    kwargs.pop("tp_k", None)
    kwargs.pop("tp_out", None)
    return attention(q, k, v, scale=scale, causal=False, attention_mask=attention_mask, **kwargs)


def joint_gather_kv_attention(q, image_k, image_v, text_k, text_v, *, scale: float,
                              constmax_sigma=None, text_valid_len=None):
    """No gather-KV kernel on this backend: the caller all-gathers K/V and calls ``attention``."""
    del q, image_k, image_v, text_k, text_v, scale, constmax_sigma, text_valid_len
    return None


def gather_kv_attention(q, k, v, *, scale: float, constmax_sigma=None):
    """No gather-KV kernel on this backend: the caller all-gathers K/V and calls ``attention``."""
    del q, k, v, scale, constmax_sigma
    return None


def ring_attention(
    q, k, v, *, scale: float, causal: bool = False, token_major: bool = False,
    constmax_ok: bool = True,
):
    """Ring context-parallel self-attention over a sequence sharded on the CP group.

    ``q, k, v``: ``[B, H, S/cp, d]``, or ``[B, S/cp, H, d]`` with ``token_major`` (the
    projections' own layout, as Wan's modeling passes it); the output is ``[B, H, S/cp, d]``
    either way. Every rank's shard has the same length. ``constmax_ok`` selects among the neuron
    backend's ring kernels and is ignored here.

    Each rank keeps its query shard and attends it to every rank's K/V shard in turn
    (``_ring_partials``), and the ``cp`` partial results merge in FP32 by their log-sum-exp into
    the softmax over the whole sequence. The math is one dense softmax; the output differs from
    a single attention call only by rounding, since each partial leaves the kernel in the input
    dtype before the merge. Non-causal only: no caller needs a causal mask across rotated
    shards.
    """
    del constmax_ok
    if causal:
        raise NotImplementedError("ring_attention supports non-causal attention only")
    if token_major:
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if get_mesh_spec().cp == 1:
        return attention(q, k, v, scale=scale)
    out, _ = _ring_partials(q, k, v, scale=scale, group=get_cp_group())
    return out.to(q.dtype)


@torch.compiler.disable
def _ring_partials(q, k, v, *, scale: float, group, local_partial=None):
    """The ring over ``group``: ``q`` (``[B, H, L, d]``) attended to every rank's K/V shard, as
    the merged partial ``(out, lse)``: ``out`` ``[B, H, L, d]`` in FP32 and ``lse`` ``[B, H, L]``,
    each query row's log-sum-exp of its scaled scores over all the keys.

    Round ``i`` attends to the shard that started on the rank ``i`` places before this one.
    Before it attends, the round starts passing that shard to the next rank and receiving the
    following one from the previous rank (``_RingShift``), so on a GPU the transfer runs beside
    the round's attention; ``cp - 1`` transfers in all. Each round's partial folds into the
    running one (``_merge_partials``). Returning the log-sum-exp lets a caller fold in partials
    of its own over other keys. Run eagerly under ``torch.compile``: the point-to-point calls do
    not trace.

    ``local_partial``: a callable returning one more partial ``(out, lse)`` over keys this rank
    holds outside the ring (``joint_ring_attention``'s replicated text), or ``None`` for no
    keys. It runs in the first round, after that round's own partial, while the first transfer
    is still on its way.
    """
    cp = dist.get_world_size(group)
    out = lse = None
    for step in range(cp):
        shift = _RingShift(k, v, group=group) if step < cp - 1 else None
        o_r, l_r = _attention_with_lse(q, k, v, scale=scale)
        if out is None:
            out, lse = o_r.float(), l_r
        else:
            lse = _merge_partials(out, lse, o_r, l_r)
        if step == 0 and local_partial is not None:
            extra = local_partial()
            if extra is not None:
                lse = _merge_partials(out, lse, *extra)
        if shift is not None:
            k, v = shift.wait()
    return out, lse


class _RingShift:
    """This rank's K/V shard on its way to the next rank of ``group`` and the previous rank's on
    its way here, started asynchronously; ``wait()`` returns the received ``(k, v)``.

    Each of K and V goes by one ``all_to_all_single`` whose split sizes send the whole shard to
    the next rank and nothing to the others, so only one shard crosses per round. Not
    ``isend``/``irecv``: the caching allocator holds point-to-point buffers until the
    communicator's stream reaches them on the GPU, and with the host a forward ahead of the GPU
    a 40-layer Wan forward at 480x832x81 reserved about 25 GiB more than it used; a collective's
    buffers are free again at ``wait()``. A shard travels token-major (``[B, S, H, d]``), the
    layout the projections produce, so a head-major view of it is sent without a copy and the
    received shard comes back as the same view.
    """

    def __init__(self, k, v, *, group):
        cp = dist.get_world_size(group)
        me = dist.get_rank(group)
        self._send = [t.transpose(1, 2).contiguous() for t in (k, v)]
        self._recv = [torch.empty_like(t) for t in self._send]
        n = self._send[0].numel()
        to_next = [n if j == (me + 1) % cp else 0 for j in range(cp)]
        from_prev = [n if j == (me - 1) % cp else 0 for j in range(cp)]
        self._works = [
            dist.all_to_all_single(
                r.view(-1), s.view(-1), from_prev, to_next, group=group, async_op=True
            )
            for s, r in zip(self._send, self._recv)
        ]

    def wait(self):
        for work in self._works:
            work.wait()
        return tuple(t.transpose(1, 2) for t in self._recv)


def _attention_with_lse(q, k, v, *, scale: float):
    """Attention on ``[B, H, L, d]`` with each query row's log-sum-exp ``[B, H, L]`` (FP32,
    natural log of the scaled scores' exponential sum), which the ring merge needs and
    ``F.scaled_dot_product_attention`` does not return.

    On CUDA it is SDPA's own flash kernel (``aten._scaled_dot_product_flash_attention``), the
    kernel ``attention`` gets from SDPA for these calls (BF16, head dim up to 256), so each ring
    partial is computed as one GPU computes the whole; it accepts the head-major views of
    token-major tensors as they are. On CPU (the gloo tests) it is the CPU flash kernel.
    """
    if q.is_cuda:
        flash = torch.ops.aten._scaled_dot_product_flash_attention
    else:
        flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
    out, lse = flash(q, k, v, scale=scale)[:2]
    return out, lse


def _merge_partials(out, lse, o_r, l_r):
    """Fold the partial ``(o_r, l_r)`` into the running ``(out, lse)``: ``out`` (FP32) is
    updated in place and the merged log-sum-exp returned.

    Partials over disjoint key sets with log-sum-exps ``a`` and ``b`` combine into
    ``m = log(e^a + e^b)``, and the merged output weighs each by its share of the softmax mass,
    ``e^(a - m)`` and ``e^(b - m)``, which sum to one: ``out + e^(b - m) (o_r - out)``.
    ``logaddexp`` and the weight exponentiate nothing positive, so large scores cannot
    overflow. One of the two may be empty (log-sum-exp ``-inf``, finite output): it weighs 0.
    """
    merged = torch.logaddexp(lse, l_r)
    out.lerp_(o_r.float(), torch.exp(l_r - merged).unsqueeze(-1))
    return merged


def _masked_attention_with_lse(q, k, v, *, scale: float, valid_len):
    """``_attention_with_lse`` with the keys of batch row ``b`` at or past ``valid_len[b]``
    masked for every query (a right-padded text stream), in FP32: dense scores with a
    key-index mask, for a key block as short as a prompt. ``valid_len`` (int ``[B]``) may live
    on the host or the device; nothing waits on it.

    A row with no valid key is the empty partial: output 0 and log-sum-exp ``-inf``, which
    ``_merge_partials`` weighs 0. Subtracting a log-sum-exp floored at FP32's lowest finite
    value keeps its exponentials at 0 rather than ``exp(-inf + inf)``, which is NaN; a row with
    a valid key has a finite log-sum-exp, which the floor leaves as it is.
    """
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)).mul_(scale)
    keys = torch.arange(k.shape[-2], device=k.device)
    padding = keys >= valid_len.to(k.device).view(-1, 1, 1, 1)
    scores.masked_fill_(padding, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = scores.sub_(lse.clamp_min(torch.finfo(torch.float32).min).unsqueeze(-1)).exp_()
    return torch.matmul(probs, v.float()), lse


def joint_ring_attention(
    q,
    image_k,
    image_v,
    text_k,
    text_v,
    *,
    scale: float,
    causal: bool = False,
    text_valid_len=None,
    text_first: bool = False,
    constmax_ok: bool = True,
):
    """Ring context-parallel joint (text + image) attention: image sharded, text replicated.

    ``q``: this rank's joint queries, ``[B, H, S_txt + S_img/cp, d]``, the text and this
    rank's image block in the caller's row order. ``image_k, image_v``: ``[B, H, S_img/cp,
    d]``, this rank's image block. ``text_k, text_v``: ``[B, H, S_txt, d]``, the same on every
    rank. Returns ``[B, H, q.shape[2], d]`` in ``q``'s row order. Every query row attends the
    same keys, so the order of ``q``'s rows is the caller's: ``[text ‖ image]`` (Qwen-Image,
    Flux) and ``[image ‖ text]`` (HunyuanVideo) both pass ``q`` as they built it, and
    ``text_first``, which only the neuron backend's joint kernel needs, is ignored here, as is
    ``constmax_ok``.

    The image K/V go around the CP group as in ``ring_attention`` (``_ring_partials``), with
    the whole joint query block. The text K/V give one more partial, computed once on each
    rank in the ring's first round, never passed on: every rank already holds them, and passing
    them around would count them ``cp`` times. The ``cp + 1`` partials merge by their
    log-sum-exp into the softmax over all ``S_txt + S_img`` keys, up to rounding, as in
    ``ring_attention``.

    ``text_valid_len`` (int ``[B]``, optional): row ``b``'s text keys at or past
    ``text_valid_len[b]`` are padding, masked for every query; the image keys are all valid. The
    masked text partial is dense FP32 (``_masked_attention_with_lse``). A row with no valid text
    key gets the image keys' softmax alone. At ``cp == 1`` this is one ``attention`` over the
    joint keys. Non-causal only, as ``ring_attention``.
    """
    del text_first, constmax_ok
    if causal:
        raise NotImplementedError("joint_ring_attention supports non-causal attention only")
    if get_mesh_spec().cp == 1:
        k, v = (torch.cat(pair, dim=2) for pair in ((image_k, text_k), (image_v, text_v)))
        mask = None
        if text_valid_len is not None:
            keys = torch.arange(k.shape[2], device=k.device)
            valid = image_k.shape[2] + text_valid_len.to(k.device).view(-1, 1, 1, 1)
            mask = keys < valid
        return attention(q, k, v, scale=scale, attention_mask=mask)

    def text_partial():
        if text_k.shape[2] == 0:
            return None
        if text_valid_len is None:
            return _attention_with_lse(q, text_k, text_v, scale=scale)
        return _masked_attention_with_lse(q, text_k, text_v, scale=scale, valid_len=text_valid_len)

    out, _ = _ring_partials(
        q, image_k, image_v, scale=scale, group=get_cp_group(), local_partial=text_partial
    )
    return out.to(q.dtype)


#: How many head blocks ``ulysses_attention`` pipelines its exchange in: the all-to-alls of one
#: block run on the communicator's stream while the previous block attends, so on cards without
#: NVLink most of the exchange hides behind attention. Fewer blocks when the head count does not
#: split evenly, or when a block's attention would be small enough for flash to split its keys
#: (``_head_blocks``).
ULYSSES_HEAD_BLOCKS = 4


class _AllToAll:
    """One all-to-all over ``group`` (``parts`` ranks), started asynchronously: chunk ``j`` of
    ``x`` along ``split_dim`` goes to the group's ``j``-th rank, and ``wait()`` concatenates the
    chunks received along ``concat_dim`` in group-rank order.

    That order is what makes the Ulysses swap exact with no rank-dependent indexing: rank ``r``
    receives head block ``r`` of every rank's sequence block, and the blocks in rank order are
    the whole sequence in its original order. The inverse swap restores head order the same way.
    """

    def __init__(self, x, *, split_dim: int, concat_dim: int, group, parts: int):
        self._send = torch.stack(x.chunk(parts, dim=split_dim))  # row j goes to rank j
        self._recv = torch.empty_like(self._send)
        self._work = dist.all_to_all_single(self._recv, self._send, group=group, async_op=True)
        self._concat_dim = concat_dim

    def wait(self):
        self._work.wait()
        return torch.cat(self._recv.unbind(0), dim=self._concat_dim)


def _check_ulysses_heads(heads: int, cp: int) -> None:
    """The op's precondition on this rank's heads. The GPU flow refuses an uneven split before
    anything loads (``policy.ulysses_heads_refusal``); this guards a direct caller, for which the
    uneven chunks would otherwise fail inside the all-to-all."""
    if heads % cp:
        raise ValueError(
            f"cp_mode='ulysses' needs this rank's head count ({heads}) divisible by "
            f"cp_degree ({cp}): num_attention_heads must be divisible by tp_degree * cp_degree"
        )


def _unsplit_heads(batch: int, seq_len: int, device: torch.device) -> int:
    """The fewest heads one attention call over ``seq_len`` queries and keys needs for torch's
    flash kernel to keep each head's keys in one split.

    Flash splits the keys of a call whose ``batch * heads * ceil(seq_len / 64)`` query tiles
    fill less than 0.8 of twice the SM count (its ``num_splits`` heuristic), and sums the
    splits in a different order from one pass. One GPU attends every head in one call, a
    Ulysses rank a block of a few, so a block below this count rounds differently from one GPU:
    Qwen-Image at 1024x1024 (4096 image tokens and the prompt) on a 188-SM card splits with 4
    heads and not with 5. 1 off CUDA."""
    if device.type != "cuda":
        return 1
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return math.ceil(0.8 * 2 * sms / (batch * math.ceil(seq_len / 64)))


def _head_blocks(heads: int, cp: int, min_heads: int = 1) -> int:
    """The most head blocks, up to ``ULYSSES_HEAD_BLOCKS``, that each split across ``cp``
    ranks evenly and leave each rank at least ``min_heads`` heads per block (one block when
    none does)."""
    fits = [
        n
        for n in range(1, ULYSSES_HEAD_BLOCKS + 1)
        if heads % (n * cp) == 0 and heads // (n * cp) >= min_heads
    ]
    return max(fits, default=1)


def _ulysses_head_blocks(q, k, v, attend, *, group, cp: int, blocks: int):
    """The pipelined Ulysses swap around ``attend``.

    ``q, k, v``: ``[B, H, S/cp, d]``. The heads go through in ``blocks`` blocks
    (``_head_blocks``): every block's q, k and v exchange is started up front and runs in order
    on the communicator's stream; ``attend(index, q, k, v)`` gets block ``index`` as
    ``[B, H_block/cp, S, d]`` as soon as its exchange is done, and its ``[B, H_block/cp, S, d]``
    result starts back right after. Returns ``[B, H, S/cp, d]``.
    """
    exchanges = [
        [_AllToAll(t, split_dim=1, concat_dim=2, group=group, parts=cp) for t in block]
        for block in zip(q.chunk(blocks, dim=1), k.chunk(blocks, dim=1), v.chunk(blocks, dim=1))
    ]
    outputs = [
        _AllToAll(
            attend(index, *(x.wait() for x in exchange)),
            split_dim=2,
            concat_dim=1,
            group=group,
            parts=cp,
        )
        for index, exchange in enumerate(exchanges)
    ]
    return torch.cat([out.wait() for out in outputs], dim=1)


def ulysses_attention(q, k, v, *, scale: float, causal: bool = False):
    """Ulysses context-parallel self-attention over a sequence sharded on the CP group.

    ``q, k, v``: ``[B, H, S/cp, d]`` (``H`` this rank's heads) to ``[B, H, S/cp, d]``. One
    all-to-all trades the sequence shard for a head shard, ``[B, H/cp, S, d]``, so ``attention``
    sees the whole sequence; a second restores the caller's layout. Exact: one dense softmax
    over the full sequence, the same math as gather-KV. Non-causal only: a caller that shards a
    joint ``[text ‖ image]`` sequence (Flux) gets every token back but not in global order, so a
    causal mask would land on the wrong positions.

    The heads go through in blocks (``ULYSSES_HEAD_BLOCKS``): every block's q, k and v exchange
    is started up front and runs in order on the communicator's stream, each block attends as
    soon as its own exchange is done, and its output exchange starts right after. Attention is
    per head, so the blocks give the same result as one exchange of all heads, as long as each
    block has enough heads that flash does not split its keys (``_unsplit_heads``).
    """
    if causal:
        raise NotImplementedError("ulysses_attention supports non-causal attention only")
    cp = get_mesh_spec().cp
    if cp == 1:
        return attention(q, k, v, scale=scale)
    batch, heads, local_len = q.shape[:3]
    _check_ulysses_heads(heads, cp)
    return _ulysses_head_blocks(
        q,
        k,
        v,
        lambda _index, q, k, v: attention(q, k, v, scale=scale),
        group=get_cp_group(),
        cp=cp,
        blocks=_head_blocks(heads, cp, _unsplit_heads(batch, local_len * cp, q.device)),
    )


def _joint_attention(
    q_img, q_txt, image_k, image_v, text_k, text_v, *, scale, key_valid_len, text_first
):
    """One attention over ``[image ‖ text]`` (``[text ‖ image]`` with ``text_first``) on
    matching heads, split back into the two streams. ``key_valid_len`` counts the valid keys
    in ``[image ‖ text]`` order: keys past it are masked for every query, which in the
    text-first order are the text's padding, between the text and the image."""
    streams = [(q_img, image_k, image_v), (q_txt, text_k, text_v)]
    if text_first:
        streams.reverse()
    q, k, v = (torch.cat(parts, dim=2) for parts in zip(*streams))
    mask = None
    if key_valid_len is not None:
        # The same keys are padding for every head and query, so a [B, 1, 1, S] mask that SDPA
        # broadcasts says it all; the bounds form would build a [B*H, S, S] one.
        keys = torch.arange(k.shape[2], device=k.device)
        count = key_valid_len.to(k.device).view(-1, 1, 1, 1)
        if text_first:
            mask = (keys < count - image_k.shape[2]) | (keys >= text_k.shape[2])
        else:
            mask = keys < count
    out = attention(q, k, v, scale=scale, attention_mask=mask)
    first = streams[0][0].shape[2]
    lead, rest = out[:, :, :first], out[:, :, first:]
    return (rest, lead) if text_first else (lead, rest)


def joint_ulysses_attention(
    q_img,
    q_txt,
    image_k,
    image_v,
    text_k,
    text_v,
    *,
    scale: float,
    causal: bool = False,
    key_valid_len=None,
    text_first: bool = False,
):
    """Ulysses context-parallel joint (text + image) attention: image sharded, text replicated.

    ``q_img, image_k, image_v``: ``[B, H, S_img/cp, d]``, this rank's image block.
    ``q_txt, text_k, text_v``: ``[B, H, S_txt, d]``, identical on every rank. Returns
    ``(img_out [B, H, S_img/cp, d], txt_out [B, H, S_txt, d])``, each stream in the sharding it
    arrived with, so each caller re-joins them in its own order (Qwen ``[txt ‖ img]``,
    HunyuanVideo ``[img ‖ txt]``).

    The image stream takes ``ulysses_attention``'s pipelined swap, one head block at a time.
    The text stream is replicated, so it needs no exchange to reach the same heads: this rank
    narrows each block to the heads the swap delivers here, picked by the rank's index in the
    CP group. One attention over ``[image ‖ text]`` on those heads is then the exact joint
    result for both streams. On the way out the image rows take the inverse swap back to the
    sequence shard, and the text rows are all-gathered over heads, restoring the replication
    callers expect.

    ``text_first`` attends ``[text ‖ image]`` instead, for a model whose one-GPU attention
    joins the streams in that order (Qwen-Image): the softmax then sums every query's keys in
    one GPU's order, so the result matches one GPU's bit for bit, not only up to rounding.

    ``key_valid_len`` (int ``[B]`` or None): valid keys per batch row in the joint
    ``[image_full ‖ text]`` order (with ``text_first`` too), for a right-padded text stream;
    the text keys past it are masked for every query. Non-causal only, as
    ``ulysses_attention``.
    """
    if causal:
        raise NotImplementedError("joint_ulysses_attention supports non-causal attention only")

    def joint(q_img, q_txt, k_img, v_img, k_txt, v_txt):
        return _joint_attention(
            q_img,
            q_txt,
            k_img,
            v_img,
            k_txt,
            v_txt,
            scale=scale,
            key_valid_len=key_valid_len,
            text_first=text_first,
        )

    cp = get_mesh_spec().cp
    if cp == 1:
        return joint(q_img, q_txt, image_k, image_v, text_k, text_v)
    batch, heads, local_len = q_img.shape[:3]
    _check_ulysses_heads(heads, cp)
    group = get_cp_group()
    seq_len = local_len * cp + q_txt.shape[2]
    blocks = _head_blocks(heads, cp, _unsplit_heads(batch, seq_len, q_img.device))
    local = heads // (blocks * cp)  # the heads of each block that attend on this rank
    start = dist.get_rank(group) * local
    text = [
        [t.narrow(1, start, local) for t in block]
        for block in zip(
            q_txt.chunk(blocks, dim=1), text_k.chunk(blocks, dim=1), text_v.chunk(blocks, dim=1)
        )
    ]
    text_out = []

    def attend(index, q, k, v):
        q_t, k_t, v_t = text[index]
        img_out, txt_out = joint(q, q_t, k, v, k_t, v_t)
        text_out.append(txt_out)
        return img_out

    img_out = _ulysses_head_blocks(
        q_img, image_k, image_v, attend, group=group, cp=cp, blocks=blocks
    )
    # Every rank's [B, blocks * local, S_txt, d], stacked in group-rank order; block b's heads
    # are rank 0's local ones, then rank 1's, and so on.
    gathered = gather_from_tensor_model_parallel_region_with_dim(
        torch.cat(text_out, dim=1).unsqueeze(0), 0, process_group=group
    )
    s_txt, dim = q_txt.shape[2], q_txt.shape[3]
    txt_out = (
        gathered.view(cp, batch, blocks, local, s_txt, dim)
        .permute(1, 2, 0, 3, 4, 5)
        .reshape(batch, heads, s_txt, dim)
    )
    return img_out, txt_out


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
