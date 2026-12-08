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
heads over the whole sequence. Gather-KV needs no op here: the gather-KV hooks return ``None``,
so the modeling all-gathers K and V and calls ``attention``. Ring attention (``ring_attention``,
``joint_ring_attention``) and the joint text + image Ulysses variant are not implemented; they
raise naming the ``--cp-mode`` to use instead.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from difflet.backends.cuda.ops_impl.parallel_mesh import get_cp_group, get_mesh_spec


def _cp_mode_not_implemented(op: str, instead: str) -> NotImplementedError:
    return NotImplementedError(
        f"{op} is not implemented on the CUDA backend yet; use --cp-mode {instead}"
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


def ring_attention(*args, **kwargs):
    raise _cp_mode_not_implemented("ring attention (--cp-mode ring)", "ulysses or gather_kv")


def joint_ring_attention(*args, **kwargs):
    raise _cp_mode_not_implemented(
        "ring attention over a joint text + image sequence (--cp-mode ring)", "gather_kv"
    )


#: How many head blocks ``ulysses_attention`` pipelines its exchange in: the all-to-alls of one
#: block run on the communicator's stream while the previous block attends, so on cards without
#: NVLink most of the exchange hides behind attention. Fewer blocks when the head count does not
#: split evenly (``_head_blocks``).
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


def _head_blocks(heads: int, cp: int) -> int:
    """The most head blocks, up to ``ULYSSES_HEAD_BLOCKS``, that each split across ``cp``
    ranks evenly."""
    return max(n for n in range(1, ULYSSES_HEAD_BLOCKS + 1) if heads % (n * cp) == 0)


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
    per head, so the blocks give the same result as one exchange of all heads.
    """
    if causal:
        raise NotImplementedError("ulysses_attention supports non-causal attention only")
    cp = get_mesh_spec().cp
    if cp == 1:
        return attention(q, k, v, scale=scale)
    _check_ulysses_heads(q.shape[1], cp)
    group = get_cp_group()
    blocks = _head_blocks(q.shape[1], cp)
    exchanges = [
        [_AllToAll(t, split_dim=1, concat_dim=2, group=group, parts=cp) for t in block]
        for block in zip(q.chunk(blocks, dim=1), k.chunk(blocks, dim=1), v.chunk(blocks, dim=1))
    ]
    outputs = [
        _AllToAll(
            attention(*(x.wait() for x in exchange), scale=scale),
            split_dim=2,
            concat_dim=1,
            group=group,
            parts=cp,
        )
        for exchange in exchanges
    ]
    return torch.cat([out.wait() for out in outputs], dim=1)


def joint_ulysses_attention(*args, **kwargs):
    raise _cp_mode_not_implemented(
        "Ulysses attention over a joint text + image sequence (--cp-mode ulysses)", "gather_kv"
    )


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
