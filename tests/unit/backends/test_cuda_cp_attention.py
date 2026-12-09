"""Context-parallel attention on the CUDA backend across real ranks under gloo.

Ulysses, gather-KV, ring and the joint (image sharded, text replicated) Ulysses and ring at cp=2
and cp=4, in FP32, against attention over the whole sequence. The all-to-all, all-gather and
point-to-point calls are backend-agnostic ``torch.distributed`` calls, so CPU ranks under gloo take
the path a ``torchrun`` launch takes on NCCL. Spawned ranks and a file rendezvous, as in
test_cuda_multirank.py.
"""

import datetime
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from difflet.backends.cpu.ops_impl import attention as CPU_A
from difflet.backends.cuda.ops_impl import attention as A
from difflet.backends.cuda.ops_impl import collectives as C
from difflet.backends.cuda.ops_impl import parallel_mesh as pm
from difflet.pipeline.parallel_mesh import MeshSpec

B, H, D = 2, 4, 8
S = 12  # divides by every cp tested
SCALE = D**-0.5


def _bhsd(s, seed, heads=H):
    # Projected token-major [B, S, H, d] seen as [B, H, S, d], as the models hand it over.
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, s, heads, D, generator=g).transpose(1, 2) for _ in range(3))


def _shard(t, rank, cp):
    return t.chunk(cp, dim=2)[rank]


def _check_ulysses(rank, cp):
    q, k, v = _bhsd(S, seed=0)
    out = A.ulysses_attention(*(_shard(t, rank, cp) for t in (q, k, v)), scale=SCALE)
    torch.testing.assert_close(out, _shard(CPU_A.attention(q, k, v, scale=SCALE), rank, cp))


def _check_ulysses_head_blocks(rank, cp):
    # Eight heads go through in several pipelined head blocks at cp=2 and cp=4; a block
    # exchanged or reassembled out of order would put the wrong heads in the output.
    heads = 8
    assert A._head_blocks(heads, cp) > 1
    q, k, v = _bhsd(S, seed=4, heads=heads)
    out = A.ulysses_attention(*(_shard(t, rank, cp) for t in (q, k, v)), scale=SCALE)
    torch.testing.assert_close(out, _shard(CPU_A.attention(q, k, v, scale=SCALE), rank, cp))


def _check_joint_ulysses(rank, cp, heads=H):
    s_txt = 5
    q_img, k_img, v_img = _bhsd(S, seed=1, heads=heads)
    q_txt, k_txt, v_txt = _bhsd(s_txt, seed=2, heads=heads)
    # Joint [image ‖ text] count: row 0's text is right-padded by two keys.
    key_valid_len = S + torch.tensor([s_txt - 2, s_txt], dtype=torch.int32)
    ref_img, ref_txt = CPU_A.joint_ulysses_attention(
        q_img, q_txt, k_img, v_img, k_txt, v_txt, scale=SCALE, key_valid_len=key_valid_len
    )
    img, txt = A.joint_ulysses_attention(
        _shard(q_img, rank, cp),
        q_txt,
        _shard(k_img, rank, cp),
        _shard(v_img, rank, cp),
        k_txt,
        v_txt,
        scale=SCALE,
        key_valid_len=key_valid_len,
    )
    torch.testing.assert_close(img, _shard(ref_img, rank, cp))
    torch.testing.assert_close(txt, ref_txt)
    # The text stream leaves replicated: every rank holds the same output, bit for bit.
    every = [torch.empty_like(txt) for _ in range(cp)]
    dist.all_gather(every, txt.contiguous())
    assert all(torch.equal(t, every[0]) for t in every)


def _check_joint_ulysses_head_blocks(rank, cp):
    # Eight heads in several pipelined head blocks: the text narrowed on each rank and gathered
    # back must line up with the image heads of the same block.
    assert A._head_blocks(8, cp) > 1
    _check_joint_ulysses(rank, cp, heads=8)


def _check_joint_ulysses_text_first(rank, cp):
    # text_first attends one process's [text ‖ image] (Qwen-Image's order): on every rank's
    # heads the same attention call, so the same bits, with and without a padded text row.
    s_txt = 5
    q_img, k_img, v_img = _bhsd(S, seed=1, heads=8)
    q_txt, k_txt, v_txt = _bhsd(s_txt, seed=2, heads=8)
    q, k, v = (torch.cat(p, dim=2) for p in ((q_txt, q_img), (k_txt, k_img), (v_txt, v_img)))
    keys = torch.arange(s_txt + S)
    for valid in (None, torch.tensor([s_txt - 2, s_txt])):
        mask = None
        if valid is not None:
            # The padding sits between the text and the image in this order.
            mask = ((keys < valid.view(-1, 1)) | (keys >= s_txt)).view(B, 1, 1, -1)
        ref = A.attention(q, k, v, scale=SCALE, attention_mask=mask)
        img, txt = A.joint_ulysses_attention(
            _shard(q_img, rank, cp),
            q_txt,
            _shard(k_img, rank, cp),
            _shard(v_img, rank, cp),
            k_txt,
            v_txt,
            scale=SCALE,
            key_valid_len=None if valid is None else S + valid,
            text_first=True,
        )
        assert torch.equal(img, _shard(ref[:, :, s_txt:], rank, cp))
        assert torch.equal(txt, ref[:, :, :s_txt])


def _check_ulysses_blocks_large_enough_for_flash(rank, cp):
    # Both ops ask _unsplit_heads with the whole sequence (the joint one: image and text) and
    # pipeline only blocks with at least that many heads on each rank; here every head at once.
    asked, used = [], []
    pipelined = A._ulysses_head_blocks

    def unsplit(batch, seq_len, device):
        asked.append((batch, seq_len))
        return 8 // cp

    def spy(*args, blocks, **kwargs):
        used.append(blocks)
        return pipelined(*args, blocks=blocks, **kwargs)

    real = A._unsplit_heads
    A._unsplit_heads, A._ulysses_head_blocks = unsplit, spy
    try:
        _check_ulysses_head_blocks(rank, cp)
        _check_joint_ulysses(rank, cp, heads=8)
    finally:
        A._unsplit_heads, A._ulysses_head_blocks = real, pipelined
    assert asked == [(B, S), (B, S + 5)]
    assert used == [1, 1]


def _check_gather_kv(rank, cp):
    # The models' route: stack this rank's K,V, gather the sequence over the CP group, attend.
    q, k, v = _bhsd(S, seed=3)
    ref = CPU_A.attention(q, k, v, scale=SCALE)
    group = pm.get_cp_group()
    # [2, B, H, S/cp, d] gathers on dim 3 (Flux, Wan); token-major [2, B, S/cp, H, d] on dim 2
    # (Qwen-Image, HunyuanVideo).
    for gather_dim, layout in ((3, lambda t: t), (2, lambda t: t.transpose(1, 2))):
        kv = torch.stack([layout(_shard(k, rank, cp)), layout(_shard(v, rank, cp))])
        kv = C.gather_from_tensor_model_parallel_region_with_dim(
            kv, gather_dim, process_group=group
        )
        k_full, v_full = (layout(t) for t in kv.unbind(0))
        out = A.attention(_shard(q, rank, cp), k_full, v_full, scale=SCALE)
        torch.testing.assert_close(out, _shard(ref, rank, cp))


def _check_ring(rank, cp):
    # Every rank's K/V shard visits every rank once: a shard sent the wrong way, or one round
    # too few or too many, attends some keys twice and others never.
    q, k, v = _bhsd(S, seed=5)
    shards = [_shard(t, rank, cp) for t in (q, k, v)]
    out = A.ring_attention(*shards, scale=SCALE)
    torch.testing.assert_close(out, _shard(CPU_A.attention(q, k, v, scale=SCALE), rank, cp))
    # Token-major shards, as Wan's modeling passes them: the same output, head-major.
    token_major = A.ring_attention(*(t.transpose(1, 2) for t in shards), scale=SCALE,
                                   token_major=True)
    torch.testing.assert_close(token_major, out, rtol=0, atol=0)
    # The merged log-sum-exp is the whole row's: what a caller folding in other keys needs.
    _, lse = A._ring_partials(*shards, scale=SCALE, group=pm.get_cp_group())
    scores = _shard(q, rank, cp) @ k.transpose(-1, -2) * SCALE
    torch.testing.assert_close(lse, torch.logsumexp(scores, dim=-1))


def _check_ring_large_scores(rank, cp):
    # Scores up to about 160: their exponentials overflow FP32 (past ~88), so a merge that
    # exponentiated a log-sum-exp itself would return inf or NaN.
    q, k, v = _bhsd(S, seed=6)
    q = q * 40
    out = A.ring_attention(*(_shard(t, rank, cp) for t in (q, k, v)), scale=SCALE)
    torch.testing.assert_close(out, _shard(CPU_A.attention(q, k, v, scale=SCALE), rank, cp))


def _joint_ring_case(rank, cp, *, seed, text_first, text_valid_len=None, q_scale=1.0):
    """This rank's ``joint_ring_attention`` output and the reference rows: one process's joint
    attention over every image key and the text (the CPU oracle), at the rows the rank holds."""
    s_txt = 5
    q_img, k_img, v_img = _bhsd(S, seed=seed)
    q_txt, k_txt, v_txt = _bhsd(s_txt, seed=seed + 1)
    q_img, q_txt = q_img * q_scale, q_txt * q_scale
    rows = [q_txt, q_img] if text_first else [q_img, q_txt]
    ref = CPU_A.joint_ring_attention(
        torch.cat(rows, dim=2),
        k_img,
        v_img,
        k_txt,
        v_txt,
        scale=SCALE,
        text_valid_len=text_valid_len,
    )
    ref_txt, ref_img = (
        (ref[:, :, :s_txt], ref[:, :, s_txt:]) if text_first else (ref[:, :, S:], ref[:, :, :S])
    )
    local = [q_txt, _shard(q_img, rank, cp)]
    want = [ref_txt, _shard(ref_img, rank, cp)]
    if not text_first:
        local.reverse()
        want.reverse()
    out = A.joint_ring_attention(
        torch.cat(local, dim=2),
        _shard(k_img, rank, cp),
        _shard(v_img, rank, cp),
        k_txt,
        v_txt,
        scale=SCALE,
        text_valid_len=text_valid_len,
        text_first=text_first,
    )
    return out, torch.cat(want, dim=2)


def _check_joint_ring(rank, cp):
    # Image keys ring, the text joins once: a text partial counted on every round, a shard sent
    # the wrong way or a round missed attends some keys twice and others never. Both row orders
    # (Qwen-Image and Flux put the text first, HunyuanVideo last) take q as it comes.
    for text_first in (True, False):
        out, want = _joint_ring_case(rank, cp, seed=7, text_first=text_first)
        torch.testing.assert_close(out, want)


def _check_joint_ring_padded_text(rank, cp):
    # A right-padded text stream: row 0 has no valid text key (its softmax is the image keys'
    # alone, never NaN), row 1 two padded keys. As a host and as a device-side count.
    for valid in (torch.tensor([0, 3], dtype=torch.int32), torch.tensor([5, 3])):
        for text_first in (True, False):
            out, want = _joint_ring_case(
                rank, cp, seed=9, text_first=text_first, text_valid_len=valid
            )
            torch.testing.assert_close(out, want)


def _check_joint_ring_large_scores(rank, cp):
    # Scores up to about 160 on the image and the text keys, with a masked text row: an
    # overflowing merge returns inf or NaN. FP32 holds a score of 160 to about 1e-5, which the
    # softmax carries into every output (the oracle's too), hence the looser tolerance.
    for valid in (None, torch.tensor([0, 3])):
        out, want = _joint_ring_case(
            rank, cp, seed=11, text_first=True, text_valid_len=valid, q_scale=40.0
        )
        torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-4)


def _check_joint_ring_lse(rank, cp):
    # The ring with the text partial folded in returns each row's log-sum-exp over every image
    # key and the valid text keys; -inf would mean a row lost its keys, NaN a poisoned merge.
    s_txt, valid = 5, torch.tensor([0, 3])
    q, k_img, v_img = _bhsd(S, seed=13)
    _, k_txt, v_txt = _bhsd(s_txt, seed=14)
    q_local = _shard(q, rank, cp)
    _, lse = A._ring_partials(
        q_local,
        _shard(k_img, rank, cp),
        _shard(v_img, rank, cp),
        scale=SCALE,
        group=pm.get_cp_group(),
        local_partial=lambda: A._masked_attention_with_lse(
            q_local, k_txt, v_txt, scale=SCALE, valid_len=valid
        ),
    )
    keys = torch.cat([k_img, k_txt], dim=2)
    scores = q_local @ keys.transpose(-1, -2) * SCALE
    padding = torch.arange(S + s_txt) >= S + valid.view(-1, 1, 1, 1)
    want = torch.logsumexp(scores.masked_fill(padding, float("-inf")), dim=-1)
    torch.testing.assert_close(lse, want)


def _check_uneven_heads_refused(rank, cp):
    # cp + 1 heads never divide by cp; every rank refuses before any collective.
    x = torch.zeros(1, cp + 1, cp, D)
    message = rf"head count \({cp + 1}\) divisible by cp_degree \({cp}\)"
    with pytest.raises(ValueError, match=message):
        A.ulysses_attention(x, x, x, scale=SCALE)
    t = x[:, :, :1]
    with pytest.raises(ValueError, match=message):
        A.joint_ulysses_attention(x, t, x, x, t, t, scale=SCALE)


CHECKS = {
    "ulysses": _check_ulysses,
    "ulysses_head_blocks": _check_ulysses_head_blocks,
    "joint_ulysses_padded_text": _check_joint_ulysses,
    "joint_ulysses_head_blocks": _check_joint_ulysses_head_blocks,
    "joint_ulysses_text_first": _check_joint_ulysses_text_first,
    "ulysses_blocks_large_enough_for_flash": _check_ulysses_blocks_large_enough_for_flash,
    "gather_kv": _check_gather_kv,
    "ring": _check_ring,
    "ring_large_scores": _check_ring_large_scores,
    "joint_ring": _check_joint_ring,
    "joint_ring_padded_text": _check_joint_ring_padded_text,
    "joint_ring_large_scores": _check_joint_ring_large_scores,
    "joint_ring_lse": _check_joint_ring_lse,
    "uneven_heads_refused": _check_uneven_heads_refused,
}


def _worker(rank: int, cp: int, check: str, init_file: str) -> None:
    os.environ.update(WORLD_SIZE=str(cp), RANK=str(rank), LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=cp,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        pm.init_parallel_mesh(MeshSpec(cp=cp))
        assert isinstance(pm.get_cp_group(), dist.ProcessGroup)
        # Under gloo, new_group connects its ranks pairwise. A check that runs no collective
        # (the refusal) would let a fast rank tear down and exit while a slower one is still
        # connecting, which fails that rank with "connectFullMesh ... Connection closed by
        # peer". Meet once every rank has built every group.
        dist.barrier()
        CHECKS[check](rank, cp)
    finally:
        pm.destroy_parallel_mesh()
        dist.destroy_process_group()


@pytest.mark.multirank
@pytest.mark.parametrize("check", list(CHECKS))
@pytest.mark.parametrize("cp", [2, 4])
def test_context_parallel_attention_on_gloo_ranks(tmp_path, monkeypatch, cp, check):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is unavailable in this torch build")
    # Spawned children unpickle ``_worker`` by its --import-mode=importlib module name, which
    # resolves under tests/ (see test_cuda_multirank.py).
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    mp.spawn(_worker, args=(cp, check, str(tmp_path / "rendezvous")), nprocs=cp, join=True)
    assert not dist.is_initialized()
