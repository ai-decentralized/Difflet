"""CUDA attention ops.

Runs on CPU tensors: SDPA has a CPU path, so the contract — scale=None means 1.0,
masks, bounds, causal — is pinned here; the kernel choice is only observable on a GPU.
Mirrors the attention block of test_tpu_layers.py.
"""

from types import SimpleNamespace

import pytest
import torch

from difflet.backends.cpu.ops_impl import attention as CPU_A
from difflet.backends.cuda.ops_impl import attention as A
from difflet.backends.cuda.ops_impl import parallel_mesh as pm
from difflet.pipeline.parallel_mesh import MeshSpec


def _qkv(b=1, h=2, s=4, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(b, h, s, d, generator=g) for _ in range(3))


def test_attention_matches_cpu_reference_unmasked():
    q, k, v = _qkv()
    assert torch.allclose(
        A.attention(q, k, v, scale=0.3), CPU_A.attention(q, k, v, scale=0.3), atol=1e-5
    )


def test_attention_scale_none_means_one_not_sdpa_default():
    q, k, v = _qkv()
    ref = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)).float(), -1), v)
    assert torch.allclose(A.attention(q, k, v, scale=None), ref, atol=1e-5)


def test_attention_causal_masks_the_future():
    q, k, v = _qkv(h=1)
    out = A.attention(q, k, v, scale=1.0, causal=True)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-5)
    assert torch.allclose(out, CPU_A.attention(q, k, v, scale=1.0, causal=True), atol=1e-5)


def test_attention_bool_mask_and_causal_combine():
    q, k, v = _qkv(h=1)
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask[:, 1] = False  # nobody may attend to key 1
    out = A.attention(q, k, v, scale=1.0, causal=True, attention_mask=mask)
    ref = CPU_A.attention(q, k, v, scale=1.0, causal=True, attention_mask=mask)
    assert torch.allclose(out, ref, atol=1e-5)
    # query 2 sees keys {0, 2} only: never key 1 (mask) nor key 3 (causal)
    assert torch.allclose(out[0, 0, 1], v[0, 0, 0], atol=1e-5)


def test_attention_additive_mask_uses_finfo_min():
    q, k, v = _qkv(h=1)
    additive = torch.zeros(4, 4)
    additive[0, :] = torch.finfo(torch.float32).min  # query 0 fully masked
    out = A.attention(q, k, v, scale=1.0, causal=True, attention_mask=additive)
    assert torch.isfinite(out).all()
    ref = CPU_A.attention(q, k, v, scale=1.0, causal=True, attention_mask=additive)
    assert torch.allclose(out[0, 0, 1:], ref[0, 0, 1:], atol=1e-5)


def test_attention_bounds_select_a_key_window():
    q, k, v = _qkv(h=1)
    bound_min = torch.zeros(1, 1, 1, dtype=torch.long)
    bound_max = torch.full((1, 1, 1), 2, dtype=torch.long)
    out = A.attention(q, k, v, scale=1.0, bound_min=bound_min, bound_max=bound_max)
    ref = CPU_A.attention(q, k, v, scale=1.0, bound_min=bound_min, bound_max=bound_max)
    assert torch.allclose(out, ref, atol=1e-5)


def test_attention_bounds_require_both_ends():
    q, k, v = _qkv(h=1)
    with pytest.raises(ValueError, match="both be provided"):
        A.attention(q, k, v, bound_min=torch.zeros(1, 1, 1, dtype=torch.long))


def test_attention_bounds_and_mask_are_mutually_exclusive():
    q, k, v = _qkv(h=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        A.attention(
            q,
            k,
            v,
            bound_min=torch.zeros(1, 1, 1, dtype=torch.long),
            bound_max=torch.full((1, 1, 1), 4, dtype=torch.long),
            attention_mask=torch.ones(4, 4, dtype=torch.bool),
        )


def test_attention_accepts_heads_folded_into_batch():
    # difflet model code passes (B*heads, S, D); SDPA wants a batch of matrices either way.
    q, k, v = (t.reshape(2, 4, 8) for t in _qkv())
    assert torch.allclose(
        A.attention(q, k, v, scale=1.0), CPU_A.attention(q, k, v, scale=1.0), atol=1e-5
    )


def test_cross_attention_forces_tp_flags_off_and_no_causal():
    q, k, v = _qkv(h=1)
    out = A.cross_attention(q, k, v, scale=1.0, tp_q=True, tp_k=True, tp_out=True)
    assert torch.allclose(out, CPU_A.attention(q, k, v, scale=1.0), atol=1e-5)


@pytest.fixture
def cp1_mesh():
    # Ulysses reads the CP degree from the mesh; cp=1 is the single-process case. Multi-rank
    # Ulysses runs under gloo in test_cuda_cp_attention.py.
    pm.destroy_parallel_mesh()
    pm.init_parallel_mesh(MeshSpec())
    yield
    pm.destroy_parallel_mesh()


def test_ulysses_at_cp1_is_local_attention(cp1_mesh):
    q, k, v = _qkv()
    assert torch.equal(A.ulysses_attention(q, k, v, scale=0.3), A.attention(q, k, v, scale=0.3))


def test_joint_ulysses_at_cp1_masks_padded_text_like_the_cpu_reference(cp1_mesh):
    q_img, k_img, v_img = _qkv(b=2, s=6, seed=1)
    q_txt, k_txt, v_txt = _qkv(b=2, s=3, seed=2)
    key_valid_len = torch.tensor([6 + 1, 6 + 3], dtype=torch.int32)  # row 0: two padded keys
    args = (q_img, q_txt, k_img, v_img, k_txt, v_txt)
    out = A.joint_ulysses_attention(*args, scale=0.3, key_valid_len=key_valid_len)
    ref = CPU_A.joint_ulysses_attention(*args, scale=0.3, key_valid_len=key_valid_len)
    for got, want in zip(out, ref):
        torch.testing.assert_close(got, want)


def test_joint_ulysses_refuses_causal():
    q, k, v = _qkv()
    with pytest.raises(NotImplementedError, match="non-causal attention only"):
        A.joint_ulysses_attention(q, q, k, v, k, v, scale=1.0, causal=True)


def test_ring_at_cp1_is_local_attention(cp1_mesh):
    q, k, v = _qkv()
    local = A.attention(q, k, v, scale=0.3)
    assert torch.equal(A.ring_attention(q, k, v, scale=0.3), local)
    token_major = (t.transpose(1, 2) for t in (q, k, v))
    assert torch.equal(A.ring_attention(*token_major, scale=0.3, token_major=True), local)


def test_ring_refuses_causal():
    q, k, v = _qkv()
    with pytest.raises(NotImplementedError, match="non-causal attention only"):
        A.ring_attention(q, k, v, scale=1.0, causal=True)


@pytest.mark.parametrize("text_valid_len", [None, torch.tensor([1, 3])])
def test_joint_ring_at_cp1_is_joint_attention_like_the_cpu_reference(cp1_mesh, text_valid_len):
    q, k_img, v_img = _qkv(b=2, s=9, seed=1)
    _, k_txt, v_txt = _qkv(b=2, s=3, seed=2)
    args = (q, k_img, v_img, k_txt, v_txt)
    out = A.joint_ring_attention(*args, scale=0.3, text_valid_len=text_valid_len)
    ref = CPU_A.joint_ring_attention(*args, scale=0.3, text_valid_len=text_valid_len)
    torch.testing.assert_close(out, ref)


def test_joint_ring_refuses_causal():
    q, k, v = _qkv()
    with pytest.raises(NotImplementedError, match="non-causal attention only"):
        A.joint_ring_attention(q, k, v, k, v, scale=1.0, causal=True)


@pytest.mark.parametrize(
    "heads,cp,min_heads,blocks",
    [
        (40, 2, 1, 4),
        (40, 4, 1, 2),
        (24, 2, 1, 4),
        (6, 2, 1, 3),
        (2, 2, 1, 1),
        (5, 5, 1, 1),
        # Blocks of at least min_heads heads per rank: Qwen-Image's 24 at 1024x1024 (5).
        (24, 2, 5, 2),
        (40, 2, 5, 4),
        (24, 2, 13, 1),  # none reaches it: one block, every head in one call
    ],
)
def test_ulysses_pipelines_the_most_head_blocks_that_split_evenly(heads, cp, min_heads, blocks):
    assert A.ULYSSES_HEAD_BLOCKS == 4
    assert A._head_blocks(heads, cp, min_heads) == blocks


@pytest.mark.parametrize(
    "batch,seq_len,heads",
    [
        (1, 4096 + 37, 5),  # 65 query tiles: 4 x 65 < 0.8 x 2 x 188 <= 5 x 65
        (2, 4096 + 37, 3),
        (1, 32760 + 512, 1),  # Wan 2.2 at 480x832x81: every block is large enough
    ],
)
def test_unsplit_heads_follows_flash_s_split_heuristic(monkeypatch, batch, seq_len, heads):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=188),
    )
    assert A._unsplit_heads(batch, seq_len, torch.device("cuda", 0)) == heads
    assert A._unsplit_heads(batch, seq_len, torch.device("cpu")) == 1


def test_ulysses_refuses_causal():
    q, k, v = _qkv()
    with pytest.raises(NotImplementedError, match="non-causal attention only"):
        A.ulysses_attention(q, k, v, scale=1.0, causal=True)


def test_heads_folded_inputs_reach_sdpa_as_four_dimensional(monkeypatch):
    # On a GPU, SDPA picks the flash kernel for (B, H, S, D) but falls back to the
    # math path (materialised S×S scores) for the (B*H, S, D) layout difflet's model code
    # passes. The backend must present 4-D tensors to SDPA whatever the caller's layout.
    import torch.nn.functional as F

    seen = []
    real = F.scaled_dot_product_attention

    def spy(q, k, v, **kw):
        seen.append(q.ndim)
        return real(q, k, v, **kw)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    q, k, v = (t.reshape(2, 4, 8) for t in _qkv())
    out = A.attention(q, k, v, scale=1.0)
    assert seen == [4], seen
    assert tuple(out.shape) == (2, 4, 8)
    assert torch.allclose(out, CPU_A.attention(q, k, v, scale=1.0), atol=1e-5)
