"""The MAGI-2 MLP-block CPU reference (difflet/backends/neuron/magi2/mlp/reference.py) against vllm-omni's
own modules at small shapes, and the EP simulation (the kernels' algorithm) against the reference.

vllm-omni is not installed in the Neuron venv; its MAGI-2 package runs on CPU from a copy whose vllm
framework imports are shimmed (MAGI2_VLLM_OMNI_SHIM; not part of this repo). Without
it, the vllm-omni comparisons skip; the EP-simulation tests always run.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

from difflet.backends.neuron.magi2.mlp import reference as ref

SHIM = os.environ.get("MAGI2_VLLM_OMNI_SHIM", "")

#: 3 heads x 16 experts on 8 ranks (6 experts a rank): heads straddle ranks like the release's
#: 12 x 256 on 32 ranks (ranks 2 and 5 own experts of two heads).
SMALL = ref.MoEDims(hidden=192, heads=3, experts=16, top_k=6, d_expert=40, d_shared=48, d_msse=32, ranks=8)


def _vllm():
    if not os.path.isdir(SHIM):
        pytest.skip(f"vllm-omni shim not found at {SHIM}")
    if SHIM not in sys.path:
        sys.path.insert(0, SHIM)
    try:
        from vllm_omni.diffusion.models.magi2 import modeling_magi2
        from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
        from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
    except ImportError as exc:  # pragma: no cover - depends on the host
        pytest.skip(f"vllm-omni MAGI-2 package not importable: {exc}")
    return modeling_magi2, ModalityDispatcher, Magi2MoEConfig, Magi2PreviewConfig


def _vllm_moe_layer(dims: ref.MoEDims, w: ref.MoEWeights):
    modeling, _, MoECfg, Cfg = _vllm()
    cfg = Cfg(hidden_size=dims.hidden, head_dim=dims.hidden // 4, num_query_groups=4, params_dtype=torch.bfloat16,
              moe=MoECfg(num_heads=dims.heads, num_experts=dims.experts, top_k=dims.top_k,
                         expert_intermediate_size=dims.d_expert, shared_expert_intermediate_size=dims.d_shared,
                         modality_shared_expert_intermediate_size=dims.d_msse, routing_scale=dims.route_scale))
    layer = modeling.Magi2MultiHeadMoELayer(cfg)
    with torch.no_grad():
        layer.split_linear.weight.copy_(w.split)
        layer.merge_linear.weight.copy_(w.merge)
        layer.shared_expert_fc1.weight.copy_(w.shared_fc1)
        layer.shared_expert_fc2.weight.copy_(w.shared_fc2)
        layer.modality_specific_shared_expert_fc1.weight.copy_(w.msse_fc1.reshape(-1, dims.hidden))
        layer.modality_specific_shared_expert_fc2.weight.copy_(w.msse_fc2.reshape(-1, w.msse_fc2.shape[-1]))
        moe = layer.moe_mlp
        moe.gate.copy_(w.gate)
        moe.W_gate.copy_(w.w_gate)
        moe.W_up.copy_(w.w_up)
        moe.W_down.copy_(w.w_down)
        moe.router.expert_bias_ema.copy_(w.bias)
    return layer


def _dispatcher(seg_bounds, n):
    _, ModalityDispatcher, _, _ = _vllm()
    modality, _ = ref.row_modality(seg_bounds, n)
    return ModalityDispatcher(modality.to(torch.int32), 3)


def _xn(n, hidden, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, hidden, generator=g).to(torch.bfloat16)


@pytest.mark.parametrize("seg_bounds", [(40, 64, 96), (96, 96, 96), (0, 13, 70)])
def test_moe_block_ref_is_bitwise_vllm_omni(seg_bounds):
    """All rows valid in the reference sense (no tail pad: text_end = n), mixed modality tiles included."""
    n = seg_bounds[2]
    w = ref.random_moe_weights(SMALL, seed=1)
    layer = _vllm_moe_layer(SMALL, w)
    xn = _xn(n, SMALL.hidden, seed=2)
    md = _dispatcher(seg_bounds, n)
    with torch.no_grad():
        # Magi2TransformerLayer: route_input's split_linear, moe_mlp, then combine (pre_norm is the glue's).
        # The dispatcher permutation is the identity in MAGI-2's [video | audio | text] layout.
        expect = layer.combine(xn, layer.moe_mlp(layer.split_linear(xn)), md)
        got = ref.moe_block_ref(xn, w, seg_bounds, SMALL)
    assert torch.equal(got, expect)


def test_route_is_bitwise_vllm_omni():
    _vllm()
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import compute_topk_probs_and_indices

    w = ref.random_moe_weights(SMALL, seed=3)
    xs = _xn(80, SMALL.hidden, seed=4).view(80, SMALL.heads, SMALL.d_head)
    probs, idx = ref.route(xs, w.gate, w.bias, SMALL)
    logits = torch.einsum("hsd,hed->hse", xs.transpose(0, 1).float(), w.gate.view(SMALL.heads, SMALL.experts, -1))
    p2, i2 = compute_topk_probs_and_indices(logits, SMALL.top_k, expert_bias=w.bias.view(SMALL.heads, -1))
    assert torch.equal(idx, i2) and torch.equal(probs, p2 * SMALL.route_scale)


def test_dense_mlp_ref_is_bitwise_vllm_omni():
    modeling, _, _, Cfg = _vllm()
    cfg = Cfg(hidden_size=128, head_dim=32, num_query_groups=4, intermediate_factor=1.5, params_dtype=torch.bfloat16)
    mlp = modeling.Magi2MLP(cfg, num_modality=3)
    I = mlp.intermediate_size
    g = torch.Generator().manual_seed(5)
    w = ref.DenseWeights(up_gate=(torch.randn(3, 2 * I, 128, generator=g) * 0.09).to(torch.bfloat16),
                         down=(torch.randn(3, 128, I, generator=g) * 0.09).to(torch.bfloat16))
    with torch.no_grad():
        mlp.up_gate_proj.weight.copy_(w.up_gate.reshape(-1, 128))
        mlp.down_proj.weight.copy_(w.down.reshape(-1, I))
    seg = (50, 77, 100)
    xn = _xn(100, 128, seed=6)
    md = _dispatcher(seg, 100)
    with torch.no_grad():
        from vllm_omni.diffusion.models.magi2.common_layers import swiglu7

        expect = mlp.down_proj(swiglu7(mlp.up_gate_proj(xn, md)), md)  # Magi2MLP.forward after pre_norm
    assert torch.equal(ref.dense_mlp_ref(xn, w, seg), expect)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("placement", ["contiguous", "shuffled"])
def test_ep_sim_matches_reference(placement):
    """The kernel algorithm (EP dispatch, fp32 accumulation, one fp32 output chain) against the reference
    on every rank: same routing; outputs equal to bf16 rounding noise. Tail pad rows are not routed."""
    dims = SMALL
    w = ref.random_moe_weights(dims, seed=7)
    S = 48
    seg = torch.tensor([[S, S, S]] * dims.ranks)
    seg[3] = torch.tensor([20, 31, 40])  # a rank holding the modality boundaries and 8 pad rows
    seg[7] = torch.tensor([0, 0, 30])  # text then pad
    pl = ref.Placement.contiguous(dims)
    if placement == "shuffled":  # experts permuted within the owner ranks of each head (same comm)
        g = torch.Generator().manual_seed(8)
        e = pl.experts.clone()
        for h in range(dims.heads):
            owners = pl.owners_of(h, dims)
            mask = (e[owners] // dims.experts) == h
            vals = e[owners][mask]
            sub = e[owners]
            sub[mask] = vals[torch.randperm(vals.numel(), generator=g)]
            e[owners] = sub
        pl = ref.Placement(e)
        assert all(pl.heads_of(r, dims) == ref.Placement.contiguous(dims).heads_of(r, dims) for r in range(dims.ranks))
    xn = torch.stack([_xn(S, dims.hidden, seed=100 + r) for r in range(dims.ranks)])
    got = ref.moe_block_ep_sim(xn, seg, w, dims, pl)
    worst = 0.0
    for r in range(dims.ranks):
        n_valid = int(seg[r, 2])
        expect = ref.moe_block_ref(xn[r, :n_valid], w, tuple(seg[r].tolist()), dims)
        worst = max(worst, _rel(got[r, :n_valid], expect))
        # pad rows: routed part 0, shared + text msse still computed (finite)
        assert torch.isfinite(got[r]).all()
    assert worst < 1e-2, worst


def test_ep_sim_pad_rows_have_no_routed_work():
    dims = SMALL
    w = ref.random_moe_weights(dims, seed=9)
    S = 32
    seg = torch.tensor([[S, S, S]] * dims.ranks)
    seg[0] = torch.tensor([10, 10, 10])
    xn = torch.stack([_xn(S, dims.hidden, seed=200 + r) for r in range(dims.ranks)])
    _, (probs, idx) = ref.moe_block_ep_sim(xn, seg, w, dims, return_routing=True)
    assert (idx[0, :, 10:] == -1).all() and (probs[0, :, 10:] == 0).all()
    assert (idx[0, :, :10] >= 0).all() and (idx[1:] >= 0).all()
