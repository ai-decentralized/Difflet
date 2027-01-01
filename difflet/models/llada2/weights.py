"""Build LLaDA2Model on a device and load this TP rank's shard from the safetensors checkpoint.

The checkpoint stores q, k and v fused in one matrix and every expert separately, so the shards
are cut here (heads for attention, contiguous expert groups for the routed experts, intermediate
size for dense MLPs) rather than by a generic per-parameter split.
"""

from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

from .config import LLaDA2Config
from .modeling_llada2 import LLaDA2Model


class _Checkpoint:
    def __init__(self, ckpt_dir: str):
        self.dir = ckpt_dir
        self.files = {}
        index = os.path.join(ckpt_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.where = json.load(f)["weight_map"]
        else:  # single-file checkpoint (e.g. a tiny test model)
            with safe_open(os.path.join(ckpt_dir, "model.safetensors"), framework="pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}

    def slice(self, name):
        fn = self.where[name]
        if fn not in self.files:
            self.files[fn] = safe_open(os.path.join(self.dir, fn), framework="pt")
        return self.files[fn].get_slice(name)

    def full(self, name):
        return self.slice(name)[:]


def _copy(param, tensor):
    with torch.no_grad():
        param.copy_(tensor.to(param.dtype))


def _load_dense(mlp, ck, prefix, rank):
    n = mlp.gate_proj.weight.shape[0]
    s = slice(rank * n, (rank + 1) * n)
    _copy(mlp.gate_proj.weight, ck.slice(prefix + "gate_proj.weight")[s])
    _copy(mlp.up_proj.weight, ck.slice(prefix + "up_proj.weight")[s])
    _copy(mlp.down_proj.weight, ck.slice(prefix + "down_proj.weight")[:, s])


def load_llada2(
    ckpt_dir: str,
    device,
    dtype=torch.bfloat16,
    rank: int = 0,
    tp: int = 1,
    n_layers: int | None = None,
):
    """Returns (model, cfg) with this rank's weights on `device` in `dtype`."""
    cfg = LLaDA2Config.from_dir(ckpt_dir)
    with torch.device("meta"):
        model = LLaDA2Model(cfg, rank, tp, n_layers)
    model = model.to(dtype).to_empty(device=device)  # allocate on the device in dtype directly
    rd = cfg.rotary_dim
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.int64).float() / rd))
    model.inv_freq = inv.to(device)  # fp32 buffer, not cast to dtype
    ck = _Checkpoint(ckpt_dir)

    _copy(model.embed, ck.full("model.word_embeddings.weight"))
    _copy(model.lm_head, ck.full("lm_head.weight"))
    _copy(model.norm.weight, ck.full("model.norm.weight"))
    hq_all, hkv_all, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    for li, layer in enumerate(model.layers):
        p = f"model.layers.{li}."
        _copy(layer.input_layernorm.weight, ck.full(p + "input_layernorm.weight"))
        _copy(layer.post_attention_layernorm.weight, ck.full(p + "post_attention_layernorm.weight"))
        a = layer.attention
        qkv = ck.slice(p + "attention.query_key_value.weight")
        q0 = rank * a.hq * d
        k0 = hq_all * d + rank * a.hkv * d
        v0 = (hq_all + hkv_all) * d + rank * a.hkv * d
        _copy(
            a.qkv.weight,
            torch.cat(
                [qkv[q0 : q0 + a.hq * d], qkv[k0 : k0 + a.hkv * d], qkv[v0 : v0 + a.hkv * d]], 0
            ),
        )
        _copy(a.dense.weight, ck.slice(p + "attention.dense.weight")[:, q0 : q0 + a.hq * d])
        if a.q_norm is not None:
            _copy(a.q_norm.weight, ck.full(p + "attention.query_layernorm.weight"))
            _copy(a.k_norm.weight, ck.full(p + "attention.key_layernorm.weight"))
        if layer.is_moe:
            m = layer.mlp
            _copy(m.gate_weight, ck.full(p + "mlp.gate.weight"))
            _copy(m.expert_bias, ck.full(p + "mlp.gate.expert_bias"))
            # stack this rank's experts on the host and copy each weight once
            for dst, name in (
                (m.w_gate, "gate_proj"),
                (m.w_up, "up_proj"),
                (m.w_down, "down_proj"),
            ):
                _copy(
                    dst,
                    torch.stack(
                        [
                            ck.full(f"{p}mlp.experts.{m.e0 + le}.{name}.weight")
                            for le in range(m.e_local)
                        ]
                    ),
                )
            if m.shared is not None:
                _load_dense(m.shared, ck, p + "mlp.shared_experts.", rank)
        else:
            _load_dense(layer.mlp, ck, p + "mlp.", rank)
    return model.eval(), cfg
