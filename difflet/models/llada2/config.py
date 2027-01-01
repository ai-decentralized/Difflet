"""LLaDA2.0 MoE config, read from the checkpoint's config.json (no HF remote code)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields

MASK_ID = 156895  # "<|mask|>": an undecided position
EOS_ID = 156892


@dataclass
class LLaDA2Config:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    first_k_dense_replace: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float = 1.0
    use_qk_norm: bool = True  # remote-code default; config.json of LLaDA2.0-mini does not set it
    score_function: str = "sigmoid"
    norm_topk_prob: bool = True
    tie_word_embeddings: bool = False

    @classmethod
    def from_dir(cls, ckpt_dir: str) -> "LLaDA2Config":
        with open(os.path.join(ckpt_dir, "config.json")) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in names})
        cfg.check()
        return cfg

    def check(self) -> None:
        if self.score_function != "sigmoid" or not self.norm_topk_prob:
            raise NotImplementedError("only sigmoid routing with normalized top-k is implemented")
        if self.tie_word_embeddings:
            raise NotImplementedError("tied embeddings are not implemented")
        if self.num_experts % self.n_group:
            raise ValueError("num_experts must be divisible by n_group")

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)
