"""Golden MAGI-2 text embeddings with the vllm-omni reference encoder on host CPU.

usage: golden_text.py {bf16|fp32} OUT.pt
"""
import os
import sys
import time

import torch

import refload

dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[1]]
out_path = sys.argv[2]
PROMPT = "A red fox walks through fresh snow."
NEG = os.environ.get("MAGI2_NEGATIVE_PROMPT", refload.default_negative_prompt())

cond = refload.conditioning()
t0 = time.perf_counter()
enc = cond.Magi2Qwen35TextEncoder(os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "text_encoder"), dtype=dtype)
t_load = time.perf_counter() - t0
print(f"load {t_load:.1f}s threads={torch.get_num_threads()} attn={enc.text_model.config._attn_implementation}", flush=True)

# Sanity: weights really came from the checkpoint (not random init).
from safetensors import safe_open
import json
idx = json.load(open(os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "text_encoder", "model.safetensors.index.json")))["weight_map"]
for key, mine in [("model.language_model.embed_tokens.weight", enc.text_model.embed_tokens.weight),
                  ("model.language_model.layers.61.mlp.down_proj.weight", enc.text_model.layers[61].mlp.down_proj.weight),
                  ("model.language_model.layers.0.linear_attn.A_log", enc.text_model.layers[0].linear_attn.A_log)]:
    with safe_open(os.path.join(os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"), "text_encoder", idx[key]), "pt") as f:
        ref = f.get_tensor(key)
    print("weight check", key, torch.equal(ref.to(mine.dtype), mine.detach()), flush=True)

res = {"prompt": PROMPT, "negative_prompt": NEG, "dtype": sys.argv[1], "load_s": t_load}
for name, p in (("context", PROMPT), ("context_null", NEG)):
    ids = enc._tokenize(p)["input_ids"]
    for rep in range(2):
        t0 = time.perf_counter()
        h = enc.encode(p)
        dt = time.perf_counter() - t0
        print(f"{name}: tokens={ids.shape[1]} out={tuple(h.shape)} {h.dtype} rep{rep} {dt:.2f}s", flush=True)
    res[name] = h.to(torch.bfloat16).clone()
    res[name + "_raw"] = h.clone()
    res[name + "_input_ids"] = ids
    res[name + "_encode_s"] = dt
torch.save(res, out_path)
print("saved", out_path, {k: (tuple(v.shape), v.dtype) for k, v in res.items() if torch.is_tensor(v)})
