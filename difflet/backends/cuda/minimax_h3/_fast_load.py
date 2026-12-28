"""Fast parallel per-shard safetensors loader for MiniMax-H3 single-GPU CUDA."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from typing import Callable

import torch
from torch import nn

from difflet.backends._torch_megatron.checkpoint import (
    _checkpoint_key,
    _load_targets,
    build_weight_map,
    load_checkpoint_into,
)


H3_OPT_HITS: dict[str, int] = {"fast_load": 0}


def h3_opt_enabled(subflag: str | None = None, default: str = "1") -> bool:
    if os.environ.get("DIFFLET_H3_OPT", "1") == "0":
        return False
    if subflag is not None and os.environ.get(subflag, default) == "0":
        return False
    return True


def fast_load_checkpoint_into(
    module: nn.Module,
    model_dir,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
    prefix: str = "",
    dtype: torch.dtype | None = None,
    strict: bool = True,
    rename: Callable[[str], str] | None = None,
) -> dict[str, list[str]]:
    """Open each safetensors shard once in parallel and stream directly to target device."""
    if tp_size != 1 or not h3_opt_enabled("DIFFLET_H3_FAST_LOAD"):
        return load_checkpoint_into(
            module,
            model_dir,
            tp_size=tp_size,
            tp_rank=tp_rank,
            prefix=prefix,
            dtype=dtype,
            strict=strict,
            rename=rename,
        )

    from safetensors import safe_open

    targets = _load_targets(module)
    wanted = {_checkpoint_key(name, prefix, rename) for name in targets}
    weight_map = build_weight_map(model_dir, keys=wanted)

    by_file: dict[str, list[tuple[str, str, torch.Tensor]]] = defaultdict(list)
    missing: list[str] = []
    for name, target in targets.items():
        key = _checkpoint_key(name, prefix, rename)
        path = weight_map.get(key)
        if path is None:
            missing.append(name)
            continue
        by_file[path].append((name, key, target))

    def _load_shard(item: tuple[str, list[tuple[str, str, torch.Tensor]]]) -> None:
        path, entries = item
        dev = str(entries[0][2].device)
        with torch.no_grad():
            with safe_open(path, framework="pt", device=dev) as handle:
                for name, key, target in entries:
                    tensor = handle.get_tensor(key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ValueError(
                            f"{name}: checkpoint {tuple(tensor.shape)} != parameter {tuple(target.shape)}"
                        )
                    want_dtype = dtype or target.dtype
                    if tensor.dtype != want_dtype:
                        tensor = tensor.to(want_dtype)
                    target.copy_(tensor, non_blocking=True)

    items = list(by_file.items())
    workers = min(8, max(1, len(items)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_load_shard, items))
    else:
        for item in items:
            _load_shard(item)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    H3_OPT_HITS["fast_load"] += 1

    unexpected = sorted(set(weight_map) - wanted)
    if strict and missing:
        raise ValueError(f"{len(missing)} parameters had no checkpoint entry: {missing[:5]}")
    return {"missing": missing, "unexpected": unexpected}
