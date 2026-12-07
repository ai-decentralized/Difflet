"""MAGI-2 text encoder on the neuron device: parity vs the golden embeddings and encode times.

Launch (32 ranks, one half trn2.48xlarge):

    NEURON_RT_VISIBLE_CORES=0-31 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    DIFFLET_COMPILE_CACHE=$MAGI2_WORK/cache \
    torchrun --nproc-per-node 32 scripts/magi2_text_encoder_device.py \
        --checkpoint $MAGI2_CHECKPOINT \
        --golden $MAGI2_WORK/text_embeds_ref_bf16.pt

Every rank loads its share (``NeuronMagi2TextEncoderApplication``), compiles at load (64 bucket)
and at the negative prompt (512 bucket), encodes the golden file's prompt ``--repeats`` times and
compares both embeddings with the golden ones (HF bf16 on CPU). The bf16 noise floor, measured
on CPU: HF bf16 vs fp32 is rel-L2 0.87% (8 tokens) / 1.27% (429 tokens); this repo's formulation
in bf16 on CPU vs the golden 1.03% / 1.34%. Rank 0 prints one JSON line (``RESULT {...}``).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import sys
from pathlib import Path

# torchrun puts scripts/ (not the worktree) on sys.path; the editable install points at another
# checkout, so put this checkout first.
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def compare(out: torch.Tensor, ref: torch.Tensor) -> dict:
    o, r = out.float().reshape(ref.shape), ref.float()
    d = o - r
    cos = torch.nn.functional.cosine_similarity(o.reshape(-1, o.shape[-1]), r.reshape(-1, r.shape[-1]), dim=-1)
    return {"rel_l2": float(d.norm() / r.norm()), "max_abs": float(d.abs().max()),
            "min_row_cos": float(cos.min()), "finite": bool(torch.isfinite(o).all())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.environ.get("MAGI2_CHECKPOINT", "MAGI-2-preview"))
    ap.add_argument("--golden", default=os.path.join(os.environ.get("MAGI2_WORK", "magi2_work"), "text_embeds_ref_bf16.pt"))
    ap.add_argument("--exec-mode", default="compile", choices=["compile", "eager"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--save", default="", help="rank 0 saves both device embeddings here")
    args = ap.parse_args()

    from difflet.backends.neuron.magi2.text_encoder import NeuronMagi2TextEncoderApplication
    from difflet.backends.registry import get_backend
    from difflet.pipeline.parallel_config import DiffletParallelConfig

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world % 2:
        parallel = DiffletParallelConfig(cp_degree=world) if world > 1 else DiffletParallelConfig()
    else:  # the DiT's mesh: cfg 2 x cp world/2
        parallel = DiffletParallelConfig(cp_degree=world // 2, cfg_parallel_enabled=True)
    get_backend("neuron").prepare_runtime(parallel)
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    golden = torch.load(args.golden)

    app = NeuronMagi2TextEncoderApplication(
        model_path=os.path.join(args.checkpoint, "text_encoder"), parallel=parallel,
        dtype=torch.bfloat16, exec_mode=args.exec_mode)
    t = time.perf_counter()
    app.load()
    load_s = time.perf_counter() - t

    ids = app.tokenize(golden["prompt"])
    if not torch.equal(ids, golden["context_input_ids"]):
        raise SystemExit(f"tokenization differs from the golden file: {ids} vs {golden['context_input_ids']}")
    times = []
    for _ in range(max(1, args.repeats)):
        context = app.encode(golden["prompt"])
        times.append(app.timings["prompt_encode_s"])
    context_null = app.negative_embedding()
    t = time.perf_counter()
    again = app.encode_ids(golden["context_null_input_ids"])
    torch.neuron.synchronize()
    negative_again_s = time.perf_counter() - t

    # Every rank must hold the same embeddings: gather a signature of each rank's copy.
    sig = torch.stack([context.float().sum(), context.float().abs().sum(),
                       context_null.float().sum(), context_null.float().abs().sum()])[None]
    if dist.is_initialized():
        import torch.distributed._functional_collectives as fc

        sig = fc.all_gather_single(sig.contiguous(), 0, dist.group.WORLD)
        sig = sig.wait() if isinstance(sig, fc.AsyncCollectiveTensor) else sig
    sig = sig.cpu()

    context_cpu, null_cpu = context.cpu(), context_null.cpu()
    result = {
        "rank": rank, "world": world, "exec_mode": args.exec_mode,
        "load_s": round(load_s, 1),
        "phase_s": {k: round(v, 2) for k, v in app.phase_seconds.items()},
        "weight_gb": round((app.weight_bytes or 0) / 1e9, 3),
        "negative_first_encode_s": round(app.timings.get("negative_encode_s", float("nan")), 3),
        "negative_encode_s": round(negative_again_s, 4),
        "prompt_encode_s": [round(x, 4) for x in times],
        "context": compare(context_cpu, golden["context"]),
        "context_null": compare(null_cpu, golden["context_null"]),
        "negative_cache_reused": bool(app.negative_embedding() is context_null),
        "negative_recompute_bit_equal": bool(torch.equal(again.cpu(), null_cpu)),
        "ranks_identical": bool((sig == sig[0:1]).all()),
    }
    if rank == 0:
        print("RESULT " + json.dumps(result), flush=True)
        if args.save:
            torch.save({"context": context_cpu, "context_null": null_cpu, "result": result}, args.save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
