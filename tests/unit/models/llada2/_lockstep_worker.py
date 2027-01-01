"""One gloo rank of the lockstep test: rank 0 schedules, rank 1 follows (see test_llada2.py)."""

import json
import sys

import torch
import torch.distributed as dist

from difflet.models.llada2.lockstep import Lockstep, follow
from difflet.models.llada2.scheduler import BlockDiffusionScheduler, TextRequest
from difflet.models.llada2.weights import load_llada2


def main(rank: int, job_file: str) -> None:
    with open(job_file) as f:
        job = json.load(f)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{job['init_file']}", rank=rank, world_size=2
    )
    model, _ = load_llada2(job["ckpt"], torch.device("cpu"), torch.float32)
    sizes = job["scheduler"]
    link = Lockstep(sizes["slots"], sizes["block"], torch.device("cpu"))
    if rank == 0:
        sched = BlockDiffusionScheduler(model, on_forward=link.send, **sizes)
        link.ping()  # an idle server's keep-alive: the follower ignores it
        done, stats = sched.run([TextRequest(str(i), p, 24) for i, p in enumerate(job["prompts"])])
        link.stop()
        result = {
            "forwards": stats["forwards"],
            "out": {r.request_id: m["out_ids"] for r, m in done},
        }
    else:
        result = {"forwards": follow(model, link, s_max=sizes["s_max"])}
    with open(f"{job_file}.{rank}", "w") as f:
        json.dump(result, f)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
