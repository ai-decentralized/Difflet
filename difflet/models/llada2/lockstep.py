"""One forward for every rank of a tensor-parallel group, driven by rank 0's scheduler.

With TP, every rank holds a slice of every layer and the forward's all-reduces need all ranks in
the same forward at the same time. Only rank 0 runs the scheduler (and, when serving, the HTTP
front end); before each forward it broadcasts the forward's inputs, (ids (R, T), starts (R,)), and
the other ranks run `follow`: receive, run the same forward on their own KV-cache rows, repeat. The
followers never decide anything, so their caches see exactly rank 0's writes. A STOP message ends
them.

The broadcast is an eager torch.distributed.broadcast outside the compiled graph (the neuron
process group only serves device tensors, so the payload goes through the model's device).
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .scheduler import HOST, one_hot_write

FORWARD, STOP, PING = 1, 0, 2


def run_forward(model, cache, ids, starts, s_max: int, topk: int):
    """The model forward for rows covering positions starts[r] + [0, T); returns host tensors."""
    t = ids.shape[1]
    pos = starts[:, None] + torch.arange(t)[None, :]
    wsel, keep = one_hot_write(pos, s_max, model.embed.dtype)
    bound_max = (starts + t).to(torch.int32)
    dev = model.embed.device
    out = model(
        ids.to(dev), pos.to(dev), cache, wsel.to(dev), keep.to(dev), bound_max.to(dev), topk=topk
    )
    return tuple(o.to(HOST) for o in out)


class Lockstep:
    """Rank 0 sends (FORWARD, ids, starts) or STOP; the other ranks receive and follow. PING does
    nothing: an idle server sends it so the followers' pending receive never reaches the process
    group's timeout."""

    def __init__(self, rows: int, block: int, device: torch.device, group=None):
        self.rows, self.block, self.group = rows, block, group
        backend = dist.get_backend(group) if dist.is_initialized() else "gloo"
        self.comm_device = device if backend not in ("gloo",) else torch.device("cpu")
        self.size = 1 + rows * block + rows

    def _bcast(self, buf: torch.Tensor) -> torch.Tensor:
        t = buf.to(device=self.comm_device, dtype=torch.int32)
        dist.broadcast(t, src=0, group=self.group)
        return t.to(device=HOST, dtype=torch.int64)

    def send(self, ids: torch.Tensor, starts: torch.Tensor) -> None:
        buf = torch.cat([torch.tensor([FORWARD]), ids.reshape(-1), starts.reshape(-1)])
        self._bcast(buf)

    def stop(self) -> None:
        self._bcast(torch.full((self.size,), STOP, dtype=torch.int64))

    def ping(self) -> None:
        self._bcast(torch.full((self.size,), PING, dtype=torch.int64))

    def recv(self):
        buf = self._bcast(torch.zeros(self.size, dtype=torch.int64))
        while int(buf[0]) == PING:
            buf = self._bcast(torch.zeros(self.size, dtype=torch.int64))
        if int(buf[0]) == STOP:
            return None
        n = self.rows * self.block
        return buf[1 : 1 + n].view(self.rows, self.block), buf[1 + n :]


def follow(model, lockstep: Lockstep, s_max: int, topk: int = 8) -> int:
    """Non-zero ranks: run rank 0's forwards until STOP. Returns the number of forwards."""
    cache = model.new_cache(s_max, lockstep.rows)
    n = 0
    while True:
        msg = lockstep.recv()
        if msg is None:
            return n
        run_forward(model, cache, msg[0], msg[1], s_max, topk)
        n += 1
