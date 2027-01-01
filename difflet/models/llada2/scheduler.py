"""Step-level continuous batching for block-diffusion decoding (LLaDA2, LowConfidence rule).

The scheduler owns R request slots and one KV cache row per slot. Every step runs ONE forward of
shape (R rows, T = block tokens) in which each live request advances by one step of its own,
whatever block or denoising step it is at: a prompt prefill block, a denoising step of its current
block, or the commit pass that leaves the finished block's K/V in the cache. A finished request's
slot is refilled from the queue before the next step, so the forward stays full. Idle slots run a
harmless dummy row at position 0 of their own cache row (never read: a request writes every cache
position before it attends to it).

Decoding rule per denoising step (SGLang LowConfidence): among the block's undecided [M] positions,
fill every position whose top-1 probability exceeds tau, else the single most confident one; the
token is the top-1 id (temperature 0) or a top-k sample. A block is finished when it has no [M]
left; the next forward of that request is its commit pass, then it moves to the next block. A
request ends at EOS or max_new_tokens.

Optional budget forcing in place (force_ids): a request that reaches max_new_tokens without EOS
gets the forcing suffix (e.g. "... final answer:") as the known tokens of its next block and
decodes up to force_new more tokens, without re-prefilling.

With tensor parallelism only rank 0 runs the scheduler: `on_forward` sends each forward's inputs to
the other ranks, which run the same forward and decide nothing (lockstep.py).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch

from .config import EOS_ID, MASK_ID

HOST = torch.device("cpu")


@dataclass
class TextRequest:
    request_id: str
    input_ids: list[int]
    max_new_tokens: int = 512
    seed: int = 0
    temperature: float | None = None  # None: the scheduler's default
    payload: dict = field(default_factory=dict)  # caller data carried to the result


def decide(lse, top_l, is_mask, tau):
    """LowConfidence fill mask for one block: (T,) bool, plus the top-1 probabilities (T,)."""
    conf = torch.exp(top_l[:, 0] - lse)
    c = torch.where(is_mask, conf, torch.full_like(conf, -float("inf")))
    filled = c > tau
    if not bool(filled.any()):
        filled = torch.zeros_like(is_mask)
        filled[int(torch.argmax(c))] = True
    return conf, filled


def sample_tokens(top_l, top_i, temperature, gen):
    """Token per position: greedy top-1 if temperature == 0, else sampled from the top-k logits."""
    if not temperature:
        return top_i[:, 0]
    p = torch.softmax(top_l.float() / temperature, dim=-1)
    j = torch.multinomial(p, 1, generator=gen).squeeze(-1)
    return top_i.gather(1, j[:, None]).squeeze(-1)


def one_hot_write(pos, s_max, dtype):
    """K/V write selector per row: wsel (R, 1, S, T) and keep (R, 1, S, 1)."""
    w = (torch.arange(s_max)[None, :, None] == pos[:, None, :]).to(dtype)
    keep = 1 - w.sum(dim=2, keepdim=True)
    return w.unsqueeze(1), keep.unsqueeze(1)


class _Slot:
    def __init__(self, req: TextRequest, block: int, mask_id: int):
        self.req, self.ids = req, list(req.input_ids)
        self.P = len(self.ids)
        self.n_pre = (self.P // block) * block  # whole prompt blocks are prefilled first
        self.pre = 0  # next prefill block start
        self.start = self.n_pre
        self.x = self.pm = None
        self.n_prompt = 0
        self.step = 0
        self.out, self.steps_per_block = [], []
        self.n_forward = 0
        self.t_admit = time.time()
        self.max_new = req.max_new_tokens
        self.gen = torch.Generator().manual_seed(int(req.seed))
        self.n_dec = self.n_fallback = 0
        self.conf_sum = self.conf_n = self.conf1_sum = self.conf1_n = 0.0
        self.forced, self.n_main = False, None
        self.mask_id = mask_id
        self.temperature = req.temperature

    def row(self, block: int):
        """(ids (T,), start) for this request's next forward."""
        if self.pre < self.n_pre:
            return torch.tensor(self.ids[self.pre : self.pre + block]), self.pre
        if self.x is None:  # a new block: the prompt tail (if any), then [M]
            tail = self.ids[self.start : self.start + block]
            self.x = torch.tensor(tail + [self.mask_id] * (block - len(tail)))
            self.pm = torch.zeros(block, dtype=torch.bool)
            self.pm[: len(tail)] = True
            self.n_prompt = len(tail)
            self.step = 0
        return self.x, self.start


class BlockDiffusionScheduler:
    def __init__(
        self,
        model,
        *,
        slots: int,
        s_max: int,
        block: int = 32,
        tau: float = 0.95,
        topk: int = 8,
        temperature: float = 0.0,
        force_ids: list[int] | None = None,
        force_new: int = 32,
        mask_id: int = MASK_ID,
        eos_id: int = EOS_ID,
        on_forward: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ):
        self.model, self.R, self.B, self.s_max = model, slots, block, s_max
        self.tau, self.topk, self.temperature = tau, topk, temperature
        self.force_ids, self.force_new = force_ids, force_new
        self.mask_id, self.eos_id = mask_id, eos_id
        self.on_forward = on_forward  # e.g. Lockstep.send: rank 0 tells the other TP ranks
        self.device = model.embed.device
        self.dtype = model.embed.dtype
        self.cache = model.new_cache(s_max, slots)
        self.queue: deque[TextRequest] = deque()
        self.live: list[_Slot | None] = [None] * slots
        self.forwards = self.busy_rows = self.prefill_rows = 0
        self.tokens_out = 0
        self.t0 = None

    # ---------------------------------------------------------------- admission
    def fits(self, req: TextRequest) -> bool:
        extra = len(self.force_ids) + self.force_new + self.B if self.force_ids is not None else 0
        return len(req.input_ids) + req.max_new_tokens + 2 * self.B + extra <= self.s_max

    def submit(self, req: TextRequest) -> None:
        if not self.fits(req):
            raise ValueError(
                f"{req.request_id}: prompt + max_new_tokens does not fit s_max={self.s_max}"
            )
        self.queue.append(req)

    def has_work(self) -> bool:
        return bool(self.queue) or any(s is not None for s in self.live)

    def n_running(self) -> int:
        return sum(s is not None for s in self.live)

    def cancel(self, request_id: str) -> bool:
        """Drop a queued or running request (its slot is free for the next step). True if found."""
        for r in list(self.queue):
            if r.request_id == request_id:
                self.queue.remove(r)
                return True
        for i, s in enumerate(self.live):
            if s is not None and s.req.request_id == request_id:
                self.live[i] = None
                return True
        return False

    # ---------------------------------------------------------------- one step
    def _forward(self, ids, starts):
        from .lockstep import run_forward

        if self.on_forward is not None:
            self.on_forward(ids, starts)
        return run_forward(self.model, self.cache, ids, starts, self.s_max, self.topk)

    def step(self) -> list[tuple[TextRequest, dict]]:
        """Fill free slots from the queue, run one forward, return the requests that finished."""
        if self.t0 is None:
            self.t0 = time.time()
        B, R = self.B, self.R
        for i in range(R):
            if self.live[i] is None and self.queue:
                self.live[i] = _Slot(self.queue.popleft(), B, self.mask_id)
        if not any(s is not None for s in self.live):
            return []
        ids, starts, kinds = [], [], []
        for s in self.live:
            if s is None:
                ids.append(torch.full((B,), self.mask_id))
                starts.append(0)
                kinds.append(None)
                continue
            xi, st = s.row(B)
            ids.append(xi)
            starts.append(st)
            kinds.append("prefill" if s.pre < s.n_pre else "decode")
        ids, starts = torch.stack(ids), torch.tensor(starts)
        lse, tl, ti = self._forward(ids, starts)
        self.forwards += 1
        new_x = ids.clone()
        commits = [False] * R
        for i, s in enumerate(self.live):
            if s is None:
                continue
            self.busy_rows += 1
            if kinds[i] == "prefill":
                self.prefill_rows += 1
                s.pre += B
                continue
            s.n_forward += 1
            is_mask = (s.x == self.mask_id) & ~s.pm
            if not bool(is_mask.any()):  # this forward was the block's commit pass
                commits[i] = True
                continue
            conf, filled = decide(lse[i], tl[i], is_mask, self.tau)
            if not s.forced:  # difficulty signals: first pass only
                s.n_dec += 1
                s.n_fallback += int(not bool(((conf > self.tau) & is_mask).any()))
                cm = conf[is_mask]
                s.conf_sum += float(cm.sum())
                s.conf_n += cm.numel()
                if not s.steps_per_block:
                    s.conf1_sum += float(cm.sum())
                    s.conf1_n += cm.numel()
            temp = self.temperature if s.temperature is None else s.temperature
            new_x[i] = torch.where(filled, sample_tokens(tl[i], ti[i], temp, s.gen), s.x)
        finished = []
        for i, s in enumerate(self.live):
            if s is None or kinds[i] != "decode":
                continue
            if not commits[i]:
                s.x = new_x[i]
                s.step += 1
                if s.step > B + 1:
                    raise RuntimeError(
                        f"{s.req.request_id}: block did not finish within B + 1 steps"
                    )
                continue
            s.steps_per_block.append(s.step)
            gen = s.x[s.n_prompt :].tolist()
            s.out.extend(int(t) for t in gen)
            s.start += B
            s.x = None
            if (
                self.force_ids is not None
                and not s.forced
                and self.eos_id not in gen
                and len(s.out) >= s.max_new
            ):
                # force an answer in place: P + len(out) == s.start: the suffix starts a new block
                s.forced, s.n_main = True, len(s.out)
                s.ids = list(s.ids) + list(s.out) + list(self.force_ids)
                s.max_new = len(s.out) + self.force_new
                continue
            if self.eos_id in gen or len(s.out) >= s.max_new:
                finished.append(self._finish(s))
                self.live[i] = None
        return finished

    def _finish(self, s: _Slot):
        lim = s.n_main if s.forced else (len(s.out) if self.force_ids is not None else s.max_new)
        trunc = []
        for t in s.out[:lim]:
            if t == self.eos_id:
                break
            trunc.append(t)
        n_forced = 0
        if s.forced:
            tail = []
            for t in s.out[s.n_main : s.n_main + self.force_new]:
                if t == self.eos_id:
                    break
                tail.append(t)
            n_forced = len(tail)
            trunc = trunc + list(self.force_ids) + tail
        meta = {
            "prompt_len": s.P,
            "prefill_tokens": s.n_pre,
            "s_max": self.s_max,
            "n_blocks": len(s.steps_per_block),
            "steps_per_block": s.steps_per_block,
            "n_forward_decode": s.n_forward,
            "raw_out_ids": s.out,
            "out_ids": trunc,
            "time_total_s": round(time.time() - s.t_admit, 4),
            "slots": self.R,
            "conf_first_block": round(s.conf1_sum / max(1, s.conf1_n), 5),
            "conf_mean": round(s.conf_sum / max(1, s.conf_n), 5),
            "fallback_frac": round(s.n_fallback / max(1, s.n_dec), 4),
        }
        if self.force_ids is not None:
            meta["forced"], meta["forced_new_tokens"] = s.forced, n_forced
            meta["main_tokens"] = s.n_main if s.forced else len(trunc)
        self.tokens_out += len(trunc) - (len(self.force_ids) if s.forced else 0)
        return s.req, meta

    # ---------------------------------------------------------------- offline loop
    def run(self, requests) -> tuple[list[tuple[TextRequest, dict]], dict]:
        """Submit every request and step until all finish. Returns (results, stats)."""
        for r in requests:
            self.submit(r)
        done = []
        while self.has_work():
            done.extend(self.step())
        return done, self.stats()

    def stats(self) -> dict:
        wall = time.time() - self.t0 if self.t0 else 0.0
        return {
            "slots": self.R,
            "forwards": self.forwards,
            "wall_s": round(wall, 2),
            "out_tokens": self.tokens_out,
            "tok_per_s": round(self.tokens_out / wall, 2) if wall else None,
            "row_occupancy": round(self.busy_rows / max(1, self.forwards * self.R), 4),
            "prefill_row_frac": round(self.prefill_rows / max(1, self.busy_rows), 4),
        }
