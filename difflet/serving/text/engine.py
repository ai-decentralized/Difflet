"""Resident text-generation engine with step-level batching (block-diffusion LMs such as LLaDA2).

Unlike the image/video ResidentWorkerServingEngine (one request at a time), this engine keeps many
requests in flight: a background thread owns the model and a BlockDiffusionScheduler and runs one
forward per step for every running request; HTTP handlers submit requests and await a future that
the thread resolves when that request finishes. New requests join at the next step, finished ones
leave and free their slot at once, so the forward stays full under load.

With tensor parallelism only rank 0 owns an engine; its scheduler sends every forward to the other
ranks, which follow (difflet/models/llada2/lockstep.py).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass

from difflet.models.llada2.scheduler import TextRequest

logger = logging.getLogger("difflet.serving.text")


class TextEngineError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class TextResult:
    request_id: str
    text: str
    token_ids: list[int]
    prompt_tokens: int
    finish_reason: str  # "stop" (EOS) or "length" (max_new_tokens)
    meta: dict


class TextBatchEngine:
    def __init__(self, app, *, max_queued: int = 256, keepalive_s: float = 60.0):
        self.app = app
        self.max_queued = max_queued
        self.keepalive_s = keepalive_s  # app.keepalive() this often while no request runs
        self.sched = app.new_scheduler()
        self._cv = threading.Condition()
        self._incoming: deque[TextRequest] = deque()
        self._cancel: set[str] = set()
        self._futures: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="difflet-text-engine", daemon=True)
        self.healthy, self.ready = True, False
        self.completed = 0
        self.started_at = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.started_at = time.time()
        self._thread.start()
        self.ready = True

    def shutdown(self, timeout: float = 30.0) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout)
        self.ready = False

    # ------------------------------------------------------------ requests
    def encode(self, messages) -> list[int]:
        return self.app.encode(messages)

    async def generate(
        self,
        input_ids: list[int],
        *,
        max_new_tokens: int,
        temperature: float | None = None,
        seed: int = 0,
        request_id: str | None = None,
    ) -> TextResult:
        if not self.healthy:
            raise TextEngineError(503, "unhealthy", "the engine stopped after an error")
        req = TextRequest(
            request_id or uuid.uuid4().hex, list(input_ids), max_new_tokens, seed, temperature
        )
        if not self.sched.fits(req):
            raise TextEngineError(
                400,
                "context_length_exceeded",
                f"prompt ({len(req.input_ids)} tokens) + max_tokens ({max_new_tokens}) "
                f"exceeds this server's context ({self.sched.s_max} with block padding)",
            )
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._cv:
            if len(self._incoming) + len(self.sched.queue) >= self.max_queued:
                raise TextEngineError(429, "queue_full", "too many queued requests")
            self._futures[req.request_id] = (loop, fut)
            self._incoming.append(req)
            self._cv.notify()
        try:
            return await fut
        except asyncio.CancelledError:  # client went away: free its slot
            self.cancel(req.request_id)
            raise

    def cancel(self, request_id: str) -> None:
        with self._cv:
            self._cancel.add(request_id)
            self._futures.pop(request_id, None)
            self._cv.notify()

    def snapshot(self) -> dict:
        with self._cv:
            return {
                "queued": len(self._incoming) + len(self.sched.queue),
                "running": self.sched.n_running(),
                "slots": self.sched.R,
                "completed": self.completed,
                **self.sched.stats(),
            }

    # ------------------------------------------------------------ step loop (engine thread)
    def _resolve(self, request_id: str, value=None, error: Exception | None = None) -> None:
        entry = self._futures.pop(request_id, None)
        if entry is None:
            return
        loop, fut = entry

        def _set():
            if not fut.done():
                fut.set_exception(error) if error is not None else fut.set_result(value)

        loop.call_soon_threadsafe(_set)

    def _result(self, req: TextRequest, meta: dict) -> TextResult:
        ids = meta["out_ids"]
        stop = len(ids) < req.max_new_tokens and not meta.get(
            "forced"
        )  # ended at EOS, not the limit
        return TextResult(
            req.request_id,
            self.app.decode(ids),
            ids,
            len(req.input_ids),
            "stop" if stop else "length",
            meta,
        )

    def _loop(self) -> None:
        while True:
            with self._cv:
                if not self.sched.has_work():
                    self._cv.wait_for(
                        lambda: self._stop or self._incoming or self._cancel, self.keepalive_s
                    )
                if self._stop:
                    break
                while self._incoming:
                    self.sched.submit(self._incoming.popleft())
                for rid in self._cancel:  # after submit: a request can be cancelled before it runs
                    self.sched.cancel(rid)
                self._cancel.clear()
            try:
                if not self.sched.has_work():
                    self.app.keepalive()
                    continue
                finished = self.sched.step()
            except Exception as exc:  # noqa: BLE001 - fail every waiter, stop serving
                logger.exception("text engine step failed")
                self.healthy = False
                with self._cv:
                    for rid in list(self._futures):
                        self._resolve(rid, error=TextEngineError(500, "engine_error", repr(exc)))
                break
            for req, meta in finished:
                self.completed += 1
                self._resolve(req.request_id, self._result(req, meta))
