"""Text serving for LLaDA2: the step-level batching engine under concurrent requests, and the
OpenAI-style /v1/chat/completions API. Uses the tiny random checkpoint of test_llada2.py and a
character-level stand-in tokenizer (the engine only needs encode / decode)."""

from __future__ import annotations

import asyncio
import time

import pytest

from difflet.models.llada2.scheduler import BlockDiffusionScheduler, TextRequest
from difflet.serving.text.engine import TextBatchEngine, TextEngineError

from .test_llada2 import EOS, MASK, B, ckpt, model  # noqa: F401  (fixtures)


class _App:
    """The parts of LLaDA2Application the engine uses."""

    def __init__(self, model, slots=2, s_max=128):
        self.model, self.slots, self.s_max = model, slots, s_max

    def decode(self, ids):
        return " ".join(str(i) for i in ids)

    def new_scheduler(self):
        return BlockDiffusionScheduler(
            self.model,
            slots=self.slots,
            s_max=self.s_max,
            block=B,
            tau=0.3,
            mask_id=MASK,
            eos_id=EOS,
        )

    def keepalive(self):
        self.pings = getattr(self, "pings", 0) + 1

    def encode(self, messages):
        return [ord(c) % 250 for c in "".join(m["content"] for m in messages)]


PROMPTS = [
    "hello there",
    "a much longer prompt that spans a few blocks of eight",
    "x",
    "what is two plus three",
    "seventeen characters",
]


def _offline(model, app, prompts, max_new):
    sched = app.new_scheduler()
    done, _ = sched.run(
        [TextRequest(str(i), app.encode([{"content": p}]), max_new) for i, p in enumerate(prompts)]
    )
    return {r.request_id: m["out_ids"] for r, m in done}


def test_engine_serves_concurrent_requests_like_the_offline_scheduler(model):
    app = _App(model, slots=2)
    engine = TextBatchEngine(app)
    engine.start()
    try:

        async def run_all():
            return await asyncio.gather(
                *[engine.generate(app.encode([{"content": p}]), max_new_tokens=20) for p in PROMPTS]
            )

        results = asyncio.run(run_all())
    finally:
        engine.shutdown()
    ref = _offline(model, app, PROMPTS, 20)
    for i, r in enumerate(results):
        assert r.token_ids == ref[str(i)]
        assert r.finish_reason in ("stop", "length")
        assert r.prompt_tokens == len(app.encode([{"content": PROMPTS[i]}]))
    snap = engine.snapshot()
    assert snap["completed"] == len(PROMPTS) and snap["running"] == 0


def test_engine_refuses_a_request_that_does_not_fit(model):
    engine = TextBatchEngine(_App(model, s_max=64))
    engine.start()
    try:
        with pytest.raises(TextEngineError) as e:
            asyncio.run(engine.generate(list(range(50)), max_new_tokens=40))
        assert e.value.status == 400
    finally:
        engine.shutdown()


def test_chat_completions_api(model):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from difflet.serving.text.api import create_text_app

    app = _App(model, slots=2)
    engine = TextBatchEngine(app)
    engine.start()
    try:
        client = TestClient(
            create_text_app(engine, model_id="tiny", default_max_tokens=16, max_tokens_limit=64)
        )
        assert client.get("/v1/models").json()["data"][0]["difflet_kind"] == "text"
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "tiny",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hello there"}],
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        ref = _offline(model, app, ["hello there"], 16)["0"]
        assert body["choices"][0]["message"]["content"] == app.decode(ref)
        assert body["usage"]["completion_tokens"] == len(ref)
        assert body["choices"][0]["finish_reason"] in ("stop", "length")
        bad = client.post("/v1/chat/completions", json={"messages": [], "max_tokens": 4})
        assert bad.status_code == 400
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "other", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 400
        )
        assert client.get("/health").json()["status"] == "ok"
    finally:
        engine.shutdown()


def test_cancel_frees_the_slot(model):
    app = _App(model, slots=1)
    sched = app.new_scheduler()
    sched.submit(TextRequest("a", [1, 2, 3], 40))
    sched.submit(TextRequest("b", [4, 5, 6], 40))
    sched.step()
    assert sched.n_running() == 1
    assert sched.cancel("a") and sched.n_running() == 0
    assert sched.cancel("b") and not sched.has_work()
    assert not sched.cancel("missing")


def test_api_key_protects_the_v1_routes(model):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from difflet.serving.text.api import create_text_app

    engine = TextBatchEngine(_App(model))
    client = TestClient(create_text_app(engine, model_id="tiny", api_key="secret"))
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_serve_text_command_starts_the_server(monkeypatch):
    """`difflet serve-text` goes to its own parser, serves what it loaded, and shuts it down."""
    uvicorn = pytest.importorskip("uvicorn")
    from difflet.cli import serve_text
    from difflet.cli.main import main as cli_main

    calls = []

    class Engine:
        def shutdown(self):
            calls.append("engine stopped")

    class App:
        def close(self):
            calls.append("followers released")

    monkeypatch.setattr(serve_text, "build_engine", lambda args: (App(), Engine()))
    monkeypatch.setattr(uvicorn, "run", lambda http, **kw: calls.append(kw["port"]))
    with pytest.raises(SystemExit) as e:
        cli_main(["serve-text", "--model-id", "inclusionAI/LLaDA2.0-mini", "--port", "8123"])
    assert e.value.code == 0
    assert calls == [8123, "engine stopped", "followers released"]
    with pytest.raises(SystemExit, match="unknown text model"):
        serve_text.main(["--model-id", "someone/else"])


def test_an_idle_engine_keeps_the_followers_alive_and_still_serves(model):
    app = _App(model)
    engine = TextBatchEngine(app, keepalive_s=0.01)
    engine.start()
    try:
        deadline = time.time() + 30
        while getattr(app, "pings", 0) < 3 and time.time() < deadline:
            time.sleep(0.01)
        assert app.pings >= 3
        ids = app.encode([{"content": "hello there"}])
        result = asyncio.run(engine.generate(ids, max_new_tokens=16))
    finally:
        engine.shutdown()
    assert result.token_ids == _offline(model, app, ["hello there"], 16)["0"]
    assert engine.healthy
