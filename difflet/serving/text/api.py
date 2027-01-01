"""OpenAI-compatible HTTP API for text models served by TextBatchEngine.

    POST /v1/chat/completions  {"model", "messages": [{"role", "content"}], "max_tokens"?,
                                "temperature"?, "seed"?}
    GET  /v1/models, /health, /ready, /stats

Non-streaming for now (a block-diffusion model emits a whole block at a time; block streaming is
a natural follow-up). The response is a standard chat.completion with token usage, plus a
"difflet" field with the decoding trace (steps per block, forwards).
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from difflet.serving.auth import ApiKeyAuthenticationMiddleware
from difflet.serving.text.engine import TextBatchEngine, TextEngineError

_IGNORED_OK = {
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "seed",
    "stream",
    "n",
    "user",
    "top_p",
}


def _error(status: int, code: str, message: str):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": code, "code": code}}
    )


def parse_chat_request(payload: Any, *, default_max_tokens: int, max_tokens_limit: int):
    if not isinstance(payload, dict):
        raise TextEngineError(400, "invalid_request", "body must be a JSON object")
    unknown = set(payload) - _IGNORED_OK
    if unknown:
        raise TextEngineError(400, "invalid_request", f"unsupported fields: {sorted(unknown)}")
    if payload.get("stream"):
        raise TextEngineError(400, "invalid_request", "stream=true is not supported yet")
    if payload.get("n", 1) != 1:
        raise TextEngineError(400, "invalid_request", "only n=1 is supported")
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise TextEngineError(400, "invalid_request", "messages must be a non-empty list")
    clean = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            raise TextEngineError(
                400, "invalid_request", "each message needs role system/user/assistant"
            )
        c = m.get("content")
        if isinstance(c, list):  # [{"type": "text", "text": ...}]
            c = "".join(
                p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
            )
        if not isinstance(c, str):
            raise TextEngineError(400, "invalid_request", "message content must be text")
        clean.append({"role": m["role"], "content": c})
    max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens", default_max_tokens))
    if not isinstance(max_tokens, int) or not 1 <= max_tokens <= max_tokens_limit:
        raise TextEngineError(
            400, "invalid_request", f"max_tokens must be an integer in [1, {max_tokens_limit}]"
        )
    temperature = payload.get("temperature")
    if temperature is not None and (
        not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2
    ):
        raise TextEngineError(400, "invalid_request", "temperature must be in [0, 2]")
    seed = payload.get("seed", 0)
    if not isinstance(seed, int):
        raise TextEngineError(400, "invalid_request", "seed must be an integer")
    return clean, max_tokens, temperature, seed


def create_text_app(
    engine: TextBatchEngine,
    *,
    model_id: str,
    default_max_tokens: int = 512,
    max_tokens_limit: int = 4096,
    api_key: str | None = None,
):
    from fastapi import Body, FastAPI

    app = FastAPI(title="difflet text serving")
    if api_key is not None:
        app.add_middleware(ApiKeyAuthenticationMiddleware, api_key=api_key)

    @app.get("/health")
    async def health():
        if not engine.healthy:
            return _error(503, "unhealthy", "engine stopped")
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if not engine.ready:
            return _error(503, "not_ready", model_id)
        return {"status": "ready", "model": model_id}

    @app.get("/stats")
    async def stats():
        return engine.snapshot()

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {"id": model_id, "object": "model", "owned_by": "difflet", "difflet_kind": "text"}
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat(payload: dict = Body(default=None)):
        try:
            if isinstance(payload, dict) and payload.get("model") not in (None, model_id):
                raise TextEngineError(404, "model_not_found", f"this server serves {model_id!r}")
            msgs, max_tokens, temperature, seed = parse_chat_request(
                payload, default_max_tokens=default_max_tokens, max_tokens_limit=max_tokens_limit
            )
            ids = engine.encode(msgs)
            t0 = time.time()
            res = await engine.generate(
                ids, max_new_tokens=max_tokens, temperature=temperature, seed=seed
            )
        except TextEngineError as e:
            return _error(e.status, e.code, e.message)
        m = res.meta
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(t0),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text},
                    "finish_reason": res.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": len(res.token_ids),
                "total_tokens": res.prompt_tokens + len(res.token_ids),
            },
            "difflet": {
                "steps_per_block": m["steps_per_block"],
                "forwards": m["n_forward_decode"],
                "latency_s": round(time.time() - t0, 3),
            },
        }

    return app
