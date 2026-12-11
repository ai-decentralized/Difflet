from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from difflet.serving.gateway import app as gateway_app
from difflet.serving.gateway.app import client_ip, client_key, create_gateway_app
from difflet.serving.gateway.fleet import FleetConfig, FleetEntry, Limits, Wait
from difflet.serving.gateway.page import _duration, model_defaults

FLUX = "black-forest-labs/FLUX.1-dev"
HV = "hunyuanvideo-community/HunyuanVideo"
LTX = "Lightricks/LTX-2"
NOT_FOUND = {"error": {"message": "Video job was not found", "type": "invalid_request_error",
                       "code": "video_not_found"}}


def _config(tmp_path, **gateway):
    image = ("--height", "1024", "--width", "1024")
    return FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        FleetEntry(FLUX, (0,), 8100, Path("/c/0"), image),
        FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61,320x512x33")),
        FleetEntry(LTX, (4,), 8104, Path("/c/4"),
                   ("--height", "512", "--width", "768", "--num-frames", "121"))), **gateway)


class Backends:
    """The fake ``difflet serve`` processes, one per port: records every request it gets."""

    def __init__(self):
        self.seen: list[httpx.Request] = []
        self.routes: dict[tuple[int, str, str], httpx.Response] = {}
        self.down: set[int] = set()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.seen.append(request)
        if request.url.port in self.down:
            raise httpx.ConnectError("connection refused", request=request)
        key = (request.url.port, request.method, request.url.path)
        answer = self.routes.get(key) or httpx.Response(404, json=NOT_FOUND)

        async def body():  # streamed like a real socket (a bytes body is read eagerly)
            yield answer.content

        return httpx.Response(answer.status_code, headers=answer.headers, content=body())

    def ports(self):
        return [r.url.port for r in self.seen]


@pytest.fixture
def backends():
    return Backends()


def _client(tmp_path, backends, *, api_key=None, statuses=None, config=None, peer=None):
    statuses = statuses or {FLUX: "ready", HV: "ready", LTX: "ready"}

    async def status_fn():
        return dict(statuses)

    app = create_gateway_app(config or _config(tmp_path), api_key=api_key, status_fn=status_fn,
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backends)))
    return TestClient(app, client=peer or ("testclient", 50000))


def _chat(model=FLUX):
    return {"model": model, "messages": [{"role": "user", "content": "a boat"}],
            "extra_body": {"height": 1024, "width": 1024}}


def _multipart(fields, files=()):
    boundary = "difflet-test-boundary"
    out = b""
    for name, value in fields:
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n").encode()
    for name, filename, data in files:
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\nContent-Type: image/png\r\n\r\n').encode()
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return out, f"multipart/form-data; boundary={boundary}"


def _code(resp):
    return resp.json()["error"]["code"]


def test_chat_routes_by_model(tmp_path, backends):
    backends.routes[(8100, "POST", "/v1/chat/completions")] = httpx.Response(
        200, json={"id": "chatcmpl-1"}, headers={"X-Request-Id": "r1"})
    body = json.dumps(_chat(FLUX + "/")).encode()
    resp = _client(tmp_path, backends).post(
        "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"})
    assert resp.status_code == 200
    assert resp.json() == {"id": "chatcmpl-1"}
    assert resp.headers["x-request-id"] == "r1"
    assert backends.ports() == [8100]
    assert backends.seen[0].content == body


def test_chat_model_required(tmp_path, backends):
    client = _client(tmp_path, backends)
    assert _code(client.post("/v1/chat/completions", json={"messages": []})) == "model_required"
    resp = client.post("/v1/chat/completions", content=b"not json")
    assert resp.status_code == 400 and _code(resp) == "model_required"
    assert backends.seen == []


def test_chat_unknown_model_404(tmp_path, backends):
    resp = _client(tmp_path, backends).post("/v1/chat/completions", json=_chat("nobody/none"))
    assert resp.status_code == 404 and _code(resp) == "model_not_found"
    assert FLUX in resp.json()["error"]["message"]


def test_chat_video_model_wrong_endpoint(tmp_path, backends):
    resp = _client(tmp_path, backends).post("/v1/chat/completions", json=_chat(HV))
    assert resp.status_code == 400 and _code(resp) == "wrong_endpoint"
    assert "/v1/videos" in resp.json()["error"]["message"]
    assert backends.seen == []


def test_video_post_with_image_model_wrong_endpoint(tmp_path, backends):
    body, ctype = _multipart([("model", FLUX), ("prompt", "x")])
    resp = _client(tmp_path, backends).post("/v1/videos", content=body,
                                            headers={"Content-Type": ctype})
    assert resp.status_code == 400 and _code(resp) == "wrong_endpoint"


def test_multipart_with_file_forwarded_byte_identical(tmp_path, backends):
    backends.routes[(8104, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_1"})
    png = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4
    body, ctype = _multipart([("model", LTX), ("prompt", "a hill"), ("size", "768x512")],
                             files=[("first_frame", "f.png", png)])
    resp = _client(tmp_path, backends).post("/v1/videos", content=body,
                                            headers={"Content-Type": ctype})
    assert resp.status_code == 200 and resp.json() == {"id": "video_gen_1"}
    (seen,) = backends.seen
    assert seen.url.port == 8104
    assert seen.content == body
    assert seen.headers["content-type"] == ctype


def test_video_post_model_required(tmp_path, backends):
    body, ctype = _multipart([("prompt", "x")])
    client = _client(tmp_path, backends)
    assert _code(client.post("/v1/videos", content=body,
                             headers={"Content-Type": ctype})) == "model_required"
    assert _code(client.post("/v1/videos/sync", content=b"garbage",
                             headers={"Content-Type": "multipart/form-data; boundary=x"})
                 ) == "model_required"


def test_videos_sync_streams_bytes(tmp_path, backends):
    mp4 = b"\x00\x00\x00\x18ftypmp42" * 5000
    backends.routes[(8103, "POST", "/v1/videos/sync")] = httpx.Response(
        200, content=mp4, headers={"Content-Type": "video/mp4", "X-Model": HV})
    body, ctype = _multipart([("model", HV), ("prompt", "x")])
    resp = _client(tmp_path, backends).post("/v1/videos/sync", content=body,
                                            headers={"Content-Type": ctype})
    assert resp.status_code == 200
    assert resp.content == mp4
    assert resp.headers["content-type"] == "video/mp4" and resp.headers["x-model"] == HV


def _negative_config(tmp_path):
    return FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61"),
                   default_negative_prompt="static, overexposed"),
        FleetEntry(LTX, (4,), 8104, Path("/c/4"),
                   ("--height", "512", "--width", "768", "--num-frames", "121"))))


async def _forwarded_form(seen: httpx.Request) -> dict:
    async def receive():
        return {"type": "http.request", "body": seen.content, "more_body": False}

    scope = {"type": "http", "method": "POST", "path": "/",
             "headers": [(b"content-type", seen.headers["content-type"].encode())]}
    async with Request(scope, receive).form() as form:
        return {k: (v if isinstance(v, str) else (v.filename, await v.read()))
                for k, v in form.multi_items()}


def test_video_form_gets_the_entry_negative_prompt(tmp_path, backends):
    for port in (8103, 8104):  # sync: no async job for the client-busy check to look up
        backends.routes[(port, "POST", "/v1/videos/sync")] = httpx.Response(200, content=b"mp4")
    client = _client(tmp_path, backends, config=_negative_config(tmp_path))

    def post(**kwargs):
        assert client.post("/v1/videos/sync", **kwargs).status_code == 200
        return backends.seen[-1]

    multipart, ctype = _multipart([("model", HV), ("prompt", "a fox")],
                                  files=[("input_reference", "k.png", b"\x89PNG")])
    seen = post(content=multipart, headers={"Content-Type": ctype})
    assert asyncio.run(_forwarded_form(seen)) == {
        "model": HV, "prompt": "a fox", "input_reference": ("k.png", b"\x89PNG"),
        "negative_prompt": "static, overexposed"}
    seen = post(data={"model": HV, "prompt": "a fox"})  # urlencoded
    assert asyncio.run(_forwarded_form(seen))["negative_prompt"] == "static, overexposed"
    sent, ctype = _multipart([("model", HV), ("prompt", "a fox"), ("negative_prompt", "")])
    assert post(content=sent, headers={"Content-Type": ctype}).content == sent  # the client's own
    sent, ctype = _multipart([("model", LTX), ("prompt", "a fox")])  # LTX-2: no default here
    assert post(content=sent, headers={"Content-Type": ctype}).content == sent


def test_video_form_gets_every_entry_form_default(tmp_path, backends):
    backends.routes[(8103, "POST", "/v1/videos/sync")] = httpx.Response(200, content=b"mp4")
    config = FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61"),
                   default_negative_prompt="static", default_guidance_2=3.0),))
    client = _client(tmp_path, backends, config=config, statuses={HV: "ready"})
    multipart, ctype = _multipart([("model", HV), ("prompt", "a fox"), ("guidance_scale_2", "2.5")])
    assert client.post("/v1/videos/sync", content=multipart,
                       headers={"Content-Type": ctype}).status_code == 200
    assert asyncio.run(_forwarded_form(backends.seen[-1])) == {  # the client's own value wins
        "model": HV, "prompt": "a fox", "guidance_scale_2": "2.5", "negative_prompt": "static"}
    assert client.post("/v1/videos/sync", data={"model": HV, "prompt": "a fox"}).status_code == 200
    form = asyncio.run(_forwarded_form(backends.seen[-1]))
    assert (form["negative_prompt"], form["guidance_scale_2"]) == ("static", "3.0")


def test_backend_error_passed_through(tmp_path, backends):
    error = {"error": {"message": "queue is full", "type": "server_error", "code": "queue_full"}}
    backends.routes[(8100, "POST", "/v1/chat/completions")] = httpx.Response(429, json=error)
    resp = _client(tmp_path, backends).post("/v1/chat/completions", json=_chat())
    assert resp.status_code == 429 and resp.json() == error


def test_body_too_large_413(tmp_path, backends, monkeypatch):
    monkeypatch.setattr(gateway_app, "MAX_BODY_BYTES", 100)
    resp = _client(tmp_path, backends).post("/v1/chat/completions", content=b"x" * 101)
    assert resp.status_code == 413 and _code(resp) == "request_too_large"
    assert backends.seen == []


def test_authorization_not_forwarded(tmp_path, backends):
    backends.routes[(8100, "POST", "/v1/chat/completions")] = httpx.Response(200, json={})
    _client(tmp_path, backends).post("/v1/chat/completions", json=_chat(), headers={
        "Authorization": "Bearer k", "X-Request-Id": "abc", "Connection": "keep-alive"})
    (seen,) = backends.seen
    assert "authorization" not in seen.headers
    assert seen.headers["x-request-id"] == "abc"
    assert seen.headers["host"] == "127.0.0.1:8100"


def test_api_key_required_on_v1_only(tmp_path, backends):
    client = _client(tmp_path, backends, api_key="k")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer k"}).status_code == 200
    for path in ("/", "/health", "/ready", "/ui/models"):
        assert client.get(path).status_code == 200


def test_video_id_fan_out(tmp_path, backends):
    backends.routes[(8104, "GET", "/v1/videos/video_gen_1")] = httpx.Response(
        200, json={"id": "video_gen_1", "status": "completed"})
    resp = _client(tmp_path, backends).get("/v1/videos/video_gen_1")
    assert resp.status_code == 200 and resp.json()["status"] == "completed"
    assert backends.ports() == [8103, 8104]  # video backends only, in config order


def test_video_content_streams_from_owner(tmp_path, backends):
    mp4 = b"mp4-bytes" * 10000
    backends.routes[(8103, "GET", "/v1/videos/video_gen_2/content")] = httpx.Response(
        200, content=mp4, headers={"Content-Type": "video/mp4"})
    resp = _client(tmp_path, backends).get("/v1/videos/video_gen_2/content")
    assert resp.status_code == 200 and resp.content == mp4
    assert backends.ports() == [8103]


def test_video_delete_only_by_the_client_that_created_the_job(tmp_path, backends):
    backends.routes[(8104, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_3"})
    backends.routes[(8104, "DELETE", "/v1/videos/video_gen_3")] = httpx.Response(
        200, json={"id": "video_gen_3", "deleted": True})
    backends.routes[(8104, "GET", "/v1/videos")] = httpx.Response(
        200, json={"data": [{"id": "video_gen_3", "status": "queued"}]})
    client = _client(tmp_path, backends)
    form, ctype = _multipart([("model", LTX), ("prompt", "x")])
    me, you = _as("me-123456", **{"Content-Type": ctype}), _as("you-123456")
    assert client.post("/v1/videos", content=form, headers=me).status_code == 200

    seen = len(backends.seen)
    other = client.delete("/v1/videos/video_gen_3", headers=you)
    assert other.status_code == 404 and _code(other) == "video_not_found"  # as an unknown id
    assert client.delete("/v1/videos/video_gen_3").status_code == 404  # no client id: the IP's
    assert len(backends.seen) == seen  # never reached a backend

    resp = client.delete("/v1/videos/video_gen_3", headers=_as("me-123456"))
    assert resp.status_code == 200 and resp.json()["deleted"] is True
    assert [r.method for r in backends.seen[seen:]] == ["DELETE", "DELETE"]  # HV's 404, LTX-2's
    # cancelled: no longer tracked, so a second cancel answers as an unknown id
    assert client.delete("/v1/videos/video_gen_3", headers=_as("me-123456")).status_code == 404


def test_video_delete_of_a_running_job_keeps_it_counted(tmp_path, backends):
    backends.routes[(8104, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_4"})
    conflict = {"error": {"message": "Video generation is already in progress",
                          "type": "invalid_request_error", "code": "video_in_progress"}}
    backends.routes[(8104, "DELETE", "/v1/videos/video_gen_4")] = httpx.Response(409, json=conflict)
    backends.routes[(8104, "GET", "/v1/videos")] = httpx.Response(
        200, json={"data": [{"id": "video_gen_4", "status": "in_progress"}]})
    config = _config(tmp_path, limits=Limits(client_active=1, client_per_hour=20, ip_per_hour=2000))
    client = _client(tmp_path, backends, config=config)
    form, ctype = _multipart([("model", LTX), ("prompt", "x")])
    me = _as("me-123456", **{"Content-Type": ctype})
    assert client.post("/v1/videos", content=form, headers=me).status_code == 200
    resp = client.delete("/v1/videos/video_gen_4", headers=_as("me-123456"))
    assert resp.status_code == 409 and _code(resp) == "video_in_progress"
    busy = client.post("/v1/videos", content=form, headers=me)
    assert busy.status_code == 429 and _code(busy) == "client_busy"  # still running, still counted


def test_unknown_video_id_404(tmp_path, backends):
    resp = _client(tmp_path, backends).get("/v1/videos/video_gen_x")
    assert resp.status_code == 404 and resp.json() == NOT_FOUND


def test_video_lookup_with_a_backend_down_is_503(tmp_path, backends):
    backends.down.add(8104)
    resp = _client(tmp_path, backends).get("/v1/videos/video_gen_x")
    assert resp.status_code == 503 and _code(resp) == "model_unavailable"
    assert LTX in resp.json()["error"]["message"]


def test_list_videos_requires_model_and_strips_it(tmp_path, backends):
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(200, json={"data": []})
    client = _client(tmp_path, backends)
    assert _code(client.get("/v1/videos")) == "model_required"
    resp = client.get("/v1/videos", params={"model": HV, "limit": "5", "after": "video_gen_1"})
    assert resp.status_code == 200 and resp.json() == {"data": []}
    (seen,) = backends.seen
    assert seen.url.port == 8103
    assert dict(seen.url.params) == {"limit": "5", "after": "video_gen_1"}


def test_backend_down_503(tmp_path, backends):
    backends.down.add(8100)
    resp = _client(tmp_path, backends).post("/v1/chat/completions", json=_chat())
    assert resp.status_code == 503 and _code(resp) == "model_unavailable"
    assert "down" in resp.json()["error"]["message"]


def test_ready_aggregate(tmp_path, backends):
    assert _client(tmp_path, backends).get("/ready").status_code == 200
    statuses = {FLUX: "ready", HV: "loading", LTX: "ready"}
    resp = _client(tmp_path, backends, statuses=statuses).get("/ready")
    assert resp.status_code == 503
    assert resp.json() == {"status": "not_ready", "models": statuses}


def test_models_lists_config(tmp_path, backends):
    statuses = {FLUX: "ready", HV: "loading", LTX: "down"}
    data = _client(tmp_path, backends, statuses=statuses).get("/v1/models").json()["data"]
    assert [m["id"] for m in data] == [FLUX, HV, LTX]
    assert data[0]["difflet_kind"] == "image" and data[0]["difflet_shapes"] == ["1024x1024"]
    assert data[1]["difflet_shapes"] == ["320x512x61", "320x512x33"]
    assert data[1]["difflet_devices"] == [3] and data[1]["difflet_status"] == "loading"
    assert backends.seen == []


def test_page_served(tmp_path, backends):
    resp = _client(tmp_path, backends).get("/")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/html")
    assert "Difflet models" in resp.text and "<table" not in resp.text  # the table is on /info


def test_info_page_served(tmp_path, backends):
    resp = _client(tmp_path, backends).get("/info")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/html")
    assert "320×512×61" in resp.text and "Example requests" in resp.text
    # the examples call this gateway, at the address the request came in on
    assert "http://testserver/v1/chat/completions" in resp.text


def test_client_disconnect_cancels_upstream(tmp_path):
    async def run():
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def backend(request):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def status_fn():
            return {}

        app = create_gateway_app(_config(tmp_path), status_fn=status_fn,
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))
        body = json.dumps(_chat()).encode()
        pending = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if pending:
                return pending.pop()
            await started.wait()  # the client goes away while the backend is still working
            return {"type": "http.disconnect"}

        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"host", b"gw"), (b"content-type", b"application/json")],
                 "client": ("127.0.0.1", 5000), "server": ("gw", 8000)}
        await asyncio.wait_for(app(scope, receive, send), timeout=10)
        assert cancelled.is_set()

    asyncio.run(run())


def test_queue_counts_active_video_jobs_from_the_backend(tmp_path, backends):
    jobs = [{"id": f"video_gen_{i}", "status": s}
            for i, s in enumerate(("queued", "in_progress", "completed", "failed", "queued"))]
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(
        200, json={"object": "list", "data": jobs, "has_more": False})
    backends.down.add(8104)  # a backend that does not answer shows an empty queue
    with _client(tmp_path, backends) as client:
        assert client.get("/queue").json() == {
            "models": {FLUX: 0, HV: 3, LTX: 0},
            "wait_s": {FLUX: None, HV: None, LTX: None}}  # no estimate, no wait
    listed = [r for r in backends.seen if r.url.port == 8103]
    assert listed[0].url.params["limit"] == "100"


def test_polled_queue_and_statuses_are_shared_between_pages(tmp_path, backends, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(gateway_app, "monotonic", lambda: clock[0])
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(
        200, json={"object": "list", "data": [], "has_more": False})
    with _client(tmp_path, backends) as client:
        for _ in range(5):  # five tabs polling at once
            client.get("/queue")
        assert sum(1 for r in backends.seen if r.url.port == 8103) == 1
        clock[0] += gateway_app._POLL_CACHE_S
        client.get("/queue")
        assert sum(1 for r in backends.seen if r.url.port == 8103) == 2


def test_queue_counts_a_held_request_until_its_backend_answers(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(gateway_app, "monotonic", lambda: clock[0])
    release = asyncio.Event()

    async def backend(request: httpx.Request) -> httpx.Response:
        await request.aread()
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404, json=NOT_FOUND)
        await release.wait()  # the backend is still generating

        async def body():  # streamed like a real socket, as the Backends fixture does
            yield b'{"ok": 1}'

        return httpx.Response(200, headers={"content-type": "application/json"}, content=body())

    async def ready():
        return {}

    app = create_gateway_app(_config(tmp_path), status_fn=ready,
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))

    async def fresh_queue(client):  # past the shared poll window, so /queue asks again
        clock[0] += gateway_app._POLL_CACHE_S
        return (await client.get("/queue")).json()["models"][FLUX]

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            pending = asyncio.create_task(client.post("/v1/chat/completions", json=_chat()))
            for _ in range(100):
                if await fresh_queue(client) == 1:
                    break
                await asyncio.sleep(0.01)
            assert await fresh_queue(client) == 1
            release.set()
            assert (await pending).status_code == 200
            assert await fresh_queue(client) == 0

    asyncio.run(run())


SITE = "https://difflet.yottalabs.ai"


def test_cors_preflight_from_the_page_origin_skips_the_api_key(tmp_path, backends):
    client = _client(tmp_path, backends, api_key="k",
                     config=_config(tmp_path, cors_origins=(SITE,)))
    resp = client.options("/v1/chat/completions", headers={
        "Origin": SITE, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-difflet-client"})
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == SITE
    assert "x-difflet-client" in resp.headers["access-control-allow-headers"].lower()
    assert "DELETE" in resp.headers["access-control-allow-methods"]
    assert backends.seen == []

    denied = client.get("/v1/models", headers={"Origin": SITE})  # a 401 the page can read
    assert denied.status_code == 401 and denied.headers["access-control-allow-origin"] == SITE
    opened = client.get("/ui/models", headers={"Origin": SITE})
    assert opened.headers["access-control-allow-origin"] == SITE
    exposed = opened.headers["access-control-expose-headers"].lower()
    assert "retry-after" in exposed and "x-request-id" in exposed


def test_cors_refuses_another_origin(tmp_path, backends):
    client = _client(tmp_path, backends, config=_config(tmp_path, cors_origins=(SITE,)))
    resp = client.options("/v1/chat/completions", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in resp.headers
    assert "access-control-allow-origin" not in client.get(
        "/ui/models", headers={"Origin": "https://evil.example"}).headers


def test_no_cors_headers_without_origins(tmp_path, backends):
    resp = _client(tmp_path, backends).get("/ui/models", headers={"Origin": SITE})
    assert "access-control-allow-origin" not in resp.headers


def test_ui_models_lists_the_page_models_with_live_status(tmp_path, backends):
    statuses = {FLUX: "ready", HV: "loading", LTX: "down"}
    config = _config(tmp_path, limits=Limits(client_per_hour=5), wait=Wait(60, 120, 300))
    body = _client(tmp_path, backends, statuses=statuses, config=config).get("/ui/models").json()
    assert body["wait"] == {"notice_s": 60, "suggest_s": 120, "reject_s": 300}
    assert body["limits"] == {"client_active": 1, "client_per_hour": 5, "ip_per_hour": 2000}
    flux, hv, ltx = body["models"]
    assert flux == {"id": FLUX, "label": "FLUX.1-dev", "kind": "image", "devices": "0",
                    "replicas": 1,
                    "shapes": [[1024, 1024, None]], "status": "ready", "steps": 28,
                    "guidance": 3.5, "estimate": None}
    assert (hv["id"], hv["status"], hv["shapes"]) == (HV, "loading", [[320, 512, 61], [320, 512, 33]])
    assert ltx["status"] == "down"
    assert backends.seen == []


def _request(peer, *headers):
    return Request({"type": "http", "client": (peer, 1234),
                    "headers": [(k.lower().encode(), v.encode()) for k, v in headers]})


def test_client_ip_trusts_forwarded_for_only_behind_a_loopback_peer():
    xff = ("X-Forwarded-For", "6.6.6.6, 1.2.3.4")
    assert client_ip(_request("127.0.0.1", xff)) == "1.2.3.4"  # the proxy appended the last one
    assert client_ip(_request("::1", ("X-Forwarded-For", "6.6.6.6"),
                              ("X-Forwarded-For", "1.2.3.4"))) == "1.2.3.4"
    assert client_ip(_request("9.9.9.9", xff)) == "9.9.9.9"  # a direct client cannot pick one
    assert client_ip(_request("127.0.0.1")) == "127.0.0.1"
    assert client_ip(_request("testclient", xff)) == "testclient"


@pytest.mark.parametrize("given, key", [
    ("abcd1234", "abcd1234"), ("A_b-" * 16, "A_b-" * 16),
    ("abc", "ip:9.9.9.9"), ("x" * 65, "ip:9.9.9.9"), ("../../etc", "ip:9.9.9.9"),
    ("abcd 1234", "ip:9.9.9.9"), ("abcd1234\n", "ip:9.9.9.9")])
def test_client_key_is_the_header_or_the_ip(given, key):
    assert client_key(_request("9.9.9.9", ("X-Difflet-Client", given))) == key
    assert client_key(_request("9.9.9.9")) == "ip:9.9.9.9"


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(gateway_app, "monotonic", lambda: now[0])
    return now


def _as(client_id, **headers):
    return {"X-Difflet-Client": client_id, **headers}


def test_ip_limit_counts_the_forwarded_client_and_comes_first(tmp_path, backends, clock):
    backends.routes[(8100, "POST", "/v1/chat/completions")] = httpx.Response(200, json={"ok": 1})
    config = _config(tmp_path, limits=Limits(client_per_hour=1, ip_per_hour=2))
    client = _client(tmp_path, backends, config=config, peer=("127.0.0.1", 40000))
    venue = {"X-Forwarded-For": "1.2.3.4"}
    for who in ("client-aaaa", "client-bbbb"):
        assert client.post("/v1/chat/completions", json=_chat(),
                           headers=_as(who, **venue)).status_code == 200
    clock[0] += 100
    resp = client.post("/v1/chat/completions", json=_chat(), headers=_as("client-aaaa", **venue))
    assert resp.status_code == 429 and _code(resp) == "ip_rate_limited"  # before client_rate_limited
    assert resp.headers["retry-after"] == "3500"
    assert "2 generations per hour" in resp.json()["error"]["message"]
    assert client.post("/v1/chat/completions", json=_chat(),
                       headers=_as("client-cccc", **{"X-Forwarded-For": "5.6.7.8"})
                       ).status_code == 200  # another network
    assert len(backends.seen) == 3


def test_client_hourly_limit_slides_and_counts_accepted_only(tmp_path, backends, clock):
    route = (8100, "POST", "/v1/chat/completions")
    config = _config(tmp_path, limits=Limits(client_per_hour=2))
    client = _client(tmp_path, backends, config=config)
    backends.routes[route] = httpx.Response(429, json={"error": {"code": "queue_full"}})
    assert client.post("/v1/chat/completions", json=_chat(), headers=_as("me-123456")
                       ).status_code == 429  # refused by the backend: not counted
    backends.routes[route] = httpx.Response(200, json={"ok": 1})
    for _ in range(2):
        assert client.post("/v1/chat/completions", json=_chat(),
                           headers=_as("me-123456")).status_code == 200
        clock[0] += 10
    resp = client.post("/v1/chat/completions", json=_chat(), headers=_as("me-123456"))
    assert resp.status_code == 429 and _code(resp) == "client_rate_limited"
    assert resp.headers["retry-after"] == "3580"  # the first one leaves the window at 1000 + 3600
    assert client.post("/v1/chat/completions", json=_chat(),
                       headers=_as("you-123456")).status_code == 200  # another client
    clock[0] = 1000.0 + 3600
    assert client.post("/v1/chat/completions", json=_chat(),
                       headers=_as("me-123456")).status_code == 200
    assert client.post("/v1/chat/completions", json=_chat(), headers=_as("me-123456")
                       ).status_code == 429  # 1010 and 4600 are in the window
    assert len(backends.seen) == 5


def test_client_busy_while_the_gateway_holds_its_request(tmp_path):
    release = asyncio.Event()

    async def backend(request: httpx.Request) -> httpx.Response:
        await request.aread()
        if request.url.path == "/v1/videos":
            return httpx.Response(200, json={"data": []})
        await release.wait()  # the backend is still generating

        async def body():  # streamed like a real socket, as the Backends fixture does
            yield b'{"ok": 1}'

        return httpx.Response(200, content=body())

    async def ready():
        return {}

    app = create_gateway_app(_config(tmp_path), status_fn=ready,
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))
    video, ctype = _multipart([("model", HV), ("prompt", "x")])

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            pending = asyncio.create_task(client.post("/v1/chat/completions", json=_chat(),
                                                      headers=_as("me-123456")))
            for _ in range(100):
                if (await client.get("/queue")).json()["models"][FLUX] == 1:
                    break
                await asyncio.sleep(0.01)
            busy = await client.post("/v1/videos/sync", content=video,
                                     headers=_as("me-123456", **{"Content-Type": ctype}))
            assert busy.status_code == 429 and _code(busy) == "client_busy"
            assert "must finish first" in busy.json()["error"]["message"]
            assert int(busy.headers["retry-after"]) > 0
            release.set()
            assert (await pending).status_code == 200
            assert (await client.post("/v1/chat/completions", json=_chat(),
                                      headers=_as("me-123456"))).status_code == 200

    asyncio.run(run())


def test_client_busy_while_its_async_video_job_is_queued(tmp_path, backends, clock):
    listing = (8103, "GET", "/v1/videos")
    backends.routes[(8103, "POST", "/v1/videos")] = httpx.Response(
        200, json={"id": "video_gen_a", "status": "queued"})
    backends.routes[(8104, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_b"})
    backends.routes[listing] = httpx.Response(200, json={"data": [
        {"id": "video_gen_a", "status": "queued"}, {"id": "video_gen_x", "status": "queued"}]})
    client = _client(tmp_path, backends)
    hv, ctype = _multipart([("model", HV), ("prompt", "x")])
    ltx, _ = _multipart([("model", LTX), ("prompt", "x")])
    me = _as("me-123456", **{"Content-Type": ctype})

    first = client.post("/v1/videos", content=hv, headers=me)
    assert first.status_code == 200 and first.json()["id"] == "video_gen_a"  # relayed unchanged
    busy = client.post("/v1/videos", content=ltx, headers=me)
    assert busy.status_code == 429 and _code(busy) == "client_busy"
    assert client.post("/v1/videos", content=ltx, headers=_as("you-123456", **{
        "Content-Type": ctype})).status_code == 200  # someone else's job does not count

    backends.down.add(8103)  # a backend that does not answer: its job is kept, not counted
    assert client.post("/v1/videos", content=ltx, headers=me).status_code == 200
    backends.down.discard(8103)
    backends.routes[(8104, "GET", "/v1/videos")] = httpx.Response(200, json={"data": [
        {"id": "video_gen_b", "status": "completed"}]})
    assert _code(client.post("/v1/videos", content=ltx, headers=me)) == "client_busy"

    backends.routes[listing] = httpx.Response(200, json={"data": [
        {"id": "video_gen_a", "status": "completed"}]})
    assert client.post("/v1/videos", content=hv, headers=me).status_code == 200  # released
    clock[0] += 24 * 3600 + 1  # still queued a day later: forgotten
    backends.routes[listing] = httpx.Response(200, json={"data": [
        {"id": "video_gen_a", "status": "queued"}]})
    assert client.post("/v1/videos", content=ltx, headers=me).status_code == 200


@pytest.mark.parametrize("default_steps,refused", [(None, False), (100, True)])
def test_the_wait_threshold_assumes_the_fleet_default_steps(tmp_path, backends, default_steps,
                                                            refused):
    # HunyuanVideo's own default is 50 steps: 3 queued x (10 + 1.0 x 50) = 180 s < 250 s, but
    # at the fleet's 100 steps 3 x 110 = 330 s > 250 s.
    assert model_defaults(HV)[0] == 50
    config = FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61"), estimate=(10, 1.0),
                   default_steps=default_steps),), wait=Wait(1, 1, 250))
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(200, json={"data": [
        {"id": f"video_gen_{i}", "status": "queued"} for i in range(3)]})
    backends.routes[(8103, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_x"})
    body, ctype = _multipart([("model", HV), ("prompt", "x")])

    resp = _client(tmp_path, backends, config=config).post(
        "/v1/videos", content=body, headers={"content-type": ctype})

    assert (resp.status_code == 429 and _code(resp) == "model_busy") if refused else (
        resp.status_code == 200)


def test_model_busy_names_shorter_waits(tmp_path, backends):
    hv_each = 10 + 1.0 * model_defaults(HV)[0]
    image = ("--height", "1024", "--width", "1024")
    config = FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        FleetEntry(FLUX, (0,), 8100, Path("/c/0"), image),
        FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61"), estimate=(10, 1.0)),
        FleetEntry(LTX, (4,), 8104, Path("/c/4"),
                   ("--height", "512", "--width", "768", "--num-frames", "121"),
                   estimate=(5, 0.5))), wait=Wait(1, 1, int(2.5 * hv_each)))
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(200, json={"data": [
        {"id": f"video_gen_{i}", "status": "queued"} for i in range(3)]})
    backends.routes[(8104, "GET", "/v1/videos")] = httpx.Response(200, json={"data": []})
    body, ctype = _multipart([("model", HV), ("prompt", "x")])
    resp = _client(tmp_path, backends, config=config).post(
        "/v1/videos", content=body, headers={"Content-Type": ctype})
    assert resp.status_code == 429 and _code(resp) == "model_busy"
    message = resp.json()["error"]["message"]
    assert HV in message and f"{LTX} (no wait)" in message and FLUX not in message
    assert f"over {_duration(int(2.5 * hv_each))}" in message  # the configured threshold
    assert resp.headers["retry-after"] == str(round(hv_each))  # one request ahead must finish
    assert [r.method for r in backends.seen] == ["GET"] * len(backends.seen)  # nothing forwarded


IMAGE_ANSWER = {"choices": [{"message": {"content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}}]}


def _image_jobs_app(tmp_path, answers, release, cancelled, **gateway):
    """A gateway whose FLUX backend answers each chat completion with the next of ``answers``
    (status, json) once ``release`` is set, setting ``cancelled`` when the gateway drops one."""
    seen = []

    async def backend(request: httpx.Request) -> httpx.Response:
        await request.aread()
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404, json=NOT_FOUND)
        seen.append(request)
        try:
            await release.wait()  # queued or generating
        except asyncio.CancelledError:
            cancelled.set()
            raise
        status, body = answers.pop(0)
        return httpx.Response(status, json=body)

    async def ready():
        return {}

    app = create_gateway_app(_config(tmp_path, **gateway), status_fn=ready,
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))
    return app, seen


async def _until(check):
    for _ in range(300):
        if await check():
            return True
        await asyncio.sleep(0.01)
    return False


def test_image_job_is_held_by_the_gateway_and_read_by_its_client_only(tmp_path, clock):
    async def run():
        release, cancelled = asyncio.Event(), asyncio.Event()
        app, seen = _image_jobs_app(tmp_path, [(200, IMAGE_ANSWER)], release, cancelled)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            async def queue():
                clock[0] += gateway_app._POLL_CACHE_S  # past the shared poll window
                return (await client.get("/queue")).json()["models"][FLUX]

            async def sent():
                return bool(seen)

            body = json.dumps(_chat()).encode()
            made = await client.post("/v1/images/jobs", content=body, headers=_as(
                "me-123456", **{"Content-Type": "application/json", "Authorization": "Bearer x"}))
            assert made.status_code == 200
            job = made.json()
            assert job["id"].startswith("image_job_") and job["status"] == "pending"
            assert job["model"] == FLUX and job["object"] == "image.job"
            assert await _until(sent)
            assert seen[0].content == body  # the chat completion, forwarded unchanged
            assert "authorization" not in seen[0].headers
            assert await queue() == 1  # counted while queued or running
            path = f"/v1/images/jobs/{job['id']}"
            assert _code(await client.get(path, headers=_as("you-123456"))) == "image_job_not_found"
            assert _code(await client.get(path)) == "image_job_not_found"  # no id: not the owner
            assert (await client.get(path, headers=_as("me-123456"))).json()["status"] == "pending"
            release.set()

            async def done():
                state = (await client.get(path, headers=_as("me-123456"))).json()
                return state["status"] == "completed"

            assert await _until(done)
            answer = (await client.get(path, headers=_as("me-123456"))).json()
            assert answer["result"] == IMAGE_ANSWER and "error" not in answer
            assert await queue() == 0
            clock[0] += gateway_app._IMAGE_JOB_KEEP_S + 1  # a finished job is kept for a while
            assert _code(await client.get(path, headers=_as("me-123456"))) == "image_job_not_found"
            assert not cancelled.is_set()

    asyncio.run(run())


def test_image_job_holds_a_slot_until_cancelled_and_cancel_drops_the_backend_request(tmp_path):
    async def run():
        release, cancelled = asyncio.Event(), asyncio.Event()
        app, seen = _image_jobs_app(tmp_path, [(200, IMAGE_ANSWER)], release, cancelled,
                                    limits=Limits(client_active=1))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            async def sent():
                return bool(seen)

            me = _as("me-123456")
            first = (await client.post("/v1/images/jobs", json=_chat(), headers=me)).json()
            busy = await client.post("/v1/images/jobs", json=_chat(), headers=me)
            assert busy.status_code == 429 and _code(busy) == "client_busy"
            assert busy.json()["error"]["message"].startswith("You already have 1 request running")
            assert _code(await client.post("/v1/chat/completions", json=_chat(),
                                           headers=me)) == "client_busy"
            assert await _until(sent)
            path = f"/v1/images/jobs/{first['id']}"
            assert _code(await client.delete(path, headers=_as("you-123456"))) == \
                "image_job_not_found"
            gone = await client.delete(path, headers=me)
            assert gone.status_code == 200 and gone.json()["deleted"] is True
            assert cancelled.is_set()  # the backend request was dropped
            assert _code(await client.get(path, headers=me)) == "image_job_not_found"
            again = await client.post("/v1/images/jobs", json=_chat(), headers=me)
            assert again.status_code == 200  # the slot freed at once
            release.set()

    asyncio.run(run())


def test_image_job_failure_carries_the_backend_error_and_only_success_counts_per_hour(tmp_path):
    async def run():
        release, cancelled = asyncio.Event(), asyncio.Event()
        release.set()
        full = {"error": {"message": "the queue is full", "type": "rate_limit_error",
                          "code": "queue_full"}}
        app, _ = _image_jobs_app(tmp_path, [(429, full), (200, IMAGE_ANSWER)], release, cancelled,
                                 limits=Limits(client_per_hour=1))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            me = _as("me-123456")

            async def finished(job_id):
                async def check():
                    state = (await client.get(f"/v1/images/jobs/{job_id}", headers=me)).json()
                    return state["status"] != "pending"

                assert await _until(check)
                return (await client.get(f"/v1/images/jobs/{job_id}", headers=me)).json()

            failed = await finished((await client.post("/v1/images/jobs", json=_chat(),
                                                       headers=me)).json()["id"])
            assert failed["status"] == "failed" and "result" not in failed
            assert failed["error"]["code"] == "queue_full" and failed["error"]["status"] == 429
            done = await finished((await client.post("/v1/images/jobs", json=_chat(),
                                                     headers=me)).json()["id"])
            assert done["status"] == "completed"  # the failed one did not count against the hour
            over = await client.post("/v1/images/jobs", json=_chat(), headers=me)
            assert _code(over) == "client_rate_limited"

    asyncio.run(run())


def test_image_job_routes_like_a_chat_completion(tmp_path, backends):
    client = _client(tmp_path, backends)
    assert _code(client.post("/v1/images/jobs", json=_chat(HV))) == "wrong_endpoint"
    assert _code(client.post("/v1/images/jobs", json={"messages": []})) == "model_required"
    backends.down.add(8100)

    async def ready():
        return {}

    async def run():
        app = create_gateway_app(_config(tmp_path), status_fn=ready,
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(backends)))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as gw:
            me = _as("me-123456")
            job = (await gw.post("/v1/images/jobs", json=_chat(), headers=me)).json()

            async def failed():
                state = (await gw.get(f"/v1/images/jobs/{job['id']}", headers=me)).json()
                return state["status"] == "failed"

            assert await _until(failed)
            state = (await gw.get(f"/v1/images/jobs/{job['id']}", headers=me)).json()
            assert state["error"]["code"] == "model_unavailable"

    asyncio.run(run())


def _with_replicas(entry, *placements):
    """``entry`` and one replica per (devices, port), as a fleet file's ``replicas`` makes them."""
    return (entry,) + tuple(
        replace(entry, devices=devices, port=port, replica=i, slug=f"{entry.slug}-r{i + 1}",
                cache_dir=Path(f"{entry.cache_dir}-r{i + 1}"), shared_cache=entry.cache_dir)
        for i, (devices, port) in enumerate(placements, start=1))


def _replicated_config(tmp_path, **gateway):
    image = ("--height", "1024", "--width", "1024")
    return FleetConfig(host="0.0.0.0", port=8000, runs_dir=tmp_path, models=(
        *_with_replicas(FleetEntry(FLUX, (0,), 8100, Path("/c/0"), image), ((8,), 8110)),
        *_with_replicas(FleetEntry(HV, (3,), 8103, Path("/c/3"), ("--shapes", "320x512x61"),
                                   estimate=(10, 1.0)), ((9,), 8113))), **gateway)


def _listing(*statuses):
    return httpx.Response(200, json={"data": [{"id": f"video_gen_{i}", "status": s}
                                              for i, s in enumerate(statuses)]})


def test_a_video_goes_to_the_replica_with_the_fewest_jobs_and_counts_per_model(
        tmp_path, backends):
    backends.routes[(8103, "GET", "/v1/videos")] = _listing("queued", "in_progress")
    backends.routes[(8113, "GET", "/v1/videos")] = _listing()
    backends.routes[(8113, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_b"})
    client = _client(tmp_path, backends, config=_replicated_config(tmp_path),
                     statuses={FLUX: "ready", HV: "ready"})
    body, ctype = _multipart([("model", HV), ("prompt", "x")])
    made = client.post("/v1/videos", content=body, headers={"Content-Type": ctype})
    assert made.status_code == 200 and made.json()["id"] == "video_gen_b"
    assert [r.url.port for r in backends.seen if r.method == "POST"] == [8113]
    assert client.get("/queue").json()["models"] == {FLUX: 0, HV: 2}  # both replicas' jobs
    models = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert list(models) == [FLUX, HV]  # one row per model
    assert models[HV]["difflet_devices"] == [3, 9]
    assert models[HV]["difflet_replicas"] == [[3], [9]]
    ui = {m["id"]: m for m in client.get("/ui/models").json()["models"]}
    assert (ui[HV]["devices"], ui[HV]["replicas"]) == ("3, 9", 2)
    assert (ui[FLUX]["devices"], ui[FLUX]["replicas"]) == ("0, 8", 2)


def test_held_requests_spread_over_a_models_replicas(tmp_path):
    release = asyncio.Event()
    ports = []

    async def backend(request: httpx.Request) -> httpx.Response:
        await request.aread()
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404, json=NOT_FOUND)
        ports.append(request.url.port)
        await release.wait()

        async def answer():  # streamed like a real socket, as the Backends fixture does
            yield json.dumps(IMAGE_ANSWER).encode()

        return httpx.Response(200, headers={"content-type": "application/json"}, content=answer())

    async def ready():
        return {FLUX: "ready", HV: "ready"}

    app = create_gateway_app(_replicated_config(tmp_path), status_fn=ready,
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backend)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gw") as client:
            async def sent(n):
                async def check():
                    return len(ports) >= n
                return check

            first = asyncio.create_task(client.post("/v1/chat/completions", json=_chat(),
                                                    headers=_as("me-123456")))
            assert await _until(await sent(1))
            second = asyncio.create_task(client.post("/v1/chat/completions", json=_chat(),
                                                     headers=_as("you-123456")))
            assert await _until(await sent(2))
            assert ports == [8100, 8110]  # the second went to the idle replica
            release.set()
            assert [(await t).status_code for t in (first, second)] == [200, 200]

    asyncio.run(run())


def test_a_replica_that_does_not_answer_is_skipped(tmp_path, backends):
    backends.routes[(8110, "POST", "/v1/chat/completions")] = httpx.Response(200, json={"ok": 1})
    backends.down.add(8100)
    client = _client(tmp_path, backends, config=_replicated_config(tmp_path),
                     statuses={FLUX: "ready", HV: "ready"})
    assert client.post("/v1/chat/completions", json=_chat()).status_code == 200
    assert [r.url.port for r in backends.seen if r.method == "POST"] == [8100, 8110]
    backends.down.add(8110)
    assert _code(client.post("/v1/chat/completions", json=_chat())) == "model_unavailable"


def test_ready_replicas_go_first_and_a_model_is_as_ready_as_its_best_replica(
        tmp_path, backends, monkeypatch):
    async def states(config, client):
        return {"black-forest-labs-flux-1-dev": "loading",
                "black-forest-labs-flux-1-dev-r2": "ready",
                "hunyuanvideo-community-hunyuanvideo": "down",
                "hunyuanvideo-community-hunyuanvideo-r2": "recovering"}

    monkeypatch.setattr(gateway_app, "backend_statuses", states)
    backends.routes[(8110, "POST", "/v1/chat/completions")] = httpx.Response(200, json={"ok": 1})
    app = create_gateway_app(_replicated_config(tmp_path),
                             client=httpx.AsyncClient(transport=httpx.MockTransport(backends)))
    client = TestClient(app)
    assert client.post("/v1/chat/completions", json=_chat()).status_code == 200
    assert [r.url.port for r in backends.seen if r.method == "POST"] == [8110]
    ui = {m["id"]: m["status"] for m in client.get("/ui/models").json()["models"]}
    assert ui == {FLUX: "ready", HV: "recovering"}


@pytest.mark.parametrize("queued,refused", [((3, 1), False), ((3, 3), True)])
def test_the_wait_spreads_over_the_models_ready_replicas(tmp_path, backends, queued, refused):
    hv_each = 10 + 1.0 * model_defaults(HV)[0]
    config = _replicated_config(tmp_path, wait=Wait(1, 1, int(2.5 * hv_each)))
    for port, n in zip((8103, 8113), queued):
        backends.routes[(port, "GET", "/v1/videos")] = _listing(*["queued"] * n)
    backends.routes[(8113, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_x"})
    client = _client(tmp_path, backends, config=config, statuses={FLUX: "ready", HV: "ready"})
    body, ctype = _multipart([("model", HV), ("prompt", "x")])
    resp = client.post("/v1/videos", content=body, headers={"Content-Type": ctype})
    if refused:  # 6 ahead over 2 replicas: 3 requests' time, over 2.5
        assert _code(resp) == "model_busy"
        assert resp.headers["retry-after"] == str(round(hv_each / 2))  # one finish saves half
    else:  # 4 ahead over 2 replicas: 2 requests' time; one replica alone would refuse 3
        assert resp.status_code == 200
        assert [r.url.port for r in backends.seen if r.method == "POST"] == [8113]


@pytest.mark.parametrize("under,refused", [(0, False), (1, True)])
def test_queue_reports_the_wait_the_gateway_refuses_on(tmp_path, backends, monkeypatch, under,
                                                       refused):
    async def states(config, client):
        return {"hunyuanvideo-community-hunyuanvideo": "ready",
                "hunyuanvideo-community-hunyuanvideo-r2": "loading"}

    monkeypatch.setattr(gateway_app, "backend_statuses", states)
    # 4 ahead on the one ready replica of 2: 4 requests' time, not the 2 both would leave
    wait = 4 * (10 + 1.0 * model_defaults(HV)[0])
    config = _replicated_config(tmp_path, wait=Wait(1, 1, int(wait) - under))
    backends.routes[(8103, "GET", "/v1/videos")] = _listing(*["queued"] * 4)
    backends.routes[(8103, "POST", "/v1/videos")] = httpx.Response(200, json={"id": "video_gen_x"})
    client = TestClient(create_gateway_app(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(backends))))
    assert client.get("/queue").json() == {"models": {FLUX: 0, HV: 4},
                                           "wait_s": {FLUX: None, HV: wait}}
    assert backends.ports() == [8103, 8113]  # the wait costs no second job listing
    body, ctype = _multipart([("model", HV), ("prompt", "x")])
    resp = client.post("/v1/videos", content=body, headers={"Content-Type": ctype})
    # refused only over reject_s: a wait equal to it is accepted
    assert (_code(resp) == "model_busy") if refused else (resp.status_code == 200)


def test_a_video_list_merges_the_replicas_newest_first(tmp_path, backends):
    backends.routes[(8103, "GET", "/v1/videos")] = httpx.Response(200, json={
        "object": "list", "has_more": False,
        "data": [{"id": "a", "created_at": 30}, {"id": "b", "created_at": 10}]})
    backends.routes[(8113, "GET", "/v1/videos")] = httpx.Response(200, json={
        "object": "list", "has_more": False, "data": [{"id": "c", "created_at": 20}]})
    client = _client(tmp_path, backends, config=_replicated_config(tmp_path),
                     statuses={FLUX: "ready", HV: "ready"})
    listed = client.get("/v1/videos", params={"model": HV, "limit": 2}).json()
    assert [j["id"] for j in listed["data"]] == ["a", "c"] and listed["has_more"] is True
    everything = client.get("/v1/videos", params={"model": HV}).json()
    assert [j["id"] for j in everything["data"]] == ["a", "c", "b"]
