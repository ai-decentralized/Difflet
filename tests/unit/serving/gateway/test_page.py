from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from difflet.serving.gateway.fleet import FleetConfig, FleetEntry, Limits, Wait
from difflet.serving.gateway.page import (_COST, EXAMPLE_PROMPTS, _duration, _json, render_info,
                                          render_page)

FLUX = "black-forest-labs/FLUX.1-dev"
HV = "hunyuanvideo-community/HunyuanVideo"
BASE = "http://gw:8000"


def _config(*entries):
    return FleetConfig(host="0.0.0.0", port=8000, runs_dir=Path("/runs"), models=entries)


def _flux():
    return FleetEntry(model_id=FLUX, devices=(0,), port=8100, cache_dir=Path("/c"),
                      serve_args=("--tp-degree", "4", "--height", "1024", "--width", "1024"))


def _hv(shapes="320x512x61,320x512x33"):
    return FleetEntry(model_id=HV, devices=(3,), port=8103, cache_dir=Path("/c"),
                      serve_args=("--tp-degree", "4", "--shapes", shapes))


def test_info_lists_exactly_config_shapes():
    page = render_info(_config(_hv()), {HV: "ready"}, base_url=BASE)
    assert re.findall(r"\d+×\d+(?:×\d+)?", page) == ["320×512×61", "320×512×33"]


def test_info_video_example_uses_width_by_height():
    page = render_info(_config(_hv()), {HV: "ready"}, base_url=BASE)
    assert "size=512x320" in page and "num_frames=61" in page
    assert f"{BASE}/v1/videos" in page and "/content" in page


def test_info_image_example_is_chat_completions():
    page = render_info(_config(_flux()), {FLUX: "ready"}, base_url=BASE)
    assert f"{BASE}/v1/chat/completions" in page
    assert "&quot;height&quot;: 1024, &quot;width&quot;: 1024" in page
    assert "1024×1024" in page


def test_info_escapes_html():
    page = render_info(_config(_flux()), {FLUX: "ready"}, base_url='http://x"><script>alert(1)')
    assert "<script>alert(1)" not in page
    assert "&lt;script&gt;alert(1)" in page


def test_info_shows_each_models_status():
    page = render_info(_config(_flux(), _hv()), {FLUX: "loading"}, base_url=BASE)
    assert '<span class="badge loading"' in page
    assert '<span class="badge down"' in page  # a model missing from the statuses is down
    assert "<title>Difflet models: status and API</title>" in page
    assert '<a href="/">&larr; Generate images and videos</a>' in page
    assert "<th>Status</th>" in page  # the head the main page's tests rule out


def test_page_leaves_the_model_table_and_api_examples_to_info():
    page = render_page(_config(_flux(), _hv()), {FLUX: "ready"})
    assert "<th>Status</th>" not in page and "Example requests" not in page and "curl " not in page
    assert "Models, status and API examples" not in page


def test_video_examples_are_long_labelled_prompts():
    video = EXAMPLE_PROMPTS["video"]
    assert video["hint"]
    for label, prompt in video["prompts"]:
        assert len(label.split()) <= 5
        assert 60 <= len(prompt.split()) <= 150  # detailed, inside every video prompt budget
    assert not EXAMPLE_PROMPTS["image"]["hint"]
    assert all(label == prompt for label, prompt in EXAMPLE_PROMPTS["image"]["prompts"])
    page = render_page(_config(_flux(), _hv()), {FLUX: "ready"})
    embedded = page.split('id="example-prompts">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == json.loads(json.dumps(EXAMPLE_PROMPTS))
    assert '<div class="hint" id="prompt-hint"></div>' in page


def test_page_shows_the_queue_line():
    page = render_page(_config(_flux(), _hv()), {FLUX: "loading"})
    assert ("Each model runs one request at a time; others wait in its queue (HTTP 429 when the "
            "queue is full or times out).") in page
    assert "<title>Difflet models</title>" in page


QWEN = "Qwen/Qwen-Image"
H3 = "MiniMaxAI/MiniMax-H3"


def _ui(page):
    found = re.search(r'<script type="application/json" id="ui">(.*?)</script>', page, re.S)
    return json.loads(found.group(1))


def _models(page):
    return {m["id"]: m for m in _ui(page)["models"]}


def test_page_is_a_generation_form_that_never_reloads():
    page = render_page(_config(_flux(), _hv()), {FLUX: "ready", HV: "loading"})
    assert 'http-equiv="refresh"' not in page  # a reload would drop a running generation
    for marker in ('id="model"', 'id="prompt"', 'id="run"', 'data-kind="image"',
                   'data-kind="video"', "fetch(API + '/ready')", "API + '/v1/videos'",
                   'window.DIFFLET_API = "";'):
        assert marker in page
    assert "Total inference runs" not in page and "/stats" not in page
    models = _models(page)
    assert models[FLUX]["kind"] == "image" and models[FLUX]["status"] == "ready"
    assert models[FLUX]["shapes"] == [[1024, 1024, None]]
    assert models[HV]["status"] == "loading"
    assert models[HV]["shapes"][0] == [320, 512, 61]


def test_page_has_a_try_me_tab_and_a_performance_tab():
    page = render_page(_config(_flux(), _hv()), {FLUX: "ready"})
    nav = page.split('<nav class="pages" role="tablist">', 1)[1].split("</nav>", 1)[0]
    assert 'data-page="try" aria-selected="true">Try me</button>' in nav
    assert 'data-page="performance" aria-selected="false">Performance</button>' in nav
    try_me = page.split('<section data-page="try" id="page-try">', 1)[1].split("</section>", 1)[0]
    assert 'id="run"' in try_me and 'id="results"' in try_me  # the generation page, unchanged
    assert '<section data-page="performance" id="page-performance" hidden>\n<h2>' in page
    # on load and on hashchange: a #performance link opens that tab
    assert page.count("selectPage(location.hash.slice(1))") == 2


@pytest.mark.parametrize("static", [False, True])
def test_performance_tab_compares_trainium3_with_gpus(static):
    page = (render_page(None, {}, api_base="https://api.example") if static
            else render_page(_config(_flux()), {FLUX: "ready"}))
    perf = page.split('id="page-performance" hidden>', 1)[1].split("</section>", 1)[0]
    assert "Under construction" not in perf
    # speed on one chip, quality against the RTX PRO 6000 reference, cost against a B200
    assert [len(re.findall("<tr><td>", t)) for t in perf.split("<table>")[1:]] == [10, 8, 3]
    assert re.findall(r"<h3>(.*?)</h3>", perf) == [
        "Speed on one Trainium3 chip", "Output quality against an NVIDIA RTX PRO 6000",
        "Cost per output against an NVIDIA B200"]
    flat = " ".join(perf.split())
    for part in (
        "<tr><td>FLUX.1-dev, 1024²</td><td>TP4</td><td>221.4 ms</td><td>50.7 s</td>"
        "<td>103.6 s</td><td>150 s</td></tr>",
        "<tr><td>HunyuanVideo 1.5, 480×848×121</td><td>TP2 × CFG2</td><td>9,914 ms</td>"
        "<td>775.6 s</td><td>805.4 s</td><td>1,239 s</td></tr>",
        "<tr><td>Wan 2.1</td><td>TP4</td><td>24.34 dB / 0.913</td><td>18.92 dB / 0.823</td>"
        "<td>+5.4 dB</td></tr>",
        "<tr><td>LTX-2</td><td>TP4</td><td>26.84 dB / 0.928</td><td>34.12 dB / 0.964</td>"
        "<td>−7.3 dB</td></tr>",
        # the cost table whole: its head in the order the rows use, then every row
        "<thead><tr><th>Model, configuration</th><th>Layout</th><th>Trainium3 time</th>"
        "<th>B200 time</th><th>B200 speed</th><th>Trainium3 cost</th><th>B200 cost</th>"
        "<th>Trainium3 cheaper by</th></tr></thead>",
        "<tr><td>FLUX.1-dev, 1024²</td><td>TP4 + SP</td><td>10.61 s</td><td>9.21 s</td>"
        "<td>1.15×</td><td>$0.0132</td><td>$0.0364</td><td>2.77×</td></tr>",
        "<tr><td>Wan 2.2, 480×832×81, both experts</td><td>TP4</td><td>474.95 s</td>"
        "<td>299.22 s</td><td>1.59×</td><td>$0.590</td><td>$1.184</td><td>2.01×</td></tr>",
        "<tr><td>HunyuanVideo 1.5, 480×848×121</td><td>TP2 × CFG2</td><td>442.55 s</td>"
        "<td>281.65 s</td><td>1.57×</td><td>$0.550</td><td>$1.114</td><td>2.03×</td></tr>",
        # the prices the costs follow from (test_cost_table_follows_from_its_times_and_prices)
        "trn3.48xlarge at $71.52/h ($4.47 per chip-hour, 16 chips)",
        "p6-b200.48xlarge at $113.93/h in us-east-1 ($14.24 per GPU-hour, 8 GPUs)",
        # the cost runs stepped faster than the speed table's: the page says so
        "Wan 2.2 at 81 frames took 9.09 s per step here, against 10.13 s there",
        # one prompt per figure: no claim about a backend's accuracy
        "so it does not characterise a backend's accuracy",
    ):
        assert part in flat


def test_cost_table_follows_from_its_times_and_prices():
    # cost per output = time per request x the on-demand price of one chip or GPU
    trn3, b200 = 71.52 / 16 / 3600, 113.93 / 8 / 3600
    for _, _, t3, tb, speed, c3, cb, cheaper in _COST:
        t3, tb, c3, cb = (float(x.strip(" s$")) for x in (t3, tb, c3, cb))
        shown = (c3, cb, float(speed[:-1]), float(cheaper[:-1]))
        # the arithmetic, to the three digits most cells show; the cells themselves are pinned in
        # test_performance_tab_compares_trainium3_with_gpus
        assert shown == pytest.approx((t3 * trn3, tb * b200, t3 / tb, tb * b200 / (t3 * trn3)),
                                      rel=5e-3)


def test_page_runs_several_requests_with_cancel_and_keeps_its_results():
    page = render_page(_config(_flux(), _hv()), {FLUX: "ready"})
    # the form stays free up to the gateway's limit; each request is a card with Cancel
    assert "const activeLimit = () => (LIMITS && LIMITS.client_active) || 1;" in page
    assert "$('run').disabled = full ||" in page and 'id="slots"' in page
    assert "track(m, { prompt: prompt, seed: seed, steps: steps, guidance: guidance }, null, null);" in page
    # an image is a job too, so a long queue outlasts the proxy's ~100 s request limit
    assert "API + '/v1/images/jobs'" in page and "/v1/chat/completions'" not in page
    assert "(image ? submitImage : submitVideo)(m, params)" in page
    assert "fetch(path, { method: 'DELETE', headers: mine })" in page  # cancel: either kind
    assert "kind: p.kind || 'video'" in page  # a pending job from before images were jobs
    # finished results kept in this browser; running video jobs resumed after a reload
    assert "indexedDB.open('difflet', 1)" in page and "const HISTORY_MAX = 60;" in page
    assert "const PENDING_KEY = 'difflet-pending-videos';" in page and "resumePending();" in page
    assert 'id="clear-history"' in page and 'id="history-note"' in page


def test_page_carries_the_difflet_logo_and_powered_by():
    for page in (render_page(_config(_flux()), {FLUX: "ready"}),
                 render_page(None, {}, api_base="https://api.example"),  # static copy too
                 render_info(_config(_flux()), {FLUX: "ready"}, base_url=BASE)):
        assert '<svg class="logo" role="img" aria-label="Difflet"' in page
        assert 'fill="currentColor"' in page  # the wordmark follows the theme's text colour
        assert '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,' in page
        assert 'href="https://yottalabs.ai"' in page and "Powered by\n<b>Yotta Labs</b>" in page


def test_page_models_carry_the_backend_defaults():
    qwen = FleetEntry(model_id=QWEN, devices=(1,), port=8101, cache_dir=Path("/c"),
                      serve_args=("--height", "1024", "--width", "1024"))
    h3 = FleetEntry(model_id=H3, devices=(5,), port=8105, cache_dir=Path("/c"),
                    serve_args=("--height", "256", "--width", "448", "--num-frames", "124"))
    models = _models(render_page(_config(_flux(), qwen, h3), {}))

    assert (models[FLUX]["steps"], models[FLUX]["guidance"]) == (28, 3.5)
    assert (models[QWEN]["steps"], models[QWEN]["guidance"]) == (50, None)  # takes no guidance
    assert (models[H3]["steps"], models[H3]["guidance"]) == (30, None)  # its serving metadata's


def test_fleet_defaults_override_the_backend_defaults_on_the_page_and_info():
    import dataclasses

    flux = dataclasses.replace(_flux(), default_steps=50, default_guidance=4.0,
                               estimate=(1.0, 0.5))
    models = _models(render_page(_config(flux), {FLUX: "ready"}))
    info = render_info(_config(flux), {FLUX: "ready"}, base_url=BASE)

    assert (models[FLUX]["steps"], models[FLUX]["guidance"]) == (50, 4.0)
    assert "<td>~26 s (50 steps)</td>" in info  # 1.0 + 0.5 * 50, at the fleet's steps
    only_steps = dataclasses.replace(_flux(), default_steps=50)
    assert _models(render_page(_config(only_steps), {}))[FLUX]["guidance"] == 3.5  # backend's


def test_an_empty_steps_or_guidance_field_sends_the_default():
    page = render_page(_config(_flux()), {FLUX: "ready"})

    assert "const steps = stepsValue === null ? (m.steps || null) : stepsValue;" in page
    assert "(guidanceValue === null ? m.guidance : guidanceValue)" in page


def test_page_shows_the_measured_estimate():
    flux = FleetEntry(model_id=FLUX, devices=(0,), port=8100, cache_dir=Path("/c"),
                      serve_args=("--height", "1024", "--width", "1024"), estimate=(1.5, 0.25))
    page = render_page(_config(flux, _hv()), {FLUX: "ready"})

    assert _models(page)[FLUX]["estimate"] == {"base": 1.5, "per_step": 0.25}
    assert _models(page)[HV]["estimate"] is None
    assert "const bar = document.createElement('progress');" in page  # each request's own
    info = render_info(_config(flux, _hv()), {FLUX: "ready"}, base_url=BASE)
    assert "<td>~8 s (28 steps)</td>" in info  # 1.5 + 0.25 * 28 = 8.5, FLUX's default steps


@pytest.mark.parametrize("static", [False, True])
def test_every_id_the_script_uses_exists_once(static):
    page = (render_page(None, {}, api_base="https://api.example") if static
            else render_page(_config(_flux(), _hv()), {FLUX: "ready"}))
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids)), "duplicate element ids"
    used = set(re.findall(r"\$\('([^']+)'\)", page))
    used |= set(re.findall(r"getElementById\('([^']+)'\)", page))
    assert used <= set(ids), used - set(ids)


def test_embedded_json_cannot_end_its_script_element():
    assert "</" not in _json({"x": "</script><script>alert(1)"})


def test_durations_read_in_seconds_minutes_or_hours():
    assert [_duration(s) for s in (8.4, 90, 1800, 5400, 7200)] == [
        "8 s", "1.5 min", "30 min", "1.5 h", "2 h"]


def test_server_page_embeds_the_wait_thresholds_and_limits():
    config = FleetConfig(host="0.0.0.0", port=8000, runs_dir=Path("/runs"), models=(_flux(),),
                         limits=Limits(client_per_hour=5), wait=Wait(10, 20, 30))
    ui = _ui(render_page(config, {FLUX: "ready"}))
    assert ui["wait"] == {"notice_s": 10, "suggest_s": 20, "reject_s": 30}
    assert ui["limits"] == {"client_active": 1, "client_per_hour": 5, "ip_per_hour": 2000}


def test_static_page_calls_the_api_base_and_embeds_no_models():
    page = render_page(None, {}, api_base="https://api.example/")
    assert 'window.DIFFLET_API = "https://api.example";' in page
    assert _ui(page) == {"models": [], "wait": None, "limits": None}
    assert "<th>Status</th>" not in page and "Example requests" not in page
    assert "API + '/ui/models'" in page and 'id="prompt"' in page
    # one file: nothing loaded from elsewhere (the favicon is an inline data: URI)
    assert re.search(r'<(?:link|img|script)\b[^>]*\b(?:href|src)="(?!data:)', page) is None


def test_page_script_sends_a_client_id_kept_in_local_storage():
    page = render_page(_config(_flux()), {FLUX: "ready"})
    assert "'X-Difflet-Client': CLIENT" in page
    assert "localStorage.getItem" in page


def test_an_empty_seed_is_42_not_random():
    for page in (render_page(_config(_flux(), _hv()), {FLUX: "ready"}),
                 render_page(None, {}, api_base="https://api.example")):  # static copy too
        assert 'id="seed" type="number" min="0" placeholder="42"' in page
        assert "window.DIFFLET_SEED = 42;" in page
        assert "seedValue === null ? DEFAULT_SEED : seedValue" in page
        assert "Math.random" not in page and "seed is random" not in page
    info = render_info(_config(_flux(), _hv()), {FLUX: "ready"}, base_url=BASE)
    assert "&quot;seed&quot;: 42}" in info and "-F &#x27;seed=42&#x27;" in info
