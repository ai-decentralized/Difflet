"""The gateway's page at ``/``: generate an image or a video with any ready model, plus every
model's shapes, status and an example API request.

Server-rendered from the fleet file; a small inline script calls the gateway's ``/v1`` routes
(the page sends no API key: it works when the gateway runs without one) and polls ``/ready`` and
``/queue`` instead of reloading the page, so a running generation is never lost. A static copy
(``difflet gateway page``), hosted elsewhere, calls the gateway at its API base and loads the
models from ``/ui/models``. Every generation request carries the browser's ``X-Difflet-Client``
id for the gateway's per-client limits.
"""

from __future__ import annotations

import base64
import functools
import json
from importlib import resources
from dataclasses import asdict
from html import escape
from typing import Mapping

from difflet.serving.gateway.fleet import FleetConfig, FleetEntry

_ASSETS = resources.files(__package__)
#: The README's logo (docs/assets/difflet-logo-black.svg) with the wordmark in currentColor, so one
#: inline copy reads in both themes; the favicon is its gradient mark alone.
_LOGO = (_ASSETS / "difflet-logo.svg").read_text().replace(
    '<svg width="389" height="90"', '<svg class="logo" role="img" aria-label="Difflet"', 1)
_FAVICON = "data:image/svg+xml;base64," + base64.b64encode(
    (_ASSETS / "difflet-icon.svg").read_bytes()).decode()

QUEUE_LINE = ("Each model runs one request at a time; others wait in its queue (HTTP 429 when the "
              "queue is full or times out).")
_STATUS_HELP = {
    "ready": "serving requests",
    "loading": "the backend process is up and still loading its model",
    "recovering": "the backend is restarting its worker after a failure",
    "down": "no backend process, or it serves another model",
}
_AUTH = '-H "Authorization: Bearer $DIFFLET_API_KEY"'
#: The seed the page sends when its Seed field is empty, and the seed of the /info examples: the
#: same prompt gives the same result unless the visitor picks another seed.
DEFAULT_SEED = 42
#: Per kind: the hint under the prompt box and the example buttons, (label, prompt) each. The
#: video prompts are long on purpose: no rewrite model expands a short prompt here, and the video
#: models (HunyuanVideo above all) follow a detailed one far better. Each stays under 150 words,
#: inside every served video model's prompt budget.
EXAMPLE_PROMPTS = {
    "image": {
        "hint": "",
        "prompts": tuple((p, p) for p in (
            "a small red sailboat on a calm blue lake at sunrise",
            "a cat sitting on a wooden bench in a sunlit park, shallow depth of field",
            "a cozy coffee shop interior on a rainy evening, warm light, film photo",
            "an astronaut riding a horse on the moon, highly detailed illustration",
        )),
    },
    "video": {
        "hint": ("Video models do much better with a long, detailed prompt: the subject and how it "
                 "looks, what it does in order, the scene, the lighting and the camera."),
        "prompts": (
            ("Cat in a sunlit garden",
             "A photorealistic, cinematic shot of an orange tabby cat walking along a low stone "
             "edge in a sunlit garden. The cat has a soft striped orange coat, white paws and "
             "green eyes; its tail is raised as it steps forward calmly and glances around. "
             "Around it are blooming lavender, yellow daisies and green leafy plants, with a "
             "gravel path and a wooden fence softly blurred in the background. Bright "
             "late-morning sunlight casts dappled shadows through the leaves. The camera follows "
             "the cat slowly at its eye level, with a shallow depth of field and natural colors."),
            ("Golden retriever at sunset",
             "A cinematic slow-motion shot of a happy golden retriever running along a sandy "
             "beach at sunset. The dog has a fluffy golden coat that ripples with each stride, "
             "floppy ears bouncing and tongue out. It runs toward the camera along the wet sand "
             "at the water's edge, splashing through shallow foam as small waves roll in behind "
             "it. The low sun sits on the horizon, casting warm golden backlight, long shadows "
             "and a glowing rim of light around the fur; the sky fades from orange to soft pink. "
             "The camera tracks backward at a low angle with a shallow depth of field, "
             "photorealistic."),
            ("Red fox in fresh snow",
             "A cinematic, photorealistic wildlife shot of a red fox walking through fresh, deep "
             "snow in a quiet pine forest. The fox has a thick russet-orange coat, a white chest, "
             "black legs and a bushy white-tipped tail. It moves from left to right with slow, "
             "careful steps, its paws sinking into the powdery snow and leaving a trail of prints, "
             "head low and ears alert. Tall snow-covered pine trees stand in the soft-focus "
             # "cool blue tones" here turned LTX-2's whole frame blue and oversaturated
             # (2026-11-29, seed 42: blue minus red 90 -> 20, saturation 0.64 -> 0.38)
             "background while light snowflakes drift down. Soft natural morning daylight, white "
             "snow and true-to-life colors. The camera tracks the fox smoothly at eye level "
             "with a shallow depth of field."),
            ("Waves on a rocky coast",
             "A cinematic slow-motion shot of powerful ocean waves crashing against dark, jagged "
             "volcanic rocks on a rugged coastline. Turquoise water surges forward, rises and "
             "explodes into white spray and foam that bursts high into the air, then pours back "
             "down the rock faces in thin streams. Mist hangs over the water as the next wave "
             "builds in the background. Overcast sky with soft, diffuse light and a cool "
             "blue-gray palette. The camera holds a steady low-angle wide shot near the rocks, "
             "catching fine droplets in sharp detail; photorealistic, dramatic and atmospheric."),
        ),
    },
}
_CSS = """
:root { color-scheme: light dark; --bg: #ffffff; --panel: #f6f8fa; --fg: #1f2328;
  --muted: #59636e; --line: #d1d9e0; --accent: #0969da; --accent-fg: #ffffff;
  --ready: #1a7f37; --loading: #9a6700; --recovering: #bc4c00; --down: #cf222e; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --panel: #151b23; --fg: #e6edf3; --muted: #9198a1; --line: #3d444d;
    --accent: #4493f8; --accent-fg: #0d1117;
    --ready: #3fb950; --loading: #d29922; --recovering: #db6d28; --down: #f85149; } }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 80rem; padding: 1.25rem 1rem 3rem; background: var(--bg);
  color: var(--fg); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
  gap: .5rem 1.5rem; margin-bottom: 1rem; }
h1 { font-size: 1.6rem; margin: 0; line-height: 0; }
.logo { height: 2.25rem; width: auto; margin: .25rem 0 .35rem; }
.powered { color: var(--muted); text-decoration: none; font-size: .9rem; white-space: nowrap; }
.powered b { color: var(--fg); } .powered:hover b { color: var(--accent); }
h2 { font-size: 1.1rem; margin: 0 0 .5rem; }
h3 { font-size: .95rem; margin: 1.25rem 0 .4rem; }
p { color: var(--muted); margin: .25rem 0 1rem; }
a { color: var(--accent); }
.layout { display: grid; grid-template-columns: minmax(18rem, 26rem) 1fr; gap: 1.5rem;
  align-items: start; }
@media (max-width: 860px) { .layout { grid-template-columns: 1fr; } }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  padding: 1rem; }
.pages { display: flex; gap: 1.5rem; border-bottom: 1px solid var(--line); margin-bottom: 1.25rem; }
.pages button { padding: .5rem 0; border: 0; border-bottom: 2px solid transparent; background: none;
  color: var(--muted); font: inherit; font-weight: 600; cursor: pointer; margin-bottom: -1px; }
.pages button:hover { color: var(--fg); }
.pages button[aria-selected="true"] { color: var(--fg); border-bottom-color: var(--accent); }
.tabs { display: flex; gap: .25rem; margin-bottom: 1rem; }
.tabs button { flex: 1; padding: .5rem; border: 1px solid var(--line); border-radius: 8px;
  background: var(--bg); color: var(--fg); font: inherit; cursor: pointer; }
.tabs button[aria-selected="true"] { background: var(--accent); color: var(--accent-fg);
  border-color: var(--accent); font-weight: 600; }
label { display: block; font-size: .85rem; font-weight: 600; margin: .75rem 0 .3rem; }
select, textarea, input { width: 100%; padding: .5rem .6rem; border: 1px solid var(--line);
  border-radius: 8px; background: var(--bg); color: var(--fg); font: inherit; }
textarea { min-height: 6rem; resize: vertical; }
.hint { color: var(--muted); font-size: .8rem; margin-top: .3rem; }
.examples { display: flex; flex-wrap: wrap; gap: .35rem; }
.examples button { border: 1px solid var(--line); border-radius: 1rem; background: var(--bg);
  color: var(--muted); padding: .2rem .65rem; font: inherit; font-size: .8rem; cursor: pointer;
  text-align: left; }
.examples button:hover { color: var(--fg); border-color: var(--muted); }
.warn { color: var(--recovering); } .warn:empty { display: none; }
.warn button { border: 1px solid currentColor; border-radius: 1rem; background: var(--bg);
  color: var(--accent); padding: 0 .55rem; font: inherit; cursor: pointer; }
details.advanced { margin-top: .75rem; } details summary { cursor: pointer; color: var(--muted); }
.row3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; }
#run { width: 100%; margin-top: 1rem; padding: .65rem; border: 0; border-radius: 8px;
  background: var(--accent); color: var(--accent-fg); font: inherit; font-weight: 600;
  cursor: pointer; }
#run:disabled { opacity: .55; cursor: progress; }
#state { min-height: 1.5rem; margin-top: .6rem; font-size: .9rem; color: var(--muted); }
#slots { min-height: 1.1rem; margin-top: .4rem; font-size: .8rem; color: var(--muted); }
.estimate { color: var(--fg); font-weight: 600; }
#state.error { color: var(--down); }
.results-col { display: grid; gap: .5rem; align-content: start; }
.results-head { display: flex; justify-content: flex-end; gap: .75rem; min-height: 1.2rem;
  font-size: .8rem; color: var(--muted); }
.results { display: grid; gap: 1rem; }
button.link { padding: 0; border: 0; background: none; color: var(--accent); font: inherit;
  text-decoration: underline; cursor: pointer; }
button.link:disabled { color: var(--muted); text-decoration: none; cursor: default; }
.card.job .meta progress { display: block; width: 100%; height: .4rem; margin: .5rem 0;
  accent-color: var(--accent); }
.card.job .note { color: var(--loading); }
.card.failed .status { color: var(--down); }
.empty { color: var(--muted); border: 1px dashed var(--line); border-radius: 10px; padding: 3rem 1rem;
  text-align: center; }
.card { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: var(--panel); }
.card img, .card video { display: block; width: 100%; height: auto; background: #000; }
.card .meta { padding: .6rem .8rem; font-size: .85rem; color: var(--muted); }
.card .meta b { color: var(--fg); }
.notice { font-size: .8rem; color: var(--muted); margin-top: 1rem; }
section.api { margin-top: 2.5rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: .55rem .75rem; border-bottom: 1px solid var(--line);
  white-space: nowrap; vertical-align: top; }
th { color: var(--muted); font-size: .8rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: .03em; }
code, pre { font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
pre { margin: 0; padding: .75rem 1rem; background: var(--panel); border: 1px solid var(--line);
  border-radius: 6px; overflow-x: auto; }
#page-performance p { max-width: 62rem; }
#page-performance h3 { margin-top: 2rem; }
#page-performance :is(th, td):nth-child(n+3) { text-align: right;
  font-variant-numeric: tabular-nums; }
#page-performance td:first-child { white-space: normal; min-width: 10rem; }
.badge { display: inline-block; padding: 0 .55rem; border: 1px solid currentColor;
  border-radius: 1rem; font-size: .8rem; font-weight: 600; }
.ready { color: var(--ready); } .loading { color: var(--loading); }
.recovering { color: var(--recovering); } .down { color: var(--down); }
"""
_SCRIPT = r"""
const $ = (id) => document.getElementById(id);
const API = window.DIFFLET_API || '';  // the gateway; '' when it served this page itself
const DEFAULT_SEED = window.DIFFLET_SEED;  // sent when the Seed field is empty
const UI = JSON.parse($('ui').textContent);
const EXAMPLES = JSON.parse($('example-prompts').textContent);
// A static copy of the page embeds no models: it loads them, with the wait thresholds and the
// limits, from GET /ui/models.
const STATIC = UI.models.length === 0;
let MODELS = UI.models;
let WAIT = UI.wait;
let LIMITS = UI.limits;
let kind = 'image';
// This browser's requests in flight, by a local id: each has its card and its cancel().
const ACTIVE = new Map();
let jobSeq = 0;
const activeLimit = () => (LIMITS && LIMITS.client_active) || 1;
let QUEUE = {};  // model id -> requests running or waiting (GET /queue)
// This browser's id for the gateway's per-client limits; in memory when storage is blocked.
const CLIENT = (() => {
  const fresh = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (b) => b.toString(16).padStart(2, '0')).join('');
  try {
    let id = localStorage.getItem('difflet-client');
    if (!/^[A-Za-z0-9_-]{8,64}$/.test(id || '')) {
      id = fresh();
      localStorage.setItem('difflet-client', id);
    }
    return id;
  } catch (e) { return fresh(); }
})();

function shapeText(s) { return s[2] ? s[0] + '×' + s[1] + '×' + s[2] : s[0] + '×' + s[1]; }
function duration(seconds) {
  if (seconds < 90) return Math.round(seconds) + ' s';
  const [value, unit] = seconds < 5400 ? [seconds / 60, ' min'] : [seconds / 3600, ' h'];
  return value.toFixed(1).replace(/\.0$/, '') + unit;  // '2 h', '1.5 h'
}
// Seconds a request should take (measured: base + per step), null without a measurement.
function estimate(m, steps) {
  const n = steps === null ? m.steps : steps;
  return m && m.estimate && n ? m.estimate.base + m.estimate.per_step * n : null;
}
function current() { return MODELS.find((m) => m.id === $('model').value); }
function setState(text, error) { $('state').textContent = text; $('state').className = error ? 'error' : ''; }

function renderModels() {
  const select = $('model');
  const keep = select.value;
  select.innerHTML = '';
  for (const m of MODELS.filter((m) => m.kind === kind)) {
    const option = document.createElement('option');
    option.value = m.id;
    const waiting = QUEUE[m.id] || 0;
    option.textContent = m.label + (m.status === 'ready' ? '' : '  (' + m.status + ')')
      + (waiting ? '  · ' + waiting + ' in queue' : '');
    option.disabled = m.status !== 'ready';
    select.appendChild(option);
  }
  const ready = [...select.options].filter((o) => !o.disabled);
  if (ready.some((o) => o.value === keep)) select.value = keep;
  else if (ready.length) select.value = ready[0].value;
  renderModelInfo();
}

function renderModelInfo() {
  const m = current();
  const info = $('model-info');
  info.textContent = m ? 'Shape ' + shapeText(m.shapes[0])
    + ((m.replicas || 1) > 1 ? ' · devices ' : ' · device ') + m.devices
    + (m.steps ? ' · default ' + m.steps + ' steps' : '')
    : (STATIC && !MODELS.length ? 'Loading models…' : 'No ' + kind + ' model is ready yet.');
  const steps = readNumber('steps');
  const seconds = m ? estimate(m, steps) : null;
  if (seconds !== null) {
    const est = document.createElement('span');
    est.className = 'estimate';
    est.textContent = 'Estimated ~' + duration(seconds) + ' at ' + (steps === null ? m.steps : steps) + ' steps';
    info.append(document.createElement('br'), est);
  }
  if (m) {
    // The requests ahead are assumed to run at their model's default steps.
    const waiting = QUEUE[m.id] || 0;
    const each = estimate(m, null);
    const queue = document.createElement('span');
    queue.className = 'estimate';
    queue.textContent = waiting === 0 ? 'Queue: empty, starts right away'
      : 'Queue: ' + waiting + ' running or waiting'
        + (each !== null && seconds !== null
          ? ' · total wait ~' + duration(waiting * each / (m.replicas || 1) + seconds) : '');
    info.append(document.createElement('br'), queue);
  }
  const tooBusy = renderWait(m);
  $('guidance-box').hidden = !m || m.guidance === null;
  $('steps').placeholder = m && m.steps ? String(m.steps) : 'default';
  $('guidance').placeholder = m && m.guidance !== null ? String(m.guidance) : '';
  const full = ACTIVE.size >= activeLimit();
  $('run').disabled = full || !m || m.status !== 'ready' || tooBusy;
  $('slots').textContent = ACTIVE.size === 0 ? ''
    : ACTIVE.size + ' of ' + activeLimit() + ' running or waiting'
      + (full ? ': wait for one to finish, or cancel one' : '; you can start another');
}

// Seconds before a new request on m starts, as the gateway estimates it: the requests ahead at
// the model's default steps. null without an estimate.
function waitFor(m) {
  const each = estimate(m, null);
  // a model on several backends (replicas) works through its queue that many at a time
  return each === null ? null : (QUEUE[m.id] || 0) * each / (m.replicas || 1);
}

// The long-wait warning under the queue line; true when the gateway would refuse the request.
function renderWait(m) {
  const box = $('wait');
  box.textContent = '';
  const wait = m && WAIT ? waitFor(m) : null;
  if (wait === null || wait < WAIT.notice_s) return false;
  const tooBusy = wait >= WAIT.reject_s;
  box.append(tooBusy ? 'This model is too busy right now (over ' + duration(WAIT.reject_s)
    + '); please choose another model.' : 'Long wait: about ' + duration(wait) + ' before it starts.');
  if (wait >= WAIT.suggest_s) {
    const better = MODELS.filter((o) => o.id !== m.id && o.kind === m.kind && o.status === 'ready'
      && waitFor(o) !== null && waitFor(o) < wait).sort((a, b) => waitFor(a) - waitFor(b)).slice(0, 2);
    if (better.length) box.append(' Consider another model: ');
    for (const o of better) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = o.label + (waitFor(o) ? ' (~' + duration(waitFor(o)) + ' wait)' : ' (no wait)');
      b.onclick = () => { $('model').value = o.id; renderModelInfo(); };
      box.append(b, ' ');
    }
  }
  return tooBusy;
}

function renderLimits() {
  $('limits').textContent = LIMITS ? 'Each browser can have ' + LIMITS.client_active
    + (LIMITS.client_active === 1 ? ' request' : ' requests') + ' running or waiting, and run up to '
    + LIMITS.client_per_hour + ' per hour.' : '';
}

function renderExamples() {
  const box = $('examples');
  box.innerHTML = '';
  for (const [label, text] of EXAMPLES[kind].prompts) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.title = text;
    b.onclick = () => { $('prompt').value = text; };
    box.appendChild(b);
  }
  $('prompt-hint').textContent = EXAMPLES[kind].hint;
}

function selectTab(next) {
  kind = next;
  for (const b of document.querySelectorAll('.tabs button')) {
    b.setAttribute('aria-selected', String(b.dataset.kind === kind));
  }
  renderModels();
  renderExamples();
}

async function api(url, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  let body = null;
  try { body = JSON.parse(text); } catch (e) { body = null; }
  if (!response.ok) {
    const message = body && body.error && body.error.message;
    throw new Error(message || ('HTTP ' + response.status));
  }
  return body;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// An image is a job too (POST /v1/images/jobs, the chat completion's body): the gateway holds the
// request, so a queue longer than a proxy's request timeout (Cloudflare: ~100 s) does not end it.
async function submitImage(m, params) {
  const extra = { height: m.shapes[0][0], width: m.shapes[0][1], seed: params.seed };
  if (params.steps !== null) extra.num_inference_steps = params.steps;
  if (params.guidance !== null) extra.guidance_scale = params.guidance;
  const job = await api(API + '/v1/images/jobs', {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Difflet-Client': CLIENT },
    body: JSON.stringify({ model: m.id, messages: [{ role: 'user', content: params.prompt }], extra_body: extra }),
  });
  return job.id;
}

async function submitVideo(m, params) {
  const [height, width, frames] = m.shapes[0];
  const form = new FormData();
  form.append('model', m.id);
  form.append('prompt', params.prompt);
  form.append('size', width + 'x' + height);
  form.append('num_frames', String(frames));
  form.append('seed', String(params.seed));
  if (params.steps !== null) form.append('num_inference_steps', String(params.steps));
  if (params.guidance !== null) form.append('guidance_scale', String(params.guidance));
  const job = await api(API + '/v1/videos', {
    method: 'POST', headers: { 'X-Difflet-Client': CLIENT }, body: form });
  return job.id;
}

// ---- History: finished results kept in this browser (IndexedDB), the newest HISTORY_MAX, so a
// reload keeps them. A private window may refuse storage: the results then last as long as the page.
const HISTORY_MAX = 60;
let historyDb = null;
function openHistory() {
  return new Promise((resolve) => {
    let req;
    try { req = indexedDB.open('difflet', 1); } catch (e) { resolve(null); return; }
    req.onupgradeneeded = () => req.result.createObjectStore('results', { keyPath: 'id', autoIncrement: true });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  });
}
function store(mode, fn) {
  return new Promise((resolve, reject) => {
    if (!historyDb) { resolve(null); return; }
    const tx = historyDb.transaction('results', mode);
    const req = fn(tx.objectStore('results'));
    tx.oncomplete = () => resolve(req ? req.result : null);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}
async function saveResult(record) {
  try {
    record.id = await store('readwrite', (st) => st.add(record));
    const keys = (await store('readonly', (st) => st.getAllKeys())) || [];
    const drop = keys.slice(0, Math.max(0, keys.length - HISTORY_MAX));  // ascending: the oldest
    if (drop.length) {
      await store('readwrite', (st) => { for (const k of drop) st.delete(k); return null; });
      for (const k of drop) {
        const old = document.querySelector('#results .card[data-id="' + k + '"]');
        if (old) old.remove();
      }
    }
  } catch (e) { /* storage full or refused: the card stays for this page */ }
}

// ---- Jobs in flight (image and video), by id, so a reload resumes them: they keep going on the
// server. (The key keeps its first name, from when only videos were jobs.)
const PENDING_KEY = 'difflet-pending-videos';
function pendingJobs() {
  try { return JSON.parse(localStorage.getItem(PENDING_KEY) || '[]'); } catch (e) { return []; }
}
function setPending(list) { try { localStorage.setItem(PENDING_KEY, JSON.stringify(list)); } catch (e) { /* in memory only */ } }
function addPending(p) { setPending(pendingJobs().filter((x) => x.id !== p.id).concat([p])); }
function dropPending(id) { setPending(pendingJobs().filter((x) => x.id !== id)); }

function showEmpty() {
  const results = $('results');
  const cards = results.querySelectorAll('.card').length;
  let empty = results.querySelector('.empty');
  if (cards && empty) empty.remove();
  if (!cards && !empty) {
    empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'Results appear here.';
    results.append(empty);
  }
  $('clear-history').hidden = !results.querySelector('.card:not(.job)');
}

function resultCard(record, fresh) {
  const card = document.createElement('div');
  card.className = 'card';
  if (record.id !== undefined) card.dataset.id = record.id;
  const url = URL.createObjectURL(record.blob);
  const el = document.createElement(record.type === 'image' ? 'img' : 'video');
  el.src = url;
  if (record.type === 'video') {
    el.controls = true; el.loop = true; el.muted = true; el.playsInline = true; el.autoplay = fresh;
  } else el.alt = record.prompt;
  const meta = document.createElement('div');
  meta.className = 'meta';
  const head = document.createElement('b');
  head.textContent = record.label;
  const link = document.createElement('a');
  link.href = url;
  link.download = record.type === 'image' ? 'difflet.png' : 'difflet.mp4';
  link.textContent = 'download';
  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'link';
  remove.textContent = 'remove';
  remove.onclick = async () => {
    card.remove();
    URL.revokeObjectURL(url);
    showEmpty();
    if (record.id !== undefined) {
      try { await store('readwrite', (st) => st.delete(record.id)); } catch (e) { /* gone anyway */ }
    }
  };
  meta.append(head, ' · ' + record.seconds.toFixed(1) + ' s · seed ' + record.seed + ' · '
    + (record.steps === null ? 'default' : record.steps) + ' steps · '
    + new Date(record.created).toLocaleString() + ' · ', link, ' · ', remove,
    document.createElement('br'), record.prompt);
  card.append(el, meta);
  return card;
}

async function loadHistory() {
  let records = [];
  try { records = (await store('readonly', (st) => st.getAll())) || []; } catch (e) { records = []; }
  records.sort((a, b) => b.created - a.created);
  const results = $('results');
  for (const record of records) results.append(resultCard(record, false));
  // Said only when storage is refused (a private window may): a reload then loses the results.
  $('history-note').textContent = historyDb ? ''
    : 'This browser does not keep results: they last as long as the page';
  showEmpty();
}

// ---- One request: its card shows the phase, the time against the estimate and Cancel; the form
// stays free, so the browser can run up to limits.client_active requests at once.
function jobCard(m, prompt, expected) {
  const card = document.createElement('div');
  card.className = 'card job';
  const meta = document.createElement('div');
  meta.className = 'meta';
  const head = document.createElement('b');
  head.textContent = m.label;
  const status = document.createElement('span');
  status.className = 'status';
  const cancel = document.createElement('button');
  cancel.type = 'button';
  cancel.className = 'link';
  cancel.textContent = 'cancel';
  const bar = document.createElement('progress');
  bar.max = 1;
  bar.value = 0;
  bar.hidden = expected === null;
  const note = document.createElement('div');
  note.className = 'note';
  const text = document.createElement('div');
  text.textContent = prompt;
  meta.append(head, ' · ', status, ' · ', cancel, bar, note, text);
  card.append(meta);
  $('results').prepend(card);
  showEmpty();
  return { card: card, status: status, cancel: cancel, bar: bar, note: note };
}

async function track(m, params, jobId, startedWall) {
  const local = ++jobSeq;
  const image = m.kind === 'image';
  const expected = estimate(m, params.steps);
  const ui = jobCard(m, params.prompt, expected);
  const job = { phase: 'waiting', cancelled: false, cancel: null };
  const started = startedWall || Date.now();
  ACTIVE.set(local, job);
  renderModelInfo();
  const tick = () => {
    const elapsed = (Date.now() - started) / 1000;
    if (expected !== null) ui.bar.value = Math.min(elapsed / expected, 0.99);
    ui.status.textContent = job.phase + ' · ' + duration(elapsed)
      + (expected === null ? '' : ' of ~' + duration(expected));
  };
  tick();
  const timer = setInterval(tick, 500);
  ui.cancel.onclick = async () => {
    ui.cancel.disabled = true;
    if (job.cancel) await job.cancel(); else job.cancelled = true;
  };
  try {
    if (!jobId) {
      job.phase = 'submitting';
      jobId = await (image ? submitImage : submitVideo)(m, params);
      addPending({ id: jobId, kind: m.kind, model: m.id, label: m.label, prompt: params.prompt,
        seed: params.seed, steps: params.steps, guidance: params.guidance, started: started });
    }
    const path = API + (image ? '/v1/images/jobs/' : '/v1/videos/') + encodeURIComponent(jobId);
    const mine = { 'X-Difflet-Client': CLIENT };  // only the creator may read or cancel a job
    // The gateway drops a pending image job. A video backend cancels a queued job and finishes a
    // running one (409): that one stays here, and counts against the limit, until it ends.
    job.cancel = async () => {
      const response = await fetch(path, { method: 'DELETE', headers: mine });
      if (response.ok) { job.cancelled = true; return; }
      let message = 'HTTP ' + response.status;
      try { message = (await response.json()).error.message; } catch (e) { /* keep the status */ }
      ui.note.textContent = response.status === 409
        ? 'Already running on the server: it cannot be stopped now and will finish.' : message;
    };
    if (job.cancelled) {  // cancel pressed while it was being submitted: cancel it now
      job.cancelled = false;  // stays false on a 409: the job runs on, so it stays tracked
      await job.cancel();
    }
    let state;
    for (;;) {
      if (job.cancelled) throw new DOMException('cancelled', 'AbortError');
      state = await api(path, { headers: mine });
      if (state.status === 'completed') break;
      if (state.status === 'failed' || state.status === 'cancelled') {
        throw new Error((state.error && state.error.message) || (m.kind + ' ' + state.status));
      }
      // An image job's gateway cannot tell its backend's queue from its run.
      job.phase = image ? 'waiting or running' : (state.status === 'queued' ? 'waiting' : 'running');
      await sleep(image ? 2000 : 3000);
    }
    job.phase = 'downloading';
    let blob;
    if (image) {
      blob = await (await fetch(state.result.choices[0].message.content[0].image_url.url)).blob();
    } else {
      const response = await fetch(path + '/content');
      if (!response.ok) throw new Error('could not fetch the video (HTTP ' + response.status + ')');
      blob = await response.blob();
    }
    // A job another tab of this browser has finished already is shown, not kept twice.
    const keep = pendingJobs().some((x) => x.id === jobId);
    dropPending(jobId);
    const record = { type: m.kind, blob: blob, label: m.label, model: m.id, prompt: params.prompt,
      seed: params.seed, steps: params.steps, guidance: params.guidance,
      seconds: (Date.now() - started) / 1000, created: Date.now() };
    const card = resultCard(record, true);
    ui.card.replaceWith(card);
    if (keep) saveResult(record).then(() => { if (record.id !== undefined) card.dataset.id = record.id; });
    refresh();
  } catch (e) {
    const cancelled = job.cancelled || (e && e.name === 'AbortError');
    if (jobId && (cancelled || !(e instanceof TypeError))) dropPending(jobId);
    ui.card.classList.add('failed');
    ui.bar.hidden = true;
    ui.status.textContent = cancelled ? 'cancelled' : 'failed: ' + e.message;
    ui.cancel.textContent = 'dismiss';
    ui.cancel.disabled = false;
    ui.cancel.onclick = () => { ui.card.remove(); showEmpty(); };
    if (cancelled) setTimeout(() => { ui.card.remove(); showEmpty(); }, 4000);
  } finally {
    clearInterval(timer);
    ACTIVE.delete(local);
    renderModelInfo();
  }
}

function resumePending() {
  const dayMs = 24 * 3600 * 1000;
  for (const p of pendingJobs()) {
    if (Date.now() - p.started > dayMs) { dropPending(p.id); continue; }
    const m = MODELS.find((x) => x.id === p.model)
      || { id: p.model, label: p.label, kind: p.kind || 'video', estimate: null, steps: null };
    track(m, p, p.id, p.started);
  }
}

function readNumber(id) {
  const raw = $(id).value.trim();
  return raw === '' ? null : Number(raw);
}

function run() {
  const m = current();
  const prompt = $('prompt').value.trim();
  if (!m) return;
  if (!prompt) { setState('Enter a prompt first.', true); return; }
  if (ACTIVE.size >= activeLimit()) {
    setState('You already have ' + ACTIVE.size + ' requests running or waiting.', true);
    return;
  }
  const seedValue = readNumber('seed');
  const seed = seedValue === null ? DEFAULT_SEED : seedValue;
  // An empty field sends the fleet's default (m.steps, m.guidance: the entry's `defaults`, else
  // the backend's own), so a request runs what the page shows and the estimates assume.
  const stepsValue = readNumber('steps');
  const steps = stepsValue === null ? (m.steps || null) : stepsValue;
  const guidanceValue = m.guidance === null ? null : readNumber('guidance');
  const guidance = m.guidance === null ? null
    : (guidanceValue === null ? m.guidance : guidanceValue);
  setState('');
  track(m, { prompt: prompt, seed: seed, steps: steps, guidance: guidance }, null, null);
}

async function refreshQueue() {
  try {
    QUEUE = (await fetch(API + '/queue').then((r) => r.json())).models || {};
    renderModels();
  } catch (e) { /* keep the last known queue */ }
}

async function refresh() {
  try {
    if (STATIC) {
      const ui = await fetch(API + '/ui/models').then((r) => r.json());
      MODELS = ui.models;
      WAIT = ui.wait;
      LIMITS = ui.limits;
      renderLimits();
    } else {
      const ready = await fetch(API + '/ready').then((r) => r.json());
      for (const m of MODELS) m.status = (ready.models || {})[m.id] || 'down';
    }
    renderModels();
  } catch (e) { /* keep the last known state */ }
}

function selectPage(name) {
  const page = document.getElementById('page-' + name) ? name : 'try';
  for (const b of document.querySelectorAll('.pages button')) {
    b.setAttribute('aria-selected', String(b.dataset.page === page));
  }
  for (const section of document.querySelectorAll('section[data-page]')) {
    section.hidden = section.dataset.page !== page;
  }
}

for (const b of document.querySelectorAll('.pages button')) {
  b.onclick = () => {
    history.replaceState(null, '', b.dataset.page === 'try' ? location.pathname + location.search
      : '#' + b.dataset.page);
    selectPage(b.dataset.page);
  };
}
window.addEventListener('hashchange', () => selectPage(location.hash.slice(1)));
selectPage(location.hash.slice(1));
for (const b of document.querySelectorAll('.tabs button')) b.onclick = () => selectTab(b.dataset.kind);
$('model').onchange = renderModelInfo;
$('steps').addEventListener('input', renderModelInfo);
$('run').onclick = run;
$('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(); });
selectTab(MODELS.length && !MODELS.some((m) => m.kind === 'image') ? 'video' : 'image');
renderLimits();
if (STATIC) refresh();
$('clear-history').onclick = async () => {
  if (!confirm('Remove every result kept in this browser?')) return;
  try { await store('readwrite', (st) => { st.clear(); return null; }); } catch (e) { /* the page clears anyway */ }
  for (const card of [...document.querySelectorAll('#results .card:not(.job)')]) card.remove();
  showEmpty();
};
(async () => {
  historyDb = await openHistory();
  await loadHistory();
  resumePending();
})();
setInterval(refresh, 15000);
refreshQueue();
setInterval(refreshQueue, 5000);
"""


#: The Performance tab's measurements (November 2026): one Trainium3 chip of a trn3.48xlarge, 50
#: steps, seed 42. Per row: model, layout, then the columns of its table's head in _PERFORMANCE.
_SPEED = (
    ("FLUX.1-dev, 1024²", "TP4", "221.4 ms", "50.7 s", "103.6 s", "150 s"),
    ("Qwen-Image, 1024²", "TP4", "302.5 ms", "78.0 s", "103.7 s", "107 s"),
    ("Wan 2.1, 480×832×9, CFG 5.0", "TP4", "872.8 ms", "115.1 s", "142.3 s", "235 s"),
    ("Wan 2.2, 480×832×9, high-noise expert", "TP4", "872.2 ms", "114.8 s", "147.2 s", "225 s"),
    ("Wan 2.2, 480×832×9, both experts", "TP4", "872.1 ms", "118.8 s", "154.7 s", "278 s"),
    ("Wan 2.2, 480×832×81, high-noise expert", "TP4", "10,133 ms", "995.7 s", "1,028.5 s",
     "903 s"),
    ("Wan 2.2, 480×832×81, both experts", "TP4", "10,134 ms", "1,004.3 s", "1,041.4 s", "954 s"),
    ("LTX-2, 480×704×49, CFG 3.5", "TP4", "557.9 ms", "96.7 s", "127.1 s", "103 s"),
    ("HunyuanVideo 1.0, 320×512×61", "TP4", "724 ms¹", "103.4 s", "143.4 s", "182 s"),
    ("HunyuanVideo 1.5, 480×848×121", "TP2 × CFG2", "9,914 ms", "775.6 s", "805.4 s", "1,239 s"),
)
#: PSNR / SSIM of Trainium3's output and of diffusers in bf16, both against diffusers in fp32 on
#: an RTX PRO 6000.
_QUALITY = (
    ("FLUX.1-dev", "TP4", "16.04 dB / 0.773", "15.96 dB / 0.772", "at the floor"),
    ("Wan 2.2, high-noise expert", "TP4", "23.88 dB / 0.858", "23.22 dB / 0.848", "+0.7 dB"),
    ("Wan 2.2, both experts", "TP4", "24.95 dB / 0.920", "24.05 dB / 0.854", "+0.9 dB"),
    ("Wan 2.1", "TP4", "24.34 dB / 0.913", "18.92 dB / 0.823", "+5.4 dB"),
    ("HunyuanVideo 1.0", "TP4", "21.81 dB / 0.913", "19.51 dB / 0.865", "+2.3 dB"),
    ("HunyuanVideo 1.5", "TP2 × CFG2", "30.25 dB / 0.958", "32.58 dB / 0.970", "−2.3 dB"),
    ("Qwen-Image", "TP4", "28.39 dB / 0.976", "34.51 dB / 0.993", "−6.1 dB"),
    ("LTX-2", "TP4", "26.84 dB / 0.928", "34.12 dB / 0.964", "−7.3 dB"),
)
#: One Trainium3 chip against one B200 at AWS on-demand prices ($4.47 per chip-hour, $14.24 per
#: GPU-hour); tests/unit/serving/gateway/test_page.py recomputes the costs from the times.
_COST = (
    ("FLUX.1-dev, 1024²", "TP4 + SP", "10.61 s", "9.21 s", "1.15×", "$0.0132", "$0.0364",
     "2.77×"),
    ("Wan 2.2, 480×832×81, both experts", "TP4", "474.95 s", "299.22 s", "1.59×", "$0.590",
     "$1.184", "2.01×"),
    ("HunyuanVideo 1.5, 480×848×121", "TP2 × CFG2", "442.55 s", "281.65 s", "1.57×", "$0.550",
     "$1.114", "2.03×"),
)


def _table(head: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> str:
    """A table of text cells under ``head``, scrolling sideways on a narrow screen."""
    def line(tag: str, cells: tuple[str, ...]) -> str:
        return "<tr>" + "".join(f"<{tag}>{escape(cell)}</{tag}>" for cell in cells) + "</tr>"
    body = "\n".join(line("td", row) for row in rows)
    return (f'<div class="scroll"><table>\n<thead>{line("th", head)}</thead>\n'
            f"<tbody>\n{body}\n</tbody>\n</table></div>")


_PERFORMANCE = f"""<h2>Trainium3 performance</h2>
<p>Three evaluations from November 2026. In each, every model runs on one Trainium3 chip of a
trn3.48xlarge (4 logical cores, 36 GB of HBM each) with Difflet's native backend, at 50 steps and
seed 42.</p>
<h3>Speed on one Trainium3 chip</h3>
<p>Each model as it is meant to run, with classifier-free guidance where the model uses it.</p>
{_table(("Model, configuration", "Layout", "Step", "Warm e2e", "Cold e2e", "Compile"), _SPEED)}
<p class="notice"><b>Step</b>: the median interval between consecutive denoising steps of a warm
run. <b>Warm e2e</b>: one generate process from its launch to the saved file with the weights in
the page cache (launch, load, warm-up, encode, 50 steps, decode, save), median of three.
<b>Cold e2e</b>: the same after dropping the page cache, with the weights and the compiled
artifacts on local NVMe. <b>Compile</b>: the build into an empty cache. A resident server loads
and warms up once, so a served request takes less than the warm e2e. <b>Layout</b>: TP4 is tensor
parallelism across the chip's 4 logical cores; TP2 × CFG2 runs the two guidance branches side by
side on 2 cores each; SP adds sequence parallelism. ¹ From warm runs of 50 and 10 steps:
(T<sub>50</sub> − T<sub>10</sub>) / 40.</p>
<h3>Output quality against an NVIDIA RTX PRO 6000</h3>
<p>The reference is diffusers 0.38.0 in fp32 on an RTX PRO 6000 (TF32 disabled), with the same
model revisions, settings, prompt and bit-identical initial latents. The floor is the same
diffusers pipeline in bf16 on the same GPU: the deviation bf16 alone introduces. A backend at or
above the floor adds no error of its own.</p>
{_table(("Model", "Layout", "Trainium3 vs GPU fp32", "GPU bf16 vs GPU fp32 (floor)",
         "Trainium3 vs the floor"), _QUALITY)}
<p class="notice">PSNR over RGB on 8-bit values / SSIM on luma, averaged per frame. Images at
1024²; video at 9 frames for Wan and HunyuanVideo 1.5, 61 for HunyuanVideo 1.0 and 49 for LTX-2.
Each figure is one prompt and one seed, so it does not characterise a backend's accuracy, and the
floor depends on the bf16 implementation that produced it. For Qwen-Image the gap to the floor
moves with the content: on a second prompt it is 1.5 dB above its floor (33.88 dB against
32.35 dB).</p>
<h3>Cost per output against an NVIDIA B200</h3>
<p>One Trainium3 chip against one B200 GPU running vLLM-Omni 0.32.0 (torch.compile, cuDNN
attention), each with one model copy and the same weights, settings, prompts and initial noise:
50 steps in bf16, no step caching or quantized attention on either side. The B200 finishes a
request 1.15–1.59× sooner and its GPU-hour costs 3.19× a Trainium3 chip-hour at AWS on-demand
prices, so each output costs 2.0–2.8× less on Trainium3.</p>
{_table(("Model, configuration", "Layout", "Trainium3 time", "B200 time", "B200 speed",
         "Trainium3 cost", "B200 cost", "Trainium3 cheaper by"), _COST)}
<p class="notice"><b>Time</b>: one request (text encoding, denoising and decode) in a resident
process, the median of a run's steady-state requests (4 on Trainium3, 7 on the B200); the first
request, which carries compilation and warm-up, is excluded. These runs are separate from the
speed table's: Wan 2.2 at 81 frames took 9.09 s per step here, against 10.13 s there.
<b>Cost</b>: the time × the on-demand price of one chip or GPU: trn3.48xlarge at $71.52/h ($4.47
per chip-hour, 16 chips), p6-b200.48xlarge at $113.93/h in us-east-1 ($14.24 per GPU-hour, 8
GPUs).</p>"""


def _top(title: str) -> str:
    """The document head and the page header (logo, tagline, Powered by) every page shares."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<link rel="icon" type="image/svg+xml" href="{_FAVICON}">
<style>{_CSS}</style>
</head>
<body>
<header>
<div><h1>{_LOGO}</h1><p>Text-to-image and text-to-video on AWS Trainium.</p></div>
<a class="powered" href="https://yottalabs.ai" target="_blank" rel="noopener">Powered by
<b>Yotta Labs</b></a>
</header>
"""


def render_page(config: FleetConfig | None, statuses: Mapping[str, str], *,
                api_base: str = "") -> str:
    """The generation page at ``/``. Its script calls the gateway at ``api_base`` ('': the page's
    own origin). Without a ``config`` it is the static page (``difflet gateway page``): no models
    embedded, so the script loads them from ``{api_base}/ui/models``. The model table and the API
    examples are on ``/info`` (``render_info``)."""
    ui = ({"models": [], "wait": None, "limits": None} if config is None
          else ui_models(config, statuses))
    return _top("Difflet models") + f"""<nav class="pages" role="tablist">
<button type="button" role="tab" data-page="try" aria-selected="true">Try me</button>
<button type="button" role="tab" data-page="performance" aria-selected="false">Performance</button>
</nav>
<section data-page="try" id="page-try">
<div class="layout">
<div class="panel">
<div class="tabs" role="tablist">
<button type="button" role="tab" data-kind="image" aria-selected="true">Text-to-Image</button>
<button type="button" role="tab" data-kind="video" aria-selected="false">Text-to-Video</button>
</div>
<label for="model">Model</label>
<select id="model"></select>
<div class="hint" id="model-info"></div>
<div class="hint warn" id="wait" aria-live="polite"></div>
<label for="prompt">Prompt</label>
<textarea id="prompt" placeholder="Describe what to generate"></textarea>
<div class="hint" id="prompt-hint"></div>
<label>Examples</label>
<div class="examples" id="examples"></div>
<details class="advanced"><summary>Advanced</summary>
<div class="row3">
<div><label for="steps">Steps</label><input id="steps" type="number" min="1" max="50"></div>
<div id="guidance-box"><label for="guidance">Guidance</label>
<input id="guidance" type="number" min="0" max="20" step="0.5"></div>
<div><label for="seed">Seed</label><input id="seed" type="number" min="0" placeholder="{DEFAULT_SEED}"></div>
</div>
<div class="hint">Empty fields use the model's defaults; an empty seed is {DEFAULT_SEED}.</div>
</details>
<button id="run" type="button">Run</button>
<div id="slots" aria-live="polite"></div>
<div id="state" aria-live="polite"></div>
<p class="notice">{escape(QUEUE_LINE)} Estimated times were measured on this server with one
model busy at a time; the wait counts the requests ahead at their model's default steps. A request
must use one of its model's shapes: H×W for images, H×W×F (frames) for videos.
<span id="limits"></span></p>
</div>
<div class="results-col">
<div class="results-head"><span id="history-note"></span><button type="button" class="link"
id="clear-history" hidden>clear history</button></div>
<div class="results" id="results"><div class="empty">Results appear here.</div></div>
</div>
</div>
</section>
<section data-page="performance" id="page-performance" hidden>
{_PERFORMANCE}
</section>
<script type="application/json" id="ui">{_json(ui)}</script>
<script type="application/json" id="example-prompts">{_json(EXAMPLE_PROMPTS)}</script>
<script>window.DIFFLET_API = {_json(api_base.rstrip("/"))};
window.DIFFLET_SEED = {DEFAULT_SEED};</script>
<script>{_SCRIPT}</script>
</body>
</html>
"""


def render_info(config: FleetConfig, statuses: Mapping[str, str], *, base_url: str) -> str:
    """The page at ``/info``: every model's kind, device, shapes, estimated time and status, and
    an example request per model against ``base_url``."""
    rows, examples = [], []
    for entry in config.model_entries():
        status = statuses.get(entry.model_id, "down")
        shapes = ", ".join("×".join(str(n) for n in shape if n is not None)
                           for shape in entry.shapes)
        rows.append(
            f"<tr><td><code>{escape(entry.model_id)}</code></td><td>{escape(entry.kind)}</td>"
            f"<td>{escape(config.devices_label(entry.model_id))}</td><td>{escape(shapes)}</td>"
            f"<td>{escape(estimate_text(entry, entry_defaults(entry)[0]))}</td>"
            f'<td><span class="badge {escape(status)}" title="{escape(_STATUS_HELP.get(status, ""))}">'
            f"{escape(status)}</span></td></tr>")
        examples.append(f"<h3><code>{escape(entry.model_id)}</code></h3>\n"
                        f"<pre><code>{escape(_example(entry, base_url))}</code></pre>")
    return _top("Difflet models: status and API") + f"""<p><a href="/">&larr; Generate images and videos</a></p>
<section class="api">
<h2>Models and status</h2>
<div class="scroll"><table>
<thead><tr><th>Model</th><th>Kind</th><th>Device</th><th>Shapes</th><th>Est. time</th><th>Status</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody>
</table></div>
<h2 style="margin-top:1.5rem">Example requests</h2>
<p>Each uses the model's first shape. Send the gateway's API key as a Bearer token when it has
one; the header is ignored when it has none. JSON: <a href="/v1/models">/v1/models</a>,
<a href="/ready">/ready</a>, <a href="/health">/health</a>.</p>
{chr(10).join(examples)}
</section>
</body>
</html>
"""


def _json(value) -> str:
    """JSON safe inside a ``<script>`` element: no ``</`` can end it early."""
    return json.dumps(value).replace("</", "<\\/")


def ui_models(config: FleetConfig, statuses: Mapping[str, str]) -> dict:
    """What the page's script needs (``GET /ui/models``, embedded in the server-rendered page):
    every model with its live status, the wait thresholds and the limits."""
    return {"models": [_ui_model(config, e, statuses.get(e.model_id, "down"))
                       for e in config.model_entries()],
            "wait": asdict(config.wait), "limits": asdict(config.limits)}


def _ui_model(config: FleetConfig, entry: FleetEntry, status: str) -> dict:
    steps, guidance = entry_defaults(entry)
    return {
        "id": entry.model_id,
        "label": entry.model_id.rsplit("/", 1)[-1],
        "kind": entry.kind,
        "devices": config.devices_label(entry.model_id),
        "replicas": len(config.backends(entry.model_id)),
        "shapes": [list(shape) for shape in entry.shapes],
        "status": status,
        "steps": steps,
        "guidance": guidance,
        "estimate": (None if entry.estimate is None
                     else {"base": entry.estimate[0], "per_step": entry.estimate[1]}),
    }


def estimate_text(entry: FleetEntry, steps: int | None) -> str:
    """"~9 s (28 steps)" from the entry's measured estimate, "" without one."""
    if entry.estimate is None or not steps:
        return ""
    return f"~{_duration(entry.estimate[0] + entry.estimate[1] * steps)} ({steps} steps)"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{round(seconds)} s"
    value, unit = (seconds / 60, "min") if seconds < 5400 else (seconds / 3600, "h")
    return f"{value:.1f}".removesuffix(".0") + f" {unit}"  # "2 h", "1.5 h"


def entry_defaults(entry: FleetEntry) -> tuple[int | None, float | None]:
    """The steps and guidance scale the page sends when its fields are empty, and that the
    estimates and the wait thresholds assume: the fleet entry's ``defaults`` where set, else the
    backend's own (``model_defaults``)."""
    steps, guidance = model_defaults(entry.model_id)
    if entry.default_steps is not None:
        steps = entry.default_steps
    if entry.default_guidance is not None:
        guidance = entry.default_guidance
    return steps, guidance


@functools.cache
def model_defaults(model_id: str) -> tuple[int | None, float | None]:
    """The steps and guidance scale a backend uses when a request omits them (the model's
    ``ModelSpec``; guidance None when the model takes none). A model the neuron backend does not
    serve from its spec (MiniMax-H3, whose spec is CUDA's alone) takes its serving metadata's
    steps and no guidance scale."""
    from difflet.backends.neuron.serving import NATIVE_SERVED_CHECKPOINTS
    from difflet.models.spec import gpu_model_spec
    from difflet.registry import resolve_model
    from difflet.serving.model_registry import serving_default_steps

    try:
        name = resolve_model(model_id).name
        # The fleet's backends run on neuron (launcher.FIXED_ENV), which reads only these specs.
        spec = gpu_model_spec(name) if name in NATIVE_SERVED_CHECKPOINTS else None
    except (KeyError, ValueError):
        spec = None
    if spec is None:
        return serving_default_steps(model_id), None
    guidance = None if spec.guidance == "none" else spec.default_guidance_scale
    return spec.default_steps, guidance


def _example(entry: FleetEntry, base_url: str) -> str:
    height, width, frames = entry.shapes[0]
    base = base_url.rstrip("/")
    if entry.kind == "image":
        body = json.dumps(entry.model_id)
        return (
            f"curl -sS -X POST {base}/v1/chat/completions \\\n"
            f"  {_AUTH} \\\n"
            '  -H "Content-Type: application/json" \\\n'
            f"  -d '{{\"model\": {body},\n"
            '       "messages": [{"role": "user", "content": "a small red sailboat on a calm blue lake"}],\n'
            f'       "extra_body": {{"height": {height}, "width": {width}, "seed": {DEFAULT_SEED}}}}}\' \\\n'
            "  | jq -r '.choices[0].message.content[0].image_url.url' | cut -d, -f2- "
            "| base64 -d > image.png")
    return (
        f"video_id=$(curl -sS -X POST {base}/v1/videos \\\n"
        f"  {_AUTH} \\\n"
        f"  -F 'model={entry.model_id}' \\\n"
        "  -F 'prompt=a cinematic mountain landscape at sunrise' \\\n"
        f"  -F 'size={width}x{height}' -F 'num_frames={frames}' -F 'seed={DEFAULT_SEED}' "
        "| jq -r .id)\n"
        "# repeat until the status is \"completed\"\n"
        f'curl -sS {_AUTH} "{base}/v1/videos/$video_id" | jq .status\n'
        f'curl -fL {_AUTH} "{base}/v1/videos/$video_id/content" -o video.mp4')
