# Furiosa RNGD backend: MiniMax-H3 results

All figures were measured by Yotta Labs on one server, through `difflet serve`, with the same
prompts and seed in every case.

## Setup

| | |
|---|---|
| Server | 8 Furiosa RNGD cards (48 GB HBM each); cards 4-7 used, one four-chip replica |
| RNGD software | driver 2026.4.1, firmware 2026.4.2, `cargo-furiosa-opt` 0.9.0+g01946fbb |
| Difflet | 1a049f22, the tree merged as #251; the adaptive row at #253, which leaves the request path unchanged |
| Engine | `furiosa-opt-engine` at e0adbe93, built from source by the `furiosa` extra |
| Python | 3.12.3 |
| Checkpoint | MiniMaxAI/MiniMax-H3, revision 42ed227e, `FL2VA` |

## Workload

- Text to video with audio, 1344x768, 124 frames at 24 fps (5.17 s), 32 kHz stereo audio.
- `num_inference_steps=51`, which is 50 transformer evaluations; seed 424242424251.
- Two prompts: 77 tokens and 1,625 tokens.
- `--tp-degree 4`, one request at a time.

## Method

- The server is started once per TeaCache mode. One request is discarded after each start.
- End to end (E2E) is the `X-Inference-Time-S` response header of `/v1/videos/sync` with TeaCache
  off and the client's wall time for the cached modes; the two agree to 0.1 s.
- Stage times are the worker's own `request:` log line.
- Each figure is the median of $n$ requests: $n = 5$ with TeaCache off, $n = 3$ with a cached mode.
- Adaptive TeaCache uses `difflet/backends/furiosa/minimax_h3/teacache_768x1344.json`: vLLM-Omni's
  MiniMax-H3 coefficients in Difflet's format (threshold 0.17, accumulate mode, `num_steps` 50,
  one warm-up step). It was not fitted on RNGD.

## Results

| Prompt | TeaCache | E2E | DiT step (mean) | Steps cached | Text encode | Decode |
|---|---|---|---|---|---|---|
| 77 tokens | off | 260.1 s | 5.01 s | 0 of 50 | 0.46 s | 5.45 s |
| 1,625 tokens | off | 291.3 s | 5.63 s | 0 of 50 | 1.16 s | 5.32 s |
| 77 tokens | `--teacache-speedup 1.2` (adaptive) | 214.9 s | 4.12 s | 9 of 50 | 0.45 s | 5.44 s |
| 77 tokens | `--teacache-cadence 2` | 159.9 s | 3.02 s | 20 of 50 | 0.46 s | 5.31 s |
| 77 tokens | `--teacache-online-delta 0.6` | 165.6 s | 3.12 s | 19 of 50 | 0.45 s | 5.39 s |

- The five TeaCache-off requests of each prompt span 1.3 s (77 tokens) and 1.0 s (1,625 tokens).
- The 31.2 s between the two prompts is the transformer step: $50 \times (5.63 - 5.01) = 31$ s.
  Text encoding accounts for 0.7 s of it.
- The 77-token figure matches the same server under vLLM-Omni 0.31.0rc1 with Furiosa's plugin
  (261.2 s, engine of 4 December). The 1,625-token figure was 351.7 s there; the difference is the
  engine's batched prompt encoding.

## TeaCache output against TeaCache off

SSIM and PSNR over all 124 frames of the returned MP4s, same prompt (77 tokens) and seed. These
measure similarity to the uncached output, not quality, and include the H.264 encoding of both
files.

| Pair | SSIM | PSNR |
|---|---|---|
| off, two requests with identical output | 1.000 | identical |
| off, two requests with differing output | 0.991 | 45.6 dB |
| off against adaptive 1.2 | 0.987 | 42.0 dB |
| off against cadence 2 | 0.837 | 24.6 dB |
| off against online-delta 0.6 | 0.820 | 24.2 dB |
| cadence 2, two requests | 0.991 | 45.6 dB |

- Three of the five TeaCache-off requests returned identical video; the other two differ from them
  at the level of the second row. A fixed seed does not make the output bit-reproducible.
- The adaptive output is close to that run-to-run level; cadence 2 and online-delta 0.6 are not.
- The cadence-2 output shows no visible difference from the uncached one in a side-by-side of this
  prompt: edge energy 3.77 against 3.80, mean frame-to-frame change 6.14 against 5.99, audio
  waveform correlation 0.986. The differences are in small background detail. One prompt is not an
  evaluation of the mode.

## Not measured

- `--dp-degree 2` on eight chips.
- Power.

## Reproduce

```bash
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu -e '.[furiosa]'
ulimit -n 65536
DIFFLET_BACKEND=furiosa FURIOSA_VISIBLE_CHIPS=4,5,6,7 difflet serve \
  --model-id MiniMaxAI/MiniMax-H3 --tp-degree 4 --request-timeout 1800 --port 8091
# add --teacache-cadence 2 or --teacache-online-delta 0.6 for the cached rows, or
# --teacache-speedup 1.2 --teacache-calibration \
#   difflet/backends/furiosa/minimax_h3/teacache_768x1344.json for the adaptive row

curl -sS -X POST http://127.0.0.1:8091/v1/videos/sync \
  -F model=MiniMaxAI/MiniMax-H3 --form-string "prompt=$(cat prompt.txt)" \
  -F num_inference_steps=51 -F seed=424242424251 -D headers.txt -o out.mp4
```
