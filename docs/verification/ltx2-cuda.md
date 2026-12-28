# LTX-2 on CUDA

Lightricks/LTX-2 runs on the existing single-device GPU application lifecycle.
Python can return joint audio/video or both latent streams. The generic CLI and
video-serving interfaces return video only; they do not mux the generated audio.

Both frontends ran end to end on one RTX PRO 6000 Blackwell 96 GB, in eager mode with
the default `diffusers` profile, at 384x256, 9 frames and 24 fps. The CLI and HTTP MP4s
matched the Python video at 27.16 dB and 31.74 dB PSNR against a 25 dB bar, two
identical HTTP requests returned identical MP4s, and a request outside the server's
profile got `400 profile_mismatch`. This run, like the audiovisual correctness and
performance measurements below, precedes the submission extraction; the `--torch-compile`,
`--dp` and CFG-parallel runs used the current code.

With `--torch-compile` on one RTX PRO 6000 at the same shape and 40 steps, `difflet run`
returned a tensor bit-identical to the compiled Python API's, the CLI and HTTP MP4s decoded
to the frames that output gives through each writer, and Dynamo traced compiled graphs in
both processes. With the default profile at that shape, compiled and eager output are
bit-identical.

Use BF16 and one resident shape, on one GPU, on two with CFG-parallel, or split across GPUs
with tensor parallelism. Height/width must be multiples of 32; frame count must be 8k+1.
Of TeaCache, only the fixed cadence (`--teacache-cadence N`) runs. CP/SP parallelism,
quantization, offload, TAEF1 and bucketed shapes are outside this CUDA implementation. With
the default profile, `difflet run --dp 2 --requests` ran four requests on two H200 141 GB,
each output identical to the same request on one card, with generation 1.95× faster than
on one card. Other models' GPU behavior and Trainium/Neuron/TPU implementations are
unchanged.

## Installation and Python generation

The opt-in official-compatible profile uses a separate Linux x86_64/Python 3.12
runtime. Do not combine it with the older `cuda` extra or `requirements-cuda.lock`.
Start from a fresh virtual environment:

```bash
python3.12 -m venv .venv-ltx2
source .venv-ltx2/bin/activate
pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-ltx2-cuda.lock
pip install -e '.[ltx2-cuda]'
export DIFFLET_BACKEND=cuda
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Export the workspace setting **before the process starts**, so it is in place
before CUDA initializes. The profile checks it when the pipeline is constructed and
refuses to start without it; it never sets or changes the variable itself. Python
callers explicitly select TP=1;
the shared registry's Trainium topology remains the default when `parallel` is omitted.

```python
from difflet import DiffletParallelConfig, DiffletPipeline

pipe = DiffletPipeline.from_pretrained(
    "Lightricks/LTX-2",
    backend="cuda",
    parallel=DiffletParallelConfig(tp_degree=1),
    dtype="bf16",
    height=512,
    width=768,
    num_frames=121,
    application_kwargs={
        "generation_profile": "ltx_official_bf16",
        "torch_compile": True,  # False selects eager
    },
)
result = pipe.app.generate_audio_video(
    "A small orange cat walks across a sunlit garden path, birds singing softly in the background.",
    negative_prompt="blurry, distorted, low quality",
    num_inference_steps=40,
    guidance_scale=4.0,
    seed=0,
)
print(result.frames.shape, result.audio.shape, result.sample_rate)
```

The default `generation_profile="diffusers"` preserves the stock Diffusers schedule
and sampler behavior. `ltx_official_bf16` explicitly selects the native-compatible
schedule, conditioning, rotary arithmetic and BF16 sampler/guidance/update order.
Compilation preserves BF16 intermediate casts and native RMS normalization and
retains eager GEMM selection. These policies are local to LTX-2; other GPU models
continue using the shared compiler's existing mode.

## CFG-parallel on two GPUs

`difflet run --cfg-parallel` runs the two classifier-free guidance branches of each step on
two GPUs, one branch per GPU, and all-gathers the outputs; `difflet run` relaunches itself
under `torchrun`. From Python, start two processes with `torchrun --nproc_per_node=2` and pass
`DiffletParallelConfig(tp_degree=1, cfg_parallel_enabled=True)`. `difflet serve` refuses
`--cfg-parallel`. A request with guidance scale 1 has no pair to split: each GPU runs it
whole, so it is not faster.

The output is close to one GPU's, not bit-identical. Both profiles hand the transformer the
guidance pair as one batch of 2, which one GPU runs as a single call, while each GPU under
CFG-parallel runs its branch at batch 1. BF16 matrix multiplies round differently at the two
batch sizes, by a few ulps in one transformer call, and over 40 guided steps that grows to
24.9 to 44.6 dB PSNR between the two videos. The split itself is exact: one GPU running the
pair as two batch-1 calls gives output bit-identical to CFG-parallel.

Checked with `difflet run --requests` on two RTX PRO 6000 96 GB, torch 2.11.0 (CUDA 12.8),
Diffusers 0.38.0, the default profile in eager mode and checkpoint revision
`64f65d09e0b76c96202b5bc09997673184cf9b5d`: four 512x768/121-frame requests, 40 steps,
guidance 4, seeds 0-3, one with a negative prompt. Every video tensor under `--cfg-parallel`
is bit-identical to one GPU's with the pair run as two batch-1 calls. The median generation
time of the three requests after the first falls from 69.6 s on one GPU to 35.6 s on two
(1.96x), prompt encoding and decoding included. Not run on a GPU: the opt-in official
profile, `--torch-compile` with `--cfg-parallel`, and the audio stream, which the CLI does
not write.

## Tensor parallelism

`difflet run --tp-degree 2` (or 4, 8) splits the transformer across GPUs; `difflet run` relaunches
itself under `torchrun` with one process per GPU. Each GPU holds its share of every block's
attention heads and feed-forward columns, in both the video and the audio stream, and reads only
that share of the checkpoint. The queries and keys are normalized over all heads through one small
FP32 all-reduce; the input, output, timestep and modulation layers stay whole on every GPU. With
`--cfg-parallel` as well, each guidance branch runs on its own TP group (`--tp-degree 2
--cfg-parallel` on four GPUs). From Python, start `cfg × tp` processes with `torchrun` and pass
`DiffletParallelConfig(tp_degree=2)`. `difflet serve`, `--sp`, `--cp-degree` and the
`ltx_official_bf16` profile at `tp_degree` > 1 are refused.

As for LTX-2 on Trainium, the gate is one transformer forward. On the transformer's real inputs
from a one-GPU run (two seeds, the 1st and the 21st of 40 steps, guidance's pair), the error
against an FP32 reference is 1.004-1.016× one GPU's BF16 error for the video and 0.997-1.016× for
the audio at TP2 and TP4. With `--cfg-parallel`, each GPU runs its branch at batch 1 and the audio's
is 1.07-1.08×. One GPU is bit-identical to stock Diffusers.

Over 40 guided steps the videos drift further apart, as any change of BF16 rounding does with this
model. PSNR to one GPU's video, computed as in the CFG-parallel section:

| 512x768x121, PSNR to one GPU (dB) | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| Guidance pair at batch 1 (CFG-parallel) | 24.85 | 36.18 | 44.58 | 32.41 |
| One GPU, BF16 reduced-precision GEMM reductions toggled | 25.43 | 34.61 | 36.69 | 34.68 |
| `--tp-degree 2` | 22.50 | 34.32 | 44.94 | 31.05 |
| `--tp-degree 4` | 22.65 | 35.26 | 45.29 | 28.12 |
| `--tp-degree 2 --cfg-parallel` | 23.15 | 35.69 | 43.97 | 31.27 |

TP lands up to 4.3 dB under the first row on some seeds and above it on others. Each row-parallel
layer rounds two BF16 partial sums and then their sum, where one GPU rounds once, so a TP forward
differs from one GPU's by about 1.3× what toggling the reduction setting does. Summing the partials
in FP32 brings that to 1.0× but makes a request 37% slower, and one seed still lands 2.5 dB under
the first row, so the sums stay BF16, as on Trainium.

| 512x768x121, 40 steps | GPUs | Request | vs one GPU | Memory per card |
|---|---|---|---|---|
| One GPU | 1 | 69.3 s | 1.00× | 73.9 GiB |
| `--tp-degree 2` | 2 | 71.6 s | 0.97× | 56.6 GiB |
| `--tp-degree 4` | 4 | 69.1 s | 1.00× | 48.0 GiB |
| `--cfg-parallel` | 2 | 35.8 s | 1.94× | 73.9 GiB |
| `--tp-degree 2 --cfg-parallel` | 4 | 36.1 s | 1.92× | 56.6 GiB |

At this shape TP saves memory, not time. One forward of the guidance pair all-reduces 19.5 GB over
PCIe, which costs what splitting the matrix multiplies saves: a forward takes 1.70 s on one GPU,
1.76 s at TP2 and 1.70 s at TP4. The transformer's weights take 17.9 GiB per GPU at TP2 and 9.3 GiB
at TP4 instead of 35.2 GiB; the rest of each card is the text encoder and decoders every GPU
keeps.

Checked with `difflet run --requests` on four RTX PRO 6000 96 GB over PCIe, torch 2.11.0 (CUDA
12.8), Diffusers 0.38.0, the default profile in eager mode and checkpoint revision
`64f65d09e0b76c96202b5bc09997673184cf9b5d`: the CFG-parallel section's four requests (40 steps,
guidance 4, seeds 0-3, one with a negative prompt); request times are the median of the four after
a short warm-up request. With `--torch-compile`, TP2 takes 62.5 s against 61.0 s on one compiled
GPU. Not run on a GPU: `--tp-degree 8`, and the audio stream end to end (the CLI does not write
it; the forward check covers both streams).

## Fixed-cadence TeaCache

`difflet run --teacache-cadence N` (and the Python API's `teacache_cadence=N`) skips the
transformer on a fixed schedule, in both generation profiles. Inside `[5, steps - 5)` every N-th
step reuses the last full step's output plus its last change, for the video and the audio stream
alike; at the default 40 steps with cadence 2 that is 25 full steps and 15 skipped. Each step's
guidance pair is extrapolated before the loop combines it. Without guidance rescale, STG or
modality guidance, which this application does not set, the combine is linear, so that equals
extrapolating the guided velocity as LTX-2's Trainium loop does. The schedule depends on the step
index alone: under `--cfg-parallel` and `--tp-degree` every GPU skips the same steps.
`--teacache-speedup`, `--teacache-calibration` and `--teacache-online-delta` are refused, as are
`--dp` with TeaCache and `difflet serve --teacache-cadence` on GPUs.

Each pair ran one after the other on one RTX PRO 6000 96 GB, with the same prompt, seed and
settings, `--teacache-cadence 2` against no cache. Distances are taken on frames in [0, 1] (this
guide's other tables use [-1, 1], which reads 6.02 dB lower) and on the audio waveform.

| No cache → cadence 2 | Full / skipped | Transformer time | Per call | Peak memory | Video PSNR / mean abs per px | Audio SNR / cosine |
|---|---|---|---|---|---|---|
| 512x768x121, 40 steps, guidance 4, seeds 0-3 | 25 / 15 | 68.2-68.4 → 42.7-42.8 s, 0.625× (0.625× expected) | 1.000× | 69.5-69.8 GiB, +0.01 | 18.03-28.79 dB / 0.023-0.076 | 8.5-11.3 dB / 0.927-0.962 |
| the same, `--torch-compile`, seed 0 | 25 / 15 | 59.7 → 37.3 s, 0.624× | 0.999× | 69.5 GiB, +0.01 | 28.79 dB / 0.023 | 9.6 dB / 0.943 |
| the same, `ltx_official_bf16` profile, seed 0 | 25 / 15 | 60.2 → 37.6 s, 0.624× | 0.999× | 68.4 GiB, +0.01 | 26.10 dB / 0.027 | 10.4 dB / 0.953 |
| 480x704x49, 20 steps, guidance 1, seed 42 | 15 / 5 | 6.30 → 4.72 s, 0.750× (0.750×) | 1.000× | 65.5 GiB both | 38.16 dB / 0.0067 | 13.2 dB / 0.976 |

The transformer ran on exactly the scheduled steps in every request (6, 8, ..., 34 skipped at 40
steps; 6-14 even at 20), and `[teacache] stats` printed the counts. Its time shrinks with the
steps that run, a call costs what it did without the cache, and the cache adds 0.01 GiB. A
512x768x121 request takes 43.3-43.4 s instead of 68.9-69.1 s. Compiled seed 0 gives the same
distances as eager seed 0, to every digit.

The last row repeats the size, steps, guidance and seed of the TPU A/B, where cadence 2 skipped
the same five steps for the same 0.75× at 37.9 dB and 0.0088 per px. At the default 40 steps and
guidance 4 the skipped steps move the result much further. Per seed the videos land 28.79, 18.03,
24.12 and 26.15 dB from the no-cache video: 22.8, 12.0, 18.1 and 20.1 dB on this guide's scale,
under the 25.4-36.7 dB that toggling the BF16 reduction setting gives in the tensor-parallelism
section's requests. Use the cadence where that change is acceptable; no Trainium or TPU
measurement exists at this setting.

Checked with torch 2.11.0 (CUDA 12.8), Diffusers 0.38.0 and checkpoint revision
`64f65d09e0b76c96202b5bc09997673184cf9b5d`, prompt "a cat walking across a sunlit garden" for the
512x768x121 rows. `difflet run --teacache-cadence 2` at the default shape printed 25 full / 15
skipped and wrote its MP4; the refused flags exit before loading the model. Not run on GPUs:
`--cfg-parallel` and `--tp-degree` with the cache, which a two- and four-process CPU test covers
(every process skips the same steps and ends on equal latents).

## Audiovisual correctness and fair performance

Pre-submission validation used one B200 180GB and checkpoint revision
`64f65d09e0b76c96202b5bc09997673184cf9b5d`. Native vLLM-Omni was pinned to
`74b022ec52668b7914bd3da742649f7d44975b99`. Both runtimes used Python 3.12.13,
PyTorch 2.13.0+cu130 and Triton 3.7.1. Difflet used Diffusers 0.38.0 /
Transformers 5.20.1; native used Diffusers 0.40.0 / Transformers 5.19.0 / vLLM 0.32.0.
These are pinned supported engine environments, not identical dependency stacks.

All four configurations passed full decoded video/audio, both latent streams,
ten effective inputs, warm/fresh-process repeats and observer-control gates on
both workloads. Reduced quality used seeds 0/1/2; larger quality used seed 0, with
two fresh processes per configuration/workload. Gates retain finite-output and
cosine>=0.99 checks, video PSNR>=25dB (or exact equality), other-field NRMSE<=0.1,
and per-field NRMSE<=max(1e-6,1.2*measured reference-repeat NRMSE). Absolute gates
also apply to reference repeats; an unstable reference cannot relax the bound.

Both compiled configurations separately demonstrated generated Triton CUDA
execution and 48 regional block wrappers, tied to the actual runtime/device/input
identity. Corrected native additionally demonstrated its original ATen RMS CUDA
inside compiled graphs. Wrapper counts or eager fallback alone were not admitted.

**Native compiled below uses a corrected private policy**, preserving BF16 casts
and original native RMS normalization. Unmodified upstream default-Inductor
compilation failed audiovisual correctness and is excluded from this table.
This PR neither modifies upstream Omni nor presents that default as qualified.

Both workloads use 40 steps, CFG 4,24 fps, BF16, the prompt above and timing seed 0.
The reduced shape is 320x512/17frames; larger is 512x768/121frames. Each cell has
three fresh launches with private compiler caches, one cold request, one untimed
warmup and five timed warm requests. All 24 launches/120 warm requests are retained.

| Workload | Configuration | Warm median | Load+first median | Compiler interval union |
|---|---|---:|---:|---:|
| Reduced | Difflet eager |4.885s|48.433s|0s|
| Reduced | Difflet compiled |3.225s|69.755s|20.214s|
| Reduced | Native eager |6.885s|78.987s|0s|
| Reduced | Native compiled, corrected private |3.649s|96.984s|21.441s|
| Larger | Difflet eager |20.795s|64.933s|0s|
| Larger | Difflet compiled |15.026s|81.559s|20.249s|
| Larger | Native eager |20.445s|92.183s|0s|
| Larger | Native compiled, corrected private |15.204s|107.632s|21.413s|

Warm clocks cover real prompt encoding through full unencoded CPU audio/video
output delivery, synchronized before/after. Native public-API dispatch/transport
and output adaptation remain timed. Load includes CUDA context/device inspection,
engine loading and policy installation. Interpreter imports, checkpoint download,
media encoding, evidence serialization/transfer and out-of-request validation are
excluded. Compiler cost is the actual worker's CompilationMetrics interval union,
not cold-minus-warm; incomplete backend totals are unavailable. No warm recompiles
were observed. GPU profilers and output observers were absent from timed requests.

All cells pass pooled population CV<=10% and max/min launch-median spread<=10%;
worst values are 3.57% and 9.14%. Paired Difflet/native warm time ratios across the
three launch rounds are 0.692-0.739 eager / 0.879-0.884 compiled on reduced, and
1.014-1.019 eager /0.977-0.999 compiled on larger (Difflet seconds divided by
native seconds throughout). Only three paired rounds
provide weak uncertainty/tail resolution; shared references are correlated.
Rotating four configurations over three rounds leaves residual order imbalance,
and OS checkpoint page-cache state is uncontrolled. No significance claim is made.

One separate observed memory launch per cell measured loading allocator peaks
of 63.137GiB. Sampled whole-lifetime device maxima (eager/compiled) were
Difflet 70.053/70.053GiB versus native 70.084/70.086GiB reduced, and
Difflet 74.098/73.174GiB versus native 73.752/76.455GiB larger. Configured 50ms
sampling delivered median 114-119ms intervals, with gaps up to 1.784s. Sampled
maxima are lower bounds; allocator counters exclude nonallocator/earlier-context
memory. One memory pass per cell gives no variance estimate; memory-observed
durations are excluded from qualified latency.

Difflet is faster on reduced; larger modes are close. Existing profiles did not
establish a causal optimization for the reduced turnaround gap, so no speculative
optimization or faster-but-failing candidate is included. The measurements
precede this scope-only submission extraction; model arithmetic/compiler policy
are preserved, but no post-extraction GPU run or other-model hardware regression
is claimed. Current CPU checks cover the extraction and public entry behavior.
