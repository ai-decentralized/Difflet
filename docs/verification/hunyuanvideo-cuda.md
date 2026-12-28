# Original HunyuanVideo on CUDA

BF16 support for the original `hunyuanvideo-community/HunyuanVideo` Diffusers checkpoint
on one GPU or, with tensor or context parallelism, across several, using Difflet's transformer
and the shared GPU application, Python API, CLI and resident HTTP server.

## Usage

```bash
DIFFLET_BACKEND=cuda difflet run \
  --model-id hunyuanvideo-community/HunyuanVideo \
  --height 320 --width 512 --num-frames 61 \
  --steps 50 --guidance-scale 6 --seed 0 \
  --prompt "a cat walking across a sunlit garden" --output video.mp4

DIFFLET_BACKEND=cuda difflet serve \
  --model-id hunyuanvideo-community/HunyuanVideo \
  --height 320 --width 512 --num-frames 61
```

Add `--tp-degree 2` to shard the transformer across two GPUs under `torchrun`, and `--sp` for
sequence parallelism inside the tensor-parallel group; `difflet run` only (4 and 8 also divide the
24 heads, but only 2 is measured):

```bash
DIFFLET_BACKEND=cuda difflet run \
  --model-id hunyuanvideo-community/HunyuanVideo --tp-degree 2 --sp \
  --seed 0 --prompt "a cat walking across a sunlit garden" --output video.mp4
```

Add `--torch-compile` for opt-in regional compilation of the 60 dual-stream and
single-stream blocks; the token refiner remains eager. In the Python factory, set
`application_kwargs={"torch_compile": True}` for the same option.
`pipe(prompt=..., num_inference_steps=50, guidance_scale=6, seed=0)` returns CPU FP32
video in `(B,C,F,H,W)` layout, scaled to `[-1,1]`.

Add `--teacache-cadence 2` (Python: `application_kwargs={"teacache_cadence": 2}`) to skip the
transformer on a fixed schedule: inside `[5, steps − 5)` every second step reuses the last full
step's output plus its last change, 20 of the default 50 steps, for 0.60× transformer time. How
far that moves the video depends on the sample; see the
[GPU backend results](gpu-backend-results.md#fixed-cadence-teacache-for-hunyuanvideo-original).

Each loaded application has one shape and generates one prompt at a time. Height and
width must be positive multiples of 16; frames must be positive and `4n+1`. Defaults
are 320×512×61, 50 steps, guidance 6 and 24 fps. Llama retains up to 256 tokens after
the reference template crop; longer prompts are refused. CLIP uses the reference
77-token truncation. The CLI and server share one MP4 encoder.

HunyuanVideo 1.5, image-to-video, negative prompts, CFG-parallel, adaptive TeaCache, host VAE,
TAEF1 and shape buckets are unsupported. `difflet serve` keeps one GPU per replica and refuses
`--tp-degree` above 1, `--sp`, `--cp-degree` and `--teacache-cadence`. The resident video
service uses one worker, and smaller GPUs have not been qualified. `difflet run --dp 2 --requests` ran four requests on two
H200 141 GB, each output identical to the same request on one card, with generation 1.98× faster
than on one card.

## Numerical implementation

Strict checkpoint loading restores the reference's concatenated single-stream projection
and biased linear rounding at TP=1. At `--tp-degree` above 1 each GPU loads its shards of the
same checkpoint, the AdaLN modulation linears included; the split single-stream projections and
the row-parallel linears then sum their partial outputs across the GPUs, so those two TP=1
layers are not used. Compact joint attention preserves padded text masks.
The adapter preserves the reference driver's BF16-rounded latents and timesteps; upcasting
a received timestep does not recover lost precision. Regional compilation retains native
linear and normalization operations at compiler boundaries to preserve reference rounding.
Other block operations compile through Inductor. Shared Trainium defaults remain unchanged.

## Tensor and sequence parallelism

`--tp-degree 2` and `--tp-degree 2 --sp` were gated on two RTX PRO 6000 Blackwell Server Edition
cards (PCIe through the host bridge, no NVLink) at 320×512×61, 50 steps, seeds 0–7, through
`difflet run --requests`, against stock diffusers with the gate used for FLUX.1-dev's TP: per seed,
relative to diffusers against itself with its bf16 gemm reductions flipped. Both pass (mean PSNR
39.30 dB and 38.25 dB against the floor's 37.91 dB), and one forward of the DiT measures 0.99–1.01×
diffusers' bf16 error against an fp32 reference (bar 1.15×). A request takes 44.0 s on two cards
against 69.2 s on one (1.57×; compiled 41.5 s against 64.2 s), and each card holds 43 GiB instead
of 55 GiB. Compiled output was bit-identical to eager at one GPU, TP2 and TP2 with SP (seeds 0–2).
Per-seed numbers, the block-level comparison and the communication cost are in the
[GPU backend results](gpu-backend-results.md#tensor-parallelism-hunyuanvideo-original).

## Context parallel on two GPUs

`difflet run --cp-degree 2 --cp-mode ulysses` (or `gather_kv`, or `ring`) runs one request on two
GPUs; `difflet run` relaunches itself under `torchrun`. From Python, start two processes with
`torchrun --nproc_per_node=2` and pass
`DiffletParallelConfig(tp_degree=1, cp_degree=2, cp_mode="ulysses")`. `difflet serve` refuses
`--cp-degree`, and `--tp-degree` together with it is refused. Each GPU holds the whole model and
runs the text encoders, the token refiner and the VAE decode itself.

- **Split.** Each GPU carries one contiguous half of the video tokens, with their rotary rows,
  through the 20 dual-stream and 40 single-stream blocks; the text stream and its padded-text key
  mask stay whole on both. The video token count (frames × height/16 × width/16 after the VAE)
  must divide by the CP degree: 320×512×61 has 10,240 tokens. Ulysses also needs the 24 attention
  heads to divide by it.
- **Attention.** Ulysses exchanges the video queries, keys and values for a head shard
  (`joint_ulysses_attention`), and each GPU attends the whole `[video | text]` sequence on its
  heads, masking the padded text keys by their count; the text needs no exchange, only the same
  heads. Gather-KV all-gathers the video keys and values and attends each GPU's own queries with
  the same mask. Both use the same attention kernel as one GPU. Ring keeps each GPU's queries,
  attends them to its own video keys and values while handing them to the other GPU, then to the
  other GPU's, with the text's as one more partial whose padded keys are masked by their count,
  and merges the partials in FP32 by their log-sum-exp (`joint_ring_attention`). Its video
  partials come from SDPA's flash kernel and leave it in BF16, where one GPU's masked attention
  runs the memory-efficient kernel, so ring is not bit-identical to one GPU.
- **Output.** The blocks' output is all-gathered before the output norm and projection, which
  run on every token as on one GPU.
- **GEMM reductions.** The CP forward keeps the process's
  `allow_bf16_reduced_precision_reduction` setting, as one GPU does: turning it off, as Wan's CP
  forward does, changes the text stream's GEMMs, which each GPU computes whole.

Checked with `difflet run --requests` on two RTX PRO 6000 Blackwell Server Edition 96 GB on
PCIe (no NVLink), torch 2.11.0 (CUDA 12.8), Diffusers 0.38.0, in eager mode, checkpoint revision
`e8c2aaa66fe3742a32c11a6766aecbf07c56e773`: five 320×512×61 requests, 50 steps, guidance 6,
seeds 0–3 with the prompt above and one with a longer prompt, after a warm-up request.

- **Accuracy.** Every video tensor is bit-identical to one GPU's, five of five in both modes. One
  transformer forward on fixed inputs (texts keeping 17, 64 and 256 of their 256 tokens) also
  equals one GPU's at the output and at every block, video and text streams, in both modes. With
  FP32 GEMM reductions the forward differs from one GPU's from the first block on.
- **Speed.** The median generation time falls from 69.3 s on one GPU to 41.2 s with Ulysses
  (1.68×) and 42.4 s with gather-KV (1.63×), prompt encoding and decoding included; one transformer
  forward from 1352 ms to 791 ms and 815 ms. Each card holds about 55 GiB, as one GPU does: the
  whole model and the encoders stay on both.
- **Shorter shapes.** At 320×512×5 (1,280 video tokens, 640 per GPU) CP is not bit-identical:
  the feed-forward down-projection of the first block (12,288 to 3,072) picks another cuBLAS kernel
  for 640 rows than for one GPU's 1,280, and a 4-step video comes out at 40.0 dB PSNR from one
  GPU's (over [-1, 1]), the same in both modes. FP32 GEMM reductions do not restore it.
- **`--torch-compile`.** Also bit-identical: one GPU's compiled output equals its eager output
  (the compiled blocks keep the linears and norms eager), and compiled Ulysses and gather-KV each
  equal one GPU compiled on two requests. The median falls from 64.3 s to 39.5 s with Ulysses
  (1.63×) and 40.8 s with gather-KV (1.57×).
- **Ring.** On the same two cards and requests (code at the ring change), ring misses the
  accuracy bar on two of the four seeds. The bar, as for Wan's ring: per seed, PSNR against one
  GPU's video at or above the lower of the documented bf16 noise floor (stock diffusers against
  itself with its bf16 GEMM reductions flipped: 36.96, 38.55, 37.94 and 43.82 dB on seeds 0–3)
  and one GPU's own distance from itself when its DiT attention runs SDPA's flash kernel on the
  valid keys instead of the memory-efficient one with the mask (30.43, 40.01, 43.70 and 40.45 dB);
  and one transformer forward no further from one GPU than one GPU with FP32 GEMM reductions. Ring
  scores 33.43, 35.01, 45.70 and 39.14 dB (over [0, 1]; 51.88 dB on the longer prompt, where the
  flash control scores 52.24 dB): seeds 0 and 2 pass, and seeds 1 and 3 are below the bar by 3.54
  and 1.31 dB. One forward differs from one GPU's by a relative L1 of 4.10 × 10⁻³, 4.14 × 10⁻³ and
  7.33 × 10⁻⁴ on the three fixed inputs, 1.5–11% over the FP32-reduction control (3.93 × 10⁻³,
  4.08 × 10⁻³ and 6.59 × 10⁻⁴) and close to the flash control (3.97 × 10⁻³, 4.02 × 10⁻³ and
  6.77 × 10⁻⁴), so the forward misses its bar too. Across the seeds ring spreads 33.4–45.7 dB from
  one GPU, as the kernel swap alone spreads 30.4–43.7 dB: a forward perturbed at that size moves a
  50-step video by about that much either way. The generation time falls from 69.3 s on one GPU to
  30.4 s with ring (2.28×; compiled 29.5 s, seed 0's video bit-identical to eager), faster than
  Ulysses (41.2 s) because its video partials run flash: one GPU attending the valid keys with flash
  takes 46.5 s.
  Each card holds 54.7 GiB with ring, about one GPU's 55 GiB.

## Verified scope

Qualification on 2026-10-30 used an RTX PRO 6000 Blackwell 96 GB, checkpoint revision
`e8c2aaa66fe3742a32c11a6766aecbf07c56e773`, 320×512×61, 50 steps, guidance 6, seeds 0–2
and prompt `a cat walking across a sunlit garden`, with dense BF16 and no quantization,
cache acceleration, offload or tiling.

Nine stock BF16 eager/compiled and contract-FP32 captures established per-seed limits
before candidate execution. The FP32 control used BF16-rounded weights and the unchanged
BF16 driver. Maximum error, MAE, relative L1/L2 and RMSE passed for final video and all
50 latent states in all 12 cases: three each for Difflet eager/compiled, unmodified Omni
eager and the supplementary modified compiled control. Independent rescoring reproduced
the calibration and outcomes. All 24 timed outputs exactly matched their own accepted
quality captures. Limits were unchanged after candidate results.

On the supported runtime (torch 2.11.0+cu128, cuDNN 9.19, Diffusers 0.38.0,
Transformers 5.20.1), actual public Python, CLI and HTTP routes passed in both modes:
pre-encoding float identity, decoded CLI/HTTP frame identity, repeated A/B/A requests in
one resident application, stable graphs, 512×320 output with 61 frames at 24 fps, and
valid long-prompt/invalid-request checks. Traces distinguished eager from compiled execution.
These identity checks do not transfer numerical calibration between runtimes.

## Review scope revision

The measurements above describe the previously qualified implementation. Review changes
move compact attention, checkpoint conversion and compiler options into the HunyuanVideo
CUDA package, restore shared validation/default behavior, and retain the existing CLI
video writer with model-specific FPS. CLI and HTTP now retain their existing distinct
encoding paths.

The revised source was checked again on one RTX PRO 6000 Blackwell Server Edition 96 GB with
torch 2.11.0+cu128 and Diffusers 0.38.0, at 320×512×61, 50 steps, guidance 6 and seeds 0–2,
with `tests/numerical/gpu_hunyuan_video_parity.py --mode both`:

- Eager and `--torch-compile` output are bit-identical to stock Diffusers' eager output on
  all three seeds, and the compiled run executed compiled graphs. Diffusers' own compiled
  output is 29.5–46.0 dB PSNR from its eager output.
- Warm requests take 69.2 s eager and 64.2 s compiled, against 71.6 s and 62.6 s for
  Diffusers. Peak allocated memory is 47.5 GiB in every mode.
- With `--torch-compile`, `difflet run` returns a tensor bit-identical to the Python API's,
  and the CLI's and server's MP4s decode to the frames that output gives through each
  writer. Dynamo traced compiled graphs in both processes.

Python callers must pass `parallel=DiffletParallelConfig(tp_degree=1)` explicitly.
HunyuanVideo geometry is validated by its CUDA configuration before loading weights.
The shared pipeline manifest prerequisite is reviewed separately.

## Controlled performance comparison

The comparison used Python 3.12.13, torch 2.13.0+cu130, CUDA 13.0, cuDNN 9.20,
Diffusers 0.40.0, Transformers 5.19.0 and vLLM 0.32.0. It deliberately overrides
Difflet's default dependencies. The unmodified vLLM-Omni Diffusers adapter was pinned at
`cbf35fb0ccf46c5d7ff740f74ebb6201e33c23a3`; its relevant files matched upstream
`5b234955e0b81765020eae3a76a312a390e6955d`.

Each mode used six matched pairs in Difflet/Omni/Omni/Difflet order, with three seeds per
cell, full warmups and separate traces. No new graphs appeared during timed requests.
Generation includes text encoding, DiT, VAE and conversion to CPU FP32 video. It excludes
loading, compilation, warmup, prepared-noise creation, HTTP/IPC/server overhead and writes.

| Comparator | Difflet median | Comparator median | Median paired ratio | Ratio 95% interval |
|---|---|---|---|---|
| Unmodified Omni adapter, eager | 65.626 s | 67.300 s | 0.975147 | [0.974129, 0.975709] |
| Modified compiled control (supplementary) | 61.440 s | 61.118 s | 1.005334 | [1.004813, 1.005985] |

Ratios are Difflet/comparator. Intervals use a paired bootstrap median, 2,000 draws and
seed 0. Both generation and
denoising met the predeclared 1.05 ratio limit. Eager generation was 2.485% lower latency;
compiled generation was 0.533% higher against the modified control. The latter compiles
exactly 60 denoiser blocks using `max-autotune-no-cudagraphs`, `dynamic=False` and
`fullgraph=False`, matching the stock control's scope and options.

Official Omni compile discovery produced CUDA execution with zero compiled DiT regions
for this pinned adapter route, so an official compiled baseline remains unavailable.
The modified control is supplementary. These results cover one GPU, prompt and shape;
they establish no default-installation, HTTP or official compiled speedup, broader
perceptual equivalence, or Trainium device qualification. Subsequent integration with main
was checked through source comparison and CPU replay, without a new GPU measurement.

## Verification tools

The weight-free attention probe checks dispatch and allocation at the requested geometry:

```bash
DIFFLET_BACKEND=cuda python tests/numerical/gpu_hunyuan_video_preflight.py \
  --height 320 --width 512 --num-frames 61 --mode both \
  --output-dir /tmp/hunyuan-preflight
```

The full-pipeline harness compares Difflet with stock Diffusers. Use a local snapshot whose
directory name matches the required checkpoint revision:

```bash
DIFFLET_BACKEND=cuda python tests/numerical/gpu_hunyuan_video_parity.py \
  --model-path /path/to/snapshots/CHECKPOINT_COMMIT \
  --checkpoint-revision CHECKPOINT_COMMIT \
  --height 320 --width 512 --num-frames 61 --steps 50 \
  --seeds 0,1,2 --mode both --output-dir /tmp/hunyuan-controls
```

Without independently established `--calibration-limits`, quality is `uncalibrated` and
the harness exits 2. Limits must contain separate `video` and `trajectory` objects for
`max_abs`, `mean_abs`, `relative_l1`, `relative_l2` or `rmse`; establish them from known-correct
controls before candidates. This stock-Diffusers harness does not reproduce the separate
Omni comparison. Keep generated reports, tensors, videos and traces outside the repository.
