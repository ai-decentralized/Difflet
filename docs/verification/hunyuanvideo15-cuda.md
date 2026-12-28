# HunyuanVideo 1.5 on CUDA

Single-GPU BF16 text-to-video for
`hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v`, through Difflet's GPU
application, Python API, CLI and resident HTTP server. It is separate from the Trainium
HunyuanVideo 1.5 path and from the original HunyuanVideo; support does not carry over
between them.

## Usage

Install the CUDA stack as in the [README](../../README.md#install), then:

```bash
DIFFLET_BACKEND=cuda difflet run \
  --model-id hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
  --height 480 --width 848 --num-frames 121 \
  --steps 50 --guidance-scale 6 --seed 0 \
  --prompt "a cat walking across a sunlit garden" --output video.mp4

DIFFLET_BACKEND=cuda difflet serve \
  --model-id hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
  --height 480 --width 848 --num-frames 121 --request-timeout 1800
```

A 121-frame request takes about seven minutes on an RTX PRO 6000, longer than the server's
default 300 s request timeout, hence `--request-timeout`.

Add `--torch-compile` to compile the 54 transformer blocks; the token refiner, text encoders
and VAE stay eager. In Python, pass `parallel=DiffletParallelConfig(tp_degree=1)` for one GPU:
without it the registry's Trainium layout (TP2 × CFG2) is used, which runs on four GPUs under
`torchrun` ([tensor parallelism](#tensor-and-sequence-parallelism)). Set
`application_kwargs={"torch_compile": True}` to compile.
`pipe(prompt=..., num_inference_steps=50, guidance_scale=6, seed=0)` returns CPU FP32 video in
`(B, C, F, H, W)` layout, scaled to `[-1, 1]`.

Each loaded application has one shape and generates one prompt at a time. Height and width
must be multiples of 16, and frames `4n+1`. Defaults are 480×848×121, 50 steps, guidance 6
and 24 fps. Classifier-free guidance runs its two branches one after the other on the same
GPU, or one branch per GPU with [`--cfg-parallel`](#cfg-parallel-on-two-gpus); the transformer
can also be split across GPUs with [`--tp-degree`](#tensor-and-sequence-parallelism). Negative
prompts work through `difflet run --negative-prompt`, `--requests` batches, `--dp` runs, the
Python API and the server. One request can also run on two GPUs with
[context parallelism](#context-parallel-on-two-gpus).

Image-to-video, the 720p checkpoints, host VAE, TAEF1 and shape buckets are not supported; of
TeaCache, only the [fixed cadence](#fixed-cadence-teacache) runs. `difflet run --dp 2 --requests`
ran four requests on two H200 141 GB, each output identical to the same request on one card, with
generation 1.99× faster than on one card.

## How it runs

- **Transformer.** Diffusers' HunyuanVideo 1.5 building blocks keep the checkpoint layout,
  normalization and cast boundaries; Difflet replaces the projections and attention. The
  checkpoint loads strictly.
- **Eager attention.** When the model loads eagerly in BF16 on a GPU with cuDNN attention and
  Triton, each block of a one-sample request projects Q, K and V with one GEMM per stream,
  trims the text context to its valid tokens, applies Q/K RMSNorm and RoPE in one fused Triton
  op (`difflet_hv15::fused_joint_qk_norm_rope`, written for Difflet) and attends with cuDNN
  SDPA. Otherwise the blocks use the prefix attention below.
- **Prefix attention.** Compiled blocks, and eager blocks that cannot take the path above,
  attend each sample's valid token prefix, so one static-shape graph serves every prompt
  length. In compiled blocks, Inductor's reductions are deterministic.
- **Conditioning.** Diffusers' driver encodes the prompts. Difflet recomputes the Qwen rotary
  frequencies on the GPU and turns cuDNN SDPA off while prompts are encoded, which matches
  vLLM-Omni's conditioning bit for bit.
- **Decoding.** Diffusers' native VAE tiles: 256 px with 25% overlap, which keeps a 121-frame
  decode on one GPU. Tiled and untiled decodes differ slightly; compare outputs with the same
  decoder settings.

## CFG-parallel on two GPUs

`difflet run --cfg-parallel` runs the two classifier-free guidance branches of each step on two
GPUs, one branch per GPU, and all-gathers the two predictions before the guidance step;
`difflet run` relaunches itself under `torchrun`. From Python, start two processes with
`torchrun --nproc_per_node=2` and pass
`DiffletParallelConfig(tp_degree=1, cfg_parallel_enabled=True)`. `difflet serve` refuses
`--cfg-parallel`. A request at guidance scale 1 has one branch: each GPU runs it whole, so it
is not faster.

One GPU already runs the two branches as two batch-1 transformer calls, and under
CFG-parallel each GPU runs its branch the same way, so the output is bit-identical to one
GPU's.

Checked with `difflet run --requests` on two RTX PRO 6000 Blackwell Server Edition 96 GB,
torch 2.11.0 (CUDA 12.8), Diffusers 0.38.0, in eager mode, checkpoint revision
`286be7ce72277246578a3e3cc2487e95ddae5bcf`: four 480×848×121 requests, 50 steps, guidance 6,
seeds 0–3, one with a negative prompt. Every video tensor under `--cfg-parallel` is
bit-identical to one GPU's. The median generation time of the three requests after the first
falls from 411.5 s on one GPU to 212.0 s on two (1.94×), prompt encoding and decoding
included. Not run on a GPU: `--torch-compile` with `--cfg-parallel`.

## Context parallel on two GPUs

`difflet run --cp-degree 2 --cp-mode ulysses` (or `gather_kv`, or `ring`) runs one request on two
GPUs; `difflet run` relaunches itself under `torchrun`. From Python, start two processes with
`torchrun --nproc_per_node=2` and pass
`DiffletParallelConfig(tp_degree=1, cp_degree=2, cp_mode="ulysses")`. `difflet serve` refuses
`--cp-degree`, and CP together with `--cfg-parallel` is refused. Each GPU holds the whole model
and runs the text encoders, the token refiner and the VAE decode itself.

- **Split.** Each GPU carries one contiguous half of the video tokens, with their rotary rows,
  through the 54 blocks; the text context stays whole on both. The video token count
  (frames × height/16 × width/16 after the VAE) must divide by the CP degree: 480×848×121 has
  49,290 tokens, so it runs on two GPUs but not on four. Ulysses also needs the 16 attention
  heads to divide by it.
- **Attention.** Ulysses exchanges the video queries, keys and values for a head shard with one
  all-to-all each way, in blocks of heads so the exchange overlaps attention, and each GPU
  attends the whole `[video | text]` sequence on its heads; the text needs no exchange, only the
  same heads. Gather-KV all-gathers the video keys and values and attends each GPU's own
  queries. Both use the same attention kernel as one GPU (cuDNN in eager blocks). Ring keeps each
  GPU's queries, attends them to its own video keys and values while handing them to the other
  GPU, then to the other GPU's, with the text's as one more partial, and merges the partials in
  FP32 by their log-sum-exp. Its partials come from SDPA's flash kernel and leave it in BF16, so
  ring is not bit-identical to one GPU.
- **Output.** The blocks' output is all-gathered before the output norm and projection, which
  run on every token as on one GPU.
- **GEMM reductions.** The CP forward keeps the process's
  `allow_bf16_reduced_precision_reduction` setting, as one GPU does. Wan's CP forward turns it
  off, but here that changes the token refiner's and the text stream's GEMMs, which each GPU
  computes whole: in a first run the context entering block 0 already differed from one GPU's.

Checked with `difflet run --requests` on two RTX PRO 6000 Blackwell Server Edition 96 GB on
PCIe (no NVLink), torch 2.11.0 (CUDA 12.8), Diffusers 0.38.0, in eager mode, checkpoint revision
`286be7ce72277246578a3e3cc2487e95ddae5bcf`: four 480×848×121 requests, 50 steps, guidance 6,
seeds 0–3, one with a negative prompt.

- **Accuracy.** Every video tensor is bit-identical to one GPU's: the four Ulysses requests and
  the first two with gather-KV. One transformer forward on fixed inputs, at 33 and 121 frames,
  also equals one GPU's at the output and at every block checked (0, 1, 27 and 53), video and
  text streams, in both modes.
- **Speed.** The median generation time of the three requests after the first falls from
  405.1 s on one GPU to 245.0 s with Ulysses (1.65×), prompt encoding and decoding included;
  gather-KV takes 245.6 s. The denoising steps alone go from 7.85 s to 4.66 s each (1.68×).
- **`--torch-compile`.** Runs, but is not bit-identical to one GPU compiled: each GPU's blocks
  are compiled for half of the video tokens, and Inductor picks its kernels per shape. One
  forward differs from one GPU's by rounding at block 0, and the difference grows through the
  54 blocks, as one GPU's eager and compiled outputs do. On a 480×848×33 request with 4 steps,
  compiled CP scores PSNR 19.4 dB against one GPU compiled, and one GPU's eager and compiled
  videos 17.7 dB against each other (over [-1, 1]).
- **Ring.** On the same two cards (code at the ring change), two requests (seeds 0 and 1, the
  second with the negative prompt): ring scores PSNR 17.46 and 26.72 dB against one GPU's video
  (over [0, 1]). One GPU scores 17.87 and 26.03 dB against itself when its transformer runs SDPA's
  memory-efficient kernel, and 15.78 and 27.25 dB when its blocks run flash instead of cuDNN: on
  each seed ring lies between the two kernel swaps, 0.41 dB under the first on seed 0. One
  transformer forward differs from one GPU's by a relative L1 of 2.48 × 10⁻² at 33 frames and
  2.88 × 10⁻² at 121, against 3.51 × 10⁻² and 3.03 × 10⁻² on the memory-efficient kernel and
  2.96 × 10⁻² and 2.54 × 10⁻² with FP32 GEMM reductions. The generation time falls from 409.3 s
  on one GPU to 229.8 s with ring (1.78×), against 245.9 s with Ulysses and 246.3 s with
  gather-KV on the same cards, whose videos were again bit-identical to one GPU's. Peak memory
  per card: 62.7 GiB on one GPU, 63.5 GiB with ring, 63.8 GiB with Ulysses. Ring with
  `--torch-compile` was not run on a GPU.

## Tensor and sequence parallelism

`difflet run --tp-degree 2` (or 4, 8) shards the transformer across GPUs, and `difflet run`
relaunches itself under `torchrun`. The 54 dual-stream blocks are split as on Trainium: each GPU
keeps its share of the attention heads and of the feed-forward and AdaLN modulation layers, and
loads only those shards of the checkpoint. The token refiner, the embedders, the text encoders and
the VAE stay whole on every GPU. `--sp` adds sequence parallelism inside the tensor-parallel group:
the video tokens are split across the GPUs between the blocks. Each latent frame's tokens must
divide by the degree, so 320×512 runs `--sp` at 2 or 4 and 480×848 at 2; other shapes are refused
before anything loads. `--tp-degree 2 --cfg-parallel` runs each guidance branch on its own two
GPUs, four in all. From Python, start `cfg × tp` processes with `torchrun` and pass the same
`DiffletParallelConfig`. `difflet serve` refuses `--tp-degree` above 1 and `--sp`, and
`--tp-degree` together with `--cp-degree` is refused.

```bash
DIFFLET_BACKEND=cuda difflet run \
  --model-id hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
  --tp-degree 2 --cfg-parallel \
  --seed 0 --prompt "a cat walking across a sunlit garden" --output video.mp4
```

Checked with `difflet run --requests` on four RTX PRO 6000 Blackwell Server Edition 96 GB (PCIe
through the host bridge, no NVLink), in eager mode, against one GPU of the same kind. Each card
rounds a split projection's partial sums to BF16 before they are added, so the output is not
bit-identical to one GPU's; the gate is relative to one GPU's own BF16 noise floor, one GPU with
torch's BF16 GEMM reduction setting flipped. Over eight seeds at 320×512×61, and two at
480×848×121, every layout passes it. On two GPUs `--sp` does not change the output, and adding
`--cfg-parallel` to `--tp-degree 2` does not either: both are bit-identical to `--tp-degree 2`
alone. A 480×848×121 video takes 286 s on
two GPUs and 149 s on four with `--cfg-parallel`, against 411 s on one (1.44× and 2.76×). At
320×512×61 tensor parallelism saves little time, since moving activations between the cards costs
about what splitting the compute saves. The transformer's weights take 7.9 GiB per card at
`--tp-degree 2` instead of 15.5 GiB. Per-seed numbers, the speed table and the memory are in the
[GPU backend results](gpu-backend-results.md#tensor-parallelism-hunyuanvideo-15).

## Fixed-cadence TeaCache

`difflet run --teacache-cadence N` (in Python, `application_kwargs={"teacache_cadence": N}`)
skips the transformer on a fixed schedule. Inside `[5, steps - 5)` every N-th step reuses the last full
step's prediction plus its last change instead of running the transformer; at the default 50
steps with cadence 2 that is 30 full steps and 20 skipped, the same schedule as on Trainium.
Diffusers' guider calls the transformer once per guidance branch, and each branch keeps its own
cache. The checkpoint's guider applies guidance on every step with a fixed scale and no rescale,
so the combine is linear: extrapolating each branch equals extrapolating the guided prediction,
which is what HunyuanVideo 1.5's Trainium loop caches. The schedule depends on the step index
alone, so under `--cfg-parallel`, `--tp-degree` (with or without `--sp`) and `--cp-degree` every
GPU skips the same steps, and CFG-parallel's exchange of the two predictions still runs on every
step. `--teacache-speedup`, `--teacache-calibration` and `--teacache-online-delta` are refused,
as are `--dp` with TeaCache and `difflet serve --teacache-cadence` on GPUs.

```bash
DIFFLET_BACKEND=cuda difflet run \
  --model-id hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v \
  --tp-degree 2 --cfg-parallel --teacache-cadence 2 \
  --seed 0 --prompt "a cat walking across a sunlit garden" --output video.mp4
```

Checked on four RTX PRO 6000 Blackwell Server Edition 96 GB with `--tp-degree 2 --cfg-parallel`,
the layout Trainium recommends for this model, at 320×512×61, 50 steps and guidance 6, each
request with and without `--teacache-cadence 2`. Every GPU skipped steps 6–44 (even) in every
request. The denoise loop took 0.600–0.605× as long (0.601× with `--torch-compile`), a full
step cost the same, and peak allocated memory stayed at 30.76 GiB per card.

Seed 42 used the prompt of Trainium's TeaCache run, "a cinematic shot of a red fox running
through a snowy forest". The CUDA generator draws different initial noise from Trainium's CPU
generator for the same seed, so the comparison with Trainium starts from Trainium native's own
noise. From there the cached latents land at cosine 0.935 from the no-cache ones, between the
0.932 (native) and 0.939 (AOT) of Trainium's [cadence 2](hv15-aot-evidence.md#support-matrix);
seeds 0 and 1 land at 0.981 and 0.983. Trainium's form of the cache (one cache on the guided
prediction) run on the same GPUs gives 0.941, 0.984 and 0.983. The two forms are the same linear
math rounded to BF16 at different points; their results differ from each other by cosine
0.983–0.993, and compiling the transformer alone moves seed 42 by 0.991. On the CUDA generator's
own noise the three seeds land at 0.894, 0.961 and 0.974 (0.886 compiled): as on Trainium, the
distance depends on the sample. The middle frame keeps the same fox, pose, scene and framing,
with softer detail on the legs.

`difflet run` under `torchrun` with `--tp-degree 2 --cfg-parallel --teacache-cadence 2` wrote
its MP4 and printed 30 full and 20 skipped steps on every GPU; the refused flags exit before the
model loads. Not run on GPUs: the cache with `--cfg-parallel` alone, `--tp-degree` without
`--cfg-parallel`, and `--cp-degree`, which two- and four-process CPU tests cover (every process
skips the same steps and ends on equal latents). Per-run numbers are in the
[GPU backend results](gpu-backend-results.md#fixed-cadence-teacache-for-hunyuanvideo-15).

## Matched comparison with vLLM-Omni

### Setup

- **Code:** the HunyuanVideo 1.5 source as committed with this guide.
- **Reference:** vLLM-Omni `08177216` (vLLM 0.32.0), unmodified.
- **Runtime, shared by both:** Python 3.12, Torch 2.13.0+cu130, Triton 3.7.1,
  Diffusers 0.40.0 and Transformers 5.19.0.
- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB).
- **Procedure:** every engine and mode ran in a fresh process. The whole set ran twice, the
  second time in reverse order.

The two requests:

- **G**, vLLM-Omni's own test settings: 832×480, 33 frames, 50 steps, guidance 6, flow shift 5,
  seed 42, prompt "A cat walks on the grass, realistic style."
- **P**, the request in [Usage](#usage): 848×480, 121 frames, 50 steps, guidance 6, seed 0.

Both engines start from bit-identical initial latents. The decoders differ: Difflet decodes
BF16 latents with a BF16 VAE in native tiles; vLLM-Omni decodes FP32 latents with an FP32 VAE,
untiled for G (its default; the decode peaks at 92.9 GiB of the card's 96 GB) and with its VAE
tiling on for P.

### Output agreement

Videos were written with Diffusers `export_to_video` at 24 fps and scored with ffmpeg SSIM and
PSNR through vLLM-Omni's own accuracy-test helper.

The acceptance bar is relative. On G, for each mode, Difflet against vLLM-Omni must score at
least what vLLM-Omni's own eager and compiled outputs score against each other. P is reported
but does not gate. vLLM-Omni's own accuracy test uses a fixed bar of SSIM ≥ 0.94 and PSNR ≥
28 dB: Difflet's eager G meets it, and compiled G (0.9181) does not.

| Request | Mode | Difflet vs vLLM-Omni (SSIM / PSNR) | vLLM-Omni eager vs compiled | Gate |
|---|---|---|---|---|
| G | eager | 0.9711 / 39.95 dB | 0.8412 / 27.51 dB | pass |
| G | compiled | 0.9181 / 31.65 dB | 0.8412 / 27.51 dB | pass |
| P | eager | 0.9555 / 35.46 dB | 0.4999 / 18.04 dB | reported |
| P | compiled | 0.6465 / 21.16 dB | 0.4999 / 18.04 dB | reported |

**Eager.** The denoiser is bit-identical to vLLM-Omni's: for the first step, in both guidance
branches, all 54 blocks and the final output match exactly. The remaining difference comes from
the VAE decode. Decoding vLLM-Omni's latents with Difflet's decoder reproduces Difflet's video
exactly, and rounding vLLM-Omni's FP32 latents to BF16 before its own decoder already scores
SSIM 0.9747 / 40.59 dB against its own video.

**Compiled.** The two engines compile differently, so their compiled trajectories differ from
block 0: vLLM-Omni compiles regions with dynamic shapes, Difflet compiles each block with static
shapes and deterministic reductions. Each engine's eager and compiled outputs differ from each
other by a similar amount: Difflet 0.8615 / 28.35 dB, vLLM-Omni 0.8412 / 27.51 dB on G.

An earlier run of the same code, on the same card model, gave
byte-identical Difflet videos in both modes and for both requests. Only vLLM-Omni's compiled
videos changed, which moved its eager-vs-compiled G score to 0.8343 / 27.46 dB and Difflet's
compiled G score against it to 0.9041 / 30.20 dB: the bar passed there too.

**Repeatability.** Each engine and mode reproduced its first-pass denoiser digests exactly in
the second pass, in both guidance branches, and gave the same video scores.

**Fused op.** Difflet's fused Q/K op was compared directly with vLLM-Omni's fused op on the GPU,
at the G and P sequence lengths, with 13 and 6 context tokens and three seeds each: Q, K and V
were bit-identical in 12 of 12 cases.

### Latency, start-up and memory

Warm latency is CUDA-synchronized from prompt to decoded frames: the median of three G
requests, and one P request after a warm-up. The speed bar is Difflet / vLLM-Omni ≤ 1.10.

| Mode | Request | Difflet (s), pass 1 / 2 | vLLM-Omni (s), pass 1 / 2 | Ratio, pass 1 / 2 |
|---|---|---|---|---|
| eager | G | 58.83 / 58.85 | 58.81 / 58.85 | 1.000 / 1.000 |
| eager | P | 412.2 / 412.4 | 418.5 / 418.8 | 0.985 / 0.985 |
| compiled | G | 58.58 / 58.65 | 54.11 / 54.14 | 1.083 / 1.083 |
| compiled | P | 408.1 / 407.8 | 398.4 / 397.5 | 1.024 / 1.026 |

Start-up and memory are recorded but do not gate:

- **Load time** (process start to loaded model): Difflet 15–18 s eager and 17–26 s compiled,
  vLLM-Omni 25–28 s.
- **Compilation** (time inside TorchDynamo, pass 1 with empty compile caches / pass 2): Difflet
  5.4 / 0.8 s, while loading; vLLM-Omni 9.4 / 3.3 s, during its first request.
- **Peak device memory**, over the G and P requests:

| Peak memory | Difflet | vLLM-Omni |
|---|---|---|
| Device (NVML) | 62.9 GiB | 92.9 GiB |
| Torch allocated | 45.3 GiB | 72.5 GiB |

### The pinned CUDA environment

vLLM 0.32.0 needs Torch 2.13, so the comparison above uses that runtime. On the same card,
Difflet was also run in the pinned environment of `requirements-cuda.lock` (the README's Torch
2.11/cu128 stack): Python 3.12, Torch 2.11.0+cu128, Triton 3.6.0, Diffusers 0.38.0 and
Transformers 5.20.1.

- `tests/unit/backends/test_cuda_hunyuan15_joint_attention.py` passed on the GPU, 20 of 20,
  including the fused kernel against its reference.
- In eager mode, `difflet run` wrote a 33-frame G video at 24 fps (59.4 s to generate), and
  `difflet serve` returned a G video over HTTP (startup 26 s, inference 59.4 s).
- Warm latency was within 3% of the Torch 2.13 runs: eager G 59.13 s and P 413.6 s, compiled G
  60.24 s and P 420.3 s.
- Initial latents were identical to the Torch 2.13 run, but the Qwen prompt encoder's output
  differs between the two stacks, so the videos differ: eager G scores 0.6880 / 22.32 dB and
  compiled G 0.8140 / 27.00 dB against Difflet's Torch 2.13 videos.

These results cover this checkpoint, these two requests and this card. They do not establish
broader model support.
