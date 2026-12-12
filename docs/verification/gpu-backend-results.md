# GPU backend (CUDA): verification results

What was run on GPUs for Qwen-Image, FLUX.1-dev, Wan 2.2 T2V-A14B and Wan 2.1 T2V-14B on the
CUDA backend, what works with a documented limit, what is refused by design, and what was never
run. Hardware: NVIDIA RTX PRO 6000 Blackwell (Server and Workstation editions, 96 GB, PCIe, no
NVLink), torch 2.11.0+cu128; Flux with two replicas on 2 × A100 80 GB. Wan 2.1's six-seed accuracy
against diffusers and its speed are from one A100 80 GB (SXM4); its DiT parity, its Python, CLI,
staged-CLI, `--dp 2`, `--cfg-parallel` and HTTP cells, its fused-against-unfused comparison and
Wan 2.2's checks with the fused eager blocks are from H200s. The video models' `--dp 2` and
`serve --dp-degree 2` tables are from two H200 141 GB, and from two B200 180 GB for MiniMax-H3.
Wan's context parallelism is from two RTX PRO 6000 Server Edition cards on PCIe.
FLUX.1-dev's tensor-parallel numbers are from four RTX PRO 6000 Server Edition cards on
one host (PCIe through the host bridge, NCCL peer-to-peer, no NVLink), torch 2.11.0+cu128;
HunyuanVideo 1.5's from four cards of the same kind and topology.

Statuses: **PASS** (ran end to end) / **LIMIT** (works with a documented constraint) / **N/A**
(refused by design) / **NOT MEASURED** (not refused, not run).

## Support matrix

| Feature | Qwen-Image | FLUX.1-dev | Wan 2.2 T2V-A14B | Wan 2.1 T2V-14B |
|---|---|---|---|---|
| `difflet run` | PASS | PASS | PASS | PASS |
| DiT parity vs diffusers | PASS (all-ones and padded prompt) | PASS | PASS (both experts, rounding block) | PASS (rounding block) |
| e2e vs diffusers | PASS | PASS, gate relative to a recorded noise floor over seeds | PASS, gate relative to a recorded noise floor over seeds | PASS at 9 and 81 frames, gate relative to a recorded noise floor |
| CLI matrix (download, compile, generate) | PASS | PASS | PASS | PASS, tensor-equal to `difflet run` |
| `difflet serve` | PASS; one request at a time, concurrent requests queue in arrival order (queue CPU-tested) | PASS, PNG byte-identical to `difflet run` | PASS, frames bit-identical to `difflet run` in-process; the MP4 writer is not byte-deterministic | PASS, served frames equal the Python path's (MP4 compared through the same encoder) |
| `--torch-compile` | PASS | PASS | PASS | PASS |
| `--teacache-cadence N` | PASS | N/A | N/A | N/A |
| `--dp 2 --requests` | PASS, byte-identical | PASS on 2 × A100, byte-identical; NOT MEASURED on two PRO 6000s | PASS, bit-identical | PASS, bit-identical |
| `serve --dp-degree 2` | PASS | PASS on 2 × A100 | PASS on 2 × H200, frames bit-identical, 1.97× | PASS on 2 × H200, frames bit-identical, 1.99× |
| `--cfg-parallel` (2 GPUs) | N/A: one pass per step | N/A: guidance-distilled | PASS, bit-identical | PASS, bit-identical |
| `--dp` × `--cfg-parallel` | N/A | N/A | NOT MEASURED (needs 4 GPUs) | NOT MEASURED |
| `--cp-degree 2`, ulysses / gather_kv | N/A: refused | N/A: refused | PASS, bit-identical, 1.83× at 81 frames | PASS, bit-identical, 1.83× at 81 frames |
| `--cp-mode ring`, CP × `--cfg-parallel` | N/A: refused | N/A: refused | N/A: refused | N/A: refused |
| TP, `--sp` | N/A: refused | PASS on 2 GPUs (and 4) | N/A: refused | N/A: refused |

Wan 2.1 (`Wan-AI/Wan2.1-T2V-14B-Diffusers`) runs Wan 2.2's application with its one transformer
and Wan 2.2's spec defaults (40 steps, guidance 4.0); every Wan 2.1 number here uses its model
card's 50 steps at guidance 5.0. On two H200s, Python, `difflet run` and `difflet run --dp 2`
gave tensor-equal frames for one request, and `difflet serve` the same frames in its MP4.

## Numbers

**Quality against upstream diffusers** (same initial noise through both pipelines; pixel PSNR /
cosine):

- Qwen-Image: 41.40 dB / 0.99972 (floors 35 dB / 0.998); 40.21 dB compiled.
- FLUX.1-dev: 40.35 dB / 0.99980 on seed 0 with the split `proj_out` (the default). Over seeds
  0–7 the gate is relative to diffusers' own noise floor (diffusers against itself with its bf16
  gemm reductions perturbed spans 30.9–37.6 dB over three seeds).
- Wan 2.2: 26.30 dB / 0.99609 with the fp32 timestep; over seeds 0–2, 26.30–28.89 dB against
  diffusers' own noise floor of 23.79–28.62 dB, so the gate is relative to that floor. With the
  fused eager blocks on one H200 (same prompt, steps and seeds): 28.80, 28.65 and 22.97 dB
  against a floor of 27.58, 27.05 and 23.37 dB; every gate passes.
- Wan 2.1 on one A100, 480×832×9: over seeds 0–5, 23.16–27.70 dB (mean 25.68) eager and 19.22–27.88 dB
  (mean 24.65) compiled, against diffusers' own noise floor of 14.45–27.15 dB (mean 23.14).
  480×832×81 with the model card's negative prompt, seed 42: 19.95 dB / 0.9756, against a floor of
  16.15 dB / 0.9414. At 81 frames, and on some 9-frame seeds, a timestep rounded through bf16
  moves diffusers' own clip below 20 dB, so the comparison is against that floor.
- Wan 2.1 eager with and without the fused blocks, on one H200, 480×832×9, PSNR against diffusers
  (the unfused run is the modeling's own forward):

  | Seed | 0 | 1 | 2 | 3 | 4 | 5 | Mean |
  |---|---|---|---|---|---|---|---|
  | Fused blocks | 31.62 | 23.81 | 23.92 | 22.14 | 25.65 | 22.51 | 24.94 dB |
  | Modeling's ops | 30.14 | 19.36 | 23.54 | 21.42 | 24.05 | 22.63 | 23.52 dB |
  | diffusers vs itself | 26.36 | 24.34 | 28.74 | 20.65 | 27.27 | 14.16 | 23.58 dB |
- DiT parity (rel_l1 against the fp32 reference, relative to diffusers' bf16 control; gates
  1.15× / 1.2× / 0.995): Qwen 0.994×, Flux 0.987×, Wan 1.051× / 1.043× per expert (1.052× /
  1.044× with the fused eager blocks on an H200), Wan 2.1 1.007× on an A100 and 1.005× on an H200
  (1.003× / 1.002× at the bf16-rounded timestep).

**Speed** (RTX PRO 6000 Server Edition unless noted):

| | Qwen-Image (50 steps, 1024²) | FLUX.1-dev (28 steps, 1024²) | Wan 2.2 (40 steps, 480×832×9) |
|---|---|---|---|
| DiT forward, eager / compiled / diffusers | 323 / 243 / 300 ms | 303 / 241 / 292 ms | 536 / — / 528 ms |
| Whole run, eager / compiled / diffusers | 16.5 / 12.4 / 15.2 s | 9.4 / 7.1 / 8.3 s | 44.5 / 32.8 / 42.8 s |
| Peak memory | 58 GB | — | 71.3 GiB (Workstation) |

Wan 2.1 (50 steps, guidance 5.0, one A100 80 GB, each run alone): at 480×832×9 a warm run takes
64.4 s eager, 63.8 s compiled and 81.3 s in diffusers; at 480×832×81, 788 s eager, 786 s compiled
and 921 s in diffusers. Eager runs each block's LayerNorms, adaLN modulation, gated residuals and
q/k norm with rotary as fused Triton kernels: a DiT forward at 480×832×9 takes 627 ms, against
761 ms with the modeling's unfused ops. Peak allocated memory is 41.7 GiB at 9 frames and 41.9 GiB
at 81, within 0.1 GiB of diffusers. Compiling adds 20–80 s to a load, depending on the shape and
the compile cache. On H200s at 480×832×9, a request takes 27.4 s on one card and 20.4 s with
`--cfg-parallel` on two. Wan 2.2 eager with the fused blocks on one H200 (40 steps, 480×832×9)
takes 19.3 s per warm request against 26.5 s in diffusers, peak 68.5 GiB against 68.6 GiB.

The Qwen-Image prompt trim took its DiT forward from 516 ms to 323 ms; the fused across-heads
q/k RMSNorm took Wan's from 614 ms to 536 ms. Two GPUs: Wan `--cfg-parallel` 26.1 s against
50.9 s on one GPU (1.95×); Qwen `--dp 2` ran four requests in 58 s against 190 s serially.

## Tensor parallelism: FLUX.1-dev

`difflet run --tp-degree 2` (and `--sp`) on two RTX PRO 6000s against one card of the same kind,
1024², 28 steps, guidance 3.5, one prompt, eager unless noted. Output is compared with stock
diffusers from the same on-device noise, as the single-GPU gate does: per seed, diffusers against
itself with its bf16 gemm reductions flipped is the noise floor; gate A takes the mean PSNR over
seeds (at least the floor's mean − 1.21 dB, cosine deviation at most 1.3225× the floor's), gate
B every seed against the floor's worst seed.

| PSNR against diffusers, seeds 0–7 | min | mean | max | gates A / B |
|---|---|---|---|---|
| diffusers vs itself (the floor) | 36.72 | 39.75 | 43.37 | — |
| One GPU | 32.40 | 40.00 | 44.89 | pass / miss on seed 0 |
| `--tp-degree 2` | 38.38 | 41.30 | 43.22 | pass / pass |
| `--tp-degree 2 --sp` | 36.51 | 40.86 | 43.95 | pass / pass |

Flux's sampling magnifies rounding-level differences on some seeds: on seed 0, one GPU (and every
compiled configuration) lands 32 dB from diffusers while two GPUs land at 42.7 dB, so TP's
difference from one card there is the one-card image's, not an error TP adds. Compiled, over
seeds 0–2 against a floor of 37.67–41.11 dB, one GPU reads 32.06–38.08 dB (mean 35.94), TP2
32.25–37.59 (35.40) and TP2 with SP 31.90–39.14 (35.93): TP tracks the compiled single-card path.

At the DiT level (one forward on the parity inputs, seeds 0–2, rel_l1 against the fp32 reference as
a multiple of diffusers' bf16 error, gate 1.15×): one GPU 0.96–0.99×, TP2 1.02–1.05×, TP2 with SP
1.01–1.06×, TP4 1.01–1.05×. Block by block, TP2 differs from one GPU from the first block on
(2.5e-3 to 3.5e-3 rel_l1) and stays under 1.0e-2 through all 57 blocks (median 6.1e-3 on seed 0),
against 3.2e-3 for one card with its bf16 reduction flag flipped: each row-parallel sum becomes two
bf16 partials and a bf16 add, the same kind of change, and it does not compound.

| Warm request (DiT forward) | Eager | Compiled | Peak memory per card |
|---|---|---|---|
| diffusers | 8.30 s | — | 33.8 GiB |
| One GPU | 8.61 s (302 ms) | 6.93 s (240 ms) | 33.8 GiB |
| `--tp-degree 2` | 6.70 s (235 ms), 1.29× | 5.50 s (191 ms), 1.26× | 22.8 GiB |
| `--tp-degree 2 --sp` | 6.87 s (241 ms), 1.25× | 5.85 s (204 ms), 1.18× | 22.8 GiB |
| `--tp-degree 4` | 5.96 s (213 ms), 1.44× | — | 17.3 GiB |

The text encoders and the VAE stay whole on every card; the DiT's share drops from 24.1 GiB to 12.9
GiB at TP2. One TP2 forward moves 2.0 GiB in 117 all-reduces; a 28 MB all-reduce took 0.83 ms
between these cards, so of the ~84 ms a TP2 forward spends above half of one card's, about 64 ms is
those all-reduces, which are not overlapped with compute. With SP the same bytes move as
reduce-scatters and all-gathers, which at 1024² costs a little time and saves almost no memory. On
cards connected by NVLink the all-reduces would take under 10 ms and TP2 would come close to
halving the DiT forward; on hosts where NCCL goes through host memory (about 12 GB/s on the earlier
two-card PRO 6000 hosts) they would take ~180 ms, and TP2 would likely be slower than one card.
Both are estimates from the measured bytes, not runs.

## Tensor parallelism: HunyuanVideo 1.5

`difflet run --requests` with `--tp-degree 2` or 4 (and `--sp`), and with `--tp-degree 2
--cfg-parallel`, on four RTX PRO 6000s against one card of the same kind: 50 steps, guidance 6, one
prompt, eager unless noted. HunyuanVideo 1.5 has no documented diffusers noise floor on GPUs, so
the gate is relative to one GPU's own: per seed, one GPU against one GPU with torch's bf16 gemm
reduction setting flipped is the floor, and each layout is compared with one GPU. Gate A takes the
means over seeds (PSNR at least the floor's mean − 1.21 dB, cosine deviation at most 1.3225× the
floor's), gate B every seed against the floor's worst seed, as for FLUX.1-dev above.

| PSNR against one GPU | seeds | min | mean | max | gates A / B |
|---|---|---|---|---|---|
| 320×512×61: one GPU, reduction setting flipped (the floor) | 0–7 | 15.77 | 21.94 | 27.32 | — |
| `--tp-degree 2` (also with `--sp`, and with `--cfg-parallel`) | 0–7 | 16.39 | 21.61 | 27.03 | pass / pass |
| `--tp-degree 4` | 0–7 | 16.47 | 21.62 | 25.55 | pass / pass |
| `--tp-degree 4 --sp` | 0–7 | 16.26 | 22.59 | 27.80 | pass / pass |
| 480×848×121: the floor | 0–1 | 15.91 | 16.56 | 17.20 | — |
| `--tp-degree 2` (also with `--cfg-parallel`) | 0–1 | 16.03 | 17.88 | 19.73 | pass / pass |

`--tp-degree 2 --sp` and `--tp-degree 2 --cfg-parallel` give output bit-identical to `--tp-degree 2`
on every seed (SP adds each row-parallel bias once after its reduce-scatter, as TP adds it after
its all-reduce; CFG-parallel alone is bit-identical to one GPU). At four ranks SP's reduce-scatters
sum in another order than TP's all-reduces, so `--tp-degree 4 --sp` differs from `--tp-degree 4`.
The 50-step sampling magnifies rounding-level differences unevenly: the floor spans 15.8 to 27.3 dB
over the eight seeds, and TP2 lands between 4.0 dB below it and 7.6 dB above it per seed. On the
first four seeds alone, TP2's and TP4's means were 0.44 dB and 0.17 dB short of gate A (TP2's cosine
deviation 1.09× the bar) while gate B passed; over all eight, as the FLUX.1-dev and HunyuanVideo
gates are sized, both gates pass.

At the DiT level (one forward at 320×512×61 on fixed inputs, seeds 0–2, rel_l1 against diffusers'
fp32 transformer as a multiple of diffusers' bf16 error, gate 1.15×): one GPU 0.91–0.98×, TP2 and TP2
with SP 0.84–0.92×, TP4 0.85–0.91×, TP4 with SP 0.83–1.12×. Block by block, TP2's output differs from
one GPU's by 0.069 rel_l1 after the last of the 54 blocks (seed 0) and TP4's by 0.065, against 0.073
for one card with its reduction setting flipped: each row-parallel sum becomes bf16 partials and a
bf16 add, the same kind of change.

| Warm request | 320×512×61 | 480×848×121 | DiT forward, 320×512×61 | Memory per card, 320 / 480 |
|---|---|---|---|---|
| One GPU | 38.3 s | 411.4 s | 354 ms | 46.7 / 62.7 GiB |
| `--tp-degree 2` | 37.6 s, 1.02× | 286.5 s, 1.44× | 355 ms | 38.9 / 55.8 GiB |
| `--tp-degree 2 --sp` | 36.8 s, 1.04× | 280.2 s, 1.47× (seed 0) | 346 ms | 38.9 / 55.5 GiB |
| `--tp-degree 4` | 37.7 s, 1.02× | not run | 364 ms | 34.7 GiB / — |
| `--tp-degree 4 --sp` | 34.4 s, 1.11× | refused | 326 ms | 34.7 GiB / — |
| `--cfg-parallel` | 20.3 s, 1.89× | 212.0 s, 1.94× (two cards) | — | 46.9 GiB / — |
| `--tp-degree 2 --cfg-parallel` | 20.0 s, 1.92× | 149.2 s, 2.76× | — | 38.9 / 55.8 GiB |

Requests are medians over the seeds after a warm-up request; the 480×848×121 `--cfg-parallel` time
is the [HunyuanVideo 1.5 guide](hunyuanvideo15-cuda.md#cfg-parallel-on-two-gpus)'s, on the same kind
of cards, so TP2 × CFG-parallel is 1.42× faster than CFG-parallel alone there. Memory is the most
`nvidia-smi` reported in use; the text encoders and the VAE stay whole on every card, and the DiT's
weights drop from 15.5 GiB to 7.9 GiB at TP2 and 4.1 GiB at TP4. At 320×512×61 the 2048-wide blocks
give TP little to save: one TP2 forward moves 4.2 GiB in 216 all-reduces (108 of them 42 MB, 1.2 ms
each between these cards), about 134 ms not overlapped with compute, close to what halving the
GEMMs (156 → 84 ms) and attention (122 → 70 ms) saves, while the elementwise work (about 60 ms) is
not split. At 480×848×121 attention, split by heads, grows with the square of the sequence and
dominates. Compiled (seeds 0–1 at 320×512×61): one GPU 39.5 s, TP2 37.5 s, TP2 with SP 41.3 s;
compiled TP2 lands 23.5 and 23.9 dB from compiled one GPU, where one GPU's compiled and eager outputs
are themselves 24.9 and 15.1 dB apart, and under compile TP2 with SP is not bit-identical to TP2
(Inductor generates kernels per shape).

## Original HunyuanVideo

BF16 support passed 12 full-length accuracy cases and 24 timed-video checks
at 320×512×61, 50 steps, guidance 6, seeds 0–2 on an RTX PRO 6000 Blackwell 96 GB.
Public Python, CLI and resident HTTP checks passed in eager and compiled modes. On the
current code, `--torch-compile` output is bit-identical to stock Diffusers' eager output on
seeds 0–2, at 64.2 s per warm request against 69.2 s eager, and `difflet run` and
`difflet serve` return the compiled Python output exactly.
Six matched eager pairs measured 65.626 s versus 67.300 s for the unmodified Omni
Diffusers adapter on a controlled common runtime. The modified compiled control is
supplementary; an official compiled comparison remains unavailable. See the
[HunyuanVideo CUDA guide](hunyuanvideo-cuda.md) for methodology and limits.

## Data parallelism for HunyuanVideo 1.0/1.5, LTX-2 and MiniMax-H3

`difflet run --dp 2 --dp-schedule round_robin --requests` ran four requests on two replicas,
against each card running the same four requests alone (BF16, torch 2.11.0+cu128). Every
`--dp 2` output was `torch.equal` to the same request on the same card (MiniMax-H3: video and
audio), and the two cards' one-card outputs were equal. Generation time is the four requests
on one card against the slower of the two replicas.

| Model | GPUs | Shape, steps | One card | `--dp 2` | Speedup |
|---|---|---|---|---|---|
| HunyuanVideo (original) | 2 × H200 141 GB | 320×512×61, 50 | 204.4 s | 103.4 s | 1.98× |
| HunyuanVideo 1.5 | 2 × H200 141 GB | 480×832×33, 50 | 151.8 s | 76.4 s | 1.99× |
| LTX-2 | 2 × H200 141 GB | 512×768×121, 40 | 159.5 s | 81.6 s | 1.95× |
| MiniMax-H3 | 2 × B200 180 GB | 256×448×124, 50 | 45.0 s | 23.8 s | 1.89× |

## `serve --dp-degree 2` for the video models

`difflet serve --dp-degree N` runs one video job on each replica, so N at once. Four requests (four
prompts, seeds 0–3, a negative prompt on one where the model takes one) were sent at once as
Videos API jobs to a one-card server on each card, then to a two-replica server (eager, BF16, torch
2.11.0+cu128). The two-replica server had two jobs in progress at once, its replicas ran on
different GPUs and served two requests each, and every served request's frames were `torch.equal`
to the same request served by one card on that GPU. Frames are compared before the MP4 writer,
which is not byte-deterministic. Times run from the first request sent to the last one completed,
model load excluded.

| Model | GPUs | Shape, steps | One card | `--dp-degree 2` | Speedup |
|---|---|---|---|---|---|
| Wan 2.2 | 2 × H200 141 GB | 480×832×9, 40 | 83.9 s | 42.6 s | 1.97× |
| Wan 2.1 | 2 × H200 141 GB | 480×832×9, 50 | 102.3 s | 51.4 s | 1.99× |
| HunyuanVideo (original) | 2 × H200 141 GB | 320×512×61, 50 | 207.3 s | 104.1 s | 1.99× |
| HunyuanVideo 1.5 | 2 × H200 141 GB | 480×832×33, 50 | 155.3 s | 78.4 s | 1.98× |
| LTX-2 | 2 × H200 141 GB | 512×768×121, 40 | 169.7 s | 85.7 s | 1.98× |
| MiniMax-H3 | 2 × B200 180 GB | 256×448×124, 50 | 45.5 s | 23.8 s | 1.91× |

MiniMax-H3's frames, audio and sample rate were all compared. Its requests take about 11 s each,
so the fixed per-job cost (writing the MP4 with its audio track, and the client polling) weighs
more and its speedup is the lowest of the six.

## Context parallelism for Wan

`difflet run --cp-degree 2 --cp-mode ulysses` (or `gather_kv`) runs one request on two GPUs under
`torchrun`, each holding half of the video tokens. Ulysses trades the sequence shard for a head
shard with one all-to-all each way around every attention; gather-KV all-gathers K and V. Each
card keeps the whole model (both experts for Wan 2.2), so CP shortens a request but does not lower
memory per card: 73.1 GiB per card at 480×832×81, against 71.8 GiB on one. Eager, BF16, torch
2.11.0+cu128, two RTX PRO 6000 Server Edition cards on PCIe (no NVLink).

Accuracy, against one GPU at the same seed:

- 480×832×9: Wan 2.2 seeds 0–2 (40 steps, guidance 4.0 / 3.0) in both modes, Wan 2.1 seeds 0–5
  (50 steps, guidance 5.0) with Ulysses and seeds 0–2 with gather-KV: every video bit-identical.
- 480×832×81, seed 0, Ulysses: bit-identical for Wan 2.2 and Wan 2.1; three repeats of the Wan 2.2
  request gave the same frames.
- One DiT forward of each Wan 2.2 expert at 9 and 81 frames (UMT5 text, timesteps 951.3 and
  497.7): CP equals one GPU in both modes.

A CP rank's GEMMs see half of the rows. At 9 frames that made cuBLAS run the 5120→64 output
projection as a split-K GEMM that sums its partials in BF16, and Wan 2.1 seed 1 moved to 22.7 dB
from one GPU's video, under its 24.3 dB noise floor (diffusers against itself with a BF16-rounded
timestep). A CP forward now runs with `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`
off, which keeps one GPU's kernel; every number in this section is with that setting. One GPU's
forward does not change with it.

| Model | Shape, steps | One GPU | `--cp-degree 2 --cp-mode ulysses` | Speedup |
|---|---|---|---|---|
| Wan 2.2 | 480×832×81, 40 | 394.6 s | 216.2 s | 1.83× |
| Wan 2.1 | 480×832×81, 50 | 492.4 s | 269.2 s | 1.83× |

Wan 2.2 is the median of three warm requests, Wan 2.1 one warm request. These two cards have PCIe
peer-to-peer access; with `NCCL_P2P_DISABLE=1` (exchanges through host memory) Wan 2.2 took
217.5 s (1.81×), and two cards without peer-to-peer support gave 1.76× before the FP32-reduction
change. Ulysses sends the heads in four blocks, so one block's all-to-all overlaps the previous
block's attention: 37 ms per 81-frame attention call against 48 ms in one block. Gather-KV
measured 1.38× at 81 frames on the cards without peer-to-peer, before the same change.

## Remaining qualification

1. Wan `--dp` × `--cfg-parallel` and `--dp` × `--cp-degree 2` (need four GPUs; allowed by
   construction). `--torch-compile` with CP ran before the FP32-reduction change and was not
   re-run after it.
2. FLUX.1-dev with two replicas on two RTX PRO 6000s (measured on 2 × A100 instead).
3. The fused Flux `proj_out` (`fuse_proj_out`, off by default): about 1% faster per DiT forward,
   but seed 0's e2e PSNR moved from 41.58 dB to 31.56 dB in eager mode (42.27 dB compiled). A
   bf16 block-level comparison against diffusers' `proj_out` is the next check.
4. The Trainium byte-identity of the Flux modeling split on a trn2 host was checked separately
   (HLO and a FLUX.1-dev image identical before and after); TPU has no compile/load lifecycle to
   run.

## LTX-2 CUDA

Single-GPU BF16 audiovisual generation is qualified in eager and compiled
modes against pinned native Omni, using an explicit native-compatible generation profile.
The four-way B200 comparison measures Difflet eager/compiled and native eager/corrected-private
compiled on reduced and larger workloads. Upstream default native compilation failed quality
and is not a qualified performance baseline. Larger warm medians are 20.795/15.026 seconds
for Difflet and 20.445/15.204 seconds for native. See the [LTX-2 guide](ltx2-cuda.md) for matched
settings, cold/compile cost, memory, limitations and frontend versus model coverage.
