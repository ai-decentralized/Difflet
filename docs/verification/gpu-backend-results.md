# GPU backend (CUDA): verification results

What was run on GPUs for Qwen-Image, FLUX.1-dev, Wan 2.2 T2V-A14B and Wan 2.1 T2V-14B on the
CUDA backend, what works with a documented limit, what is refused by design, and what was never
run. Hardware: NVIDIA RTX PRO 6000 Blackwell (Server and Workstation editions, 96 GB, PCIe, no
NVLink), torch 2.11.0+cu128; Flux with two replicas on 2 × A100 80 GB. Wan 2.1's six-seed accuracy
against diffusers and its speed are from one A100 80 GB (SXM4); its DiT parity, its Python, CLI,
staged-CLI, `--dp 2`, `--cfg-parallel` and HTTP cells, its fused-against-unfused comparison and
Wan 2.2's checks with the fused eager blocks are from H200s. The video models' `--dp 2` and
`serve --dp-degree 2` tables are from two H200 141 GB, and from two B200 180 GB for MiniMax-H3.
Wan's context and tensor parallelism are from two RTX PRO 6000 Server Edition cards on
PCIe (ring's attention-kernel comparison from one Workstation Edition card).
Qwen-Image's context parallelism is from two RTX PRO 6000 Server Edition cards on PCIe.
FLUX.1-dev's tensor-parallel numbers are from four RTX PRO 6000 Server Edition cards on
one host (PCIe through the host bridge, NCCL peer-to-peer, no NVLink), torch 2.11.0+cu128; the
original HunyuanVideo's and Qwen-Image's from two cards of the same kind and topology,
HunyuanVideo 1.5's from four, and MiniMax-H3's from four such cards on another host of the same
kind.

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
| `--teacache-cadence N` | PASS | PASS, 19 of 28 steps run, 0.68× DiT, same per-step time and memory | PASS, 26 of 40 steps run, 0.65× denoise, same per-step time and memory | PASS, 30 of 50 steps run, 0.60× denoise |
| `--dp 2 --requests` | PASS, byte-identical | PASS on 2 × A100, byte-identical; NOT MEASURED on two PRO 6000s | PASS, bit-identical | PASS, bit-identical |
| `serve --dp-degree 2` | PASS | PASS on 2 × A100 | PASS on 2 × H200, frames bit-identical, 1.97× | PASS on 2 × H200, frames bit-identical, 1.99× |
| `--cfg-parallel` (2 GPUs) | N/A: one pass per step | N/A: guidance-distilled | PASS, bit-identical | PASS, bit-identical |
| `--dp` × `--cfg-parallel` | N/A | N/A | NOT MEASURED (needs 4 GPUs) | NOT MEASURED |
| `--cp-degree 2`, ulysses / gather_kv | PASS, bit-identical, 1.27× (gather_kv) at 1024×1024 | PASS, bit-identical, 1.24× (gather_kv) at 1024×1024 | PASS, bit-identical, 1.83× at 81 frames | PASS, bit-identical, 1.83× at 81 frames |
| `--cp-degree 2 --cp-mode ring` | LIMIT: not bit-identical; seeds 0 and 1 of 12 under one GPU's memory-efficient-kernel distance, above its cuDNN one; 1.32× at 1024×1024 | LIMIT: not bit-identical; 5 of 12 seeds 0.2–1.2 dB under one GPU's attention-kernel distances, the 12-seed mean above both; 1.35× at 1024×1024 | PASS, within the noise floor, 1.89× at 81 frames | LIMIT: 9 frames seed 1 0.2 dB under one GPU's attention-kernel floor; 1.89× at 81 frames |
| CP × `--cfg-parallel` | N/A: refused | N/A: refused | N/A: refused | N/A: refused |
| TP, `--sp` | PASS on 2 GPUs (DiT forward gated) | PASS on 2 GPUs (and 4) | PASS on 2 GPUs, TP2 and TP2 with SP bit-identical, 1.38× at 81 frames | PASS on 2 GPUs at 9 frames |
| TP × `--cfg-parallel` or `--cp-degree` | N/A: refused | N/A: refused | N/A: refused | N/A: refused |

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

## Tensor parallelism: Qwen-Image

`difflet run --tp-degree 2` (and `--sp`) on two RTX PRO 6000s against one card of the same kind,
50 steps, four prompts with seeds 0–3 and the same initial noise, eager unless noted.

**DiT forward** (one forward per seed at 1024², the prompt's Qwen2.5-VL embedding; rel_l1 against
diffusers in fp32 as a multiple of diffusers' bf16 error, gate 1.15×): one GPU 1.00–1.06×,
`--tp-degree 2` 1.00–1.03×, with `--sp` 1.00–1.05×. Block by block on seed 0, TP2 differs from one
GPU by 1.7e-3 rel_l1 after the first block and 8.4e-3 after the last (median 1.5e-2 over the 60
blocks): each row-parallel sum becomes two bf16 partials and a bf16 add.

**Images**, PSNR (dB) per seed:

| | 1024², seeds 0–3 | mean | 928×1664, seeds 0–3 | mean |
|---|---|---|---|---|
| diffusers against itself, bf16 GEMM-reduction flag flipped | 27.9 / 33.9 / 55.6 / 31.3 | 37.2 | 40.7 / 41.9 / 50.1 / 42.5 | 43.8 |
| One GPU against itself, flag flipped | 32.2 / 30.2 / 55.2 / 44.1 | 40.4 | 42.9 / 46.6 / 39.0 / 35.5 | 41.0 |
| `--tp-degree 2` against one GPU | 40.4 / 29.8 / 44.0 / 32.0 | 36.5 | 41.0 / 44.2 / 34.9 / 52.1 | 43.1 |
| `--tp-degree 2 --sp` against one GPU | 32.9 / 31.9 / 56.9 / 42.5 | 41.0 | 43.8 / 49.6 / 47.6 / 38.0 | 44.8 |

Qwen-Image's 50-step sampling turns any rounding-level change into a per-seed spread of about 28 to
57 dB: the two rows above, diffusers with another attention kernel, and TP2 with its row-parallel
partials summed in FP32 and rounded once (one GPU's arithmetic, run as an experiment) all land in
it, and that last one falls under the flipped-flag rows on the same seeds TP2 does. Four seeds
cannot tell such draws apart, so the image PSNRs are reported and the DiT forward is the gate. One
GPU against diffusers reads 30.5–54.8 dB at 1024²; TP2 against diffusers 30.7–43.5 dB.

| Warm request (DiT forward) | 1024², eager | 928×1664, eager | 1024², compiled | Peak memory per card |
|---|---|---|---|---|
| diffusers | 15.13 s | 22.70 s | — | 57.9 GiB |
| One GPU | 16.42 s (325 ms) | 25.08 s | 12.40 s | 57.9 GiB (59.9 at 928×1664) |
| `--tp-degree 2` | 14.30 s (284 ms), 1.15× | 20.29 s, 1.24× | 11.42 s, 1.09× | 38.9 GiB (40.9) |
| `--tp-degree 2 --sp`, a masked text row left | 17.29 s (344 ms), 0.95× | 25.85 s, 0.97× | 15.31 s | 38.9 GiB (40.9) |
| `--tp-degree 2 --sp`, no masked row | 15.31 s (310 ms), 1.07× | 21.69 s, 1.16× | — | 38.9 GiB (40.9) |

The DiT's share drops from 38.1 GiB to 19.0 GiB per card; the text encoder and the VAE stay whole on
each. One TP2 forward moves 3.0 GB in 240 all-reduces (after the attention and the MLP of each of the
two streams, in each of the 60 blocks); a 25 MB all-reduce took 0.74 ms between these cards, so about
90 ms of the forward is communication that is not overlapped with compute, and TP2 saves 41 ms of
one card's 325. `--sp` splits the text stream across the TP group too, so its length must divide by
the TP degree: the prompt trim then keeps up to tp − 1 padding rows, masked (three of the four
prompts here). With a mask the joint attention takes SDPA's memory-efficient kernel, 1.11 ms per
rank and layer at 1024² against 0.45 ms for flash, which is the difference between the two `--sp`
rows. At these shapes `--sp` saves no memory over TP alone.

## Tensor parallelism: Wan

`difflet run --tp-degree 2` (and `--sp`) for Wan 2.2 T2V-A14B and Wan 2.1 T2V-14B on two RTX PRO
6000 Server Edition cards (PCIe through the host bridge, NCCL peer-to-peer, no NVLink) against one
card of the same kind, eager, torch 2.11.0+cu128. Each rank holds half of every attention's heads
and of the FFN's columns in both experts; UMT5 and the VAE stay whole on every card. The fused eager
blocks run at every degree.

**TP2 and TP2 with `--sp` give the same frames, bit for bit**, in every request and every DiT
forward below: SP's reduce-scatter sums the same two partials as TP's all-reduce, and the output
projection SP runs on half of the rows keeps one GPU's GEMM kernel (FP32 split-K reductions, as for
context parallelism). Without that setting SP moves away from TP at 9 frames (the DiT ratio below
rises from 1.02–1.06× to 1.04–1.08×); TP alone does not change with it.

Accuracy is gated against one GPU from the same seed, relative to one GPU's own bf16 noise floor:
one GPU against itself with the timestep rounded through bf16, the perturbation of Wan's
documented diffusers floor (flipping the bf16 GEMM-reduction flag does not move Wan's one-GPU
output). Gate A takes the mean over seeds (PSNR at least the floor's mean − 1.21 dB, cosine
deviation at most 1.3225× the floor's), gate B every seed against the floor's worst.

| PSNR against one GPU | Seeds | Floor, min / mean | TP2 (= TP2 with SP), min / mean | Gates A / B |
|---|---|---|---|---|
| Wan 2.2, 480×832×81, 40 steps, guidance 4.0 / 3.0 | 0–3 | 15.42 / 19.53 dB | 24.07 / 28.93 dB | pass / pass |
| Wan 2.1, 480×832×9, 50 steps, guidance 5.0 | 0–7 | 14.22 / 21.25 dB | 21.02 / 28.10 dB | pass / pass |

Wan's sampling turns a rounding-level change into a different video over 81 frames, so the floor
is low; TP2 lands 9.4 dB above it on the mean, with a cosine deviation of 0.0078 against the
floor's 0.062. For Wan 2.1, TP2 is above the floor on seven of the eight seeds and 0.8 dB under it
on seed 1 (21.0 dB against 21.8); its cosine deviation is 0.0052 against the floor's 0.020. A Wan 2.1
request at 9 frames takes 37.4 s at TP2 (40.7 s with SP) against 48.6 s on one card. At the DiT level (one forward of each Wan 2.2 expert on seeded latents with the
prompt's UMT5 embedding, 9 frames seeds 0–2 and 81 frames seed 0, rel_l1 against diffusers in fp32
as a multiple of diffusers' bf16 error, gate 1.15×): one GPU 1.02–1.07×, TP2 1.02–1.08×.

| Wan 2.2, 480×832×81 | Warm request | DiT forward | Memory per card |
|---|---|---|---|
| One GPU | 406.7 s | 4.94 s | 72.1 GiB |
| `--tp-degree 2` | 295.2 s, 1.38× | 3.64 s, 1.36× | 46.5 GiB |
| `--tp-degree 2 --sp` | 314.1 s, 1.29× | 3.84 s, 1.29× | 46.1 GiB |

Requests are the median of four (seeds 0–3) after a warm-up; the one-GPU requests ran beside
another one-GPU job on the second card (#229 measured 394.6 s alone, which would make TP2 1.34×).
Each expert's weights drop from 26.6 GiB to 13.5 GiB per card. One TP2 forward at 81 frames moves
40.3 GB in 120 all-reduces of the 335 MB activations (plus 160 of the q/k norms' row statistics); at
9.7 ms each between these cards that is about 1.2 s of the 3.64 s forward, not overlapped with
compute, while the rest is half of one card's forward. SP moves the same bytes as reduce-scatters
and all-gathers, which take 12.7 ms per pair here, so it is slower than TP2 at the same memory.

With `--torch-compile` (Wan 2.2 at 9 frames, seeds 0–2), TP2 lands 28.4–34.3 dB from eager one
GPU and TP2 with SP 24.9–33.9 dB, as compiled one GPU does (29.3–34.0 dB; Wan 2.2's documented
floor for these seeds is 23.4–27.6 dB), at 29.0 s and 32.2 s per request against 37.7 s. Compiled,
TP2 and TP2 with SP are not bit-identical: Inductor picks its kernels per shape.

`--tp-degree` 4 and 8 are accepted (they divide the 40 heads and the FFN's 13824 columns) but were
not run. TP together with `--cfg-parallel` or `--cp-degree > 1` is refused before launch: each needs
four or more GPUs and has not been measured.

## Tensor parallelism: HunyuanVideo (original)

`difflet run --requests` with `--tp-degree 2` (and `--sp`) on two RTX PRO 6000s against one card of
the same kind, 320×512×61, 50 steps, guidance 6, one prompt, eager unless noted, with the gate used
for FLUX.1-dev above: output against stock diffusers from the same on-device noise, per seed
relative to diffusers against itself with its bf16 gemm reductions flipped.

| PSNR against diffusers, seeds 0–7 | min | mean | max | gates A / B |
|---|---|---|---|---|
| diffusers vs itself (the floor) | 25.31 | 37.91 | 45.96 | — |
| One GPU | identical | identical | identical | — |
| `--tp-degree 2` | 32.37 | 39.30 | 45.99 | pass / pass |
| `--tp-degree 2 --sp` | 30.32 | 38.25 | 46.95 | pass / pass |

One GPU's output is bit-identical to diffusers' on every seed, so the TP rows' difference from
diffusers is their difference from one card. The 50-step sampling magnifies rounding-level
differences unevenly: the floor itself spans 25.3 dB (seed 5) to 46.0 dB, and the TP rows land above
it on some seeds and below on others. The furthest below is TP2 with SP on seed 0, at 30.3 dB against
the floor's 37.0 dB there. Gate B compares every seed with the floor's worst seed, which makes it a
loose bar for this model; on the means, TP2 and TP2 with SP sit above the floor (gate A), and their
cosine deviation is 0.48× and 0.82× the floor's.

At the DiT level (one forward at the default shape, seeds 0–2, rel_l1 against the fp32 reference
as a multiple of diffusers' bf16 error, gate 1.15×): one GPU equals diffusers bit for bit, TP2
0.99–1.01×, TP2 with SP 1.00–1.01×. Block by block, TP2 differs from one GPU by 1.6e-3 to 2.9e-3
rel_l1 after the first of the 60 blocks and by 3.5e-3 to 7.9e-3 after the last, against 1.4e-3 to
6.3e-3 after the last for one card with its bf16 reduction flag flipped.

| Warm request (DiT forward) | Eager | Compiled | Memory per card |
|---|---|---|---|
| diffusers | 71.4 s | — | — |
| One GPU | 69.2 s (1350 ms) | 64.2 s | 55.2 GiB |
| `--tp-degree 2` | 44.0 s (846 ms), 1.57× | 41.5 s, 1.55× | 43.2 GiB |
| `--tp-degree 2 --sp` | 43.8 s (841 ms), 1.58× | 41.7 s, 1.54× | 43.4 GiB |

Memory is the most `nvidia-smi` reported in use during the run; the text encoders and the VAE stay
whole on every card, and the DiT's weights drop from 23.9 GiB to 12.0 GiB per card at TP2 (its
AdaLN modulation linears are sharded as on Trainium). Compiled output is bit-identical to eager at
one GPU, TP2 and TP2 with SP, because the compiled blocks keep their linears and norms eager. One
TP2 forward moves 5.2 GB in 124 all-reduces; a 64.5 MB all-reduce took 1.88 ms between these cards,
so about 150 ms of the 846 ms forward is all-reduce time not overlapped with compute. With SP the
same activations move as reduce-scatters and all-gathers at about the same cost.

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

## Fixed-cadence TeaCache for HunyuanVideo 1.5

`difflet run --teacache-cadence N` for HunyuanVideo 1.5 on four RTX PRO 6000 Server Edition cards
in `--tp-degree 2 --cfg-parallel`, the layout Trainium recommends for this model: 320×512×61, 50
steps, guidance 6, torch 2.11.0+cu128, eager unless noted. Each pair ran one after the other with
the same prompt, seed and settings, `--teacache-cadence 2` against no cache. Inside
`[5, steps − 5)` every N-th step reuses each guidance branch's last full prediction plus its
residual instead of running the DiT, so cadence 2 runs 30 of 50 steps, as on Trainium.

| 320×512×61, no cache → cadence 2 | Full / skipped | Denoise | Per full step | Peak allocated per card | Latents cosine, seeds 42 / 0 / 1 |
|---|---|---|---|---|---|
| Eager, seeds 42, 0, 1 | 30 / 20 | 17.67–17.84 → 10.60–10.79 s, 0.600–0.605× (0.600× expected) | 1.000× | 30.76 GiB both | 0.894 / 0.961 / 0.974 |
| Eager, from Trainium native's initial noise | 30 / 20 | 0.599–0.602× | 0.999–1.000× | 30.76 GiB both | 0.935 / 0.981 / 0.983 |
| `--torch-compile`, seed 42 | 30 / 20 | 17.64 → 10.60 s, 0.601× | 1.003× | 30.73 GiB both | 0.886 |

Every GPU skipped steps 6–44 (even) in every request and printed the same `[teacache] stats`
counts. The denoise loop shrinks with the steps that run, a full step costs what it did with no
cache, and the cache adds less than 1 MiB of memory. On Trainium, cadence 2 skips the same 20
steps (−41% denoise).

The CUDA generator draws different initial noise from Trainium's CPU generator for the same seed,
so the second row starts from Trainium native's own noise (the fp32 CPU draw rounded to bf16,
byte-identical to that run's). From there seed 42, with the prompt of Trainium's TeaCache run,
lands at cosine 0.935 from the no-cache latents, between Trainium's 0.932 (native) and 0.939
(AOT) in the [HunyuanVideo 1.5 Trainium evidence](hv15-aot-evidence.md#support-matrix). The
[HunyuanVideo 1.5 guide](hunyuanvideo15-cuda.md#fixed-cadence-teacache) compares the per-branch
cache with Trainium's cache of the guided prediction on the same GPUs and lists what was not run
on GPUs.

## Tensor parallelism: LTX-2

`difflet run --tp-degree 2` (and 4, and `--tp-degree 2 --cfg-parallel`) on four RTX PRO 6000s over
PCIe, 512×768×121, 40 steps, guidance 4, seeds 0–3, eager, default profile. The gate follows LTX-2's
Trainium TP gate, one transformer forward: on real inputs from a one-GPU run, the error against an
FP32 reference is 1.004–1.016× one GPU's BF16 error at TP2 and TP4, both streams (1.07–1.08× for the
audio with `--cfg-parallel`, batch 1 per GPU). End to end, videos land 22.5–45.3 dB PSNR from one
GPU's (on the LTX-2 guide's scale), against 24.9–44.6 dB for the guidance pair run at batch 1 and
25.4–36.7 dB for one GPU with its BF16 reduction setting toggled; per seed, TP is up to 4.3 dB under
the first. A request is not faster (69.3 s on one GPU, 71.6 s at TP2, 69.1 s at TP4, 36.1 s at TP2
with `--cfg-parallel` against 35.8 s for `--cfg-parallel` alone): one forward all-reduces 19.5 GB.
Each card holds 56.6 GiB at TP2 and 48.0 GiB at TP4 instead of 73.9 GiB. Details in the
[LTX-2 guide](ltx2-cuda.md#tensor-parallelism).

## Tensor parallelism: MiniMax-H3

`difflet run --tp-degree 4` on four RTX PRO 6000s, I2VA at 1344x768 with 192 frames and 50 steps,
seeds 0-2, against one card of the same kind running the request with H3's components loaded one
at a time (H3 does not fit one 96 GB card whole). The transformer is split as on Trainium; the text
encoder is split by layers, and its output equals one GPU's bit for bit.

| Against one GPU, seeds 0-2 | Floor (BF16 timestep), mean | `--tp-degree 4`, mean | Gates A / B |
|---|---|---|---|
| Video PSNR | 31.23 dB | 31.04 dB | pass / pass |
| Audio PSNR | 58.76 dB | 55.37 dB | miss by 2.2 dB / pass |

A request takes 437.7 s against 1093 s (2.50x), the transformer forward 8.1 s against 20.8 s, and
each card holds 60.9 GiB. Per-seed numbers, the transformer-forward check and the setup are in the
[MiniMax-H3 CUDA guide](minimax-h3-cuda.md#tensor-parallelism).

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

## Fixed-cadence TeaCache for HunyuanVideo (original)

`--teacache-cadence N` (`difflet run` and the Python API) on one RTX PRO 6000 Blackwell Server
Edition 96 GB, torch 2.11.0 (CUDA 12.8), Diffusers 0.38.0, checkpoint revision
`e8c2aaa66fe3742a32c11a6766aecbf07c56e773`, 320×512×61, 50 steps, guidance 6. Each pair ran one
after the other on the same card with the same prompt, seed and settings, `--teacache-cadence 2`
against no cache. Inside `[5, steps − 5)` every N-th step reuses the last full step's DiT output
plus its last change instead of running the DiT, the schedule HunyuanVideo's Trainium loop runs.

| 320×512×61, no cache → cadence 2 | Full / skipped | DiT time per request | Per full step | Peak memory |
|---|---|---|---|---|
| eager, seeds 0–3 and 42 | 30 / 20 | 67.4 → 40.4 s, 0.600× (0.600× expected) | 1347 ms, 1.000× | 47.49 GiB, +2 MiB |
| `--torch-compile`, seed 42 | 30 / 20 | 62.4 → 37.4 s, 0.600× | 1247 ms, 1.000× | 47.49 GiB, +2 MiB |

The DiT ran on exactly the scheduled steps in every request (6, 8, …, 44 skipped), and
`[teacache] stats` printed 30 full / 20 skipped. A request takes 42.0 s instead of 69.0 s eager;
a step costs what it did without the cache, and the two cached outputs add 2 MiB.

| Seed | Final-latent cosine / rel-L1 | Video PSNR / mean abs per px |
|---|---|---|
| 0 | 0.99893 / 2.43e-2 | 31.3 dB / 0.0076 |
| 1 | 0.99998 / 5.95e-3 | 45.2 dB / 0.0031 |
| 2 | 0.99994 / 7.64e-3 | 46.1 dB / 0.0017 |
| 3 | 0.99910 / 3.75e-2 | 34.6 dB / 0.0080 |
| 42 (eager and compiled alike) | 0.99590 / 6.48e-2 | 28.8 dB / 0.0167 |
| 42, from Trainium's initial noise | 0.99767 / 5.26e-2 | 27.8 dB / 0.0186 |

Distances are against the no-cache run from the same seed, on frames in [0, 1]. How far the skipped
steps move the video depends on the sample. On seed 0, with the tensor-parallel section's prompt, it
lands 31.3 dB from the no-cache video, where diffusers against itself with its bf16 reduction flag
flipped lands 37.0 dB apart (25.3–46.0 dB over seeds 0–7).

Seed 42 uses the prompt of Trainium's report (`benchmark/trn2/hunyuan_video_neuron.md`), whose one
cadence-2 row, on four NeuronCores, has final latents at cosine 0.99984 and rel-L1 1.51e-2 from its
no-cache run. Started from the same initial noise (Trainium draws it on the CPU), CUDA lands at
0.99767 and 5.26e-2, further from its no-cache run than Trainium on that sample. Both skip the same
steps with the same extrapolation; the two chips' no-cache runs already differ in their bf16
rounding, and Trainium reports only that one seed. On TPU, cadence 2 at 20 steps skipped 5 for
0.75× at 36.9 dB and 0.0064 per px.

`difflet run --teacache-cadence 2` printed the same counts and wrote its MP4. `--teacache-speedup`,
`--teacache-calibration` and `--teacache-online-delta` are refused for HunyuanVideo on this backend
with a message naming the flag, as are `--dp` with TeaCache and `serve --teacache-cadence` on GPUs.
Not run on GPUs: `--tp-degree 2` (with or without `--sp`) and `--cp-degree 2` with the cache, which
a two-process CPU test covers (every process skips the same steps and ends on equal latents).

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

`difflet run --cp-degree 2 --cp-mode ulysses` (or `ring`, or `gather_kv`) runs one request on two
GPUs under `torchrun`, each holding half of the video tokens. Ulysses trades the sequence shard for
a head shard with one all-to-all each way around every attention; ring passes the K/V shards
around the two GPUs and merges the partial attentions; gather-KV all-gathers K and V. Each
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

### Ring

Ring attention keeps each GPU's query half and attends it to both K/V halves in turn, handing its
own half to the other GPU while it attends to it; the two partial results merge in FP32 by their
log-sum-exp. Each partial leaves SDPA's flash kernel in BF16 before the merge, so ring frames are
not bit-identical to one GPU's. The bar is the one Wan's other modes had to meet when not
bit-identical: per seed, PSNR against one GPU at or above Wan's noise floor for that seed (at 9
frames the documented diffusers floor; at 81 frames, with none documented, one GPU against itself
with the timestep rounded to BF16 on the same cards), and a DiT forward of each Wan 2.2 expert no
further from one GPU than one GPU is from itself with a BF16-rounded timestep. Where a seed missed
it, the comparison is one GPU with the DiT's SDPA held to its memory-efficient kernel instead of
flash (measured on one RTX PRO 6000 Workstation Edition).

| Model, shape | Seed | Ring vs one GPU | Noise floor | One GPU, other attention kernel |
|---|---|---|---|---|
| Wan 2.2, 480×832×9 | 0 / 1 / 2 | 28.67 / 35.20 / 31.83 dB | 27.58 / 27.05 / 23.37 dB | |
| Wan 2.1, 480×832×9 | 0 / 3 / 4 / 5 | 31.47 / 25.65 / 28.83 / 34.45 dB | 26.36 / 20.65 / 27.27 / 14.16 dB | |
| Wan 2.1, 480×832×9 | 1 | 21.36 dB | 24.34 dB | 21.55 dB |
| Wan 2.1, 480×832×9 | 2 | 24.71 dB | 28.74 dB | 24.70 dB |
| Wan 2.2, 480×832×81 | 0 | 33.24 dB | 20.31 dB | |
| Wan 2.1, 480×832×81 | 0 | 29.56 dB | 21.28 dB | |

One DiT forward differs from one GPU's by a relative L1 of 3.2–6.2 × 10⁻³ (both experts, 9 and 81
frames), against 5.5–6.7 × 10⁻³ for the BF16-rounded timestep and 3.2–6.1 × 10⁻³ for one GPU on the
memory-efficient kernel. Wan 2.1 seeds 1 and 2 at 9 frames are under the documented floor; there
ring lands where one GPU lands with the other attention kernel (0.2 dB under it on seed 1). Three
repeats of the 81-frame Wan 2.2 request gave the same frames.

| Model | Shape, steps | One GPU | Ring | Ulysses | Gather-KV |
|---|---|---|---|---|---|
| Wan 2.2 | 480×832×81, 40 | 392.4 s | 207.7 s (1.89×) | 216.9 s (1.81×) | 236.6 s (1.66×) |
| Wan 2.1 | 480×832×81, 50 | 489.5 s | 258.5 s (1.89×) | | |

Same two cards with peer-to-peer access, the four Wan 2.2 columns one after another; medians of
three warm requests (Wan 2.1 one). One 81-frame attention call took 33.4 ms with ring (with a
point-to-point hand-off; the all-to-all below is no slower), 36.8 ms with Ulysses and 44.9 ms with
gather-KV, against 31.5 ms for one GPU's half of the queries with no exchange. Peak memory per card at 480×832×81 is 72.6 GiB with ring (71.8 GiB on one GPU, 73.1 GiB
with Ulysses). The K/V hand-off is an all-to-all that sends the whole half to the other GPU: sent
point to point, each layer's buffers stayed reserved until the communicator's stream reached them,
about 19 GiB more per card for the same frames and time.

## Context parallelism for Qwen-Image

`difflet run --cp-degree 2 --cp-mode gather_kv` (or `ulysses`) runs one image on two GPUs under
`torchrun`, each carrying half of the image tokens (2048 of 4096 at 1024×1024) through the 60
blocks with the whole prompt. Both modes attend in one GPU's `[text ‖ image]` order, and the image
rows are all-gathered before `norm_out`, so the output norm and projection see every token as on
one GPU. Each card keeps the whole model. Eager, BF16, torch 2.11.0+cu128, two RTX PRO 6000 Server
Edition cards on PCIe Gen5 with peer-to-peer access (no NVLink).

Accuracy, against one GPU at the same seed (50 steps, seeds 0–3, four prompts, one asking for
rendered text):

- 1024×1024 and 928×1664: every image pixel- and PNG-byte-identical in both modes (16 of 16
  requests).
- One DiT forward (37 valid prompt tokens, timesteps 0.95 and 0.4): equal at blocks 0, 1, 30 and
  59 and at the output, in both modes. All-gathering after `proj_out` instead changes the output;
  FP32 GEMM reductions (Wan's CP setting) do not, in either mode.

Ulysses sends its heads in pipelined blocks. Four blocks left three of Qwen-Image's 24 heads per
rank in each attention call, few enough at 4133 keys that torch's flash kernel split the keys and
summed the splits in another order than one GPU's 24-head call: the images were 30.8–54.0 dB
from one GPU's. A block now keeps enough heads that flash does not split it (two blocks of six
here); the video models' longer sequences keep four blocks.

| Shape, steps | One GPU | `--cp-mode gather_kv` | `--cp-mode ulysses` |
|---|---|---|---|
| 1024×1024, 50 | 16.7 s | 13.2 s (1.27×) | 14.1 s (1.18×) |
| 928×1664, 50 | 25.5 s | 17.9 s (1.42×) | 18.7 s (1.36×) |
| 1024×1024, 50, `--torch-compile` | 12.7 s | 11.0 s (1.15×) | 11.9 s (1.07×) |

Each time is the median of three requests after a warm-up request. Compiled CP images are not
bit-identical to one GPU's compiled images (each rank compiles its blocks for half the tokens):
31.1–53.9 dB.

CP shortens a Qwen-Image request less than a video request. At 1024×1024 one DiT forward takes
324.8 ms on one GPU, 257.1 ms with gather-KV and 278.5 ms with Ulysses. Half of the image rows
still take 68% of one GPU's GEMM time (130.6 of 192.1 ms), so even a free exchange would give
about 1.66× at most, and the short sequence leaves little attention for the exchange to hide
behind. NCCL moves about 14 GB/s each way between these two cards, where a copy-engine transfer
moves 46.5 GB/s each way at once; `NCCL_P2P_USE_CUDA_MEMCPY=1` made the all-gather 2.3× faster on
its own but hung the model's run. The forward's speedup grows with the shape: 1.44× (gather-KV) at
928×1664, 1.56× (gather-KV) and 1.59× (Ulysses) at 2048×2048. For throughput rather than one
image's latency, two replicas (`--dp 2`) use the two cards better.

### Ring

`--cp-mode ring` keeps each GPU's queries (the prompt and its half of the image) and attends them
to its own image keys and values while handing them to the other GPU, then to the other GPU's; the
prompt's keys and values, which both GPUs hold, join as one more partial on each. The partials
merge in FP32 by their log-sum-exp. Each partial leaves SDPA's flash kernel in BF16 before the
merge, so ring images are not bit-identical to one GPU's. The bar, as for Wan's ring: per seed,
PSNR against one GPU at or above the documented 35 dB, or at or above one GPU's own distance from
itself when its DiT runs SDPA's memory-efficient kernel instead of flash, or its GEMMs reduce in
FP32; and one DiT forward no further from one GPU than those two. Same two cards, the controls on
one of them; 1024×1024, 50 steps, the four prompts above cycled over seeds 0–11.

| Seed | Ring vs one GPU | One GPU, memory-efficient kernel | One GPU, cuDNN kernel |
|---|---|---|---|
| 0 | 30.61 dB | 44.21 dB | 30.32 dB |
| 1 | 30.42 dB | 31.01 dB | 30.12 dB |
| 2 / 3 | 45.16 / 38.29 dB | 52.65 / 44.82 dB | 52.87 / 31.71 dB |
| 4–11 | 39.53–52.72 dB | 36.62–52.92 dB | 40.46–52.15 dB |
| Mean of 12 | 43.24 dB | 44.19 dB | 42.98 dB |

Ten of twelve seeds pass. Seeds 0 and 1 are under 35 dB and under the memory-efficient kernel's
distance, and above the cuDNN kernel's: one GPU's own image of seed 0 moves 30.3 dB with one kernel
swap and 44.2 dB with the other, and ring lands with the first. FP32 GEMM reductions leave seeds 0
and 1 unchanged on one GPU. One DiT forward (37 prompt tokens) differs from one GPU's by a relative
L1 of 1.62 × 10⁻² at t = 0.95 and 2.31 × 10⁻³ at t = 0.4, against 1.80 × 10⁻² and 1.99 × 10⁻³ on
the memory-efficient kernel and 1.83 × 10⁻² and 1.56 × 10⁻³ with FP32 reductions: 0.88× and 1.16×
the larger of the two.

| Shape, steps | One GPU | `--cp-mode ring` | `--cp-mode gather_kv` | `--cp-mode ulysses` |
|---|---|---|---|---|
| 1024×1024, 50 | 16.6 s | 12.6 s (1.32×) | 13.2 s (1.26×) | 14.1 s (1.18×) |

Medians of three requests after a warm-up, the four columns one after another on the same two
cards; Ulysses and gather-KV images were again bit-identical to one GPU's. Peak memory per card
is one GPU's (60.0 GiB on one GPU, 60.1 GiB with ring). Ring with `--torch-compile` was not run on
a GPU.

## Context parallelism for FLUX.1-dev

`difflet run --cp-degree 2 --cp-mode gather_kv` (or `ulysses`) runs one FLUX.1-dev image on two
GPUs under `torchrun`. In the 19 double-stream blocks each GPU carries half of the image tokens
(2048 of 4096 at 1024×1024) with the whole 512-token prompt; the 38 single-stream blocks split the
joint `[text ‖ image]` sequence evenly (2304 tokens each), so no prompt row is computed twice. Both
modes attend in one GPU's key order, and the rows are all-gathered before `norm_out`. Each card
keeps the whole model. Eager, BF16, torch 2.11.0+cu128, checkpoint revision
`3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`, two RTX PRO 6000 Server Edition cards on PCIe Gen5
with peer-to-peer access (no NVLink).

Accuracy, against one GPU at the same seed (28 steps, guidance 3.5, seeds 0–3, four prompts, one
asking for rendered text):

- 1024×1024: every image pixel- and PNG-byte-identical in both modes (8 of 8 requests).
- One DiT forward (timesteps 0.95 and 0.4): equal at double blocks 0, 1, 9 and 18, single blocks
  0, 19 and 37 and at the output, in both modes. Running `norm_out` and `proj_out` on half of the
  rows instead changes the output; FP32 GEMM reductions (Wan's CP setting) do not, in either mode.

The first run was not bit-identical (37.9–41.6 dB against one GPU, the same in both modes). The
projections from 12288 to 3072 features without a bias (the image stream's feed-forward output and
the single blocks' `proj_out_mlp`) rounded differently: for that GEMM cuBLAS picks one kernel at
one GPU's 4096 (or 4608) rows and another at a rank's 2048 (2304), and FP32 reductions do not change
the choice. Through cuBLASLt's bias epilogue it picks one GPU's kernel at both, so on a CP rank
those projections run with a zero bias. The text stream's projection, which runs on all 512 rows
on every rank, keeps the bias-free call.

| Shape, steps | One GPU | `--cp-mode gather_kv` | `--cp-mode ulysses` |
|---|---|---|---|
| 1024×1024, 28 | 8.9 s | 7.2 s (1.24×) | 7.4 s (1.20×) |
| 1024×1024, 28, `--torch-compile` | 7.2 s | 6.1 s (1.18×) | 6.3 s (1.14×) |

Each time is the median of three requests after a warm-up request. Compiled CP images are not
bit-identical to one GPU's compiled images (each rank compiles its blocks for its share of the
tokens): 41.0–44.4 dB.

One DiT forward takes 303.1 ms on one GPU, 242.1 ms with gather-KV and 251.0 ms with Ulysses. Half
of the rows take 64% of one GPU's GEMM time (118.7 of 184.3 ms); the kernel cuBLAS would choose at a
rank's rows for the 12288-to-3072 projections is faster (107 ms of GEMM time in all, 230.5 ms per
forward with gather-KV), but it does not give one GPU's result. NCCL moves about 14 GB/s each way between these cards, as for Qwen-Image.

### Ring

`--cp-mode ring` runs the double-stream blocks as Qwen-Image's ring does (each GPU's prompt and
image queries attend its own image keys and values, then the other GPU's, with the prompt's as one
more partial) and the single-stream blocks as a plain ring over the two halves of the joint
sequence. The partials merge in FP32 by their log-sum-exp after leaving SDPA's flash kernel in
BF16, so ring images are not bit-identical to one GPU's. The bar, as for Qwen-Image's ring: per
seed, PSNR against one GPU at or above one GPU's own distance from itself on SDPA's
memory-efficient kernel instead of flash, or with FP32 GEMM reductions (seeds 0–3); one DiT
forward no further from one GPU than those two. Same two cards, the controls on one of them;
1024×1024, 28 steps, guidance 3.5, the four prompts above cycled over seeds 0–11.

| Seed | Ring vs one GPU | Memory-efficient kernel | cuDNN kernel | FP32 GEMM reductions |
|---|---|---|---|---|
| 0 | 39.17 dB | 41.21 dB | 40.97 dB | 40.34 dB |
| 1 | 41.79 dB | 42.68 dB | 43.44 dB | 43.66 dB |
| 4 / 5 / 6 | 46.41 / 40.10 / 38.54 dB | 46.84 / 41.81 / 38.75 dB | 46.97 / 41.30 / 43.31 dB | |
| 2, 3, 7–11 | 39.87–46.59 dB | 33.25–47.56 dB | 31.70–41.70 dB | 38.38–39.53 dB (2, 3) |
| Mean of 12 | 42.76 dB | 42.02 dB | 40.20 dB | |

Seven of twelve seeds pass; seeds 0, 1, 4, 5 and 6 are 0.2–1.2 dB under the nearest control. Over
the twelve seeds ring is closer to one GPU on average than either kernel swap, and its farthest
image (38.5 dB) is closer than theirs (33.2 and 31.7 dB). One DiT forward differs from one GPU's by
a relative L1 of 5.66 × 10⁻³ at t = 0.95 and 6.05 × 10⁻³ at t = 0.4, against 4.82 × 10⁻³ and
5.29 × 10⁻³ on the memory-efficient kernel and 4.31 × 10⁻³ and 4.77 × 10⁻³ with FP32 reductions:
1.17× and 1.14× the larger of the two. A ring partial rounds to BF16 once more than one attention
call, and a double block merges three of them.

| Shape, steps | One GPU | `--cp-mode ring` | `--cp-mode gather_kv` | `--cp-mode ulysses` |
|---|---|---|---|---|
| 1024×1024, 28 | 8.9 s | 6.6 s (1.35×) | 7.1 s (1.25×) | 7.4 s (1.20×) |

Medians of three requests after a warm-up, the four columns one after another on the same two
cards; Ulysses and gather-KV images were again bit-identical to one GPU's. Peak memory per card is
one GPU's (37.5 GiB). Ring with `--torch-compile` was not run on a GPU.

## Fixed-cadence TeaCache for FLUX.1-dev

This section covers `--teacache-cadence N` for FLUX.1-dev, through `difflet run` and the Python API.

Setup:

- One RTX PRO 6000 card, torch 2.11.0+cu128.
- 1024×1024, 28 steps, guidance 3.5, eager unless noted.
- Each pair ran back to back on the same card with the same prompt, seed and settings:
  `--teacache-cadence 2` against no cache.

Inside `[5, steps − 5)`, every N-th step (every second step at cadence 2) skips the DiT. It reuses
the last full step's prediction plus its last residual instead.

| No cache → cadence 2 | Full / skipped | DiT time | Per full step | Peak memory | PSNR / mean abs per px |
|---|---|---|---|---|---|
| Eager, seeds 0–3 (one prompt each) | 19 / 9 | 12.8–13.1 → 8.8–8.9 s: 0.680–0.686× (0.679× expected) | 1.002–1.011× | 33.83 GiB both | 31.5–40.5 dB / 0.0040–0.0092 |
| `--torch-compile`, seed 0 | 19 / 9 | 11.4 → 7.7 s: 0.677× | 0.998× | 33.83 GiB both | 31.7 dB / 0.0090 |

**Schedule, time and memory.**

- Every request skipped exactly the controller's schedule: steps 6, 8, …, 22.
- The `[teacache] stats` line reports 19 full steps and 9 skipped.
- DiT time shrinks in proportion to the steps that run.
- A full step costs what it did without the cache, and peak memory does not change.

**Distance from the no-cache image.** PSNR is the 8-bit PSNR of the decoded image against the
no-cache run from the same seed. This is the measure the TPU v5e A/B used.

- The TPU A/B ran seed 42 with "a red fox at golden hour". It skipped the same nine steps for
  0.69×, at 40.7 dB and 0.0041 per px.
- Seed 2 here uses that prompt and gives 40.5 dB and 0.0040.
- The other three prompts give 40.1, 32.9 and 31.5 dB. Each image keeps its composition; the
  change is in small details. In the two furthest images, 1.0% and 0.6% of pixels move by more
  than 0.1.
- From the TPU run's exact starting noise (seed 42, drawn on the CPU), CUDA is at 32.0 dB.

I checked whether that gap comes from the cache by matching the TPU loop's precision on that seed:

| Change, each on top of the one before | Cadence 2 vs no cache |
|---|---|
| Extrapolate in fp32 | 32.1 dB |
| Carry the latents in fp32 between steps | 32.7 dB |
| Run T5 in fp32 | 31.7 dB |

Those precision changes alone move the no-cache image by 39.8–44.1 dB. The cache, its window and
the schedule are the same as on TPU. So the gap is how strongly this trajectory amplifies the
skipped steps' error on CUDA's numerics, not the cache.

**Parallel modes and refusals.**

- Under `--tp-degree 2`, with or without `--sp`, every rank skips the same steps. This was checked
  with two gloo ranks on the CPU.
- `--dp` with TeaCache and `serve --teacache-cadence` are refused on GPUs for every model.
- On this backend, FLUX.1-dev refuses `--teacache-speedup`, `--teacache-calibration` and
  `--teacache-online-delta` with a message naming the flag.

## Fixed-cadence TeaCache for Wan

`--teacache-cadence N` for Wan 2.2 T2V-A14B and Wan 2.1 T2V-14B (`difflet run` and the Python
API) on one RTX PRO 6000 Server Edition card, torch 2.11.0+cu128, eager unless noted. Each pair ran
one after the other on the same card with the same prompt, seed and settings, `--teacache-cadence 2`
against no cache. Inside `[5, steps − 5)` every N-th step (every second at cadence 2) reuses the
last full step's noise prediction plus its residual instead of running the DiT. On Wan 2.2 the
switch to the low-noise expert drops the cached residual, so the first skip after it (step 14 of
40) runs.

| 480×832, no cache → cadence 2 | Full / skipped | Denoise | Per full step | Peak memory | PSNR / cosine / mean abs per px |
|---|---|---|---|---|---|
| Wan 2.2, 9 frames, 40 steps, guidance 4.0 / 3.0, seeds 0–2 | 26 / 14 | 0.643–0.651× (0.650× expected) | 0.999–1.001× | 68.44 GiB both | 21.64–25.94 dB / 0.9553–0.9855 / 0.031–0.049 |
| Wan 2.1, 9 frames, 50 steps, guidance 5.0, seeds 0–2 | 30 / 20 | 0.600–0.602× (0.600×) | 0.998–1.002× | 41.74 GiB both | 19.89–22.37 dB / 0.9519–0.9736 / 0.044–0.063 |
| Wan 2.2 high-noise expert alone, 9 frames, 20 steps, guidance 1.0, seed 42 | 15 / 5 | 0.751× (0.750×) | 1.000× | 41.74 GiB both | 29.91 dB / 0.9897 / 0.0170 |
| Wan 2.2 `--torch-compile`, 9 frames, seed 0 | 26 / 14 | 0.649× | 0.998× | 68.44 GiB both | 26.33 dB / 0.9867 / 0.0296 |
| Wan 2.2, 81 frames, seed 0 | 26 / 14 | 392.3 → 254.6 s, 0.649× | 0.997× | 68.59 GiB both | 26.95 dB / 0.9853 / 0.0220 |

The steps that reach the DiT are exactly the controller's schedule in every request: 6, 8, 10, 12
and 16–34 even are skipped for Wan 2.2 at 40 steps, 6–44 even for Wan 2.1 at 50 steps and 6–14 even
at 20 steps. The denoise loop shrinks with the steps that run, a full step costs what it did without
the cache, and peak memory does not move. Wan 2.2's `[teacache] stats` line counts the low-noise
expert's steps only (17 full / 10 skipped at 40 steps), because the expert switch resets its
counters.

Distances are pixel frames in [0, 1] against the no-cache run from the same seed. The third row
repeats the TPU v5e A/B's setting (the high-noise expert alone through `enable_transformer_2=False`,
the same prompt, seed and steps). On TPU, cadence 2 skipped the same five steps for the same 0.75×,
at 31.3 dB and 0.0126 per px. At the model cards' settings the cache skips 14 of 40 and 20 of 50
steps under CFG. Wan's sampler carries that further, to 19.9–25.9 dB at 9 frames and 27.0 dB at
81, on the order of Wan's own bf16 noise floor (23.8–28.6 dB for Wan 2.2's seeds 0–2 above,
a mean of 21.3 dB over Wan 2.1's seeds 0–7 in the tensor-parallel section).

On two cards, `difflet run --teacache-cadence 2` (Wan 2.2, 9 frames, 40 steps, seed 0) gives
frames bit-identical to one card's with the cache under `--cfg-parallel` and under
`--cp-degree 2 --cp-mode ulysses`, and every rank prints the same step counts. `--tp-degree 2` skips
the same steps on both ranks; its frames differ from one card's by 0.026 per px on average, as TP2
is not bit-identical to one card without the cache either. `--dp` with TeaCache and
`serve --teacache-cadence` are refused on GPUs for every model; `--teacache-speedup`,
`--teacache-calibration` and `--teacache-online-delta` are refused for Wan on this backend with a
message naming the flag.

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

`--teacache-cadence 2` on one RTX PRO 6000 skips exactly the scheduled steps in both profiles,
eager and compiled: 15 of 40 at 512x768x121 (0.625× transformer time, 43.4 s instead of 69.1 s
per request) and 5 of 20 at 480x704x49 (0.750×, as on TPU), with the same time per call and
memory. At the TPU A/B's setting the video lands 38.2 dB from the no-cache one (TPU: 37.9 dB); at
40 steps and guidance 4 it lands 18.0-28.8 dB away, further than BF16 rounding moves it. See
the [LTX-2 guide](ltx2-cuda.md#fixed-cadence-teacache).
