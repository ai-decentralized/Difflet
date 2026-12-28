<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/difflet-logo-white.svg">
  <img alt="Difflet" src="docs/assets/difflet-logo-black.svg" width="260">
</picture>
</div>

# 
**Run diffusion transformers on NVIDIA GPUs, AWS Trainium and (experimentally) Cloud TPU: FLUX, Qwen-Image, Wan, HunyuanVideo, LTX-2 and MiniMax-H3 (video with audio), from one CLI, one Python API, and one OpenAI-compatible server.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-pre--alpha-orange.svg)
![CUDA](https://img.shields.io/badge/CUDA-12.8%2B-76B900.svg)
![Neuron](https://img.shields.io/badge/Neuron-neuronx--cc%202.26-232F3E.svg)

```bash
DIFFLET_BACKEND=cuda difflet run --model-id black-forest-labs/FLUX.1-dev \
  --prompt "a photorealistic cat sitting in a sunlit garden" --output cat.png
```

On an NVIDIA GPU, that one command downloads the weights, loads the model onto the card, and
writes a 1024×1024 image. There is no compile step. On Trainium, drop `DIFFLET_BACKEND` and add
`--tp-degree 4`: the first run AOT-compiles the model for four NeuronCores and caches the
artifact, and later runs skip straight to load and denoise.

[Latest news](#latest-news) · [Hardware](#hardware-support) · [Models](#supported-models) · [Feature support](#feature-support) ·
[Quick start](#quick-start) · [Choose a topology](#choose-a-topology) · [Serving](#serving) ·
[Go further](#go-further) · [CLI reference](#cli-reference) · [Troubleshooting](#troubleshooting) ·
[Developer guide](DEVELOPER.md)

## Latest News
- [2026-11-02] **HunyuanVideo 1.5 generates video end to end on Trainium.** The 480p text-to-video model runs on both the AOT and the native backend with true CFG, TP, CFG-parallel, SP, CP (Ulysses, all-gather), DP, JSONL batching and TeaCache, at the default 480×848×121 shape; the VAE decodes on the host by default. See the [AOT verification](docs/verification/hv15-aot-evidence.md).
- [2026-10-31] **The CUDA backend grows into a shared GPU platform.** Every GPU model now goes through one application, serving and CLI path, with data parallelism (`--dp`, `serve --dp-degree`; two replicas on 2 × A100, output identical to one card), CFG-parallel Wan 2.2 on two GPUs, `--torch-compile`, and experimental single-GPU HunyuanVideo. See the [GPU backend results](docs/verification/gpu-backend-results.md).
- [2026-10-29] **Difflet runs on Trainium through native PyTorch.** The new `neuron` backend executes models with torch-neuronx, eagerly or through `torch.compile`, without ahead-of-time tracing, for all seven Trainium models (FLUX.1-dev, Qwen-Image, Wan 2.1/2.2, HunyuanVideo 1.0/1.5, LTX-2) with TP, SP, CP, CFG-parallel and DP layouts, on Trainium2 and Trainium3. See the [native backend results](docs/verification/neuron-backend-results.md).
- [2026-09-30] **MiniMax-H3 text-to-video with audio is verified on Trainium2.** The four-stage CLI generated a 256×448, 124-frame MP4 with stereo audio on `trn2.3xlarge` using TP4. See the [end-to-end verification](docs/design/minimax_h3/01_e2e_reverification_2026-09-30.md).
- [2026-09-10] **First public release.**

## What Difflet does

Difflet handles the full lifecycle of a diffusion model: model download, compilation where the
hardware needs it, a content-addressed artifact cache, and multi-device execution. Model code
is written once against a backend-neutral op surface (`difflet.ops`), and each accelerator
supplies its own implementation:

- **NVIDIA GPUs**: eager PyTorch on one GPU per model copy, with optional `--torch-compile`.
- **Trainium**: ahead-of-time (AOT) compilation and SPMD execution across NeuronCores. Text
  encoders, the DiT backbone, and the VAE all run on device for the supported models, with no
  CPU fallbacks in the hot path.
- **Cloud TPU** (experimental): tensor-parallel serving across TPU chips.

See [Hardware support](#hardware-support) for what each backend runs today.

Three entry points share one engine:

- **`difflet` CLI** — `run` for one-shot generation, or `download → compile → generate` staged.
- **`difflet serve`** — a resident, OpenAI-compatible HTTP server for image and video models.
- **`DiffletPipeline`** — a Python API that mirrors `diffusers`.

## Hardware support

| Backend | `DIFFLET_BACKEND` | Status | Models | Parallelism | Details |
|---|---|---|---|---|---|
| NVIDIA GPUs | `cuda` | ✅ Supported (subset) | FLUX.1-dev, Qwen-Image, Wan 2.1/2.2, HunyuanVideo 1.0/1.5, LTX-2, MiniMax-H3 | DP, CFG-parallel (Wan, LTX-2, HunyuanVideo 1.5), CP (Wan, HunyuanVideo 1.0/1.5, Qwen-Image, FLUX.1-dev), TP and SP (FLUX.1-dev, Qwen-Image, Wan, HunyuanVideo 1.0/1.5), TP (LTX-2, MiniMax-H3) | [GPU features](#nvidia-gpus) |
| AWS Trainium2 (AOT) | `trainium` | ✅ Supported | All [supported models](#supported-models) | TP, CP, SP, CFG-parallel, DP | [Trainium features](#trainium) |
| AWS Trainium2 / Trainium3 (native PyTorch) | `neuron` | ✅ Supported | FLUX.1-dev, Qwen-Image, Wan 2.1/2.2, HunyuanVideo 1.0/1.5, LTX-2 | TP, CP, SP, CFG-parallel, DP; FP8 (`--quant mxfp8`) on Trainium3 | [Native backend results](docs/verification/neuron-backend-results.md) |
| Cloud TPU | `tpu` | 🧪 Experimental | FLUX.1-dev, Qwen-Image, Wan, HunyuanVideo, LTX-2 (`difflet serve` and the benchmark runners) | TP | [v5e benchmarks](benchmark/v5e/RESULTS.md) |
| Furiosa RNGD | `furiosa` | 🧪 Experimental | MiniMax-H3 text-to-video | TP, DP | [RNGD features](#furiosa-rngd) |
| AMD ROCm | `rocm` | Planned | — | — | — |

Without `DIFFLET_BACKEND` (or `--backend`), Difflet picks the backend it detects on the host. It
checks the native Neuron stack (`torch_neuronx` without `torch_xla`), then Trainium (AOT), then
TPU, then CUDA, then ROCm, which only matters on a host with more than one accelerator. With
no accelerator detected it falls back to `trainium`, so on a GPU host whose torch build lacks
CUDA, set `DIFFLET_BACKEND=cuda` to get a clear error instead of a Neuron import failure.
A CPU reference backend (`cpu`) exists for numerical tests and CI. It is not meant for
generation.

On Cloud TPU the runtime is TorchTPU (`torch_tpu`), one process per chip, eager or `torch.compile`.
Probe-free TeaCache (`--teacache-cadence` / `--teacache-online-delta`) works in serving there.
`difflet compile/generate/run` and the Python API do not run on TPU.

## Supported models

| Model | Type | Default shape | Notes |
|---|---|---|---|
| [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | Text-to-image | 1024×1024 | Single-process |
| [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | Text-to-image | 1024×1024 | 3-stage (text → generate → vae) |
| [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) | Text-to-video | 480×832×9 | 2-stage (transformer → vae); true CFG |
| [Wan-AI/Wan2.1-T2V-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) | Text-to-video | 480×832×9 | Same runtime as Wan 2.2 |
| [hunyuanvideo-community/HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) | Text-to-video | 320×512×61 | 3-stage (clip → llama → generate) |
| [hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v) | Text-to-video | 480×848×121 | 3-stage (encode → transformer → vae); true CFG (6.0), default `--tp-degree 2 --cfg-parallel`; on Trainium the VAE decodes on the host ¹⁶ |
| [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) | Text-to-video | 512×768×121 | Single-process; TP only; exports `.mp4` |
| [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | Text-to-video with audio | 768×1344×124 ⚠️ ¹³ | Verified at **256×448×124**; TP4; 4-stage CLI (text → generate → video_vae → audio_vae); `.mp4` with stereo audio |

## Feature support

Which features each model supports today. ✅ = supported · ⚠️ = supported with a caveat
(see note) · ❌ = not supported · — = not applicable.

**Feature legend**

- **TP** — tensor parallelism (`--tp-degree`). Splits each layer across devices (NeuronCores on Trainium).
- **CP — all-gather** — context parallelism with gather-KV attention (`--cp-degree N --cp-mode gather_kv`, the default). Splits the sequence across ranks. With `--attention const-max` the gather-KV const-max kernel does the all-gather inside the kernel (Wan, HunyuanVideo, HunyuanVideo 1.5, Qwen-Image).
- **CP — ring** — context parallelism with ring attention (`--cp-degree N --cp-mode ring`). Lower memory than all-gather for long sequences. On `--backend neuron` it runs the const-max ring kernels up to 16,384 rows per rank and the permute loop above that. Within one instance at CP ≤ 4, gather-KV with const-max attention measured faster for Qwen-Image and HunyuanVideo 1.5 (by ~9% on Trn3); ring was within 2% for Wan 2.2.
- **CP — ulysses** — context parallelism with head-sharded attention (`--cp-mode ulysses`). Needs the model's head count divisible by `tp_degree × cp_degree`.
- **SP** — Megatron-style sequence parallelism (`--sp`). Shards the norm/modulation/residual regions along the sequence axis across the existing tensor-parallel group; `world_size` is unchanged. Mutually exclusive with `--cp-degree > 1`.
- **CFG-parallel** — splits the conditional/unconditional CFG passes across 2 data-parallel ranks (`--cfg-parallel`). Only meaningful for true two-pass classifier-free guidance, not working for distilled guidance. `difflet serve` runs it on the native neuron backend for Wan 2.1 and LTX-2 (e.g. `--tp-degree 2 --cfg-parallel`, one device).
- **DP** — data-parallel replicas (`--dp N`). A router spawns N full model copies on disjoint core ranges or GPUs and distributes requests across them; use `--mode throughput` or `--mode mixed` for a preset.
- **CLI generation** — generate media with `difflet run` or `download → compile → generate`. MiniMax-H3 exports video and stereo audio together in one MP4.
- **Multi-shape compile** — one bucketed artifact covering several request shapes (`--shapes 320x512x61,320x512x33`), sharing a single weight copy on device. `difflet serve --shapes` serves all of them from one resident worker.
- **TeaCache (adaptive)** — calibration-driven step-skipping (`--teacache-speedup` / `--teacache-online-delta`, with `--teacache-calibration`).
- **TeaCache (fixed cadence)** — blind skip-every-N-steps (`--teacache-cadence N`, no calibration needed).
- **Serving** — resident `difflet serve` worker. Image models answer `/v1/chat/completions`; video models answer the [Videos API](docs/serving/videos_api.md).
- **Batch (JSONL)** — `--requests FILE` runs one request per line (prompt, output, seed, optional negative prompt, guidance scale, steps) through one loaded model.

### NVIDIA GPUs

`DIFFLET_BACKEND=cuda`. Each model copy runs on one GPU at tp=1 (FLUX.1-dev, Qwen-Image, Wan,
HunyuanVideo 1.0/1.5, LTX-2 and MiniMax-H3 also across GPUs with `--tp-degree`), with no
ahead-of-time compile step. Hardware coverage includes RTX PRO 6000 Blackwell (96 GB), A100 80 GB
and B200 180GB; see the
per-model limits below.

| Model | CLI generation | Serving | `--torch-compile` | TeaCache (fixed cadence) | DP | CFG-parallel | TP / CP / SP | Multi-shape |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX.1-dev | ✅ image | ✅ image | ✅ | ✅ | ✅ ² | — ¹ | TP, SP ✅ ¹⁴, CP ✅ ¹³ | ❌ |
| Qwen-Image | ✅ image | ✅ image ³ | ✅ | ✅ | ✅ | — ⁴ | TP, SP ✅ ¹⁴, CP ✅ ¹³ | ❌ |
| Wan 2.2 | ✅ video | ✅ video | ✅ | ✅ | ✅ ⁵ | ✅ ⁶ | TP, SP ✅ ¹⁴, CP ✅ ¹³ | ❌ |
| Wan 2.1 ¹¹ | ✅ video | ✅ video | ✅ | ✅ | ✅ ⁵ | ✅ ⁶ | TP, SP ✅ ¹⁴, CP ✅ ¹³ | ❌ |
| HunyuanVideo (original) | ✅ video ⁷ | ✅ video ⁷ | ✅ ⁷ | ✅ | ✅ ⁵ | — ¹ | TP, SP ✅ ¹⁵, CP ✅ ¹³ | ❌ |
| LTX-2 | ✅ video ⁸ | ✅ video ⁸ | ✅ ⁸ | ✅ ⁸ | ✅ ⁵ | ✅ ¹² | TP ✅ ¹⁷ | ❌ |
| HunyuanVideo 1.5 | ✅ video ⁹ | ✅ video ⁹ | ✅ ⁹ | ✅ | ✅ ⁵ | ✅ ⁶ | CP ✅ ¹³, TP, SP ✅ ¹⁶ | ❌ |
| MiniMax-H3 | ✅ video + audio ¹⁰ | ✅ video + audio ¹⁰ | ✅ | ❌ | ✅ ⁵ | — ¹⁰ | TP ✅ ¹⁸ | ❌ |

An option the GPU backend does not support is refused with a message naming it, not ignored.
TeaCache (adaptive), TAEF1, and `--host-vae` are refused on GPUs for these models.

1. Guidance-distilled model (the guidance scale is baked into the timestep embedding), so there
   is no second CFG branch to split.
2. Two replicas verified on 2 × A100 (`--dp 2 --requests` and `serve --dp-degree 2`), with
   output byte-identical to one card.
3. `difflet serve` runs one request at a time. Concurrent requests queue in arrival order, up
   to `--max-queued-requests` (default 8; beyond that `429`), and each is bounded, wait
   included, by `--request-timeout` (default 300 s). Use `serve --dp-degree N` to run N at once.
4. Qwen-Image runs one transformer pass per step, so there is no CFG branch to split.
5. `--dp N --requests` and `serve --dp-degree N` work, with frames bit-identical to one GPU.
   `serve --dp-degree N` runs N video jobs at once, one per GPU: with two replicas on two H200
   141 GB (MiniMax-H3: two B200 180 GB), four concurrent requests finished 1.91–1.99× faster
   than on one card. `--dp 2 --requests` was measured for HunyuanVideo (original), HunyuanVideo
   1.5 and LTX-2 on two H200 141 GB, and for MiniMax-H3 on two B200 180 GB.
6. Two GPUs under `torchrun`, `difflet run` only. Output is bit-identical to one GPU.
7. Single-GPU BF16 support for `hunyuanvideo-community/HunyuanVideo`.
   Eager and compiled Python, CLI and HTTP generation were verified at 320×512×61,
   50 steps on a 96 GB GPU. With `--torch-compile` the output is bit-identical to stock
   Diffusers' eager output, 7% faster than eager. See the [HunyuanVideo CUDA guide](docs/verification/hunyuanvideo-cuda.md)
   for usage, accuracy and benchmark limits. HunyuanVideo 1.5 is a separate model.
8. LTX-2 single-GPU BF16 Python audiovisual generation passes eager/compiled correctness
   and performance checks on B200. The CLI and HTTP server return video without the audio
   track; in eager mode on an RTX PRO 6000 their MP4s matched the Python video at 27.2 dB and
   31.7 dB PSNR, and with `--torch-compile` their output is identical to compiled Python's.
   The opt-in profile requires explicit TP=1 and a pre-CUDA startup setting; see
   the [LTX-2 CUDA guide](docs/verification/ltx2-cuda.md). `--teacache-cadence 2` skips 15
   of the default 40 steps (0.63× transformer time); at guidance 4 the video moves further
   than BF16 rounding moves it.
9. Single-GPU BF16 text-to-video for
   `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v`, separate from the Trainium
   HunyuanVideo 1.5 path. Classifier-free guidance runs both branches in sequence on one GPU,
   or one per GPU with `--cfg-parallel`: on two RTX PRO 6000 a 480×848×121 video finishes
   1.94× faster.
   On one RTX PRO 6000, eager and compiled output meet a relative accuracy bar against
   vLLM-Omni and warm latency is within 10% of it; see the
   [HunyuanVideo 1.5 CUDA guide](docs/verification/hunyuanvideo15-cuda.md).
10. Single-GPU BF16 text-to-video and first-frame image-to-video (`--first-frame`, a
   `first_frame` upload) with a stereo audio track, for `MiniMaxAI/MiniMax-H3`; on one GPU every
   component stays on a 180 GB-class card such as a B200, and with `--tp-degree 4` H3 runs on
   four 96 GB cards (note 18). The checkpoint is
   guidance-distilled: one transformer pass per step, so there is no CFG branch to split. On
   one B200, I2VA passes vLLM-Omni's own acceptance test, eager and compiled, at vLLM-Omni's
   warm speed; see the [MiniMax-H3 CUDA guide](docs/verification/minimax-h3-cuda.md).
11. `Wan-AI/Wan2.1-T2V-14B-Diffusers`, single-GPU BF16 text-to-video on the same runtime as
   Wan 2.2 with its one transformer. The defaults are Wan 2.2's (40 steps, guidance 4.0); Wan
   2.1's model card uses `--steps 50 --guidance-scale 5.0`. It has no second denoising stage,
   so `--guidance-scale-2` and a served `guidance_scale_2` are refused.
12. Two GPUs under `torchrun`, `difflet run` only. Each GPU runs its guidance branch at batch 1,
   while one GPU runs the pair as one batch of 2, and BF16 rounds differently at the two batch
   sizes: frames come out 24.9 to 44.6 dB PSNR from one GPU's, and bit-identical to one GPU
   running the pair at batch 1. On two RTX PRO 6000 96 GB, a 512×768×121 video finishes 1.96×
   faster; see the [LTX-2 CUDA guide](docs/verification/ltx2-cuda.md).
13. Context parallelism: `--cp-degree 2 --cp-mode ulysses` (or `gather_kv` or `ring`) splits one
   request's sequence across two GPUs under `torchrun`, `difflet run` only; CP together with
   `--cfg-parallel` is refused. On two RTX PRO 6000s over PCIe, Ulysses and gather-KV frames and
   images are bit-identical to one GPU; Wan 2.2 at 480×832×81 runs 1.83× faster than on one card,
   HunyuanVideo 1.5 at 480×848×121 1.65× faster, HunyuanVideo at 320×512×61 1.68× faster,
   Qwen-Image 1.27× faster at 1024×1024 and 1.42× at 928×1664, and FLUX.1-dev 1.24× faster at
   1024×1024 (`gather_kv`, the faster mode for both image models). Ring runs Wan 2.2 1.89×,
   HunyuanVideo 1.5 1.78×, HunyuanVideo 2.28×, Qwen-Image 1.32× and FLUX.1-dev 1.35× faster (the
   image models at 1024×1024). Ring is not bit-identical to one GPU: most seeds differ from one
   GPU's output by about as much as one GPU's do when it swaps its SDPA attention kernel, and some
   seeds fall below that, by up to 3.5 dB on HunyuanVideo; the
   [GPU results](docs/verification/gpu-backend-results.md) and each model's guide list them per seed.
14. Tensor parallelism: `--tp-degree 2` (or 4, 8) shards FLUX.1-dev's DiT across GPUs under
   `torchrun`, and `--sp` adds Megatron sequence parallelism inside the TP group; `difflet run`
   only. On RTX PRO 6000s over PCIe, output passes the gate relative to diffusers' own bf16 noise
   floor over eight seeds, a 1024² request runs 1.29× faster on two cards than on one (1.44× on four), and
   each card holds 22.8 GiB instead of 33.8 GiB. Wan 2.2 and 2.1 run it the same way, both Wan 2.2
   experts sharded; TP runs alone, and with `--cfg-parallel` or `--cp-degree > 1` it is refused. On two
   RTX PRO 6000s, TP2 and TP2 with `--sp` give the same frames, which pass the same gate against one
   GPU's bf16 noise floor, and a Wan 2.2 480×832×81 request runs 1.38× faster than on one card, with
   46.5 GiB per card instead of 72.1 GiB. Qwen-Image runs it the same way: on two RTX PRO
   6000s its DiT forward is as close to diffusers in fp32 as one GPU's, a request runs 1.15× faster
   at 1024² (1.24× at 928×1664) and each card holds 38.9 GiB instead of 57.9 GiB. With `--sp` a
   prompt whose token count the TP degree does not divide keeps a masked padding row, which costs
   the attention its flash kernel (0.95× of one card at 1024², 1.07× without the row).
15. Tensor parallelism: `--tp-degree 2` (4 and 8 also divide its 24 heads; measured at 2) shards
   HunyuanVideo's DiT across GPUs under `torchrun`, and `--sp` adds sequence parallelism inside the TP
   group; `difflet run` only. On two RTX PRO 6000s over PCIe, output passes the gate relative to
   diffusers' own bf16 noise floor over eight seeds, a 320×512×61 request runs 1.57× faster than on
   one card, and each card holds 43 GiB instead of 55 GiB.
16. Tensor parallelism: `--tp-degree 2` (or 4, 8) shards HunyuanVideo 1.5's DiT across GPUs under
   `torchrun`, `--sp` adds sequence parallelism inside the TP group (each latent frame's tokens
   must divide by the degree: 320×512 at 2 or 4, 480×848 at 2), and `--tp-degree 2 --cfg-parallel`
   runs each guidance branch on its own two GPUs; `difflet run` only. On RTX PRO 6000s over PCIe,
   output passes the gate relative to one GPU's own bf16 noise floor (eight seeds at 320×512×61, two
   at 480×848×121), a 480×848×121 video runs 1.44× faster on two cards than on one (2.76× on four
   with `--cfg-parallel`), and the DiT's weights take 7.9 GiB per card instead of 15.5 GiB; at
   320×512×61 TP saves little time.
17. Tensor parallelism: `--tp-degree 2` (or 4, 8) shards both of LTX-2's streams across GPUs under
   `torchrun`, and `--tp-degree 2 --cfg-parallel` runs each guidance branch on its own two GPUs;
   `difflet run` only, default profile. As on Trainium, the gate is one transformer forward: its
   error against an FP32 reference stays within 1.02× of one GPU's BF16 error (1.08× for the audio
   with `--cfg-parallel`). After 40 guided steps a 512×768×121 video lands 22.5 to 45.3 dB from one
   GPU's (note 12's scale), on some seeds up to 4.3 dB further than note 12's. On RTX PRO 6000s over PCIe
   it is not faster at that shape (71.6 s on two cards, 69.3 s on one); each card holds 56.6 GiB
   instead of 73.9 GiB (48.0 GiB on four). See the [LTX-2 CUDA guide](docs/verification/ltx2-cuda.md).
18. Tensor parallelism for MiniMax-H3: `--tp-degree 4` (or 2, 8) splits the transformer across GPUs
   under `torchrun` as Trainium's TP4 does, and the text encoder by layers, so its output is one
   GPU's bit for bit; `difflet run` only, with `--sp`, `--cp-degree` and `--cfg-parallel` refused.
   On four RTX PRO 6000s over PCIe, a 1344×768, 192-frame I2VA request runs 2.50× faster than on one
   such card loading H3's components one at a time (H3 does not fit one whole), with 60.9 GiB per
   card. Its video passes the gate relative to one GPU's bf16 noise floor; its audio passes the
   per-seed gate and misses the mean gate by 2.2 dB over three seeds. See the
   [MiniMax-H3 CUDA guide](docs/verification/minimax-h3-cuda.md#tensor-parallelism).

Measured timings against stock diffusers, and the full pass/limit matrix, are in
[docs/verification/gpu-backend-results.md](docs/verification/gpu-backend-results.md).

### Trainium

**Parallelism**

| Model | TP | CP — all-gather | CP — ring | CP — ulysses | SP | CFG-parallel | DP |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX.1-dev | ✅ | ✅ | ✅ | ✅ | ✅ | — ⁹ | ✅ |
| Qwen-Image | ✅ | ✅ | ✅ | ✅ | ✅ | — ⁹ | ✅ |
| Wan 2.2 / 2.1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| HunyuanVideo | ✅ | ⚠️ ¹⁰ | ⚠️ ¹⁴ | ✅ | ✅ | — ⁹ | ⚠️ ¹¹ |
| HunyuanVideo 1.5 | ✅ | ✅ | ⚠️ ¹⁴ | ✅ | ⚠️ ¹⁵ | ✅ | ✅ |
| LTX-2 | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | ✅ |
| MiniMax-H3 | ✅ TP4 | ❌ | ❌ | ❌ | ❌ | — ⁹ | ❌ |

**Runtime features**

| Model | CLI generation | Multi-shape compile | TeaCache (adaptive) | TeaCache (fixed cadence) | Serving | Batch (JSONL) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| FLUX.1-dev | ✅ image | ✅ | ✅ | ✅ | ✅ image | ✅ |
| Qwen-Image | ✅ image | ✅ | ✅ | ✅ | ✅ image | ✅ |
| Wan 2.2 / 2.1 | ✅ video | ✅ | ✅ | ✅ | ✅ video ¹² | ✅ |
| HunyuanVideo | ✅ video | ✅ | ✅ | ✅ | ✅ video | ✅ |
| HunyuanVideo 1.5 | ⚠️ video ¹⁶ | ❌ | ⚠️ ¹⁷ | ✅ | ✅ video ¹⁸ | ✅ |
| LTX-2 | ✅ video | ❌ | ✅ | ✅ | ✅ video | ✅ |
| MiniMax-H3 | ✅ video + stereo audio | ❌ | ❌ | ❌ | ❌ | ❌ |

**FP8 on Trainium3** (PyTorch-native `neuron` backend, `--quant mxfp8`): Qwen-Image's DiT
runs its attention q/k/v and MLP linears in OCP MXFP8 through nkilib's `matmul_mxfp8` NKI kernel,
no calibration needed. Measured on trn3.48xlarge at tp4, 1024×1024: DiT step 239 ms against
299 ms in bf16 (0.80×); against the bf16 image, PSNR 26.8–39.2 dB over 4 prompts × 3 seeds
(mean 32.5), SSIM 0.955–0.990, LPIPS 0.014–0.092 (bf16-vs-bf16 at another TP degree: 39–46 dB);
against diffusers fp32 on the CPU the MXFP8 image of the cat is 37.4 dB, 1.0 dB closer than the
bf16 image's 36.3 (evidence section 10); and the DiT weights at 60% of their bf16 bytes. FLUX.1-dev takes the same flag, its single-stream output projection quantized as its
attention and MLP halves: 183 ms against 222 ms in bf16 at tp4, 1024×1024, 50 steps (0.82×),
deterministic (at 28 steps 34.7 dB from bf16; at 50 steps the sample drifts in composition, as
bf16 at another TP degree does; against diffusers fp32 on the CPU the one reference image is
21.3 dB from MXFP8 and 23.4 dB from bf16, a 2.1 dB gap that one image of this sampler cannot
resolve, evidence section 10). LTX-2 (video,
audio stream kept bf16) takes it as well: at tp4, 512×768×121, 50 steps the DiT step is 966 ms
against 1284 ms in bf16 (0.75×), deterministic, with the quantized DiT at 64% of its bf16 bytes;
against the bf16 clip PSNR 22.5 dB / SSIM 0.83 / LPIPS 0.078 (bf16-vs-bf16 at another TP degree:
25.9 dB / 0.91 / 0.040), and against diffusers fp32 on the CPU both clips are far off at 121
frames (MXFP8 16.8 dB, bf16 16.6 dB), MXFP8 no further than bf16 (evidence section 10). Wan 2.1 (the text cross-attention's
q/k/v and the FFN; the self-attention q/k/v stay bf16) is 0.89× at 480×832×9 (393 ms against
440) and 0.98× at 480×832×81 (4956 ms against 5053, measured before bf16 Wan's rotary went back
to the bit-reproducible stride-2 law), with per-rank DiT weights of 5.36 GB against 7.50; over
4 prompts × 3 seeds at 9 frames it is 32.1 dB / SSIM 0.934 / LPIPS 0.042 from the bf16 clip
(bf16-vs-bf16 at another TP degree: 37 dB on one clip); against diffusers fp32 on the CPU at 9
frames it is 33.7 dB / SSIM 0.947 where bf16 is 36.1 dB / 0.952, 2.4 dB further (81 frames not
referenced; evidence section 10). Wan 2.2-A14B takes the same spec with `--dual-expert`, both experts
quantized: 0.89× at 9 frames (392 ms against 440) and 0.98× at 81, 29.0 dB / SSIM 0.895 / LPIPS
0.084 over the same 12 clips and, against CPU fp32 at 9 frames, 33.5 dB where bf16 is 36.4 dB
(2.9 dB further), both experts resident at 10.7 GB per rank instead of 15.0. At the publishers'
settings (480×832×81 with CFG and the model cards' negative prompts: Wan 2.1 5.0 at 50 steps,
Wan 2.2 4.0 / 3.0 at 40) both run 0.98× (9.96 s against 10.14–10.15 s per step) with peak HBM per rank
0.93× / 0.89×; Wan 2.1's clip is 15.1 dB from bf16 against 22.7 dB between two bf16 runs at
different TP degrees, failing the device screen (Wan 2.2: 14.3 against 14.8 dB, passing). Their
faster compile and cold start under `--quant` (0.63–0.75×) come from the NKI trace cache the flag
turned on (now the default), not from MXFP8: bf16 Wan 2.1 with `DIFFLET_NKI_TRACE_CACHE=1`
compiles in 541 s instead of 958 and starts cold in 653 s instead of 997, against which MXFP8 is
1.21× compile and 1.01× cold (Wan 2.2 shows the same warmup split; evidence section 12).
Quantizing the self-attention q/k/v as well (a `DIFFLET_QUANT_TARGETS` override; their q/k are
then reordered per head at load so that the rotary turns contiguous halves: 8.05 ms per tp4
block against 10.67 in bf16) makes the step 0.76–0.77× at 9 frames and 0.93–0.94× at 81, but
with both Wan 2.2 experts it put the 12 clips 1.44 dB / SSIM 0.034 further from bf16 (27.6
against 29.0 dB), past the default rule, so the default leaves them bf16. HunyuanVideo (the dual-stream text q/k/v and both MLPs, the single-stream `proj_mlp` and
`proj_out`, the latter quantized as its attention and MLP halves; the image-token q/k/v stay bf16,
measured too far from bf16 quantized) is 0.96× at tp4, 320×512×61, 50 steps (635 ms against 660)
and 0.97× at 544×960×129 (17.97 s against 18.49 s per step), deterministic, with the quantized DiT
at 18 GB for 24 GB of bf16; against the bf16 clip 31.1 dB / SSIM 0.938 / LPIPS 0.050 at
320×512×61 (bf16-vs-bf16 at another TP degree: 36.6 dB) and 26.5 dB at 544×960×129; against
diffusers fp32 on the CPU at 320×512×61 both clips are far off (MXFP8 20.6 dB, bf16 20.8 dB),
MXFP8 0.2 dB further (544×960×129 not referenced; evidence section 10). With `--sp` its MXFP8 step is 1.92× the bf16
SP step (see below; the dual block's rotary runs as element-wise DMAs, although in the default
its q/k come from the bf16 image projections; the cause is open); CP2 and `--dp 2` run as at tp4
(`--dp 2` when its replicas may start at core 0: the router ignores an inherited
`NEURON_RT_VISIBLE_CORES`, an open item on `main`). HunyuanVideo-1.5 has **no MXFP8 default**
(the user's decision, 2026-11-09, on the numbers below): `--quant mxfp8` is refused unless
`DIFFLET_QUANT_TARGETS` names the layers, from the four measured groups in
`difflet/quant/targets.py` (`HUNYUAN_VIDEO_15_GROUPS`). The former default, the dual-stream
blocks' image q/k/v and image MLP, is
`DIFFLET_QUANT_TARGETS='transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v);transformer_blocks\.\d+\.ff\.net\.(0\.proj|2)'`
(the text stream's q/k/v and MLP stay bf16 in it: with the image and text q/k/v both quantized
the step is 2.7× bf16's at 480×848×9, and 2.10× at 121 frames with every group):
at tp2 × CFG2, 480×848×121, 50 steps its step is 1.011× bf16's (10.03 s against 9.92 s, one
generate on the tree that reverted phase D's HunyuanVideo-1.5 rotary op D4; the set was
chosen with D4, at 1.007×: 10.31 s against 10.24 s, deterministic), with the DiT weights at
6.97 GiB per rank against 7.80 but no lower peak HBM (with D4 17.66 against 17.56 GiB: the
runtime's scratchpad grows by what the weights save; without it the set peaks at 18.14 GiB,
bf16 not measured), and with CP2 (`--tp-degree 2 --cfg-parallel --cp-degree 2`, 8 cores, with
D4) it is 1.7–1.8× slower than bf16; against the bf16 clip 12.6 dB / SSIM 0.183 (with D4
12.8 dB / SSIM 0.190), where two bf16 runs at different TP degrees are 15.9 dB / 0.312 apart (at
121 frames the clip with every group quantized differs from bf16's in composition; the
evidence's montage does not show this set's); against diffusers fp32 on the CPU at
480×848×9 its clip is 17.4 dB / SSIM 0.446 where bf16's is 24.9 dB / 0.846, 7.5 dB
further (the image MLP alone: 20.2 dB, 4.7 dB further; the image q/k/v alone: 18.1 dB; evidence
section 10). At 121 frames that set gains neither speed nor peak HBM, hence no default
([issue #145](https://github.com/ai-decentralized/Difflet/issues/145)); a rerun on a second trn3
reproduced both clips bit for bit at 1.01× (evidence section 12).
**Do not combine `--quant mxfp8` with `--sp`.** Measured on HunyuanVideo (tp4, 320×512×61):
1263.8 ms per step against 659.4 ms for bf16 with SP (1.92×); SP with MXFP8 has not been measured
on the other models. Use the model's default layout or CP2 instead, as measured: HunyuanVideo
`--tp-degree 4 --cp-degree 2 --cp-mode gather_kv`, HunyuanVideo-1.5
`--tp-degree 2 --cfg-parallel --cp-degree 2` (8 cores each; for HunyuanVideo-1.5, CP2 with
MXFP8 is itself 1.7–1.8× bf16's, above).
Refused on the AoT `trainium` backend, on
trn2, for the other models and, for HunyuanVideo-1.5, without `DIFFLET_QUANT_TARGETS`;
see [docs/cli-staged-commands.md](docs/cli-staged-commands.md#qwen-image-in-fp8-pytorch-native-neuron-backend-trainium3-only)
and the evidence in
[docs/verification/2026-10-31-qwen-image-fp8-native-trn3.md](docs/verification/2026-10-31-qwen-image-fp8-native-trn3.md)
(Qwen-Image, FLUX) and
[docs/verification/2026-11-07-mxfp8-video-models.md](docs/verification/2026-11-07-mxfp8-video-models.md)
(LTX-2, Wan 2.1, Wan 2.2-A14B, HunyuanVideo, HunyuanVideo-1.5; its section 10 is the CPU fp32
reference for all seven models).

**Notes**

9. Guidance-distilled model (single forward pass with the guidance scale baked into the timestep embedding) — there is no second CFG branch to split.
10. `tp2 cp2` with gather-KV hits a `neuronx-cc` internal error (`NCC_INLA001` / `NCC_IBIR243`) on the CP-degree-2 DiT graph; ulysses CP and `tp4 --sp` are the working multi-core paths. See [DEVELOPER.md](DEVELOPER.md).
11. DP works, but on a 4-core `trn2.3xlarge` each 2-core replica runs out of HBM loading the compiled VAE at the default 320×512×61 shape. Use a smaller shape or a host with more cores per replica.
12. On the native backend (`DIFFLET_BACKEND=neuron`) Wan 2.2 A14B serves with both experts resident: the low-noise expert takes over below the checkpoint's `boundary_ratio`, with the request's `guidance_scale_2`. At 480×832×81 the two experts do not fit one trn3 device (four cores), even in MXFP8, so serve it on eight cores of two directly linked devices (for example `NEURON_RT_VISIBLE_CORES=40-47`, devices 10 and 11) with `--tp-degree 8 --sp`; MXFP8 is limited to `--tp-degree` 4 or less there (the FFN's K, 13824, must split into multiples of 128). On the other backends Wan 2.1 is the qualified serving checkpoint.
13. MiniMax-H3 supports the Trainium four-stage CLI at TP4 and CP1: text and DiT use four cores, and each VAE uses one core. The verified end-to-end shape is **256×448×124**; pass `--height 256 --width 448 --num-frames 124`. The registry default **768×1344×124** is not qualified on `trn2.3xlarge`: the standard DiT graph exceeds device memory, and compilation with precomputed AdaLN exceeded host memory. The 640×1152×124 DiT compiled successfully but has not been verified end to end. Python API generation, resident serving, DP, JSONL batching, multi-shape compilation, and TeaCache are not supported for H3. See the [verification](docs/design/minimax_h3/01_e2e_reverification_2026-09-30.md) and [bring-up handoff](docs/design/minimax_h3/00_trainium_bringup_handoff.md).
14. Native backend (`--backend neuron`) only. The model always carries a padded-text attention mask, which the joint const-max ring kernel applies at run time; the Trainium (AoT) backend's ring kernel has no text-mask path, so it refuses `--cp-mode ring` (for HunyuanVideo 1.5 before any stage launches). Layers whose const-max calibration exceeds its gap limit run the permute loop instead of the const-max kernel (the joint models have no running-max ring).
15. `--tp-degree 4 --sp` needs the image token count divisible by 4. It works at 320×512×61; at the default 480×848×121 it is refused before compile, so use the default `--tp-degree 2 --cfg-parallel` there.
16. The DiT runs on the NeuronCores; the VAE decodes on the host by default (diffusers' tiled decoder in fp32), because the compiled decoder does not build on neuronx-cc 2.26 (`--device-vae` opts into it). The host decode takes about 7 minutes at 320×512×61 and about 45 minutes at 480×848×121. Verified on device: TP2, TP2 × CFG2, TP4, TP4 + SP, TP2 × CP2 (ulysses and gather_kv), DP, JSONL batches and the default shape; see [docs/verification/hv15-aot-evidence.md](docs/verification/hv15-aot-evidence.md).
17. Available but not recommended for HunyuanVideo 1.5: the calibration signal is weak and the output is visibly degraded, and the probe loads a second copy of the DiT weights, so it does not fit at the default shape. Use `--teacache-cadence 2` (20 of 50 steps skipped, about 40% less denoise time).
18. Native backend (`DIFFLET_BACKEND=neuron`) only. `difflet serve` runs the CLI's encode, transformer and vae stages in one resident process per rank: the Qwen2.5-VL/ByT5 encoders on rank 0's host, the DiT on every rank, the VAE's tiles decoded across all the ranks (bit-identical to one core; on a cold cache rank 0 first builds the decoder's kernels on its own core). Default `--tp-degree 2 --cfg-parallel` at 480×848×121 on one trn3 device; `--attention const-max` and `--teacache-cadence 2` are served, `--quant mxfp8` is not (no default MXFP8 target table).

Context parallelism (`--cp-degree > 1`) and CFG-parallel both consume the data-parallel lanes, so they are mutually exclusive, except for HunyuanVideo-1.5 on the native `--backend neuron` path, which runs `--tp-degree 2 --cfg-parallel --cp-degree 2` on 8 cores; each is mutually exclusive with `--sp`. `world_size = dp × (2 if cfg-parallel else 1) × cp_degree × tp_degree`; `--sp` leaves it unchanged. `difflet plan --model-id <id>` lists the combinations your host can run.

### Furiosa RNGD

`DIFFLET_BACKEND=furiosa` runs resident `difflet serve` workers over `furiosa-opt-engine` from
[furiosa-opt-models](https://github.com/furiosa-ai/furiosa-opt-models) (four chips per replica,
scaled with `--dp-degree` across `FURIOSA_VISIBLE_CHIPS`, with adaptive and probe-free TeaCache).

```bash
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu -e '.[furiosa]'
DIFFLET_BACKEND=furiosa FURIOSA_VISIBLE_CHIPS=0,1,2,3 difflet serve \
  --model-id MiniMaxAI/MiniMax-H3 --tp-degree 4 --request-timeout 1800
```

The engine holds one open file per 20 MB piece of page-locked host memory, so the worker raises
its open-file limit to 65536 at load. Where the hard limit is lower, it logs the limit and the
load may stop with `the system cannot page-lock another 20971520 bytes`; raise the hard limit
and restart. Measured results are in
[docs/verification/furiosa-backend-results.md](docs/verification/furiosa-backend-results.md).

Raise `--request-timeout` above the 300 s default for uncached or long-prompt requests. Adaptive
TeaCache (`--teacache-speedup` with `--teacache-calibration`) takes a
`difflet-m9-teacache-calibration-v1` JSON (`model: "minimax_h3"`, `shape_label: "768x1344"`,
`accumulate: true`) whose `num_steps` matches the request's DiT call count
(`num_inference_steps - 1`, e.g. `50` for 51 scheduler grid points). Requests with another DiT
call count run uncached. `difflet/backends/furiosa/minimax_h3/teacache_768x1344.json` is such a
file for 50 DiT calls, built from vLLM-Omni's MiniMax-H3 coefficients (threshold 0.17).

## Quick start

### Prerequisites

- An accelerator, one of:
  - **An NVIDIA GPU** with a CUDA 12.8+ driver and enough memory for the whole model on one
    card: FLUX.1-dev and Qwen-Image fit in 80 GB; Wan 2.2 keeps both experts resident and
    was verified on a 96 GB card.
  - **AWS Trainium2.** Validated on `trn2.3xlarge`: one Trainium2 chip presented as 4
    logical NeuronCores under the default `LNC=2`. Other Trn2 shapes should work; the
    tensor-parallel degree must divide the number of visible cores.
  - **AWS Trainium3** through the native PyTorch backend (`--backend neuron`), which also
    runs on Trainium2; FP8 (`--quant mxfp8`) is Trainium3-only. The AOT `trainium` backend
    is qualified on Trainium2.
- Python 3.11 or newer.
- A Hugging Face account with access to the gated FLUX.1-dev repo, if you want Flux.
- Disk: weights are large (LTX-2 alone is 86 GB). On Trainium, compiled artifacts add tens of
  GB.

### Install

**On NVIDIA GPUs:**

```bash
git clone git@github.com:ai-decentralized/Difflet.git
cd Difflet
python3 -m venv .venv && source .venv/bin/activate
# torch must come from the CUDA 12.8 index (Blackwell needs a 12.8+ wheel);
# the version is the one in requirements-cuda.lock.
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
pip install -e ".[cuda]"
huggingface-cli login         # for gated repos such as FLUX.1-dev
export DIFFLET_BACKEND=cuda
```

`requirements-cuda.lock` has the full pinned environment, and
[DEVELOPER.md](DEVELOPER.md#gpu-backends-cuda) covers the GPU internals.

**On Trainium:**

```bash
git clone git@github.com:ai-decentralized/Difflet.git
cd Difflet
./scripts/setup_env.sh        # builds .venv from requirements-neuron.lock
source .venv/bin/activate     # required: the Neuron runtime needs .venv/bin on PATH
huggingface-cli login         # for gated repos such as FLUX.1-dev
```

`setup_env.sh` installs the pinned Neuron toolchain (`neuronx-cc`, `torch-neuronx`,
`neuronx-distributed`, `nki`) plus the `difflet` CLI. Recent Neuron DLAMI releases no
longer ship the old `/opt/aws_neuronx_venv_pytorch_2_9_nxd_inference` venv, so the repo
builds its own.

Sanity-check without touching the device (either backend):

```bash
PYTHON_BIN=$PWD/.venv/bin/python ./scripts/check_quick.sh   # import gate + CPU-only unit tests
difflet --help
```

### First image

```bash
difflet run --model-id black-forest-labs/FLUX.1-dev \
  --height 1024 --width 1024 \
  --prompt "a photorealistic cat sitting in a sunlit garden" \
  --output cat.png
```

On a GPU there is no compile step: the run loads the weights and generates. Add
`--torch-compile` for faster steps after a warm-up, or `--dp N` for one replica per GPU.

On Trainium, add `--tp-degree 4`. The first run AOT-compiles the model, which takes tens of
minutes. Artifacts are cached under `~/.cache/difflet/`, and every later run with the same
model, shape, parallel config, and toolchain skips straight to load and denoise.

### First video

```bash
difflet run --model-id Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --height 480 --width 832 --num-frames 9 \
  --steps 40 --guidance-scale 4.0 --seed 42 \
  --prompt "a cat walking through a garden" \
  --output cat.mp4
```

On a GPU, Wan 2.2 keeps both experts on one card (verified on 96 GB). Add `--cfg-parallel` to
split the guidance passes across two GPUs; `difflet run` relaunches itself under `torchrun`.
On Trainium, add `--tp-degree 2 --cp-degree 2`.

### Python API

```python
from difflet import DiffletPipeline, DiffletParallelConfig

pipe = DiffletPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    parallel=DiffletParallelConfig(),  # one GPU; on Trainium: DiffletParallelConfig(tp_degree=4)
    height=1024,
    width=1024,
)

image = pipe(
    prompt="a photorealistic cat sitting in a sunlit garden",
    num_inference_steps=28,
).images[0]
image.save("out.png")
```

LTX-2 also has a single-GPU CUDA path with joint audiovisual Python output
and an opt-in native-compatible BF16 profile. See the [LTX-2 CUDA guide](docs/verification/ltx2-cuda.md)
for its separate runtime, explicit TP=1/startup requirements and qualified eager/compiled results.

For HunyuanVideo and HunyuanVideo 1.5 on CUDA, pass `parallel=DiffletParallelConfig(tp_degree=1)`
explicitly. Omitting `parallel` preserves the model-specific registry default, including the
HunyuanVideo models' Trainium topologies. GPU Python API paths have unit coverage; see the
[per-model results](docs/verification/gpu-backend-results.md) for hardware coverage.

## Choose a topology

This section applies to Trainium. On GPUs, each model copy uses one card; scale out with
`--dp N` (see [NVIDIA GPUs](#nvidia-gpus)).

Every configuration must use exactly the cores you have:

```
world_size = dp × (2 if cfg-parallel else 1) × cp_degree × tp_degree
```

`--sp` reshards within the TP group and leaves `world_size` unchanged. Context parallelism
and CFG-parallel both consume the data-parallel lanes, so they are mutually exclusive, and
each is mutually exclusive with `--sp`. The exception is HunyuanVideo-1.5 on the native
`--backend neuron` path, which composes them: `--tp-degree 2 --cfg-parallel --cp-degree 2` on
8 cores.

On a 4-core host the useful presets are:

| Goal | Flags | Works for |
|---|---|---|
| Lowest latency, one request | `--tp-degree 2 --cp-degree 2` or `--tp-degree 4 --sp` | Flux, Qwen-Image, Wan, HunyuanVideo |
| Lowest latency, true-CFG model | `--tp-degree 2 --cfg-parallel` | Wan, LTX-2, HunyuanVideo 1.5 |
| Lowest latency, LTX-2 | `--tp-degree 4` | LTX-2 |
| Highest throughput, many requests | `--tp-degree 2 --dp 2` or `--tp-degree 1 --dp 4` | Flux, Qwen-Image, Wan, LTX-2 |
| Balanced | `--mode mixed` | all |

`--mode latency|throughput|mixed` picks `dp`, `cfg`, and `cp` for the model class; explicit
flags override individual fields. When in doubt, ask the planner. It reads the host's
`neuron-ls`, scores every legal config for your model and shape, and marks which ones are
already compiled:

```bash
difflet plan --model-id black-forest-labs/FLUX.1-dev --objective latency
difflet plan --model-id Wan-AI/Wan2.1-T2V-14B-Diffusers --objective throughput --serving
```

## Serving

`difflet serve` loads one model with one immutable profile into a resident worker. HTTP
requests never trigger compilation or reloading, so the request shape must be one the server
was started with.

### Start

On NVIDIA GPUs:

```bash
DIFFLET_BACKEND=cuda difflet serve \
  --model-id Qwen/Qwen-Image \
  --host 0.0.0.0 --port 8092
```

The worker handles one request at a time. Add `--dp-degree N` to serve from N GPUs, with one
replica each, or `--torch-compile` for faster steps after a warm-up.

On Trainium:

```bash
difflet serve \
  --model-id black-forest-labs/FLUX.1-dev \
  --tp-degree 4 --cp-degree 1 \
  --height 1024 --width 1024 \
  --host 0.0.0.0 --port 8092
```

On Trainium, the first start downloads weights, compiles artifacts, loads the worker, and
runs a real generation smoke test before `/ready` opens. Warm restarts reuse the cache. One
serving profile owns all four cores on a `trn2.3xlarge`, so you cannot run two servers, or a
server and a CLI generation, at the same time.

On the PyTorch-native `neuron` backend (`DIFFLET_BACKEND=neuron`, e.g. trn3), FLUX.1-dev,
Qwen-Image, Wan 2.1 and 2.2, HunyuanVideo 1.0 and 1.5 and LTX-2 serve through
`difflet/backends/neuron/serving.py`:
one resident pipeline per rank, the VAE decode in the same process, the primary rank writing the
PNG or MP4 (LTX-2 without its audio track). Nothing is compiled ahead of time: the first start
compiles at load into `--cache-dir`, later starts reuse it. Pin one server per device with
`NEURON_RT_VISIBLE_CORES` (device *d* = cores `4d..4d+3` at LNC=2) to run several side by side:

```bash
NEURON_RT_VISIBLE_CORES=0-3 DIFFLET_BACKEND=neuron difflet serve \
  --model-id black-forest-labs/FLUX.1-dev --tp-degree 4 \
  --height 1024 --width 1024 --cache-dir /mnt/nvme/difflet-fleet/cache/flux --port 8100
```

### Check readiness

```bash
curl http://127.0.0.1:8092/health
curl http://127.0.0.1:8092/ready
curl http://127.0.0.1:8092/v1/models
```

### Generate an image

```bash
curl -sS -X POST http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "black-forest-labs/FLUX.1-dev",
    "messages": [{"role": "user", "content": "a small red sailboat on a calm blue lake"}],
    "extra_body": {"height": 1024, "width": 1024, "num_inference_steps": 20,
                   "guidance_scale": 3.5, "seed": 42}
  }' | jq -r '.choices[0].message.content[0].image_url.url' \
    | cut -d',' -f2- | base64 -d > output.png
```

`height` and `width` must match the server's profile. Steps must be between 1 and 50. Without
S3 configured the URL is a Base64 data URL; with S3 it is an expiring presigned URL.

### Generate a video

Start a video model, then submit a job and download the result when it completes:

```bash
difflet serve --model-id hunyuanvideo-community/HunyuanVideo \
  --tp-degree 4 --height 320 --width 512 --num-frames 61 \
  --host 0.0.0.0 --port 8092
```

```bash
video_id=$(curl -sS -X POST http://127.0.0.1:8092/v1/videos \
  -F 'model=hunyuanvideo-community/HunyuanVideo' \
  -F 'prompt=a cinematic mountain landscape at sunrise' \
  -F 'size=512x320' -F 'num_frames=61' -F 'fps=24' \
  -F 'num_inference_steps=4' -F 'guidance_scale=6.0' | jq -r '.id')

curl -sS "http://127.0.0.1:8092/v1/videos/${video_id}" | jq .status
curl -fL "http://127.0.0.1:8092/v1/videos/${video_id}/content" -o "${video_id}.mp4"
```

`POST /v1/videos/sync` returns the raw video bytes in one call instead. Lifecycle, retention,
listing, deletion, and error codes are in the [Videos API reference](docs/serving/videos_api.md).

### Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process and worker health |
| `GET /ready` | Model readiness after load and smoke test |
| `GET /v1/models` | The model served by this process |
| `POST /v1/chat/completions` | Text-to-image generation |
| `POST /v1/videos` | Create an asynchronous video job |
| `POST /v1/videos/sync` | Generate a video and return the bytes |
| `GET /v1/videos`, `GET /v1/videos/{id}` | List jobs, read one job's status |
| `GET /v1/videos/{id}/content` | Download a completed video |
| `DELETE /v1/videos/{id}` | Cancel a queued job or delete a finished one |

Logs go to the console and `./logs/`, capped at 5 MiB per file and rotated on size or date.
Stop the server with `Ctrl+C` or `SIGTERM`.

### Observability

The server logs each stage's start and completion with its duration (`stage.start`,
`stage.complete`). It does not report device memory; read that from `neuron-monitor` on
Trainium or `nvidia-smi` on GPUs while a request runs.

### Hardening

**API key.** Authentication is off until a key is set with `--api-key` or `DIFFLET_API_KEY`;
the flag wins. With a key, every `/v1` route requires `Authorization: Bearer <key>` and
rejects bad credentials with `401` before the body is parsed. `/health` and `/ready` stay
open. This is one shared service key, not per-user authorization, so still put a remotely
exposed port behind a security group or a TLS-terminating reverse proxy.

**S3 output.** To upload generated bytes to a private bucket and return an expiring presigned
URL instead of a data URL, copy `.env.example` to `.env` and set the bucket and region. IAM
roles, S3-compatible providers, and URL lifetime are covered in
[docs/serving/s3.md](docs/serving/s3.md).

### Several models behind one endpoint

On a multi-device Trainium host, `difflet gateway` runs one `difflet serve` per device from one
fleet file, routes each request by its `model` field, and serves a page listing every model's
shapes and status. See [docs/serving/gateway.md](docs/serving/gateway.md).

## Go further

**Serve several shapes from one worker.** `--shapes` compiles one bucketed artifact that
shares a single weight copy on device. Requests outside the set are rejected with
`profile_mismatch`.

```bash
difflet serve --model-id hunyuanvideo-community/HunyuanVideo --tp-degree 4 \
  --shapes 320x512x61,320x512x33 --host 0.0.0.0 --port 8092
```

**Batch many prompts through one loaded model.** `--requests` takes a JSONL file with one
request per line. Pair it with `--dp` to spread the batch across replicas.

```bash
printf '%s\n' \
  '{"prompt": "a red fox in snow", "output": "fox.png", "seed": 1}' \
  '{"prompt": "a blue whale at dusk", "output": "whale.png", "seed": 2, "steps": 20}' \
  > batch.jsonl
difflet generate --model-id black-forest-labs/FLUX.1-dev --tp-degree 2 --dp 2 \
  --height 1024 --width 1024 --requests batch.jsonl
```

Optional per-line keys: `negative_prompt`, `guidance_scale`, `steps`.

**Skip denoise steps with TeaCache.** Fixed cadence needs no setup; adaptive mode uses a
calibration file to hit a target speedup.

```bash
difflet run ... --teacache-cadence 2                                  # skip every other step
difflet run ... --teacache-speedup 1.5 --teacache-calibration cal.json # adaptive
```

**Run the stages separately.** `download`, `compile`, and `generate` can each be run on
their own to isolate a failure or inspect intermediate tensors. Per-model recipes, artifact
paths, and stage core counts are in [docs/cli-staged-commands.md](docs/cli-staged-commands.md).

## CLI reference

| Command | Purpose |
|---|---|
| `difflet run` | `download` + `compile` + `generate` in one shot |
| `difflet download` | Fetch model weights from Hugging Face |
| `difflet compile` | AOT-compile the model and cache it on disk |
| `difflet generate` | Run inference against a prior `compile` |
| `difflet serve` | Start the OpenAI-compatible image and video server |
| `difflet gateway` | Start several `difflet serve` backends and one endpoint routing by model ([docs](docs/serving/gateway.md)) |
| `difflet plan` | Rank the parallel configurations this host and model allow |
| `difflet cache ls` | List compiled artifacts with their shapes, TP, and dtype |
| `difflet clean` | Delete Neuron compiler scratch from the working directory |

### Flags

| Flag | Applies to | Description |
|---|---|---|
| `--model-id` | all | Hugging Face model id (see [Supported models](#supported-models)) |
| `--revision REV` | download, compile, generate, run, serve | Pin a Hub revision |
| `--backend NAME` | compile, generate, run | Hardware backend, one of the `DIFFLET_BACKEND` values (default: `$DIFFLET_BACKEND`, else auto-detected); `serve` reads `DIFFLET_BACKEND` |
| `--tp-degree N` | compile, generate, run, serve | Tensor-parallel degree (default: registry default) |
| `--cp-degree N` | compile, generate, run, serve | Context-parallel degree (default 1) |
| `--cp-mode {gather_kv,ring,ulysses}` | compile, generate, run, serve | Context-parallel attention strategy |
| `--cp-kernel {graph,loop,running-max,const-max,const-max-nosplit}` | compile, generate, run, serve | `--backend neuron`, CP > 1: what runs the CP attention. `gather_kv`: `graph` or `const-max` (the gather-KV const-max kernel, needs `--attention const-max`). `ring`: `loop`, `running-max` (Wan, FLUX.1-dev), `const-max`, `const-max-nosplit` (Qwen-Image, HunyuanVideo, HunyuanVideo 1.5). Default: the mode's kernel where eligible. Replaces the `DIFFLET_NEURON_*` kernel switches (`DIFFLET_NEURON_JOINT_RING_KERNEL=0` has no value of its own: it is `loop` on the joint models and does nothing on Wan and FLUX.1-dev) |
| `--cfg-parallel` | compile, generate, run, serve | Split the uncond/cond CFG passes across 2 ranks (true-CFG models only) |
| `--sp` | compile, generate, run, serve | Megatron-style sequence parallelism over the TP group (Flux, Qwen-Image, Wan, HunyuanVideo, HunyuanVideo 1.5) |
| `--dp N` | compile, generate, run | Data-parallel replicas; a router spreads requests across them |
| `--dp-schedule {round_robin,least_loaded}` | compile, generate, run | Request-to-replica schedule for `--dp > 1` |
| `--dp-degree N` | serve | CUDA and Furiosa backends: resident replicas, one device or four-chip group each; requests go to the least loaded |
| `--mode {latency,throughput,mixed}` | compile, generate, run | Preset that picks `dp`, `cfg`, and `cp` for the model class |
| `--total-cores N` | compile, generate, run | Core budget for validation (default: `NEURON_RT_NUM_CORES`) |
| `--height/--width/--num-frames` | compile, generate, run, serve | Output shape (default: the model's registry shape) |
| `--shapes HxWxF[,...]` | compile, generate, run, serve | Compile or serve several shapes from one bucketed artifact |
| `--teacache-cadence N` | generate, run, serve | Skip every N-th denoise step, N >= 2 (serve: TPU, native neuron, and Furiosa backends) |
| `--teacache-speedup F`, `--teacache-calibration PATH` | generate, run, serve | Adaptive TeaCache target and calibration file |
| `--teacache-online-delta ALPHA` | generate, run, serve | Probe-free online-delta TeaCache (serve: as `--teacache-cadence`) |
| `--torch-compile` | generate, run, serve | CUDA backend only: `torch.compile` the DiT blocks (eager is the default) |
| `--attention {cte,const-max,mx_attention}` | compile, generate, run, serve | `--backend neuron`: the DiT attention kernel; `const-max` uses each layer's committed score bound (FLUX.1-dev, Qwen-Image, Wan, HunyuanVideo, HunyuanVideo 1.5, LTX-2, MiniMax-H3); `mx_attention` (not on serve): the MXFP8 attention kernel, see [docs/cli-staged-commands.md](docs/cli-staged-commands.md) |
| `--quant mxfp8` | compile, generate, run, serve | `--backend neuron` on Trainium3: MXFP8 DiT linears (Qwen-Image, FLUX.1-dev, LTX-2, Wan, HunyuanVideo; HunyuanVideo-1.5 with `DIFFLET_QUANT_TARGETS`). `serve` writes the quantized checkpoint under `--cache-dir` at its first start and reuses it after |
| `--prompt` | generate, run | Text prompt |
| `--negative-prompt TEXT`, `--true-cfg-scale F` | generate, run | Qwen-Image on `--backend neuron`: opt-in true classifier-free guidance |
| `--requests FILE` | generate, run | JSONL batch file, one request per line |
| `--output PATH` | generate, run | Output file (`.png` or `.mp4`) |
| `--steps N`, `--guidance-scale F`, `--seed N` | generate, run | Sampler settings (seed default 42) |
| `--cache-dir PATH` | compile, generate, run, serve, cache | Compiled-artifact cache root (default `~/.cache/difflet/`) |
| `--force` | compile, generate, run, serve | Recompile even if a valid cache entry exists |
| `--work-dir PATH`, `--keep-work-dir` | generate, run | Inter-stage tensor directory for staged models |
| `--host-vae`, `--device-vae` | compile, generate, run; `--host-vae` also serve | VAE placement: decode on the host CPU, or in a device VAE stage of its own (model-specific; see `--help`) |
| `--host`, `--port`, `--api-key` | serve | Bind address and optional shared API key |
| `--clip-placement {host,neuron}` | serve | HunyuanVideo CLIP placement |

`difflet <command> --help` is the authoritative list.

### Where things land

| What | Where |
|---|---|
| Downloaded weights | `~/.cache/huggingface/hub/models--<org>--<name>/` |
| Compiled artifacts | `~/.cache/difflet/` (override with `--cache-dir` or `DIFFLET_COMPILE_CACHE`) |
| Inter-stage tensors | `--work-dir` (default `~/.cache/difflet/work/<model>/`) |
| Serving logs | `./logs/` |
| Compiler scratch | the working directory; remove with `difflet clean` |

## Troubleshooting

**On GPUs**

- **"`DIFFLET_BACKEND=cuda` selected but `torch.cuda.is_available()` is False".** The
  installed torch is a CPU build, or a CUDA build without a matching driver. Reinstall torch
  from the `cu128` index as shown in [Install](#install).

**On Trainium**

- **`ImportError` or a missing `libneuronpjrt-path` binary.** Activate the venv. The Neuron
  runtime shells out to helpers in `.venv/bin`, so calling `.venv/bin/difflet` by absolute
  path without `source .venv/bin/activate` fails at import.
- **`NCC_ISMP902` internal compiler error on the Flux text encoder.** You upgraded
  `neuronx-cc` to 2.27. The lock pins 2.26.6360.0; reinstall from
  `requirements-neuron.lock`.
- **`NCC_INLA001` or `NCC_IBIR243` on HunyuanVideo.** The `tp2 cp2` gather-KV graph crashes
  the compiler. Use `--cp-mode ulysses` or `--tp-degree 4 --sp`.
- **`NRT` allocation failure while loading a DP replica.** HunyuanVideo does not fit on
  2-core replicas at its default shape. Use `--tp-degree 4` without `--dp` or a smaller
  shape.
- **"Cores are already held by another process".** A previous run or server is still
  resident. Find it with `neuron-ls` or `neuron-top`, stop it, then retry. `difflet plan`
  reports busy cores.
- **A `--backend neuron` launch times out in a collective while loading.** A cold launch can
  keep ranks waiting on a peer for a long time (rank 0 reading a host text encoder, a cold
  warm-up compile). The CLI gives its torchrun ranks a 3-hour process-group timeout; torch's
  own default is 30 minutes. Export `DIFFLET_NEURON_PG_TIMEOUT_S=<seconds>` to choose another
  one; an exported value always wins.
- **Compile finished but generate recompiles.** Any change to shape, parallel flags,
  or toolchain version changes the cache key. `difflet cache ls` shows what is cached.
- **Disk filling up.** Compiler scratch accumulates in the working directory; run
  `difflet clean --dry-run` then `difflet clean`. The artifact cache itself is under
  `~/.cache/difflet/` and can be deleted by hand.

## Developer guide

Architecture, the backend abstraction, the compile cache, parallelism internals, the runtime
protocol, and how to port a new model are in **[DEVELOPER.md](DEVELOPER.md)**.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and the
PR checklist, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report security issues privately
as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0. See [`LICENSE`](LICENSE). Difflet incorporates code derived from
third-party Apache-2.0 projects; attributions are in [`NOTICE`](NOTICE) and at the top of
each derived file.
