# GPU backends: platforms, model specs and the generic GPU flow

How Difflet runs on GPUs (CUDA today, ROCm later) without a per-model copy of the application,
serving and CLI code, and without backend-name checks spread through the codebase.

## Layout

```
difflet/
├── platforms/                  # one Platform per backend
│   ├── base.py                 #   PlatformCapabilities, Platform
│   ├── gpu.py                  #   the GPU family shared by CUDA and ROCm
│   └── trainium.py  tpu.py  cuda.py  rocm.py  cpu.py
├── ops/                        # op names; each backend implements them in ops_impl/
├── models/<model>/
│   ├── modeling_<model>.py     # difflet.ops only; no backend names, no environment variables
│   └── spec.py                 # the model's ModelSpec (torch-free)
└── backends/
    ├── <backend>/ops_impl/     # per-backend op implementations
    ├── gpu/                    # the generic GPU flow, written once
    │   ├── application.py      #   GpuComponent (one transformer), GpuApplication (the pipeline contract)
    │   ├── cli.py              #   the one-process CLI orchestrator
    │   ├── serving.py          #   the resident serving adapter
    │   └── policy.py           #   which platform, which requests are refused (torch-free)
    ├── cuda/<model>/           # only what differs per model on CUDA
    └── trainium/ …             # unchanged
```

## Rules

1. **Ask the platform, not the backend name.** Code outside `difflet/platforms` and
   `difflet/backends` reads `current_platform().capabilities` or calls a platform method. The
   remaining backend-name checks outside those packages are the Trainium/TPU dispatch in the
   model entry points and two TPU serving checks, all older than the GPU flow.
2. **Model code does not know the backend.** Options reach a model through constructor
   arguments or configuration, not environment variables.
3. **Three levels of ops.** Base ops live in `difflet.ops`. A fusion shared by two or more
   models joins `difflet.ops` once both use it. A fusion for one model on one backend is a
   load-time module swap under `backends/<backend>/<model>/` and never edits a shared model
   file.
4. **One generic flow.** Loading, compile, the `DiffletPipeline` contract, serving and the CLI
   are written once in `backends/gpu/`. A model supplies its spec and its real differences.
5. **Evidence before defaults.** An optimisation is on by default only with model-level
   measurements; a test that claims a fast path checks that it ran.

## Platforms

`PlatformCapabilities` keeps the three original fields (`requires_aot`,
`single_process_multi_core`, `supports_torchrun_mpmd`) and adds:

| Field | Meaning |
|---|---|
| `flow` | which application, CLI and serving path the platform runs: `neuron`, `tpu`, `gpu`, `cpu` |
| `parallel_modes` | the parallel modes the platform's collectives and attention implement |
| `supports_torch_compile` | `--torch-compile` is an option |
| `device_unit` | what one device is called in messages |

`Platform` methods cover what callers used to branch on: `detect()`, `prepare_runtime()`,
`default_tp_degree()`, `toolchain_versions()` (compile-cache key), `layer_markers()`, and for
GPU platforms `device_count()`, `device_memory_bytes()` and `visible_devices()` /
`worker_env()` (pinning a worker to its GPUs). `difflet.backends.base` and
`difflet.backends.registry` keep their names as aliases.

Parallel support is checked in one place: `platform.unsupported_parallel_modes(parallel)`, plus
CFG-parallel for a model without a conditional/unconditional pair and context parallelism in a
`--cp-mode` outside the model's `ModelSpec.cp_modes` (`policy.unsupported_parallel`).
The application, the CLI and serving all call it and only format the message differently.

## Model specs

`ModelSpec` (`difflet/models/spec.py`) is data the CLI, serving and the application read:
checkpoints the CLI routes and serving accepts, default shape and steps, the guidance kind
(`none`, `distilled`, `cfg`) and defaults, refused CLI flags, serving options, video fields and
application kwargs, prompt budgets per tokenizer, the output kind, and the application class.
It imports no torch, because the serving parent process reads it. Fields another model will need
(audio, encoder residency, several prompt budgets) are added with that model. Spatial multiples
and a frame stride are declarative fields: original HunyuanVideo requires H/W multiples of 16
and `4n+1` frames. One torch-free validator applies these rules before application loading,
CLI download and serving worker startup; other models keep their existing defaults.

## The generic GPU flow

- **`GpuComponent`**: build on meta → materialise → `load_weights` → device →
  `requires_grad_(False)` → `eval` → load-time swaps → per-block `torch.compile` of
  `repeated_blocks` (dynamic when the model says so). `compile()` writes a manifest; there is no
  ahead-of-time step.
- **`GpuApplication`**: the reflective `DiffletPipeline` contract (`compile`, `load`,
  `has_compiled_artifacts`, `__call__`), refusal of unsupported kwargs and parallel modes, shape
  and dtype handling, one artifact directory per transformer for models with several experts.
  A model's subclass implements `_configure`, `_build_transformers`, `load_companions`,
  `generate` and `dit_input_contract`.
- **`GpuOrchestrator`** and the **serving adapter** read the spec for defaults, refusals,
  guidance rules, prompt budgets and output encoding; they share `gpu_pipeline_kwargs`, so a
  served model loads exactly as `difflet run` loads it.

`ModelEntry.create_application` sends every model on a GPU platform to
`create_gpu_application`; `difflet run` and `difflet serve` choose the generic orchestrator and
serving adapter from the platform's `flow`.

## What a model writes

1. `difflet/models/<model>/spec.py` and its line in `models/spec.py`'s table.
2. `backends/cuda/<model>/transformer.py`: a `GpuComponent` subclass with `build_module`,
   `load_weights`, `get_example_inputs` and `repeated_blocks`.
3. `backends/cuda/<model>/application.py`: the `GpuApplication` subclass wiring its encoders,
   decoder and denoise driver.
4. Tests for its own differences; the generic flow is tested once.

## What a GPU platform writes

`platforms/<name>.py` (a `GpuPlatform` subclass: detection, runtime checks, toolchain versions,
the visible-devices variable) and an `ops_impl` package. Torch on ROCm exposes its devices under
the `cuda` device type, so ROCm's `ops_impl` can re-export CUDA's and the generic flow runs
unchanged.

## Parallelism

The model files already express TP, SP and CP through `difflet.ops`, and the resident serving
worker already runs one process per device when `supports_torchrun_mpmd` is set. Adding a mode
on CUDA is implementing its collectives (or ring/Ulysses attention) in `backends/cuda/ops_impl/`
and adding it to the platform's `parallel_modes`. On cards without NVLink, CFG-parallel and
context parallelism come before tensor parallelism, which all-reduces every layer over PCIe.

Context parallelism is a platform mode with `ulysses_attention` (one all-to-all each way over the
CP group), its joint text + image variant `joint_ulysses_attention` (the image stream exchanged,
the replicated text narrowed to the same heads on each rank), `ring_attention`, its joint variant
`joint_ring_attention` and gather-KV (the modeling all-gathers K and V) implemented.
`ring_attention` keeps each rank's query shard and passes the K/V shards around the CP group, each
hand-off an all-to-all that sends the whole shard to the next rank and runs while the current shard
attends; the partials come from SDPA's flash kernel with their log-sum-exp and merge in FP32, so
ring matches one GPU to rounding, not bit for bit. `joint_ring_attention` rings the image K/V with
the rank's whole joint query block and folds in the replicated text K/V as one more partial,
computed once per rank (dense FP32 with a key mask for a padded prompt; a row with no valid text
key gets the image keys' softmax alone). Two cards without NVLink or PCIe
peer-to-peer exchange through host memory, so `ulysses_attention` sends the heads in blocks
(`ULYSSES_HEAD_BLOCKS`): one block's exchange runs while the previous block attends, on a
high-priority NCCL stream for the cp group so the exchange is not queued behind the attention
kernels it overlaps. A block keeps enough heads that torch's flash kernel does not split its keys
(it does below `0.8 × 2 × SMs` query tiles per call, and sums the splits in another order than one
GPU's all-heads call), so a short sequence such as Qwen-Image's 4096 image tokens takes fewer,
larger blocks. `joint_ulysses_attention` joins the two streams in one GPU's order: `[image ‖ text]`
by default (HunyuanVideo and HunyuanVideo 1.5), `[text ‖ image]` with `text_first` (Qwen-Image),
because the softmax over a different key order rounds differently. A CP rank's GEMMs see 1/cp of
the rows, and for a skinny GEMM cuBLAS may then pick a split-K kernel that sums its partials in
BF16, so `GpuComponent` runs a CP forward with `allow_bf16_reduced_precision_reduction` off (FP32
partial sums) and restores it after; with it, Wan's Ulysses and gather-KV frames are bit-identical
to one GPU's. A component whose replicated GEMMs (computed whole on every rank) one GPU reduces in
BF16 sets `cp_fp32_gemm_reductions = False` and keeps one GPU's setting instead: the token refiners
and text streams of HunyuanVideo and HunyuanVideo 1.5 are such GEMMs; so are Qwen-Image's and
FLUX.1-dev's text streams. FP32 reductions do not cover every kernel change a shorter GEMM brings:
for FLUX.1-dev's bias-free 12288-to-3072 projections cuBLAS picks another kernel at a rank's 2048
rows than at one GPU's 4096, and its CUDA module gives those projections a zero bias on a CP rank,
which routes them through cuBLASLt's bias epilogue and one GPU's kernel. FLUX.1-dev's single-stream
blocks split the joint `[text ‖ image]` sequence evenly instead of carrying the whole text on every
rank: contiguous blocks in rank order keep one GPU's key order for both modes. A model opts in by
listing the modes its application runs in `ModelSpec.cp_modes` (Wan, HunyuanVideo 1.5, Qwen-Image
and FLUX.1-dev: `gather_kv`, `ring`, `ulysses`; HunyuanVideo: `gather_kv`, `ulysses`);
FLUX.1-dev's single-stream blocks run ring as a plain ring over the joint sequence. `difflet run`
re-execs itself under `torchrun` for `--cp-degree`; `difflet serve` keeps one GPU per replica and
refuses it.

## Design choices

- **Eager torch**, with per-block `torch.compile` as an opt-in: multi-shape compilation would
  cost recompiles for no measured win.
- **SDPA for attention**, no `flash-attn` dependency; inputs are lifted to 4-D so SDPA can pick
  a fused kernel.
- **Every component on the device in one process** (encoders, DiT, VAE): a 96 GB card removes
  the reason other backends stage them.
- **bf16 only**; MX ops raise rather than silently changing precision.
- **The oracle is upstream diffusers**, never another Difflet backend.
