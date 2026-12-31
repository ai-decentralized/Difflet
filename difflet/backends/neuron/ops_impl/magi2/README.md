# MAGI-2 Preview on Trainium2 (giga-kernel DiT)

`sand-ai/MAGI-2-preview`, text to video + audio (T2VA): 540p (896 × 512), 125 frames at 12.5 fps, 10 s of stereo
44.1 kHz audio, 100 FlowUniPC steps with CFG. It runs on **half a trn2.48xlarge**: 8 Trainium2 chips, 32 LNC2 cores,
768 GB HBM. Everything runs on the device, including the text encoder, the sampler and both decoders. The host only
tokenizes, orchestrates, and encodes the mp4.

## Run

```bash
DIFFLET_BACKEND=neuron difflet run --model-id sand-ai/MAGI-2-preview --backend neuron \
  --prompt "A red fox walks through fresh snow." --seed 42 --output fox.mp4
```

- The CLI orchestrator is `difflet/cli/orchestrators/magi2.py`. It makes one torchrun launch of 32 ranks, which runs
  `Magi2NeuronPipeline` (`difflet/backends/neuron/magi2/pipeline.py`).
- Checkpoint: `--model-path`, else `$DIFFLET_MAGI2_MODEL_PATH`, else the HuggingFace cache.
- Graphs compile at load into `$DIFFLET_COMPILE_CACHE`. The first request compiles the giga kernel (~2.5 min) and the
  decoders. Rank 0 prints the request's stage timings.

The parity scripts in `scripts/magi2/` read their paths from the environment:

| variable | meaning |
|---|---|
| `MAGI2_CHECKPOINT` | local snapshot of `sand-ai/MAGI-2-preview` (with `preview/`, `text_encoder/`, `turbo_vae/`, ...) |
| `MAGI2_WORK` | work dir: goldens, runs, logs, NEFFs, compile cache |
| `MAGI2_PYTHON` | python of the Neuron env (its bin dir must also hold `neuronx-cc`) |
| `MAGI2_CORES`, `MAGI2_PORT` | `NEURON_RT_VISIBLE_CORES` (default 0-31) and the torchrun port (default 29500) |
| `MAGI2_VLLM_OMNI_SHIM` | vllm-omni's MAGI-2 model code importable without vllm (goldens and reference tests only) |

```bash
scripts/magi2/run32.sh LOG scripts/magi2/parity_gate.py --layers 3      # parity vs the reference goldens
```

| script | purpose |
|---|---|
| `run32.sh` | 32-rank torchrun launcher |
| `parity_gate.py` | the giga kernel after L layers vs the bf16 and fp32 goldens (see "Parity") |
| `golden/make_golden.py` | reference goldens from vllm-omni's implementation (CPU) |

## Design

**Layout** (MAGI-2's own): 32 ranks = 2 CFG branches × 16 context-parallel ranks. Per branch, the token rows are the
reference's packed order `[video 57,344 | audio 250 | text (true length) | pad]` up to 59,392 rows. Each rank holds
3,712 rows (29 tiles of 128). The cond branch has 8 text rows and the uncond branch 429. Rows ≥ the valid length are
pad. Per-row modality comes from runtime bounds, not from tile alignment.

**Giga kernel** (this package): the whole DiT step (40 layers) is one NKI trace per rank,
called through `wrap_nki` inside `torch.compile`. It runs an `nl.fori_loop` over the layers, with `nl.if_else` for
dense vs MoE layers. Collectives run inside the trace over static replica groups, and stacked weights are selected
by dynamic HBM offsets. The contract between the sub-kernels is in [giga_contract.md](giga_contract.md).

| part | file | design |
|---|---|---|
| glue | `ops_impl/magi2/glue.py` | mHC (4 streams, Sinkhorn 20 iterations), RMSNorms, embedders, head; residual X [S, 12288] bf16 |
| attention | `ops_impl/magi2_attn_block.py` | QKV + gate projection, q/k RMSNorm + RoPE (96 dims), gather-KV CP over 16 ranks, learned sink, sigmoid gate, o_proj |
| dense MLP (layers 0, 1, 38, 39) | `magi2/mlp/dense_kernels.py` | SwiGLU7 3072→8192→3072, per-modality weights |
| MoE (layers 2-37) | `ops_impl/magi2_moe_fast.py`, `magi2_moe_y.py` (receiver sort) | split_linear → 12 heads × 256 experts, top-6 sigmoid routing; EP over 32 ranks (96 experts each); shared + modality-shared experts; merge_linear |
| routed experts | `magi2/mlp/routed_experts.py` | expert-contiguous 128-row tiles, indirect gathers + expert-weight streaming, fp32 SwiGLU7 |
| router weights | `magi2/mlp/router_kernel.py` | fp32-exact logits (bf16 hi/mid/lo split), top-6 on sigmoid + bias |
| host wrapper | `ops_impl/magi2/dit.py` (`Magi2GigaDiT`) | weight packing per rank (`pack.py`), per-request tables, one call per step |

**MoE ("design Y").** Per layer: split_linear and routing on the sender, dispatch by an all_to_all over the 32
ranks plus an all_gather in the chip, a receiver sort into expert-contiguous tiles, the routed expert FFN, a local
combine (compact, with an exact dense fallback if a tile overflows), a reduce_scatter in the chip plus an all_to_all
back, then merge_linear. The steps are documented in `magi2_moe_fast.py`.

## Parity

The reference is vllm-omni's MAGI-2 implementation, run on the CPU in bf16 and fp32 (`scripts/magi2/golden/`).

- Layer-40 results are chaotic: any two numerically neutral variants differ by 0.08-0.10 (relative) in the residual.
  So a single L40 number cannot judge a numerics change.
- A change must pass a deterministic check at L1 and L3 (and L5, which covers the MoE): the X error vs fp32 must stay
  within ≈ 2% of the current code.
- L40 is a band check only: X vs bf16 ≤ 0.11, v_video ≤ 0.022, v_audio ≤ 0.015.
- Routing is exact: no token is dropped.
