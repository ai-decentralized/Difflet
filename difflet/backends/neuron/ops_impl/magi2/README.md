# MAGI-2 Preview on Trainium2 (giga-kernel DiT)

`sand-ai/MAGI-2-preview`, text to video + audio (T2VA): 540p (896 × 512), 125 frames at 12.5 fps, 10 s of stereo
44.1 kHz audio, 100 FlowUniPC steps with CFG. It runs on **half a trn2.48xlarge**: 8 Trainium2 chips, 32 LNC2 cores,
768 GB HBM. Everything runs on the device, including the text encoder, the sampler and both decoders. The host only
tokenizes, orchestrates, and encodes the mp4.

Status (2026-12-07): every stage runs on the device and produces a correct mp4: text encoding, 100 DiT steps with
the sampler (`scripts/magi2/loop.py`), and decode + mux (`scripts/magi2/decode.py`). A single timed run of the whole
`difflet run` request is still to do. The fast MoE block is in progress.

## Run

```bash
DIFFLET_BACKEND=neuron difflet run --model-id sand-ai/MAGI-2-preview --backend neuron \
  --prompt "A red fox walks through fresh snow." --seed 42 --output fox.mp4
```

- The CLI orchestrator is `difflet/cli/orchestrators/magi2.py`. It makes one torchrun launch of 32 ranks, which runs
  `Magi2NeuronPipeline` (`difflet/backends/neuron/magi2/pipeline.py`).
- Checkpoint: `--model-path`, else `$DIFFLET_MAGI2_MODEL_PATH`, else the HuggingFace cache.
- Graphs compile at load into `$DIFFLET_COMPILE_CACHE`. The first request compiles the giga kernel (~2.5 min) and the
  decoders.

The development scripts in `scripts/magi2/` read their paths from the environment:

| variable | meaning |
|---|---|
| `MAGI2_CHECKPOINT` | local snapshot of `sand-ai/MAGI-2-preview` (with `preview/`, `text_encoder/`, `turbo_vae/`, ...) |
| `MAGI2_WORK` | work dir: goldens, runs, logs, NEFFs, compile cache |
| `MAGI2_PYTHON` | python of the Neuron env (its bin dir must also hold `neuronx-cc`) |
| `MAGI2_CORES`, `MAGI2_PORT` | `NEURON_RT_VISIBLE_CORES` (default 0-31) and the torchrun port (default 29500) |
| `MAGI2_VLLM_OMNI`, `MAGI2_VLLM_OMNI_SHIM` | vllm-omni checkout / its MAGI-2 model code importable without vllm (reference only) |

```bash
scripts/magi2/run32.sh LOG scripts/magi2/dit_step.py --steps 3          # one giga DiT step, timings
scripts/magi2/run32.sh LOG scripts/magi2/parity_gate.py --layers 3      # parity vs the reference goldens
scripts/magi2/run32.sh LOG scripts/magi2/loop.py --steps 100 --save $MAGI2_WORK/loop/latents.pt
scripts/magi2/run32.sh LOG scripts/magi2/decode.py --latents $MAGI2_WORK/loop/latents.pt --out out.mp4
```

| script | purpose |
|---|---|
| `dit_step.py`, `loop.py`, `decode.py` | one DiT step / the warm 100-step loop (per-step breakdown) / decode + mux |
| `parity_gate.py` | the giga kernel after L layers vs the bf16 and fp32 goldens (see "Parity") |
| `profile_single.py`, `neffrun.py` | one-rank device profile, torch-free NEFF runs |
| `text_encoder_parity.py`, `sampler_parity.py`, `decoders_parity.py`, `unipc_parity.py` | component parity on device |
| `golden/` | reference goldens from vllm-omni's implementation (CPU); `glue_unit.py` checks the glue on the NKI simulator |
| `bench/attn`, `bench/mlp`, `bench/moe`, `bench/collectives` | sub-kernel benchmarks (simulator and device) |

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
| MoE (layers 2-37) | `ops_impl/magi2_moe_block.py` (v0), `magi2_moe_y.py` (fast, WIP) | split_linear → 12 heads × 256 experts, top-6 sigmoid routing; EP over 32 ranks (96 experts each); shared + modality-shared experts; merge_linear |
| routed experts | `magi2/mlp/routed_experts.py` | expert-contiguous 128-row tiles, indirect gathers + expert-weight streaming, fp32 SwiGLU7 |
| router | `magi2/mlp/router_kernel.py` | fp32-exact logits (bf16 hi/mid/lo split), top-6 on sigmoid + bias |
| host wrapper | `ops_impl/magi2/dit.py` (`Magi2GigaDiT`) | weight packing per rank (`pack.py`), per-request tables, one call per step |

**Fast MoE ("design Y", in progress).** Per layer, on the mean rank:

| step | ms |
|---|---|
| split_linear | 0.47 |
| route | 0.2 |
| dispatch: all_to_all over 32 + all_gather in the chip | 1.66 |
| shared + modality-shared experts | 0.6-1.2 |
| sort (receiver) | 0.8 |
| routed expert FFN | 4.2 |
| combine-local | 0.5-1.0 |
| combine: reduce_scatter in the chip + all_to_all back | 1.8 |
| merge_linear | 0.6 |
| **total** | **≈ 10.8-11.9** |

## Performance (measured on 32 LNC2 cores, 540p, bf16)

| part | per DiT step |
|---|---|
| MoE layers, v0 block (36 layers) | 3.520 s |
| attention (40 layers, 30.4-31.1 ms each) | 1.243 s |
| dense MLP (4 layers, 94% of bf16 peak) | 0.039 s |
| glue | 0.077 s |
| **total** | **4.879 s** |

- Warm 100-step loop: 497.2 s. Work outside the giga call (sampler, CFG exchange, host) costs ≤ 0.8 ms per step.
- Warm decode: TurboVAE 42.6 s, audio 0.3 s, mux 0.6 s.
- Sub-kernels already built for the fast MoE: split + shared + merge 2.26 ms per layer (88% of peak), routed experts
  4.63 ms per layer.
- With the fast MoE (≈ 0.42 s per step for the MoE layers), the projection is ≈ 1.75 s per step, ≈ 175 s for the 100
  steps.

## Parity

The reference is vllm-omni's MAGI-2 implementation, run on the CPU in bf16 and fp32 (`scripts/magi2/golden/`).

- Layer-40 results are chaotic: any two numerically neutral variants differ by 0.08-0.10 (relative) in the residual.
  So a single L40 number cannot judge a numerics change.
- A change must pass a deterministic check at L1 and L3 (and L5, which covers the MoE): the X error vs fp32 must stay
  within ≈ 2% of the current code.
- L40 is a band check only: X vs bf16 ≤ 0.11, v_video ≤ 0.022, v_audio ≤ 0.015.
- Routing is exact: no token is dropped.
