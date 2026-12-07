# MAGI-2 giga kernel: sub-kernel contract (v1.2)

The HBM layouts, dtypes, program split, workspaces, weight packing and call protocol shared by the giga kernel's
sub-kernels (attention block, MLP / MoE block, glue). Rules it follows: our own NKI code, MAGI-2's own token layout,
everything on the device. Section 9 lists what was verified and how.

## 0. Static configuration (one SPMD NEFF for all 32 ranks)

| name | value | note |
|---|---|---|
| ranks | 32 | LNC2 logical cores 0-31 (half a trn2.48xlarge); rank r = core r = device r//4 |
| programs per rank | 2 | `nl.program_id(0)` ∈ {0,1}; both physical cores of the logical core |
| mesh | cfg 2 × cp 16 | ranks 0-15 cond, 16-31 uncond; cp index c = r % 16 |
| S (rows per rank) | 3,712 | = 29 × 128; branch length padded to 16 × 3,712 = 59,392 |
| H, heads, head_dim | 3,072, 24, 128 | |
| streams (mHC) | 4 | residual width 12,288 |
| layers | 40 | dense (multimodal) 0, 1, 38, 39; MoE 2..37 |
| P (tile) | 128 rows | |

Shape specialisation: S is static. 540p with prompts up to 1,798 text tokens fits S = 3,712; a longer prompt or another
resolution needs another S bucket (another NEFF of the same code). Static config is one frozen Python dataclass
`Magi2GigaCfg`, passed to every sub-kernel as `cfg`.

## 1. Token layout (MAGI-2's own)

Per branch, rows are the reference's packed order (the order of `x` in `Magi2PreviewTransformer.forward`):
`[video | audio | text | pad]`, contiguous, padded only at the tail up to 59,392. Rank r holds global branch rows
[3,712 c, 3,712 c + 3,712), c = r % 16. At 540p: video 57,344 (t,h,w order), audio 250.

**True text length per branch**: the reference keeps each branch's TRUE text length.
`sampler_magi2.prepare_model_input` reads `txt_feat_len` before padding and the data proxy slices
`txt_feat[:txt_feat_len]`. This is confirmed by the golden case: cond 40 and uncond 29 text tokens give cu_seqlens
[0, 1864, 3717]. So at the benchmark the cond branch has 8 text rows (valid length 57,602) and the uncond branch has
429 (valid length 58,023). The kernel handles this with runtime inputs only (below).

Per-rank runtime inputs (int32, in HBM, constant for a request):
- `seg [1, 4]` = (video_end, audio_end, text_end, kv_valid_len). The first three are LOCAL row bounds
  (rows ≥ text_end are pad). kv_valid_len is the branch's valid key count in GLOBAL rows.
  (seg_bounds[3] + kv_valid_len in one tensor.)
  540p: ranks 0-14 and 16-30 → (3712, 3712, 3712, kv); rank 15 → (1664, 1914, 1922, 57602);
  rank 31 → (1664, 1914, 2343, 58023). Mixed tiles (local tile 14 on ranks 15/31) are real.
- `row_mod [S, 1]` int32: per row 0 video, 1 audio, 2 text, 3 pad. It is the same information as seg in per-row
  form, so a kernel can select per-modality data per row (indirect DMA / masks) with no control flow.
- `rank_info [1, 4]` int32 = (rank, cfg index, cp index c, 0). `nki.collectives.rank_id()` works as well.

Modality-dependent work must be selected per row (data selection, masks, row ranges). The kernel must not specialise
on the rank in Python.

## 2. LNC2 rules (all sub-kernels)

- **Identical dynamic control flow on both programs** (NKI LNC doc: otherwise undefined behaviour). Every
  `nl.fori_loop` trip count and every `nl.if_else` outcome must be the same on program 0 and program 1. Derive runtime
  trip counts from rank-level values (seg, kv_valid_len), not from per-program row ranges. If needed, split work across
  programs by output columns or heads, or pad the trip counts to be equal. Static (Python) differences between the
  programs are fine: `program_id` is a trace-time int and each program has its own instruction stream.
- Default row split (glue): program p owns rows [1856p, 1856p + 1856) = 14 tiles of 128 + 1 tile of 64.
  Sub-kernels may split differently.
- Kernel-boundary tensors are `nl.shared_hbm` (one allocation, both programs address it).

## 3. Boundary tensors (allocated by the giga kernel; caller-allocated outputs = dst passing)

| tensor | shape | dtype | buffer | written by | read by |
|---|---|---|---|---|---|
| `xn` | [S, 3072] | bf16 | shared_hbm | glue (mHC pre-mix + pre_norm(w+1), per-row modality gain) | attn / MLP |
| `yo` | [S, 3072] | bf16 | shared_hbm | attn: a = o_proj(attn·σ(gate)); MLP: y | glue (mHC post) |
| `rope` | [S, 96] | fp32 | kernel input | host/device prologue (static per request) | attn |

- Row r of each tensor is local token r. xn rows ≥ text_end are exactly 0.0. A sub-kernel must write **finite** values
  to every row of `yo`, pad rows included (any value: glue ignores them). It must not let pad rows influence valid
  rows. Attention: keys at global position ≥ kv_valid_len are excluded, and padded K/V rows must be zeroed or masked
  so that 0·NaN cannot arise. MoE: rows ≥ text_end are not routed and use no expert work.
- rope = the reference rows: `sin = rope[:, :48]`, `cos = rope[:, 48:]`, non-interleaved rotate_half on the first
  96 of 128 head dims (layers/native/rope.py).
- y semantics: MoE layers y = merge_linear(routed) + shared_expert(xn) + modality_shared_expert(xn) (modality per
  row). Dense layers y = SwiGLU7 MLP with per-row modality weights. Rounding follows the reference (fp32 SwiGLU7
  math, one cast to bf16).

## 4. Call protocol and barriers

```
glue writes xn                      (each program its rows)
core_barrier(xn)                    (giga)
attn_block(...) / mlp block(...)    (sub-kernel reads any rows of xn, writes yo, owns its collectives)
core_barrier(yo)                    (giga)
glue reads yo, X → writes X, xn     (next boundary)
```
- The giga kernel issues `nki.lnc.core_barrier(t, (0, 1))` on the input before the call and on the output after the
  return. A sub-kernel does not barrier its boundary tensors. It does barrier its own staging buffers.
- When it returns, a sub-kernel must have no DMA in flight that reads xn or writes yo. The next glue phase
  overwrites xn.
- SBUF / PSUM: at a call the glue holds nothing live, so the sub-kernel gets the whole SBUF (24 MiB per physical
  core) and all 8 PSUM banks. Everything a sub-kernel allocates in SBUF is dead after it returns.
- HBM: a sub-kernel allocates NO HBM itself. Each module exports `<block>_workspace(cfg) -> list[WsSpec(name,
  shape, dtype, buffer)]`. The giga kernel allocates these once at entry, outside the layer loop, and passes them as a
  dict `ws`. This makes memory accounting exact and avoids one copy per call site. Budget (section 7):
  attn ≤ 1.5 GB, MLP (dense + MoE) ≤ 2.0 GB per rank.
- Collectives: static replica groups come in as kernel kwargs. `cp_groups = [[0..15], [16..31]]`,
  `ep_group = [[0..31]]`, `cfg_pairs = [[r, r+16] for r in 0..15]`. Only the sub-kernel that issues a collective
  touches its staging buffers.

## 5. Layer loop: a real loop (decided, verified in simulator and neuronx-cc)

```
x_tok, temb → embed (video/audio embedders fp32-exact, + static x0_text, temb into cols [0,64)) → X
glue: enter(attn, layer 0)
nl.fori_loop(0, 40, body, unroll=False):     # one traced body for all 40 layers
    body(l):
        lref = LayerRef from ltab row l      # DMA ltab[l] (scalar_offset=l) + scalar_load
        attn_block(xn, yo, lref, ...)        # traced ONCE (one weight stack for all 40 layers, slots)
        glue: leave(attn) + enter(mlp)       # fused per tile: X ← res·X + post⊗yo; logits; pre; xn
        nl.if_else(lref.is_moe, moe_block(...), dense_mlp_block(...))   # each traced once
        glue: leave(mlp) + enter(attn, l+1)  # at l = 39 the enter half is skipped (if_else)
head: final_norm(w+1) + final_linear (fp32-exact) → v [S, 64] fp32
```
- Why not unrolled: attention alone is ~245k instructions per call fully unrolled (attn.md). 40 unrolled layers would
  be ~10M+ instructions per program, over the neuronx-cc limit (NCC_EVRF007, ~5M) and with hours of compile time.
  With the rolled loop, every block is traced once. Instruction budget per program: glue ≤ 60k,
  attention ≤ 300k, dense MLP ≤ 150k, MoE ≤ 300k, about 0.8M in total. Compile time for the full kernel will be
  measured with the skeleton (milestone 3). Small probes compile in 3-5 s.
- **Consequences for sub-kernels:**
  1. The layer is a runtime value. Every argument derived from it (`lref.l`, slots, indices) may be an `NkiScalar`.
     Select per-layer weights only through dynamic HBM offsets: `t.ap(pattern=..., offset=..., scalar_offset=s,
     indirect_dim=0)` or `t[nl.ds(s, n)]`. No Python `if layer == ...`.
  2. A per-layer constant (e.g. a static per-layer softmax shift) must be a stacked tensor ([40, ...], loaded by
     `lref.l`), never a Python constant.
  3. The block must be callable inside `nl.fori_loop` and `nl.if_else` bodies: no Python state that crosses
     iterations, no return values (write into dst / ws), collectives allowed.
  4. Each block also gets a standalone `@nki.jit` test entry with `lref` from Python ints. Both int and NkiScalar
     must work.
- `LayerRef` (frozen dataclass; fields are int or NkiScalar): `l`, `is_moe`, `dense_idx` (0..3), `moe_idx` (0..35),
  `attn_slot = (v, a, t)`, `mlp_slot = (v, a, t)` (dense-MLP slots).
  They are read from `ltab [40, 12] int32` (runtime HBM input, constant): columns
  0 l, 1 is_moe, 2 dense_idx (0 for MoE layers), 3 moe_idx (0 for dense layers), 4-6 attn_slot v/a/t, 7-9 mlp_slot
  v/a/t (0 for MoE layers), 10-11 zero.
- Slot numbering: dense layers 0, 1, 38, 39 have d = 0, 1, 2, 3. Then attn_slot(l, m) = 3d + m for dense layers
  and 12 + (l − 2) for MoE layers (all three modalities point to the same slot). mlp_slot(d, m) = 3d + m.
  moe_idx = l − 2. Modality m: 0 video, 1 audio, 2 text. For a pad row, use the text slot or skip the row.
- No next-layer prefetch is needed in v1. All weights are HBM-resident and replicated (section 7), the big weights
  are streamed per tile inside the blocks anyway, and the small per-layer glue weights take a few µs to load. If the
  memory fallback (dense weights sharded over CP-16) is ever needed, the layer-(l+1) all-gather goes into the body
  with a ping-pong buffer selected by `l % 2`.

## 6. Weight packing (stacked HBM inputs; straight from checkpoint tensors)

Rule: all linear weights are stored **K-major (W^T = [in, out])**, the layout a TensorE stationary/moving operand
loads with contiguous rows. Otherwise each tensor keeps the checkpoint's order: q|k|v blocks, head h at h·128+d,
modality m at checkpoint block m, flat expert id = head·256 + expert. Norm gains are stored as (w + 1) in fp32. The
+1 is done in fp32 exactly as in the reference, so the result is bit-identical. Owners may ask for a different
layout. Each module exports a pack function, `pack_<block>(get, cfg, rank) -> dict[str, torch.Tensor]`, where
`get(name)` returns a checkpoint tensor. The dit packer stacks the results and writes per-rank files.

### attention — 48 slots
| tensor | shape | dtype | from |
|---|---|---|---|
| `attn_wqkv` | [48, 3072, 9216] | bf16 | `attention.linear_qkv.weight` [M·9216, 3072], block m, transposed |
| `attn_wg` | [48, 3072, 24] | bf16 | `attention.linear_g.weight` [M·24, 3072] |
| `attn_wo` | [48, 3072, 3072] | bf16 | `attention.linear_proj.weight` [M·3072, 3072] |
| `attn_qgain`, `attn_kgain` | [48, 128] | fp32 | `q_norm` / `k_norm` weight [M·128] + 1 |
| `attn_sink` | [40, 24] | fp32 | `attention.sinks` [1, 24] (per layer, not per modality) |
| `attn_shift` | [40, 24] | fp32 | softmax shift M = 1.01·√128·max\|qgain\|·max\|kgain\| over the layer's slots (pack_attn) |

### MLP — dense: 12 slots; MoE: 36 layers
| tensor | shape | dtype | from |
|---|---|---|---|
| `dmlp_wug` | [12, 3072, 16384] | bf16 | `mlp.up_gate_proj.weight` [3·16384, 3072], de-interleaved to [gate 8192 \| up 8192] (gate = checkpoint rows ::2, up = 1::2) |
| `dmlp_wd` | [12, 8192, 3072] | bf16 | `mlp.down_proj.weight` [3·3072, 8192] |
| `moe_wsplit` / `moe_wmerge` | [36, 3072, 3072] | bf16 | `split_linear` / `merge_linear` |
| `moe_router` | [36, 12, 256, 768] | bf16 | `moe_mlp.gate` [12·256, 256] fp32: per head W^T (d × 256 experts) split hi \| mid \| lo bf16 (sum = fp32 exactly) |
| `moe_bias` | [36, 3072] | fp32 | `router.expert_bias_ema` (selection bias, as in the golden harness) |
| `moe_wg`, `moe_wu` | [36, 96, 256, 1280] | bf16 | `moe_mlp.W_gate` / `W_up` [3072, 256, 1280], this rank's 96 experts |
| `moe_wdn` | [36, 96, 1280, 256] | bf16 | `moe_mlp.W_down` [3072, 1280, 256] |
| `moe_sh_w1` / `moe_sh_w2` | [36, 3072, 2560] / [36, 1280, 3072] | bf16 | `shared_expert_fc1` / `fc2`; fc1 de-interleaved to [gate 1280 \| up 1280] |
| `moe_msh_w1` / `moe_msh_w2` | [36, 3, 3072, 2560] / [36, 3, 1280, 3072] | bf16 | `modality_specific_shared_expert` fc1 [3·2560, 3072] (de-interleaved [gate \| up]) / fc2 [3·3072, 1280] |
| `moe_place` | [36, 96] | int32 | runtime: flat expert id per local slot per layer (default contiguous [96r, 96r+96)); the rank's head set is fixed |

EP shard default: rank r holds flat experts [96r, 96r + 96), contiguous. The MoE block owns the placement through
`moe_place` (EPLB style, within the head structure); the packer uses it. Packing functions: `pack_attn`,
`pack_mlp` + `mlp_workspace`.

### glue, for completeness
`mhc_phi [40, 2 (attn, mlp), 128, 96, 3·48] bf16`: φ'_m = (mhc_norm(m) + 1) ⊙ φ_branch for m = video, audio,
text (identical on MoE layers), K split as k = 128·j + p; per modality hi bf16 (24) | lo bf16 (24) (≈ fp32).
The logits of all 3 modalities are computed for every tile and selected per row, so the code has no control flow.
`mhc_coef [40, 2, 32] fp32` = α_pre·s, α_post·s, α_res·s, 0 (s = 1/√12288), bias_pre[4] at 4, bias_post[4] at 8,
bias_res[16] at 12, then 0 padding.
`attn_gain [40, 4, 3072] fp32` (attention.pre_norm + 1 per modality, row 3 = pad = 0) and `mlp_gain [40, 4, 3072]`
(mlp.pre_norm + 1); gathered per row by row_mod (indirect DMA), so xn pad rows come out exactly 0.
Embedders: video [48, 12288] and audio [64, 12288] W^T split hi|lo bf16, plus biases. The text embedder
[5120, 12288] fp32 is used by the once-per-request `magi2_text_embed` kernel, which writes `x0_text`.
Head: final_norm_{video,audio} + 1 folded into final_linear_{video,audio}, W^T split hi|lo, video padded 48 → 64.

## 7. HBM budget per rank (24 GiB = 25.8 GB)

| item | GB |
|---|---|
| attention weights, 48 slots × 75.6 MB | 3.63 |
| dense MLP weights, 12 slots × 151 MB | 1.81 |
| MoE non-expert weights, 36 × 135 MB | 4.87 |
| experts, 96 per rank × 36 layers × 1.97 MB | 6.79 |
| glue weights + text embedder (fp32) | 0.37 |
| **weights total** | **17.5** |
| glue activations: X [S,12288] bf16 91 MB, x0_text 91 MB, xn 23, yo 23, coef [S,32] fp32, v [S,64] fp32 | 0.23 |
| attn workspace (cap) | 1.5 |
| MLP workspace (cap) | 2.0 |
| text encoder (on device) | 2.0 |
| left for runtime, NEFF, sampler, decoders | ~2.6 |

The fallback if this does not fit: shard the attention / dense-MLP weights over CP-16 and all-gather
under the previous layer. That saves up to ~6 GB.

## 8. Giga kernel I/O (per rank, per step) and the host protocol (v1.2)

Kernel `magi2_giga_step(x_tok, temb4, x0g, txt_idx, rope, seg, row_mod, ltab, <weights of section 6>)`:
- runtime per step: `x_tok [S, 64] fp32` (the reference's `x[:, :64]` rows: video channels in [0,48) with 48..63
  zero, audio [0,64), text/pad rows 0; = the sampler state x) and `temb4 [4, 64] bf16` (time embedding of a
  video / audio / text / pad row: sinusoid(t/1000), sinusoid(t/1000), sinusoid(0), 0; gathered per row in-kernel).
- constant per request: `x0g [cp * T, W / cp] bf16` (T = text_max = 1792): the branch's text pre-adapter rows by
  column slice, made on the device by `magi2_text_rows` (each CP rank embeds slice c = its CP index, fp32 Linear
  via bf16 hi/mid/lo products, all-gathered in-kernel); `txt_idx [S, 1] int32` (a text row's index in the branch
  text, 0 elsewhere), `rope [S, 96] fp32`, `seg [1, 4]`, `row_mod [S, 1]` (giga_cfg.rank_tables).
- constant: `ltab [40, 12] int32` and the weights of section 6.
- output: `v [S, 64] fp32` = the reference post-adapter rows (video cols [0,48), audio [0,64), others 0).
- weights (v1.3, 2026-12-07): the glue/attention/dense inputs of section 6 (`emb_*`, `mhc_phi`, `mhc_coef`,
  `attn_gain`, `mlp_gain`, `head_w`, `attn_*`, `dmlp_wug`, `dmlp_wd`) then the 12 `MOE_WEIGHTS` of magi2_moe_block
  (`moe_wsplit, moe_wmerge, moe_router, moe_bias, moe_wg, moe_wu, moe_wdn, moe_sh_w1, moe_sh_w2, moe_msh_w1,
  moe_msh_w2, moe_place`; the placeholder `ph_w` is gone). Keyword options: `cfg_name`, `rolled`, `debug_x` (also
  return the final residual X), `skip` (profiling only: comma list of attn / mlp / moe).

Host protocol (`Magi2NeuronPipeline`), implemented by
`difflet/backends/neuron/ops_impl/magi2/dit.py: Magi2GigaDiT`:
- `Magi2GigaDiT(checkpoint_root, *, cfg_name, device, video_thw, n_audio, timesteps, exec_mode, layers=None,
  debug_x=False, skip="")`; `load(rank)` packs and uploads this rank's weights (MoE experts: only the rank's EP
  rows, read with safetensors get_slice). `layers` (a truncated model) and `debug_x` are for parity runs;
- `prepare(context [1, n, 5120] bf16 on the device, layout, rank)` once per request: tables, rope rows, x0g
  (text-rows op on the device);
- `dit(x [S, 64] fp32, t/1000 (0-d fp32), step) -> v [S, 64] fp32` once per step: one giga op launch inside
  `torch.compile(backend="neuron", fullgraph=True)`. temb4 = row `step` of a table built on the host from the
  schedule (`Magi2GigaDiT(..., timesteps=<t/1000 [steps]>)` or `dit.set_timesteps(...)`); without it the row is
  built from `timestep` on the first use of each step index (one device-to-host read).
- The rope rows and the temb table are constants of the configuration / schedule computed once on the host in
  fp32 exactly as the reference (device sin/cos of arguments up to ~1000 rad would not be exact).
CFG between rank r and r+16 and the FlowUniPC update run in the device sampler graph.

Residual stream (glue internal, listed for reference): `X [S, 12288] bf16` shared_hbm, stream n = columns
[3072n, 3072n + 3072), updated in place. mHC coefficients of the current sub-block (post[4], res[16] in bf16 values)
go in `coef [S, 32] fp32`. Sinkhorn runs batched over a program's tiles ([128, tiles·16]), off the per-tile path.

## 9. Verified (CPU NKI simulator + offline neuronx-cc 2.29 compile for trn2; no device)

Verified with small NKI probe kernels (compile + simulator):
- `probe_loop.py`: `nl.fori_loop` layer loop with a runtime layer index into a stacked HBM weight
  (`.ap(scalar_offset=l)`), a nested rolled tile loop with runtime bounds from an int32 table, the LNC2 program
  split with `nki.lnc.core_barrier`. LNC1 and LNC2 simulation give max err 4.8e-7. Compiles at LNC2.
- `probe_cc_loop.py`: `all_gather` inside a rolled `fori_loop`, multi-rank simulation (4 ranks) gives max err 0.
  Compiles.
- `probe_layers.py`: the planned structure: fori over layers, DMA of the ltab row by scalar_offset, scalar_load of
  is_moe/slot, `nl.if_else(is_moe, all_reduce branch, all_gather branch)`, weight by slot, barriers between phases.
  4-rank simulation at LNC1 and LNC2 gives max err 4.9e-7. neuronx-cc compiles it at LNC1 and LNC2 (3 s each).
- Not yet verified: runtime behaviour on device (fori/if_else overhead, LNC2 barrier cost). That needs a device
  window.
