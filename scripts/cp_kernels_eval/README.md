# The CP-kernel eval

The const-max CP attention kernels against arms A and B of the reference doc, per model: the DiT
step, the warm e2e and the quality against the CPU fp32 reference. These are the files of the run
of 2026-12-05 (main 4b9ba92d, trn3.48xlarge).

| variant | what |
|---|---|
| `A` | bf16, `--attention cte`, no TeaCache, at TP4 on one device (HunyuanVideo 1.5: TP2xCFG2) |
| `B` | `--quant mxfp8 --attention const-max` and TeaCache, same layout |
| `C1` | B's flags at TP2xCP2, `--cp-mode gather_kv` |
| `C2` | B's flags at TP2xCP2, `--cp-mode ring` |
| `A8`, `B8` | A and B at TP8, on 2 devices |
| `C1x4`, `C2x4` | C1 and C2 at TP4xCP4, on 4 devices |
| `B8c` | HunyuanVideo 1.5: B at TP4xCFG2, on 2 devices |
| `C1t4x2`, `C2t4x2` | HunyuanVideo 1.5: C1 and C2 at TP4xCP2, on 2 devices |
| `C1t4x2c`, `C2t4x2c` | HunyuanVideo 1.5: C1 and C2 at TP4xCP2xCFG2, on 4 devices |
| `C1t8x2`, `C2t8x2` | HunyuanVideo 1.5: C1 and C2 at TP8xCP2, on 4 devices (did not run, below) |
| `A16`, `B16` | HunyuanVideo 1.5: A and B at TP16, on 4 devices |
| `A16c`, `B16c` | A and B at TP8xCFG2, on 4 devices (Wan 2.1, Wan 2.2, HunyuanVideo 1.5) |

A TeaCache variant `<v>` runs `--teacache-cadence 2` and its twin `<v>_E1` runs
`--teacache-online-delta 0.6` on the same compile cache; `A`, `A8`, `A16` and `A16c` have no twin.
`A8`, `B8`, `C1x4` and `C2x4` are in every suite but LTX-2's (Wan 2.2 and HunyuanVideo 1.0 ran
them on 2026-12-05 because their `C1` cell at TP2xCP2 did not fit one device as-is; the other
four models on 2026-12-06). HunyuanVideo 1.5 has no mxfp8 in any arm. The FLUX suite
has no C1. LTX-2 has `A` and `B` only, and `cellx.sh` has no case for it: its suite loads, its
cells were not run.

| file | what |
|---|---|
| `suites/<model>.yaml` | the variants: flags on top of the model's recipe in `difflet/bench/recipes.yaml`; valid `difflet bench` suite files |
| `seqx.sh` | one cell end to end: `seqx.sh <devices> <model> <variant>` |
| `cellx.sh` | one step of a cell: `cellx.sh <model> <variant> <compile\|smoke\|timed> <devices>`; the environment, the device locks, the busy checks |
| `argvx.py` | the `difflet` argv of a cell, from its suite, through the tree's own CLI checks; `--self-test` |
| `collect.py` | `timed.log` -> `results.json`; `--self-test` |
| `score.sh` | request 2 against the CPU fp32 reference -> `quality.json` |
| `report.py` | `report.py <work root>`: every cell -> `<work root>/report/tables.md`, `data.json`; `--self-test` |
| `doc_ab.json` | the reference doc's arm A and arm B numbers on one device (A of 2026-11-18, B of 2026-11-22). They were not re-run: `report.py` prints them as the "(doc)" rows |

`report.py` calls `<v>` E2 and `<v>_E1` E1, as the reference doc does.

## Measurement

`difflet compile` into the cell's cache, a 10-step smoke, then one `difflet generate --requests`
process with two identical requests (the recipe's prompt, seed 42). Request 2 is the reported one,
the model being resident by then: the DiT step (its loop time over its steps, skipped steps
counted) and the warm e2e (per model: `collect.py`'s docstring). Quality is request 2's output and
final latents against the CPU fp32 reference, `<REFS>/<model>/<shape>/` (`REFS`: default
`/mnt/nvme/difflet-sage-bench/refs`), by `scripts/compare_difflet_runs.py`: PSNR, SSIM, latent
cosine. `results.json` lists as `problems` what makes a cell invalid: outputs that
differ between the two requests, half the steps or more skipped, a `--cp-mode` whose const-max
kernel the compile cache never traced.

## Runs

The scripts run the checkout they are in (`SRC`: another tree) with
`/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python` (`PY`) and the hub snapshots in
`/mnt/nvme/hub` (`HF_HUB_CACHE`), offline. They write under the work root `ROOT` (default
`/mnt/nvme/difflet-bench/cp-kernels-eval`): `cache/<tree>/<model>-<variant>`,
`out/<tree>/<model>-<variant>` (`OUT`: another output root), `locks/`, `logs/`, `progress.log`.
`<tree>` is the tree's directory name. `<mode>.env.txt` records the tree's `.src_sha` file (the
run wrote the commit and the local change into it by hand), `unknown` without it. Keep `ROOT` on
`/mnt/nvme` (the 100 GB free-space check reads it) and use one work root per host: the device
locks are in it.

Device d is cores 4d..4d+3 at LNC=2 and gets 12 CPUs on its NUMA node. A cell takes one device, a
linked pair `2k,2k+1` or a quad `4k,4k+1,4k+2,4k+3`, and its world size (tp x cp x cfg) must equal
their cores; any other list is refused unless `FORCE_DEVICES=1` (TP8 on 9,10, not linked, failed
at its first collective). A busy device or CPU slice is retried for 30 min.

```bash
cd <checkout>
export ROOT=/mnt/nvme/difflet-bench/cp-kernels-eval
E=scripts/cp_kernels_eval; mkdir -p $ROOT/logs

# Every step's command, environment and requests; nothing is run or written.
DRY_RUN=1 $E/seqx.sh 5 wan21 C1

# One device, a pair, a quad: compile, smoke, the timed runs of <variant> and <variant>_E1,
# collect.py and score.sh after each.
( setsid nohup $E/seqx.sh 5 wan21 C1 >> $ROOT/logs/wan21-C1.log 2>&1 < /dev/null & )
( setsid nohup $E/seqx.sh 8,9,10,11 wan22 C1x4 >> $ROOT/logs/wan22-C1x4.log 2>&1 < /dev/null & )

# PHASE=prep: compile and smoke only. PHASE=timed: the timed runs only (the cache is the cell's,
# whatever devices compiled it). Started detached like the above.
PHASE=prep $E/seqx.sh 14,15 hunyuan_video B8
PHASE=timed $E/seqx.sh 6,7 hunyuan_video B8

# The tables.
python3 $E/report.py $ROOT
```

`EXTRA` is appended to the compile and the generate argv. `QUANT_TARGETS` is the cell's MXFP8
layer set (exported as `DIFFLET_QUANT_TARGETS`). `TIMEOUT` replaces the per-model timeout of a
step.

Notes of the 2026-12-05 run, needed to repeat its cells:

- Wan 2.2 `C1` and `C2` ran with `EXTRA=--host-text-encoder OUT=$ROOT/out-hte`. As-is, C1's smoke
  logged 836 device allocation failures at 38.3 s per step; with the flag, none at 7.7 s. C2 was
  not run as-is.
- HunyuanVideo 1.5 at 480x848x121 has 49,290 image tokens, not a multiple of 4: `C1x4` and `C2x4`
  fail at compile (gather_kv and ring floor the shard; only ulysses checks divisibility).
  `C1t8x2` and `C2t8x2` compile, then every rank aborts at the first graph execution on a Neuron
  runtime assertion (`encd_mesh_inc_sema`, `tdrv/encd.c:4751`); plain TP8 and TP4xCP2xCFG2 run.
- The 16-core baselines (2026-12-07): TP16 runs only where 16 divides the attention heads, which
  among the six models with C cells is HunyuanVideo 1.5 (16 heads; LTX-2 has 32, not run).
  Qwen-Image, FLUX and HunyuanVideo 1.0 have 24 and Wan has 40: the config's heads check refuses
  the layout (`check_heads_divide_tp`, FLUX has its own; `difflet plan --total-cores 16` lists it
  as rejected). The models with two CFG passes run TP8xCFG2 instead (`A16c`, `B16c`), both passes
  at the same time; Wan's TP4xCP4 cells run them one after the other. FLUX and HunyuanVideo 1.0
  are guidance-distilled and Qwen-Image runs without true CFG here (with it the CLI refuses
  TeaCache), so these three have no 16-core single-request layout without CP. Wan `B16c` needs
  the `QUANT_TARGETS` of `B8` (below). Not run: Wan TP8xCFG2 with `--sp`, which the planner lists.
- A suite variant with `cp-kernel:` (#232) loads only in a tree that has the flag: the other
  trees' loaders refuse the whole suite. Keep such a variant out of a suite that other trees run.
- Wan 2.1 and Wan 2.2 `B8` need
  `QUANT_TARGETS='blocks\.\d+\.attn2\.(to_q|to_k|to_v);blocks\.\d+\.ffn\.net\.0\.proj'`:
  `ffn.net.2` cannot be quantized at tp8 (K per rank 1728, not a multiple of 128:
  `difflet/quant/targets.py`).
- Arm A (`A`, `A8`, `A16`, `A16c`) needs a tree whose `attention()` defaults to the Vector-engine exp
  (`vector_exp: bool = True` in `difflet/backends/neuron/ops_impl/attention.py`): main has no
  switch.
- The HunyuanVideo ring cells (1.0 `C2`, `C2x4`; 1.5 `C2`, `C2t4x2`, `C2t4x2c`) need
  `_RING_KERNEL_MAX_SEQ` raised from 16384 to 33792 in a local tree (the same file): they have
  33,660, 16,830 and 24,645 image rows per rank, and above the limit the permute loop runs
  without a message (`collect.py` then lists the cell's missing kernel).
- HunyuanVideo 1.0 `C1` at TP2xCP2 does not fit one device: its smoke ran with allocation retries
  (207 failures; 29 with `--host-text-encoder`) and was stopped twice, so it has no timed run.
- `report.py` reads that run's layout: trees named `main`, `main-vexp` (arm A) and `main-ringmax`
  (the HunyuanVideo ring cells), Wan 2.2 `C1` / `C2` under `out-hte/`, the image cells' first
  timing under `out-first/`. Any other cell under `out/` is in tables 4 and 6b only.
