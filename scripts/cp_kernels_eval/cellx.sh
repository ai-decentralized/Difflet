#!/usr/bin/env bash
# CP-kernel eval 2026-12-05: one step of one cell on one or several devices, measured the way
# arms A and B were on 11-18 / 11-22 (a port of origin/exp/arm-e-mxfp8-constmax-teacache:scripts/arm_e/run.sh):
# "difflet compile", then ONE "difflet generate --requests" process with two identical requests.
# Request 2 is the measured one (DiT step, warm e2e): the model is resident by then.
#
# usage: cellx.sh <model> <variant> <compile|smoke|timed> <devices>
#   devices   one device (0-15) or a comma list, e.g. 6,7 or 8,9,10,11. The cell gets every core
#             of every device, in list order: rank r runs on the r-th core (runtime.bind_core) and
#             tp is the innermost mesh axis, so with 4 cores a device a TP4 group is one device and
#             a CP group has one core of each; a TP8 group is two devices. The world size of the
#             cell (tp x cp x cfg, as the tree's CLI counts it: argvx.py) must be exactly the
#             cores, in every mode. Accepted lists: one device; a pair 2k,2k+1 (neuron-ls: directly
#             linked; on 9,10, not linked, the first collective of a Wan 2.2 TP8 run failed with
#             "replica group signature mismatch"); a quad 4k,4k+1,4k+2,4k+3. Any other list
#             (order included) is refused unless FORCE_DEVICES=1.
#             Nothing but NEURON_RT_VISIBLE_CORES is set for a multi-device cell: the earlier
#             launches set no more (LNC stays the host's 2; the --requests router gives its
#             worker NEURON_RT_ROOT_COMM_ID and NEURON_RT_NUM_CORES itself).
#   model     qwen_image flux wan21 wan22 hunyuan_video hunyuan_video_15
#   variant   a variant of suites/<model>.yaml. The flags are the suite's recipe + the variant's
#             args, resolved by argvx.py with the tree's bench code (what "difflet bench run
#             --dry-run" prints); the recipe's "threads" is not applied (OMP_NUM_THREADS unset)
#   compile   difflet compile <compile argv> --cache-dir C
#   smoke     one request, 10 steps -> W/smoke.<ext>: a first look at a new cell
#   timed     one process, two identical requests (the recipe's prompt, seed 42)
#             -> W/warm_1.<ext>, W/warm_2.<ext>; refused if a flag would not reach the worker
# Paths: C = ROOT/cache/<basename SRC>/<model>-<variant without _E1>, W = OUT/<basename SRC>/<model>-<variant>.
# Outputs in W: <mode>.log (timestamped by stamp.py), <mode>.env.txt (command, environment, tree
# sha, slice load, NEFF count before and after, exit code, start and end time); timed:
# requests.jsonl, work/ (kept), qwen_image: step_times.jsonl.
# Exit: the command's (124: timeout); 2 bad arguments; 3 refused (a previous log, no cache, the
# disk, a device list that is not accepted, a cell argvx.py rejects); 75 a device or its CPU
# slice is busy (wait and call again).
# env: ROOT (the work root; default /mnt/nvme/difflet-bench/cp-kernels-eval), SRC (code tree:
#   PYTHONPATH and cwd; default the checkout this script is in), OUT (default ROOT/out), PY,
#   TIMEOUT (default per model and mode), EXTRA (flags appended to the compile and the generate
#   argv, e.g. EXTRA=--host-text-encoder; recorded), QUANT_TARGETS (the cell's MXFP8 layer set,
#   exported as DIFFLET_QUANT_TARGETS), HF_HUB_CACHE (the hub snapshots; default /mnt/nvme/hub),
#   DRY_RUN=1 (print the command, its environment and the requests; run nothing, write nothing)
set -u
die() { echo "cellx.sh: $*" >&2; exit 2; }
refuse() { echo "cellx.sh: $*" >&2; exit 3; }
[ $# -eq 4 ] || die "usage: cellx.sh <model> <variant> <compile|smoke|timed> <devices, e.g. 6 or 6,7>"
MODEL=$1 VAR=$2 MODE=$3 DEV=$4
HERE=$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")  # the scripts and suites/, symlinks resolved
# the work root (cache/, out/, locks/, logs/, progress.log); absolute, as OUT below
ROOT=$(realpath -m -- "${ROOT:-/mnt/nvme/difflet-bench/cp-kernels-eval}")
SRC=${SRC:-$HERE/../..} OUT=${OUT:-$ROOT/out}
PY=${PY:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python}
case $MODEL in  # T: timeouts of compile and of a generate
  qwen_image|flux) T=(45m 15m) ;;
  wan21|wan22) T=(3h 2h) ;;
  hunyuan_video|hunyuan_video_15) T=(5h 2h) ;;
  *) die "unknown model $MODEL" ;;
esac
case $MODE in
  compile) TO=${T[0]} ;;
  smoke|timed) TO=${T[1]} ;;
  *) die "unknown mode $MODE" ;;
esac
case $VAR in *[!A-Za-z0-9_]*|'') die "bad variant '$VAR'" ;; esac
case $DEV in *[!0-9,]*|''|,*|*,|*,,*) die "bad device list '$DEV'" ;; esac
IFS=, read -ra DEVS <<< "$DEV"
known=1  # consecutive devices from a multiple of their count, 1, 2 or 4 of them
for i in "${!DEVS[@]}"; do
  case ${DEVS[i]} in [0-9]|1[0-5]) ;; *) die "unknown device ${DEVS[i]}" ;; esac
  [ "${DEVS[i]}" -eq $((DEVS[0] + i)) ] || known=
done
[ "$(printf '%s\n' "${DEVS[@]}" | sort -u | wc -l)" -eq ${#DEVS[@]} ] || die "a device twice in '$DEV'"
case ${#DEVS[@]} in 1|2|4) [ $((DEVS[0] % ${#DEVS[@]})) -eq 0 ] || known= ;; *) known= ;; esac
[ -n "$known" ] || [ "${FORCE_DEVICES:-}" = 1 ] || refuse "devices $DEV: not one device, a linked \
pair 2k,2k+1 or 4k,4k+1,4k+2,4k+3 (the layouts known to run); FORCE_DEVICES=1 runs it anyway"
[ -d "$SRC/difflet" ] && [ -f "$SRC/scripts/quant_bench/stamp.py" ] \
  || refuse "no difflet/ or scripts/quant_bench/stamp.py in $SRC"
SRC=$(cd "$SRC" && pwd) TAG=$(basename "$SRC") TO=${TIMEOUT:-$TO}
OUT=$(realpath -m -- "$OUT")  # the engine runs in $SRC: a relative OUT would land in the tree
C=$ROOT/cache/$TAG/$MODEL-${VAR%_E1} W=$OUT/$TAG/$MODEL-$VAR  # <v>_E1 (online delta) shares <v>'s cache
CORES= CPUS= CPULIST= prev=
for d in "${DEVS[@]}"; do
  # all 4 cores of each device; consecutive devices as one range (40-47, as the earlier runs set it)
  if [ -n "$prev" ] && [ "$d" -eq $((prev + 1)) ]; then CORES=${CORES%-*}-$((4 * d + 3))
  else CORES+=${CORES:+,}$((4 * d))-$((4 * d + 3)); fi
  # 12 CPUs per device on the device's NUMA node: the 11-18 / 11-22 slices (dev 8-15: node 0)
  if [ "$d" -lt 8 ]; then L1=$((48 + 6 * d)) L2=$((144 + 6 * d))
  else L1=$((6 * d - 48)) L2=$((6 * d + 48)); fi
  CPUS+=${CPUS:+,}$L1-$((L1 + 5)),$L2-$((L2 + 5))
  CPULIST+=${CPULIST:+,}$(seq -s, "$L1" $((L1 + 5))),$(seq -s, "$L2" $((L2 + 5)))
  prev=$d
done
NCPU=$((12 * ${#DEVS[@]}))
read -ra X <<< "${EXTRA:-}"

# Nothing of the caller's engine environment reaches the cell (what bench scrubs: SCRUB_PREFIXES
# and SCRUB_NAMES in difflet/bench/host.py). main reads switches the 11-18 list below predates:
# an exported DIFFLET_NEURON_GATHER_KV_KERNEL=0 or DIFFLET_NEURON_RING_KERNEL=0 would time
# another kernel under the cell's name.
for v in $(compgen -e); do
  case $v in DIFFLET_*|TORCH_NEURONX_*|NEURON_*|NEURONXCC_*|NKI_*|TORCHINDUCTOR_*|TORCHDYNAMO_*|\
TORCH_COMPILE_*|XLA_*) unset "$v" ;; esac
done
unset LD_PRELOAD TORCH_LOGS COLLECTIVE_BUCKETSIZE_IN_MB TN_DEBUG_COPY UNSAFE_FP8FNCAST \
  BASE_COMPILE_WORK_DIR WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
export PATH=/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin:/opt/aws/neuron/bin:$PATH
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/nvme/hub}
export NEURON_RT_VISIBLE_CORES=$CORES NEURON_NUMA_PIN=0 PYTHONPATH=$SRC
# the 11-18 scripts' list, and the CPU-only jobs' switch: exported by a caller, it would keep
# torch from loading the neuron backend
unset DIFFLET_QUANT_TARGETS DIFFLET_COMPILE_CACHE TORCH_NEURONX_NEFF_CACHE_DIR \
  TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR TORCH_NEURONX_HLO_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
  DIFFLET_NEURON_WEIGHT_STORE DIFFLET_SHARED_WEIGHTS_DIR OMP_NUM_THREADS MKL_NUM_THREADS \
  DIFFLET_EXP_ATTN_CONSTMAX DIFFLET_STEP_TIMES_FILE TORCH_DEVICE_BACKEND_AUTOLOAD
# after the unset: nproc obeys OMP_NUM_THREADS
[ "$(taskset -c "$CPUS" nproc)" = "$NCPU" ] || refuse "cpu slice $CPUS is not $NCPU threads"
# 11-18's Qwen-Image lane timed with the per-step file on
[ "$MODEL $MODE" != "qwen_image timed" ] || export DIFFLET_STEP_TIMES_FILE=$W/step_times.jsonl
# QUANT_TARGETS: the MXFP8 layer set for this cell (Wan at tp8 cannot quantize ffn.net.2)
[ -z "${QUANT_TARGETS:-}" ] || export DIFFLET_QUANT_TARGETS=$QUANT_TARGETS

ARGV=$(cd "$SRC" && "$PY" "$HERE/argvx.py" "$MODEL" "$VAR" "$MODE" "$C" "$W" "${X[@]}") || exit 3
mapfile -t ARGS <<< "$ARGV"
REQ=
[ "$MODE" != timed ] || REQ=$(cd "$SRC" && "$PY" "$HERE/argvx.py" "$MODEL" "$VAR" requests "$C" "$W") || exit 3
cmd=(/usr/bin/time -v timeout "$TO" taskset -c "$CPUS" "$PY" -m difflet.cli.main "${ARGS[@]}")
STAMP=(taskset -c "$CPUS" "$PY" "$SRC/scripts/quant_bench/stamp.py")

LOCKS=$ROOT/locks
neffs() { find "$C" -name '*.neff' 2>/dev/null | wc -l; }
describe() {
  echo "model $MODEL variant $VAR mode $MODE device $DEV cores $CORES cpus $CPUS timeout $TO"
  echo "extra '${EXTRA:-}'"
  echo "tree $SRC sha $(cat "$SRC/.src_sha" 2>/dev/null || echo unknown)"
  for d in "${DEVS[@]}"; do echo "lock $LOCKS/neuron$d.lock (exclusive)"; done
  env | grep -E '^(DIFFLET|NEURON|HF_HUB|PYTHONPATH|TORCH|OMP_|MKL_)' | sort
  echo "cache $C neffs $(neffs)"
  echo "cwd $SRC log $W/$MODE.log"
  echo "command: $(printf '%q ' "${cmd[@]}")| ${STAMP[*]}"
}
if [ -n "${DRY_RUN:-}" ]; then
  describe
  [ "$MODE" != timed ] || { echo "requests $W/requests.jsonl:"; echo "$REQ"; }
  exit 0
fi

[ ! -e "$W/$MODE.log" ] || refuse "$W/$MODE.log exists: move the run away first"
[ "$MODE" = compile ] || [ -d "$C" ] || refuse "no cache $C: compile the cell first"
[ "$(df -BG --output=avail /mnt/nvme | tail -1 | tr -dc 0-9)" -ge 100 ] \
  || refuse "less than 100 GB free on /mnt/nvme"
mkdir -p "$W" "$LOCKS"
for d in "${DEVS[@]}"; do  # every device's lock, or none: this exit drops the ones taken
  exec {fd}> "$LOCKS/neuron$d.lock"
  flock -n "$fd" || { echo "busy: $LOCKS/neuron$d.lock is held" >&2; exit 75; }
done

holders() {  # pid, its NEURON_RT_VISIBLE_CORES, its command, for every holder of the devices
  for p in $(for d in "${DEVS[@]}"; do fuser "/dev/neuron$d" 2>/dev/null; done | tr -s ' ' '\n' | sort -un); do
    v=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | sed -n 's/^NEURON_RT_VISIBLE_CORES=//p')
    echo "$p cores=${v:-unset} $(ps -o args= -p "$p" | cut -c1-100)"
  done
}
overlap() {  # the holders pinned to one of these devices' cores (every runtime opens neuron0 too)
  holders | while read -r p c rest; do
    for r in $(tr , ' ' <<< "${c#cores=}"); do
      for d in "${DEVS[@]}"; do
        [ "$r" != unset ] && [ "${r%%-*}" -le $((4 * d + 3)) ] && [ "${r##*-}" -ge $((4 * d)) ] \
          && { echo "$p $c $rest"; break 2; }
      done
    done
  done
}
snap() {  # "<cpu> <idle jiffies> <all jiffies>" of the slices' CPUs (/proc/stat: no mpstat needed)
  awk -v s=",$CPULIST," \
    '/^cpu[0-9]/ && index(s, "," substr($1, 4) ",") {
       t = 0; for (i = 2; i <= 9; i++) t += $i; print substr($1, 4), $5, t }' /proc/stat
}
IDLE=$(paste <(snap) <(sleep 2; snap) | awk '{ printf "%s %.1f\n", $1, 100 * ($5 - $2) / ($6 - $3) }')
E=$W/$MODE.env.txt
{ date '+%F %T'; describe; uptime; df -h /mnt/nvme | tail -1
  echo "holders of /dev/neuron$DEV:"; holders
  echo "cpu, % idle over 2 s:"; echo "$IDLE"; } > "$E" 2>&1
busy=$(overlap)
# every CPU of the slices at least 90% idle
awk -v n="$NCPU" '$2 < 90 { bad = 1 } END { exit bad || NR != n }' <<< "$IDLE" \
  || busy+="${busy:+; }cpus $CPUS below 90% idle"
if [ -n "$busy" ]; then
  echo "busy: $busy" | tee -a "$E" >&2
  exit 75
fi

if [ "$MODE" = timed ]; then
  echo "$REQ" > "$W/requests.jsonl"
  rm -f "$W/step_times.jsonl"
fi
( cd "$SRC" && "${cmd[@]}" 2>&1 | "${STAMP[@]}"
  exit "${PIPESTATUS[0]}" ) > "$W/$MODE.log" 2>&1
rc=$?
{ echo "neffs after $(neffs)"; uptime; echo "exit $rc $(date '+%F %T')"; } >> "$E"
exit $rc
