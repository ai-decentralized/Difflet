#!/usr/bin/env bash
# One cell end to end on its device or devices (cellx.sh's steps): compile, 10-step smoke, then
# the timed run of <variant> and, where the suite has it, of <variant>_E1 (--teacache-online-delta
# 0.6) on the same cache; collect.py and score.sh after each timed run. A busy device or CPU slice
# is retried. A variant without an _E1 twin (A, A8: no TeaCache) runs alone.
# usage: seqx.sh <devices> <model> <variant>    devices: one, or a comma list (cellx.sh's rules)
#   env ROOT, SRC, OUT, PY, EXTRA, QUANT_TARGETS, TIMEOUT, FORCE_DEVICES: as cellx.sh; PHASE=all|prep|timed
#   DRY_RUN=1: every step's command as cellx.sh prints it; nothing is run, logged or written
# Start detached (a cell runs for hours): README.md has the command.
set -u
DEVS=$1 M=$2 V=$3
HERE=$(dirname "$(realpath -- "${BASH_SOURCE[0]}")")  # the scripts and suites/, symlinks resolved
# the work root (cache/, out/, locks/, logs/, progress.log); absolute, as OUT below
ROOT=$(realpath -m -- "${ROOT:-/mnt/nvme/difflet-bench/cp-kernels-eval}")
# the cell's directories as cellx.sh names them: both resolve the same exported SRC and OUT
SRC=${SRC:-$HERE/../..} OUT=${OUT:-$ROOT/out}
SRC=$(cd "$SRC" && pwd) || exit 3
OUT=$(realpath -m -- "$OUT") TAG=$(basename "$SRC")
export ROOT SRC OUT
PY=${PY:-/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python}  # never reassign an exported PY: cellx.sh runs the engine with it
CPUS= NCORES=0
for D in ${DEVS//,/ }; do  # the devices' CPU slices (cellx.sh's formula), for collect and score
  if [ "$D" -lt 8 ]; then L1=$((48 + 6 * D)) L2=$((144 + 6 * D)); else L1=$((6 * D - 48)) L2=$((6 * D + 48)); fi
  CPUS+=${CPUS:+,}$L1-$((L1 + 5)),$L2-$((L2 + 5)) NCORES=$((NCORES + 4))
done
DRY=${DRY_RUN:-} LOG=$ROOT/progress.log
[ -z "$DRY" ] || LOG=/dev/null
[ -n "$DRY" ] || mkdir -p "$ROOT/logs" || exit 3  # a new work root: progress.log, the .done files
log() { echo "$(date -u '+%F %T') [dev $DEVS $TAG $M] $*" | tee -a "$LOG"; }
step() {  # <mode> <variant>
  local rc=75 i
  for i in $(seq 60); do  # busy (75): wait up to 30 min
    "$HERE/cellx.sh" "$M" "$2" "$1" "$DEVS"; rc=$?
    [ $rc -eq 75 ] || break; sleep 30
  done
  log "$2 $1 exit $rc"; return $rc
}
RUNS=("$V")
! grep -q "^  ${V}_E1:" "$HERE/suites/$M.yaml" || RUNS+=("${V}_E1")
PHASE=${PHASE:-all}  # prep: compile + smoke only; timed: the timed runs only (after every compile is done)
log "$V start ($PHASE)"
if [ "$PHASE" = timed ] || { step compile "$V" && step smoke "$V"; }; then
  [ "$PHASE" = prep ] || for X in "${RUNS[@]}"; do
    step timed "$X" && [ -z "$DRY" ] || continue
    W=$OUT/$TAG/$M-$X
    # collect.py counts WORLD = 4 [teacache] stats lines a request (one a rank): here, the cell's cores
    taskset -c "$CPUS" "$PY" -B -c 'import sys; sys.path[0] = sys.argv[1]; import collect
collect.WORLD = int(sys.argv[2]); sys.exit(collect.main(sys.argv[3:]))' \
      "$HERE" "$NCORES" "$W" "$M" "$ROOT/cache/$TAG/$M-${X%_E1}" > "$W/collect.log" 2>&1
    log "$X collect exit $?"
    taskset -c "$CPUS" bash "$HERE/score.sh" "$W" "$M" > "$W/score.log" 2>&1
    log "$X score exit $?"
  done
fi
log "$V done ($PHASE)"
[ -n "$DRY" ] || touch "$ROOT/logs/$TAG-$M-$V.$PHASE.done"
