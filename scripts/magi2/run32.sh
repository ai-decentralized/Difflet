#!/bin/bash
# 32-rank launcher for one half trn2.48xlarge (32 LNC2 cores): run32.sh LOG script.py [args...]
#   MAGI2_PYTHON  python of the Neuron env (default: python3 on PATH; its bin dir must also hold neuronx-cc)
#   MAGI2_CORES   NEURON_RT_VISIBLE_CORES (default 0-31)      MAGI2_PORT  torchrun master port (default 29500)
#   DIFFLET_COMPILE_CACHE  compile cache dir (default: $MAGI2_WORK/cache)
set -u
LOG=$1; shift
cd "$(dirname "$0")/../.." || exit 1
PY=${MAGI2_PYTHON:-$(command -v python3)}
export PATH=$(dirname "$PY"):$PATH PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
export NEURON_RT_VISIBLE_CORES=${MAGI2_CORES:-0-31} TORCH_DEVICE_BACKEND_AUTOLOAD=0
export DIFFLET_COMPILE_CACHE=${DIFFLET_COMPILE_CACHE:-${MAGI2_WORK:-magi2_work}/cache}
echo "start $(date -u +%FT%TZ) $*" > "$LOG"
"$PY" -m torch.distributed.run --nproc-per-node 32 --master-port "${MAGI2_PORT:-29500}" "$@" >> "$LOG" 2>&1
rc=$?
echo "JOB EXIT $rc $(date -u +%FT%TZ)" >> "$LOG"
exit $rc
