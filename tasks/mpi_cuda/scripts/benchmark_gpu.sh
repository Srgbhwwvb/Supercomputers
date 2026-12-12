#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
procs=$1; m=$2; n=$3; repetition=$4; tolerance=$5
export EXPECTED_PROCS="$procs"
unset DUMP_SOLUTION
export SOLVER_TOL="$tolerance"
export OUT_PREFIX="$PWD/results/bench/gpu_p${procs}_t1_${m}_${n}_r${repetition}"
monitor_pid=''
if [ "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}" = 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 1 > "$OUT_PREFIX.utilization.csv" 2>&1 &
    monitor_pid=$!
fi
trap 'if [ -n "$monitor_pid" ]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; fi' EXIT
./bin/gpu "$m" "$n"
