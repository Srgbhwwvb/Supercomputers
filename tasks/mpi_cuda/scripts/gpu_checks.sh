#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
# This script is executed once per MPI rank by mpisubmit.pl.
export DUMP_SOLUTION=1 SOLVER_TOL=1e-8
m=$1; n=$2; procs=$3
export EXPECTED_PROCS="$procs"
export OUT_PREFIX="$PWD/results/check/gpu${procs}_${m}_${n}"
exec ./bin/gpu "$m" "$n"
