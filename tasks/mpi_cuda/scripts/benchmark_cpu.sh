#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
version=$1; procs=$2; threads=$3; m=$4; n=$5; repetition=$6; tolerance=$7
export EXPECTED_PROCS="$procs"
unset DUMP_SOLUTION
export SOLVER_TOL="$tolerance"
export OUT_PREFIX="$PWD/results/bench/${version}_p${procs}_t${threads}_${m}_${n}_r${repetition}"
printf 'HOST ';hostname
if [ "$version" = seq ]; then
    exec ./bin/seq "$m" "$n"
elif [ "$version" = omp ]; then
    exec ./bin/omp "$m" "$n" "$threads"
else
    exec mpirun --map-by core --bind-to core -np "$procs" "./bin/$version" "$m" "$n" "$threads"
fi
