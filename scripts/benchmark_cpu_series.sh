#!/bin/bash
# Minimal CPU comparison required for the GPU assignment: one MPI-20 run.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
m=${1:-1600}; n=${2:-2400}; tolerance=${3:-1e-8}
mkdir -p results/bench logs/bench
stem="mpi_p20_t1_${m}_${n}_r1"
if [ -e "results/bench/$stem.rank0.json" ]; then
    printf 'Results already exist: %s. No duplicate job submitted.\n' "$stem"
    exit 1
fi
bsub -n 20 -x -R 'span[hosts=1]' -W 00:05 -oo "$PWD/logs/bench/$stem.out" -eo "$PWD/logs/bench/$stem.err" bash "$PWD/scripts/benchmark_cpu.sh" mpi 20 1 "$m" "$n" 1 "$tolerance"
