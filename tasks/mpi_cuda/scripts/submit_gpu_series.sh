#!/bin/bash
# Submit the fixed main GPU series independently of all CPU jobs.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
mkdir -p results/bench logs/bench
previous=''
for rep in 1 2 3; do
    for procs in 1 2; do
        stem="gpu_p${procs}_t1_1600_2400_r${rep}"
        if [ -e "results/bench/$stem.rank0.json" ]; then
            printf 'Results already exist: %s. Use a fresh checkout.\n' "$stem"
            exit 1
        fi
        dependency=()
        if [ -n "$previous" ]; then dependency=(-w "done($previous)"); fi
        response=$(bsub -n "$procs" -R 'span[hosts=1]' -gpu "num=${procs}:mode=exclusive_process" -W 00:05 "${dependency[@]}" -oo "$PWD/logs/bench/$stem.out" -eo "$PWD/logs/bench/$stem.err" mpirun --bind-to none -np "$procs" "$PWD/scripts/benchmark_gpu.sh" "$procs" 1600 2400 "$rep" 1e-8)
        printf '%s\n' "$response"
        previous=$(printf '%s\n' "$response" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' | tail -1)
        [ -n "$previous" ] || exit 1
        printf '%s\t%s\n' "$previous" "$stem" >> logs/gpu_jobs.tsv
    done
done
