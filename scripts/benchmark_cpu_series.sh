#!/bin/bash
# Fixed-grid series: bash scripts/benchmark.sh M N repetitions tolerance
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
m=${1:?Specify M}; n=${2:?Specify N}; repetitions=${3:-3}; tolerance=${4:-1e-8}
mkdir -p results/bench logs/bench
submit_wait() {
    local response job
    response=$("$@") || return $?
    printf '%s\n' "$response"
    job=$(printf '%s\n' "$response" | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' | tail -1)
    [ -n "$job" ] || return 1
    bash scripts/wait_job.sh "$job"
}
for ((rep=1;rep<=repetitions;rep++)); do
    configurations=('seq 1 1' 'omp 1 1' 'omp 1 4' 'omp 1 16' 'omp 1 20' 'mpi 1 1' 'mpi 2 1' 'mpi 4 1' 'mpi 8 1' 'mpi 16 1' 'mpi 20 1' 'hybrid 20 8')
    for config in "${configurations[@]}"; do
        read -r version procs threads <<< "$config"
        stem="${version}_p${procs}_t${threads}_${m}_${n}_r${rep}"
        if [ -e "results/bench/$stem.rank0.json" ]; then printf 'Results already exist: %s. Use a fresh project or a different repetition range.\n' "$stem";exit 1;fi
        submit_wait bsub -n 20 -x -R 'span[hosts=1]' -W 00:05 -oo "$PWD/logs/bench/$stem.out" -eo "$PWD/logs/bench/$stem.err" bash "$PWD/scripts/benchmark_cpu.sh" "$version" "$procs" "$threads" "$m" "$n" "$rep" "$tolerance"
    done
done
printf "CPU series completed.\n"
