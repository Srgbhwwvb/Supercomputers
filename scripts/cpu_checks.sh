#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh
mkdir -p results/check
export DUMP_SOLUTION=1 SOLVER_TOL=1e-8
printf 'CPU host: '; hostname
printf 'Original unmodified sequential source:\n'
./bin/seq_original 80 80
for shape in '80 80' '81 95'; do
    read -r m n <<< "$shape"
    export OUT_PREFIX="$PWD/results/check/seq_${m}_${n}"
    ./bin/seq "$m" "$n"
    reference="$OUT_PREFIX.rank0.solution"
    export OUT_PREFIX="$PWD/results/check/omp_${m}_${n}"
    ./bin/omp "$m" "$n" 4
    ./bin/compare "$m" "$n" "$reference" "$OUT_PREFIX".rank*.solution
    for procs in 1 2 4 20; do
        export OUT_PREFIX="$PWD/results/check/mpi${procs}_${m}_${n}"
        mpirun --bind-to none -np "$procs" ./bin/mpi "$m" "$n"
        ./bin/compare "$m" "$n" "$reference" "$OUT_PREFIX".rank*.solution
    done
    export OUT_PREFIX="$PWD/results/check/hybrid_${m}_${n}"
    mpirun --bind-to none -np 2 ./bin/hybrid "$m" "$n" 4
    ./bin/compare "$m" "$n" "$reference" "$OUT_PREFIX".rank*.solution
done
printf 'CPU_CHECKS_PASSED\n'
