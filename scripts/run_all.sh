#!/usr/bin/env bash
# run_all.sh -- build, run the correctness suite, then the full benchmark.
#   ./scripts/run_all.sh            # sizes 2^10 .. 2^27
#   MAX_LOG2=24 ./scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

#
# CPU and GPU sorts run as two separate passes appended to the same CSV, so the
# GPU does not drop its clocks while waiting for long CPU sorts (see run_all.ps1).

MAX_LOG2=${MAX_LOG2:-27}
REPS=${REPS:-10}
WARMUP=${WARMUP:-3}
CPU_REPS=${CPU_REPS:-3}
# Keep these lists in sync with src/registry.cpp (bin/bench --list).
CPU_ALGOS="std_sort,cpu_radix,cpu_merge"
GPU_ALGOS="radix_naive,radix_opt,merge_naive,merge_opt,thrust"

make
mkdir -p results
stamp=$(date +%Y%m%d_%H%M)
csv="results/bench_${stamp}.csv"

echo "=== correctness suite ==="
./bin/bench --test

echo "=== environment ==="
nvidia-smi > "results/bench_${stamp}.nvidia-smi.txt"
nvcc --version > "results/bench_${stamp}.nvcc.txt"

echo "=== benchmark 2^10 .. 2^${MAX_LOG2}, CPU sorts ==="
./bin/bench --algo "$CPU_ALGOS" --sizes "10:${MAX_LOG2}" --dist all --cpu-reps "$CPU_REPS" --warmup 1 --out "$csv"
echo "=== benchmark 2^10 .. 2^${MAX_LOG2}, GPU sorts ==="
./bin/bench --algo "$GPU_ALGOS" --sizes "10:${MAX_LOG2}" --dist all --reps "$REPS" --warmup "$WARMUP" --out "$csv"
echo "done -> $csv"
