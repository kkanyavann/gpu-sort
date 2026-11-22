#!/usr/bin/env bash
# run_all.sh -- build, run the correctness suite, then the full benchmark.
#   ./scripts/run_all.sh            # sizes 2^10 .. 2^27
#   MAX_LOG2=24 ./scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MAX_LOG2=${MAX_LOG2:-27}
REPS=${REPS:-5}
CPU_REPS=${CPU_REPS:-3}

make
mkdir -p results
stamp=$(date +%Y%m%d_%H%M)
csv="results/bench_${stamp}.csv"

echo "=== correctness suite ==="
./bin/bench --test

echo "=== environment ==="
nvidia-smi > "results/bench_${stamp}.nvidia-smi.txt"
nvcc --version > "results/bench_${stamp}.nvcc.txt"

echo "=== benchmark 2^10 .. 2^${MAX_LOG2} ==="
./bin/bench --sizes "10:${MAX_LOG2}" --dist all --reps "$REPS" --cpu-reps "$CPU_REPS" --out "$csv"
echo "done -> $csv"
