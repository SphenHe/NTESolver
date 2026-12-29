#!/usr/bin/env bash
# Linux: keep each run separate from the published results.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
mkdir -p output
run=$(mktemp -d "$root/output/run.XXXXXXXX")
echo "Run directory: $run"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$run/matplotlib"
python -m pytest -q
cd "$run"
mkdir results
for case in 40_full 80_full 80_folded 320_folded; do
    python "$root/main.py" --cells "${case%_*}" --method "${case#*_}" --output "results/q4_$case.h5"
done
python "$root/verify.py"
python "$root/benchmark.py"
g++ -O3 -std=c++17 "$root/reference/continuum.cpp" -o continuum
./continuum > results/reference.dat
echo "Results: $run/results"
