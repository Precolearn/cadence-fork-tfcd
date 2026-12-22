#!/usr/bin/env bash
# Replay only archived public measurements. Each output is separate and locally owned.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 || ! $3 =~ ^(pilot|quick|full)$ || ( $# -eq 4 && $4 != --resume ) ]]; then
    echo "Usage: bash tools/edge_clock_run.sh ROOT_WITH_INPUT OUTPUT STAGE [--resume]" >&2
    exit 2
fi
root=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
stage=$3
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
a=()
if [[ $stage != pilot ]];then a+=(--reference "$root/pages-compact-1");fi
python -u tools/edge_clock.py "$root/input" "$out" "$stage" "${a[@]}" "${@:4}"
python -u tools/edge_clock_audit.py "$root/input" "$out" "$stage" "${a[@]}" --output "$out/report.json"
