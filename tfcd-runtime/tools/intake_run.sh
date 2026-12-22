#!/usr/bin/env bash
# Use a separate launcher per host log. Keep diagnostics out of the timing channel.
set -euo pipefail
if [[ $# -ne 2 || ! $2 =~ ^(pair-pilot|pair)$ ]]; then
    printf '%s\n' 'Usage: bash tools/intake_run.sh ROOT_WITH_INPUT pair-pilot|pair' >&2
    exit 2
fi
root=$(realpath -e -- "$1")
stage=$2
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
a=()
if [[ $stage == pair-pilot ]]; then a=(--pilot); fi
[[ ! -e "$root/$stage" && -f "$root/input/input.json" ]] || { printf '%s\n' 'Missing inputs or prior output exists.' >&2;exit 2; }
printf 'starting %s\n' "$(date -u +%s)"
python -u tools/intake_pair.py "$root/input" "$root/$stage" "${a[@]}" | tee "$root/$stage.log"
cp -- "$root/$stage.log" "$root/$stage/output.log"
printf 'finished %s\n' "$(date -u +%s)"
