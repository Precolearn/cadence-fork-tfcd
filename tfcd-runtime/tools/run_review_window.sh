#!/usr/bin/env bash
# Rescore a saved ledger or rebuild every zero- and one-fault branch twice.
set -euo pipefail
flags=()
study=review-window
prefix=tfcd-window
if [[ ${1:-} == --paired ]]; then
    flags=(--paired)
    study=gap-pair
    prefix=tfcd-gaps
    shift
fi
if (( $# == 2 )) && [[ $1 == --verify ]]; then
    path=$(realpath -e "$2")
elif (( $# )); then
    echo "usage: bash tools/run_review_window.sh [--paired] [--verify branches.bin.gz]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/$study.json
if (( $# )); then
    python tools/check_review_window.py "$path" "$ref" "${flags[@]}"
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/$prefix.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for run in first second; do
    python tools/review_window_eval.py "$out/$run" "${flags[@]}"
    cmp "$out/$run/$study.json" "$ref"
done
cmp "$out/first/branches.bin.gz" "$out/second/branches.bin.gz"
python tools/check_review_window.py "$out/first/branches.bin.gz" "$ref" "${flags[@]}"
echo "Two identical branch ledgers and independent review costs verified."
