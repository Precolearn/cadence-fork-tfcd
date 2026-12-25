#!/usr/bin/env bash
# Reuse all six verified admission ledgers. Both readers check the uncompressed bytes.
set -euo pipefail
(( $# == 1 )) || { echo 'usage: bash tools/run_deferred_check.sh qualified' >&2;exit 2; }
folder=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_deferred_check_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-deferred.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/deferred_check_scores.py "$folder" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/deferred-check.json
done
python tools/check_deferred_check.py "$folder" "$out/first.json"
echo "Verified all current and prior checks."
