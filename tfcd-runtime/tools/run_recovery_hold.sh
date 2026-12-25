#!/usr/bin/env bash
# Reuse the independent-cut ledgers. Both readers verify the uncompressed bytes.
set -euo pipefail
(( $# == 1 )) || { echo 'usage: bash tools/run_recovery_hold.sh cuts/first' >&2;exit 2; }
folder=$(realpath -e "$1")
paths=("$folder/native.bin.gz" "$folder/dual64.bin.gz")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_recovery_hold_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-hold.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/recovery_hold_scores.py "${paths[@]}" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/recovery-hold.json
done
python tools/check_recovery_hold.py "${paths[@]}" "$out/first.json"
echo "Verified endpoint and continuous recovery on all retained cuts."
