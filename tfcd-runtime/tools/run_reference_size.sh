#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || { echo 'usage: bash tools/run_reference_size.sh [har.zip]' >&2; exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_reference_size_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-reference-size.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/reference_size_scores.py "$har" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/reference-size.json
done
python tools/check_reference_size.py "$har" "$out/first.json"
