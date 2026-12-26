#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || { echo 'usage: bash tools/run_rotating_source.sh [har.zip]' >&2; exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_rotating_source_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-rotating-source.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/rotating_source_scores.py "$har" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/rotating-source.json
done
python tools/check_rotating_source.py "$har" "$out/first.json"
