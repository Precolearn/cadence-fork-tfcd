#!/usr/bin/env bash
set -euo pipefail
(( $# == 1 )) || { echo 'usage: bash tools/run_finite_risk.sh frozen-context-first' >&2; exit 2; }
frozen=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_finite_risk_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-finite-risk.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/finite_risk_scores.py "$frozen" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/finite-risk.json
done
python tools/check_finite_risk.py "$frozen" "$out/first.json"
