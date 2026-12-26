#!/usr/bin/env bash
set -euo pipefail
(( $# == 1 )) || { echo 'usage: bash tools/run_ballot_budget.sh issued.gz' >&2; exit 2; }
prior=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_ballot_budget_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-ballot-budget.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/ballot_budget_scores.py "$prior" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/ballot-budget.json
done
python tools/check_ballot_budget.py "$prior" "$out/first.json"
