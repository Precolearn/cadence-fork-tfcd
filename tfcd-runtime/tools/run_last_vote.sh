#!/usr/bin/env bash
set -euo pipefail
(( $# == 4 )) || { echo 'usage: bash tools/run_last_vote.sh qualified paired limit veto' >&2; exit 2; }
folders=()
for raw in "$@";do folders+=("$(realpath -e "$raw")");done
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_last_vote_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-last-vote.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/last_vote_scores.py "${folders[@]}" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/last-vote.json
done
python tools/check_last_vote.py "${folders[@]}" "$out/first.json"
