#!/usr/bin/env bash
set -euo pipefail
(( $# == 4 )) || { echo 'usage: bash tools/run_entry_signal.sh qualified paired limit veto' >&2; exit 2; }
folders=()
for raw in "$@";do folders+=("$(realpath -e "$raw")");done
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_entry_signal_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-entry-signal.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/entry_signal_scores.py "${folders[@]}" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/entry-signal.json
done
python tools/check_entry_signal.py "${folders[@]}" "$out/first.json"
