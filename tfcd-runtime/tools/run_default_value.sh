#!/usr/bin/env bash
set -euo pipefail
(( $# == 2 )) || { echo 'usage: bash tools/run_default_value.sh qualified realized' >&2; exit 2; }
qualified=$(realpath -e "$1")
wires=$(realpath -e "$2")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_default_value_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-default.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/default_value_scores.py "$qualified" "$wires" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/default-value.json
done
python tools/check_default_value.py "$qualified" "$wires" "$out/first.json"
