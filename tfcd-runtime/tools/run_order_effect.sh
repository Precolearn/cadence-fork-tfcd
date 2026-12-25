#!/usr/bin/env bash
set -euo pipefail
(( $# == 2 )) || { echo 'usage: bash tools/run_order_effect.sh qualified realized' >&2; exit 2; }
qualified=$(realpath -e "$1")
wires=$(realpath -e "$2")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-order.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/order_effect_scores.py "$qualified" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/order-effect.json
done
python tools/check_order_effect.py "$qualified" "$wires" "$out/first.json"
