#!/usr/bin/env bash
# Joins a frozen classroom, an event log and one room learner. No network.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: bash tools/replay_detail.sh GROUNDED LISTEN DOOR_TRIAL NEW_RESULTS' >&2
    exit 2
fi
dev=$(realpath -e -- "$1/dev")
pages=$(realpath -e -- "$2")
doors=$(realpath -e -- "$3")
out=$(realpath -m -- "$4")
mkdir -m700 -- "$out"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 1 2; do
    opts=()
    if [[ $n == 2 ]]; then opts=(--compare "$out/detail-1.json"); fi
    python tools/detail_eval.py "$dev" "$pages/pages-compact-$n" "$doors" "research/evidence/memory-scene-$n.json" "$out/detail-$n.json" "${opts[@]}" | tee "$out/detail-$n.log"
    cmp "$out/detail-$n.json" "research/evidence/detail-$n.json"
done
echo "Both layouts, taught references, exact events and temporal responses confirmed."
