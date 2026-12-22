#!/usr/bin/env bash
# Reuse the same three sources. The two room alphabets are not extra subjects.
set -euo pipefail
if [[ $# -ne 4 ]];then
    echo 'Usage: bash tools/replay_reconfirm_transfer.sh GROUNDED LISTEN RECONFIRM NEW_RESULTS' >&2
    exit 2
fi
dev=$(realpath -e -- "$1/dev")
traces=$(realpath -e -- "$2")
orders=$(realpath -e -- "$3")
out=$(realpath -m -- "$4")
mkdir -m700 -- "$out"
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 1 2;do
    opts=()
    if [[ $n == 2 ]]; then opts=(--compare "$out/reconfirm-transfer-1.json");fi
    cmp "$orders/reconfirm-full-$n/report.json" "research/evidence/reconfirm-full-$n.json"
    tag=reconfirm-transfer-$n
    python tools/reconfirm_transfer.py "$dev" "$traces/pages-compact-$n" \
        "$orders/reconfirm-full-$n/report.json" "research/evidence/detail-$n.json" \
        "$out/$tag.json" "${opts[@]}" | tee "$out/$tag.log"
    cmp "$out/$tag.json" "research/evidence/$tag.json"
done
echo 'Both alphabets, all 128 layouts, eligibility, order, time and absence of time reads matched.'
