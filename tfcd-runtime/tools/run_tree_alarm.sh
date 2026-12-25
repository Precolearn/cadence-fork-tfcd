#!/usr/bin/env bash
# Verify a saved ledger or run both captures from the original sensor archives.
set -euo pipefail
mode=rerun
if [[ ${1:-} == --verify ]]; then
    (( $# >= 2 )) || { echo 'expected a directory containing the three ledgers' >&2;exit 2; }
    mode=verify
    results=$(realpath -e "$2")
    shift 2
fi
(( $# <= 2 )) || { echo 'usage: bash tools/run_tree_alarm.sh [--verify directory] [har.zip] [wisdm-uci.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_tree_alarm_bound.py
ref=research/evidence/tree-alarm.json
if [[ $mode == rerun ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-tree-alarm.XXXXXXXX")")
    echo "Output: $out"
    for run in first second; do
        python tools/tree_alarm_eval.py "$har" "$wisdm" "$out/$run"
        python tools/tree_alarm_scores.py "$wisdm" "$out/$run"
        cmp "$out/$run/tree-alarm.json" "$ref"
    done
    for item in selection.json trace.json har.bin.gz phone.bin.gz watch.bin.gz; do
        cmp "$out/first/$item" "$out/second/$item"
    done
    results="$out/first"
fi
cmp "$results/tree-alarm.json" "$ref"
python tools/check_tree_alarm.py "$har" "$wisdm" "$results"
echo "Verified prefix trees, single corruptions, action comparisons and ordered controls."
