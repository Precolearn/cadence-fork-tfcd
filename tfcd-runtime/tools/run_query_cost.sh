#!/usr/bin/env bash
# The archived inputs are the 9-56 and 57-80 disagreement records, in that order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 4 || $# == 5 )) || { echo 'expected current, old and middle archives, then optional HAR' >&2;exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 2 || $# > 3 )); then
    echo 'usage: bash tools/run_query_cost.sh [--verify new.bin.gz] old.bin.gz middle.bin.gz [har.zip]' >&2
    exit 2
fi
old=$(realpath -e "$1")
mid=$(realpath -e "$2")
har=$(realpath -e "${3:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/query-cost.json
if [[ $verify == no ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-query-cost.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        python tools/query_cost_eval.py "$old" "$mid" "$har" "$out/$run"
        cmp "$out/$run/query-cost.json" "$ref"
    done
    for item in opportunities.bin.gz selection.json; do
        cmp "$out/first/$item" "$out/second/$item"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_query_cost.py "$old" "$mid" "$har" "$ref" "$archive"
echo "Verified immediate-answer costs, frozen selections and all group restrictions."
