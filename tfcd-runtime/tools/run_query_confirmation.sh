#!/usr/bin/env bash
# Supply the first four disagreement ledgers in chronological order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 6 || $# == 7 )) || { echo 'expected new ledger, then 4 old ledgers and optional HAR' >&2; exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 4 || $# > 5 )); then
    echo 'usage: bash tools/run_query_confirmation.sh [--verify new.bin.gz] original.bin.gz middle.bin.gz recent.bin.gz last.bin.gz [har.zip]' >&2
    exit 2
fi
inputs=("$(realpath -e "$1")" "$(realpath -e "$2")" "$(realpath -e "$3")" "$(realpath -e "$4")" "$(realpath -e "${5:-$HOME/tfcd-work/har.zip}")")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/query-confirmation.json
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-query-confirm.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/query_confirmation_eval.py "${inputs[@]}" "$out/$pass"
        cmp "$out/$pass/query-confirmation.json" "$ref"
    done
    for name in selection.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_query_confirmation.py "${inputs[@]}" "$archive" "$ref"
echo "Verified raw-vote costs and causal restrictions for confirmation on departures from local memory."
