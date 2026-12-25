#!/usr/bin/env bash
# Supply the three prior disagreement ledgers in chronological order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 6 || $# == 5 )) || { echo 'expected fresh ledger, then 3 old ledgers and optional HAR' >&2; exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 3 || $# > 4 )); then
    echo 'usage: bash tools/run_query_tolerance.sh [--verify fresh.bin.gz] original.bin.gz middle.bin.gz recent.bin.gz [har.zip]' >&2
    exit 2
fi
inputs=("$(realpath -e "$1")" "$(realpath -e "$2")" "$(realpath -e "$3")" "$(realpath -e "${4:-$HOME/tfcd-work/har.zip}")")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/query-tolerance.json
python tools/check_query_veto.py --archive "${inputs[0]}"
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-query-tolerance.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/query_tolerance_eval.py "${inputs[@]}" "$out/$pass"
        cmp "$out/$pass/query-tolerance.json" "$ref"
    done
    for name in selection.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_query_tolerance.py "${inputs[@]}" "$archive" "$ref"
echo "Rebuilt query losses, all lower bounds and the joint selections."
