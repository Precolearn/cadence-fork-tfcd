#!/usr/bin/env bash
# The seven input ledgers cover draws 9 through 248 in order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 9 || $# == 10 )) || { echo 'expected new ledger, seven prior ledgers and optional HAR' >&2; exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 7 || $# > 8 )); then
    echo 'usage: bash tools/run_borrow_credit.sh [--verify new.bin.gz] original.bin.gz middle.bin.gz recent.bin.gz last.bin.gz confirm.bin.gz mixed.bin.gz settled.bin.gz [har.zip]' >&2
    exit 2
fi
inputs=()
for file in "${@:1:7}"; do
    inputs+=("$(realpath -e "$file")")
done
har=$(realpath -e "${8:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/borrow-credit.json
python tools/check_borrow_credit_bound.py
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-borrow-credit.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/borrow_credit_eval.py "$har" "$out/$pass"
        python tools/borrow_credit_scores.py "${inputs[@]}" "$out/$pass"
        cmp "$out/$pass/borrow-credit.json" "$ref"
    done
    for name in selection.json trace.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_borrow_credit.py "${inputs[@]}" "$har" "$archive" "$ref"
echo "Verified borrowing decisions, alternate reply costs and cumulative scores."
