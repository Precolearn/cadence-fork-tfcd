#!/usr/bin/env bash
# The six input ledgers cover draws 9 through 200 in order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 8 || $# == 9 )) || { echo 'expected new ledger, six prior ledgers and optional HAR' >&2; exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 6 || $# > 7 )); then
    echo 'usage: bash tools/run_settled_credit.sh [--verify new.bin.gz] original.bin.gz middle.bin.gz recent.bin.gz last.bin.gz confirm.bin.gz mixed.bin.gz [har.zip]' >&2
    exit 2
fi
inputs=()
for file in "${@:1:6}"; do
    inputs+=("$(realpath -e "$file")")
done
har=$(realpath -e "${7:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/settled-credit.json
python tools/check_credit_bound.py
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-credit.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/settled_credit_eval.py "$har" "$out/$pass"
        python tools/settled_credit_scores.py "${inputs[@]}" "$out/$pass"
        cmp "$out/$pass/settled-credit.json" "$ref"
    done
    for name in selection.json trace.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_settled_credit.py "${inputs[@]}" "$har" "$archive" "$ref"
echo "Verified cumulative, batch and recipient scores including altered questions."
