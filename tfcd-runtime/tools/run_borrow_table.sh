#!/usr/bin/env bash
# Charge only existing CH opportunities. Keep the training table fixed for the new HAR order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 3 || $# == 4 )) || { echo "expected new and earlier opportunity files, then optional HAR archive" >&2; exit 2; }
    verify=yes
    current=$(realpath -e "$2")
    shift 2
elif (( $# < 1 || $# > 2 )); then
    echo "usage: bash tools/run_borrow_table.sh [--verify new.bin.gz] prior.bin.gz [har.zip]" >&2
    exit 2
fi
prior=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/borrow-table.json
if [[ $verify == no ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-borrow.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        python tools/borrow_table_eval.py "$prior" "$har" "$out/$run"
        cmp "$out/$run/borrow-table.json" "$ref"
    done
    for item in opportunities.bin.gz selection.json; do
        cmp "$out/first/$item" "$out/second/$item"
    done
    current="$out/first/opportunities.bin.gz"
fi
python tools/check_borrow_table.py "$prior" "$har" "$ref" "$current"
python tools/check_borrow_bound.py --inputs "$prior" "$current"
echo "Checked the historical archive, new permutations and table restrictions."
