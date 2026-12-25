#!/usr/bin/env bash
# Supply the first five disagreement ledgers in chronological order.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 7 || $# == 8 )) || { echo 'expected new ledger, then 5 old ledgers and optional HAR' >&2; exit 2; }
    verify=yes
    archive=$(realpath -e "$2")
    shift 2
elif (( $# < 5 || $# > 6 )); then
    echo 'usage: bash tools/run_selective_check.sh [--verify new.bin.gz] original.bin.gz middle.bin.gz recent.bin.gz last.bin.gz confirm.bin.gz [har.zip]' >&2
    exit 2
fi
inputs=("$(realpath -e "$1")" "$(realpath -e "$2")" "$(realpath -e "$3")" "$(realpath -e "$4")" "$(realpath -e "$5")" "$(realpath -e "${6:-$HOME/tfcd-work/har.zip}")")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/selective-check.json
second=research/evidence/vote-shortfall.json
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-selective.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/selective_check_eval.py "${inputs[@]}" "$out/$pass"
        cmp "$out/$pass/selective-check.json" "$ref"
        cmp "$out/$pass/vote-shortfall.json" "$second"
    done
    for name in selection.json shortfall-lock.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    archive="$out/first/opportunities.bin.gz"
fi
python tools/check_selective_check.py "${inputs[@]}" "$archive" "$ref" "$second"
echo "Verified the original spending limit and the separate minimum shortfall."
