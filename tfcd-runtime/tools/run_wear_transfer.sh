#!/usr/bin/env bash
# Verify the unchanged paid-decision study on each device. Raw files are never modified.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 2 || $# == 3 )) || { echo 'expected ledger directory and optional WISDM' >&2;exit 2; }
    verify=yes
    folder=$(realpath -e "$2")
    shift 2
elif (( $# > 1 )); then
    echo 'usage: bash tools/run_wear_transfer.sh [--verify directory] [wisdm-uci.zip]' >&2
    exit 2
fi
archive=$(realpath -e "${1:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/wear-transfer.json
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-wear.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/wear_transfer_eval.py "$archive" "$out/$pass"
        python tools/wear_transfer_scores.py "$out/$pass"
        cmp "$out/$pass/wear-transfer.json" "$ref"
    done
    for name in phone watch; do
        cmp "$out/first/$name.bin.gz" "$out/second/$name.bin.gz"
    done
    cmp "$out/first/trace.json" "$out/second/trace.json"
    folder="$out/first"
fi
cmp "$folder/wear-transfer.json" "$ref"
python tools/check_wear_transfer.py "$archive" "$folder"
echo "Reproduced both device studies. See the separate score and cost criteria for each group."
