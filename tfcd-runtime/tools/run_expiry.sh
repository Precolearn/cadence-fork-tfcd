#!/usr/bin/env bash
# A trigger for the existing expiry branch. No hardware claims.
set -euo pipefail
if [[ ${1:-} == --verify && ( $# == 3 || $# == 4 ) ]]; then
    ledger=$(realpath -e "$2")
    shift 2
    verify=yes
elif (( $# == 1 || $# == 2 )) && [[ $1 != --verify ]]; then
    verify=no
else
    echo "usage: bash tools/run_expiry.sh [--verify expiry.jsonl.gz] capacity-events.jsonl [har.zip]" >&2
    exit 2
fi
capacity=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/expiry.json
if [[ $verify == no ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-expiry.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        folder="$out/$run"
        python tools/expiry_eval.py "$har" "$capacity" "$folder"
        python tools/expiry_scores.py "$capacity" "$folder/expiry.jsonl.gz" "$folder/expiry.json"
        cmp "$folder/expiry.json" "$ref"
    done
    ledger="$out/first/expiry.jsonl.gz"
    cmp "$ledger" "$out/second/expiry.jsonl.gz"
fi
python tools/check_expiry.py "$har" "$capacity" "$ledger" "$ref"
