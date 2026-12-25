#!/usr/bin/env bash
# Remove isolated switch triggers, then audit all decisions and replay the original cases.
set -euo pipefail
if [[ ${1:-} == --verify && ( $# == 3 || $# == 4 ) ]]; then
    ledger=$(realpath -e "$2")
    shift 2
    verify=yes
elif (( $# == 1 || $# == 2 )) && [[ $1 != --verify ]]; then
    verify=no
else
    echo "usage: bash tools/run_surprise.sh [--verify surprise.jsonl.gz] capacity-events.jsonl [har.zip]" >&2
    exit 2
fi
capacity=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/surprise.json
if [[ $verify == no ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-surprise.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        folder="$out/$run"
        python tools/surprise_eval.py "$har" "$capacity" "$folder"
        cmp "$folder/surprise.json" "$ref"
    done
    ledger="$out/first/surprise.jsonl.gz"
    cmp "$ledger" "$out/second/surprise.jsonl.gz"
fi
python tools/check_surprise.py "$har" "$capacity" "$ledger" "$ref"
