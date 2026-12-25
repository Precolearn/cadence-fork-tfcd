#!/usr/bin/env bash
# Compare three equivalent re-encodings with the original signed score.
set -euo pipefail
if [[ ${1:-} == --verify && ( $# == 3 || $# == 4 ) ]]; then
    ledger=$(realpath -e "$2")
    shift 2
    verify=yes
elif (( $# == 1 || $# == 2 )) && [[ $1 != --verify ]]; then
    verify=no
else
    echo "usage: bash tools/run_vote_origin.sh [--verify vote-origin.jsonl.gz] surprise.jsonl.gz [har.zip]" >&2
    exit 2
fi
parent=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_vote_origin_bound.py
ref=research/evidence/vote-origin.json
if [[ $verify == no ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-vote-origin.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        folder="$out/$run"
        python tools/vote_origin_eval.py "$har" "$parent" "$folder"
        cmp "$folder/vote-origin.json" "$ref"
    done
    ledger="$out/first/vote-origin.jsonl.gz"
    cmp "$ledger" "$out/second/vote-origin.jsonl.gz"
fi
python tools/check_vote_origin.py "$har" "$parent" "$ledger" "$ref"
