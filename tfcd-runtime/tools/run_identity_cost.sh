#!/usr/bin/env bash
# Replay the last holdout and recompute the cost bound for every archived segment.
set -euo pipefail
mode=rebuild
if [[ ${1:-} == --verify ]]; then
    (( $# >= 2 )) || { echo 'expected holdout directory' >&2;exit 2; }
    mode=verify
    final=$(realpath -e "$2")
    shift 2
fi
if (( $# != 9 && $# != 10 )); then
    echo 'usage: bash tools/run_identity_cost.sh [--verify directory] first.gz second.gz third.gz fourth.gz fifth.gz sixth.gz seventh.gz eighth.gz wear-directory [har.zip]' >&2
    exit 2
fi
inputs=()
for ((i=0; i<8; i++));do
    inputs+=("$(realpath -e "$1")")
    shift
done
devices=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_identity_cost_bound.py
ref=research/evidence/identity-cost.json
if [[ $mode == rebuild ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-identity-cost.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/identity_cost_eval.py "$har" "$out/$pass"
        python tools/identity_cost_scores.py "${inputs[@]}" "$devices" "$out/$pass"
        cmp "$out/$pass/identity-cost.json" "$ref"
    done
    for name in selection.json trace.json opportunities.bin.gz; do
        cmp "$out/first/$name" "$out/second/$name"
    done
    final="$out/first"
fi
cmp "$final/identity-cost.json" "$ref"
python tools/check_identity_cost.py "${inputs[@]}" "$devices" "$har" "$final"
echo "Verified the cost calculation. A within-budget lower bound does not certify a feasible policy."
