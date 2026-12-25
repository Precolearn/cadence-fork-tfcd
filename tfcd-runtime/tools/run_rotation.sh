#!/usr/bin/env bash
# Reconstruct the clock and ballot bounds on two unchanged isolated builds.
set -euo pipefail
if (( $# == 3 )) && [[ $1 == --verify ]]; then
    paths=("$(realpath -e "$2")" "$(realpath -e "$3")")
elif (( $# )); then
    echo "usage: bash tools/run_rotation.sh [--verify native.bin.gz dual64.bin.gz]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
clock=research/evidence/rotation.json
bound=research/evidence/ballot-risk.json
settled=research/evidence/verdict-risk.json
python tools/check_verdict_bound.py
if (( $# == 0 )); then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-rotation.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        base="$out/$run"
        mkdir "$base"
        for layout in native dual64; do
            python tools/rotation_eval.py "$layout" "$base/$layout"
        done
        paths=("$base/native/branches.bin.gz" "$base/dual64/branches.bin.gz")
        python tools/rotation_scores.py "${paths[@]}" "$base/rotation.json"
        cmp "$base/rotation.json" "$clock"
        python tools/ballot_risk_eval.py "${paths[@]}" "$base/rotation.json" "$base/ballot-risk.json"
        cmp "$base/ballot-risk.json" "$bound"
        python tools/verdict_risk_eval.py "${paths[@]}" "$base/rotation.json" "$base/ballot-risk.json" "$base/verdict-risk.json"
        cmp "$base/verdict-risk.json" "$settled"
    done
    for layout in native dual64; do
        cmp "$out/first/$layout/branches.bin.gz" "$out/second/$layout/branches.bin.gz"
    done
fi
python tools/check_rotation.py "${paths[@]}" "$clock"
python tools/check_ballot_risk.py "${paths[@]}" "$clock" "$bound"
python tools/check_verdict_risk.py "${paths[@]}" "$clock" "$bound" "$settled"
echo "Reconstructed both layouts, rotations, ballot and settlement bounds."
