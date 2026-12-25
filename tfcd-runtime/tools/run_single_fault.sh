#!/usr/bin/env bash
# Reuse one compressed ledger, or rebuild every clean and single-fault branch twice.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
if (( $# == 2 )) && [[ $1 == --verify ]]; then
    ledger=$(realpath -e "$2")
    for pair in single_fault:single-fault final_cue:final-cue second_vote:second-vote; do
        python "tools/check_${pair%:*}.py" "$ledger" "research/evidence/${pair#*:}.json"
    done
    echo "All branch counts, native samples, readouts and second votes verified."
    exit 0
elif (( $# )); then
    echo "usage: bash tools/run_single_fault.sh [--verify paths.bin.gz]" >&2
    exit 2
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-single.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for run in first second; do
    dir="$out/$run"
    python tools/single_fault_eval.py "$dir"
    ledger="$dir/paths.bin.gz"
    python tools/final_cue_eval.py "$ledger" "$dir/final-cue.json"
    python tools/second_vote_eval.py "$ledger" "$dir/second-vote.json"
    for name in single-fault final-cue second-vote; do
        cmp "$dir/$name.json" "research/evidence/$name.json"
    done
    bash tools/run_single_fault.sh --verify "$ledger"
done
cmp "$out/first/paths.bin.gz" "$out/second/paths.bin.gz"
echo "Two identical single-fault replays. No device or physical approval."
