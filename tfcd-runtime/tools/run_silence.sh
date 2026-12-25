#!/usr/bin/env bash
# Use existing compressed inputs for verification or regenerate all three comparisons.
set -euo pipefail
if (( $# == 4 )) && [[ $1 == --verify ]]; then
    ledgers=("$(realpath -e "$2")" "$(realpath -e "$3")" "$(realpath -e "$4")")
elif (( $# )); then
    echo "usage: bash tools/run_silence.sh [--verify review.bin.gz pairs.bin.gz new.bin.gz]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/silence.json
if (( $# )); then
    bash tools/run_review_window.sh --verify "${ledgers[0]}"
    bash tools/run_review_window.sh --paired --verify "${ledgers[1]}"
    python tools/check_silence.py "${ledgers[@]}" "$ref"
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-silence.XXXXXXXX")
export TMPDIR
TMPDIR=$(realpath -e "$out")
echo "Output: $TMPDIR"
bash tools/run_review_window.sh
bash tools/run_review_window.sh --paired
windows=("$TMPDIR"/tfcd-window.*)
pairs=("$TMPDIR"/tfcd-gaps.*)
[[ ${#windows[@]} == 1 && ${#pairs[@]} == 1 && -d ${windows[0]} && -d ${pairs[0]} ]]
for run in first second; do
    python tools/silence_eval.py "$TMPDIR/$run"
    ledgers=("${windows[0]}/$run/branches.bin.gz" "${pairs[0]}/$run/branches.bin.gz" "$TMPDIR/$run/branches.bin.gz")
    python tools/silence_scores.py "${ledgers[@]}" "$TMPDIR/$run/silence.json"
    cmp "$TMPDIR/$run/silence.json" "$ref"
done
cmp "$TMPDIR/first/branches.bin.gz" "$TMPDIR/second/branches.bin.gz"
python tools/check_silence.py "${ledgers[@]}" "$ref"
echo "Verified all schedules, full single-error branches and costs."
