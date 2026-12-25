#!/usr/bin/env bash
# Use the sealed ledger or rebuild all native capacity controls from HAR.
set -euo pipefail
if (( $# > 2 )); then
    echo "usage: bash tools/run_native_choice.sh [capacity-events.jsonl [har.zip]]" >&2
    exit 2
fi
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
if (( $# )); then ledger=$(realpath -e "$1"); fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-choice.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
if (( ! $# )); then
    TMPDIR="$out" TFCD_STUDY=capacity bash tools/run_reliability.sh
    ledgers=("$out"/tfcd-reliability.*/capacity/first/events.jsonl)
    [[ ${#ledgers[@]} == 1 && -f ${ledgers[0]} ]]
    ledger=${ledgers[0]}
fi
for run in first second; do
    file="$out/$run.json"
    python tools/native_choice_eval.py "$ledger" "$file"
    python tools/check_native_choice.py "$har" "$ledger" "$file"
    cmp "$file" research/evidence/native-choice.json
    folder="$out/strength-$run"
    python tools/vote_strength_eval.py "$har" "$ledger" "$folder"
    python tools/check_vote_strength.py "$har" "$ledger" "$folder"
    cmp "$folder/vote-strength.json" research/evidence/vote-strength.json
    folder="$out/transfer-$run"
    python tools/choice_transfer_eval.py "$har" "$folder"
    python tools/check_choice_transfer.py "$har" "$folder/choice-transfer.json"
    cmp "$folder/choice-transfer.json" research/evidence/choice-transfer.json
done
cmp "$out/first.json" "$out/second.json"
cmp "$out/strength-first/vote-strength.json" "$out/strength-second/vote-strength.json"
cmp "$out/transfer-first/choice-transfer.json" "$out/transfer-second/choice-transfer.json"
echo "Both native choice comparisons match. No acceptance or product change."
