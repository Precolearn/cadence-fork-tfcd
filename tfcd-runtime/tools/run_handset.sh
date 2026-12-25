#!/usr/bin/env bash
# Same two-class task with the WISDM smartphone data. No hardware access.
set -euo pipefail
if (( $# > 1 )); then
    echo "usage: bash tools/run_handset.sh [wisdm-uci.zip]" >&2
    exit 2
fi
study=${TFCD_STUDY:-handset}
case "$study" in
    handset|calibration) ;;
    *) echo "TFCD_STUDY must be handset or calibration" >&2; exit 2 ;;
esac
archive=$(realpath -e "${1:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-handset.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for run in first second; do
    bash tools/compile.sh
    python "tools/${study}_eval.py" "$archive" "$out/$run"
    python "tools/check_${study}.py" "$archive" "$out/$run"
done
cmp "$out/first/events.jsonl" "$out/second/events.jsonl"
cmp "$out/first/$study.json" "$out/second/$study.json"
cmp "$out/first/$study.json" "research/evidence/$study.json"
python tools/phone_diagnostics.py "$out/first" "$study"
echo "Phone comparisons reproduced. Statistical screens are reported separately."
