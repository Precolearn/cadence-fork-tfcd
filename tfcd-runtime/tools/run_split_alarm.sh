#!/usr/bin/env bash
set -euo pipefail
(( $# >= 1 && $# <= 2 )) || { echo 'usage: bash tools/run_split_alarm.sh tree-first [wisdm-uci.zip]' >&2; exit 2; }
tree=$(realpath -e "$1")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_split_alarm_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-split-alarm.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/split_alarm_scores.py "$wisdm" "$tree" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/split-alarm.json
done
python tools/check_split_alarm.py "$wisdm" "$tree" "$out/first.json"
