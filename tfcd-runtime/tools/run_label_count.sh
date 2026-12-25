#!/usr/bin/env bash
set -euo pipefail
(( $# == 1 || $# == 2 )) || { echo 'usage: bash tools/run_label_count.sh frozen-context-first [har.zip]' >&2; exit 2; }
frozen=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_label_count_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-label-count.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/label_count_scores.py "$har" "$frozen" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/label-count.json
done
python tools/check_label_count.py "$har" "$frozen" "$out/first.json"
