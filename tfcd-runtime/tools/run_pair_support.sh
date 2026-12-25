#!/usr/bin/env bash
# Replay only from the original WISDM archive, without any new capture or compilation.
set -euo pipefail
(( $# <= 1 )) || { echo 'usage: bash tools/run_pair_support.sh [wisdm-uci.zip]' >&2;exit 2; }
archive=$(realpath -e "${1:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_pair_support_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-pair-support.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/pair_support_scores.py "$archive" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/pair-support.json
done
python tools/check_pair_support.py "$archive" "$out/first.json"
echo "Verified all ordered and shuffled WISDM controls."
