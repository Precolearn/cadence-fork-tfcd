#!/usr/bin/env bash
# Reconstruct every historical vote and unchosen local baseline.
set -euo pipefail
(( $# <= 2 )) || { echo 'usage: bash tools/run_shadow_receipt.sh [har.zip] [wisdm-uci.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_shadow_receipt_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-shadow-receipt.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/shadow_receipt_scores.py "$har" "$wisdm" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/shadow-receipt.json
done
python tools/check_shadow_receipt.py "$har" "$wisdm" "$out/first.json"
echo "Verified all artificial and sensor replay comparisons."
