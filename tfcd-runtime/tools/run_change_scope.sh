#!/usr/bin/env bash
# Test which onset families are compatible with each observed prefix.
set -euo pipefail
(( $# <= 2 )) || { echo 'usage: bash tools/run_change_scope.sh [har.zip] [wisdm-uci.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_change_scope_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-change-scope.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/change_scope_scores.py "$har" "$wisdm" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/change-scope.json
done
python tools/check_change_scope.py "$har" "$wisdm" "$out/first.json"
echo "Verified scope certificates, ambiguous prefixes and local veto costs."
