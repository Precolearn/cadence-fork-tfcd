#!/usr/bin/env bash
# Include the H answers that do not appear in the dispute-only file.
set -euo pipefail
(( $# == 1 || $# == 3 )) || { echo 'usage: bash tools/run_realized_reserve.sh qualified [har.zip wisdm-uci.zip]' >&2; exit 2; }
qualified=$(realpath -e "$1")
shift
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_realized_reserve_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-realized.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/realized_reserve_eval.py "$har" "$wisdm" "$out/$run"
    python tools/realized_reserve_scores.py "$out/$run" "$qualified" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/realized-reserve.json
done
cmp "$out/first/meta.json" "$out/second/meta.json"
for file in "$out"/first/*.gz; do cmp "$file" "$out/second/${file##*/}"; done
python tools/check_realized_trace.py "$har" "$wisdm" "$out/first"
python tools/check_realized_reserve.py "$out/first" "$qualified" "$out/first.json"
echo "Verified realized scores, the native fallback and the individual and pooled floors."
