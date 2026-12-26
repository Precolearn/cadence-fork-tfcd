#!/usr/bin/env bash
set -euo pipefail
(( $# == 0 )) || { echo 'usage: bash tools/run_lagged_probe.sh' >&2; exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_lagged_probe_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-lagged-probe.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/lagged_probe_scores.py "$out/$run.json"
    cmp "$out/$run.json" research/evidence/lagged-probe.json
done
python tools/check_lagged_probe.py "$out/first.json"
