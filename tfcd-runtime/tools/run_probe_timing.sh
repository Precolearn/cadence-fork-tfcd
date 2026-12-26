#!/usr/bin/env bash
# Determine how many repeat queries are necessary to certify a change of scope.
set -euo pipefail
(( $# == 0 )) || { echo 'usage: bash tools/run_probe_timing.sh' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_probe_timing_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-probe-timing.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/probe_timing_scores.py "$out/$run.json"
    cmp "$out/$run.json" research/evidence/probe-timing.json
done
python tools/check_probe_timing.py "$out/first.json"
echo "Verified observed histories, synchronization failures and all efficient schedules."
