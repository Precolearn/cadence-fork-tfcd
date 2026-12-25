#!/usr/bin/env bash
# A saved capacity replay pins both original endpoints. This runs only temporary CPU builds.
set -euo pipefail
(( $# == 1 || $# == 2 )) || { echo 'usage: bash tools/run_local_geometry.sh capacity-directory [har.zip]' >&2;exit 2; }
old=$(realpath -e "$1")
archive=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-geometry.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/local_geometry_scores.py "$archive" "$old" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/local-geometry.json
done
python tools/check_local_geometry.py "$archive" "$old" "$out/first.json"
echo "Verified local memory contrasts and the timing of old votes."
