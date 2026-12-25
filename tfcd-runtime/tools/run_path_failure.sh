#!/usr/bin/env bash
# The input directory is the first capture made by run_qualified_check.sh.
set -euo pipefail
(( $# == 1 )) || { echo 'usage: bash tools/run_path_failure.sh qualified-directory' >&2;exit 2; }
folder=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_path_failure_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-path-failure.XXXXXXXX")")
echo "Output: $out"
for run in first second; do
    python tools/path_failure_scores.py "$folder" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/path-failure.json
done
python tools/check_path_failure.py "$folder" "$out/first.json"
echo "Verified all twelve sets of path failure thresholds."
