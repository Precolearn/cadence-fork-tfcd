#!/usr/bin/env bash
set -euo pipefail
args=()
if [[ $# == 2 && $1 == --verify ]]; then
    args=(--history "$(realpath -e "$2")")
elif [[ $# != 0 ]]; then
    echo "usage: bash tools/run_clock_transfer.sh [--verify paths.bin.gz]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_clock_transfer_bound.py "${args[@]}"
python tools/check_clock_transfer.py research/evidence/clock-transfer.json
echo "Independently verified 320 lower bounds. No new controller decisions or hardware approval."
