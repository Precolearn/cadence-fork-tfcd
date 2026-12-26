#!/usr/bin/env bash
set -euo pipefail
if [[ $# == 0 || $# == 1 ]]; then
    har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
    args=()
elif [[ $# == 3 && $2 == --verify ]]; then
    har=$(realpath -e "$1")
    args=(--verify "$(realpath -e "$3")")
else
    echo 'usage: bash tools/run_core_ablation.sh [har.zip [--verify existing-study]]' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_core_ablation_bound.py
python tools/core_ablation_book.py "$har" "${args[@]}"
