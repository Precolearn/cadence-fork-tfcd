#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 3 ]];then
    saved=$(realpath -e "$2")
    immediate=$(realpath -e "$3")
    shift 3
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_margin_grid.sh [--verify tape immediate.json] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_margin_grid_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-margin-grid.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/margin_grid_immediate.py "$har" "$out/$run-now.json" --workers "$workers"
        python tools/margin_grid_eval.py "$out/$run" --workers "$workers"
        python tools/margin_grid_scores.py "$out/$run" "$out/$run-now.json" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/margin-grid.json
    done
    for file in grid.json grid.gz;do cmp "$out/first/$file" "$out/second/$file";done
    cmp "$out/first-now.json" "$out/second-now.json"
    saved="$out/first"
    immediate="$out/first-now.json"
else
    python tools/margin_grid_scores.py "$saved" "$immediate" "$out/first.json"
    cmp "$out/first.json" research/evidence/margin-grid.json
fi
python tools/check_margin_immediate.py "$har" "$immediate" --workers "$workers"
python tools/check_margin_grid.py "$saved" "$immediate" "$out/first.json" --workers "$workers"
