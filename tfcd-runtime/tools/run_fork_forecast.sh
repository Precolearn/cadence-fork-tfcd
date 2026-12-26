#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -eq 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_fork_forecast.sh [--verify tape_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_fork_forecast_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-fork-forecast.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/fork_forecast_eval.py "$out/$run" --workers "$workers"
        python tools/fork_forecast_fit.py "$out/$run" "$out/$run-lock.json"
        cmp "$out/$run-lock.json" research/evidence/fork-forecast-lock.json
        python tools/fork_forecast_scores.py "$out/$run" "$out/$run-lock.json" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/fork-forecast.json
    done
    for f in forks.json forks.gz;do cmp "$out/first/$f" "$out/second/$f";done
    saved="$out/first"
fi
python tools/fork_forecast_fit.py "$saved" "$out/lock.json"
cmp "$out/lock.json" research/evidence/fork-forecast-lock.json
python tools/fork_forecast_scores.py "$saved" "$out/lock.json" "$out/checked.json"
cmp "$out/checked.json" research/evidence/fork-forecast.json
python tools/check_fork_forecast.py "$saved" "$out/lock.json" "$out/checked.json" --workers "$workers"
