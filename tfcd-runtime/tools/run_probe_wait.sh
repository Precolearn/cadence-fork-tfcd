#!/usr/bin/env bash
set -euo pipefail
parent=
saved=
if [[ ${1:-} == --verify && $# -eq 3 ]];then
    saved=$(realpath -e "$2")
    parent=$(realpath -e "$3")
    shift 3
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_probe_wait.sh [--verify tape_dir forecast_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_probe_wait_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-probe-wait.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    parent="$out/parent"
    python tools/fork_forecast_eval.py "$parent" --workers "$workers"
    for run in first second;do
        python tools/probe_wait_eval.py "$out/$run" --workers "$workers"
        python tools/probe_wait_scores.py "$out/$run" "$parent" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/probe-wait.json
    done
    for f in probes.json probes.gz;do cmp "$out/first/$f" "$out/second/$f";done
    saved="$out/first"
fi
python tools/probe_wait_scores.py "$saved" "$parent" "$out/checked.json"
cmp "$out/checked.json" research/evidence/probe-wait.json
python tools/check_probe_wait.py "$saved" "$parent" "$out/checked.json" --workers "$workers"
