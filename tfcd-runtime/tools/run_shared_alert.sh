#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_shared_alert.sh [--verify tape]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_shared_alert_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-shared-alert.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/shared_alert_eval.py "$out/$run" --workers "$workers"
        python tools/shared_alert_scores.py "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/shared-alert.json
    done
    for file in decisions.gz receipt.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/shared_alert_scores.py "$saved" "$out/checked.json"
cmp "$out/checked.json" research/evidence/shared-alert.json
python tools/check_shared_alert.py "$saved" "$out/checked.json"
python tools/check_shared_alert_replay.py "$saved" --workers "$workers"
