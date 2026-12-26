#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -eq 3 ]];then
    saved=$(realpath -e "$2")
    prior=$(realpath -e "$3")
    shift 3
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_closed_alert.sh [--verify routes_dir previous_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_closed_alert_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-closed-alert.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    python tools/shared_alert_eval.py "$out/previous" --workers "$workers"
    prior="$out/previous"
    for run in first second;do
        python tools/closed_alert_eval.py "$out/$run" --workers "$workers"
        python tools/closed_alert_scores.py "$out/$run" "$prior" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/closed-alert.json
    done
    for f in routes.json routes.gz;do cmp "$out/first/$f" "$out/second/$f";done
    saved="$out/first"
fi
python tools/closed_alert_scores.py "$saved" "$prior" "$out/checked.json"
cmp "$out/checked.json" research/evidence/closed-alert.json
python tools/check_closed_alert.py "$saved" "$prior" "$out/checked.json" --workers "$workers"
