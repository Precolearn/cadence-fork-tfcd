#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -eq 3 ]];then
    saved=$(realpath -e "$2")
    prior=$(realpath -e "$3")
    shift 3
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_mode_site.sh [--verify sites_dir previous_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_mode_site_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-mode-site.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    python tools/closed_alert_eval.py "$out/previous" --workers "$workers"
    prior="$out/previous"
    for run in first second;do
        python tools/mode_site_eval.py "$out/$run" --workers "$workers"
        python tools/mode_site_scores.py "$out/$run" "$prior" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/mode-site.json
    done
    for f in sites.json sites.gz;do cmp "$out/first/$f" "$out/second/$f";done
    saved="$out/first"
fi
python tools/mode_site_scores.py "$saved" "$prior" "$out/checked.json"
cmp "$out/checked.json" research/evidence/mode-site.json
python tools/check_mode_site.py "$saved" "$prior" "$out/checked.json" --workers "$workers"
