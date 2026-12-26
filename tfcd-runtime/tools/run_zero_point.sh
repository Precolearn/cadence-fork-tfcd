#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 3 ]];then
    saved=$(realpath -e "$2")
    previous=$(realpath -e "$3")
    shift 3
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_zero_point.sh [--verify tape previous] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_zero_point_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-zero-point.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    previous="$out/previous"
    python tools/disagreement_route_eval.py "$har" "$previous" --workers "$workers"
    for run in first second;do
        python tools/zero_point_eval.py "$har" "$out/$run" --workers "$workers"
        python tools/zero_point_scores.py "$previous" "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/zero-point.json
    done
    for file in proposals.gz groups.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/zero_point_scores.py "$previous" "$saved" "$out/checked.json"
cmp "$out/checked.json" research/evidence/zero-point.json
python tools/check_zero_point.py "$previous" "$saved" "$out/checked.json"
python tools/check_zero_replay.py "$saved" "$har" --workers "$workers"
