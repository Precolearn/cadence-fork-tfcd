#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_cut_elimination.sh [--verify tape] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_cut_elimination_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-cut-elimination.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/cut_elimination_eval.py "$har" "$out/$run" --workers "$workers"
        python tools/cut_elimination_scores.py "$out/$run" "$har" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/cut-elimination.json
    done
    for file in cuts.gz groups.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/cut_elimination_scores.py "$saved" "$har" "$out/checked.json"
cmp "$out/checked.json" research/evidence/cut-elimination.json
python tools/check_cut_elimination.py "$saved" "$har" "$out/checked.json"
python tools/check_cut_replay.py "$saved" "$har" "$out/checked.json" --workers "$workers"
