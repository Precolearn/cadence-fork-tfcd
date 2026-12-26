#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 6 ]];then
    saved=$(realpath -e "$2")
    immediate=$(realpath -e "$3")
    challenge=$(realpath -e "$4")
    split=$(realpath -e "$5")
    cuts=$(realpath -e "$6")
    shift 6
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_cut_followup.sh [--verify tape immediate.json challenge split cuts] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_cut_followup_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-cut-followup.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    split="$out/split"
    cuts="$out/cuts"
    python tools/negative_split_eval.py "$har" "$split" --workers "$workers"
    python tools/cut_elimination_eval.py "$har" "$cuts" --workers "$workers"
    for run in first second;do
        python tools/cut_followup_eval.py "$out/$run-now.json" --har "$har" --workers "$workers"
        python tools/cut_followup_eval.py "$out/$run" --workers "$workers"
        python tools/cut_followup_scores.py "$out/$run" "$out/$run-now.json" "$out/$run-move" "$out/$run.json" --generate --workers "$workers"
        cmp "$out/$run.json" research/evidence/cut-followup.json
    done
    for file in masks.json paths.gz;do cmp "$out/first/$file" "$out/second/$file";done
    cmp "$out/first-now.json" "$out/second-now.json"
    diff -rq "$out/first-move" "$out/second-move"
    saved="$out/first"
    immediate="$out/first-now.json"
    challenge="$out/first-move"
fi
python tools/cut_followup_scores.py "$saved" "$immediate" "$challenge" "$out/checked.json"
cmp "$out/checked.json" research/evidence/cut-followup.json
python tools/check_followup_immediate.py "$har" "$immediate" --workers "$workers"
python tools/check_cut_followup.py "$saved" "$immediate" "$challenge" "$out/checked.json" "$split" "$cuts" "$har" --workers "$workers"
