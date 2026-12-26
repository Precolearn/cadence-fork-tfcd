#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 4 ]];then
    saved=$(realpath -e "$2")
    immediate=$(realpath -e "$3")
    split=$(realpath -e "$4")
    shift 4
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_policy_check.sh [--verify tape immediate.json split] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_policy_check_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-policy-check.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    split="$out/split"
    python tools/negative_split_eval.py "$har" "$split" --workers "$workers"
    for run in first second;do
        python tools/policy_check_eval.py "$out/$run-now.json" --har "$har" --workers "$workers"
        python tools/policy_check_eval.py "$out/$run" --workers "$workers"
        python tools/policy_check_scores.py "$out/$run" "$out/$run-now.json" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/policy-check.json
    done
    for file in masks.json paths.gz;do cmp "$out/first/$file" "$out/second/$file";done
    cmp "$out/first-now.json" "$out/second-now.json"
    saved="$out/first"
    immediate="$out/first-now.json"
else
    python tools/policy_check_scores.py "$saved" "$immediate" "$out/first.json"
    cmp "$out/first.json" research/evidence/policy-check.json
fi
python tools/check_policy_immediate.py "$har" "$immediate" --workers "$workers"
python tools/check_policy_check.py "$saved" "$immediate" "$out/first.json" "$split" "$har" --workers "$workers"
