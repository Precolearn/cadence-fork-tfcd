#!/usr/bin/env bash
# Reuse the recorded qualifications and new-order ledgers, then test a third block.
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 2 || $# == 4 )) || { echo 'usage: bash tools/run_personal_limit.sh [--verify first] qualified paired [har.zip wisdm-uci.zip]' >&2;exit 2; }
qualified=$(realpath -e "$1")
paired=$(realpath -e "$2")
shift 2
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_personal_limit_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-limit.XXXXXXXX")")
echo "Output: $out"
for run in first second;do
    if [[ -z "$saved" ]];then
        python tools/personal_limit_eval.py "$har" "$wisdm" "$out/$run"
        folder="$out/$run"
    else
        folder="$saved"
    fi
    python tools/personal_limit_scores.py "$qualified" "$paired" "$folder" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/personal-limit.json
done
if [[ -z "$saved" ]];then
    cmp "$out/first/trace.json" "$out/second/trace.json"
    for file in "$out"/first/*.bin.gz; do cmp "$file" "$out/second/${file##*/}";done
    saved="$out/first"
fi
python tools/check_personal_trace.py "$har" "$wisdm" "$saved"
python tools/check_personal_limit.py "$qualified" "$paired" "$saved" "$out/first.json"
