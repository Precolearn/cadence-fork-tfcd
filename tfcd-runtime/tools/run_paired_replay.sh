#!/usr/bin/env bash
# Only the compact disagreement log and hashes are needed to check an existing run.
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 0 || $# == 2 )) || { echo 'usage: bash tools/run_paired_replay.sh [--verify first] [har.zip wisdm-uci.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
wisdm=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-paired-replay.XXXXXXXX")")
echo "Output: $out"
if [[ -n $saved ]];then
    python tools/paired_replay_scores.py "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/paired-replay.json
else
    for run in first second;do
        python tools/paired_replay_eval.py "$har" "$wisdm" "$out/$run"
        python tools/paired_replay_scores.py "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/paired-replay.json
    done
    cmp "$out/first/trace.json" "$out/second/trace.json"
    for file in "$out"/first/*.bin.gz; do cmp "$file" "$out/second/${file##*/}";done
    saved="$out/first"
fi
python tools/check_paired_replay.py "$har" "$wisdm" "$saved" "$out/first.json"
echo "Verified two draw blocks per cohort with the original eligibility tests."
