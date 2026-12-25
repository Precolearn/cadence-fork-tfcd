#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 1 )) || { echo 'usage: bash tools/run_dispute_delay.sh [--verify first] paths.bin.gz' >&2; exit 2; }
prior=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_dispute_delay_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-dispute-delay.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/dispute_delay_eval.py "$out/$run" --workers "$workers"
        python tools/dispute_delay_scores.py "$prior" "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/dispute-delay.json
    done
    for file in dispute.json delayed.gz;do cmp "$out/first/$file" "$out/second/$file"; done
    saved="$out/first"
else
    python tools/dispute_delay_scores.py "$prior" "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/dispute-delay.json
fi
python tools/check_dispute_delay.py "$prior" "$saved" "$out/first.json" --workers "$workers"
