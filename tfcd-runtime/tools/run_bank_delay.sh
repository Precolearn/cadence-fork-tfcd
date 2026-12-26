#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_bank_delay.sh [--verify first]' >&2; exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_bank_delay_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-bank-delay.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/bank_delay_eval.py "$out/$run" --workers "$workers"
        python tools/bank_delay_scores.py "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/bank-delay.json
    done
    for file in bank.json bank.gz;do cmp "$out/first/$file" "$out/second/$file"; done
    saved="$out/first"
else
    python tools/bank_delay_scores.py "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/bank-delay.json
fi
python tools/check_bank_delay.py "$saved" "$out/first.json" --workers "$workers"
