#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 1 )) || { echo 'usage: bash tools/run_double_receipt.sh [--verify first] issued.gz' >&2; exit 2; }
prior=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_double_receipt_bound.py
python tools/check_double_sites.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-double-receipt.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/double_receipt_eval.py "$out/$run" --workers "$workers"
        python tools/double_receipt_scores.py "$out/$run" "$prior" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/double-receipt.json
    done
    for file in singles.json singles.gz pairs.json pairs.gz double.json;do cmp "$out/first/$file" "$out/second/$file"; done
    saved="$out/first"
else
    python tools/double_receipt_scores.py "$saved" "$prior" "$out/first.json"
    cmp "$out/first.json" research/evidence/double-receipt.json
fi
python tools/check_double_receipt.py "$saved" "$prior" "$out/first.json" --workers "$workers"
