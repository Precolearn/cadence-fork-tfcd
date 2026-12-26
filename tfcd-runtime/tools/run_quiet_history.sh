#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_quiet_history.sh [--verify first] [har.zip]' >&2; exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_quiet_history_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-quiet-history.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/quiet_history_eval.py "$out/$run" --workers "$workers"
        python tools/quiet_history_scores.py "$har" "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/quiet-history.json
    done
    for file in history.json history.gz;do cmp "$out/first/$file" "$out/second/$file"; done
    saved="$out/first"
else
    python tools/quiet_history_scores.py "$har" "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/quiet-history.json
fi
python tools/check_quiet_history.py "$har" "$saved" "$out/first.json" --workers "$workers"
