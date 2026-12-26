#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 3 ]];then
    saved=$(realpath -e "$2")
    immediate=$(realpath -e "$3")
    shift 3
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_entry_swap.sh [--verify tape immediate.json] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_entry_swap_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-entry-swap.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    immediate="$out/immediate.json"
    python tools/cut_followup_eval.py "$immediate" --har "$har" --workers "$workers"
    for run in first second;do
        python tools/entry_swap_eval.py "$har" "$out/$run" --workers "$workers"
        python tools/entry_swap_scores.py "$out/$run" "$har" "$immediate" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/entry-swap.json
    done
    for file in swaps.gz groups.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/entry_swap_scores.py "$saved" "$har" "$immediate" "$out/checked.json"
cmp "$out/checked.json" research/evidence/entry-swap.json
python tools/check_entry_swap.py "$saved" "$har" "$out/checked.json" --workers "$workers"
