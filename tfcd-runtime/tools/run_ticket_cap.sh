#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -eq 3 ]];then
    saved=$(realpath -e "$2")
    prior=$(realpath -e "$3")
    shift 3
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_ticket_cap.sh [--verify tape_dir prices_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_ticket_cap_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-ticket-cap.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    for run in first second;do
        prior="$out/reference-$run"
        python tools/ticket_cap_reference.py "$prior" --workers "$workers"
        python tools/ticket_cap_eval.py "$out/$run" --workers "$workers"
        python tools/ticket_cap_scores.py "$out/$run" "$prior" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/ticket-cap.json
    done
    for f in prices.json prices.gz;do cmp "$out/reference-first/$f" "$out/reference-second/$f";done
    for f in tickets.json tickets.gz;do cmp "$out/first/$f" "$out/second/$f";done
    saved="$out/first"
fi
python tools/ticket_cap_scores.py "$saved" "$prior" "$out/checked.json"
cmp "$out/checked.json" research/evidence/ticket-cap.json
python tools/check_ticket_cap.py "$saved" "$prior" "$out/checked.json" --workers "$workers"
