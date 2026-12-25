#!/usr/bin/env bash
# Use a pinned vote-offset trajectory. Build every temporary library from the supplied sources.
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 1 || $# == 2 )) || { echo 'usage: bash tools/run_frozen_context.sh [--verify first] offsets.gz [har.zip]' >&2;exit 2; }
old=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-frozen-context.XXXXXXXX")")
echo "Output: $out"
python tools/check_frozen_context_bound.py
if [[ -n $saved ]];then
    python tools/frozen_context_scores.py "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/frozen-context.json
else
    for run in first second; do
        python tools/frozen_context_eval.py "$har" "$old" "$out/$run"
        python tools/frozen_context_scores.py "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/frozen-context.json
    done
    for name in visible.json contexts.gz; do cmp "$out/first/$name" "$out/second/$name";done
    saved="$out/first"
fi
python tools/check_frozen_context.py "$har" "$old" "$saved" "$out/first.json"
echo "Verified context ceilings and single-report calibration."
