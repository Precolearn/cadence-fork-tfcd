#!/usr/bin/env bash
# Use a pinned capacity trajectory. Build every temporary library from the supplied sources.
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 1 || $# == 2 )) || { echo 'usage: bash tools/run_switch_cause.sh [--verify first] events.jsonl [har.zip]' >&2;exit 2; }
old=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-switch.XXXXXXXX")")
echo "Output: $out"
if [[ -n $saved ]];then
    python - "$old" <<'PY'
import json,sys
from pathlib import Path
from tfcd.artifacts import digest

if digest(Path(sys.argv[1]))!=json.loads(Path("research/evidence/capacity.json").read_bytes())["ledger"]:
    raise SystemExit("Different reference ledger")
PY
    python tools/switch_cause_scores.py "$saved" "$out/first.json"
    cmp "$out/first.json" research/evidence/switch-cause.json
else
    for run in first second; do
        python tools/switch_cause_eval.py "$har" "$old" "$out/$run"
        python tools/switch_cause_scores.py "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/switch-cause.json
    done
    for name in variants.json switches.gz; do cmp "$out/first/$name" "$out/second/$name";done
    saved="$out/first"
fi
python tools/check_switch_cause.py "$har" "$saved" "$out/first.json"
echo "Verified cause, timing and effects of contextual moves."
