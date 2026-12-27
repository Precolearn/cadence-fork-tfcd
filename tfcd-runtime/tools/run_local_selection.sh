#!/usr/bin/env bash
set -euo pipefail
args=()
if [[ $# == 3 && $1 == --verify ]]; then
    har=$(realpath -e "$2")
    study=$(realpath -e "$3")
    args=(--har "$har" --study "$study")
elif [[ $# != 0 ]]; then
    echo 'usage: bash tools/run_local_selection.sh [--verify har.zip existing-trial]' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/tools:$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_local_selection.py "${args[@]}"
python tools/check_window_ceiling.py
python tools/check_detector_channel.py "${args[@]}"
if [[ $# == 3 ]]; then
    python tools/check_detector_isolation.py "$har" "$study"
    python tools/check_detector_names.py "$har" "$study"
    python tools/check_paid_windows.py "$har" "$study"
    python tools/check_detector_costs.py --verify "$har" "$study"
    python - "$study/independent" "$har" <<'PY'
import sys
from pathlib import Path

from check_local_selection import load
from check_validity import require
from local_allocation import audit

actual = audit(*map(Path, sys.argv[1:]))
old = load("local-allocation")
# Allocator sizes and timing vary between hosts. Verify the work itself.
for key in ("calls", "sampled", "raw", "checker"):
    require(actual[key] == old[key], "changed isolated update replay: " + key)
print("Replayed own updates with shared service disabled.", dict(actual["calls"]))
print("Field-cost maxima on this interpreter, bytes:", actual["joint"])
PY
else
    python tools/check_detector_costs.py
fi
echo "No new actions, participants or hardware approval."
