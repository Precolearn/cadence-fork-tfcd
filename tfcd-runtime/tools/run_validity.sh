#!/usr/bin/env bash
# Rebuild and replay the two offline studies without downloading data or touching hardware.
set -euo pipefail
if [[ $# != 0 && $# != 2 ]]; then
    echo "usage: bash tools/run_validity.sh [har.zip motion.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
motion=$(realpath -e "${2:-$HOME/tfcd-work/motion.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-validity.XXXXXXXX")
echo "Output: $out"
bash tools/compile.sh
for study in validity qualification; do
    flags=()
    if [[ $study == qualification ]]; then flags+=(--qualified); fi
    for run in first second; do
        folder="$out/$study/$run"
        python tools/validity_eval.py "$har" "$motion" "$folder" "${flags[@]}"
        python tools/check_validity.py "$folder" --sources "$har" "$motion" "${flags[@]}"
    done
    for name in events.jsonl "$study.json"; do
        cmp "$out/$study/first/$name" "$out/$study/second/$name"
    done
    cmp "$out/$study/first/$study.json" "research/evidence/$study.json"
    python - "$out/$study/first/$study.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
result = json.loads(path.read_bytes())
print(path.stem, "reproduced")
for row in result["tests"]:
    print(row["test"], row["other"], "PASS" if row["pass"] else "FAIL",
          "motion %+.3f pp, har %+.3f pp" % (row["motion"] * 100, row["har"] * 100))
for data, row in result["sensors"].items():
    print(data, "alarm test", "PASS" if row["pass"] else "FAIL")
print("Meets screening criteria:", result["eligible"])
PY
done
echo "Both ledgers and reports match. Screening failures are research results."
