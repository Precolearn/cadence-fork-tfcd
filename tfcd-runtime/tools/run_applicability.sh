#!/usr/bin/env bash
# Rebuild and replay the offline comparison. No network, hardware approval or actuation.
set -euo pipefail
if [[ $# != 0 && $# != 2 ]]; then
    echo "usage: bash tools/run_applicability.sh [har.zip motion.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
motion=$(realpath -e "${2:-$HOME/tfcd-work/motion.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-applicability.XXXXXXXX")
echo "Output: $out"
bash tools/compile.sh
for run in first second; do
    python tools/applicability_parity.py --output "$out/$run-parity.json"
    python tools/applicability_eval.py "$har" "$motion" "$out/$run"
    python tools/check_applicability.py "$out/$run"
    python tools/applicability_context.py "$out/$run"
done
cmp "$out/first-parity.json" "$out/second-parity.json"
for file in comparison.json events.jsonl context.json; do
    cmp "$out/first/$file" "$out/second/$file"
done
cmp "$out/first-parity.json" research/evidence/applicability-parity.json
cmp "$out/first/comparison.json" research/evidence/applicability.json
cmp "$out/first/context.json" research/evidence/applicability-context.json
python tools/applicability_parity.py --timing --output "$out/host-timing.json"
python - "$out/first/comparison.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_bytes())
for gate in result["comparisons"]:
    print(gate["world"], gate["other"], "PASS" if gate["pass"] else "FAIL")
print("Reproduction matched. Multi-context candidate eligible:", result["eligible"])
PY
