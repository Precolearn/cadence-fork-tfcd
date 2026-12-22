#!/usr/bin/env bash
# Timing trials for a dedicated bare-metal PREEMPT_RT host. Stops at the first unmet condition.
# Changes no kernel, permission or IRQ setting. See docs/hardware-trial.md.
set -euo pipefail
usage() {
    echo "Usage: tools/hardware_trial.sh check|short|day NEW_OUTPUT_DIR [har.zip]" >&2
    exit 64
}
[[ $# -ge 2 ]] || usage
stage="$1" out="$2" har="${3:-}"
case "$stage" in check | day) ;; short) [[ -f "$har" ]] || usage ;; *) usage ;; esac
# S1, S2, compaction worker, jitter monitor. Four different physical cores.
read -r -a cores <<<"${TFCD_CORES:-2 4 6 8}"
[[ ${#cores[@]} -eq 4 ]] || { echo "TFCD_CORES needs four CPU numbers" >&2; exit 64; }
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -m 700 "$out"
out="$(cd "$out" && pwd)"
[[ -z "$har" ]] || har="$(realpath "$har")"
cd "$root"
python="${PYTHON:-python3}"
export PYTHONPATH="$PWD/src:$PWD/tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# The certifier checks S1 and S2. The other two cores need the same isolation for the 0.5-B grid.
# isolcpus also removes the isolated CPUs from the inherited mask, so every step gets an explicit one.
mask="$("$python" - "${cores[@]}" <<'PY'
import sys
from pathlib import Path

from tfcd.linux import SYS, ids

cores = [int(v) for v in sys.argv[1:]]
isolated = ids((SYS / "isolated").read_text())
groups = [ids((SYS / f"cpu{c}/topology/thread_siblings_list").read_text()) for c in cores]
if len(set().union(*groups)) != sum(map(len, groups)):
    sys.exit("BLOCKED: the four CPUs must be on four different physical cores")
missing = sorted(set().union(*groups) - isolated)
if missing:
    sys.exit(f"BLOCKED: not isolated (including SMT siblings): {missing}")
spare = sorted(ids((SYS / "online").read_text()) - isolated)
if not spare:
    sys.exit("BLOCKED: no housekeeping CPU")
print(",".join(map(str, [spare[0], *cores])))
PY
)"
run() { taskset -c "$mask" "$python" "$@"; }
pair=(--core "${cores[0]}" --background "${cores[1]}")
run -m tfcd.hardware --preflight "${pair[@]}" --priority 90 --output "$out/preflight"

if [[ "$stage" == short ]]; then
    # 0.4-B, about 10 minutes: four ABBA windows, SCHED_FIFO 90, zero misses allowed.
    run -m tfcd.hardware --run "${pair[@]}" --priority 90 --period-us 1000 --deadline-us 1000 \
        --pairs 2 --output "$out/certify"
    # 0.5-B, about 40 minutes: the frozen grid, one long window and the joint verdict.
    run tools/interference_eval.py "$har" --cores "${cores[@]}" --output "$out/interference.json"
    run tools/interference_eval.py "$har" --cores "${cores[@]}" --long --output "$out/interference-long.json"
    run tools/interference_eval.py --conclude "$out/interference.json" "$out/interference-long.json" \
        --output "$out/interference-verdict.json"
    # The tool records misses without failing, so the frozen rules are enforced here.
    run - "$out/interference-verdict.json" <<'PY'
import json
import sys

verdict = json.load(open(sys.argv[1]))
found = verdict["analysis"]
if not (verdict["rule3_pass"] and found["hog_sensitive"] and found["rule2"] == "no substantial"):
    sys.exit(f"FAILED 0.5-B: {found['rule2']}, zero misses {verdict['rule3_pass']}, sensitive {found['hog_sensitive']}")
PY
elif [[ "$stage" == day ]]; then
    # 0.4-E: 86,400,000 consecutive 1 ms steps.
    run -m tfcd.soak --run "${pair[@]}" --output "$out/soak"
fi
echo "stage $stage passed, evidence in $out"
