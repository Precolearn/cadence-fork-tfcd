"""Check the finite-horizon alarm inequality and the suffix-count transformation."""

import argparse
import json
from math import comb
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from split_alarm_scores import MIX, PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.saStopped",
    "TFCD.saLimited",
    "TFCD.saMedium",
    "TFCD.saLoose",
    "TFCD.saBudget",
    "TFCD.saInside",
    "TFCD.saBefore",
    "TFCD.saAfter",
    "TFCD.saOpposite",
    "TFCD.saStarts",
    "TFCD.saDelay",
}
SAVED = ROOT / "research/evidence/split-alarm-formal.json"


def examples():
    checks = []
    for n in range(8):
        for k in range(n + 1):
            den = (n + 1) * comb(n, k)
            require(MIX[n, k] == 1 / den, "prior mass")
            # Child probabilities sum to parent. Multiply by the three denominators.
            e = (n + 2) * comb(n + 1, k)
            f = (n + 2) * comb(n + 1, k + 1)
            checks.append(f"example : ({e} + {f}) * {den} = {e} * {f} := by decide +kernel")
            for b in range(n + 1):
                for y in range(max(0, k - n + b), min(k, b) + 1):
                    want = y + (n - b) - (k - y)
                    checks.append(f"example : TFCD.saCount {n} {k} {b} {y} = {want} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SPLIT_ALARM_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SplitAlarm.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.split-alarm-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/split_alarm_scores.py"),
        scope="Stopping on a finite binary tree with conserved scaled masses, threshold implications, count transformation and prior examples. The correspondence with the statistical model is mathematical. Data and machine arithmetic are outside Lean.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = verify()
    if args.output:
        require(not args.output.exists(), "existing result")
        write(args.output, result)
    else:
        ref = json.loads(SAVED.read_bytes())
        require({**result, "lean": ref["lean"]} == ref, "formal comparison")
    print("Verified", len(NAMES), "split-alarm theorems,", result["examples"], "finite examples.")
