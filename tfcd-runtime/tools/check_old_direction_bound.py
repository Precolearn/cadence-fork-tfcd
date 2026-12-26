"""Check opposite and unchanged pairs against a pair of observation windows."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from old_direction_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.odUnchanged",
    "TFCD.odFlipped",
    "TFCD.odMinimum",
    "TFCD.odAttain",
    "TFCD.odZero",
    "TFCD.odMidpoint",
    "TFCD.odJoint",
    "TFCD.odPooled",
    "TFCD.odStrictExample",
    "TFCD.odSame",
    "TFCD.odBetter",
}
SAVED = ROOT / "research/evidence/old-direction-formal.json"


def examples():
    checks = []
    for n in range(43):
        for b in range(13):
            allowed = n <= 2 * b
            marker = "" if allowed else "¬ "
            checks.append(
                f"example : {marker}(∃ x : Fin {n + 1}, x.val ≤ {b} ∧ {n}-x.val ≤ {b}) := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/OLD_DIRECTION_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/OldDirection.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.old-direction-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/old_direction_scores.py"),
        scope="One-person distances, optimal matching of unknown polarity, and separate midpoint budgets. The multi-person dynamic program is checked independently.",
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
    print("Verified", len(NAMES), "old-direction theorems,", result["examples"], "finite examples.")
