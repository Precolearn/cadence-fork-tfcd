"""Check appointment arithmetic, delayed settlement and prefix costs."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from owed_check_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ocSurvives",
    "TFCD.ocHorizon",
    "TFCD.ocReady",
    "TFCD.ocSameLoan",
    "TFCD.ocNotUrgent",
    "TFCD.ocPeak",
    "TFCD.ocSimple",
    "TFCD.ocDecider",
    "TFCD.ocPrefix",
    "TFCD.ocAdd",
    "TFCD.ocLimit",
    "TFCD.ocSplitNeeded",
}
SAVED = ROOT / "research/evidence/owed-check-formal.json"


def examples():
    checks = []
    for h in range(-1, 7):
        for u in range(1, 6):
            for due in range(1, 6):
                for v in (0, 1):
                    if due <= max(0, h):
                        checks.append(
                            f"example : ({due}:Int) ≤ {u}+max 0 ({h - 1 + 2 * v}) := by decide +kernel"
                        )
    for n in range(5):
        for entries in product(range(1, 4), repeat=n):
            rows = [(v, int(v == 3)) for v in entries]
            checks.append(
                f"example : TFCD.ocBills {rows} ≤ {2 * n}+TFCD.ocSplits {rows} := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/OWED_CHECK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/OwedCheck.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.owed-check-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/owed_check_scores.py"),
        scope="Settlement lemmas and the sum of per-item charges for any prefix. The trace generator, chosen schedule and data are not certified by these lemmas.",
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
    print("Verified", len(NAMES), "owed-check theorems,", result["examples"], "finite examples.")
