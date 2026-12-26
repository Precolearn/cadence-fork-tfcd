"""Test group accounting, individual reserves and the cost of a common orientation."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from cohort_alarm_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.caConflict",
    "TFCD.caMajority",
    "TFCD.caMasked",
    "TFCD.caPartition",
    "TFCD.caCounterexample",
    "TFCD.caEvery",
    "TFCD.caLoan",
    "TFCD.caRemain",
    "TFCD.caOnlyOne",
    "TFCD.caCannotTell",
}
SAVED = ROOT / "research/evidence/cohort-alarm-formal.json"


def examples():
    checks = []
    for n in (9, 21):
        for k in range(n + 1):
            for j in range(n - k + 1):
                x, y = k, j
                checks.append(f"example : min {x} {y} = {min(x, y)} := by decide +kernel")
    for changed in range(-12, 1):
        for stay in range(1, 13):
            checks.append(f"example : ({changed}:Int)+{stay} = ({changed + stay}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/COHORT_ALARM_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CohortAlarm.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cohort-alarm-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cohort_alarm_scores.py"),
        scope="Binary actions and additive per-owner scores. No assertion about the existence of observable identities or the reliability of another cohort.",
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
    print("Verified", len(NAMES), "cohort-alarm theorems,", result["examples"], "finite examples.")
