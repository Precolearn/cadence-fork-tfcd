"""Verify the timing of virtual evidence, cohort nesting, additive comparison and overdraft limit."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from start_timing_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.stWait",
    "TFCD.stEntry",
    "TFCD.stSignal",
    "TFCD.stNested",
    "TFCD.stRoom",
    "TFCD.stFeasible",
    "TFCD.stSum",
    "TFCD.stBound",
    "TFCD.stLocked",
    "TFCD.stOverbooked",
    "TFCD.stLast",
    "TFCD.stBlind",
}
SAVED = ROOT / "research/evidence/start-timing-formal.json"


def examples():
    checks = []
    for x in range(1, 22):
        for used in range(x + 1):
            checks.append(f"example : ({x}:Nat)-{used} = {x - used} := by decide +kernel")
    for b in range(-1, 65):
        for take in ("true", "false"):
            for win in ("true", "false"):
                v = b + ((1 if win == "true" else -1) if b >= 0 and take == "true" else 0)
                checks.append(f"example : TFCD.stNext ({b}) {take} {win} = ({v}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/START_TIMING_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/StartTiming.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.start-timing-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/start_timing_scores.py"),
        scope="Nesting of later opportunities, scalar decompositions, settlement rules and first-choice counterexample. Assignment probabilities are checked by enumeration in Python.",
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
    print("Verified", len(NAMES), "start-timing theorems,", result["examples"], "finite examples.")
