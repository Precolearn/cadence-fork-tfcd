"""Check truthful decoding, single erasure, and identity and arrival restrictions."""

import argparse
import json
from pathlib import Path

from ballot_budget_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.bbSplitCost",
    "TFCD.bbAccept",
    "TFCD.bbWitness",
    "TFCD.bbNoRepeat",
    "TFCD.bbLower",
    "TFCD.bbAfterOne",
    "TFCD.bbNoHidden",
    "TFCD.bbSpent",
    "TFCD.bbSingleSource",
    "TFCD.bbEscape",
    "TFCD.bbOverlap",
    "TFCD.bbExtend",
    "TFCD.bbUnanimous",
}
SAVED = ROOT / "research/evidence/ballot-budget-formal.json"


def examples():
    checks = []
    for bits in range(512):
        for truth in (False, True):
            groups = [(bits >> (3 * i)) & 7 for i in range(3)]
            faults = [x.bit_count() for x in groups]
            actual = [3 - k if truth else k for k in faults]
            terms = [f"TFCD.bbFault {str(truth).lower()} {n}" for n in actual]
            checks.append("example : " + " + ".join(terms) + f" = {sum(faults)} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/BALLOT_BUDGET_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/BallotBudget.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.ballot-budget-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/ballot_budget_scores.py"),
        scope="Three simultaneous votes with two corrupted slots. The source guarantee and operational timing remain assumptions.",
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
    print("Verified", len(NAMES), "ballot-budget theorems,", result["examples"], "finite examples.")
