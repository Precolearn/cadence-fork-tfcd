"""Check request equivalence for deterministic replay and the joint gates."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from cut_followup_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.followHidden",
    "TFCD.followSeen",
    "TFCD.followReplay",
    "TFCD.followSeparate",
    "TFCD.followReject",
    "TFCD.followLoss",
    "TFCD.followDispute",
    "TFCD.followFirst",
    "TFCD.followUnvisited",
    "TFCD.followCounterexample",
}
SAVED = ROOT / "research/evidence/cut-followup-formal.json"


def examples():
    checks = []
    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                for d in range(3):
                    ok = min(a, b, c) >= 0 and d == 0
                    checks.append(
                        f"example : {' ' if ok else '¬ '}TFCD.followPass ({a}) ({b}) ({c}) {d} := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/CUT_FOLLOWUP_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CutFollowup.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cut-followup-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cut_followup_scores.py"),
        scope="Equality of observations implies equality of deterministic traces for each fork separately. Eligibility and first veto logic do not certify generalization.",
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
    print("Verified", len(NAMES), "cut-followup theorems,", result["examples"], "finite examples.")
