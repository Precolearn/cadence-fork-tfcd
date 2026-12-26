"""Check the reduction to natural states at common uncertainty."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from vote_state_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.vsCommon",
    "TFCD.vsIdentical",
    "TFCD.vsTwo",
    "TFCD.vsSuccess",
    "TFCD.vsFailure",
    "TFCD.vsNoBoth",
    "TFCD.vsBetween",
    "TFCD.vsTie",
    "TFCD.vsExample",
    "TFCD.vsDelay",
}
SAVED = ROOT / "research/evidence/vote-state-formal.json"


def examples():
    checks = []
    for ok in (True, False):
        for x in range(-20, 21):
            for k in (2, 7, 10):
                flag = str((-x if ok else x) > k).lower()
                checks.append(
                    f"example : TFCD.vsTrip {str(ok).lower()} ({x}) {k} = {flag} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/VOTE_STATE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/VoteState.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.vote-state-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/vote_state_scores.py"),
        scope="Functional equality under a common uncertainty bit, plus signed comparisons on integer examples. No floating point model or access to unobserved outcomes.",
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
    print("Verified", len(NAMES), "vote-state theorems,", result["examples"], "finite examples.")
