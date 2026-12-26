"""Verify the per-prefix necessary questions and recover a split vote."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from pivotal_return_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.pvExact",
    "TFCD.pvMinimal",
    "TFCD.pvSymmetric",
    "TFCD.pvEarlier",
    "TFCD.pvFirst",
    "TFCD.pvResume",
    "TFCD.pvAgreed",
    "TFCD.pvThird",
    "TFCD.pvRank",
    "TFCD.pvBound",
    "TFCD.pvLast",
    "TFCD.pvBare",
}
SAVED = ROOT / "research/evidence/pivotal-return-formal.json"


def examples():
    checks = []
    for size in range(45):
        for rank in range(size + 1):
            cost = rank + 1 if rank else size
            worst = size + int(size > 0)
            checks.append(
                f"example : {cost} ≤ TFCD.pvWorst {size} ∧ TFCD.pvWorst {size} = {worst} := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/PIVOTAL_RETURN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PivotalReturn.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.pivotal-return-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/pivotal_return_scores.py"),
        counterfactual=sha(ROOT / "tools/pivotal_return.c"),
        scope="Deterministic counterfactual actions, one false vote overall, correction before divergence and bounds on the cost of interrogation.",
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
    print("Verified", len(NAMES), "pivotal-return theorems,", result["examples"], "finite examples.")
