"""Certify address reachability and the possible effect of two faulty ballots."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from double_receipt_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.drSymmetric",
    "TFCD.drDrop",
    "TFCD.drCounterfeit",
    "TFCD.drOnly",
    "TFCD.drBudget",
    "TFCD.drPrefix",
    "TFCD.drFirst",
    "TFCD.drAllPairs",
    "TFCD.drMasks",
    "TFCD.drLast",
    "TFCD.drIndirect",
}
SAVED = ROOT / "research/evidence/double-receipt-formal.json"


def examples():
    checks = []
    for truth in range(2):
        for left in range(2):
            for right in range(2):
                args = " ".join(("false", "true")[b] for b in (truth, left, right))
                claim = "none" if left != right else ("some false", "some true")[truth ^ left]
                checks.append(f"example : TFCD.drAnswer {args} = {claim} := by decide +kernel")
    for index in range(680):
        arrived = str(index < 676).lower()
        online = str(index < 675).lower()
        checks.append(
            f"example : decide ({index}+4 < 680) = {arrived} ∧ decide ({index}+5 < 680) = {online} := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/DOUBLE_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DoubleReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.double-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/double_receipt_scores.py"),
        scope="A causal request schedule with two votes. Replay, the corruption limit and the empirical recovery times are separate checks.",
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
    print("Verified", len(NAMES), "double-receipt theorems,", result["examples"], "finite examples.")
