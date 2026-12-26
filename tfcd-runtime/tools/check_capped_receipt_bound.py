"""Check deadline monotonicity and the spare slot invariant."""

import argparse
import json
from pathlib import Path

from capped_receipt_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.caUrgent",
    "TFCD.caQueue",
    "TFCD.caPrefix",
    "TFCD.caEnough",
    "TFCD.caMonotone",
    "TFCD.caDefault",
    "TFCD.caAhead",
    "TFCD.caEarlier",
    "TFCD.caLater",
    "TFCD.caMoves",
    "TFCD.caPair",
    "TFCD.caLast",
    "TFCD.caDelay",
}
SAVED = ROOT / "research/evidence/capped-receipt-formal.json"


def examples():
    checks = []
    for b in (2, 3):
        for s in range(1, 23):
            for current in range((b - 1) * (s + 1) + 1):
                limit = (b - 1) * s - 1
                take = max(0, current - limit)
                checks.append(
                    f"example : ({current}:Nat)-{take} ≤ {limit} ∧ {take} ≤ {b} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/CAPPED_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CappedReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.capped-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/capped_receipt_scores.py"),
        scope="EDF queue reserve, tie margin, liquid balance and one-tick deferral.",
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
    print("Verified", len(NAMES), "capped-receipt theorems,", result["examples"], "finite examples.")
