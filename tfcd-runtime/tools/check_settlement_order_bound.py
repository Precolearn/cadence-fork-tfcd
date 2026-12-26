"""Verify isolated selection and settlement contrasts."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from settlement_order_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.soFour",
    "TFCD.soSymmetry",
    "TFCD.soRefund",
    "TFCD.soJoint",
    "TFCD.soFirst",
    "TFCD.soFloor",
    "TFCD.soOriginal",
    "TFCD.soPaid",
    "TFCD.soLook",
    "TFCD.soBalanced",
    "TFCD.soTie",
    "TFCD.soWhenOne",
}
SAVED = ROOT / "research/evidence/settlement-order-formal.json"


def examples():
    checks = []
    for w in range(1, 14):
        for a in range(9):
            for b in range(9):
                left = 2 * w * w * a
                right = 2 * w * w * (b + 3)
                checks.append(
                    f"example : (({left}:Nat) ≥ {right}) ↔ ({a}:Nat) ≥ {b}+3 := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/SETTLEMENT_ORDER_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SettlementOrder.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.settlement-order-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/settlement_order_scores.py"),
        scope="Delay and first-loss interactions, timing, weighted ties and both loss limits.",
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
    print("Verified", len(NAMES), "settlement-order theorems,", result["examples"], "finite examples.")
