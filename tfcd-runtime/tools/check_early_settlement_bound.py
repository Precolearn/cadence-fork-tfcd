"""Check a separate next-step ledger and the query capacity inequalities."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from early_settlement_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.esFloor",
    "TFCD.esAllLoss",
    "TFCD.esBefore",
    "TFCD.esAfter",
    "TFCD.esAge",
    "TFCD.esPatient",
    "TFCD.esBudget",
    "TFCD.esNext",
    "TFCD.esPay",
    "TFCD.esGain",
    "TFCD.esSpend",
    "TFCD.esOne",
    "TFCD.esEnd",
    "TFCD.esTwo",
}
SAVED = ROOT / "research/evidence/early-settlement-formal.json"


def examples():
    checks = []
    for b in range(1, 5):
        for margin in range(9):
            for pending in range(21):
                requirement = max(0, pending - (b - 1) * margin)
                checks.append(
                    f"example : (({pending}:Nat)-{requirement}+{margin}) ≤ {b}*{margin} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/EARLY_SETTLEMENT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/EarlySettlement.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.early-settlement-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/early_settlement_scores.py"),
        scope="Borrowing floor, ambiguity, unknown ages, limited prepayment and horizon.",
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
    print("Verified", len(NAMES), "early-settlement theorems,", result["examples"], "finite examples.")
