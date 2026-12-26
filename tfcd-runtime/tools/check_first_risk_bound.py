"""Check delayed losses, first refusal, one unit of slack and direct paid corrections."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from first_risk_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.frTrue",
    "TFCD.frSpend",
    "TFCD.frWin",
    "TFCD.frLoss",
    "TFCD.frZero",
    "TFCD.frIdentity",
    "TFCD.frHold",
    "TFCD.frStop",
    "TFCD.frExtra",
    "TFCD.frFee",
    "TFCD.frMatched",
    "TFCD.frShortest",
}
SAVED = ROOT / "research/evidence/first-risk-formal.json"


def examples():
    checks = []
    for b in range(2):
        for w in range(8):
            for losses in range(8):
                for u in range(6):
                    balance = b + w - losses - u
                    checks.append(
                        f"example : TFCD.frCredit {b} {w} {losses} {u} = ({balance}) := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/FIRST_RISK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/FirstRisk.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.first-risk-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/first_risk_scores.py"),
        orders=sha(ROOT / "tools/file_order_scores.py"),
        source=sha(ROOT / "tools/frozen_forecasts.py"),
        seed=sha(ROOT / "tools/seed_receipt_scores.py"),
        scope="Worst personal scores with correct delayed reports, first admission and conditional fee bounds. No assumption about the order transfers between cells.",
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
    print("Verified", len(NAMES), "first-risk theorems,", result["examples"], "finite examples.")
