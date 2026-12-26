"""Check the prepayment, actual prefix margin and the distinction between paid and unpaid gains."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from seed_receipt_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.srSafety",
    "TFCD.srDebit",
    "TFCD.srRelease",
    "TFCD.srFallback",
    "TFCD.srDecompose",
    "TFCD.srSubsidy",
    "TFCD.srCompare",
    "TFCD.srAll",
    "TFCD.srCap",
    "TFCD.srTruth",
    "TFCD.srDisputed",
    "TFCD.srAgreed",
    "TFCD.srCost",
    "TFCD.srDirect",
}
SAVED = ROOT / "research/evidence/seed-receipt-formal.json"


def examples():
    checks = []
    for i in range(1024):
        r = i % 4
        w = (i // 4) % 4
        losses = (i // 16) % 8
        k = (i // 128) % 8
        relation = "0 ≤" if r + w >= k + losses else "0 >"
        checks.append(f"example : {relation} TFCD.srBalance {r} {w} {k} {losses} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SEED_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SeedReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.seed-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/seed_receipt_scores.py"),
        forecasts=sha(ROOT / "tools/frozen_forecasts.py"),
        scope="Arithmetic for safety, costs, attribution and contingent two-ballot decisions. The source promise and live feasibility require external evidence.",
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
    print("Verified", len(NAMES), "seed-receipt theorems,", result["examples"], "finite examples.")
