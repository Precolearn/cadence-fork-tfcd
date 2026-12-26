"""Prove consistency costs and restoration of delayed signed votes under exhausted or shared mistakes."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from shadow_receipt_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.srMin",
    "TFCD.srWitness",
    "TFCD.srCost",
    "TFCD.srForced",
    "TFCD.srSpent",
    "TFCD.srFill",
    "TFCD.srInvert",
    "TFCD.srOneSided",
    "TFCD.srAddress",
    "TFCD.srPaid",
    "TFCD.srNoStart",
}
SAVED = ROOT / "research/evidence/shadow-receipt-formal.json"


def examples():
    checks = []
    for f, w, g, v, e in product(range(4), range(4), range(4), range(4), range(2)):
        charge = min((f if h else w) + (g if c else v) + e for h, c in product((0, 1), repeat=2))
        checks.append(f"example : TFCD.srCharge {f} {w} {g} {v} {e} = {charge} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SHADOW_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ShadowReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.shadow-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/shadow_receipt_scores.py"),
        scope="Conditional single-step and induction obligations for identical-input paths. Stability of any feature partition is a separate empirical question.",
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
    print("Verified", len(NAMES), "shadow-receipt theorems,", result["examples"], "finite examples.")
