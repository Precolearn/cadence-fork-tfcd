"""Check the two-point reserve and clean paired-check equivalence."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from paired_receipt_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.receiptClaims",
    "TFCD.receiptCount",
    "TFCD.receiptRoom",
    "TFCD.receiptPairClose",
    "TFCD.receiptUnsafe",
    "TFCD.receiptClean",
    "TFCD.receiptSame",
    "TFCD.receiptCost",
}
SAVED = ROOT / "research/evidence/paired-receipt-formal.json"


def examples():
    tests = []
    for path in product(tuple(product((False, True), repeat=2)), repeat=4):
        word = "[" + ",".join(f"({str(x).lower()},{str(y).lower()})" for x, y in path) + "]"
        u = sum(a for a, _ in path)
        wins = sum(b for _, b in path)
        bad = sum(a and not b for a, b in path)
        tests.append(
            f"example : TFCD.credited {word} = {u} ∧ TFCD.actualWins {word} = {wins} ∧ TFCD.falseWins {word} = {bad} := by decide +kernel"
        )
    for path in product(tuple(product((False, True), repeat=3)), repeat=2):
        word = (
            "["
            + ",".join(f"({str(x).lower()},{str(y).lower()},{str(z).lower()})" for x, y, z in path)
            + "]"
        )
        x, y = (str(a).lower() for a, _, _ in path)
        actions = f"[{x},{'true' if x == 'true' else y}]"
        tests.append(f"example : TFCD.cleanPaired false false {word} = {actions} := by decide +kernel")
    return tests


def verify():
    require(sha(ROOT / "research/PAIRED_RECEIPT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PairedReceipt.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.paired-receipt-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/paired_receipt_scores.py"),
        scope="Distinct claims on executed loans, at most one false positive once reserved. The clean rule rechecks a positive current reply after a negative past reply. The replay independently checks timing and one claim per loan.",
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
    print("Verified eight paired-check theorems,", result["examples"], "finite examples.")
