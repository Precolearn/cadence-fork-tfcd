"""Check the deferred ledger and the capacity lower bound."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from deferred_check_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.deferredSnoc",
    "TFCD.deferredAccounts",
    "TFCD.deferredSafe",
    "TFCD.deferredCertified",
    "TFCD.deferredFalseRefund",
    "TFCD.deferredCapacity",
    "TFCD.deferredMinimum",
}
SAVED = ROOT / "research/evidence/deferred-check-formal.json"


def examples():
    tests = []
    for n in range(7):
        for bits in product((0, 1), repeat=n):
            word = "[" + ",".join("true" if b else "false" for b in bits) + "]"
            tests.append(f"example : TFCD.unpaidValue {word} = {2 * sum(bits)} := by decide +kernel")
    for values in product(range(3), repeat=3):
        for active in product((False, True), repeat=3):
            xs = (
                "["
                + ",".join(f"({str(b).lower()},{v})" for b, v in zip(active, values, strict=True))
                + "]"
            )
            value = sum(x * y for x, y in zip(active, values, strict=True))
            tests.append(
                f"example : TFCD.rowScore {xs} = {value} ∧ TFCD.activeRows {xs} = {sum(active)} ∧ TFCD.rowExtra 1 {xs} = {values.count(2)} := by decide +kernel"
            )
    return tests


def verify():
    require(sha(ROOT / "research/DEFERRED_CHECK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DeferredCheck.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.deferred-check-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/deferred_check_scores.py"),
        scope="Abstract FIFO state with certified current wins and previously unpaid true wins. Includes arbitrary dropped receipts and a path-capacity counting bound. The callback timing, price and datasets are checked separately.",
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
    print("Verified seven deferred-accounting theorems,", result["examples"], "finite examples.")
