"""Verify the minimum cost of protecting one anonymous account."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from owner_balance_scores import PLAN, fee

from tfcd.artifacts import write

NAMES = {
    "TFCD.ownerCounts",
    "TFCD.ownerClean",
    "TFCD.ownerMiss",
    "TFCD.ownerStart",
    "TFCD.ownerNecessary",
    "TFCD.ownerMonotone",
    "TFCD.ownerPairedFloor",
    "TFCD.ownerFirstFee",
}
SAVED = ROOT / "research/evidence/owner-balance-formal.json"


def examples():
    checks = []
    for path in product(range(3), repeat=5):
        positive = sum(t > 0 for t in path)
        doubles = path.count(2)
        values = str(list(path))
        checks.append(
            f"example : TFCD.ownerPositive {values} = {positive} ∧ TFCD.ownerDouble {values} = {doubles} := by decide +kernel"
        )
    for k in range(129):
        checks.append(f"example : TFCD.ownerFee {k} = {fee(k)} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/OWNER_BALANCE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/OwnerBalance.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.owner-balance-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/owner_balance_scores.py"),
        scope="A clean transcript for one receiver, independent unknown outcomes on unchecked actions. Losing one singleton may be consistent with the observed votes. Conditional counting lower bound, including the repeated prefix across two worlds.",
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
    print("Verified eight per-owner theorems,", result["examples"], "finite examples.")
