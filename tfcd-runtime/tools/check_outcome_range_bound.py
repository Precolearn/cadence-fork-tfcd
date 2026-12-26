"""Check one-error extrema, cold-start impossibility and successful self-expiry."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from outcome_range_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rangeStep",
    "TFCD.rangeBound",
    "TFCD.rangeWitness",
    "TFCD.rangeSame",
    "TFCD.rangeUpper",
    "TFCD.rangeCold",
    "TFCD.rangeStart",
    "TFCD.rangeSelfLoss",
    "TFCD.rangeIdentity",
    "TFCD.rangeOtherWins",
}
SAVED = ROOT / "research/evidence/outcome-range-formal.json"


def examples():
    checks = []
    for count in range(5):
        for sequence in product(((0, 0), (1, -1), (0, -1), (-1, 1)), repeat=count):
            bits = ",".join(f"({a}, {b})" for a, b in sequence)
            outcomes = [
                sum(b if i == fault else a for i, (a, b) in enumerate(sequence))
                for fault in range(-1, count)
            ]
            checks.append(f"example : TFCD.rangeFloor [{bits}] = ({min(outcomes)}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/OUTCOME_RANGE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/OutcomeRange.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.outcome-range-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/outcome_range_scores.py"),
        scope="Sharp endpoints on a fixed realized action history with at most one corrupted receipt. No assertion about a future action or stability across histories.",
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
    print("Verified", len(NAMES), "outcome-range theorems,", result["examples"], "finite examples.")
