"""Verify matched-question effects and the four-factor allocation."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from matched_order_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.moSplit",
    "TFCD.moFirst",
    "TFCD.moGuard",
    "TFCD.moLocked",
    "TFCD.moBridge",
    "TFCD.moContrast",
    "TFCD.moWeights",
    "TFCD.moEnd",
    "TFCD.moClock",
    "TFCD.moFrozen",
}
SAVED = ROOT / "research/evidence/matched-order-formal.json"


def examples():
    checks = []
    for a in range(-3, 4):
        for b in range(-3, 4):
            for c in range(-3, 4):
                for d in (-2, 0, 2):
                    net = a - b - c - d
                    checks.append(
                        f"example : (({a}) : Int)-({b})-({c})-({d})=({net}) := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/MATCHED_ORDER_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/MatchedOrder.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.matched-order-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/matched_order_scores.py"),
        scope="Membership and history bridge, accounting, interactions and exact four-way mean allocation.",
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
    print("Verified", len(NAMES), "matched-order theorems,", result["examples"], "finite examples.")
