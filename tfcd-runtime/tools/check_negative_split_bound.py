"""Check span intersections and the feasibility of the measured joint runs."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from negative_split_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.splitLow",
    "TFCD.splitHigh",
    "TFCD.splitTie",
    "TFCD.splitLast",
    "TFCD.splitGlue",
    "TFCD.splitUnique",
    "TFCD.splitHole",
    "TFCD.splitSame",
    "TFCD.splitEvent",
    "TFCD.splitCancel",
    "TFCD.splitWorst",
    "TFCD.splitNever",
    "TFCD.splitNoPoint",
    "TFCD.splitLocal",
}
SAVED = ROOT / "research/evidence/negative-split-formal.json"


def examples():
    from fractions import Fraction

    book = json.loads((ROOT / "research/evidence/negative-split.json").read_bytes())
    checks = []
    for row in book["panels"].values():
        cap = row["best_floor"]
        require((cap >= 0) == bool(row["passed"]), "floor")
        if cap < 0:
            checks.append(f"example : ({cap} : Int) < 0 := by decide +kernel")
        if row["at_choice"] is not None:
            a, b = row["at_choice"]
            value = "0 ≤" if cap >= 0 else "0 >"
            checks.append(f"example : {value} min ({a} : Int) ({b}) := by decide +kernel")
        left = -33
        for a, b in row["passed"]:
            for x, y in [(left, a), (a, b)]:
                gap = Fraction(y) - Fraction(x)
                checks.append(f"example : (0 : Int) < ({gap.numerator}) := by decide +kernel")
            left = b
        for paths in row["retained"]:
            left = -32
            for a, b, *tail in paths:
                require(a == left, "tile")
                n, m, seen, _ = tail[-4:]
                event = "> 0" if seen & 2 else "= 0"
                gap = Fraction(b) - Fraction(a)
                checks.append(
                    f"example : (0 : Int) < ({gap.numerator}) ∧ {m} ≤ {n} ∧ {n} {event} := by decide +kernel"
                )
                left = b
            require(left == 32, "end")
    return checks


def verify():
    require(sha(ROOT / "research/NEGATIVE_SPLIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/NegativeSplit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.negative-split-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/negative_split_scores.py"),
        scope="Ordered integer ranks, conditional arithmetic and observed spans. Rust state and floating evaluation are checked by replay.",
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
    print("Verified", len(NAMES), "negative-split theorems,", result["examples"], "finite examples.")
