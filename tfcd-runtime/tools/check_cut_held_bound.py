"""Check coverage, vetoes and tie order on a complete held band."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from cut_held_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.heldVeto",
    "TFCD.heldAppend",
    "TFCD.heldWorst",
    "TFCD.heldTies",
    "TFCD.heldFirst",
    "TFCD.heldJoin",
    "TFCD.heldRight",
    "TFCD.heldGap",
    "TFCD.heldSlice",
    "TFCD.heldProfile",
}
SAVED = ROOT / "research/evidence/cut-held-formal.json"


def examples():
    checks = []
    for a in range(-4, 5):
        for b in range(-4, 5):
            for x in range(-4, 5):
                ok = a <= x < b
                checks.append(
                    f"example : {' ' if ok else '¬ '}TFCD.heldPiece ({a}) ({b}) ({x}) := by decide +kernel"
                )
    for x in range(-4, 5):
        for y in range(-4, 5):
            checks.append(
                f"example : {' ' if min(x, y) >= 0 else '¬ '}TFCD.heldValid [{x},{y}] := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/CUT_HELD_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CutHeld.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cut-held-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cut_held_scores.py"),
        scope="Nonnegative floors and half-open refinements. Numeric paths, sorted endpoints, draw uniqueness and reissue are independent checks.",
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
    print("Verified", len(NAMES), "cut-held theorems,", result["examples"], "finite examples.")
