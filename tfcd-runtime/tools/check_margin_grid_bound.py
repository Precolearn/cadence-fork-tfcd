"""Check threshold endpoints, gate composition and paired counts."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from margin_grid_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.mgSmall",
    "TFCD.mgStrict",
    "TFCD.mgEquals",
    "TFCD.mgOff",
    "TFCD.mgLow",
    "TFCD.mgHigh",
    "TFCD.mgReject",
    "TFCD.mgDemand",
    "TFCD.mgBoundary",
    "TFCD.mgWorlds",
    "TFCD.mgMask",
    "TFCD.mgFolds",
    "TFCD.mgCompare",
    "TFCD.mgBoth",
}
SAVED = ROOT / "research/evidence/margin-grid-formal.json"


def examples():
    checks = []
    for m in range(200, 1001, 200):
        for a in (1010, 1100):
            for s in (29, 30):
                limit = 200 if s == 29 else m
                for f in (1009, 1010, 1099, 1100):
                    for x in (limit - 1, limit, limit + 1):
                        result = 0 if x <= limit else 2 if s < 30 or f >= a else 1
                        checks.append(
                            f"example : TFCD.mgRoute {x} {s} {f} {m} {a} = {result} := by decide +kernel"
                        )
    for k in range(64):
        args = " ".join(str((k >> j) & 1) for j in range(6))
        checks.append(f"example : TFCD.mgOK {args} = {str(k == 0).lower()} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/MARGIN_GRID_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/MarginGrid.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.margin-grid-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/margin_grid_scores.py"),
        grids=sha(ROOT / "tools/margin_grid_eval.py"),
        immediate=sha(ROOT / "tools/margin_grid_immediate.py"),
        scope="Integer-scaled threshold comparisons and joint criteria. Floating-point states, acquisition, actions and outcome counts are independently replayed.",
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
    print("Verified", len(NAMES), "margin-grid theorems,", result["examples"], "finite examples.")
