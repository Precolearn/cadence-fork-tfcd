"""Check orientation resets, prefix excursions and the assumed one-step factor."""

import argparse
import json
from itertools import accumulate, product
from pathlib import Path

from anchor_return_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.arEquivalent",
    "TFCD.arPositive",
    "TFCD.arNoJump",
    "TFCD.arDelay",
    "TFCD.arToggle",
    "TFCD.arRefund",
    "TFCD.arFactor",
    "TFCD.arBudget",
    "TFCD.arFastNotCertified",
    "TFCD.arRepeat",
}
SAVED = ROOT / "research/evidence/anchor-return-formal.json"


def examples():
    checks = []
    for n in range(8):
        for path in product((-1, 1), repeat=n):
            sums = list(accumulate(path, initial=0))
            score = sums[-1] - min(sums)
            checks.append(f"example : TFCD.arWalk 0 {list(path)} = ({score}) := by decide +kernel")
    for m in range(1, 37):
        for x in range(m // 3 + 1):
            checks.append(f"example : 4*{x}+({m}-{x}) ≤ 2*{m} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/ANCHOR_RETURN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/AnchorReturn.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.anchor-return-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/anchor_return_scores.py"),
        scope="Excursion recursion on a fixed orientation, payment arithmetic and the assumed conditional factor. Calibration cannot establish the premise.",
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
    print("Verified", len(NAMES), "anchor-return theorems,", result["examples"], "finite examples.")
