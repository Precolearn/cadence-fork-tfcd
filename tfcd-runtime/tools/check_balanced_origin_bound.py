"""Check person rotations, signed controls and the price of returning to R."""

import argparse
import json
from pathlib import Path

from balanced_origin_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.boPerClass",
    "TFCD.boReserve",
    "TFCD.boScale",
    "TFCD.boUnits",
    "TFCD.boMoved",
    "TFCD.boNegative",
    "TFCD.boRotateThree",
    "TFCD.boRotateTwo",
    "TFCD.boCenter",
    "TFCD.boCap",
    "TFCD.boLock",
    "TFCD.boHome",
    "TFCD.boSharp",
    "TFCD.boSuffix",
    "TFCD.boLabels",
}
SAVED = ROOT / "research/evidence/balanced-origin-formal.json"


def examples():
    checks = []
    for j in range(9):
        for c in range(2):
            checks.append(f"example : TFCD.boCount {j} {c} = 12 := by decide +kernel")
            for k in range(9):
                y = 1 + int((j + k) % 9 // 3 == c)
                checks.append(f"example : TFCD.boQuota {j} {k} {c} = {y} := by decide +kernel")
    for bits in range(256):
        s = 0
        term = "0"
        for k in range(8):
            inc = 1 if bits >> k & 1 else -1
            term = f"(TFCD.boFollow {term} ({inc}))"
            if s >= 0:
                s += inc
        checks.append(f"example : {term} = ({s}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/BALANCED_ORIGIN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/BalancedOrigin.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.balanced-origin-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/balanced_origin_scores.py"),
        sampler=sha(ROOT / "tools/balanced_origin_draw.py"),
        scope="Arithmetic of the matched design, displacement and the per-person R/H bound. No distributional or unseen-subject guarantee.",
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
    print("Verified", len(NAMES), "balanced-origin theorems,", result["examples"], "finite examples.")
