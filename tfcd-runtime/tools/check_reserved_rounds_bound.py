"""Verify finite slot counts, remaining capacity and complementary recall."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from reserved_rounds_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rrExact",
    "TFCD.rrRoom",
    "TFCD.rrRequired",
    "TFCD.rrExtra",
    "TFCD.rrWait",
    "TFCD.rrBudget",
    "TFCD.rrLast",
    "TFCD.rrEnd",
    "TFCD.rrHeld",
    "TFCD.rrCannot",
    "TFCD.rrCue",
    "TFCD.rrMissing",
}
SAVED = ROOT / "research/evidence/reserved-rounds-formal.json"


def examples():
    checks = []
    for w in (32, 64):
        for p in range(4):
            n = sum(t < w or t % 4 == p for t in range(676))
            checks.append(f"example : TFCD.rrSlots {w} {p} = {n} := by decide +kernel")
            for extra in range(43):
                flag = str(extra + n < 232).lower()
                checks.append(
                    f"example : decide ({extra}+TFCD.rrSlots {w} {p} < 232) = {flag} := by decide +kernel"
                )
    for start in (636, 640, 644):
        for d in range(20, 46):
            flag = str(start + d <= 680 and d <= 42).lower()
            checks.append(
                f"example : decide ({d} ≤ min 42 (680 - {start})) = {flag} := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/RESERVED_ROUNDS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ReservedRounds.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.reserved-rounds-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/reserved_rounds_scores.py"),
        scope="Remaining slots at a fixed horizon, query prices and incompatible labels. No recovery guarantee.",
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
    print("Verified", len(NAMES), "reserved-rounds theorems,", result["examples"], "finite examples.")
