"""Certify that each loss at zero exactly accounts for one terminal failure."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from zero_point_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.zpGateZero",
    "TFCD.zpPositive",
    "TFCD.zpFrozen",
    "TFCD.zpBound",
    "TFCD.zpAccounting",
    "TFCD.zpMissIdentity",
    "TFCD.zpAtMostOne",
    "TFCD.zpInvariant",
    "TFCD.zpBetter",
    "TFCD.zpWorse",
}
SAVED = ROOT / "research/evidence/zero-point-formal.json"


def examples():
    from itertools import product

    from zero_point_scores import play

    checks = []
    bits = list(product((False, True), repeat=2))
    for steps in product(bits, repeat=5):
        events = [(1 if w else -1, h, False, False, False) for h, w in steps]
        marks, data = play(events, "short")
        records = [(bool(a & 1), h, w) for a, (h, w) in zip(marks, steps, strict=True)]
        seq = str(records).lower()
        checks.append(
            f"example : TFCD.zpEnd 0 {seq} = ({data[0]}) ∧ TFCD.zpMiss 0 {seq} = {data[3] - data[4]} := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/ZERO_POINT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ZeroPoint.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.zero-point-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/zero_point_scores.py"),
        scope="The short support gate is immaterial above zero. One unanswered zero-balance risk can stop a sequence. No dominance between the gates follows.",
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
    print("Verified", len(NAMES), "zero-point theorems,", result["examples"], "finite examples.")
