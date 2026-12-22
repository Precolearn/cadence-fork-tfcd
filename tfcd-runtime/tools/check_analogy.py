"""Confirm the integer redistribution bound in Lean, including both branches."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.analogy import MASS, TOTAL, WEIGHT, adjust
from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def verify():
    ensure((TOTAL, WEIGHT, MASS) == (2**40, 2**24, 2**64), "different normalizers")
    checks = []
    for g, p, q in product(
        [1, 2, 497, WEIGHT // 2, WEIGHT - 2, WEIGHT - 1], [1, 123456, TOTAL - 6], [1, 94567, TOTAL - 6]
    ):
        revised = adjust(g, p, q)
        a = g * q
        b = (WEIGHT - g) * p
        checks.append(f"example : TFCD.analogGate {a} {b} = {revised} := by decide +kernel")
    proof = check_lean(ROOT / "formal/Analogy.lean", checks, 7)
    return dict(
        **proof,
        algorithm=digest(ROOT / "src/tfcd/analogy.py"),
        cases=len(checks),
        schema="tfcd.analogy.proof.v1",
        assumptions="The two branches use nonnegative integer scores with a common denominator. The realized mixture is positive and the last contribution is bounded by its sum. The product bound uses the specified integer gate, starting at equal weights. No claim about top choices, distribution shift, Python execution or power consumption.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = verify()
    if args.output:
        write(args.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/analogy-formal.json").read_bytes())
        ensure(all(report[k] == stored[k] for k in report if k != "lean"), "changed analogy proof")
    print(report["lean"], report["cases"], list(report["axioms"]))
