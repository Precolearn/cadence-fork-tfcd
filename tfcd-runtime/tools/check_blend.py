"""Check the finite prediction weight update and the product bound."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.blend import BASE, MODES, SHARE, TOTAL, WEIGHT
from tfcd.trace import ensure


def verify():
    ensure(
        (BASE, WEIGHT, len(MODES), SHARE, TOTAL) == (65536, 16777216, 8, 128, 2**40),
        "different weight scheme",
    )
    facts = ("2^24=16777216", "2^16=65536", "2^40=65536*16777216", "2^24=8*2097152", "2^24=128*8*16384")
    checks = [f"example : ({v} : Prop) := by decide +kernel" for v in facts]
    proof = check_lean(ROOT / "formal/Blend.lean", checks, 5)
    return dict(
        **proof,
        schema="tfcd.blend.proof.v1",
        algorithm=digest(ROOT / "src/tfcd/blend.py"),
        assumptions="Positive expert support for the observed successor, integer share update rounded down or up, weights normalized, and per-step total including the fixed expert. Conditional product guarantee only. Does not prove Python execution, prediction accuracy, or energy.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    parsed = p.parse_args()
    report = verify()
    if parsed.output:
        write(parsed.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/blend-formal.json").read_bytes())
        ensure(all(report[k] == stored[k] for k in report if k != "lean"), "blend proof changed")
    print(report["lean"], list(report["axioms"]))
