"""Check ordered draws, their error-free subset, and the fixed-table bound."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.spotcheck import MAX_DRAW, miss_bound
from tfcd.trace import ensure


def verify():
    checks = []
    ensure(MAX_DRAW == 6, "changed design")
    for m in range(1, 33):
        for d in sorted({1, min(2, m), min(4, m), m}):
            for k in sorted({1, min(3, m), min(MAX_DRAW, m)}):
                q = miss_bound(m, d, k)
                checks.append(
                    f"example : TFCD.falling {m - d} {k} * {q.denominator} = TFCD.falling {m} {k} * {q.numerator} ∧ 0 < TFCD.falling {m} {k} := by decide +kernel"
                )
    proof = check_lean(ROOT / "formal/Spotcheck.lean", checks, 3)
    ensure(
        set(proof["axioms"]) == {"TFCD.spotCount", "TFCD.spotAvoid", "TFCD.spotBound"},
        "unverified counts",
    )
    return dict(
        **proof,
        schema="tfcd.spotcheck.proof.v1",
        cases=len(checks),
        algorithm=digest(ROOT / "src/tfcd/spotcheck.py"),
        scope="Fixed truth table and forecasts, distinct cell IDs, uniform ordered draws without replacement. Acceptance requires every selected edge to be tested and to match. Counts include noncompletion in the denominator. No bound on posterior error, adaptive machines, rerolls, nonuniform RNG, software or hardware.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = verify()
    if a.output:
        write(a.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/spotcheck-formal.json").read_bytes())
        ensure(all(v == stored[k] for k, v in report.items() if k != "lean"), "changed proof")
    print(report["lean"], report["cases"], list(report["axioms"]))
