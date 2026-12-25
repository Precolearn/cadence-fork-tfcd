"""Verify the conditional peak, counting budget and missed-disagreement obstruction."""

import argparse
import json
from math import comb
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from finite_risk_scores import PLAN, certificate

from tfcd.artifacts import write

NAMES = {
    "TFCD.frPeak",
    "TFCD.frSharp",
    "TFCD.frIndex",
    "TFCD.frAlter",
    "TFCD.frRelative",
    "TFCD.frUnseen",
    "TFCD.frCombine",
    "TFCD.frUnion",
    "TFCD.frArrangement",
}
SAVED = ROOT / "research/evidence/finite-risk-formal.json"


def examples():
    checks = []
    for k in range(21):
        for i in range(k + 1):
            high = min(k, i + 1)
            checks.append(f"example : TFCD.frSeen {i} {k - i} = {high} := by decide +kernel")
    for m in range(1, 9):
        total, _, value, *_, first, _, _ = certificate(40, m)
        require(total == comb(40, 20), "mass")
        checks.append(
            f"example : 20*{m}*{value} ≤ {total} ∧ {total} < 20*{m}*{first} := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/FINITE_RISK_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/FiniteRisk.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.finite-risk-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/finite_risk_scores.py"),
        scope="Coupled conditional peak, one-label bounds, finite union arithmetic and ordering example. Counting, random permutation assumption and candidate scoring are external.",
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
    print("Verified", len(NAMES), "finite-risk theorems,", result["examples"], "finite examples.")
