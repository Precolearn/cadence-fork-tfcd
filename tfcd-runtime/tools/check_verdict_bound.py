"""Kernel-check the local review rule, the monotone error event and exact ballot counts."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from verdict_risk_eval import RATES, D, risks

from tfcd.artifacts import write

LOCK = "a0aa8746b4bcfddddd861beb5b46a0974348809c9d4c77cb2605082a78d65686"
PROOFS = (
    "cleanVerdict",
    "missedFirst",
    "noLaterSingle",
    "twiceEnough",
    "commonSource",
    "monotoneErrors",
    "weightedVerdict",
)


def examples():
    cases = []
    for good, recent, x, y, z in product((False, True), repeat=5):
        bits = (good, recent, x, y, z)
        first, second, third = (good != wrong for wrong in (x, y, z))
        outcome = first
        if (recent or not first) and second != first:
            outcome = third
        args = " ".join(str(b).lower() for b in bits)
        cases.append(
            f"example : TFCD.wrongVerdict {args} = {str(outcome != good).lower()} := by decide +kernel"
        )
    for good, recent in product((False, True), repeat=2):
        args = f"{str(good).lower()} {str(recent).lower()}"
        for p in (*RATES, D // 2, D):
            number = risks(p)[2 if recent else int(not good)]
            cases.append(f"example : TFCD.errorMass {args} {p} {D - p} = {number} := by decide +kernel")
    return cases


def verify():
    require(sha(ROOT / "research/VERDICT_RISK_PROTOCOL.md") == LOCK, "protocol")
    checks = examples()
    require(len(checks) == 80, "review cases")
    proof = check_lean(ROOT / "formal/VerdictRisk.lean", checks, len(PROOFS))
    require(set(proof["axioms"]) == {"TFCD." + n for n in PROOFS}, "review theorems")
    return dict(
        **proof,
        protocol=LOCK,
        checker=sha(Path(__file__)),
        schema="tfcd.verdict-risk-formal.v1",
        boolean_cases=32,
        weighted_cases=48,
        scope="One instantaneous review. Unused votes are latent. The probability model, native dynamics and long-run bounds are checked separately.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output is not None:
        require(not args.output.exists(), "existing output")
        write(args.output, result)
    else:
        old = json.loads((ROOT / "research/evidence/verdict-risk-formal.json").read_bytes())
        require({**result, "lean": old["lean"]} == old, "proof mismatch")
    print("Verified seven local settlement theorems and 80 ballot examples.")
