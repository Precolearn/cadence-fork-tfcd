"""Verify finite donor quotas and the contrast with a matched reference."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from label_orbit_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.orbitCount",
    "TFCD.orbitRadius",
    "TFCD.orbitAll",
    "TFCD.orbitMass",
    "TFCD.orbitZero",
    "TFCD.orbitSum",
    "TFCD.orbitAnchor",
    "TFCD.orbitPair",
    "TFCD.orbitNoLift",
    "TFCD.orbitThree",
    "TFCD.orbitWin",
    "TFCD.orbitFloor",
}
SAVED = ROOT / "research/evidence/label-orbit-formal.json"


def examples():
    checks = []
    for gain in range(-9, 10):
        for remainder in (-5832, -3, -1, 0, 1, 3, 5832):
            ref = 5832 * gain + remainder
            checks.append(
                f"example : TFCD.orbitContrast ({gain}) ({ref}) = ({-remainder}) := by decide +kernel"
            )
    for a in range(7):
        for b in range(4):
            count = 3**a * 2**b
            for k in range(a + b + 1):
                checks.append(f"example : 3^{a} * 2^{b}={count} ∧ 2*{k}≤2*{a}+2*{b} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LABEL_ORBIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LabelOrbit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.label-orbit-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/label_orbit_scores.py"),
        scope="Multiplicity of owner-preserving assignments, contrast signs, aggregation and two distinct reference points. These do not imply exchangeability or identify a new population.",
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
    print("Verified", len(NAMES), "label-orbit theorems,", result["examples"], "finite examples.")
