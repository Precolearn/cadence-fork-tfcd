"""Verify interval signs of the eight post-training interventions."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from switch_outage_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.outageMin",
    "TFCD.outageMax",
    "TFCD.outageSafe",
    "TFCD.outageLow",
    "TFCD.outageStill",
    "TFCD.outageExchange",
    "TFCD.outageVoter",
    "TFCD.outageStrict",
    "TFCD.outageNoWrap",
    "TFCD.outageAddress",
    "TFCD.outageMove",
    "TFCD.outageAll",
}
SAVED = ROOT / "research/evidence/switch-outage-formal.json"


def examples():
    import itertools
    import math
    from fractions import Fraction

    book = json.loads((ROOT / "research/evidence/switch-outage.json").read_bytes())
    cube = book["mechanism"]["cube"]
    require(set(cube) == {format(i, "03b") for i in range(8)}, "cube")
    checks = []
    for key, data in cube.items():
        a, b, c, d, *_ = map(Fraction, data["parts"])
        exact = Fraction(data["margin"])
        parts = [b - a, d - c, exact - (b - a) - (d - c)]
        for r, u, v in itertools.product(*[(math.floor(x * 1000), math.ceil(x * 1000)) for x in parts]):
            if key.startswith("0"):
                expr = f"({r}) ≥ (852 : Int) ∧ ({u}) ≥ (943 : Int) ∧ ({v}) ≥ (-1 : Int) ∧ TFCD.outageDiff ({r}) ({u}) ({v}) ≥ 1794"
            else:
                expr = f"({r}) ≤ (-1018 : Int) ∧ ({u}) ≤ (955 : Int) ∧ ({v}) ≤ (0 : Int) ∧ TFCD.outageDiff ({r}) ({u}) ({v}) ≤ -63"
            checks.append(f"example : {expr} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SWITCH_OUTAGE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SwitchOutage.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.switch-outage-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/switch_outage_scores.py"),
        scope="Integer outward rounding of the measured endpoints at one frozen query, plus local replacement and strict ordering. Does not model the floating-point actor or establish causality outside this cube.",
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
    print("Verified", len(NAMES), "switch-outage theorems,", result["examples"], "finite examples.")
