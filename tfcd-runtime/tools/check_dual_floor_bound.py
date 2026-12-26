"""Check the individual floor invariant, the exhausted state and the price of an extra loss."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from dual_floor_scores import PLAN, permits

from tfcd.artifacts import write

NAMES = {
    "TFCD.dfFloors",
    "TFCD.dfFollow",
    "TFCD.dfEither",
    "TFCD.dfPost",
    "TFCD.dfFirst",
    "TFCD.dfDisabled",
    "TFCD.dfPair",
    "TFCD.dfObligation",
    "TFCD.dfExhaust",
    "TFCD.dfTrap",
    "TFCD.dfRelax",
    "TFCD.dfSharp",
    "TFCD.dfUnknown",
}
SAVED = ROOT / "research/evidence/dual-floor-formal.json"


def examples():
    checks = []
    for e in range(-1, 6):
        for d in range(-1, 3):
            for b in range(1 + int(e >= 0)):
                for cap in range(10):
                    ok = permits("S", e, d, bool(b), cap, True)
                    prefix = "" if ok else "¬ "
                    checks.append(
                        f"example : {prefix}TFCD.dfTry ({e}) ({d}) {b} {cap} := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/DUAL_FLOOR_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DualFloor.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.dual-floor-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/dual_floor_scores.py"),
        scope="Binary, complementary and settled by the next decision. Disagreements require a certified cap. No assumption on realized benefit.",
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
    print("Verified", len(NAMES), "dual-floor theorems,", result["examples"], "finite examples.")
