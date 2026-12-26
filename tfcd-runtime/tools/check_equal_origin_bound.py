"""Check paired eligibility, shared baselines and permutation limits."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from equal_origin_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.eoBoth",
    "TFCD.eoNeither",
    "TFCD.eoSeparate",
    "TFCD.eoBaseline",
    "TFCD.eoTrap",
    "TFCD.eoPerson",
    "TFCD.eoUnbounded",
    "TFCD.eoSwaps",
    "TFCD.eoLimit",
    "TFCD.eoPure",
    "TFCD.eoRepeat",
    "TFCD.eoHalfPenalty",
}
SAVED = ROOT / "research/evidence/equal-origin-formal.json"


def examples():
    checks = []
    for n in range(1, 25):
        for ones in range(n + 1):
            count = min(ones, n - ones)
            checks.append(f"example : TFCD.eoChanges {count} {count} = {2 * count} := by decide +kernel")
    for p in range(-3, 4):
        for r in range(-3, 4):
            for a in ("true", "false"):
                for b in ("true", "false"):
                    d = p * int(a == "true") - r * int(b == "true")
                    checks.append(
                        f"example : TFCD.eoPair {a} {b} ({p}) ({r}) = ({d}) := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/EQUAL_ORIGIN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/EqualOrigin.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.equal-origin-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/equal_origin_scores.py"),
        scope="Effects of arm eligibility, matched excess scores, and the maximal number of relabelled rows at a fixed binary composition. No claim of independence across reused people.",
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
    print("Verified", len(NAMES), "equal-origin theorems,", result["examples"], "finite examples.")
