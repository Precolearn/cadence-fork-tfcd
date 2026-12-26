"""Check stale-reference charges, collision identities and the first possible decision."""

import argparse
import json
from pathlib import Path

from change_scope_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.csLower",
    "TFCD.csOpt",
    "TFCD.csHamming",
    "TFCD.csOne",
    "TFCD.csXor",
    "TFCD.csCollision",
    "TFCD.csThree",
    "TFCD.csSix",
    "TFCD.csOrder",
    "TFCD.csDelay",
    "TFCD.csNoEight",
    "TFCD.csBoth",
}
SAVED = ROOT / "research/evidence/change-scope-formal.json"


def examples():
    checks = []
    for size in range(21):
        for bad in range(size + 1):
            good = size - bad
            truth = min(bad, 1 + good)
            checks.append(f"example : TFCD.csCost {bad} {good} = {truth} := by decide +kernel")
    for total in range(9):
        for x in range(9 - total):
            for b in range(total + 1):
                expected = x + total - b
                checks.append(f"example : TFCD.csDiff {x} {b} {total} = {expected} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/CHANGE_SCOPE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ChangeScope.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.change-scope-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/change_scope_scores.py"),
        scope="Single persistent change with two fixed regions, one shared budget for old and new errors, and one visible item per tick. No sensor model or reference accuracy assumption is established here.",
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
    print("Verified", len(NAMES), "change-scope theorems,", result["examples"], "finite examples.")
