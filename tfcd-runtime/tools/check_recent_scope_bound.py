"""Check retention boundaries, direction rules and a stale-vote example."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from recent_scope_scores import PLAN, direction

from tfcd.artifacts import write

NAMES = {
    "TFCD.rsSign",
    "TFCD.rsSymmetric",
    "TFCD.rsWeak",
    "TFCD.rsLocal",
    "TFCD.rsAge",
    "TFCD.rsClear",
    "TFCD.rsPrefix",
    "TFCD.rsIgnore",
    "TFCD.rsCounterexample",
    "TFCD.rsClock",
}
SAVED = ROOT / "research/evidence/recent-scope-formal.json"


def examples():
    checks = []
    for p in range(-9, 10):
        for g in range(-12, 13):
            x = direction(p, g)
            checks.append(f"example : TFCD.rsWindow ({p}) ({g}) = ({x}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/RECENT_SCOPE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/RecentScope.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.recent-scope-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/recent_scope_scores.py"),
        scope="Bounds for the two lookbacks and the decision when a prefix is dropped. The statistical benefit of dropping it is tested on data.",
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
    print("Verified", len(NAMES), "recent-scope theorems,", result["examples"], "finite examples.")
