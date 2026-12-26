"""Certify the issued-label identity and the one-loss floor for arbitrary finite histories."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from disagreement_route_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.drFeedback",
    "TFCD.drUnique",
    "TFCD.drCommon",
    "TFCD.drStep",
    "TFCD.drFloor",
    "TFCD.drStuck",
    "TFCD.drLocal",
    "TFCD.drSpend",
    "TFCD.drNoFreeAttempt",
    "TFCD.drOptimism",
    "TFCD.drShift",
    "TFCD.drCompare",
}
SAVED = ROOT / "research/evidence/disagreement-route-formal.json"


def examples():
    from itertools import product

    from disagreement_route_scores import run

    checks = []
    for n in range(7):
        for votes in product((-1, 1), repeat=n):
            for name in ("two", "last", "start_a", "blind", "all_cap", "mixture"):
                marks, state = run(votes, name)
                items = ", ".join(
                    "(" + str(bool(x & 1)).lower() + ", " + str(v > 0).lower() + ")"
                    for x, v in zip(marks, votes, strict=True)
                )
                checks.append(f"example : TFCD.drBook 0 [{items}] = ({state[0]}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/DISAGREEMENT_ROUTE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DisagreementRoute.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.disagreement-route-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/disagreement_route_scores.py"),
        scope="The protected rule has an absorbing lower bound even when intent keeps changing. These statements require truthful binary outcomes. They do not guarantee a positive aggregate.",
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
    print("Verified", len(NAMES), "disagreement-route theorems,", result["examples"], "finite examples.")
