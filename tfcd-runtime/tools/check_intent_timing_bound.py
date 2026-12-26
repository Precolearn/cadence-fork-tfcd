"""Verify first-passage accounting, including order and losses avoided by stopping."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from intent_timing_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.itBlocked",
    "TFCD.itLoss",
    "TFCD.itFloor",
    "TFCD.itSurvive",
    "TFCD.itPartition",
    "TFCD.itOrder",
    "TFCD.itAfterStop",
    "TFCD.itFirstLength",
    "TFCD.itResidual",
    "TFCD.itUnconditional",
}
SAVED = ROOT / "research/evidence/intent-timing-formal.json"


def examples():
    from itertools import product

    checks = []
    for k in range(9):
        for path in product((-1, 1), repeat=k):
            paid = 0
            for v in path:
                if paid >= 0:
                    paid += v
            seq = ", ".join(map(str, path))
            checks.append(
                f"example : TFCD.itPaid 0 [{seq}] = ({paid}) ∧ TFCD.itFree [{seq}] = ({sum(path)}) := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/INTENT_TIMING_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/IntentTiming.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.intent-timing-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/intent_timing_scores.py"),
        scope="A stopped walk either hits minus one or has the unconstrained final value. Checks do not assert exchangeability or a sampling distribution.",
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
    print("Verified", len(NAMES), "intent-timing theorems,", result["examples"], "finite examples.")
