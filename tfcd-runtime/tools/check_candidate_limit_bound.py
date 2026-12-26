"""Check the worst candidate balance, timing and the two-center covering condition."""

import argparse
import json
from pathlib import Path

from candidate_limit_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.clBenefit",
    "TFCD.clLower",
    "TFCD.clReach",
    "TFCD.clFirst",
    "TFCD.clLocal",
    "TFCD.clWiden",
    "TFCD.clWait",
    "TFCD.clVeto",
    "TFCD.clDebt",
    "TFCD.clPending",
    "TFCD.clRejected",
    "TFCD.clTwo",
    "TFCD.clEither",
    "TFCD.clIncomplete",
}
SAVED = ROOT / "research/evidence/candidate-limit-formal.json"


def examples():
    checks = []
    for p in range(1, 6):
        for w in range(p + 1):
            for b in range(6):
                for g in range(6):
                    floor = min(g + 2 * (w - bad) - p for bad in range(min(w, b) + 1))
                    checks.append(
                        f"example : TFCD.clWorst {g} {p} {w} {b} = ({floor}) := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/CANDIDATE_LIMIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CandidateLimit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.candidate-limit-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/candidate_limit_scores.py"),
        forecasts=sha(ROOT / "tools/frozen_forecasts.py"),
        scope="Worst-case completed margin for a fixed promise, arrival timing and coverage of a binary suffix. Forecasts and actual harms are checked independently.",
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
    print("Verified", len(NAMES), "candidate-limit theorems,", result["examples"], "finite examples.")
