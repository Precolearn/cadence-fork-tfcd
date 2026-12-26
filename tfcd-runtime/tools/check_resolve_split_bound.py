"""Prove the ballot reduction, the deadline, the five-write bound and actual price inequality."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from resolve_split_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rsUnanimous",
    "TFCD.rsPrior",
    "TFCD.rsCorrection",
    "TFCD.rsLater",
    "TFCD.rsTwo",
    "TFCD.rsThreeLies",
    "TFCD.rsExact",
    "TFCD.rsUnpaid",
    "TFCD.rsExcess",
    "TFCD.rsUseful",
    "TFCD.rsPending",
    "TFCD.rsCohort",
    "TFCD.rsBurst",
}
SAVED = ROOT / "research/evidence/resolve-split-formal.json"


def examples():
    checks = []
    for base in (218, 232, 235, 238):
        for asked in range(base - 2, base + 8):
            for tail in range(5):
                for retry in (0, 1):
                    cost = 3 * asked - 3 * tail + 2 * retry
                    checks.append(
                        f"example : TFCD.rsCost {asked} {tail} {retry} = {cost} := by decide +kernel"
                    )
    for n in (3, 5):
        for bad in range(n + 1):
            op = "¬ " if bad >= n - bad else ""
            checks.append(f"example : {op}TFCD.rsWinning {n} {bad} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/RESOLVE_SPLIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ResolveSplit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.resolve-split-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/resolve_split_scores.py"),
        scope="Arbitrary positions for at most two reversed binary ballots. All later triple majorities are correct after any split. Timing and cost lemmas do not certify recovery or field sources.",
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
    print("Verified", len(NAMES), "resolve-split theorems,", result["examples"], "finite examples.")
