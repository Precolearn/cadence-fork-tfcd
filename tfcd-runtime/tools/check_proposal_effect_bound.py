"""Check the split score and counterexamples to evaluating a stateful rule on a logged proposal."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from proposal_effect_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.peIdentity",
    "TFCD.peReconstruct",
    "TFCD.peDifference",
    "TFCD.peThreshold",
    "TFCD.peStatic",
    "TFCD.peHistories",
    "TFCD.peTwo",
    "TFCD.peHigh",
    "TFCD.peSkip",
    "TFCD.peFirst",
    "TFCD.peHistoryBound",
}
SAVED = ROOT / "research/evidence/proposal-effect-formal.json"


def examples():
    checks = []
    for n in range(25):
        for w in range(n + 1):
            value = 2 * w - n
            checks.append(f"example : TFCD.peWeight {w} {n - w} = ({value}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PROPOSAL_EFFECT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ProposalEffect.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.proposal-effect-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/proposal_effect_scores.py"),
        scope="Binary differences, agreement, and a synthetic history-dependent decision. No assumption that the empirical policy attains an adaptive optimum.",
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
    print("Verified", len(NAMES), "proposal-effect theorems,", result["examples"], "finite examples.")
