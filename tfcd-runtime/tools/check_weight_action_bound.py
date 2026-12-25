"""Verify the exact signed choices on alternating and nonalternating histories."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from weight_action_scores import PLAN, Prior

from tfcd.artifacts import write

NAMES = {
    "TFCD.weightTie",
    "TFCD.weightScale",
    "TFCD.weightFirst",
    "TFCD.weightShrink",
    "TFCD.weightDown",
    "TFCD.weightUp",
    "TFCD.weightAlternate",
    "TFCD.weightReset",
    "TFCD.weightExcess",
    "TFCD.weightAllWrong",
}
SAVED = ROOT / "research/evidence/weight-action-formal.json"


def examples():
    checks = []
    for bits in product((0, 1), repeat=6):
        state = Prior()
        num, den = 0, 1
        for t, truth in enumerate(bits):
            vote = state.propose(t, 1)[0][0]
            require(vote == (num > 0), "sign")
            checks.append(f"example : TFCD.weightPick ({num}) = {str(vote).lower()} := by decide +kernel")
            state.accept(vote, vote == truth)
            n, d = state.scores[0]
            require(n * den == (num + (2 * truth - 1) * den) * d, "raw")
            checks.append(
                f"example : TFCD.weightNext ({num}) {den} {str(bool(truth)).lower()} = ({n}) := by decide +kernel"
            )
            num, den = 9 * n, 10 * d
    return checks


def verify():
    require(sha(ROOT / "research/WEIGHT_ACTION_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/WeightAction.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.weight-action-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/weight_action_scores.py"),
        scope="Sign preservation under positive decay, arbitrary alternating streams and the integer hard choices. The floating-point computation and the Brier bound are checked outside Lean.",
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
    print("Verified ten weight-action theorems,", result["examples"], "finite examples.")
