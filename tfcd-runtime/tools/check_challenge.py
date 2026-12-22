"""Check the bounded-error rule update with Lean and actual bit membership."""

import argparse
import itertools
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.challenges import Doubt, pool, signature
from tfcd.comparisons import ALL
from tfcd.trace import ensure


def verify():
    tests = []
    n = 0
    for length in range(10):
        for word in itertools.product((True, False), repeat=length):
            state = Doubt()
            for ok in word:
                state = state.vote(ALL if ok else 0)
            errors = sum(not x for x in word)
            ensure(
                [state.perfect, state.once, state.twice] == [ALL if errors <= k else 0 for k in range(3)],
                "incorrect review state",
            )
            n += 1
            if length <= 5:
                path = "[" + ",".join(str(x).lower() for x in reversed(word)) + "]"
                tests.append(
                    f"example : TFCD.permitted 2 {path} = {str(errors <= 2).lower()} := by decide +kernel"
                )
    proof = check_lean(ROOT / "formal/Challenge.lean", tests, 4)
    ensure(
        set(proof["axioms"])
        == {"TFCD.challenge" + key for key in ("Bound", "Membership", "Consensus", "Abstain")},
        "challenge proof missing",
    )
    return dict(
        **proof,
        schema="tfcd.challenge.lean.v1",
        short_histories=n,
        distinct_pairs=len(pool()),
        pool=signature(),
        assumptions="The correct rule must be inside the hypothesis space with at most the stated number of errors. No claim that real concepts have this form or that Python is formally verified.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2, sort_keys=True), file=f)
    else:
        ensure(
            json.loads((ROOT / "research/evidence/challenge-formal.json").read_bytes()) == result,
            "different review proof",
        )
    print("Lean challenge OK", len(result["axioms"]), result["short_histories"])
