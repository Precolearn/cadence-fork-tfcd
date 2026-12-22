"""Replay a per-hypothesis invariant and all short reply strings."""

import argparse
import itertools
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.comparisons import ALL, N_RULES, Belief
from tfcd.trace import ensure


def verify():
    tests = []
    n = 0
    ensure(N_RULES == 64, "different comparator count")
    for length in range(8):
        for word in itertools.product((True, False), repeat=length):
            state = Belief()
            for ok in word:
                state = state.update(ALL if ok else 0)
            errors = sum(not a for a in word)
            ensure(
                state.possible == (ALL if errors <= 1 else 0)
                and state.exact == (ALL if not errors else 0),
                "incorrect interval",
            )
            n += 1
            if length <= 4:
                path = "[" + ",".join(str(x).lower() for x in reversed(word)) + "]"
                expected = f"({str(not errors).lower()}, {str(errors <= 1).lower()})"
                tests.append(f"example : TFCD.compareState {path} = {expected} := by decide +kernel")
    proof = check_lean(ROOT / "formal/Comparison.lean", tests, 4)
    ensure(
        set(proof["axioms"])
        == {"TFCD.compare" + key for key in ("Count", "Survival", "Agreement", "Priority")},
        "comparison proof missing",
    )
    return dict(
        **proof,
        schema="tfcd.compare.lean.v1",
        short_histories=n,
        assumptions="A target in the hypothesis space and at most one mismatched reply per learned word. Covers per-rule admissibility and consensus, not adequacy of meanings or implementation equivalence.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            print(json.dumps(result, indent=2, sort_keys=True), file=file)
    else:
        ensure(
            json.loads((ROOT / "research/evidence/compare-formal.json").read_bytes()) == result,
            "different compare proof",
        )
    print("Lean comparison OK", len(result["axioms"]), result["short_histories"])
