"""Check the relative cost equations and the two-mask Python implementation."""

import argparse
import itertools
import json
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.successor import advance
from tfcd.trace import ensure

PROOFS = (
    "bestPredecessor",
    "normalizedRenewal",
    "bestLevel",
    "nextLevel",
    "omittedLevel",
    "isolatedFault",
    "repeatSubstitution",
    "repeatFlip",
)


def reference(width):
    # Reference minimizes over every predecessor, without using the fast bitset recurrence.
    size = (1 << width) - 1
    n = 0
    for costs in itertools.product(range(3), repeat=width):
        if min(costs):
            continue
        before = [sum(1 << j for j, c in enumerate(costs) if c == k) for k in (0, 1)]
        starts = [min(score + 2 * (k != i) for k, score in enumerate(costs)) for i in range(width)]
        for seen, right in itertools.product(range(1, size + 1), range(size + 1)):
            levels = [
                start + int(not right & (1 << k)) if seen & (1 << k) else 8
                for k, start in enumerate(starts)
            ]
            low = min(levels)
            expected = tuple(sum(1 << j for j, c in enumerate(levels) if c == low + k) for k in (0, 1))
            ensure(advance(*before, seen, right, universe=size) == expected, "inconsistent update")
            n += 1
    return n


def verify():
    checks = []
    for low in (0, 1, 2, 3, 19, 99):
        values = list(range(max(0, low - 2), low + 7))
        expected = [min(2, max(0, x - low)) for x in values]
        checks.append(
            f"example : {values}.map (fun x : Nat => TFCD.capTwo x {low}) = {expected} := by decide +kernel"
        )
    lean = check_lean(ROOT / "formal/Successor.lean", checks, len(PROOFS))
    ensure(set(lean["axioms"]) == {"TFCD." + p for p in PROOFS}, "missing proof")
    cases = [reference(width) for width in range(1, 5)]
    return dict(
        **lean,
        schema="tfcd.successor.proof.v1",
        cases=cases,
        files={p: digest(ROOT / p) for p in ("src/tfcd/successor.py", "tools/check_successor.py")},
        scope="Cost identities for admissible explanations, a single isolated reward fault at a sufficient lead, and conditional repeat transformations. Exhaustive finite tests through four explanations. No proof of sensor reliability or future predictions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    doc = verify()
    if args.output:
        ensure(not args.output.exists(), "use a new output")
        write(args.output, doc)
    else:
        expected = json.loads((ROOT / "research/evidence/successor-formal.json").read_bytes())
        ensure(
            set(expected) == set(doc) and all(k == "lean" or expected[k] == v for k, v in doc.items()),
            "updated successor proof",
        )
    print("Lean successor OK", len(doc["axioms"]), doc["cases"])
