"""Check the exact first breach for descending nonnegative integer losses."""

import argparse
import json
from itertools import combinations, combinations_with_replacement
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from path_failure_scores import PLAN, threshold

from tfcd.artifacts import write

SAVED = ROOT / "research/evidence/path-failure-formal.json"
NAMES = {
    "TFCD." + s for s in ("oneMore", "sortedWorst", "spendPrefix", "prefixIncreasing", "firstBreach")
}


def examples():
    terms = []
    cases = 0
    for length in range(6):
        for v in combinations_with_replacement(range(4), length):
            ordered = list(reversed(v))
            for n in range(length + 1):
                worst = max(sum(row) for row in combinations(v, n))
                terms.append(
                    f"example : TFCD.damage {ordered} (List.replicate {n} true) = {worst} := by decide +kernel"
                )
            for bound in range(sum(v) + 1):
                previous = 0
                want = None
                for n in range(1, length + 1):
                    worst = max(sum(row) for row in combinations(v, n))
                    if worst > bound:
                        want = [n, str(bound - previous), str(bound - worst)]
                        break
                    previous = worst
                require(threshold(bound, v, 0) == want, "exhaustive threshold")
                cases += 1
    return terms, cases


def verify():
    require(sha(ROOT / "research/PATH_FAILURE_PROTOCOL.md") == PLAN, "protocol")
    tests, cases = examples()
    out = check_lean(ROOT / "formal/PathFailure.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.path-failure-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        thresholds=cases,
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/path_failure_scores.py"),
        scope="One additive integer constraint at a time. Sorted nonnegative per-trajectory losses, independently attainable and at most one altered response per trajectory. Replay and rational scaling checked separately.",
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
    print(
        "Verified five fault threshold theorems,",
        result["examples"],
        "finite cases and",
        result["thresholds"],
        "breach tests.",
    )
