"""Check single-error separation and the effect of relabeling one endpoint of a matching."""

import argparse
import json
from itertools import product
from math import comb
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from pair_support_scores import PLAN, threshold

from tfcd.artifacts import write

NAMES = {
    "TFCD." + label
    for label in (
        "wordSelf",
        "wordTriangle",
        "commonWord",
        "wordSeparation",
        "wordNoDetector",
        "wordExclusion",
        "pairChangeBound",
        "pairLowerBound",
    )
}
SAVED = ROOT / "research/evidence/pair-support-formal.json"


def word(x):
    return "[" + ", ".join("true" if v else "false" for v in x) + "]"


def examples():
    tasks = []
    for n in range(5):
        words = list(product((0, 1), repeat=n))
        for x, y in product(words, repeat=2):
            d = sum(i != j for i, j in zip(x, y, strict=True))
            tasks.append(f"example : TFCD.mismatches {word(x)} {word(y)} = {d} := by decide +kernel")
    for n in range(7):
        for x in product((0, 1), repeat=n):
            t = sum(x[j] != x[j + 1] for j in range(0, n - 1, 2))
            tasks.append(f"example : TFCD.crossCount {word(x)} = {t} := by decide +kernel")
    for m in range(43):
        s = threshold(m)
        require(1 <= s <= m + 1, "range")
        a = sum(comb(m, j) for j in range(s, m + 1))
        b = a + comb(m, s - 1)
        tasks.append(f"example : 3200 * {a} ≤ 2 ^ {m} ∧ 2 ^ {m} < 3200 * {b} := by decide +kernel")
    return tasks


def verify():
    require(sha(ROOT / "research/PAIR_SUPPORT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PairSupport.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.pair-support-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/pair_support_scores.py"),
        scope="Equal-length binary words with at most one mistake each. Pair accounting uses distinct endpoints ordered in adjacent positions. Tail arithmetic uses supplied binomial counts. Sampling, the conditional bound and recording order are not proved.",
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
    print("Verified eight separation and matching theorems,", result["examples"], "finite examples.")
