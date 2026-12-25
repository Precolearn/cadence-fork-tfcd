"""Check sharp bounds on a binary gain by class counts."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from label_count_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lcBounds",
    "TFCD.lcAttain",
    "TFCD.lcBest",
    "TFCD.lcExtreme",
    "TFCD.lcError",
    "TFCD.lcReach",
    "TFCD.lcRefine",
    "TFCD.lcPair",
    "TFCD.lcMargin",
    "TFCD.lcExample",
}
SAVED = ROOT / "research/evidence/label-count-formal.json"


def examples():
    checks = []
    for p in range(21):
        for q in range(21 - p):
            e = 20 - p - q
            for r in (0, 13, 20):
                worst = min(
                    q - p + 2 * (x - y) for x in range(p + 1) for y in range(q + 1) if 0 <= r - x - y <= e
                )
                checks.append(f"example : TFCD.lcWorst {p} {q} {e} {r} = ({worst}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LABEL_COUNT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LabelCount.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.label-count-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/label_count_scores.py"),
        scope="Extrema, refinement and one error per group. Global error assignment and HAR trajectories are separately checked.",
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
    print("Verified", len(NAMES), "label-count theorems,", result["examples"], "finite examples.")
