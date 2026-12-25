"""Verify the context oracle under refinement and a calibration counterexample."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from frozen_context_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.fcUpper",
    "TFCD.fcAttain",
    "TFCD.fcSplit",
    "TFCD.fcLocal",
    "TFCD.fcCover",
    "TFCD.fcNotEnough",
    "TFCD.fcNoOrder",
    "TFCD.fcCosts",
}
SAVED = ROOT / "research/evidence/frozen-context-formal.json"


def examples():
    checks = []
    for n in (1, 2, 3, 4):
        for scores in product(range(4), repeat=n):
            checks.append(f"example : TFCD.fcBest {list(scores)} = {max(scores)} := by decide +kernel")
    for w, b in product(range(21), repeat=2):
        value = 7 if w > b + 2 else 19
        checks.append(f"example : TFCD.fcObserved {w} {b} 7 19 = {value} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/FROZEN_CONTEXT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/FrozenContext.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.frozen-context-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/frozen_context_scores.py"),
        scope="Exact finite choice ceiling, refinement, adding local, two-report-unit correction and opposite futures. Excludes extraction, model, statistics and future performance.",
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
    print("Verified", len(NAMES), "frozen-context theorems,", result["examples"], "finite examples.")
