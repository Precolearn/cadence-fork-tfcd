"""Check error budgets, timing, power and the controlled two-vote law."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from reported_pass_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rpTop",
    "TFCD.rpBottom",
    "TFCD.rpBetween",
    "TFCD.rpBound",
    "TFCD.rpOne",
    "TFCD.rpMixture",
    "TFCD.rpSkip",
    "TFCD.rpFullCondition",
    "TFCD.rpTwins",
    "TFCD.rpArrival",
    "TFCD.rpReceipt",
    "TFCD.rpCoverage",
    "TFCD.rpImpossible",
    "TFCD.rpFresh",
}
SAVED = ROOT / "research/evidence/reported-pass-formal.json"


def examples():
    checks = []
    for p in (1, 5):
        for r in range(11):
            q = (10 - r) * p * p + 100 * r * p
            checks.append(f"example : TFCD.rpJoint {p} {r} = {q} := by decide +kernel")
            for actual in (0, q // 2, q):
                checks.append(
                    f"example : {actual} * (1 + 100000/{q}) + (100000-{actual}) ≤ 200000 := by decide +kernel"
                )
    for n in (16, 18, 30, 32, 72, 120):
        for k in (1, 2, 4, 8, 16):
            for d in (-1, 0, 1):
                x = (99 * n + k) * (2**k) + d
                yes = "¬ " if d < 0 else ""
                checks.append(f"example : {yes}TFCD.rpSignal {n} {k} {x} {2**k} := by decide +kernel")
    for offset in range(48):
        for cost in (8, 16, 32, 42):
            sign = "≤" if offset + 6 <= cost else ">"
            checks.append(f"example : {offset}+5+1 {sign} {cost} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/REPORTED_PASS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ReportedPass.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.reported-pass-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/reported_pass_scores.py"),
        scope="Integer betting factors, mixture thresholds, audit timing and observability. No assertion about an unknown field error rate.",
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
    print("Verified", len(NAMES), "reported-pass theorems,", result["examples"], "finite examples.")
