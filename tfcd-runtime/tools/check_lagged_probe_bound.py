"""Certify the lag split, warm-up separation costs and simultaneous query lower bounds."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from lagged_probe_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lpSplit",
    "TFCD.lpAligned",
    "TFCD.lpEvery",
    "TFCD.lpEarlier",
    "TFCD.lpErrorBudget",
    "TFCD.lpDue",
    "TFCD.lpSame",
    "TFCD.lpApart",
    "TFCD.lpJoint",
    "TFCD.lpCost",
    "TFCD.lpSpacing",
    "TFCD.lpOverlap",
    "TFCD.lpReady",
}
SAVED = ROOT / "research/evidence/lagged-probe-formal.json"


def examples():
    from itertools import product

    checks = []
    for w in product(range(4), repeat=4):
        for bit in (1, 2):
            test = all(
                all((v & (bit if i < j else 3 - bit)) != 0 for i, v in enumerate(w) if i != j)
                for j in range(4)
            )
            expr = "TFCD.lpCross " + " ".join(map(str, (*w, bit)))
            checks.append(f"example : {'' if test else '¬ '}{expr} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LAGGED_PROBE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LaggedProbe.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.lagged-probe-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/lagged_probe_scores.py"),
        scope="Theorems for split distances, deadlines and coverage arithmetic. The timing witnesses and scheduled histories are checked separately.",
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
    print("Verified", len(NAMES), "lagged-probe theorems,", result["examples"], "finite examples.")
