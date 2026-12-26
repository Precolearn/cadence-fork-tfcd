"""Check the signed gain decomposition and the cost of stopping."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from reference_size_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rzPartition",
    "TFCD.rzHelps",
    "TFCD.rzChange",
    "TFCD.rzFirst",
    "TFCD.rzLocked",
    "TFCD.rzZero",
    "TFCD.rzNoSupport",
    "TFCD.rzSample",
    "TFCD.rzSameStart",
}
SAVED = ROOT / "research/evidence/reference-size-formal.json"


def examples():
    checks = []
    for wins in range(6):
        for losses in range(6):
            for m in range(wins + 1):
                for a in range(losses + 1):
                    expected = (wins - m) - (losses - a)
                    checks.append(
                        f"example : TFCD.rzValue {wins} {losses} {m} {a} = ({expected}) := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/REFERENCE_SIZE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ReferenceSize.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.reference-size-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/reference_size_scores.py"),
        scope="Exact counting identities for the stopped comparisons. The fit, people, causal replay and the effect of substituting the reference are empirical checks.",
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
    print("Verified", len(NAMES), "reference-size theorems,", result["examples"], "finite examples.")
