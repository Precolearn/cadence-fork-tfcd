"""Check deadlines, retained scores and prefix rejection."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from switch_confirm_eval import CONTRACT as PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.confirmLate",
    "TFCD.confirmNever",
    "TFCD.confirmSlip",
    "TFCD.confirmRetain",
    "TFCD.confirmPass",
    "TFCD.confirmCount",
    "TFCD.confirmStart",
    "TFCD.confirmEnds",
    "TFCD.confirmNested",
    "TFCD.confirmOffset",
    "TFCD.confirmFamily",
    "TFCD.confirmFault",
    "TFCD.confirmNegative",
}
SAVED = ROOT / "research/evidence/switch-confirm-formal.json"


def examples():
    checks = []
    for first in (0, 20, 21, 29, 41, 42, 43, 62, 63):
        for drop in (0, 21, 42, 43, 62):
            for normal, score in ((680, 680), (680, 679), (678, 679), (619, 617), (0, 0), (0, 680)):
                valid = first in range(20, 43) and not drop and score >= normal
                checks.append(
                    f"example : TFCD.confirmCell {first} {drop} {normal} {score} = {str(valid).lower()} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/SWITCH_CONFIRM_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SwitchConfirm.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.switch-confirm-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/switch_confirm_eval.py"),
        scope="Window cut offsets, failure of a single cell, persistence of witnesses under extension, and unexamined family counts. No rate estimate follows from early stopping.",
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
    print("Verified", len(NAMES), "switch-confirm theorems,", result["examples"], "finite examples.")
