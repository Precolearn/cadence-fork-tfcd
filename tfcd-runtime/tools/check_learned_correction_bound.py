"""Check independent reservation on two ledgers and the binary-receipt restriction."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from learned_correction_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lcIssue",
    "TFCD.lcPost",
    "TFCD.lcTruth",
    "TFCD.lcReserve",
    "TFCD.lcFloor",
    "TFCD.lcBoth",
    "TFCD.lcRollback",
    "TFCD.lcLate",
    "TFCD.lcReceipt",
    "TFCD.lcTwo",
    "TFCD.lcSplit",
    "TFCD.lcCount",
    "TFCD.lcFirst",
    "TFCD.lcMispair",
    "TFCD.lcOverconfident",
}
SAVED = ROOT / "research/evidence/learned-correction-formal.json"


def examples():
    checks = []
    for s in range(33):
        for w in range(s + 1):
            checks.append(f"example : TFCD.lcLow {w} {s} = ({2 * w - s}) := by decide +kernel")
    for i in range(64, 72):
        for t in range(i, i + 8):
            truth = str(i + 5 <= t).lower()
            checks.append(f"example : decide ({i}+4 < {t}) = {truth} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LEARNED_CORRECTION_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LearnedCorrection.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.learned-correction-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/learned_correction_scores.py"),
        scope="Reserve, delayed receipts, correctable binary events and accounting. No prediction guarantee.",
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
    print("Verified", len(NAMES), "learned-correction theorems,", result["examples"], "finite examples.")
