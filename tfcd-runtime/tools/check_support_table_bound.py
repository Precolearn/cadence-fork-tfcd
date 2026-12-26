"""Prove the signed two-win walk, bit dispatch, selected masks and the one-loss invariant."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from support_table_select import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.mtStop",
    "TFCD.mtSafe",
    "TFCD.mtSkip",
    "TFCD.mtFirst",
    "TFCD.mtLater",
    "TFCD.mtBoth",
    "TFCD.mtOne",
    "TFCD.mtStay",
    "TFCD.mtStartK",
    "TFCD.mtStartA",
    "TFCD.mtTakeA",
    "TFCD.mtTakeK",
    "TFCD.mtLoss",
}
SAVED = ROOT / "research/evidence/support-table-formal.json"


def examples():
    checks = []
    for k in (0, 134, 136, 143, 175, 204, 207, 255):
        for t in range(4):
            for b in (-1, 0, 1, 620):
                for v in (-1, 1):
                    for w in (False, True):
                        nibble = k // 16 if b == 0 else k % 16
                        result = b + v if b >= 0 and w and nibble & (1 << t) else b
                        checks.append(
                            f"example : TFCD.mtAdvance {k} {t} ({b}) ({v}) {str(w).lower()} = ({result}) := by decide +kernel"
                        )
    for s in (-1, 0, 1):
        for d in (-1, 0, 1):
            checks.append(
                f"example : TFCD.mtWalk ({s}) ({d}) = ({max(-1, min(1, s + d))}) := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/SUPPORT_TABLE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SupportTable.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.support-table-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/support_table_scores.py"),
        scope="One-step invariants for all masks, equivalence to the reflected comparison, mask 134 behavior. Rankings and observed HAR scores require the independent replays.",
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
    print("Verified", len(NAMES), "support-table theorems,", result["examples"], "finite examples.")
