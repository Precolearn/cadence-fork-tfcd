"""Prove the exact debit for corrupted ordinary reports and the next-action criterion."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from false_return_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ftLow",
    "TFCD.ftSharp",
    "TFCD.ftNext",
    "TFCD.ftLoss",
    "TFCD.ftFirst",
    "TFCD.ftLater",
    "TFCD.ftRestore",
    "TFCD.ftSpent",
    "TFCD.ftStuck",
    "TFCD.ftStart",
    "TFCD.ftFirstRisk",
    "TFCD.ftLineRisk",
    "TFCD.ftSix",
    "TFCD.ftSeven",
}
SAVED = ROOT / "research/evidence/false-return-formal.json"


def examples():
    checks = []
    for credit in range(3):
        for wins in range(6):
            for losses in range(4):
                for wait in range(6):
                    for faults in range(3):
                        worst = min(
                            credit + wins - losses - wait - 2 * a + 2 * z + 2 * t
                            for a in range(wins + 1)
                            for z in range(losses + 1)
                            if a + z <= faults
                            for t in range(wait + 1)
                        )
                        checks.append(
                            f"example : TFCD.ftFunds 0 {credit} {wins} {losses} {wait} {faults} = ({worst}) := by decide +kernel"
                        )
    return checks


def verify():
    require(sha(ROOT / "research/FALSE_RETURN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/FalseReturn.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.false-return-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/false_return_scores.py"),
        scope="Arbitrary truths consistent with returned bits. Arithmetic excludes proposal identification, source reliability and physical timing.",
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
    print("Verified", len(NAMES), "false-return theorems,", result["examples"], "finite examples.")
