"""Check the exact binary-outcome assumptions required to transfer a receipt to a different action."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_issued_outcome import possible
from check_validity import require, sha
from issued_outcome_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ioActual",
    "TFCD.ioDistinct",
    "TFCD.ioExist",
    "TFCD.ioConsistent",
    "TFCD.ioUnknown",
    "TFCD.ioIff",
    "TFCD.ioCopied",
    "TFCD.ioBoth",
    "TFCD.ioConflict",
    "TFCD.ioMatch",
    "TFCD.ioArrival",
}
SAVED = ROOT / "research/evidence/issued-outcome-formal.json"


def examples():
    checks = []

    def bit(v):
        return "true" if v else "false"

    for rule in ("matched", "atmost", "atleast", "unique"):
        lower = rule in ("atleast", "unique")
        upper = rule in ("atmost", "unique")
        for sent in (0, 1):
            for replay in (0, 1):
                for receipt in (0, 1):
                    result = possible(rule, sent, receipt, replay)
                    flags = f"{bit(lower)} {bit(upper)} {bit(sent == replay)} {bit(receipt)}"
                    checks.append(
                        f"example : TFCD.ioUse {flags} = {bit(result != -1)} := by decide +kernel"
                    )
                    if result != -1:
                        checks.append(
                            f"example : TFCD.ioReward {bit(sent == replay)} {bit(receipt)} {bit(not receipt)} = {bit(result)} := by decide +kernel"
                        )
    for tick in range(680):
        claim = f"({tick}:Int)+4 < 680"
        checks.append(f"example : {' ' if tick < 676 else '¬ '}{claim} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/ISSUED_OUTCOME_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/IssuedOutcome.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.issued-outcome-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/issued_outcome_scores.py"),
        driver=sha(ROOT / "tools/issued_outcome.c"),
        validator=sha(ROOT / "tools/check_issued_outcome.py"),
        scope="Logical action-outcome transfer, ambiguity and delay. Independent readout replay tests timing, deadlines and retention separately.",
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
    print("Verified", len(NAMES), "issued-outcome theorems,", result["examples"], "finite examples.")
