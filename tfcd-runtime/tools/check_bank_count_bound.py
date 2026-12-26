"""Check ring saturation, paired differences, count-width interaction and exact interval tests."""

import argparse
import json
from pathlib import Path

from bank_count_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.bcMarginal",
    "TFCD.bcPath",
    "TFCD.bcAxes",
    "TFCD.bcBoth",
    "TFCD.bcCannotRank",
    "TFCD.bcFresh",
    "TFCD.bcTradeoff",
    "TFCD.bcExtra",
    "TFCD.bcFilled",
    "TFCD.bcClipped",
    "TFCD.bcUpdate",
    "TFCD.bcEarly",
    "TFCD.bcLeave",
    "TFCD.bcSign",
    "TFCD.bcZero",
}
SAVED = ROOT / "research/evidence/bank-count-formal.json"


def examples():
    checks = []
    for a in range(-3, 5):
        for b in range(-4, 6):
            for n in (1, 2, 4, 7):
                total = n * a + (8 - n) * b
                v = n * (8 - n) * (a - b) ** 2
                passed = total > 0 and 7 * (1000 * total) ** 2 > 2365**2 * v
                checks.append(
                    f"example : TFCD.bcPass ({total}) {v} = {str(passed).lower()} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/BANK_COUNT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/BankCount.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.bank-count-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/bank_count_scores.py"),
        builder=sha(ROOT / "tools/bank_count_build.py"),
        scope="Arithmetic of matched correctness, fixed storage, sealed write indices and a positive lower endpoint. Sampling and the ring telemetry require separate replay.",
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
    print("Verified", len(NAMES), "bank-count theorems,", result["examples"], "finite examples.")
