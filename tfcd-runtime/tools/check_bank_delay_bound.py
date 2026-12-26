"""Check paired-site counts, ring offsets, decision bands and the joint criterion."""

import argparse
import json
from pathlib import Path

from bank_delay_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.bdLocator",
    "TFCD.bdLow",
    "TFCD.bdStrict",
    "TFCD.bdLimit",
    "TFCD.bdEarly",
    "TFCD.bdKeep",
    "TFCD.bdFail",
    "TFCD.bdExact",
    "TFCD.bdEach",
    "TFCD.bdMask",
    "TFCD.bdPaired",
    "TFCD.bdUnion",
    "TFCD.bdWindow",
}
SAVED = ROOT / "research/evidence/bank-delay-formal.json"


def examples():
    checks = []
    for low in (True, False):
        for fast in (990, 1009, 1010, 1011, 1099, 1100, 1101):
            for slow in (29, 30, 31):
                for score in (199, 200, 201, 999, 1000, 1001):
                    cutoff = 200 if low or slow < 30 else 1000
                    band = (
                        0
                        if score <= cutoff
                        else (1 if slow < 30 else 2 + int(fast >= 1010) + int(fast >= 1100))
                    )
                    checks.append(
                        f"example : TFCD.bdBand {str(low).lower()} {fast} {slow} {score} = {band} := by decide +kernel"
                    )
    for old in (15, 16):
        for fresh in (127, 128):
            for count in (318, 319, 320):
                for loss in (0, 1, 10):
                    ok = str((old, fresh, count, loss) == (16, 128, 320, 0)).lower()
                    checks.append(
                        f"example : TFCD.bdJoint {old} {fresh} {count} {loss} = {ok} := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/BANK_DELAY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/BankDelay.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.bank-delay-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/bank_delay_scores.py"),
        evaluator=sha(ROOT / "tools/bank_delay_eval.py"),
        scope="Exact count bounds and integer thousandth-scale threshold examples. Floating-point execution and sample membership are checked by sealed replay.",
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
    print("Verified", len(NAMES), "bank-delay theorems,", result["examples"], "finite examples.")
