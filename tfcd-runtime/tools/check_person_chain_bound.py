"""Verify carried balances, delayed actions and the reset counterexample."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from person_chain_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.pc8Issue",
    "TFCD.pc8Four",
    "TFCD.pc8Win",
    "TFCD.pc8Loss",
    "TFCD.pc8Finish",
    "TFCD.pc8Seal",
    "TFCD.pc8Absorb",
    "TFCD.pc8Reset",
    "TFCD.pc8Example",
    "TFCD.pc8Majority",
    "TFCD.pc8Strict",
    "TFCD.pc8Mature",
    "TFCD.pc8Whole",
    "TFCD.pc8Aggregate",
    "TFCD.pc8SafeChain",
}
SAVED = ROOT / "research/evidence/person-chain-formal.json"


def examples():
    checks = []
    for before in range(-1, 6):
        for confirmed in range(-1, 9):
            for open_count in range(5):
                value = before + confirmed - open_count
                checks.append(
                    f"example : TFCD.pc8Low ({before}) ({confirmed}) {open_count} = ({value}) := by decide +kernel"
                )
    for n in range(17):
        for w in range(n + 1):
            truth = str(4 * w - 3 * n > 2).lower()
            checks.append(f"example : decide (4*({w}+1)>3*({n}+2)) = {truth} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PERSON_CHAIN_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PersonChain.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.person-chain-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/person_chain_scores.py"),
        scope="Session boundaries, independent reserves and local thresholds. No population guarantee.",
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
    print("Verified", len(NAMES), "person-chain theorems,", result["examples"], "finite examples.")
