"""Verify the stopping rule and complete cross-person assignment."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from person_match_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.pmEmpty",
    "TFCD.pmStopped",
    "TFCD.pmLower",
    "TFCD.pmConcat",
    "TFCD.pmFirstLoss",
    "TFCD.pmGuardedVsOracle",
    "TFCD.pmNoLeak",
    "TFCD.pmDistinct",
    "TFCD.pmCover",
    "TFCD.pmOnce",
    "TFCD.pmBlock",
}
SAVED = ROOT / "research/evidence/person-match-formal.json"


def examples():
    checks = []
    for i in range(21):
        for s in range(1, 21):
            checks.append(f"example : TFCD.pmOther {i} {s} = {(i + s) % 21} := by decide +kernel")
    for n in range(5):
        for q in product((-1, 0, 1), repeat=n):
            net = 0
            for d in q:
                if net >= 0:
                    net += d
            checks.append(f"example : TFCD.pmRun 0 {list(q)} = ({net}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PERSON_MATCH_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PersonMatch.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.person-match-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/person_match_scores.py"),
        scope="One-step receipts in a fixed per-person history. Rotation coverage and injectivity hold for 21 roster entries. No sampling or independence claim.",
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
    print("Verified", len(NAMES), "person-match theorems,", result["examples"], "finite examples.")
