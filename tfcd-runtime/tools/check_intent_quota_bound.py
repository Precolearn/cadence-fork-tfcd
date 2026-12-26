"""Certify causal deadline allocation and its exact cardinality."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from intent_quota_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.iqBefore",
    "TFCD.iqDeadline",
    "TFCD.iqSpare",
    "TFCD.iqFeasible",
    "TFCD.iqEvery",
    "TFCD.iqSize",
    "TFCD.iqFull",
    "TFCD.iqEight",
    "TFCD.iqBlock",
    "TFCD.iqForcedWitness",
}
SAVED = ROOT / "research/evidence/intent-quota-formal.json"


def examples():
    checks = []
    for length in range(6):
        for bits in range(1 << length):
            wish = [bool((bits >> i) & 1) for i in range(length)]
            for k in range(length + 1):
                left = k
                result = []
                for i, w in enumerate(wish):
                    code = 2 if left == length - i else int(w and left > 0)
                    result.append(code)
                    left -= int(code > 0)
                require(not left, "quota")
                checks.append(
                    f"example : TFCD.iqSchedule {k} {str(wish).lower()} = {result} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/INTENT_QUOTA_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/IntentQuota.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.intent-quota-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/intent_quota_scores.py"),
        scope="Quota filling for every finite wish sequence with known horizon. Selection quality and realised actions after stopping are separate replay questions.",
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
    print("Verified", len(NAMES), "intent-quota theorems,", result["examples"], "finite examples.")
