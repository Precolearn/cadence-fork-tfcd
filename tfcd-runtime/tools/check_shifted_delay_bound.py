"""Check observable histories for a deterministic delayed controller."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from shifted_delay_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.sdObs",
    "TFCD.sdPrefix",
    "TFCD.sdOutput",
    "TFCD.sdAll",
    "TFCD.sdOne",
    "TFCD.sdRange",
    "TFCD.sdBetween",
    "TFCD.sdConvex",
    "TFCD.sdExample",
}
SAVED = ROOT / "research/evidence/shifted-delay-formal.json"


def examples():
    checks = []
    for a in range(160, 168):
        for b in range(160, 168):
            for t in range(159, 168):
                same = (t < a) == (t < b)
                checks.append(
                    f"example : TFCD.sdSign {a} {t} {'=' if same else '≠'} TFCD.sdSign {b} {t} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/SHIFTED_DELAY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ShiftedDelay.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.shifted-delay-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/shifted_delay_eval.py"),
        scope="State equality when all queries agree, union across faults and switch intervals. C replay, deadlines, grouping and real auditor quality are separate.",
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
    print("Verified", len(NAMES), "shifted-delay theorems,", result["examples"], "finite examples.")
