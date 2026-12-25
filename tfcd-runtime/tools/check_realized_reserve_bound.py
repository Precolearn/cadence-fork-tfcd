"""Check worst realized margins for a fixed receipt trace with one possible mistake."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from realized_reserve_scores import PLAN, balance

from tfcd.artifacts import write

NAMES = {
    "TFCD.realizedSplit",
    "TFCD.realizedH",
    "TFCD.realizedTake",
    "TFCD.realizedRobust",
    "TFCD.realizedTight",
    "TFCD.realizedFirst",
    "TFCD.realizedZero",
    "TFCD.realizedGap",
    "TFCD.realizedDelay",
}
SAVED = ROOT / "research/evidence/realized-reserve-formal.json"


def examples():
    tests = []
    for r, a, h, n in product((0, 1, 2), (0, 1, 20), (0, 1, 19, 20), range(5)):
        for c in range(n + 1):
            val = balance(r, a, h, n, c, 1)
            tests.append(
                f"example : TFCD.realizedBook {r} {a} {h} {n} {c} - TFCD.realizedLoss {a} {h} {c} = ({val} : Int) := by decide +kernel"
            )
    return tests


def verify():
    require(sha(ROOT / "research/REALIZED_RESERVE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/RealizedReserve.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.realized-reserve-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/realized_reserve_scores.py"),
        scope="Signed realized margins for a binary disagreement. A single mistaken positive receipt may remove the largest observed increment. Zero and five percent start conditions are separate. Replay independently checks times and ownership.",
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
    print("Verified nine realized-reserve theorems,", result["examples"], "finite examples.")
