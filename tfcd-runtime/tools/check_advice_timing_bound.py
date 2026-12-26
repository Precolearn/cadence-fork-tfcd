"""Verify per-receiver accounting and the diagonal credit invariant at immediate settlement."""

import argparse
import json
from pathlib import Path

from advice_timing_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.atRecover",
    "TFCD.atReverse",
    "TFCD.atInteraction",
    "TFCD.atAverage",
    "TFCD.atMislead",
    "TFCD.atCancel",
    "TFCD.atEntry",
    "TFCD.atCharge",
    "TFCD.atSame",
    "TFCD.atFirst",
    "TFCD.atGap",
    "TFCD.atLive",
    "TFCD.atBlocked",
    "TFCD.atPriority",
    "TFCD.atSticky",
    "TFCD.atFraction",
}
SAVED = ROOT / "research/evidence/advice-timing-formal.json"


def examples():
    checks = []
    for a in (-2, 0, 2):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                for d in (-2, 0, 2):
                    for k, n in (
                        ("When", a + b - c - d),
                        ("What", a + c - b - d),
                        ("Both", a + d - b - c),
                    ):
                        checks.append(
                            f"example : TFCD.at{k} ({a}) ({b}) ({c}) ({d}) = ({n}) := by decide +kernel"
                        )
    for h in range(-1, 8):
        for gap in range(-1, 8):
            code = 0 if h < 0 else 2 if gap < 0 else 1
            checks.append(f"example : TFCD.atTransfer ({h}) ({gap}) = {code} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/ADVICE_TIMING_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/AdviceTiming.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.advice-timing-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/advice_timing_scores.py"),
        scope="Integer decompositions, ties and diagonal switch invariants under immediate feedback. Timing, raw proposals and issued actions are replayed separately.",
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
    print("Verified", len(NAMES), "advice-timing theorems,", result["examples"], "finite examples.")
