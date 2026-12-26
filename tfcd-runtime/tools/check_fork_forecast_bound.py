"""Verify timing, decision and indistinguishability of paired prefixes."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from fork_forecast_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.fxDecompose",
    "TFCD.fxPrice",
    "TFCD.fxTie",
    "TFCD.fxFloor",
    "TFCD.fxTime",
    "TFCD.fxWindow",
    "TFCD.fxRisk",
    "TFCD.fxForecast",
    "TFCD.fxTwins",
    "TFCD.fxTwinLoss",
    "TFCD.fxAbstain",
    "TFCD.fxCounterexample",
    "TFCD.fxExtra",
    "TFCD.fxSplit",
}
SAVED = ROOT / "research/evidence/fork-forecast-formal.json"


def examples():
    checks = []
    for h in (1, 5, 20, 42, 100):
        for n in range(h + 1):
            flag = str(n > h // 10).lower()
            checks.append(f"example : decide (10*{n} > {h}) = {flag} := by decide +kernel")
    for h in range(-10, 11):
        for q in range(-5, 6):
            checks.append(f"example : TFCD.fxNet ({h}) ({q}) = ({4 * h - q}) := by decide +kernel")
    for num in range(17):
        checks.append(
            f"example : TFCD.fxLoss {num} 16 = {num * num + (16 - num) ** 2} := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/FORK_FORECAST_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ForkForecast.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.fork-forecast-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/fork_forecast_scores.py"),
        scope="Identical observable prefixes, finite two-label squared error, timing, budget and cost arithmetic only.",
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
    print("Verified", len(NAMES), "fork-forecast theorems,", result["examples"], "finite examples.")
