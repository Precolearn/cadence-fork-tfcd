"""Prove probe timing, reserved capacity and net decomposition on a finite audit window."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from probe_wait_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.pxNoAnticipation",
    "TFCD.pxNoReport",
    "TFCD.pxAfter",
    "TFCD.pxRest",
    "TFCD.pxPrior",
    "TFCD.pxDecision",
    "TFCD.pxReserve",
    "TFCD.pxExhausted",
    "TFCD.pxParts",
    "TFCD.pxTie",
    "TFCD.pxCancel",
    "TFCD.pxMissing",
    "TFCD.pxShared",
    "TFCD.pxBound",
}
SAVED = ROOT / "research/evidence/probe-wait-formal.json"


def examples():
    checks = []
    for bad in (False, True):
        for d in range(100):
            flag = str(bad and d in range(5, 25)).lower()
            checks.append(f"example : TFCD.pxWindow {str(bad).lower()} {d} = {flag} := by decide +kernel")
    for x in range(-5, 6):
        for k in range(-8, 9):
            checks.append(f"example : TFCD.pxNet ({x}) ({k}) = ({4 * x - k}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PROBE_WAIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ProbeWait.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.probe-wait-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/probe_wait_scores.py"),
        scope="Delay, available information and net arithmetic. No claim that a failed probe is predictive.",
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
    print("Verified", len(NAMES), "probe-wait theorems,", result["examples"], "finite examples.")
