"""Validate the accounting implications of the closed-loop query bounds."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from check_drift import ROOT, check_lean
from check_validity import require
from clock_transfer_history import SOURCES, clean_errors
from clock_transfer_scores import PROTOCOL, score

from tfcd.artifacts import DATA, digest, write

NAMES = [
    "ctMature",
    "ctFresh",
    "ctReaction",
    "ctRelevant",
    "ctSeparate",
    "ctTail",
    "ctPacking",
    "ctPhase",
    "ctMin",
    "ctReject",
    "ctMiss",
    "ctReplace",
    "ctCharge",
    "ctOld",
    "ctWindow",
    "ctRetain",
    "ctWarm",
    "ctPair",
]
EVIDENCE = ROOT / "research/evidence"
SCORES = EVIDENCE / "clock-transfer.json"
FORMAL = EVIDENCE / "clock-transfer-formal.json"


def terminal():
    tests = []
    maxima = []
    for p in range(4):
        bare = {j for j in range(42, 62) if (j - p) % 4 < 2}
        require(len(bare) == 10, "phase")
        largest = 0
        for a in range(29, 51):
            for b in (a, *range(a + 20, 51)):
                help_count = sum(11 <= j - a <= 13 or 11 <= j - b <= 13 for j in bare)
                largest = max(largest, help_count)
                tests.append(f"example : TFCD.ctHelp {p} {a} {b} = {help_count} := by decide +kernel")
        require(largest == 2, "end of recovery")
        maxima.append(largest)
    return tests, maxima


def accounting(result):
    cases, maxima = terminal()
    panel = np.asarray(result["intervals"])
    require(panel.shape == (20, 4, 4) and np.all((panel >= 0) & (panel <= 13)), "phase bounds")
    totals = panel.sum(axis=1)
    require(totals[1].tolist() == [34, 34, 33, 34], "counterexample")
    for i, row in enumerate(panel):
        for phase in range(4):
            costs = row[:, phase]
            bill = "+".join(map(str, costs))
            cases.append(f"example : {bill} = {totals[i, phase]} := by decide +kernel")
    for _, _, _, _, _, n, keep in result["blind"]["edits"]:
        require(n >= 0 and len(keep) <= 2, "repair witness")
        for a, b in combinations(keep, 2):
            require(a + 20 <= b, "retained losses")
            cases.append(f"example : {a}+20 ≤ {b} := by decide +kernel")
    for start in (160, 300, 420, 560):
        cases.append(f"example : {start} + 56 - ({start} - 62) + 1 = 119 := by decide +kernel")
    return cases, maxima


def verify(history=None):
    sealed = json.loads(SCORES.read_bytes())
    errors = clean_errors(history) if history else sealed["old"]
    require(score(errors) == sealed, "bound or retrospective changed")
    cases, maxima = accounting(sealed)
    checked = check_lean(ROOT / "formal/ClockTransfer.lean", cases, len(NAMES))
    require(set(checked["axioms"]) == {"TFCD." + name for name in NAMES}, "unexpected declarations")
    return dict(
        **checked,
        schema="tfcd.clock-transfer-formal.1",
        protocol=PROTOCOL,
        terminal_rescues=maxima,
        checker=digest(ROOT / "tools/check_clock_transfer_bound.py"),
        implementation=digest(ROOT / "tools/clock_transfer_scores.py"),
        inputs=SOURCES,
        scores=digest(SCORES),
        fixture=digest(DATA / "inputs.bin"),
        dependencies={
            n: digest(ROOT / "tools" / n)
            for n in (
                "clock_transfer.c",
                "clock_transfer_history.py",
                "check_clock_transfer.py",
                "core_ablation_ceiling.py",
                "single_fault_scores.py",
            )
        },
        scope="Arithmetic conditional on the finite search, fixture and clock. No policy, calibration or field proof.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--history", type=Path)
    args = p.parse_args()
    result = verify(args.history)
    if args.output:
        require(not args.output.exists(), "existing certificate")
        write(args.output, result)
    else:
        old = json.loads(FORMAL.read_bytes())
        require({**result, "lean": old["lean"]} == old, "formal evidence changed")
    print(
        "Verified",
        len(NAMES),
        "clock-transfer theorems,",
        result["exact_equalities_and_inequalities"],
        "examples. At least 33 extra checks for founder index 1.",
    )
