"""Check the edge-code size, repair coverage, finite union and every integer threshold."""

import argparse
import json
from itertools import product
from math import comb
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from tree_alarm_eval import PLAN
from tree_alarm_scores import threshold

from tfcd.artifacts import write

NAMES = set(
    [
        "TFCD.treeRecover",
        "TFCD.treeBookSize",
        "TFCD.treeIncluded",
        "TFCD.treeCapacity",
        "TFCD.treeDistinctCodes",
        "TFCD.treeOneLook",
        "TFCD.treeUnchanged",
        "TFCD.treeOneRepair",
        "TFCD.treeCoverage",
        "TFCD.treeUniformOrders",
        "TFCD.treeAnytime",
    ]
)
SAVED = ROOT / "research/evidence/tree-alarm-formal.json"


def words(bits):
    return "[" + ", ".join("true" if b else "false" for b in bits) + "]"


def examples():
    tasks = []
    for n in range(9):
        for k in range(n + 2):
            count = sum(comb(n, j) for j in range(k + 1))
            tasks.append(f"example : TFCD.ways {n} {k} = {count} := by decide +kernel")
    for n in range(7):
        for bits in product((0, 1), repeat=n):
            marked = [a ^ b for a, b in zip(bits, (0, *bits), strict=False)]
            tasks.append(
                f"example : TFCD.code (fun xs => xs.headD false) [] {words(bits)} = {words(marked)} := by decide +kernel"
            )
    for n in range(41, 120):
        for b in (28, 42):
            if n <= b:
                continue
            k = threshold(n, b)
            require(-1 <= k < n - 1, "threshold")
            left = 6400 * sum(comb(n - 1, i) for i in range(k + 1))
            next_value = left + 6400 * comb(n - 1, k + 1)
            total = comb(n, b)
            tasks.append(f"example : {left} ≤ {total} ∧ {total} < {next_value} := by decide +kernel")
    return tasks


def verify():
    require(sha(ROOT / "research/TREE_ALARM_PROTOCOL.md") == PLAN, "design")
    tests = examples()
    out = check_lean(ROOT / "formal/TreeAlarm.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.tree-alarm-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/tree_alarm_scores.py"),
        scope="Root and edge coding in parent-before-child order, repair coverage, Pascal counting with finite union. Tests check all integer thresholds. Uniform subset weights, tree construction and correspondence with the observer are separate assumptions or checks. No guarantee for ordered recordings or changes of action.",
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
        reference = json.loads(SAVED.read_bytes())
        require({**result, "lean": reference["lean"]} == reference, "formal comparison")
    print("Verified eleven tree alarm theorems and", result["examples"], "finite cases.")
