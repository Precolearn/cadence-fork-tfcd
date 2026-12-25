"""Compile the hidden-owner and payment theorems and instantiate the paired cost formula."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from identity_cost_scores import PROTOCOL, charges

from tfcd.artifacts import write

NAMES = {
    "TFCD." + k
    for k in (
        "hiddenOwner",
        "remainingCost",
        "freshCost",
        "sharedPrefixCost",
        "costAfterFault",
        "favorableCost",
    )
}
SAVED = ROOT / "research/evidence/identity-cost-formal.json"


def certify():
    require(sha(ROOT / "research/IDENTITY_COST_PROTOCOL.md") == PROTOCOL, "protocol")
    examples = []
    for a, b in product(range(5), repeat=2):
        charge = charges([(a, b)])
        for k in range(a + b + 1):
            examples.append(f"example : price {k} + price ({k} - {b}) = {charge(k)} := by decide +kernel")
    for x, y in product((-1, 0, 1), repeat=2):
        for j, d in enumerate((x, y)):
            examples.append(
                f"example : TFCD.assignedGain (fun i => if i = 0 then ({x}) else ({y})) (fun i => decide (i = {j})) 2 = ({d}) := by decide +kernel"
            )
    examples[0] = "open TFCD.Bill\n" + examples[0]
    checked = check_lean(ROOT / "formal/IdentityCost.lean", examples, len(NAMES))
    require(set(checked["axioms"]) == NAMES, "theorem list")
    return dict(
        **checked,
        schema="tfcd.identity-cost-formal.v1",
        protocol=PROTOCOL,
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/identity_cost_scores.py"),
        examples=len(examples),
        scope="Hidden-owner isolation and a relaxed decision tree with one possible inverted reply per stream. Paired bound assumes the same prefix guarantee. No proof of sensor independence or feasibility.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = certify()
    if args.output:
        require(not args.output.exists(), "output exists")
        write(args.output, report)
    else:
        prior = json.loads(SAVED.read_bytes())
        require({**report, "lean": prior["lean"]} == prior, "verified proof")
    print("Verified six local cost theorems and", report["examples"], "instances.")
