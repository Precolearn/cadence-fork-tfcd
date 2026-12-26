"""Check exact completion bounds for partially observed ballots and audit threshold arithmetic."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from truth_cost_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.tcRange",
    "TFCD.tcTight",
    "TFCD.tcPermit",
    "TFCD.tcReject",
    "TFCD.tcTriple",
    "TFCD.tcPair",
    "TFCD.tcGap",
    "TFCD.tcDisagreement",
    "TFCD.tcAudit",
    "TFCD.tcAudit99",
    "TFCD.tcBalance",
    "TFCD.tcExchange",
    "TFCD.tcDisclosure",
}
SAVED = ROOT / "research/evidence/truth-cost-formal.json"


def examples():
    checks = []
    for key in range(512):
        options = [((key >> (3 * i)) & 7).bit_count() for i in range(3)]
        rows = "[" + ",".join(f"({v},{3 - v})" for v in options) + "]"
        for name, func in (("tcMin", min), ("tcMax", max)):
            total = sum(func(v, 3 - v) for v in options)
            checks.append(f"example : TFCD.{name} {rows} = {total} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/TRUTH_COST_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/TruthCost.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.truth-cost-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/truth_cost_scores.py"),
        scope="Extrema and implications for fixed vote observations. The randomization, adversary and the batch allocation argument are tested separately.",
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
    print("Verified", len(NAMES), "truth-cost theorems,", result["examples"], "finite examples.")
