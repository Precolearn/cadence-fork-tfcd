"""Exhaustive one-bit checks and the corresponding Lean proof for credit assignment."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

PLAN = "73f707e3d80a2f1faa0761fbb168c5af5891210fbf40d7bb30d80438b7ef9575"
NAMES = [
    "proposalResult",
    "onlyCreditRule",
    "complementaryExactly",
    "rawResultWrong",
    "indistinguishableOwner",
    "oneBitAmbiguity",
    "everyCreditState",
]


def examples():
    examples = []
    passing = []
    for tbl in range(256):
        good = True
        for a, i, y in product((0, 1), repeat=3):
            r = int(i == y)
            if (tbl >> (4 * a + 2 * i + r)) & 1 != int(a == y):
                good = False
        if good:
            passing.append(tbl)
    require(len(passing) == 1, "conversion must be unique")
    for a, i, r in product((0, 1), repeat=3):
        bit = (passing[0] >> (4 * a + 2 * i + r)) & 1
        x, y, b, value = (str(bool(v)).lower() for v in (a, i, r, bit))
        examples.append(f"example : TFCD.linkedCredit {x} {y} {b} = {value} := by decide +kernel")
    return passing[0], examples


def verify():
    require(sha(ROOT / "research/ATTRIBUTION_PROTOCOL.md") == PLAN, "frozen plan")
    only, cases = examples()
    proof = check_lean(ROOT / "formal/Attribution.lean", cases, len(NAMES))
    require(set(proof["axioms"]) == {"TFCD." + name for name in NAMES}, "proof identities")
    return dict(
        **proof,
        schema="tfcd.attribution-formal.v1",
        protocol=PLAN,
        checker=sha(Path(__file__)),
        tables=256,
        only_table=only,
        scope="Deterministic update, fixed exogenous inputs, one reported target bit per decision and complementary action outcomes. No claim of independent auditing.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output is not None:
        require(not args.output.exists(), "already exists")
        write(args.output, result)
    else:
        old = json.loads((ROOT / "research/evidence/attribution-formal.json").read_bytes())
        require({**result, "lean": old["lean"]} == old, "formal record")
    print(
        "Checked", len(result["axioms"]), "attribution theorems and", result["tables"], "credit tables."
    )
