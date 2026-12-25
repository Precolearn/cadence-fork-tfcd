"""Compare the selected-action debit with a known opposite label."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from default_value_scores import PLAN, credit

from tfcd.artifacts import write

NAMES = {
    "TFCD.dvConstant",
    "TFCD.dvFirst",
    "TFCD.dvWaiting",
    "TFCD.dvReturn",
    "TFCD.dvLocal",
    "TFCD.dvLower",
    "TFCD.dvSharp",
    "TFCD.dvPartial",
    "TFCD.dvDifference",
    "TFCD.dvBinary",
    "TFCD.dvDisagree",
}
SAVED = ROOT / "research/evidence/default-value-formal.json"


def examples():
    checks = []
    for h, k in product((0, 1, 2, 18, 19, 20, 21, 39, 40, 400), range(7)):
        for c in range(k + 1):
            for kind, fn in (("chosen", "dvChosen"), ("opposite", "dvOpposite")):
                value = credit(kind, h + k, k, h, c)
                checks.append(f"example : TFCD.{fn} {h} {c} {k} = ({value}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/DEFAULT_VALUE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DefaultValue.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.default-value-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/default_value_scores.py"),
        scope="Worst receipt correction and its attainability, action costs, extra information from opposite labels and first-step arithmetic. The path aggregation and probability model are external.",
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
    print("Verified", len(NAMES), "default-value theorems,", result["examples"], "finite examples.")
