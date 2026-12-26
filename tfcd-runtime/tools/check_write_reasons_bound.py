"""Certify the exact clause masks and one veto for every measured arm."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from write_reasons_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.reasonIndex",
    "TFCD.reasonSingle",
    "TFCD.reasonZero",
    "TFCD.reasonAll",
    "TFCD.reasonKeep",
    "TFCD.reasonBad",
    "TFCD.reasonFour",
    "TFCD.reasonFive",
    "TFCD.reasonHide",
    "TFCD.reasonMix",
    "TFCD.reasonDrop",
    "TFCD.reasonMiss",
    "TFCD.reasonSame",
}
SAVED = ROOT / "research/evidence/write-reasons-formal.json"


def examples():
    book = json.loads((ROOT / "research/evidence/write-reasons.json").read_bytes())
    arms = book["graded"]["arms"]
    require(len(arms) == 15 and not book["graded"]["passing"], "full exclusion")
    checks = []
    for tag, row in arms.items():
        m = int(tag[1])
        negative = tag[0] == "n"
        for reward in (False, True):
            for k in range(8):
                result = bool((7 if negative and reward else m) & k)
                expr = f"TFCD.reasonGate {str(negative).lower()} {str(reward).lower()} {m} {k} = {str(result).lower()}"
                checks.append(f"example : {expr} := by decide +kernel")
        p, q = [row["margins"][s]["K48"][1] for s in ("fixed", "reversing")]
        a, b = row["clean_lower"], row["stages"][3]
        checks.append(
            f"example : ¬ (({p} : Int) ≥ 0 ∧ ({q} : Int) ≥ 0 ∧ {a} = 0 ∧ {b} = 0) := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/WRITE_REASONS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/WriteReasons.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.write-reasons-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/write_reasons_scores.py"),
        scope="Three Boolean reasons and observational witnesses. No controller or generalization theorem.",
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
    print("Verified", len(NAMES), "write-reasons theorems,", result["examples"], "finite examples.")
