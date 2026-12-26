"""Check the two disjoint halves of the negative-write truth table family."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from negative_table_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.tableEvenPair",
    "TFCD.tableHit",
    "TFCD.tableOther",
    "TFCD.tableVeto",
    "TFCD.tableFinite",
    "TFCD.tableRejectAll",
    "TFCD.tableProjection",
    "TFCD.tableLock",
    "TFCD.tablePath",
    "TFCD.tableOne",
    "TFCD.tableNoPooling",
    "TFCD.tableUnder",
}
SAVED = ROOT / "research/evidence/negative-table-formal.json"


def examples():
    book = json.loads((ROOT / "research/evidence/negative-table.json").read_bytes())
    require([r["rule"] for r in book["records"]] == list(range(256)), "all tables")
    checks = []
    for t, row in enumerate(book["records"]):
        n, c = [x["row"][4] for x in row["late"]]
        f, r = row["vs48"]
        cond = f"{t}/2%2=1 ∧ {c} < {n}" if t & 2 else f"{t}/2%2=0 ∧ ({r} : Int) ≤ -760"
        checks.append(f"example : {cond} := by decide +kernel")
        checks.append(
            f"example : ¬ ({n} ≥ 680 ∧ {c} ≥ {n} ∧ ({f} : Int) ≥ 0 ∧ ({r} : Int) ≥ 0) := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/NEGATIVE_TABLE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/NegativeTable.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.negative-table-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/negative_table_scores.py"),
        scope="Deterministic observation agreement and signed witnesses conditional on the recorded scores.",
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
    print("Verified", len(NAMES), "negative-table theorems,", result["examples"], "finite examples.")
