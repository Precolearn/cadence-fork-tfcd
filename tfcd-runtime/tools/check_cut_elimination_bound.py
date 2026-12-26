"""Validate monotone prefix elimination, grouped events and non-compensation."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from cut_elimination_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.cutPrefix",
    "TFCD.cutNeverRevive",
    "TFCD.cutStop",
    "TFCD.cutVeto",
    "TFCD.cutOnlyFinal",
    "TFCD.cutIntersection",
    "TFCD.cutNoRescue",
    "TFCD.cutEdge",
    "TFCD.cutSwap",
    "TFCD.cutMasking",
    "TFCD.cutEndpoints",
    "TFCD.cutNoCross",
}
SAVED = ROOT / "research/evidence/cut-elimination-formal.json"


def examples():
    data = json.loads((ROOT / "research/evidence/cut-elimination.json").read_bytes())
    checks = []
    for batch in data["history"]:
        n = sum(batch["controls"])
        require(len(batch["regions"]) > 0, "empty step")
        for row in batch["regions"]:
            floor = row["best_floor"]
            require(bool(row["kept"]) == (floor >= 0), "feasible segment")
            p, q = row["worst"]
            checks.append(
                f"example : min ({p} : Int) ({q}) ≤ ({floor}) ∧ ({floor} ≥ (0:Int) ↔ {len(row['kept'])} > 0) := by decide +kernel"
            )
        checks.append(f"example : {n} ≤ 24800 := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/CUT_ELIMINATION_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CutElimination.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cut-elimination-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cut_elimination_scores.py"),
        scope="Ordered endpoints and exact integer margins. Path coverage, clipping and floating comparisons are checked by independent replays.",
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
    print("Verified", len(NAMES), "cut-elimination theorems,", result["examples"], "finite examples.")
