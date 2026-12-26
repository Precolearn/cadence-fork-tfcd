"""Check comparison invariance, exact rank coverage and observed nonnegative tile separation."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from margin_witness_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.mwNotConflict",
    "TFCD.mwPrevent",
    "TFCD.mwPass",
    "TFCD.mwPinned",
    "TFCD.mwUpper",
    "TFCD.mwLower",
    "TFCD.mwRun",
    "TFCD.mwDisjoint",
    "TFCD.mwAll",
    "TFCD.mwCoverage",
    "TFCD.mwThin",
    "TFCD.mwFail",
}
SAVED = ROOT / "research/evidence/margin-witness-formal.json"


INPUT = ROOT / "research/evidence/margin-witness.json"


def examples():
    def boxes(raw):
        return "[" + ",".join("(" + ",".join(str(int(x, 16)) for x in group) + ")" for group in raw) + "]"

    require(
        sha(INPUT) == "259b24018afad5d52de28272b828043be22b0082e06133cb7092e9278857d8a3",
        "counterexamples",
    )
    r = json.loads(INPUT.read_bytes())
    exact = boxes([r["scope"], r["remainder"], *(q["both"] for q in r["delayed"])])
    checks = [f"example : TFCD.mwBounds = {exact} := by rfl"]
    a, b = [boxes(r["immediate"][seed]["tiles"]) for seed in ("20200", "2027052501")]
    checks.append(
        f"example : ({a} : List TFCD.MWBox).all (fun r => ({b} : List TFCD.MWBox).all (TFCD.mwApart r)) = true := by decide +kernel"
    )
    for v in range(5):
        for fast in range(4):
            for m in range(5):
                for f in range(4):
                    band = 0 if v <= m else 2 if f <= fast else 1
                    checks.append(
                        f"example : TFCD.mwBranch {v} {fast} {m} {f} = {band} := by decide +kernel"
                    )
    return checks


def verify():
    require(sha(ROOT / "research/MARGIN_WITNESS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/MarginWitness.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.margin-witness-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/margin_witness_scores.py"),
        replay=sha(ROOT / "tools/margin_witness_eval.py"),
        evidence=sha(INPUT),
        scope="Integer ranks and conditional trajectory invariance. The source-to-rank mapping, completeness of replays and primary scores require independent verification.",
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
    print("Verified", len(NAMES), "margin-witness theorems,", result["examples"], "finite examples.")
