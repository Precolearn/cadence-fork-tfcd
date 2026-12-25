"""Check the arithmetic bounds and admission decision against finite witnesses."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from winner_runs_scores import PLAN, act, margin, witness

from tfcd.artifacts import write

NAMES = {
    "TFCD.runsSeen",
    "TFCD.runsTail",
    "TFCD.runsFault",
    "TFCD.runsWidth",
    "TFCD.runsDense",
    "TFCD.runsCold",
    "TFCD.runsLast",
    "TFCD.runsBuffer",
    "TFCD.runsDenseBuffer",
    "TFCD.runsSafe",
    "TFCD.runsPossible",
    "TFCD.runsNoStart",
    "TFCD.runsSharp",
    "TFCD.runsAdmitted",
}
SAVED = ROOT / "research/evidence/winner-runs-formal.json"


def examples():
    checks = []
    for d in range(1, 17):
        for kind, head, fault in (("last", d, 0), ("dense", d + 1, 2), ("sparse", d + 1, d + 1)):
            item = witness(d, kind)
            n = item["positive"]
            require(
                item["actions"][:n].count(0) == head + fault and sum(item["actions"][n:]) == d, "loss"
            )
            checks.append(
                f"example : TFCD.runsExample {n} {head} {d} {fault} = ({item['gain']}) := by decide +kernel"
            )
    for L in [1, 3, 5, 14]:
        for word in product((0, 1), repeat=4):
            for seq in (b"\0" * 4, b"\x01" * 4, b"\x00\x00\x01\x01"):
                score = margin(L, bytes(word), seq + b"\x01")
                term = "none" if score is None else f"(some ({score}))"
                use, veto = act("long", L, bytes(word), seq)
                require(veto == (score is None), "veto")
                checks.append(
                    f"example : TFCD.runsAdmit {term} = {str(bool(use)).lower()} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/WINNER_RUNS_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/WinnerRuns.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.winner-runs-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/winner_runs_scores.py"),
        scope="Run budgets, stale decision indices, the width of one fault and admission from the supplied minimum. The sequence argument, compatible-word search and replay are outside Lean.",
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
    print("Verified", len(NAMES), "winner-runs theorems,", result["examples"], "finite examples.")
