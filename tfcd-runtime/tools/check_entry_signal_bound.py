"""Check when the first admitted proposal can be distinguished and how to price its two branches."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from entry_signal_scores import PLAN, extra
from last_vote_scores import price

from tfcd.artifacts import write

NAMES = {
    "TFCD.esSeparate",
    "TFCD.esShort",
    "TFCD.esTie",
    "TFCD.esMajority",
    "TFCD.esOdds",
    "TFCD.esForced",
    "TFCD.esCharge",
    "TFCD.esPositive",
    "TFCD.esPaired",
    "TFCD.esMonotone",
    "TFCD.esRefine",
}
SAVED = ROOT / "research/evidence/entry-signal-formal.json"


def examples():
    checks = []
    for g in range(193):
        for y in (0, 1):
            checks.append(f"example : TFCD.esExtra {price(g)} {y} = {extra(g, y)} := by decide +kernel")
    for n in range(7):
        for v in range(n + 1):
            for t in (True, False):
                possible = (n - v if t else v) <= 1
                claim = f"TFCD.esConsistent {n} {v} {str(t).lower()}"
                checks.append(
                    f"example : {' ' if possible else '¬ '}{claim} := by unfold TFCD.esConsistent; decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/ENTRY_SIGNAL_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/EntrySignal.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.entry-signal-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/entry_signal_scores.py"),
        scope="Two binary truths, early ambiguity, forced classes, price corrections and refinement. Membership, paths and allocation are independently verified outside Lean.",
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
    print("Verified", len(NAMES), "entry-signal theorems,", result["examples"], "finite examples.")
