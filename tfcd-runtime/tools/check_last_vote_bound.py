"""Check the integer price inequalities and the covering prefix rule."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from last_vote_scores import PLAN, price

from tfcd.artifacts import write

NAMES = {
    "TFCD.lvSafe",
    "TFCD.lvFirst",
    "TFCD.lvClean",
    "TFCD.lvTight",
    "TFCD.lvNoMiss",
    "TFCD.lvLast",
    "TFCD.lvLower",
    "TFCD.lvCovered",
    "TFCD.lvAttain",
    "TFCD.lvMirror",
}
SAVED = ROOT / "research/evidence/last-vote-formal.json"


def examples():
    checks = []
    for g in range(257):
        want = price(g)
        checks.append(f"example : TFCD.lvWorst {g} = {want} := by decide +kernel")
    for d in range(1, 17):
        for s in range(25):
            checks.append(f"example : TFCD.lvBacked {d} {s} = {d + s - int(s > 0)} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/LAST_VOTE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LastVote.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.last-vote-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/last_vote_scores.py"),
        scope="Integer transcript bounds conditional on the stated decision and last-vote assumptions. Separate exhaustions test the witness, adversarial transcripts and allocation.",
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
    print("Verified", len(NAMES), "last-vote theorems,", result["examples"], "finite examples.")
