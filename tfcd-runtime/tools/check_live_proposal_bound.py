"""Local and pooled guarantees for a binary proposal in one realized history."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from live_proposal_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lpSame",
    "TFCD.lpWin",
    "TFCD.lpReject",
    "TFCD.lpOneOf",
    "TFCD.lpNeverFlip",
    "TFCD.lpRange",
    "TFCD.lpProtect",
    "TFCD.lpPool",
    "TFCD.lpNotMarginal",
    "TFCD.lpCounterfactual",
}
SAVED = ROOT / "research/evidence/live-proposal-formal.json"


def examples():
    checks = []
    for count in range(-1, 7):
        for mask in range(32):
            v = [bool(mask >> i & 1) for i in range(5)]
            ready, ok, h, d, y = v
            choice = d if ready and ok and count >= 0 else h
            amount = count + int(choice == y) - int(h == y)
            r, flag, home, live, truth = [str(t).lower() for t in v]
            act = f"TFCD.lpDirect {r} {flag} ({count}) {home} {live}"
            checks.append(
                f"example : ({count}:Int) + TFCD.lpCost ({act}) {home} {truth} = {amount} := by decide +kernel"
            )
    return checks


def verify():
    require(sha(ROOT / "research/LIVE_PROPOSAL_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LiveProposal.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.live-proposal-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/live_proposal_scores.py"),
        scope="Choice, disagreement, and a single ledger update. No comparison of unobserved policies, prediction of the next reward or inference of a real auditor.",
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
    print("Verified", len(NAMES), "live-proposal theorems,", result["examples"], "finite examples.")
