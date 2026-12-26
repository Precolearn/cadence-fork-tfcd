"""Check charge limits and the first split that cannot be resolved."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from ticket_cap_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.tcCharge",
    "TFCD.tcRoom",
    "TFCD.tcSharp",
    "TFCD.tcDifference",
    "TFCD.tcPeak",
    "TFCD.tcQueued",
    "TFCD.tcBoundary",
    "TFCD.tcLate",
    "TFCD.tcLast",
    "TFCD.tcCeiling",
    "TFCD.tcTake",
    "TFCD.tcSkip",
    "TFCD.tcForever",
    "TFCD.tcTwoWorlds",
    "TFCD.tcNoSimultaneous",
}
SAVED = ROOT / "research/evidence/ticket-cap-formal.json"


def examples():
    checks = []
    for k in range(241):
        checks.append(f"example : TFCD.tcUsed {k} = {min(k, 232)} := by decide +kernel")
        for r in (True, False):
            checks.append(
                f"example : TFCD.tcPrice {k} {str(r).lower()} = {3 * k + 2 * int(r)} := by decide +kernel"
            )
    for j in range(660, 680):
        checks.append(f"example : TFCD.tcRetry {j} = {str(j <= 671).lower()} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/TICKET_CAP_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/TicketCap.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.ticket-cap-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/ticket_cap_scores.py"),
        scope="One two-vote supplement, price and write ceilings, FIFO horizon and fixed-window ambiguity. The old minimum and actual performance are empirical.",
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
    print("Verified", len(NAMES), "ticket-cap theorems,", result["examples"], "finite examples.")
