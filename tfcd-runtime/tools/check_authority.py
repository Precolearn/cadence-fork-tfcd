"""Check exact limits on historical comparisons, with no distributional assumption."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

NAMES = (
    "exactWinRange",
    "certainLead",
    "certainLoss",
    "unresolvedWitnesses",
    "moreUnknownCannotPromote",
    "minimumWindow",
    "ticketLimit",
    "reportedBit",
    "agreementCannotRepair",
    "nextTruthIsSeparate",
)
PLAN = "5903a5a98596f51f27b860d974673eacc193f9e0a88fd53fa41b2a009c161253"


def possibilities(a, h, u, b):
    # Canonical observed string. Reordering disagreements does not change the total wins.
    reports = (1,) * a + (0,) * h
    return {
        sum(actual)
        for actual in product((0, 1), repeat=a + h + u)
        if sum(v != reports[j] for j, v in enumerate(actual[: a + h])) <= b
    }


def enumeration():
    checks = []
    for a in range(9):
        for h in range(9 - a):
            for u in range(9 - a - h):
                n = a + h + u
                for b in range(9):
                    wins = possibilities(a, h, u, b)
                    ensure(wins == set(range(max(a - b, 0), a + min(b, h) + u + 1)), "win interval")
                    winner = 1 if 2 * min(wins) > n else 2 if 2 * max(wins) < n else 0
                    checks.append(
                        f"example : TFCD.pastWinner {a} {h} {u} {b} = {winner} := by decide +kernel"
                    )
    ensure(len(checks) == 1485, "enumeration size")
    return checks


def verify():
    protocol = ROOT / "research/AUTHORITY_PROTOCOL.md"
    ensure(digest(protocol) == PLAN, "frozen conditions")
    proof = check_lean(ROOT / "formal/Authority.lean", enumeration(), len(NAMES))
    ensure(set(proof["axioms"]) == {"TFCD." + k for k in NAMES}, "theorem identities")
    return dict(
        **proof,
        schema="tfcd.authority.v1",
        protocol=PLAN,
        checker=digest(Path(__file__)),
        scope="Past binary disputes with at most b wrong delivered labels. No claim on future outcomes, independence or hardware.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    doc = verify()
    if args.output:
        ensure(not args.output.exists(), "already exists")
        write(args.output, doc)
    else:
        record = json.loads((ROOT / "research/evidence/authority-formal.json").read_bytes())
        ensure({**doc, "lean": record["lean"]} == record, "changed exact bounds")
    print("Confirmed historical limits", len(doc["axioms"]), doc["exact_equalities_and_inequalities"])
