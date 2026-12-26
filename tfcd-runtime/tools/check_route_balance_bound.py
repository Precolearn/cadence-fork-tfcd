"""Check both integer discounts, credit boundaries and segment counterexamples."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from route_balance_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.rbOther",
    "TFCD.rbAgreement",
    "TFCD.rbDown",
    "TFCD.rbWide",
    "TFCD.rbRange",
    "TFCD.rbUpper",
    "TFCD.rbDebit",
    "TFCD.rbGate",
    "TFCD.rbLocked",
    "TFCD.rbEpisode",
    "TFCD.rbCeil",
    "TFCD.rbLocal",
}
SAVED = ROOT / "research/evidence/route-balance-formal.json"


def examples():
    checks = []
    for level in range(100):
        for k in (level, level + 4900, level + 49900):
            for q in (9, 49):
                v = k - (k + q) // (q + 1)
                checks.append(f"example : ({k}*{100 * q // (q + 1)}:Nat)/100={v} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/ROUTE_BALANCE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/RouteBalance.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.route-balance-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/route_balance_scores.py"),
        scope="Algebra of binary borrowing and exact rounding. Measured improvement, timing and role assignment are audited separately.",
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
    print("Verified", len(NAMES), "route-balance theorems,", result["examples"], "finite examples.")
