"""Audit binary arbitration, common-mode rescue and equal-action identities."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from triad_route_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.trReconstruct",
    "TFCD.trOneOf",
    "TFCD.trAbsent",
    "TFCD.trArbitrate",
    "TFCD.trUnique",
    "TFCD.trStays",
    "TFCD.trNovel",
    "TFCD.trPaid",
    "TFCD.trPartition",
    "TFCD.trNoCredit",
}
SAVED = ROOT / "research/evidence/triad-route-formal.json"


def examples():
    checks = []
    for i in range(32):
        k, r, p, a, y = [bool(i >> bit & 1) for bit in range(5)]
        b = r if p else k
        d = int(a == y) - int(b == y)
        v = " ".join(str(x).lower() for x in (k, r, p, a, y))
        checks.append(f"example : TFCD.trNet {v} = ({d}) := by decide +kernel")
        checks.append(
            f"example : TFCD.trOff {v.rsplit(' ', 1)[0]} = {str(a != b).lower()} := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/TRIAD_ROUTE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/TriadRoute.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.triad-route-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/triad_route_scores.py"),
        scope="Pointwise identification on binary issued results with a known local choice. Does not establish donor quality, real feedback or future transfer.",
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
    print("Verified", len(NAMES), "triad-route theorems,", result["examples"], "finite examples.")
