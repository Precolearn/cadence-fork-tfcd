"""Check the exact binary observation overlap and budget inequalities."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from scope_window_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.swTriangle",
    "TFCD.swWitness",
    "TFCD.swExact",
    "TFCD.swBoundary",
    "TFCD.swGain",
    "TFCD.swExchange",
    "TFCD.swLate",
    "TFCD.swUnique",
    "TFCD.swMonotone",
    "TFCD.swInvisible",
}
SAVED = ROOT / "research/evidence/scope-window-formal.json"


def examples():
    checks = []
    for n in range(43):
        for b in range(13):
            ok = n // 2 <= b and n - n // 2 <= b
            checks.append(f"example : {' ' if ok else '¬ '}({n} ≤ ({b}:Nat)+{b}) := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/SCOPE_WINDOW_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ScopeWindow.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.scope-window-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/scope_window_scores.py"),
        scope="An exact binary Hamming overlap criterion for fixed prediction paths. Candidate membership, timing and realized HAR losses are checked separately.",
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
    print("Verified", len(NAMES), "scope-window theorems,", result["examples"], "finite examples.")
