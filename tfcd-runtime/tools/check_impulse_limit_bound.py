"""Certify the stimulus interval and the order of feedback."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from impulse_limit_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ilPure",
    "TFCD.ilConflict",
    "TFCD.ilBracket",
    "TFCD.ilDifference",
    "TFCD.ilBand",
    "TFCD.ilSlow",
    "TFCD.ilNew",
    "TFCD.ilOld",
    "TFCD.ilTwo",
    "TFCD.ilOverlap",
    "TFCD.ilRounding",
    "TFCD.ilDelayed",
}
SAVED = ROOT / "research/evidence/impulse-limit-formal.json"


def examples():
    checks = []
    for f in (0, 9599, 9600, 10099, 10100, 10595, 10999, 11000, 16240, 25900):
        for slow in (0, 299, 300, 301):
            for c in ("true", "false"):
                for threshold in (10100, 11000):
                    ok = c == "true" and (slow < 300 or f >= threshold)
                    prefix = "" if ok else "¬ "
                    checks.append(
                        f"example : {prefix}TFCD.ilOpen {slow} {f} {threshold} {c} := by decide +kernel"
                    )
    for val in range(256):
        stamp = "0"
        f = 0
        d = 1
        for j in range(4):
            c = bool(val & (1 << (2 * j)))
            u = bool(val & (2 << (2 * j)))
            f = 35 * f + 1059500 * d * int(c) + 624000 * d * int(u)
            stamp = f"(TFCD.ilNext {stamp} {d} {str(c).lower()} {str(u).lower()})"
            d *= 100
        checks.append(f"example : {stamp} = {f} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/IMPULSE_LIMIT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ImpulseLimit.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.impulse-limit-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/impulse_limit_scores.py"),
        observer=sha(ROOT / "tools/impulse_limit_eval.py"),
        enumerator=sha(ROOT / "tools/impulse_limit.c"),
        scope="Integer numerators at arbitrary positive denominators for the fast-state recurrence. No floating point identity, learning gain or deadline guarantee.",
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
    print("Verified", len(NAMES), "impulse-limit theorems,", result["examples"], "finite examples.")
