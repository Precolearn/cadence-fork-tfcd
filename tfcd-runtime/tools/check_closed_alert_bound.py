"""Prove the paired decomposition and the causal lags of a different recorded vote."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from closed_alert_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.caResponse",
    "TFCD.caStatic",
    "TFCD.caInteraction",
    "TFCD.caNull",
    "TFCD.caRange",
    "TFCD.caFirst",
    "TFCD.caAfter",
    "TFCD.caBurst",
    "TFCD.caCausal",
    "TFCD.caAgree",
    "TFCD.caEither",
    "TFCD.caNotIdentified",
}
SAVED = ROOT / "research/evidence/closed-alert-formal.json"


def examples():
    checks = []
    for j in [0, 1, 8, 61, 159, 664, 671, 675, 676, 679]:
        for t in range(j, j + 15):
            val = str(t in range(j + 5, j + 13)).lower()
            checks.append(f"example : TFCD.caVisible {j} {t} = {val} := by decide +kernel")
    for a in (-2, 0, 7):
        for b in (-1, 0, 3):
            for c in (-88, 1, 6):
                for d in (-81, 0, 64):
                    checks.append(
                        f"example : TFCD.caSum ({a}) ({b}) ({c}) ({d}) = ({c - a}) := by decide +kernel"
                    )
    for x in ("false", "true"):
        for j in ("false", "true"):
            for local in ("false", "true"):
                actual = local if x == "true" else j
                checks.append(f"example : TFCD.caPick {x} {j} {local} = {actual} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/CLOSED_ALERT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ClosedAlert.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.closed-alert-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/closed_alert_scores.py"),
        scope="Integer identities, the age window, distinct mode and action, and the lower bound conditional on first state and query effects. Native histories checked separately.",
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
    print("Verified", len(NAMES), "closed-alert theorems,", result["examples"], "finite examples.")
