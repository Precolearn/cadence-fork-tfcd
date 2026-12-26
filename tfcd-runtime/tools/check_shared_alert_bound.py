"""Verify the observation window, gain balances and finite counts."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from shared_alert_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.alertReceipt",
    "TFCD.alertEnd",
    "TFCD.alertFirst",
    "TFCD.alertLast",
    "TFCD.alertCount",
    "TFCD.alertBounds",
    "TFCD.alertGain",
    "TFCD.alertCommon",
    "TFCD.alertBinary",
    "TFCD.alertClock",
    "TFCD.alertLoss",
    "TFCD.alertMissed",
    "TFCD.alertBlindMass",
    "TFCD.alertBound",
}
SAVED = ROOT / "research/evidence/shared-alert-formal.json"


def examples():
    book = json.loads((ROOT / "research/evidence/shared-alert.json").read_bytes())
    checks = []
    for key in ("m7", "n5", "n4"):
        require(len(book["rows"][key]) == 82, "coverage")
        for item in book["rows"][key]:
            (a, b), (c, d), (e, f), (g, h), (u, v) = item["counts"]
            expr = f"{a}+{b}=680 ∧ {a}={c}+{g} ∧ {b}={d}+{h} ∧ {c}={e}+{u} ∧ {d}={f}+{v}"
            checks.append(f"example : {expr} := by decide +kernel")
            first, second = item["alerts"]
            for j in (0, 1):
                p, q = first["trades"][j]
                m, n = second["trades"][j]
                r, s = item["trades"][0][j]
                checks.append(
                    f"example : {m} ≤ {p} ∧ {p} ≤ {r} ∧ {n} ≤ {q} ∧ {q} ≤ {s} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/SHARED_ALERT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SharedAlert.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.shared-alert-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/shared_alert_scores.py"),
        scope="Causal indexing, disagreement arithmetic, and observed ledger partitions, not policy identification.",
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
    print("Verified", len(NAMES), "shared-alert theorems,", result["examples"], "finite examples.")
