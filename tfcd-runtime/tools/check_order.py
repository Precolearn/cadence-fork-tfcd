"""Check the two flags, consensus and two-term selection on each rule independently."""

import argparse
import json
from itertools import product
from pathlib import Path

from check_drift import ROOT, check_lean

from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def verify():
    checks = []
    for n in range(6):
        for v in product((False, True), repeat=n):
            sequence = "[" + ",".join(str(a).lower() for a in v) + "]"
            expected = str(v.count(False) <= 1).lower()
            checks.append(f"example : TFCD.keep {sequence} = {expected} := by decide +kernel")
    result = check_lean(ROOT / "formal/Order.lean", checks, 6)
    return dict(
        **result,
        schema="tfcd.order.proof.v1",
        python={name: digest(ROOT / "src/tfcd" / name) for name in ("patterns.py", "pattern_review.py")},
        assumptions="Rule is represented, with zero or one inconsistent answer per term. Proof of abstract update and consensus only. Does not verify the Python program, sensor truth, path safety, or coverage.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    parsed = p.parse_args()
    report = verify()
    if parsed.output:
        write(parsed.output, report)
    else:
        stored = json.loads((ROOT / "research/evidence/order-formal.json").read_bytes())
        ensure(all(report[k] == stored[k] for k in report if k != "lean"), "order proof changed")
    print(report["lean"], list(report["axioms"]))
