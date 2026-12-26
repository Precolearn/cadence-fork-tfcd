"""Verify first-passage handovers, protection until lock and divergence after lock."""

import argparse
import json
from pathlib import Path

from cascade_order_scores import PLAN
from check_drift import ROOT, check_lean
from check_validity import require, sha

from tfcd.artifacts import write

NAMES = {
    "TFCD.coLocal",
    "TFCD.coBackup",
    "TFCD.coFrozen",
    "TFCD.coHand",
    "TFCD.coTie",
    "TFCD.coFirst",
    "TFCD.coCross",
    "TFCD.coSimultaneous",
    "TFCD.coMissed",
    "TFCD.coOrder",
    "TFCD.coGains",
}
SAVED = ROOT / "research/evidence/cascade-order-formal.json"


def examples():
    checks = []
    for h in range(-1, 6):
        for d in range(-1, 6):
            for p, q in ((0, 0), (0, -1), (-1, 0), (-1, -1), (0, 1), (1, 0), (1, 1)):
                gain = 0 if h < 0 else q if d < 0 else p
                assert h + gain >= -1 and (h < 0 or d + gain - q >= -1)
                checks.append(
                    f"example : TFCD.coGain ({h}) ({d}) ({p}) ({q}) = ({gain}) := by decide +kernel"
                )
    for n in range(42):
        checks.append(
            f"example : -1 - ({n} : Int) + TFCD.coGain (-1) (-1-{n}) 0 1 - 1 = ({-2 - n}) := by decide +kernel"
        )
    return checks


def verify():
    require(sha(ROOT / "research/CASCADE_ORDER_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/CascadeOrder.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.cascade-order-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/cascade_order_scores.py"),
        scope="Ordered trials, realized personal prefixes and unbounded lost opportunities after stopping.",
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
    print("Verified", len(NAMES), "cascade-order theorems,", result["examples"], "finite examples.")
