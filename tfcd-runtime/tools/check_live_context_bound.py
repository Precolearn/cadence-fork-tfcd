"""Check feedback translation, path dominance and personal debits."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from live_context_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.lcReceipt",
    "TFCD.lcOpposite",
    "TFCD.lcGap",
    "TFCD.lcDominance",
    "TFCD.lcFeasible",
    "TFCD.lcStep",
    "TFCD.lcWider",
    "TFCD.lcDebit",
    "TFCD.lcProved",
    "TFCD.lcPending",
    "TFCD.lcSettle",
    "TFCD.lcCutoff",
    "TFCD.lcOwner",
    "TFCD.lcPool",
}
SAVED = ROOT / "research/evidence/live-context-formal.json"


def examples():
    checks = []
    for k in range(5):
        for actual in range(k + 1):
            for received in range(-5, 11):
                true = received + 2 * actual - k
                checks.append(f"example : (({received}:Int)-{k}) ≤ ({true}:Int) := by decide +kernel")
    for stay in range(-4, 5):
        for switch in range(-4, 5):
            for d in (-1, 0, 1):
                m = max(stay, switch) + d
                checks.append(
                    f"example : max ({stay}:Int) ({switch}) + ({d}) = ({m}) := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/LIVE_CONTEXT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/LiveContext.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.live-context-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/live_context_scores.py"),
        scope="Arithmetic on a fixed binary replay, pathwise dominance and individual floors. The ABI capture, empirical reachability and selector are tested separately.",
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
    print("Verified", len(NAMES), "live-context theorems,", result["examples"], "finite examples.")
