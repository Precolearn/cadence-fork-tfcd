"""Verify the price of restarting and finite paired evidence thresholds."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from paired_shift_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.psFair",
    "TFCD.psFloor",
    "TFCD.psInject",
    "TFCD.psMixFair",
    "TFCD.psThreshold",
    "TFCD.psReset",
    "TFCD.psNoTie",
    "TFCD.psMinWait",
    "TFCD.psLate",
    "TFCD.psDisagreement",
    "TFCD.psStop",
    "TFCD.psHidden",
    "TFCD.psNoCredit",
    "TFCD.psSelected",
}
SAVED = ROOT / "research/evidence/paired-shift-formal.json"


def examples():
    checks = []
    for v in range(16):
        for b in (False, True):
            flag = str(b).lower()
            checks.append(
                f"example : TFCD.psWealth {v} {flag} = {v * (3 if b else 1)} := by decide +kernel"
            )
    for n in range(25):
        for w in range(n + 1):
            hit = str(3**w >= 100 * (1 << n)).lower()
            checks.append(f"example : decide ((3:Nat)^{w} ≥ 100*2^{n}) = {hit} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PAIRED_SHIFT_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/PairedShift.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.paired-shift-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/paired_shift_scores.py"),
        scope="Capital arithmetic, stopping, signed differences and the cost of hidden errors. No assumption of independent real reports.",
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
    print("Verified", len(NAMES), "paired-shift theorems,", result["examples"], "finite examples.")
