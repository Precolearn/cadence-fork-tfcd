"""Check the identity, robust per-class gate and a balanced-count counterexample."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from file_order_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.foBias",
    "TFCD.foFlip",
    "TFCD.foMinimum",
    "TFCD.foEvery",
    "TFCD.foWitness",
    "TFCD.foCoverage",
    "TFCD.foCounterexample",
    "TFCD.foTransfer",
}
SAVED = ROOT / "research/evidence/file-order-formal.json"


def examples():
    checks = []
    for gain in range(21):
        for bias in range(-20, 21):
            if abs(bias) % 2 != gain % 2:
                continue
            cover = gain >= 3 and min((gain - bias) // 2, (gain + bias) // 2) >= 1
            proposition = f"TFCD.foGate {gain} ({bias})"
            checks.append(f"example : {' ' if cover else '¬ '}{proposition} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/FILE_ORDER_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/FileOrder.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.file-order-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/file_order_scores.py"),
        scope="Correction of per-class counts for a binary disagreement and its limits. The observations, row order and held-out measurements are checked separately.",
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
    print("Verified", len(NAMES), "file-order theorems,", result["examples"], "finite examples.")
