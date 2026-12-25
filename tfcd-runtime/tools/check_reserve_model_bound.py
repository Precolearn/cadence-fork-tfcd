"""Verify the arithmetic of the shared line and of the stale orthogonal estimate."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_drift import ROOT, check_lean
from check_validity import require, sha
from reserve_model_scores import PLAN, Ledger

from tfcd.artifacts import write

NAMES = {
    "TFCD.reserveGate",
    "TFCD.reserveLine",
    "TFCD.reserveSeparate",
    "TFCD.reserveUnseen",
    "TFCD.reserveStale",
    "TFCD.reserveStrict",
    "TFCD.reserveFive",
    "TFCD.reserveInferCorrect",
    "TFCD.reserveOneStep",
    "TFCD.reserveOneFault",
}
SAVED = ROOT / "research/evidence/reserve-model-formal.json"


def examples():
    tests = []
    for name, k in [("separate", 144), ("joint", 16), ("refresh", 16)]:
        model = Ledger([[1], [2]], name, 0, 0)
        for n in range(161):
            claim = model.margins()[1] >= 0
            require(claim == (n * n >= k * (n + 1)), "line sign")
            prefix = "" if claim else "¬ "
            tests.append(
                f"example : {prefix}TFCD.reserveSquare {n} {k} := by unfold TFCD.reserveSquare; decide +kernel"
            )
            model.see(0, 0.25)
    model = Ledger(np.eye(2), "joint", 0, 0)
    for _ in range(20):
        model.see(0, 0)
    for _ in range(60):
        model.see(1, 1)
    for q in range(61, 261):
        require(model.margins()[1] > 0, "stale positive")
        tests.append(f"example : {q} * ({q}+21) < 21 * (60*60) := by decide +kernel")
        model.see(1, 0)
    return tests


def verify():
    require(sha(ROOT / "research/RESERVE_MODEL_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ReserveModel.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.reserve-model-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/reserve_model_scores.py"),
        scope="Two exact first-admission thresholds, an unseen coordinate, a positive joint bound after repeated losses, and the one-step consequence of a binary report. The general statistical theorem is outside scope.",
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
    print("Verified ten reserve-model theorems,", result["examples"], "finite examples.")
