"""Check exact signed vote differences for known weights and honest binary feedback."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from issued_history_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ihReceipt",
    "TFCD.ihRule",
    "TFCD.ihWeight",
    "TFCD.ihAlternate",
    "TFCD.ihEqual",
    "TFCD.ihThreshold",
    "TFCD.ihDishonest",
    "TFCD.ihSafe",
    "TFCD.ihCompare",
    "TFCD.ihSeparate",
}
SAVED = ROOT / "research/evidence/issued-history-formal.json"


def examples():
    checks = []
    for z in range(8):
        for y in range(8):
            for weights in ((1, 1, 1), (3, 2, 1), (5, 4, 2), (2, 0, 0)):
                entries = []
                total = 0
                for i, w in enumerate(weights):
                    a = bool(z & (1 << i))
                    bit = bool(y & (1 << i))
                    entries.append(f"({str(a).lower()}, {str(bit).lower()}, {w})")
                    total += w if bit else -w
                checks.append(
                    f"example : TFCD.ihSum [{', '.join(entries)}] = ({total}) := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/ISSUED_HISTORY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/IssuedHistory.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.issued-history-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/issued_history_scores.py"),
        scope="Exact integer weights and the same retrieved examples and labels. Floating-point arithmetic, adaptive retrieval, full state and future inputs are separate.",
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
    print("Verified", len(NAMES), "issued-history theorems,", result["examples"], "finite examples.")
