"""Check single-vote correction, ambiguity, ordered settlement and timing limits."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from dispute_delay_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ddAgreement",
    "TFCD.ddAmbiguity",
    "TFCD.ddConflict",
    "TFCD.ddOrigin",
    "TFCD.ddBound",
    "TFCD.ddOrder",
    "TFCD.ddBacklog",
    "TFCD.ddTail",
    "TFCD.ddUnsent",
    "TFCD.ddPrice",
}
SAVED = ROOT / "research/evidence/dispute-delay-formal.json"


def examples():
    checks = []
    for j in (0, 1, 61, 64, 159, 160, 299, 300, 419, 420, 559, 560, 671, 672, 675, 676, 679):
        for i in range(max(0, j - 2), min(j + 8, 680)):
            settled = i + 4 if i < j else max(j + 8, i + 4)
            checks.append(f"example : TFCD.ddReady {j} {i} = {settled} := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/DISPUTE_DELAY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/DisputeDelay.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.dispute-delay-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/dispute_delay_scores.py"),
        scope="Two replies at step four, resolution at eight and at most one raw error. Actual schedules, native actions and auditor independence are outside these theorems.",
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
    print("Verified", len(NAMES), "dispute-delay theorems,", result["examples"], "finite examples.")
