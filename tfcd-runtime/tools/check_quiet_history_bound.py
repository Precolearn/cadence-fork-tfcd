"""Check the signed stimulus difference and strict post-update bounds."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from quiet_history_eval import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.qhCancel",
    "TFCD.qhSame",
    "TFCD.qhStart",
    "TFCD.qhNonnegative",
    "TFCD.qhWide",
    "TFCD.qhOld",
    "TFCD.qhNext",
    "TFCD.qhTwo",
    "TFCD.qhConverse",
    "TFCD.qhHistory",
    "TFCD.qhThreshold",
}
SAVED = ROOT / "research/evidence/quiet-history-formal.json"


def examples():
    checks = []
    for s in (0, 1, 2, 3, 4, 8, 10, 11, 18, 257):
        for f in (0, 25, 96, 101, 106, 110, 163, 259):
            for z in (0, 96, 163, 259):
                slow = 97 * s + 3 * z
                fast = 35 * f + 65 * z
                truth = 65 * slow - 3 * fast < 19500
                require(truth == ((6305 * s - 105 * f) < 19500), "cancel")
                checks.append(
                    f"example : {' ' if truth else '¬ '}TFCD.qhQuiet (TFCD.qhS {s} {z}) (TFCD.qhF {f} {z}) 10000 := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/QUIET_HISTORY_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/QuietHistory.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.quiet-history-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/quiet_history_scores.py"),
        observer=sha(ROOT / "tools/quiet_history_eval.py"),
        enumerator=sha(ROOT / "tools/impulse_limit.c"),
        scope="Common-denominator integer algebra of the old states. No classification, finite precision or pairwise performance guarantee.",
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
    print("Verified", len(NAMES), "quiet-history theorems,", result["examples"], "finite examples.")
