"""Check all five-clock words, recurrence extrema, clock distance and cost bounds."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from probe_timing_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.ptTail",
    "TFCD.ptMin",
    "TFCD.ptExists",
    "TFCD.ptSwap",
    "TFCD.ptIff",
    "TFCD.ptMajority",
    "TFCD.ptSeparate",
    "TFCD.ptSplitErrors",
    "TFCD.ptBlock",
    "TFCD.ptGap",
    "TFCD.ptCost",
    "TFCD.ptWitness",
}
SAVED = ROOT / "research/evidence/probe-timing-formal.json"


def examples():
    checks = []
    for i in range(1024):
        word = [(i >> (2 * j)) & 3 for j in range(5)]
        pairs = word.count(3)
        singles = [x for x in word if x in (1, 2)]
        valid = pairs >= 3 or (pairs == 2 and singles in ([1, 2, 1], [2, 1, 2]))
        plan = "[" + ",".join(f"({x & 1},{x >> 1})" for x in word) + "]"
        relation = "≥" if valid else "<"
        checks.append(f"example : TFCD.ptMargin {plan} {relation} 3 := by decide +kernel")
    return checks


def verify():
    require(sha(ROOT / "research/PROBE_TIMING_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/ProbeTiming.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.probe-timing-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/probe_timing_scores.py"),
        scope="The prefix split criterion, finite words and arithmetic of fixed schedules. Actual transfer, reliable repeat access and real latency are separate premises.",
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
    print("Verified", len(NAMES), "probe-timing theorems,", result["examples"], "finite examples.")
