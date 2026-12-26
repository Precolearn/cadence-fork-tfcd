"""Verify switching intervals and exclusion arithmetic using ordered integer ranks."""

import argparse
import json
from pathlib import Path

from check_drift import ROOT, check_lean
from check_validity import require, sha
from switch_range_scores import PLAN

from tfcd.artifacts import write

NAMES = {
    "TFCD.bandSingle",
    "TFCD.bandTrigger",
    "TFCD.bandQuiet",
    "TFCD.bandTie",
    "TFCD.bandIntersect",
    "TFCD.bandNext",
    "TFCD.bandNoOverlap",
    "TFCD.bandMerge",
    "TFCD.bandGap",
    "TFCD.bandMid",
    "TFCD.bandClose",
    "TFCD.bandSweep",
    "TFCD.bandCost",
}
SAVED = ROOT / "research/evidence/switch-range-formal.json"


def examples():
    import math
    import struct

    def rank(x):
        return struct.unpack(">Q", struct.pack(">d", x))[0]

    checks = []
    knots = [
        0.2,
        0.5,
        0.7050246338643704,
        0.7114450898773808,
        0.7178655458903911,
        0.7223595039236365,
        1.0,
    ]
    for a in knots:
        start = rank(a)
        for k in (1, 2, 5, 1024):
            end = start + k
            for x in (rank(math.nextafter(a, -math.inf)), start, start + 1, end - 1, end, end + 1):
                y = "true" if start <= x < end else "false"
                checks.append(f"example : TFCD.bandRank {x} {start} {end} = {y} := by decide +kernel")
        for b in knots:
            if b < a:
                continue
            for x in knots:
                y = "true" if a <= x <= b else "false"
                checks.append(
                    f"example : TFCD.bandRank {rank(x)} {start} {rank(math.nextafter(b, math.inf))} = {y} := by decide +kernel"
                )
    return checks


def verify():
    require(sha(ROOT / "research/SWITCH_RANGE_PROTOCOL.md") == PLAN, "protocol")
    tests = examples()
    out = check_lean(ROOT / "formal/SwitchRange.lean", tests, len(NAMES))
    require(set(out["axioms"]) == NAMES, "proofs")
    return dict(
        **out,
        schema="tfcd.switch-range-formal.v1",
        protocol=PLAN,
        examples=len(tests),
        checker=sha(Path(__file__)),
        implementation=sha(ROOT / "tools/switch_range_scores.py"),
        scope="Rank-order comparisons, half-open tiling and intersections. The conversion and equality of floating-point traces are checked separately by replay.",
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
    print("Verified", len(NAMES), "switch-range theorems,", result["examples"], "finite examples.")
